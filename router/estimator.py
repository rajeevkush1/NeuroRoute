"""Hybrid complexity estimator combining deterministic rules and an optional classifier."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

import joblib

from core.config import EstimatorConfig
from core.types import ComplexityEstimate, Query, Risk
from tools.calculator import normalize_math_expression

logger = logging.getLogger("neuroroute.estimator")

_QUESTION_WORDS = {
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "which",
    "is",
    "are",
    "can",
    "does",
    "do",
    "should",
    "could",
    "would",
}
_MATH_SYMBOL_RE = re.compile(r"[+\-*/=^%<>]")
_DIGIT_RE = re.compile(r"\d")
_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_ENTITY_RE = re.compile(r"(?<!^)\b[A-Z][a-zA-Z0-9_-]{1,}\b")


def extract_features(
    query: Query, cfg: EstimatorConfig
) -> tuple[list[float], dict[str, float | int | bool | str]]:
    """Extract deterministic numeric/boolean signals matching config.estimator.classifier.features."""
    text = query.text.strip()
    lower = text.lower()
    words = _WORD_RE.findall(text)
    first_word = words[0].lower() if words else ""

    length_chars = len(text)
    length_tokens = max(1, len(words))
    has_digits = bool(_DIGIT_RE.search(text))
    has_math_symbols = bool(_MATH_SYMBOL_RE.search(text))
    has_question_word = first_word in _QUESTION_WORDS or "?" in text
    n_entities = len(_ENTITY_RE.findall(text))
    has_image = bool(query.image_path)
    has_audio = bool(query.audio_path)

    hits_by_cat: dict[str, int] = {}
    total_kw_hits = 0
    for category, kw_list in cfg.keywords.items():
        count = sum(1 for kw in kw_list if kw.lower() in lower)
        hits_by_cat[category] = count
        total_kw_hits += count

    has_math_expr = normalize_math_expression(text) is not None

    feature_map: dict[str, float] = {
        "length_chars": float(length_chars),
        "length_tokens": float(length_tokens),
        "has_digits": float(has_digits),
        "has_math_symbols": float(has_math_symbols),
        "has_question_word": float(has_question_word),
        "n_entities": float(n_entities),
        "has_image": float(has_image),
        "keyword_hits": float(total_kw_hits),
    }
    ordered_names = cfg.classifier.features or list(feature_map.keys())
    vector = [feature_map.get(name, 0.0) for name in ordered_names]

    signals: dict[str, float | int | bool | str] = {
        "length_chars": length_chars,
        "length_tokens": length_tokens,
        "has_digits": has_digits,
        "has_math_symbols": has_math_symbols,
        "has_question_word": has_question_word,
        "n_entities": n_entities,
        "has_image": has_image,
        "has_audio": has_audio,
        "keyword_hits": total_kw_hits,
        "has_math_expr": has_math_expr,
        "hits_needs_tool": hits_by_cat.get("needs_tool", 0),
        "hits_needs_retrieval": hits_by_cat.get("needs_retrieval", 0),
        "hits_live_data": hits_by_cat.get("live_data", 0),
        "hits_high_risk": hits_by_cat.get("high_risk", 0),
    }
    return vector, signals


class HybridEstimator:
    """Estimates query difficulty, tool/retrieval requirements, risk, and latency budget."""

    def __init__(self, config: EstimatorConfig) -> None:
        self.cfg = config
        self._artifact: dict[str, Any] | None = None
        self._load_classifier()

    def _load_classifier(self) -> None:
        path = Path(self.cfg.classifier.path)
        if not path.exists():
            self._artifact = None
            return
        try:
            loaded = joblib.load(path)
            if isinstance(loaded, dict):
                self._artifact = loaded
            else:
                self._artifact = {"difficulty_model": loaded}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load estimator classifier %s: %s", path, exc)
            self._artifact = None

    def reload_classifier(self) -> None:
        self._load_classifier()

    @property
    def classifier_loaded(self) -> bool:
        return self._artifact is not None

    def _rule_estimate(
        self, query: Query, signals: dict[str, float | int | bool | str]
    ) -> tuple[float, bool, bool, Risk]:
        needs_tool = bool(signals["hits_needs_tool"]) or bool(signals["has_math_expr"])
        needs_retrieval = bool(signals["hits_needs_retrieval"]) or bool(signals["hits_live_data"])

        if int(signals["hits_high_risk"]) > 0:
            risk = Risk.HIGH
        elif needs_retrieval or int(signals["length_tokens"]) >= 25:
            risk = Risk.MEDIUM
        else:
            risk = Risk.LOW

        # Deterministic continuous rule difficulty in [0, 1]
        len_score = min(0.30, float(signals["length_tokens"]) / 80.0)
        entity_score = min(0.15, float(signals["n_entities"]) * 0.05)
        retrieval_score = 0.25 if needs_retrieval else 0.0
        tool_score = 0.15 if needs_tool else 0.0
        risk_score = 0.40 if risk == Risk.HIGH else (0.12 if risk == Risk.MEDIUM else 0.0)
        multi_clause = (
            0.10
            if (query.text.count(",") + query.text.count(";") + query.text.count(" and ")) >= 2
            else 0.0
        )

        difficulty = max(
            0.0,
            min(
                1.0,
                0.08
                + len_score
                + entity_score
                + retrieval_score
                + tool_score
                + risk_score
                + multi_clause,
            ),
        )
        return round(difficulty, 4), needs_retrieval, needs_tool, risk

    def _budget_for_difficulty(self, difficulty: float, query: Query) -> int:
        buckets = self.cfg.difficulty_buckets
        budgets = self.cfg.default_budget_ms
        if difficulty <= buckets.easy_max:
            budget = budgets.easy
        elif difficulty <= buckets.medium_max:
            budget = budgets.medium
        else:
            budget = budgets.hard

        if query.max_latency_ms is not None:
            budget = min(budget, query.max_latency_ms)
        return max(1, budget)

    def estimate(self, query: Query) -> ComplexityEstimate:
        t0 = time.perf_counter()
        vector, signals = extract_features(query, self.cfg)
        rule_diff, needs_retrieval, needs_tool, risk = self._rule_estimate(query, signals)
        signals["rule_difficulty"] = rule_diff
        signals["classifier_available"] = self._artifact is not None

        buckets = self.cfg.difficulty_buckets
        border_dist = min(
            abs(rule_diff - buckets.easy_max),
            abs(rule_diff - buckets.medium_max),
        )
        signals["border_distance"] = round(border_dist, 4)

        difficulty = rule_diff
        source: str = "rules"

        if self.cfg.mode in {"classifier", "hybrid"} and self._artifact is not None:
            use_classifier = (
                self.cfg.mode == "classifier" or border_dist < self.cfg.rules_confident_margin
            )
            if use_classifier:
                diff_model = self._artifact.get("difficulty_model")
                if diff_model is not None:
                    if hasattr(diff_model, "predict_proba"):
                        probs = diff_model.predict_proba([vector])[0]
                        # Binary hard/complex probability or expected class index
                        if len(probs) == 2:
                            clf_diff = float(probs[1])
                        else:
                            clf_diff = sum(
                                float(p) * (i / max(1, len(probs) - 1)) for i, p in enumerate(probs)
                            )
                    else:
                        clf_diff = float(diff_model.predict([vector])[0])
                    clf_diff = max(0.0, min(1.0, clf_diff))
                    signals["classifier_difficulty"] = round(clf_diff, 4)

                    if self.cfg.mode == "classifier":
                        difficulty = round(clf_diff, 4)
                        source = "classifier"
                    else:
                        difficulty = round(0.5 * rule_diff + 0.5 * clf_diff, 4)
                        source = "hybrid"

                ret_model = self._artifact.get("needs_retrieval_model")
                if ret_model is not None and not needs_retrieval:
                    needs_retrieval = bool(ret_model.predict([vector])[0])

                tool_model = self._artifact.get("needs_tool_model")
                if tool_model is not None and not needs_tool:
                    needs_tool = bool(tool_model.predict([vector])[0])

        budget_ms = self._budget_for_difficulty(difficulty, query)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ComplexityEstimate(
            difficulty=difficulty,
            needs_retrieval=needs_retrieval,
            needs_tool=needs_tool,
            needs_vision=bool(query.image_path),
            needs_audio=bool(query.audio_path),
            risk=risk,
            budget_ms=budget_ms,
            source=source,  # type: ignore[arg-type]
            signals=signals,
            estimator_latency_ms=latency_ms,
        )
