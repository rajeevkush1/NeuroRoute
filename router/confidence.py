"""Confidence scorer combining self-consistency, retrieval similarity, and verifier score."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import joblib

from core.config import ConfidenceConfig
from core.types import ConfidenceScore, ConfidenceSignals, NodeTrace, NodeType, Query

logger = logging.getLogger("neuroroute.confidence")


_ABSTENTION_PHRASES = (
    "i don't have",
    "i do not have",
    "don't have direct access",
    "do not have direct access",
    "not have access to",
    "cannot verify",
    "unable to verify",
    "no information provided",
    "don't have specific information",
    "do not have specific information",
)


def _looks_like_abstention(text: str | None) -> bool:
    if text is None:
        return False
    cleaned = text.strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    return any(phrase in lower for phrase in _ABSTENTION_PHRASES)


class SignalConfidenceScorer:
    """Computes a calibrated [0, 1] confidence score from individual logged signals."""

    def __init__(self, config: ConfidenceConfig, *, min_retrieval_sim: float = 0.25) -> None:
        self.cfg = config
        self.min_retrieval_sim = min_retrieval_sim
        self._calibrator: Any = None
        self._load_calibrator()

    def _load_calibrator(self) -> None:
        if self.cfg.calibration.method is None:
            self._calibrator = None
            return
        path = Path(self.cfg.calibration.path)
        if not path.exists():
            self._calibrator = None
            return
        try:
            self._calibrator = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load confidence calibrator %s: %s", path, exc)
            self._calibrator = None

    def reload_calibrator(self) -> None:
        self._load_calibrator()

    @property
    def calibrator_loaded(self) -> bool:
        return self._calibrator is not None

    async def score(self, query: Query, traces: list[NodeTrace]) -> ConfidenceScore:  # noqa: ARG002
        llm_traces = [t for t in traces if t.type in {NodeType.SMALL_LLM, NodeType.LARGE_LLM}]
        if not llm_traces:
            llm_traces = [t for t in traces if t.type in {NodeType.VISION, NodeType.ASR}]
        ret_traces = [t for t in traces if t.type == NodeType.RETRIEVER]
        ver_traces = [t for t in traces if t.type == NodeType.VERIFIER]

        latest_llm = llm_traces[-1] if llm_traces else None
        latest_ret = ret_traces[-1] if ret_traces else None
        latest_ver = ver_traces[-1] if ver_traces else None

        sc_val: float | None = None
        n_samples = 0
        if self.cfg.signals.self_consistency.enabled and latest_llm is not None:
            n_samples = int(
                (latest_llm.meta or {}).get("n_samples", 1 if latest_llm.success else 0)
            )
            if not latest_llm.success:
                sc_val = 0.0
            elif _looks_like_abstention(
                str(latest_llm.output)
                if latest_llm.output is not None
                else latest_llm.output_preview
            ):
                # Identical "I don't know" refusals should trigger escalation, not high confidence
                sc_val = 0.25
            elif "self_consistency" in (latest_llm.meta or {}):
                sc_val = float(latest_llm.meta["self_consistency"])

        ret_val: float | None = None
        if self.cfg.signals.retrieval_similarity.enabled and latest_ret is not None:
            if not latest_ret.success:
                ret_val = 0.0
            else:
                max_sim = float((latest_ret.meta or {}).get("max_similarity", 0.0))
                ret_val = 0.0 if max_sim < self.min_retrieval_sim else max(0.0, min(1.0, max_sim))

        ver_val: float | None = None
        if self.cfg.signals.verifier_score.enabled and latest_ver is not None:
            if not latest_ver.success:
                ver_val = 0.0
            else:
                ver_val = max(
                    0.0, min(1.0, float((latest_ver.meta or {}).get("verifier_score", 0.5)))
                )

        lp_val: float | None = None
        if self.cfg.signals.logprob.enabled and latest_llm is not None:
            raw_lp = (latest_llm.meta or {}).get("logprob_mean")
            if raw_lp is not None:
                lp_val = max(0.0, min(1.0, math.exp(float(raw_lp))))

        signals = ConfidenceSignals(
            self_consistency=None if sc_val is None else round(sc_val, 4),
            retrieval_similarity=None if ret_val is None else round(ret_val, 4),
            verifier_score=None if ver_val is None else round(ver_val, 4),
            logprob=None if lp_val is None else round(lp_val, 4),
            n_samples=n_samples,
        )

        available: dict[str, float] = {}
        for name, val in (
            ("self_consistency", sc_val),
            ("retrieval_similarity", ret_val),
            ("verifier_score", ver_val),
            ("logprob", lp_val),
        ):
            if val is not None and self.cfg.weights.get(name, 0.0) > 0.0:
                available[name] = val

        if not available:
            # If an LLM succeeded with 1 sample (e.g. SC disabled) but no other signal is present
            raw_value = 0.0 if (latest_llm is None or not latest_llm.success) else 0.75
            weights_used: dict[str, float] = {}
        else:
            weight_sum = sum(self.cfg.weights.get(k, 0.0) for k in available)
            weights_used = {k: round(self.cfg.weights[k] / weight_sum, 4) for k in available}
            raw_value = sum(available[k] * (self.cfg.weights[k] / weight_sum) for k in available)

        raw_value = max(0.0, min(1.0, round(raw_value, 4)))
        final_value = raw_value
        calibrated = False

        if self._calibrator is not None:
            try:
                pred = float(self._calibrator.predict([raw_value])[0])
                final_value = max(0.0, min(1.0, round(pred, 4)))
                calibrated = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Confidence calibration failed; using raw score: %s", exc)

        return ConfidenceScore(
            value=final_value,
            raw_value=raw_value,
            signals=signals,
            weights_used=weights_used,
            calibrated=calibrated,
        )
