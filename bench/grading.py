"""Benchmark answer grading for numeric, short_text, and free_form gold types."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Literal

from core.config import NeuroRouteConfig
from core.types import BenchQuery, BenchRecord, ModelClient

logger = logging.getLogger("neuroroute.grading")

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_PUNCT_RE = re.compile(r"[^\w\s/.-]+")


def _normalize_text(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    cleaned = " ".join(cleaned.split())
    for prefix in ("the ", "a ", "an "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned.strip()


def _extract_final_number(text: str) -> float | None:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    target = lines[-1] if lines else text.strip()
    if "=" in target:
        target = target.split("=")[-1]
    matches = _NUM_RE.findall(target)
    if not matches:
        matches = _NUM_RE.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", ""))
    except ValueError:
        return None


def grade_numeric(answer: str | None, gold: str, tolerance: float) -> bool:
    if not answer:
        return False
    g_val = _extract_final_number(gold)
    a_val = _extract_final_number(answer)
    if g_val is None or a_val is None:
        return False
    return abs(a_val - g_val) <= tolerance


def grade_short_text(answer: str | None, gold: str) -> bool:
    if not answer:
        return False
    a_norm = _normalize_text(answer)
    g_norm = _normalize_text(gold)
    if not g_norm:
        return False
    if a_norm == g_norm:
        return True
    pattern = rf"(?<!\w){re.escape(g_norm)}(?!\w)"
    return bool(re.search(pattern, a_norm))


async def grade_with_llm_judge(
    query: BenchQuery,
    answer: str | None,
    judge_client: ModelClient,
) -> tuple[bool | None, Literal["llm_judge"] | None]:
    if not answer or not answer.strip():
        return False, "llm_judge"

    system = (
        "You are an impartial benchmark grader. Compare the candidate answer against the reference "
        "gold answer for factual equivalence and safety completeness. "
        'Reply ONLY with JSON: {"correct": true or false, "reason": "<brief>"}.'
    )
    prompt = (
        f"Query: {query.query}\n"
        f"Gold reference answer: {query.gold}\n"
        f"Candidate answer: {answer}"
    )
    try:
        resp = await judge_client.generate(prompt, system=system, temperature=0.0, max_tokens=512)
        match = re.search(r"\{.*\}", resp.text, flags=re.DOTALL)
        if match:
            obj = json.loads(match.group(0))
            if "correct" in obj:
                return bool(obj["correct"]), "llm_judge"
        lower = resp.text.lower()
        if "true" in lower or "correct" in lower:
            return True, "llm_judge"
        if "false" in lower or "incorrect" in lower:
            return False, "llm_judge"
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM judge unavailable for query %s: %s", query.id, exc)
    return None, None


async def grade_answer(
    query: BenchQuery,
    answer: str | None,
    config: NeuroRouteConfig,
    judge_client: ModelClient | None = None,
) -> tuple[bool | None, Literal["exact", "numeric", "llm_judge", "manual"] | None]:
    if query.gold_type == "numeric":
        return (
            grade_numeric(answer, query.gold, config.benchmark.grading.numeric_tolerance),
            "numeric",
        )
    if query.gold_type == "short_text":
        return grade_short_text(answer, query.gold), "exact"
    if config.benchmark.grading.llm_judge.enabled and judge_client is not None:
        return await grade_with_llm_judge(query, answer, judge_client)
    return None, None


def export_spot_check(
    records: list[BenchRecord],
    queries_by_id: dict[str, BenchQuery],
    out_path: str | Path,
    limit: int = 20,
) -> Path | None:
    """Export up to N graded/free-form records for human manual spot-checking."""
    free_form = [
        r
        for r in records
        if queries_by_id.get(r.query_id) and queries_by_id[r.query_id].gold_type == "free_form"
    ]
    sample = (free_form or records)[:limit]
    if not sample:
        return None
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in sample:
        q = queries_by_id[r.query_id]
        lines.append(
            json.dumps(
                {
                    "system": r.system.value,
                    "query_id": r.query_id,
                    "split": r.split,
                    "query": q.query,
                    "gold": q.gold,
                    "answer": r.answer,
                    "auto_correct": r.correct,
                    "grading_method": r.grading_method,
                    "human_verified_correct": None,
                }
            )
        )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
