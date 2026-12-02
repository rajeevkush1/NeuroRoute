"""Metrics aggregation and formatted benchmark tables computed strictly from results JSON."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from core.types import BenchRecord, ResultsFile, SystemName, SystemSummary


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), p)), 2)


def summarize_records(records: list[BenchRecord]) -> list[SystemSummary]:
    """Group BenchRecords by (system, split) and compute exact summary metrics."""
    grouped: dict[tuple[SystemName, str], list[BenchRecord]] = defaultdict(list)
    for r in records:
        grouped[(r.system, r.split)].append(r)

    summaries: list[SystemSummary] = []
    for (system, split), items in sorted(grouped.items(), key=lambda x: (x[0][1], x[0][0].value)):
        graded = [r for r in items if r.correct is not None]
        acc = (sum(1 for r in graded if r.correct) / len(graded)) if graded else 0.0
        latencies = [r.latency_ms for r in items]
        costs = [r.cost_units for r in items]
        esc_rate = sum(1 for r in items if r.n_escalations > 0) / len(items)

        by_bucket: dict[str, list[BenchRecord]] = defaultdict(list)
        for r in graded:
            by_bucket[r.bucket.value].append(r)
        acc_by_bucket = {
            b: round(sum(1 for r in b_items if r.correct) / len(b_items), 4)
            for b, b_items in sorted(by_bucket.items())
        }

        summaries.append(
            SystemSummary(
                system=system,
                split=split,  # type: ignore[arg-type]
                n=len(items),
                accuracy=round(acc, 4),
                latency_p50_ms=_percentile(latencies, 50),
                latency_p95_ms=_percentile(latencies, 95),
                avg_cost_units=round(sum(costs) / len(costs), 4),
                escalation_rate=round(esc_rate, 4),
                accuracy_by_bucket=acc_by_bucket,
            )
        )
    return summaries


def compute_calibration_stats(records: list[BenchRecord], *, n_bins: int = 10) -> dict[str, Any]:
    """Compute reliability bin averages, ECE, and Brier score from BenchRecords."""
    valid = [r for r in records if r.confidence is not None and r.correct is not None]
    if not valid:
        return {"n": 0, "ece": None, "brier": None, "bins": []}

    bins: list[dict[str, float | int]] = []
    ece = 0.0
    brier_sum = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = [
            r
            for r in valid
            if (lo <= float(r.confidence) < hi) or (b == n_bins - 1 and float(r.confidence) == 1.0)
        ]
        if not in_bin:
            continue
        avg_conf = sum(float(r.confidence) for r in in_bin) / len(in_bin)
        avg_acc = sum(1.0 if r.correct else 0.0 for r in in_bin) / len(in_bin)
        ece += (len(in_bin) / len(valid)) * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": len(in_bin),
                "avg_confidence": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
            }
        )

    for r in valid:
        brier_sum += (float(r.confidence) - (1.0 if r.correct else 0.0)) ** 2

    return {
        "n": len(valid),
        "ece": round(ece, 4),
        "brier": round(brier_sum / len(valid), 4),
        "bins": bins,
    }


def format_summary_table(summaries: list[SystemSummary]) -> str:
    """Render Markdown table of accuracy, p50/p95 latency, cost, and escalation rate."""
    if not summaries:
        return "No summary records available."

    header = (
        "| Split | System | N | Accuracy | p50 Latency (ms) | p95 Latency (ms) | "
        "Avg Cost (units) | Escalation Rate |"
    )
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, sep]
    for s in summaries:
        rows.append(
            f"| {s.split} | {s.system.value} | {s.n} | {s.accuracy * 100:.1f}% | "
            f"{s.latency_p50_ms:.1f} | {s.latency_p95_ms:.1f} | "
            f"{s.avg_cost_units:.4f} | {s.escalation_rate * 100:.1f}% |"
        )
    return "\n".join(rows)


def load_results_file(path: str | Path) -> ResultsFile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ResultsFile.model_validate(data)
