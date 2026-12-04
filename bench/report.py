"""Generate per-bucket, budget, component, and reproducibility Markdown report from results files."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from bench.metrics import _percentile, load_results_file
from core.config import NeuroRouteConfig, load_config
from core.types import BenchRecord, NodeType, ResultsFile

_REPORT_COMPONENTS: list[NodeType] = [
    NodeType.SMALL_LLM,
    NodeType.LARGE_LLM,
    NodeType.RETRIEVER,
    NodeType.CALCULATOR,
    NodeType.VERIFIER,
    NodeType.VISION,
]


def _budget_target_ms(config: NeuroRouteConfig, bucket: str) -> int:
    tier = config.benchmark.budget_tier_by_bucket.get(bucket, "medium")
    return int(getattr(config.estimator.default_budget_ms, tier))


def _format_per_bucket_rows(records: list[BenchRecord], config: NeuroRouteConfig) -> list[str]:
    grouped: dict[tuple[str, str, str], list[BenchRecord]] = defaultdict(list)
    for r in records:
        grouped[(r.split, r.system.value, r.bucket.value)].append(r)

    split_order = {"test": 0, "validation": 1}
    bucket_order = {b.value: idx for idx, b in enumerate(config.benchmark.buckets)}
    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: (split_order.get(k[0], 9), k[1], bucket_order.get(k[2], 99), k[2]),
    )

    lines = [
        "| Split | System | Bucket | Graded N | Accuracy | p50 (ms) | Budget Target (ms) | Budget | p95 (ms) | Avg Cost (units) | Escalation Rate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for split, system_name, bucket in ordered_keys:
        items = grouped[(split, system_name, bucket)]
        graded = [r for r in items if r.correct is not None]
        graded_n = len(graded)
        acc_str = (
            f"{(sum(1 for r in graded if r.correct) / graded_n) * 100:.2f}%"
            if graded_n > 0
            else "N/A"
        )
        latencies = [r.latency_ms for r in items]
        p50 = _percentile(latencies, 50)
        p95 = _percentile(latencies, 95)
        avg_cost = sum(r.cost_units for r in items) / len(items)
        esc_rate = sum(1 for r in items if r.n_escalations > 0) / len(items)
        target_ms = _budget_target_ms(config, bucket)
        budget_status = "met" if p50 <= float(target_ms) else "missed"
        lines.append(
            f"| {split} | {system_name} | {bucket} | {graded_n}/{len(items)} | {acc_str} | "
            f"{p50:.2f} | {target_ms} | {budget_status} | {p95:.2f} | "
            f"{avg_cost:.4f} | {esc_rate * 100:.2f}% |"
        )
    return lines


def _format_component_usage(records: list[BenchRecord]) -> list[str]:
    counts: dict[NodeType, int] = {nt: 0 for nt in [*_REPORT_COMPONENTS, NodeType.ASR]}
    recorded_runs = 0
    for r in records:
        if r.node_types:
            recorded_runs += 1
        for nt in set(r.node_types):
            counts[nt] = counts.get(nt, 0) + 1

    lines = [
        "| Component (`node_type`) | Runs Used |",
        "| --- | ---: |",
    ]
    ordered_types = list(_REPORT_COMPONENTS)
    if counts.get(NodeType.ASR, 0) > 0:
        ordered_types.append(NodeType.ASR)
    for nt in ordered_types:
        lines.append(f"| `{nt.value}` | {counts.get(nt, 0)} |")
    if recorded_runs == 0 and records:
        lines.append(
            "\n*Note: `node_types` was not recorded in these legacy `records.json` entries.*"
        )
    return lines


def _format_reproducibility(
    summary_rf: ResultsFile,
    records_rf: ResultsFile,
) -> list[str]:
    records = records_rf.records
    total = len(records)
    clf_true = sum(1 for r in records if r.classifier_available is True)
    clf_missing = sum(1 for r in records if r.classifier_available is None)
    cal_true = sum(1 for r in records if r.calibrated is True)
    cal_missing = sum(1 for r in records if r.calibrated is None)

    def _fmt_flag(val: bool | None) -> str:
        return "not recorded" if val is None else str(val).lower()

    def _fmt_count(cnt: int, missing: int) -> str:
        if missing == total and total > 0:
            return f"{cnt}/{total} (not recorded in legacy records.json)"
        return f"{cnt}/{total}"

    return [
        f"- `config_hash`: `{summary_rf.config_hash}`",
        f"- `seed`: `{summary_rf.seed}`",
        f"- `git_commit`: `{summary_rf.git_commit or 'unknown'}`",
        f"- `summary.classifier_loaded`: `{_fmt_flag(summary_rf.classifier_loaded)}`",
        f"- `summary.calibrator_loaded`: `{_fmt_flag(summary_rf.calibrator_loaded)}`",
        f"- Runs with `classifier_available=true`: `{_fmt_count(clf_true, clf_missing)}`",
        f"- Runs with `calibrated=true`: `{_fmt_count(cal_true, cal_missing)}`",
    ]


def render_per_bucket_markdown(
    *,
    config: NeuroRouteConfig,
    summary_rf: ResultsFile,
    records_rf: ResultsFile,
) -> str:
    """Build per-bucket, component usage, and reproducibility Markdown purely from file inputs."""
    sections = [
        "# NeuroRoute Per-Bucket & Component Report",
        "",
        "## Reproducibility",
        *_format_reproducibility(summary_rf, records_rf),
        "",
        "## Per-System, Per-Bucket Results",
        *_format_per_bucket_rows(records_rf.records, config),
        "",
        "## Component Usage",
        *_format_component_usage(records_rf.records),
        "",
    ]
    return "\n".join(sections)


def generate_per_bucket_report(
    *,
    config_path: str | Path = "config.yaml",
    summary_path: str | Path = "results/summary.json",
    records_path: str | Path = "results/records.json",
    out_path: str | Path = "results/per_bucket.md",
) -> Path:
    """Read only summary.json, records.json, and config.yaml and write results/per_bucket.md."""
    config = load_config(config_path, load_dotenv_file=False)
    summary_rf = load_results_file(summary_path)
    records_rf = load_results_file(records_path)
    md = render_per_bucket_markdown(config=config, summary_rf=summary_rf, records_rf=records_rf)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate results/per_bucket.md from summary.json, records.json, and config.yaml"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--summary", default="results/summary.json")
    parser.add_argument("--records", default="results/records.json")
    parser.add_argument("--out", default="results/per_bucket.md")
    args = parser.parse_args()

    out = generate_per_bucket_report(
        config_path=args.config,
        summary_path=args.summary,
        records_path=args.records,
        out_path=args.out,
    )
    regen_cmd = (
        f"python -m bench.report --config {args.config} "
        f"--summary {args.summary} --records {args.records} --out {args.out}"
    )
    print(f"Wrote per-bucket report to {out}")
    print(f"Regenerate with: {regen_cmd}")
    print(f"Paste the contents of {out} into README.md under Benchmark Results.")


if __name__ == "__main__":
    main()
