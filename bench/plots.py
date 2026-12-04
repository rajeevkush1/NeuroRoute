"""Pareto frontier and reliability diagram generator reading strictly from results JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.metrics import compute_calibration_stats, load_results_file, summarize_records
from core.types import SystemName, SystemSummary


def _pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return non-dominated points minimizing x (cost/latency) and maximizing y (accuracy)."""
    ordered = sorted(points, key=lambda pt: (pt[0], -pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -1.0
    for x, y in ordered:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def plot_pareto(
    summaries: list[SystemSummary],
    out_path: str | Path,
    *,
    sweep: list[dict[str, float]] | None = None,
    split: str = "test",
) -> Path:
    filtered = [s for s in summaries if s.split == split] or summaries
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = {
        SystemName.ALWAYS_SMALL.value: "#64748b",
        SystemName.ALWAYS_LARGE_RAG.value: "#dc2626",
        SystemName.NEUROROUTE.value: "#2563eb",
        SystemName.NO_ESTIMATOR.value: "#d97706",
        SystemName.NO_ESCALATION.value: "#7c3aed",
    }

    cost_pts: list[tuple[float, float]] = []
    lat_pts: list[tuple[float, float]] = []
    for s in filtered:
        c = colors.get(s.system.value, "#0f172a")
        acc_pct = s.accuracy * 100.0
        cost_pts.append((s.avg_cost_units, acc_pct))
        lat_pts.append((s.latency_p50_ms, acc_pct))

        axes[0].scatter(s.avg_cost_units, acc_pct, s=110, color=c, label=s.system.value, zorder=4)
        axes[0].annotate(
            s.system.value,
            (s.avg_cost_units, acc_pct),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

        axes[1].scatter(s.latency_p50_ms, acc_pct, s=110, color=c, label=s.system.value, zorder=4)
        axes[1].annotate(
            s.system.value,
            (s.latency_p50_ms, acc_pct),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    for ax, pts, xlabel in (
        (axes[0], cost_pts, "Average Cost (cost_units)"),
        (axes[1], lat_pts, "p50 Latency (ms)"),
    ):
        frontier = _pareto_frontier(pts)
        if len(frontier) >= 2:
            ax.plot(
                [p[0] for p in frontier],
                [p[1] for p in frontier],
                linestyle="--",
                color="#0ea5e9",
                linewidth=1.5,
                label="Pareto frontier",
                zorder=2,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(-5, 105)
        ax.grid(True, linestyle=":", alpha=0.5)

    if sweep:
        axes[0].plot(
            [row.get("avg_cost_units", 0.0) for row in sweep if "avg_cost_units" in row],
            [row.get("accuracy", 0.0) * 100.0 for row in sweep if "avg_cost_units" in row],
            color="#94a3b8",
            linestyle=":",
            marker=".",
            label="threshold sweep (val)",
        )

    axes[0].set_title(f"Accuracy vs Cost ({split})")
    axes[1].set_title(f"Accuracy vs Latency ({split})")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("NeuroRoute Pareto Trade-Offs (from results/*.json)", fontsize=12)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_reliability(
    records_path: str | Path,
    out_path: str | Path,
    *,
    system: SystemName = SystemName.NEUROROUTE,
) -> Path:
    rf = load_results_file(records_path)
    subset = [r for r in rf.records if r.system == system] or rf.records
    cal = compute_calibration_stats(subset, n_bins=10)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect calibration")

    bins = cal["bins"]
    if bins:
        confs = [b["avg_confidence"] for b in bins]
        accs = [b["accuracy"] for b in bins]
        counts = [b["count"] for b in bins]
        ax.bar(
            confs,
            accs,
            width=0.08,
            alpha=0.65,
            color="#2563eb",
            edgecolor="#1e40af",
            label="Empirical accuracy",
        )
        for x, y, cnt in zip(confs, accs, counts, strict=True):
            ax.annotate(
                f"n={cnt}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                fontsize=8,
            )

    ece_str = f"{cal['ece']:.4f}" if cal["ece"] is not None else "N/A"
    brier_str = f"{cal['brier']:.4f}" if cal["brier"] is not None else "N/A"
    ax.set_title(f"Reliability Diagram ({system.value}) — ECE={ece_str}, Brier={brier_str}")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_all_plots(
    *,
    records_path: str | Path = "results/records.json",
    summary_path: str | Path = "results/summary.json",
    sweep_path: str | Path | None = "results/sweep.json",
    out_dir: str | Path = "results",
    prefix: str = "",
) -> tuple[Path, Path]:
    out = Path(out_dir)
    if Path(summary_path).exists():
        summaries = load_results_file(summary_path).summaries
    else:
        summaries = summarize_records(load_results_file(records_path).records)

    sweep_data = None
    if sweep_path and Path(sweep_path).exists():
        sweep_data = load_results_file(sweep_path).sweep

    split = "test" if any(s.split == "test" for s in summaries) else "validation"
    pareto_path = plot_pareto(summaries, out / f"{prefix}pareto.png", sweep=sweep_data, split=split)
    rel_path = plot_reliability(records_path, out / f"{prefix}reliability.png")
    return pareto_path, rel_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate NeuroRoute Pareto & reliability plots from results JSON"
    )
    parser.add_argument("--records", default="results/records.json")
    parser.add_argument("--summary", default="results/summary.json")
    parser.add_argument("--sweep", default="results/sweep.json")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    pareto, reliability = generate_all_plots(
        records_path=args.records,
        summary_path=args.summary,
        sweep_path=args.sweep,
        out_dir=args.out_dir,
    )
    print(f"Generated {pareto} and {reliability}")


if __name__ == "__main__":
    main()
