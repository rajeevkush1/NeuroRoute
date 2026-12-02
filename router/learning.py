"""Refit estimator classifier, isotonic calibrator, and threshold from SQLite run logs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.config import NeuroRouteConfig, load_config
from core.storage import RunStore
from core.types import Bucket, Query, ResultsFile
from router.estimator import extract_features


def _is_complex_row(row: dict[str, Any]) -> int:
    """Derive binary complexity target from bucket or actual escalation/correctness telemetry."""
    bucket = row.get("bucket")
    if bucket in {Bucket.HIGH_RISK.value, Bucket.RETRIEVAL.value}:
        return 1
    if bucket == Bucket.TRIVIAL.value:
        return 0
    if int(row.get("n_escalations") or 0) > 0:
        return 1
    if row.get("correct") == 0:
        return 1
    return 0


def refit_from_logs(
    config: NeuroRouteConfig,
    *,
    db_path: str | Path | None = None,
    min_runs: int | None = None,
) -> dict[str, Any]:
    """Refit estimator classifier and isotonic calibrator strictly on non-test rows."""
    store = RunStore(db_path or config.learning.run_log_db)
    rows = store.get_training_rows(exclude_split="test")
    required = config.learning.min_runs_before_refit if min_runs is None else min_runs
    if len(rows) < required:
        return {
            "status": "skipped",
            "reason": f"need at least {required} non-test runs, found {len(rows)}",
            "n_rows": len(rows),
        }

    X: list[list[float]] = []
    y_complex: list[int] = []
    y_retrieval: list[int] = []
    y_tool: list[int] = []
    raw_confs: list[float] = []
    correct_labels: list[float] = []

    for row in rows:
        q = Query(id=row["query_id"], text=row["query_text"])
        vec, _ = extract_features(q, config.estimator)
        X.append(vec)
        y_complex.append(_is_complex_row(row))
        bucket = row.get("bucket")
        y_retrieval.append(
            1
            if bucket in {Bucket.RETRIEVAL.value, Bucket.HIGH_RISK.value}
            else int(row.get("needs_retrieval") or 0)
        )
        y_tool.append(1 if bucket == Bucket.TOOL.value else int(row.get("needs_tool") or 0))

        if (
            str(row.get("system", "")).startswith("neuroroute")
            and row.get("confidence_raw") is not None
            and row.get("correct") is not None
        ):
            raw_confs.append(float(row["confidence_raw"]))
            correct_labels.append(float(row["correct"]))

    artifact: dict[str, Any] = {}
    if len(set(y_complex)) >= 2:
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(max_iter=500, random_state=config.project.seed)),
            ]
        )
        clf.fit(X, y_complex)
        artifact["difficulty_model"] = clf

    if len(set(y_retrieval)) >= 2:
        ret_clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(max_iter=500, random_state=config.project.seed)),
            ]
        )
        ret_clf.fit(X, y_retrieval)
        artifact["needs_retrieval_model"] = ret_clf

    if len(set(y_tool)) >= 2:
        tool_clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(max_iter=500, random_state=config.project.seed)),
            ]
        )
        tool_clf.fit(X, y_tool)
        artifact["needs_tool_model"] = tool_clf

    est_path = Path(config.estimator.classifier.path)
    est_path.parent.mkdir(parents=True, exist_ok=True)
    if artifact:
        joblib.dump(artifact, est_path)

    cal_fitted = False
    cal_path = Path(config.confidence.calibration.path)
    if len(raw_confs) >= 6 and len(set(correct_labels)) >= 2:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(
            np.asarray(raw_confs, dtype=np.float64), np.asarray(correct_labels, dtype=np.float64)
        )
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(iso, cal_path)
        cal_fitted = True
    elif cal_path.exists():
        cal_path.unlink()

    # Sweep candidate thresholds on labeled rows with confidence scores
    sweep: list[dict[str, float]] = []
    labeled = [
        r for r in rows if r.get("confidence_raw") is not None and r.get("correct") is not None
    ]
    best_threshold = config.escalation.threshold
    best_score = -1e9
    for th in config.benchmark.threshold_sweep:
        if not labeled:
            continue
        would_escalate = [r for r in labeled if float(r["confidence_raw"]) < th]
        accepted = [r for r in labeled if float(r["confidence_raw"]) >= th]
        acc_accepted = (
            sum(float(r["correct"]) for r in accepted) / len(accepted) if accepted else 0.0
        )
        esc_rate = len(would_escalate) / len(labeled)
        # Utility balances accuracy of accepted queries against escalation cost overhead
        utility = acc_accepted - 0.25 * esc_rate
        sweep.append(
            {
                "threshold": float(th),
                "accepted_accuracy": round(acc_accepted, 4),
                "escalation_rate": round(esc_rate, 4),
                "utility": round(utility, 4),
            }
        )
        if utility > best_score:
            best_score = utility
            best_threshold = float(th)

    out_dir = Path(config.benchmark.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = ResultsFile(
        kind="calibration",
        config_hash=config.config_hash,
        seed=config.project.seed,
        model_versions={k: v.name for k, v in config.models.items()},
        sweep=sweep,
    )
    report_path = out_dir / "calibration_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "n_rows": len(rows),
        "n_labeled": len(labeled),
        "estimator_saved": str(est_path) if artifact else None,
        "calibrator_fitted": cal_fitted,
        "recommended_threshold": best_threshold,
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Refit NeuroRoute estimator & threshold from SQLite logs"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--db", default=None)
    parser.add_argument("--min-runs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = refit_from_logs(cfg, db_path=args.db, min_runs=args.min_runs)
    print(summary)


if __name__ == "__main__":
    main()
