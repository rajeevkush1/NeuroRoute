"""Tests for learning refit script and benchmark pipeline end-to-end."""

from __future__ import annotations

from pathlib import Path

from bench.dataset import load_benchmark_dataset
from bench.grading import grade_numeric, grade_short_text
from bench.metrics import format_summary_table, load_results_file
from bench.run import run_benchmark
from core.config import NeuroRouteConfig
from core.storage import RunStore
from core.types import (
    Bucket,
    ConfidenceScore,
    ConfidenceSignals,
    Query,
    RunTrace,
    StopReason,
    SystemName,
)
from router.learning import refit_from_logs


def test_dataset_splits_and_grading(test_config: NeuroRouteConfig) -> None:
    ds = load_benchmark_dataset(test_config)
    assert len(ds) == 40
    splits = {q.split for q in ds}
    assert splits == {"validation", "test"}

    assert grade_numeric("The final value = 559.90", "559.9", 0.01) is True
    assert grade_short_text("The capital city is Paris.", "Paris") is True
    assert grade_short_text("London", "Paris") is False


def test_learning_refit_excludes_test_split(test_config: NeuroRouteConfig) -> None:
    store = RunStore(test_config.learning.run_log_db)
    for i in range(12):
        is_hard = i % 2 == 0
        q_text = (
            f"According to the contract document {i}, verify dosage medication compliance?"
            if is_hard
            else f"What is {i} plus 1?"
        )
        tr = RunTrace(
            system=SystemName.NEUROROUTE,
            query=Query(id=f"q_{i}", text=q_text),
            confidence=ConfidenceScore(
                value=0.9 if not is_hard else 0.6,
                raw_value=0.9 if not is_hard else 0.6,
                signals=ConfidenceSignals(
                    self_consistency=0.9 if not is_hard else 0.4, n_samples=2
                ),
            ),
            answer="ok",
            stop_reason=StopReason.CONFIDENT,
        )
        bucket = Bucket.HIGH_RISK.value if is_hard else Bucket.TRIVIAL.value
        split = "validation" if i < 10 else "test"
        store.save_run(tr, bucket=bucket, split=split, correct=(not is_hard))

    res = refit_from_logs(test_config, min_runs=8)
    assert res["status"] == "ok"
    assert res["n_rows"] == 10  # test split rows excluded!
    assert Path(test_config.estimator.classifier.path).exists()
    assert Path(test_config.confidence.calibration.path).exists()


async def test_benchmark_run_end_to_end(test_config: NeuroRouteConfig, monkeypatch) -> None:
    # Run a fast 4-query smoke benchmark across all 5 systems using fake clients/retriever
    from bench import run as bench_run
    from executor.clients import ClientRegistry
    from tests.conftest import FakeModelClient, FakeRetriever

    fake_small = FakeModelClient(["Paris", "Paris"], model_name="llama3.2:3b")
    fake_large = FakeModelClient(["Paris", "Paris"], model_name="gemini-3.8-flash")
    fake_ver = FakeModelClient(['{"verdict": "PASS", "score": 0.9}'], model_name="llama3.2:3b")

    monkeypatch.setattr(
        bench_run,
        "ClientRegistry",
        lambda cfg: ClientRegistry(
            cfg, overrides={"small": fake_small, "large": fake_large, "verifier": fake_ver}
        ),
    )
    monkeypatch.setattr(bench_run, "HybridRetriever", lambda cfg: FakeRetriever())

    outputs = await run_benchmark(test_config, limit=4, run_sweep=True)
    assert outputs["records"].exists()
    assert outputs["summary"].exists()
    assert outputs["sweep"].exists()
    assert outputs["pareto_plot"].exists()
    assert outputs["reliability_plot"].exists()

    summary_rf = load_results_file(outputs["summary"])
    assert summary_rf.config_hash == test_config.config_hash
    assert len(summary_rf.summaries) >= 5
    table = format_summary_table(summary_rf.summaries)
    assert "neuroroute" in table
