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
    records_rf = load_results_file(outputs["records"])
    assert summary_rf.config_hash == test_config.config_hash
    assert summary_rf.git_commit
    assert summary_rf.classifier_loaded is False
    assert summary_rf.calibrator_loaded is False
    assert records_rf.classifier_loaded is False
    assert records_rf.calibrator_loaded is False
    assert len(summary_rf.summaries) >= 5
    table = format_summary_table(summary_rf.summaries)
    assert "neuroroute" in table


def test_loader_skips_empty_gold_with_warning(
    test_config: NeuroRouteConfig, tmp_path: Path, capsys
) -> None:
    from bench.dataset import load_benchmark_dataset, load_queries

    jsonl = tmp_path / "challenge.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                '{"id": "c1", "bucket": "trivial", "query": "Q1?", "gold": "", "gold_type": "short_text"}',
                '{"id": "c2", "bucket": "trivial", "query": "Q2?", "gold": "   ", "gold_type": "short_text"}',
                '{"id": "c3", "bucket": "trivial", "query": "Q3?", "gold": "Paris", "gold_type": "short_text"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    items = load_queries(jsonl)
    out = capsys.readouterr().out
    assert [q.id for q in items] == ["c3"]
    assert "skipping query 'c1'" in out
    assert "skipping query 'c2'" in out

    # Real data/queries_challenge.jsonl currently has empty golds and returns []
    empty_challenge = load_benchmark_dataset(test_config, challenge=True)
    assert empty_challenge == []


async def test_challenge_benchmark_writes_prefixed_outputs_only(
    test_config: NeuroRouteConfig, tmp_path: Path, monkeypatch
) -> None:
    from bench import run as bench_run
    from executor.clients import ClientRegistry
    from tests.conftest import FakeModelClient, FakeRetriever

    ch_path = tmp_path / "queries_challenge.jsonl"
    ch_path.write_text(
        '{"id": "c1", "bucket": "trivial", "query": "Capital of France?", "gold": "Paris", "gold_type": "short_text"}\n'
        '{"id": "c2", "bucket": "tool", "query": "Bat and ball problem?", "gold": "5", "gold_type": "numeric"}\n',
        encoding="utf-8",
    )
    test_config.benchmark.challenge_dataset_path = str(ch_path)

    sentinel_summary = Path(test_config.benchmark.output_dir) / "summary.json"
    sentinel_summary.parent.mkdir(parents=True, exist_ok=True)
    sentinel_summary.write_text('{"sentinel": true}', encoding="utf-8")

    fake_small = FakeModelClient(["Paris", "Paris"], model_name="llama3.2:3b")
    fake_large = FakeModelClient(["Paris", "Paris"], model_name="gemini-3.5-flash-lite")
    fake_ver = FakeModelClient(['{"verdict": "PASS", "score": 0.9}'], model_name="llama3.2:3b")
    monkeypatch.setattr(
        bench_run,
        "ClientRegistry",
        lambda cfg: ClientRegistry(
            cfg, overrides={"small": fake_small, "large": fake_large, "verifier": fake_ver}
        ),
    )
    monkeypatch.setattr(bench_run, "HybridRetriever", lambda cfg: FakeRetriever())

    outputs = await run_benchmark(test_config, challenge=True)
    assert outputs["summary"].name == "challenge_summary.json"
    assert outputs["records"].name == "challenge_records.json"
    assert outputs["pareto_plot"].name == "challenge_pareto.png"
    assert outputs["reliability_plot"].name == "challenge_reliability.png"
    assert sentinel_summary.read_text(encoding="utf-8") == '{"sentinel": true}'


def test_per_bucket_report_generation(test_config: NeuroRouteConfig, tmp_path: Path) -> None:
    import yaml

    from bench.report import generate_per_bucket_report
    from core.types import BenchRecord, NodeType, ResultsFile, SystemSummary

    cfg_path = tmp_path / "report_config.yaml"
    cfg_path.write_text(yaml.safe_dump(test_config.model_dump(mode="json")), encoding="utf-8")

    records = [
        BenchRecord(
            system=SystemName.NEUROROUTE,
            query_id="t1",
            bucket=Bucket.TRIVIAL,
            split="test",
            answer="Paris",
            correct=True,
            grading_method="exact",
            latency_ms=400.0,
            cost_units=0.002,
            confidence=0.95,
            n_escalations=0,
            stop_reason=StopReason.CONFIDENT,
            run_id="r1",
            node_types=[NodeType.SMALL_LLM],
            classifier_available=True,
            calibrated=False,
        ),
        BenchRecord(
            system=SystemName.NEUROROUTE,
            query_id="h1",
            bucket=Bucket.HIGH_RISK,
            split="test",
            answer="Consult physician.",
            correct=True,
            grading_method="llm_judge",
            latency_ms=8000.0,
            cost_units=0.03,
            confidence=0.90,
            n_escalations=1,
            stop_reason=StopReason.CONFIDENT,
            run_id="r2",
            node_types=[NodeType.RETRIEVER, NodeType.LARGE_LLM, NodeType.VERIFIER, NodeType.VISION],
            classifier_available=True,
            calibrated=True,
        ),
    ]
    summary_rf = ResultsFile(
        kind="summary",
        config_hash=test_config.config_hash,
        seed=test_config.project.seed,
        git_commit="abc1234",
        model_versions={"small": "llama3.2:3b"},
        summaries=[
            SystemSummary(
                system=SystemName.NEUROROUTE,
                split="test",
                n=2,
                accuracy=1.0,
                latency_p50_ms=4200.0,
                latency_p95_ms=7620.0,
                avg_cost_units=0.016,
                escalation_rate=0.5,
            )
        ],
        classifier_loaded=True,
        calibrator_loaded=True,
    )
    records_rf = ResultsFile(
        kind="records",
        config_hash=test_config.config_hash,
        seed=test_config.project.seed,
        git_commit="abc1234",
        model_versions={"small": "llama3.2:3b"},
        records=records,
        classifier_loaded=True,
        calibrator_loaded=True,
    )
    summary_p = tmp_path / "summary.json"
    records_p = tmp_path / "records.json"
    out_p = tmp_path / "per_bucket.md"
    summary_p.write_text(summary_rf.model_dump_json(), encoding="utf-8")
    records_p.write_text(records_rf.model_dump_json(), encoding="utf-8")

    generated = generate_per_bucket_report(
        config_path=cfg_path,
        summary_path=summary_p,
        records_path=records_p,
        out_path=out_p,
    )
    text = generated.read_text(encoding="utf-8")
    assert "| test | neuroroute | trivial | 1/1 | 100.00% | 400.00 | 800 | met |" in text
    assert "| test | neuroroute | high_risk | 1/1 | 100.00% | 8000.00 | 6000 | missed |" in text
    assert "| `vision` | 1 |" in text
    assert "| `verifier` | 1 |" in text
    assert "Runs with `classifier_available=true`: `2/2`" in text
    assert "Runs with `calibrated=true`: `1/2`" in text


async def test_llm_judge_parsing_word_boundaries_and_non_greedy_json() -> None:
    from bench.grading import grade_with_llm_judge
    from core.types import BenchQuery
    from tests.conftest import FakeModelClient

    q = BenchQuery(
        id="g1",
        bucket=Bucket.HIGH_RISK,
        query="Test question?",
        gold="Reference answer",
        gold_type="free_form",
    )

    assert await grade_with_llm_judge(q, "ans", FakeModelClient(["This answer is incorrect."])) == (
        False,
        "llm_judge",
    )
    assert await grade_with_llm_judge(q, "ans", FakeModelClient(["This is not correct."])) == (
        False,
        "llm_judge",
    )
    assert await grade_with_llm_judge(
        q,
        "ans",
        FakeModelClient(['{"correct": true, "reason": "ok"} trailing {ignored}']),
    ) == (True, "llm_judge")
    assert await grade_with_llm_judge(
        q,
        "ans",
        FakeModelClient(['{"correct": false, "reason": "mismatch"}']),
    ) == (False, "llm_judge")
    assert await grade_with_llm_judge(
        q, "ans", FakeModelClient(["asdf ### unparseable response 999"])
    ) == (None, None)


def test_export_spot_check_seeded_and_stratified(tmp_path: Path) -> None:
    import json

    from bench.grading import export_spot_check
    from core.types import BenchQuery, BenchRecord

    systems = [SystemName.ALWAYS_SMALL, SystemName.ALWAYS_LARGE_RAG, SystemName.NEUROROUTE]
    buckets = [Bucket.TRIVIAL, Bucket.RETRIEVAL, Bucket.TOOL, Bucket.HIGH_RISK]
    records: list[BenchRecord] = []
    qmap: dict[str, BenchQuery] = {}
    for b in buckets:
        for idx in range(3):
            qid = f"{b.value}_{idx}"
            qmap[qid] = BenchQuery(
                id=qid,
                bucket=b,
                query=f"Q {qid}",
                gold="G",
                gold_type=(
                    "free_form" if b in {Bucket.HIGH_RISK, Bucket.RETRIEVAL} else "short_text"
                ),
            )
            for s in systems:
                records.append(
                    BenchRecord(
                        system=s,
                        query_id=qid,
                        bucket=b,
                        split="test",
                        answer="A",
                        correct=True,
                        grading_method="exact",
                        latency_ms=10.0,
                        cost_units=0.01,
                        run_id=f"{s.value}_{qid}",
                    )
                )

    out1 = tmp_path / "spot1.jsonl"
    out2 = tmp_path / "spot2.jsonl"
    export_spot_check(records, qmap, out1, limit=12, seed=42)
    export_spot_check(records, qmap, out2, limit=12, seed=99)

    rows1 = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines()]
    rows2 = [json.loads(line) for line in out2.read_text(encoding="utf-8").splitlines()]
    assert len(rows1) == 12
    assert {r["system"] for r in rows1} == {s.value for s in systems}
    assert [(r["system"], r["query_id"]) for r in rows1] != [
        (r["system"], r["query_id"]) for r in rows2
    ]


def test_learning_calibration_report_metadata_and_unknown_git(
    test_config: NeuroRouteConfig, monkeypatch
) -> None:
    import json

    from router import learning as learning_mod

    store = RunStore(test_config.learning.run_log_db)
    for i in range(12):
        is_hard = i % 2 == 0
        tr = RunTrace(
            system=SystemName.NEUROROUTE,
            query=Query(
                id=f"c_{i}",
                text=(
                    f"According to contract document {i}, verify medication dosage?"
                    if is_hard
                    else f"What is {i} plus 1?"
                ),
            ),
            confidence=ConfidenceScore(
                value=0.92 if not is_hard else 0.55,
                raw_value=0.88 if not is_hard else 0.52,
                signals=ConfidenceSignals(
                    self_consistency=0.9 if not is_hard else 0.3, n_samples=2
                ),
            ),
            answer="ok",
            stop_reason=StopReason.CONFIDENT,
        )
        store.save_run(
            tr,
            bucket=Bucket.HIGH_RISK.value if is_hard else Bucket.TRIVIAL.value,
            split="validation",
            correct=(not is_hard),
        )

    monkeypatch.setattr(learning_mod, "git_commit_or_unknown", lambda: "unknown")
    res = learning_mod.refit_from_logs(test_config, min_runs=8)
    assert res["confidence_field_used"] == "calibrated"
    assert res["classifier_loaded"] is True
    assert res["calibrator_loaded"] is True

    report_data = json.loads(Path(res["report_path"]).read_text(encoding="utf-8"))
    assert report_data["config_hash"] == test_config.config_hash
    assert report_data["git_commit"] == "unknown"
    assert report_data["model_versions"] == {k: v.name for k, v in test_config.models.items()}
    assert report_data["confidence_field_used"] == "calibrated"
    assert report_data["recommended_threshold"] == res["recommended_threshold"]
    assert report_data["classifier_loaded"] is True
    assert report_data["calibrator_loaded"] is True
