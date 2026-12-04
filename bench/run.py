"""Reproducible benchmark CLI (`python -m bench.run --config config.yaml`).

Runs all configured baseline and NeuroRoute systems under identical dataset,
seed, and config, saving structured ResultsFile outputs in results/.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from bench.dataset import load_benchmark_dataset
from bench.grading import export_spot_check, grade_answer
from bench.metrics import format_summary_table, summarize_records
from bench.plots import generate_all_plots
from core.config import NeuroRouteConfig, git_commit_or_unknown, load_config
from core.storage import RunStore
from core.types import BenchQuery, BenchRecord, NodeType, Query, ResultsFile, RunTrace, SystemName
from executor.clients import ClientRegistry, ResilientModelClient
from executor.retriever import HybridRetriever, load_corpus_chunks
from router.confidence import SignalConfidenceScorer
from router.estimator import HybridEstimator
from router.neuroroute import NeuroRouteRouter

logger = logging.getLogger("neuroroute.bench")


def _record_node_types(trace: RunTrace) -> list[NodeType]:
    seen: list[NodeType] = []
    for n in trace.nodes:
        if n.type not in seen:
            seen.append(n.type)
    return seen


async def run_benchmark(
    config: NeuroRouteConfig,
    *,
    split_filter: str = "all",
    limit: int | None = None,
    run_sweep: bool = False,
    ingest_dir: str | Path = "data/corpus",
    challenge: bool = False,
) -> dict[str, Path]:
    is_challenge = challenge or config.benchmark.escalation_challenge
    prefix = "challenge_" if is_challenge else ""

    all_queries = load_benchmark_dataset(config, challenge=is_challenge)
    if split_filter in {"validation", "test"}:
        queries = [q for q in all_queries if q.split == split_filter]
    else:
        queries = all_queries
    if limit is not None:
        queries = queries[:limit]
    if not queries:
        print(
            "[bench] No queries with non-empty gold available to evaluate; skipping run.",
            flush=True,
        )
        return {}

    retriever = HybridRetriever(config)
    corpus_chunks = load_corpus_chunks(ingest_dir)
    if corpus_chunks:
        retriever.ingest_documents(corpus_chunks)

    clients = ClientRegistry(config)
    store = RunStore(config.learning.run_log_db)
    shared_estimator = HybridEstimator(config.estimator)
    shared_scorer = SignalConfidenceScorer(
        config.confidence, min_retrieval_sim=config.retrieval.min_similarity
    )
    classifier_loaded = shared_estimator.classifier_loaded
    calibrator_loaded = shared_scorer.calibrator_loaded
    logger.info(
        "benchmark_models_loaded classifier_loaded=%s calibrator_loaded=%s",
        classifier_loaded,
        calibrator_loaded,
    )
    judge_client = None
    if config.benchmark.grading.llm_judge.enabled:
        judge_key = config.benchmark.grading.llm_judge.model
        if judge_key in config.models:
            # Never fall back judge onto local CPU small model on transient API spikes
            judge_client = ResilientModelClient(
                clients.raw(judge_key),
                config.models[judge_key],
                retries=4,
                backoff_s=2.0,
                fallback_on_error=False,
            )

    systems = list(config.benchmark.systems) + list(config.benchmark.ablations)
    sem = asyncio.Semaphore(config.benchmark.concurrency)
    records: list[BenchRecord] = []

    async def _eval_one(system: SystemName, bq: BenchQuery) -> BenchRecord:
        async with sem:
            router = NeuroRouteRouter(
                config,
                system=system,
                clients=clients,
                retriever=retriever,
                estimator=shared_estimator,
                scorer=shared_scorer,
                store=store,
                save_to_db=True,
                save_trace_json=True,
            )
            q = Query(id=bq.id, text=bq.query)
            trace = await router.run(q)
            correct, method = await grade_answer(bq, trace.answer, config, judge_client)
            store.update_label(
                trace.run_id,
                bucket=bq.bucket.value,
                split=bq.split,
                correct=correct,
            )
            return BenchRecord(
                system=system,
                query_id=bq.id,
                bucket=bq.bucket,
                split=bq.split or "test",
                answer=trace.answer,
                correct=correct,
                grading_method=method,
                latency_ms=trace.totals.latency_ms,
                cost_units=trace.totals.cost_units,
                confidence=trace.confidence.value if trace.confidence else None,
                n_escalations=trace.totals.n_escalations,
                stop_reason=trace.stop_reason,
                run_id=trace.run_id,
                node_types=_record_node_types(trace),
                classifier_available=(
                    bool(trace.estimate.signals.get("classifier_available"))
                    if trace.estimate
                    else False
                ),
                calibrated=bool(trace.confidence.calibrated) if trace.confidence else False,
            )

    for _repeat in range(config.benchmark.repeats):
        for sys_name in systems:
            total = len(queries)
            print(f"[bench] Running system={sys_name.value} on {total} queries...", flush=True)
            done = 0

            async def _tracked(
                idx: int, bq: BenchQuery, _sys: SystemName = sys_name, _total: int = total
            ) -> BenchRecord:
                nonlocal done
                rec = await _eval_one(_sys, bq)
                done += 1
                if done % 5 == 0 or done == _total:
                    print(
                        f"[bench] {_sys.value}: {done}/{_total} ({bq.id} ok={rec.correct})",
                        flush=True,
                    )
                return rec

            tasks = [_tracked(i, bq) for i, bq in enumerate(queries, start=1)]
            batch = await asyncio.gather(*tasks)
            records.extend(batch)
            print(f"[bench] Finished system={sys_name.value}", flush=True)

    out_dir = Path(config.benchmark.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_versions = {k: v.name for k, v in config.models.items()}
    git_hash = git_commit_or_unknown()

    records_file = ResultsFile(
        kind="records",
        config_hash=config.config_hash,
        seed=config.project.seed,
        git_commit=git_hash,
        model_versions=model_versions,
        classifier_loaded=classifier_loaded,
        calibrator_loaded=calibrator_loaded,
        records=records,
    )
    records_path = out_dir / f"{prefix}records.json"
    records_path.write_text(records_file.model_dump_json(indent=2), encoding="utf-8")

    summaries = summarize_records(records)
    summary_file = ResultsFile(
        kind="summary",
        config_hash=config.config_hash,
        seed=config.project.seed,
        git_commit=git_hash,
        model_versions=model_versions,
        classifier_loaded=classifier_loaded,
        calibrator_loaded=calibrator_loaded,
        summaries=summaries,
    )
    summary_path = out_dir / f"{prefix}summary.json"
    summary_path.write_text(summary_file.model_dump_json(indent=2), encoding="utf-8")

    outputs: dict[str, Path] = {
        "records": records_path,
        "summary": summary_path,
    }

    spot_path = export_spot_check(
        records,
        {q.id: q for q in queries},
        out_dir / f"{prefix}spot_check.jsonl",
        limit=config.benchmark.grading.llm_judge.manual_spot_check_n,
        seed=config.project.seed,
    )
    if spot_path:
        outputs["spot_check"] = spot_path

    # Validation-only threshold sweep (never tune on test split)
    if run_sweep:
        val_queries = [q for q in all_queries if q.split == "validation"]
        if limit is not None:
            val_queries = val_queries[:limit]
        sweep_rows: list[dict[str, float]] = []
        for th in config.benchmark.threshold_sweep:
            swept_cfg = config.model_copy(deep=True)
            swept_cfg.escalation.threshold = th
            swept_cfg.escalation.threshold_by_risk = {
                k: th for k in swept_cfg.escalation.threshold_by_risk
            }
            val_records: list[BenchRecord] = []
            for bq in val_queries:
                router = NeuroRouteRouter(
                    swept_cfg,
                    system=SystemName.NEUROROUTE,
                    clients=clients,
                    retriever=retriever,
                    estimator=shared_estimator,
                    scorer=shared_scorer,
                    save_to_db=False,
                    save_trace_json=False,
                )
                tr = await router.run(Query(id=bq.id, text=bq.query))
                corr, method = await grade_answer(bq, tr.answer, swept_cfg, judge_client)
                val_records.append(
                    BenchRecord(
                        system=SystemName.NEUROROUTE,
                        query_id=bq.id,
                        bucket=bq.bucket,
                        split="validation",
                        answer=tr.answer,
                        correct=corr,
                        grading_method=method,
                        latency_ms=tr.totals.latency_ms,
                        cost_units=tr.totals.cost_units,
                        confidence=tr.confidence.value if tr.confidence else None,
                        n_escalations=tr.totals.n_escalations,
                        stop_reason=tr.stop_reason,
                        run_id=tr.run_id,
                        node_types=_record_node_types(tr),
                        classifier_available=(
                            bool(tr.estimate.signals.get("classifier_available"))
                            if tr.estimate
                            else False
                        ),
                        calibrated=bool(tr.confidence.calibrated) if tr.confidence else False,
                    )
                )
            val_sum = summarize_records(val_records)
            if val_sum:
                sweep_rows.append(
                    {
                        "threshold": float(th),
                        "accuracy": val_sum[0].accuracy,
                        "avg_cost_units": val_sum[0].avg_cost_units,
                        "latency_p50_ms": val_sum[0].latency_p50_ms,
                        "escalation_rate": val_sum[0].escalation_rate,
                    }
                )
        sweep_file = ResultsFile(
            kind="sweep",
            config_hash=config.config_hash,
            seed=config.project.seed,
            git_commit=git_hash,
            model_versions=model_versions,
            classifier_loaded=classifier_loaded,
            calibrator_loaded=calibrator_loaded,
            sweep=sweep_rows,
        )
        sweep_path = out_dir / f"{prefix}sweep.json"
        sweep_path.write_text(sweep_file.model_dump_json(indent=2), encoding="utf-8")
        outputs["sweep"] = sweep_path

    pareto_p, rel_p = generate_all_plots(
        records_path=records_path,
        summary_path=summary_path,
        sweep_path=outputs.get("sweep"),
        out_dir=out_dir,
        prefix=prefix,
    )
    outputs["pareto_plot"] = pareto_p
    outputs["reliability_plot"] = rel_p

    print("\n" + format_summary_table(summaries) + "\n")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroRoute reproducible benchmark")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", choices=["all", "validation", "test"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--challenge", action="store_true")
    parser.add_argument("--corpus", default="data/corpus")
    args = parser.parse_args()

    cfg = load_config(args.config)
    outputs = asyncio.run(
        run_benchmark(
            cfg,
            split_filter=args.split,
            limit=args.limit,
            run_sweep=args.sweep,
            ingest_dir=args.corpus,
            challenge=args.challenge,
        )
    )
    for k, v in outputs.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
