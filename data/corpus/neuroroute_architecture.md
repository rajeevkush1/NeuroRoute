# NeuroRoute Architecture Specification

NeuroRoute is an adaptive inference router designed to reduce average inference cost and latency while preserving answer accuracy relative to a fixed large-model RAG pipeline.

## Pipeline Stages

1. **Complexity Estimator**: A hybrid estimator combines deterministic lexical/structural rules with an optional logistic regression classifier (`models/estimator.joblib`). It outputs `difficulty` in `[0, 1]`, `needs_retrieval`, `needs_tool`, `risk` (`low`, `medium`, `high`), and `budget_ms`.
2. **DAG Planner**: Converts the complexity estimate into a JSON-serializable directed acyclic graph (`Plan`) of `PlanNode` instances (`small_llm`, `large_llm`, `retriever`, `calculator`, `verifier`). Independent Layer-0 nodes such as `retriever` and `calculator` execute in parallel.
3. **Async Executor**: Executes topological layers concurrently via `asyncio.gather`, bounded by `max_parallel_nodes`. During self-consistency checks, the executor samples up to `max_samples = 3` candidate answers and stops early once `early_exit_agree = 2` samples agree.
4. **Confidence Scorer**: Combines available signals using renormalized weights: `self_consistency` (`0.40`), `retrieval_similarity` (`0.25`), and `verifier_score` (`0.35`), optionally calibrated with isotonic regression.
5. **Escalation Policy**: When confidence falls below the risk-tiered threshold (`low: 0.65`, `medium: 0.72`, `high: 0.85`), NeuroRoute escalates sequentially along the ladder: `add_retrieval`, `upgrade_model`, `add_verifier`. Escalation terminates immediately on `max_steps = 4`, `max_cost_units = 5.0`, or `max_latency_ms = 10000`.

## Cost Accounting

Cost is tracked in normalized `cost_units`, where 1.0 unit equals 1 USD-cent-equivalent per 1K tokens for hosted API models, plus estimated local compute cost for self-hosted Ollama models so local execution is never treated as zero-cost.
