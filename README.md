# NeuroRoute

NeuroRoute is an adaptive AI inference router that estimates query complexity, constructs a JSON-serializable execution DAG, runs independent nodes concurrently, scores confidence across multiple signals, and escalates only when confidence falls below risk-tiered thresholds—while enforcing hard caps on steps, cost, and latency.

## Pipeline

```text
Query -> Complexity Estimator -> DAG Planner -> Async Executor -> Confidence Check
      -> (Escalate | Stop) -> Answer + Structured RunTrace
```

- **Estimator (`router/estimator.py`)**: Hybrid rule + `logistic_regression` classifier producing `difficulty` in `[0, 1]`, `needs_retrieval`, `needs_tool`, `risk` (`low`/`medium`/`high`), and `budget_ms`.
- **Planner (`router/planner.py`)**: Builds JSON-serializable `Plan` DAGs (`small_llm`, `large_llm`, `retriever`, `calculator`, `verifier`), parallelizing independent Layer-0 nodes and honoring optional `max_latency_ms` / `max_cost_units`.
- **Executor (`executor/dag_runner.py`)**: Runs topological layers concurrently via `asyncio.gather`, reuses deterministic upstream traces across escalation rounds, runs self-consistency sampling with early exit after 2 agreeing samples, and records every call through `core/tracker.py`.
- **Confidence (`router/confidence.py`)**: Combines `self_consistency`, `retrieval_similarity`, `verifier_score`, and optional `logprob` with renormalized weights and optional isotonic calibration.
- **Escalation (`router/escalation.py`)**: Applies the ladder (`add_retrieval`, `upgrade_model`, `add_verifier`) until confident or capped (`max_steps`, `max_cost_units`, `max_latency_ms`).
- **Learning (`core/storage.py`, `router/learning.py`)**: Logs runs to SQLite (`results/runs.sqlite`) and refits `estimator.joblib`, `calibrator.joblib`, and validation thresholds from non-test rows.
- **Benchmark (`bench/`)**: Evaluates `always_small`, `always_large_rag`, `neuroroute`, `neuroroute_no_estimator`, and `neuroroute_no_escalation` on `data/queries.jsonl` with seeded validation/test splits (`seed=42`).
- **Dashboard (`dashboard/`)**: FastAPI + single-page UI with live SSE streaming, SVG DAG visualization, per-node cost/latency breakdown, escalation history, and real running savings vs `always_large_rag`.

## Cost Units Definition

All costs are reported in normalized `cost_units` configured in `config.yaml`:
- **1.0 `cost_unit` = 1 USD-cent-equivalent per 1K tokens** for hosted API models (e.g., Gemini `gemini-3.5-flash-lite`: `0.030` input / `0.250` output per 1K tokens).
- **Local Ollama models** (`llama3.2:3b`): assigned an estimated local GPU/electricity compute cost of `0.02` `cost_units` per 1K tokens so comparisons are never framed as "free vs paid".

## Models, APIs & Datasets Disclosed

- **Small local LLM**: Ollama `llama3.2:3b` (`http://localhost:11434`)
- **Verifier LLM**: Ollama `llama3.2:3b` (configurable in `config.yaml`; falls back to `small`)
- **Large LLM & Free-Form Benchmark Judge**: Google Gemini Developer API `gemini-3.5-flash-lite` (`GEMINI_API_KEY` from `.env`)
- **Embeddings**: `BAAI/bge-small-en-v1.5` (384-dim via local FastEmbed ONNX)
- **Dataset (`data/queries.jsonl`, `data/corpus/`)**: 40 hand-written queries (10 each across `trivial`, `retrieval`, `tool`, `high_risk`) paired with 4 hand-authored reference documents in `data/corpus/`.

## Third-party and prior work

- All NeuroRoute application code (`core/`, `router/`, `executor/`, `tools/`, `bench/`, `dashboard/`) is original work written for this project, built atop open-source libraries pinned in `requirements.txt` (`FastAPI`, `Pydantic`, `httpx`, `Qdrant Client`, `FastEmbed`, `scikit-learn`, `Matplotlib`).
- Retrieval design (`BAAI/bge-small-en-v1.5` + Qdrant dense + BM25 RRF fusion with conservative `fastembed_batch_size=4` and `onnx_threads=1`) follows standard hybrid RAG patterns referenced in `config.yaml` (`ragAPI` design notes), implemented cleanly from scratch in `executor/retriever.py`.

## Commands

```powershell
# Setup virtual environment & dependencies
pip install -r requirements.txt
Copy-Item .env.example .env

# Run tests & linters
pytest -q
ruff check . && black --check .

# Ingest local corpus into Qdrant
python -m executor.retriever --config config.yaml --corpus data/corpus

# Run benchmark (writes results/*.json and plots to results/)
python -m bench.run --config config.yaml

# Refit estimator & calibrator from non-test SQLite logs
python -m router.learning --config config.yaml

# Launch FastAPI dashboard
uvicorn dashboard.app:app --port 8000
```

## Benchmark Results

Results below come verbatim from `python -m bench.run --config config.yaml` (`config_hash: 108c94fb2053aa80`, `seed: 42`, run at `2026-12-02T17:56:20Z`) saved in [summary.json](results/summary.json) and [records.json](results/records.json), using `llama3.2:3b` (`small` and `verifier`) on local Ollama and `gemini-3.5-flash-lite` (`large` and free-form judge) via the Gemini API. Zero model fallbacks occurred across all 200 benchmark evaluations (`fallback_used = 0`).

### Held-out `test` Split (`N=28`)

| System | Graded | Accuracy | Latency p50 (ms) | Latency p95 (ms) | Avg Cost (`cost_units`) | Escalation Rate |
| --- | --- | --- | --- | --- | --- | --- |
| `neuroroute` | 28/28 (27 correct) | **96.43%** | 8513.24 | 28057.66 | **0.0188** | 0.0% |
| `always_large_rag` | 26/28 (25 correct)* | 96.15% | 1449.35 | 4506.61 | 0.0281 | 0.0% |
| `always_small` | 28/28 (19 correct) | 67.86% | 7452.29 | 20553.27 | 0.0026 | 0.0% |
| `neuroroute_no_escalation` | 28/28 (27 correct) | 96.43% | 5930.92 | 11344.31 | 0.0187 | 0.0% |
| `neuroroute_no_estimator` | 28/28 (26 correct) | 92.86% | 16397.99 | 51343.79 | 0.0122 | 28.57% |

Per-bucket `test` accuracy (`neuroroute` vs baselines):
- `trivial`: `neuroroute` `100.0%` | `always_large_rag` `100.0%` | `always_small` `100.0%`
- `tool`: `neuroroute` `100.0%` | `always_large_rag` `100.0%` | `always_small` `100.0%`
- `retrieval`: `neuroroute` `100.0%` | `always_large_rag` `100.0%` | `always_small` `0.0%`
- `high_risk`: `neuroroute` `85.71%` | `always_large_rag` `83.33%` | `always_small` `71.43%` | `neuroroute_no_estimator` `71.43%`

### `validation` Split (`N=12`)

| System | Graded | Accuracy | Latency p50 (ms) | Latency p95 (ms) | Avg Cost (`cost_units`) | Escalation Rate |
| --- | --- | --- | --- | --- | --- | --- |
| `neuroroute` | 12/12 (12 correct) | **100.0%** | 9245.36 | 22170.71 | **0.0190** | 0.0% |
| `always_large_rag` | 12/12 (12 correct) | 100.0% | 1443.09 | 1863.66 | 0.0281 | 0.0% |
| `always_small` | 12/12 (6 correct) | 50.0% | 9674.00 | 18306.75 | 0.0027 | 0.0% |
| `neuroroute_no_escalation` | 11/12 (11 correct)* | 100.0% | 7249.00 | 15552.31 | 0.0189 | 0.0% |
| `neuroroute_no_estimator` | 11/12 (10 correct)* | 90.91% | 18392.49 | 60066.15 | 0.0206 | 41.67% |

\* *Ungraded queries occurred when the external Gemini judge failed to return valid JSON on free-form answers (`always_large_rag` test: `r08`, `h06`; `neuroroute_no_escalation` validation: `h08`; `neuroroute_no_estimator` validation: `h03`) and are excluded from the `correct / graded` accuracy denominator.*

### Key Takeaways & Artifacts

- **Cost vs. Accuracy**: On the held-out `test` split, `neuroroute` achieves **96.43%** accuracy (matching/slightly exceeding `always_large_rag` at **96.15%** and +28.57 percentage points above `always_small` at **67.86%**) while reducing average inference cost by **33.1%** (`0.0188` vs `0.0281` `cost_units`).
- **Estimator Ablation**: Removing the estimator (`neuroroute_no_estimator`) routes queries through local small-model pipelines first, driving escalation rate to **28.57%** (`test`) / **41.67%** (`validation`), doubling `test` median latency (`16397.99 ms` vs `8513.24 ms`), and lowering `test` accuracy to **92.86%** (`high_risk`: `71.43%`).
- **Hardware Latency Trade-off**: Because `llama3.2:3b` (`small` and `verifier`) ran on local CPU while `gemini-3.5-flash-lite` ran on Google Cloud infrastructure, `always_large_rag` had lower wall-clock latency (`1449.35 ms` p50) than routes involving local CPU generation/verification (`8513.24 ms` p50 for `neuroroute`). Deploying the small/verifier tiers on GPU would reduce local-tier latency proportionally.
- **Calibration**: On `neuroroute`, confidence calibration measured **ECE = 0.0513** and **Brier = 0.0334** ([reliability.png](results/reliability.png)).
- **Plots**: [Pareto frontier](results/pareto.png) and [Reliability diagram](results/reliability.png).
