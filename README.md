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
Copy-Item .env.example .env   # bash: cp .env.example .env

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

Run `python -m bench.run --config config.yaml` with Ollama and `GEMINI_API_KEY` configured to generate real results in `results/summary.json`, `results/records.json`, `results/pareto.png`, and `results/reliability.png`.
