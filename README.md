# NeuroRoute

NeuroRoute is an adaptive AI inference router that estimates query complexity, constructs a JSON-serializable execution DAG, runs independent nodes concurrently, scores confidence across multiple signals, and escalates only when confidence falls below risk-tiered thresholds—while enforcing hard caps on steps, cost, and latency.

## Pipeline

```text
Query -> Complexity Estimator -> DAG Planner -> Async Executor -> Confidence Check
      -> (Escalate | Stop) -> Answer + Structured RunTrace
```

- **Estimator (`router/estimator.py`)**: Hybrid rule + `logistic_regression` classifier producing `difficulty` in `[0, 1]`, `needs_retrieval`, `needs_tool`, `needs_vision`, `needs_audio`, `risk` (`low`/`medium`/`high`), and `budget_ms`.
- **Planner (`router/planner.py`)**: Builds JSON-serializable `Plan` DAGs (`small_llm`, `large_llm`, `retriever`, `calculator`, `verifier`, `vision`, `asr`), parallelizing independent Layer-0 nodes and honoring optional `max_latency_ms` / `max_cost_units`.
- **Executor (`executor/dag_runner.py`)**: Runs topological layers concurrently via `asyncio.gather`, reuses deterministic upstream traces across escalation rounds, runs self-consistency sampling with early exit after 2 agreeing samples, and records every call through `core/tracker.py`.
- **Confidence (`router/confidence.py`)**: Combines `self_consistency`, `retrieval_similarity`, `verifier_score`, and optional `logprob` with renormalized weights and optional isotonic calibration.
- **Escalation (`router/escalation.py`)**: Applies the ladder (`add_retrieval`, `upgrade_model`, `add_verifier`) until confident or capped (`max_steps`, `max_cost_units`, `max_latency_ms`).
- **Learning (`core/storage.py`, `router/learning.py`)**: Logs runs to SQLite (`results/runs.sqlite`) and refits `estimator.joblib`, `calibrator.joblib`, and recommended threshold from non-test rows (`results/calibration_report.json`).
- **Benchmark (`bench/`)**: Evaluates `always_small`, `always_large_rag`, `neuroroute`, `neuroroute_no_estimator`, and `neuroroute_no_escalation` on `data/queries.jsonl` with seeded validation/test splits (`seed=42`).
- **Dashboard (`dashboard/`)**: FastAPI + single-page UI with live SSE streaming, SVG DAG visualization, per-node cost/latency breakdown, escalation history, multipart image/audio uploads on `/api/query`, optional `DASHBOARD_API_TOKEN` bearer auth, and running savings vs `always_large_rag`.

## Vision & Audio Support

- Queries with an attached image (`Query.image_path`, or multipart `image` PNG/JPEG upload on `POST /api/query`) trigger `needs_vision=true` and plan `[vision, small_llm]` or `[vision, large_llm]` depending on complexity/risk and request budgets.
- Queries with an attached audio file (`Query.audio_path`, or multipart `audio` upload on `POST /api/query`) trigger `needs_audio=true` and plan `[asr, small_llm]` or `[asr, large_llm]`.
- Both `vision` and `asr` nodes invoke `GeminiClient` (`gemini-3.5-flash-lite` configured in `config.yaml`) using base64 `inline_data` with `x-goog-api-key` authentication, fall back cleanly on error, and record per-node latency, tokens, and cost through `RunTracker`. Dashboard uploads are size-limited and written to a temporary directory deleted immediately after the run finishes.

## Cost Units Definition

All costs are reported in normalized `cost_units` configured in `config.yaml`:

- **1.0 `cost_unit` = 1 USD-cent-equivalent per 1K tokens** for hosted API models (e.g., Gemini `gemini-3.5-flash-lite`: `0.030` input / `0.250` output per 1K tokens).
- **Local Ollama models** (`llama3.2:3b`): assigned an estimated local GPU/electricity compute cost of `0.02` `cost_units` per 1K tokens so comparisons are never framed as "free vs paid".

## Models, APIs & Datasets Disclosed

- **Small local LLM**: Ollama `llama3.2:3b` (`http://localhost:11434`)
- **Verifier LLM**: Ollama `llama3.2:3b` (configurable in `config.yaml`; falls back to `small`)
- **Large, Vision & ASR LLM + Free-Form Judge**: Google Gemini Developer API `gemini-3.5-flash-lite` (`GEMINI_API_KEY` from `.env`)
- **Embeddings**: `BAAI/bge-small-en-v1.5` (384-dim via local FastEmbed ONNX)
- **Dataset (`data/queries.jsonl`, `data/queries_challenge.jsonl`, `data/corpus/`)**: 40 hand-written queries (10 each across `trivial`, `retrieval`, `tool`, `high_risk`) plus 12 escalation challenge candidate queries (`gold: ""` until hand-labeled), paired with 4 hand-authored reference documents in `data/corpus/`.

## Third-party and prior work

<!-- TODO: Complete license/attribution review before submission. -->
**TODO (by author):** Verify and list all reused libraries, models, datasets, and prior-work references (`ragAPI` retrieval design notes, pinned `requirements.txt` packages, embedding/LLM licenses, and API terms) here before submission.

## Setup & Commands

```powershell
# Setup virtual environment & dependencies
pip install -r requirements.txt
Copy-Item .env.example .env   # bash: cp .env.example .env

# Run tests & linters
pytest -q
ruff check . && black --check .

# Launch FastAPI dashboard
uvicorn dashboard.app:app --port 8000
```

## Challenge Set (`escalation_challenge`)

`data/queries_challenge.jsonl` contains 12 candidate queries (multi-step reasoning, ambiguous phrasing, keyword-free corpus questions, and multi-part prompts) designed to appear easy to the rules estimator while testing 3B-model escalation. `data/queries.jsonl` is left untouched so validation/test splits remain reproducible.

1. Fill in and hand-verify non-empty `"gold"` answers in `data/queries_challenge.jsonl` (rows with empty `"gold"` are skipped with a warning by the dataset loader).
2. Run the isolated challenge benchmark (writes only `results/challenge_*.json` and `results/challenge_*.png`, never overwriting `summary.json` or `records.json`):
   ```bash
   python -m bench.run --config config.yaml --challenge
   ```

## Reproducing Results

Run commands in this exact order (ingest -> benchmark -> validation-only learning refit -> final benchmark -> report):

```bash
python -m executor.retriever --config config.yaml --corpus data/corpus
python -m bench.run --config config.yaml
python -m router.learning --config config.yaml
python -m bench.run --config config.yaml
python -m bench.report --config config.yaml --summary results/summary.json --records results/records.json --out results/per_bucket.md
```

Note: `router.learning` writes the recommended threshold to `results/calibration_report.json` without auto-editing `config.yaml`.

## Benchmark Results

<!-- TODO: Paste generated summary and results/per_bucket.md output after final run. -->
**TODO (by author):** After running the reproduction pipeline above, paste the generated Markdown tables from `results/per_bucket.md` and plot links (`results/pareto.png`, `results/reliability.png`) here.

## Known Limitations

- **Multimodal evaluation & audio scope**: While Gemini `vision` and `asr` nodes work end-to-end via `POST /api/query` and `DAGExecutor`, `data/queries.jsonl` contains text-only queries (no multimodal benchmark accuracy figures yet), audio/image uploads do not use the SSE `/api/query/stream` GET endpoint, and no offline local Whisper model is bundled (`asr` relies on the Gemini API).
- **Local CPU latency**: Running `llama3.2:3b` via Ollama on CPU is slower per token than hosted `gemini-3.5-flash-lite`, so NeuroRoute trades lower API `cost_units` for higher local CPU wall-clock latency when routing to `small_llm` or `verifier`.
- **Small sample size (`N=40`)**: The core benchmark contains 40 hand-written queries (12 validation / 28 test), so single-query judge differences shift percentages by several points; `benchmark.repeats` defaults to `1` to conserve local CPU/API quota.
