# AGENTS.md: NeuroRoute

## Project

NeuroRoute is an adaptive inference router. For each query it estimates
complexity, builds the cheapest pipeline (a DAG of models/tools), executes it,
checks confidence, and escalates only when confidence is low.
Goal: beat a fixed pipeline on cost and latency with near-equal accuracy,
proven by a reproducible benchmark.

## Hackathon constraints (hard)

- Individual project. Original work. Submission deadline: 6 Dec 2026.
- Any reused/prior code (e.g. the ragAPI retriever) must be listed in
  README.md under "Third-party and prior work". Never copy code without
  recording its source and license.
- Disclose all models, APIs and datasets used.
- Results must be real. Fabricated results = disqualification.

## Tech stack

- Python 3.11, FastAPI, pydantic v2, httpx, asyncio
- SQLite for run logs; Qdrant + FastEmbed for retrieval (reused)
- Models: small = [ollama llama3.2:3b], large = [gemini-3.5-flash-lite via Gemini API],
  verifier = [ollama llama3.2:3b]
- Pin all dependency versions in requirements.txt.

## Repo layout and ownership

Each agent edits ONLY its own folders. Cross-module changes go through the
interfaces in `core/types.py`; propose changes there, don't edit others' code.

- `core/`       shared types, config loader, cost/latency tracker
- `router/`     estimator, planner, confidence, escalation, plan cache
- `executor/`   model clients, retriever adapter, DAG runner
- `tools/`      calculator (safe), python sandbox, optional web search
- `bench/`      dataset, runners, metrics, plots
- `dashboard/`  FastAPI app + single-page UI
- `data/`       queries.jsonl, gold answers (hand-written, never generated blindly)
- `results/`    machine-generated outputs only
- `tests/`      pytest

## Core design rules

1. A plan is DATA: JSON-serializable nodes + edges (id, type, deps, params).
   Plans are logged, visualized and compared. No hidden control flow.
2. Every model/tool call records: node_id, latency_ms, tokens_in, tokens_out,
   cost_units, success/failure. Use the shared tracker; don't re-implement.
3. Escalation and termination have hard caps: max_steps, max_cost,
   max_latency_ms (from config). Log every escalation with its reason.
4. Confidence is a float in [0,1] built from named signals
   (self-consistency, retrieval similarity, verifier score). Each signal is
   logged separately so it can be analyzed.
5. All tunables (prices, thresholds, model names, caps) live in `config.yaml`.
   No magic numbers in code.
6. If a primary model fails, fall back to the local model and log it.

## Benchmark integrity (most important)

- NEVER hardcode, invent, estimate or "illustrate" benchmark numbers.
- All reported numbers must come from `python -m bench.run`, written to
  `results/*.json`. Plots, tables and README figures read ONLY from those files.
- Same dataset, same seed, same config for every system compared:
  always-small, always-large+RAG, NeuroRoute, plus ablations
  (no-estimator, no-escalation).
- Tune thresholds on a validation split; report on a held-out test split.
- If a result looks bad, report it. Do not tune on the test split.
- Record model versions, timestamp and config hash with every results file.

## Code standards

- Type hints everywhere; `ruff` and `black` clean.
- Async for model/tool calls; independent DAG nodes run in parallel.
- Small functions, docstrings explaining WHY, not what.
- Errors: catch at node level, record in the trace, never swallow silently.
- Logging via the standard `logging` module, structured JSON for run traces.

## Security

- Never hardcode API keys. Read from `.env`; commit only `.env.example`.
- Calculator/sandbox tools must not use bare `eval`/`exec`. Use an AST-based
  evaluator or a restricted subprocess with timeouts.
- Don't send private data to external APIs beyond what the benchmark needs.

## Testing and "done"

A task is done only when:

- `pytest` passes and new logic has tests.
- The relevant CLI command runs end to end and its output is shown.
- Any claimed improvement is backed by a file in `results/`.
- README or docs updated if behavior changed.

## Commands

- Install: `pip install -r requirements.txt`
- Run API: `uvicorn dashboard.app:app --port 8000`
- Benchmark: `python -m bench.run --config config.yaml`
- Tests: `pytest -q`
- Lint: `ruff check . && black --check .`

## Workflow

- Plan first: for any task over ~50 lines, write a short plan and wait for
  approval before coding.
- Small commits with clear messages. Don't rewrite files you don't own.
- When unsure about a requirement, ask. Don't guess silently.
- Do NOT add features beyond the task. Scope creep is the main schedule risk.

## Priorities if time runs short (cut from the bottom)

1. Required: 3+ components, dynamic routing, confidence, cost/latency tracking,
   auto-escalation, measured improvement vs fixed pipeline
2. Dashboard with plan graph, per-node cost/latency, escalation view
3. Pareto plot and reliability diagram
4. Learning from logs, plan cache, speculative parallelism
