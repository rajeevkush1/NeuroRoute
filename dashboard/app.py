"""FastAPI server exposing NeuroRoute query execution, SSE streaming, and run analytics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException
from fastapi import Query as FastQuery
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from core.config import NeuroRouteConfig, load_config
from core.storage import RunStore
from core.types import Query, SystemName
from executor.clients import ClientRegistry
from executor.retriever import HybridRetriever
from router.neuroroute import NeuroRouteRouter

_STATIC_DIR = Path(__file__).resolve().parent / "static"


class QueryRequest(BaseModel):
    text: str = Field(min_length=1)
    max_latency_ms: int | None = Field(default=None, gt=0)
    max_cost_units: float | None = Field(default=None, gt=0)
    compare_baseline: bool = False


def create_app(
    config_path: str | Path = "config.yaml",
    *,
    clients: ClientRegistry | None = None,
    retriever: HybridRetriever | None = None,
    store: RunStore | None = None,
) -> FastAPI:
    cfg: NeuroRouteConfig = load_config(config_path)
    run_store = store or RunStore(cfg.learning.run_log_db)
    client_reg = clients or ClientRegistry(cfg)
    ret = retriever or HybridRetriever(cfg)

    app = FastAPI(title="NeuroRoute Dashboard", version=cfg.project.version)
    app.state.config = cfg
    app.state.store = run_store
    app.state.clients = client_reg
    app.state.retriever = ret

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI missing")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/config")
    async def get_public_config() -> dict[str, Any]:
        return {
            "project": cfg.project.model_dump(mode="json"),
            "config_hash": cfg.config_hash,
            "stream_events": cfg.dashboard.stream_events,
            "demo_queries": cfg.dashboard.demo_queries,
            "models": {
                k: {
                    "node_type": v.node_type.value,
                    "provider": v.provider,
                    "name": v.name,
                    "cost_per_1k_input": v.cost_per_1k_input,
                    "cost_per_1k_output": v.cost_per_1k_output,
                }
                for k, v in cfg.models.items()
            },
            "escalation": {
                "threshold": cfg.escalation.threshold,
                "threshold_by_risk": {
                    k.value: v for k, v in cfg.escalation.threshold_by_risk.items()
                },
                "caps": cfg.escalation.caps.model_dump(mode="json"),
                "ladder": [a.value for a in cfg.escalation.ladder],
            },
        }

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        ollama_url = cfg.resolve_env(
            cfg.models["small"].base_url_env, "http://localhost:11434"
        ).rstrip("/")
        ollama_ok = False
        is_local_ollama = "localhost" in ollama_url or "127.0.0.1" in ollama_url
        try:
            async with httpx.AsyncClient(timeout=1.5, trust_env=not is_local_ollama) as hc:
                r = await hc.get(f"{ollama_url}/api/tags")
                ollama_ok = r.status_code == 200
        except Exception:  # noqa: BLE001
            ollama_ok = False

        gemini_configured = bool(cfg.resolve_env(cfg.models["large"].api_key_env, ""))
        return {
            "status": "ok",
            "ollama_reachable": ollama_ok,
            "gemini_key_configured": gemini_configured,
            "sqlite_runs": run_store.count_runs(),
        }

    @app.get("/api/runs")
    async def list_runs(limit: int = FastQuery(default=30, ge=1, le=200)) -> dict[str, Any]:
        runs = run_store.list_runs(limit=limit)
        savings = run_store.get_savings_stats()
        summary_path = Path(cfg.benchmark.output_dir) / "summary.json"
        benchmark_summary = None
        if summary_path.exists():
            try:
                benchmark_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                benchmark_summary = None
        return {
            "runs": runs,
            "savings": savings,
            "benchmark_summary": benchmark_summary,
        }

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        trace = run_store.get_run(run_id)
        if trace is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
        return trace.model_dump(mode="json")

    @app.post("/api/query")
    async def run_query(req: QueryRequest) -> dict[str, Any]:
        q = Query(
            text=req.text.strip(),
            max_latency_ms=req.max_latency_ms,
            max_cost_units=req.max_cost_units,
        )
        router = NeuroRouteRouter(
            cfg,
            system=SystemName.NEUROROUTE,
            clients=client_reg,
            retriever=ret,
            store=run_store,
            save_to_db=True,
            save_trace_json=True,
        )
        trace = await router.run(q)

        baseline_trace = None
        if req.compare_baseline:
            base_router = NeuroRouteRouter(
                cfg,
                system=SystemName.ALWAYS_LARGE_RAG,
                clients=client_reg,
                retriever=ret,
                store=run_store,
                save_to_db=True,
                save_trace_json=True,
            )
            baseline_trace = await base_router.run(q)

        return {
            "trace": trace.model_dump(mode="json"),
            "baseline": baseline_trace.model_dump(mode="json") if baseline_trace else None,
            "savings": run_store.get_savings_stats(),
        }

    @app.get("/api/query/stream")
    async def stream_query(
        text: str = FastQuery(min_length=1),
        max_latency_ms: int | None = FastQuery(default=None, gt=0),
        max_cost_units: float | None = FastQuery(default=None, gt=0),
        compare_baseline: bool = False,
    ) -> StreamingResponse:
        q = Query(
            text=text.strip(),
            max_latency_ms=max_latency_ms,
            max_cost_units=max_cost_units,
        )
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        async def _cb(event_type: str, data: dict[str, Any]) -> None:
            await queue.put((event_type, data))

        async def _runner() -> None:
            try:
                router = NeuroRouteRouter(
                    cfg,
                    system=SystemName.NEUROROUTE,
                    clients=client_reg,
                    retriever=ret,
                    store=run_store,
                    save_to_db=True,
                    save_trace_json=True,
                    event_callback=_cb,
                )
                await router.run(q)
                if compare_baseline:
                    base_router = NeuroRouteRouter(
                        cfg,
                        system=SystemName.ALWAYS_LARGE_RAG,
                        clients=client_reg,
                        retriever=ret,
                        store=run_store,
                        save_to_db=True,
                        save_trace_json=True,
                    )
                    base_trace = await base_router.run(q)
                    await queue.put(("baseline_done", base_trace.model_dump(mode="json")))
                await queue.put(("savings", run_store.get_savings_stats()))
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", {"error": f"{type(exc).__name__}: {exc}"}))
            finally:
                await queue.put(None)

        async def _event_gen() -> AsyncIterator[str]:
            task = asyncio.create_task(_runner())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    ev_type, payload = item
                    yield f"event: {ev_type}\ndata: {json.dumps(payload, default=str)}\n\n"
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    @app.get("/api/results/{filename}")
    async def get_result_artifact(filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        allowed = {"pareto.png", "reliability.png", "summary.json", "records.json", "sweep.json"}
        if filename not in allowed:
            raise HTTPException(status_code=404, detail="Artifact not found")
        target = Path(cfg.benchmark.output_dir) / filename
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"{filename} has not been generated yet")
        return FileResponse(target)

    return app


app = create_app()
