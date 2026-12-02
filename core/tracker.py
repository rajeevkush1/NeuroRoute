"""Shared cost, latency, and structured JSON run trace tracking.

Every model, retriever, and tool call routes through RunTracker so accounting
cannot drift across modules.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from core.config import ModelConfig, NeuroRouteConfig
from core.types import NodeTrace, NodeType, RunTrace


class JsonLogFormatter(logging.Formatter):
    """Formats standard Python log records as single-line JSON for trace analysis."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra_data = getattr(record, "structured", None)
        if isinstance(extra_data, dict):
            payload["data"] = extra_data
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(config: NeuroRouteConfig) -> logging.Logger:
    """Configure root neuroroute logger according to config.yaml."""
    logger = logging.getLogger("neuroroute")
    level = getattr(logging, config.logging.level.upper(), logging.INFO)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        if config.logging.format == "json":
            handler.setFormatter(JsonLogFormatter())
        else:
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
        logger.addHandler(handler)
    return logger


def compute_model_cost(model_cfg: ModelConfig, tokens_in: int, tokens_out: int) -> float:
    """Compute normalized cost_units using per-1K token prices from config."""
    in_cost = (max(0, tokens_in) / 1000.0) * model_cfg.cost_per_1k_input
    out_cost = (max(0, tokens_out) / 1000.0) * model_cfg.cost_per_1k_output
    return round(in_cost + out_cost, 6)


def make_preview(text: str | None, max_chars: int) -> str | None:
    if text is None:
        return None
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)] + "..."


class RunTracker:
    """Thread/async-safe recorder for per-node execution telemetry."""

    def __init__(self, config: NeuroRouteConfig, *, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id
        self.traces: list[NodeTrace] = []
        self._lock = asyncio.Lock()
        self.logger = configure_logging(config)

    async def record_call(
        self,
        *,
        node_id: str,
        plan_id: str,
        node_type: NodeType,
        call: Callable[[], Awaitable[dict[str, Any]]],
        model_name: str | None = None,
        cost_fn: Callable[[int, int], float] | None = None,
        fixed_cost: float = 0.0,
    ) -> NodeTrace:
        """Execute an async node function, time it, compute cost, and record a NodeTrace.

        Exceptions are caught at the node boundary and recorded on the trace so
        parallel DAG branches and fallbacks can inspect errors cleanly.
        """
        started_at = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        success = True
        error: str | None = None
        tokens_in = 0
        tokens_out = 0
        resolved_model = model_name
        fallback_used = False
        raw_output: Any = None
        preview_text: str | None = None
        meta: dict[str, Any] = {}

        try:
            result = await call()
            tokens_in = int(result.get("tokens_in", 0) or 0)
            tokens_out = int(result.get("tokens_out", 0) or 0)
            resolved_model = result.get("model_name", model_name)
            fallback_used = bool(result.get("fallback_used", False))
            raw_output = result.get("output")
            preview_text = result.get("preview")
            if preview_text is None and raw_output is not None:
                preview_text = str(raw_output)
            meta = dict(result.get("meta") or {})
            if "ok" in result and not result["ok"]:
                success = False
                error = result.get("error") or "node reported failure"
        except Exception as exc:  # noqa: BLE001 - intentional node-level boundary
            success = False
            error = f"{type(exc).__name__}: {exc}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if cost_fn is not None:
            cost_units = cost_fn(tokens_in, tokens_out)
        else:
            cost_units = round(float(fixed_cost), 6)

        # If a fallback model ran (e.g. large -> small), cost should reflect actual fallback pricing
        if fallback_used and "fallback_cost_units" in meta:
            cost_units = round(float(meta["fallback_cost_units"]), 6)

        preview = make_preview(preview_text, self.config.executor.output_preview_chars)
        stored_output = raw_output if self.config.executor.record_outputs else None

        trace = NodeTrace(
            node_id=node_id,
            plan_id=plan_id,
            type=node_type,
            model_name=resolved_model,
            started_at=started_at,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_units=cost_units,
            success=success,
            error=error,
            fallback_used=fallback_used,
            output_preview=preview,
            output=stored_output,
            meta=meta,
        )

        async with self._lock:
            self.traces.append(trace)

        self.logger.info(
            "node_executed",
            extra={
                "structured": {
                    "run_id": self.run_id,
                    "plan_id": plan_id,
                    "node_id": node_id,
                    "type": node_type.value,
                    "model_name": resolved_model,
                    "latency_ms": latency_ms,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "cost_units": cost_units,
                    "success": success,
                    "fallback_used": fallback_used,
                    "error": error,
                }
            },
        )
        return trace

    async def append_reused(self, prior_trace: NodeTrace, new_plan_id: str) -> NodeTrace:
        """Record a zero-cost reused trace reference when an escalation preserves an upstream node."""
        reused = prior_trace.model_copy(
            update={
                "plan_id": new_plan_id,
                "latency_ms": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_units": 0.0,
                "meta": {**prior_trace.meta, "reused_from_plan": prior_trace.plan_id},
            }
        )
        async with self._lock:
            self.traces.append(reused)
        return reused


def write_run_trace_json(trace: RunTrace, trace_dir: str | Path) -> Path:
    """Persist structured JSON run trace to trace_dir/<run_id>.json."""
    out_dir = Path(trace_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{trace.run_id}.json"
    out_path.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    return out_path
