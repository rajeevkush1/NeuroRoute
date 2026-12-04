"""Top-level NeuroRoute router orchestrating Estimate -> Plan -> Execute -> Confidence -> Escalate."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from core.config import NeuroRouteConfig
from core.storage import RunStore
from core.tracker import RunTracker, write_run_trace_json
from core.types import (
    NodeTrace,
    NodeType,
    Plan,
    Query,
    RunTrace,
    StopReason,
    SystemName,
)
from executor.clients import ClientRegistry
from executor.dag_runner import DAGExecutor
from executor.retriever import HybridRetriever
from router.confidence import SignalConfidenceScorer
from router.escalation import LadderEscalationPolicy
from router.estimator import HybridEstimator
from router.planner import DAGPlanner


def _extract_best_answer(traces: list[NodeTrace]) -> str | None:
    """Pick the most authoritative successful LLM answer across executed rounds."""
    candidates = [
        t
        for t in traces
        if t.type in {NodeType.LARGE_LLM, NodeType.SMALL_LLM}
        and t.success
        and t.output is not None
        and str(t.output).strip()
    ]
    if not candidates:
        candidates = [
            t
            for t in traces
            if t.type in {NodeType.VISION, NodeType.ASR}
            and t.success
            and t.output is not None
            and str(t.output).strip()
        ]
    if not candidates:
        return None
    # Latest successful non-speculative generation wins (escalations refine earlier drafts)
    non_spec = [c for c in candidates if not (c.meta or {}).get("speculative")]
    chosen = non_spec[-1] if non_spec else candidates[-1]
    return str(chosen.output).strip()


class NeuroRouteRouter:
    """End-to-end adaptive router implementing the Router protocol."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        system: SystemName = SystemName.NEUROROUTE,
        clients: ClientRegistry | None = None,
        retriever: HybridRetriever | None = None,
        estimator: HybridEstimator | None = None,
        planner: DAGPlanner | None = None,
        scorer: SignalConfidenceScorer | None = None,
        escalation: LadderEscalationPolicy | None = None,
        store: RunStore | None = None,
        save_to_db: bool = True,
        save_trace_json: bool = True,
        event_callback: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> None:
        self.config = config
        self.system = system
        self.clients = clients or ClientRegistry(config)
        self.retriever = retriever or HybridRetriever(config)
        self.estimator = estimator or HybridEstimator(config.estimator)
        self.planner = planner or DAGPlanner(config)
        self.scorer = scorer or SignalConfidenceScorer(
            config.confidence, min_retrieval_sim=config.retrieval.min_similarity
        )
        self.escalation = escalation or LadderEscalationPolicy(config)
        self.store = (
            store
            if store is not None
            else (RunStore(config.learning.run_log_db) if save_to_db else None)
        )
        self.save_to_db = save_to_db
        self.save_trace_json = save_trace_json
        self.event_callback = event_callback

    async def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.event_callback is None:
            return
        res = self.event_callback(event_type, data)
        if asyncio.iscoroutine(res):
            await res

    async def run(self, query: Query) -> RunTrace:
        t_start = time.perf_counter()
        trace = RunTrace(
            system=self.system,
            query=query,
            config_hash=self.config.config_hash,
        )
        tracker = RunTracker(self.config, run_id=trace.run_id)
        is_fixed_baseline = self.system in {SystemName.ALWAYS_SMALL, SystemName.ALWAYS_LARGE_RAG}
        allow_escalation = self.system in {SystemName.NEUROROUTE, SystemName.NO_ESTIMATOR}

        executor = DAGExecutor(
            self.config,
            clients=self.clients,
            retriever=self.retriever,
            tracker=tracker,
            enable_self_consistency=not is_fixed_baseline,
            event_callback=self.event_callback,
        )

        overhead_ms = 0.0
        estimate = None
        if self.system not in {
            SystemName.ALWAYS_SMALL,
            SystemName.ALWAYS_LARGE_RAG,
            SystemName.NO_ESTIMATOR,
        }:
            estimate = self.estimator.estimate(query)
            overhead_ms += estimate.estimator_latency_ms
            trace.estimate = estimate
            await self._emit("estimate", estimate.model_dump(mode="json"))

        t_plan0 = time.perf_counter()
        current_plan: Plan = self.planner.plan_for_system(self.system, query, estimate)
        overhead_ms += (time.perf_counter() - t_plan0) * 1000.0
        trace.plans.append(current_plan)
        await self._emit("plan", current_plan.model_dump(mode="json"))

        prior_traces: list[NodeTrace] = []
        stop_reason: StopReason = StopReason.CONFIDENT
        low_confidence_flag = False

        while True:
            round_traces = await executor.run(current_plan, query, prior=prior_traces)
            trace.nodes.extend(round_traces)
            prior_traces = list(trace.nodes)

            trace.totals.router_overhead_ms = round(overhead_ms, 3)
            trace.totals.wall_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            trace.recompute_totals()

            t_score0 = time.perf_counter()
            confidence = await self.scorer.score(query, round_traces)
            overhead_ms += (time.perf_counter() - t_score0) * 1000.0
            trace.confidence = confidence
            await self._emit("confidence", confidence.model_dump(mode="json"))

            if is_fixed_baseline:
                has_llm_ok = any(
                    n.type
                    in {NodeType.SMALL_LLM, NodeType.LARGE_LLM, NodeType.VISION, NodeType.ASR}
                    and n.success
                    for n in round_traces
                )
                stop_reason = StopReason.CONFIDENT if has_llm_ok else StopReason.ERROR
                break

            if not allow_escalation:
                threshold = self.escalation.threshold_for_trace(trace)
                stop_reason = (
                    StopReason.CONFIDENT
                    if confidence.value >= threshold
                    else StopReason.LADDER_EXHAUSTED
                )
                low_confidence_flag = confidence.value < threshold
                break

            t_esc0 = time.perf_counter()
            reason = self.escalation.check_stop_reason(trace, current_plan, confidence)
            if reason is not None:
                overhead_ms += (time.perf_counter() - t_esc0) * 1000.0
                stop_reason = reason
                if reason != StopReason.CONFIDENT:
                    low_confidence_flag = True
                break

            nxt = self.escalation.next_plan(trace, current_plan, confidence)
            overhead_ms += (time.perf_counter() - t_esc0) * 1000.0
            if nxt is None:
                stop_reason = StopReason.LADDER_EXHAUSTED
                low_confidence_flag = True
                break

            next_plan, esc_event = nxt
            trace.escalations.append(esc_event)
            trace.plans.append(next_plan)
            current_plan = next_plan
            await self._emit("escalation", esc_event.model_dump(mode="json"))
            await self._emit("plan", next_plan.model_dump(mode="json"))

        trace.answer = _extract_best_answer(trace.nodes)
        if trace.answer is None and stop_reason == StopReason.CONFIDENT:
            stop_reason = StopReason.ERROR
            low_confidence_flag = True

        trace.stop_reason = stop_reason
        trace.low_confidence_flag = low_confidence_flag
        trace.finished_at = datetime.now(timezone.utc)
        trace.totals.router_overhead_ms = round(overhead_ms, 3)
        trace.totals.wall_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        trace.recompute_totals()

        if self.save_to_db and self.store is not None:
            self.store.save_run(trace)
        if self.save_trace_json:
            write_run_trace_json(trace, self.config.logging.trace_dir)

        await self._emit("done", trace.model_dump(mode="json"))
        return trace
