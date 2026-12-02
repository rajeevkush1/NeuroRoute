"""Threshold-based escalation policy with hard caps and structured decision logging."""

from __future__ import annotations

from core.config import NeuroRouteConfig
from core.types import (
    ConfidenceScore,
    EscalationAction,
    EscalationEvent,
    NodeType,
    Plan,
    PlanNode,
    Risk,
    RunTrace,
    StopReason,
)


class LadderEscalationPolicy:
    """Escalates low-confidence plans along config.escalation.ladder until confident or capped."""

    def __init__(self, config: NeuroRouteConfig) -> None:
        self.config = config
        self.ecfg = config.escalation

    def threshold_for_trace(self, trace: RunTrace) -> float:
        risk = trace.estimate.risk if trace.estimate else Risk.LOW
        return self.ecfg.threshold_by_risk.get(risk, self.ecfg.threshold)

    def _effective_caps(self, trace: RunTrace) -> tuple[int, float, float]:
        max_steps = self.ecfg.caps.max_steps
        max_cost = self.ecfg.caps.max_cost_units
        max_lat = float(self.ecfg.caps.max_latency_ms)

        if trace.query.max_cost_units is not None:
            max_cost = min(max_cost, trace.query.max_cost_units)
        if trace.query.max_latency_ms is not None:
            max_lat = min(max_lat, float(trace.query.max_latency_ms))
        return max_steps, max_cost, max_lat

    def check_stop_reason(
        self, trace: RunTrace, current: Plan, confidence: ConfidenceScore
    ) -> StopReason | None:
        """Return StopReason if escalation must stop, or None if another step is allowed."""
        threshold = self.threshold_for_trace(trace)
        if confidence.value >= threshold:
            return StopReason.CONFIDENT

        max_steps, max_cost, max_lat = self._effective_caps(trace)
        if len(trace.escalations) >= max_steps:
            return StopReason.MAX_STEPS
        if trace.totals.cost_units >= max_cost:
            return StopReason.MAX_COST
        if trace.totals.latency_ms >= max_lat:
            return StopReason.MAX_LATENCY

        if self._pick_next_action(current) is None:
            return StopReason.LADDER_EXHAUSTED
        return None

    def _pick_next_action(self, current: Plan) -> EscalationAction | None:
        types = {n.type for n in current.nodes}
        for action in self.ecfg.ladder:
            if action == EscalationAction.ADD_RETRIEVAL and NodeType.RETRIEVER not in types:
                return action
            if action == EscalationAction.UPGRADE_MODEL and NodeType.SMALL_LLM in types:
                return action
            if action == EscalationAction.ADD_VERIFIER and NodeType.VERIFIER not in types:
                return action
        return None

    def _apply_action(self, current: Plan, action: EscalationAction) -> Plan:
        nodes = [n.model_copy(deep=True) for n in current.nodes]
        llm_nodes = [n for n in nodes if n.type in {NodeType.SMALL_LLM, NodeType.LARGE_LLM}]
        non_verifier_ids = [n.id for n in nodes if n.type != NodeType.VERIFIER]

        if action == EscalationAction.ADD_RETRIEVAL:
            ret_node = PlanNode(
                id="retrieve_1",
                type=NodeType.RETRIEVER,
                deps=[],
                params={"top_k": self.config.retrieval.top_k},
            )
            nodes.insert(0, ret_node)
            for n in llm_nodes:
                if "retrieve_1" not in n.deps:
                    n.deps.append("retrieve_1")
            for n in nodes:
                if n.type == NodeType.VERIFIER and "retrieve_1" not in n.deps:
                    n.deps.append("retrieve_1")
            return Plan(
                nodes=nodes,
                rationale=f"escalate({action.value}): add grounding retrieval",
                parent_plan_id=current.plan_id,
            )

        if action == EscalationAction.UPGRADE_MODEL:
            upgraded_nodes: list[PlanNode] = []
            id_map: dict[str, str] = {}
            for n in nodes:
                if n.type == NodeType.SMALL_LLM:
                    new_id = (
                        "llm_large" if all(x.id != "llm_large" for x in nodes) else f"{n.id}_large"
                    )
                    id_map[n.id] = new_id
                    upgraded_nodes.append(
                        PlanNode(id=new_id, type=NodeType.LARGE_LLM, deps=n.deps, params=n.params)
                    )
                else:
                    upgraded_nodes.append(n)
            for n in upgraded_nodes:
                n.deps = [id_map.get(d, d) for d in n.deps]
            return Plan(
                nodes=upgraded_nodes,
                rationale=f"escalate({action.value}): upgrade small_llm -> large_llm",
                parent_plan_id=current.plan_id,
            )

        if action == EscalationAction.ADD_VERIFIER:
            primary_llm_id = llm_nodes[-1].id if llm_nodes else non_verifier_ids[-1]
            ver_deps = [primary_llm_id] + [nid for nid in non_verifier_ids if nid != primary_llm_id]
            nodes.append(
                PlanNode(
                    id="verify_1",
                    type=NodeType.VERIFIER,
                    deps=ver_deps,
                    params={},
                )
            )
            return Plan(
                nodes=nodes,
                rationale=f"escalate({action.value}): add verifier check",
                parent_plan_id=current.plan_id,
            )

        raise ValueError(f"Unsupported escalation action: {action}")

    def next_plan(
        self, trace: RunTrace, current: Plan, confidence: ConfidenceScore
    ) -> tuple[Plan, EscalationEvent] | None:
        stop_reason = self.check_stop_reason(trace, current, confidence)
        if stop_reason is not None:
            return None

        action = self._pick_next_action(current)
        if action is None:
            return None

        threshold = self.threshold_for_trace(trace)
        new_plan = self._apply_action(current, action)
        event = EscalationEvent(
            step=len(trace.escalations) + 1,
            reason=(
                f"confidence {confidence.value:.3f} < threshold {threshold:.3f}; "
                f"applying {action.value}"
            ),
            action=action,
            confidence_before=confidence.value,
            threshold=threshold,
            from_plan_id=current.plan_id,
            to_plan_id=new_plan.plan_id,
            cost_so_far=trace.totals.cost_units,
            latency_so_far_ms=trace.totals.latency_ms,
        )
        return new_plan, event
