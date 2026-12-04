"""Policy-based DAG planner constructing JSON-serializable execution graphs."""

from __future__ import annotations

from core.config import NeuroRouteConfig
from core.types import ComplexityEstimate, NodeType, Plan, PlanNode, Query, Risk, SystemName


class DAGPlanner:
    """Builds a minimal Plan DAG from ComplexityEstimate while honoring budget caps."""

    def __init__(self, config: NeuroRouteConfig) -> None:
        self.config = config
        self.pcfg = config.planner

    def _estimate_node_cost_and_latency(self, node_type: NodeType) -> tuple[float, float]:
        """Conservative worst-case cost_units and latency_ms estimate for pre-plan budgeting."""
        if node_type == NodeType.RETRIEVER:
            return self.config.retrieval.cost_units, 150.0
        if node_type == NodeType.CALCULATOR:
            return self.config.tools.calculator.cost_units, 10.0
        if node_type in {
            NodeType.SMALL_LLM,
            NodeType.LARGE_LLM,
            NodeType.VERIFIER,
            NodeType.VISION,
            NodeType.ASR,
        }:
            _, cfg = self.config.model_for_node(node_type)
            est_in = 600.0 if node_type in {NodeType.VISION, NodeType.ASR} else 350.0
            est_out = min(float(cfg.max_output_tokens), 256.0)
            cost = (est_in / 1000.0) * cfg.cost_per_1k_input + (
                est_out / 1000.0
            ) * cfg.cost_per_1k_output
            lat = (
                350.0
                if node_type == NodeType.SMALL_LLM
                else (450.0 if node_type == NodeType.VERIFIER else 1200.0)
            )
            return cost, lat
        return 0.0, 100.0

    def estimate_plan_budget(self, plan: Plan) -> tuple[float, float]:
        """Compute expected cost_units and critical-path latency_ms across topological layers."""
        total_cost = 0.0
        total_latency = 0.0
        for layer in plan.topological_layers():
            layer_latencies: list[float] = []
            for node in layer:
                c, lat = self._estimate_node_cost_and_latency(node.type)
                total_cost += c
                layer_latencies.append(lat)
            total_latency += max(layer_latencies, default=0.0)
        return round(total_cost, 6), round(total_latency, 2)

    def _build_graph(
        self,
        *,
        use_vision: bool = False,
        use_audio: bool = False,
        use_retriever: bool,
        use_calculator: bool,
        llm_type: NodeType | None,
        use_verifier: bool,
        rationale: str,
        parent_plan_id: str | None = None,
    ) -> Plan:
        nodes: list[PlanNode] = []
        layer0_ids: list[str] = []

        if use_vision:
            nodes.append(
                PlanNode(
                    id="vision_1",
                    type=NodeType.VISION,
                    deps=[],
                    params={},
                )
            )
            layer0_ids.append("vision_1")

        if use_audio:
            audio_deps = (
                [] if (self.pcfg.parallelize_independent_nodes or not use_vision) else ["vision_1"]
            )
            nodes.append(
                PlanNode(
                    id="asr_1",
                    type=NodeType.ASR,
                    deps=audio_deps,
                    params={},
                )
            )
            layer0_ids.append("asr_1")

        if use_retriever:
            nodes.append(
                PlanNode(
                    id="retrieve_1",
                    type=NodeType.RETRIEVER,
                    deps=[],
                    params={"top_k": self.config.retrieval.top_k},
                )
            )
            layer0_ids.append("retrieve_1")

        if use_calculator:
            calc_deps = [] if self.pcfg.parallelize_independent_nodes else list(layer0_ids)
            nodes.append(
                PlanNode(
                    id="calc_1",
                    type=NodeType.CALCULATOR,
                    deps=calc_deps,
                    params={},
                )
            )
            layer0_ids.append("calc_1")

        if self.pcfg.speculative_small_draft and use_retriever and llm_type == NodeType.SMALL_LLM:
            nodes.append(
                PlanNode(
                    id="draft_small",
                    type=NodeType.SMALL_LLM,
                    deps=[],
                    params={"speculative": True, "self_consistency": False},
                )
            )
            llm_deps = [*layer0_ids, "draft_small"]
        else:
            llm_deps = list(layer0_ids)

        terminal_ids = list(layer0_ids)
        if llm_type is not None:
            llm_id = "llm_large" if llm_type == NodeType.LARGE_LLM else "llm_small"
            nodes.append(
                PlanNode(
                    id=llm_id,
                    type=llm_type,
                    deps=llm_deps,
                    params={},
                )
            )
            terminal_ids = [llm_id, *layer0_ids]

        if use_verifier and terminal_ids:
            nodes.append(
                PlanNode(
                    id="verify_1",
                    type=NodeType.VERIFIER,
                    deps=terminal_ids,
                    params={},
                )
            )

        return Plan(nodes=nodes, rationale=rationale, parent_plan_id=parent_plan_id)

    def _apply_budget_constraints(
        self,
        query: Query,
        *,
        use_vision: bool = False,
        use_audio: bool = False,
        use_retriever: bool,
        use_calculator: bool,
        llm_type: NodeType | None,
        use_verifier: bool,
        rationale: str,
    ) -> Plan:
        plan = self._build_graph(
            use_vision=use_vision,
            use_audio=use_audio,
            use_retriever=use_retriever,
            use_calculator=use_calculator,
            llm_type=llm_type,
            use_verifier=use_verifier,
            rationale=rationale,
        )
        if not self.pcfg.respect_request_budget:
            return plan

        max_cost = query.max_cost_units
        max_lat = query.max_latency_ms
        if max_cost is None and max_lat is None:
            return plan

        def _within_budget(p: Plan) -> bool:
            est_cost, est_lat = self.estimate_plan_budget(p)
            if max_cost is not None and est_cost > max_cost:
                return False
            if max_lat is not None and est_lat > max_lat:
                return False
            return True

        if _within_budget(plan):
            return plan

        adjustments: list[str] = []
        if use_verifier:
            use_verifier = False
            adjustments.append("dropped verifier for budget")
            plan = self._build_graph(
                use_vision=use_vision,
                use_audio=use_audio,
                use_retriever=use_retriever,
                use_calculator=use_calculator,
                llm_type=llm_type,
                use_verifier=use_verifier,
                rationale=f"{rationale} ({'; '.join(adjustments)})",
            )
            if _within_budget(plan):
                return plan

        if llm_type == NodeType.LARGE_LLM:
            llm_type = NodeType.SMALL_LLM
            adjustments.append("downgraded large_llm to small_llm for budget")
            plan = self._build_graph(
                use_vision=use_vision,
                use_audio=use_audio,
                use_retriever=use_retriever,
                use_calculator=use_calculator,
                llm_type=llm_type,
                use_verifier=use_verifier,
                rationale=f"{rationale} ({'; '.join(adjustments)})",
            )
            if _within_budget(plan):
                return plan

        if use_retriever:
            use_retriever = False
            adjustments.append("dropped retriever for strict budget")
            plan = self._build_graph(
                use_vision=use_vision,
                use_audio=use_audio,
                use_retriever=use_retriever,
                use_calculator=use_calculator,
                llm_type=llm_type,
                use_verifier=use_verifier,
                rationale=f"{rationale} ({'; '.join(adjustments)})",
            )
            if _within_budget(plan):
                return plan

        if (use_vision or use_audio) and llm_type is not None:
            llm_type = None
            adjustments.append("dropped downstream llm for strict multimodal budget")
            plan = self._build_graph(
                use_vision=use_vision,
                use_audio=use_audio,
                use_retriever=use_retriever,
                use_calculator=use_calculator,
                llm_type=None,
                use_verifier=use_verifier,
                rationale=f"{rationale} ({'; '.join(adjustments)})",
            )

        return plan

    def plan(self, query: Query, estimate: ComplexityEstimate) -> Plan:
        buckets = self.config.estimator.difficulty_buckets
        use_vision = estimate.needs_vision or bool(query.image_path)
        use_audio = estimate.needs_audio or bool(query.audio_path)
        use_verifier = estimate.risk in self.pcfg.always_verify_risk
        use_calculator = estimate.needs_tool and self.config.tools.calculator.enabled
        use_retriever = estimate.needs_retrieval

        if estimate.risk == Risk.HIGH:
            use_retriever = True
            llm_type = NodeType.LARGE_LLM
            rationale = (
                "high_risk multimodal policy: grounded large_llm + verifier"
                if (use_vision or use_audio)
                else "high_risk policy: grounded large_llm + verifier"
            )
        elif use_vision or use_audio:
            use_large = estimate.difficulty > buckets.medium_max
            llm_type = NodeType.LARGE_LLM if use_large else NodeType.SMALL_LLM
            policy_key = (
                ("multimodal_large" if use_large else "multimodal")
                if use_vision
                else ("audio_large" if use_large else "audio")
            )
            configured = self.pcfg.policies.get(policy_key, [])
            if NodeType.LARGE_LLM in configured:
                llm_type = NodeType.LARGE_LLM
            elif NodeType.SMALL_LLM in configured and not use_large:
                llm_type = NodeType.SMALL_LLM
            media_label = (
                "vision + audio"
                if (use_vision and use_audio)
                else ("vision" if use_vision else "asr")
            )
            rationale = f"{policy_key} policy: {media_label} -> {llm_type.value}"
        elif use_calculator and use_retriever:
            llm_type = (
                NodeType.LARGE_LLM
                if estimate.difficulty > buckets.medium_max
                else NodeType.SMALL_LLM
            )
            rationale = "parallel retriever + calculator feeding LLM"
        elif use_calculator:
            llm_type = (
                NodeType.LARGE_LLM
                if estimate.difficulty > buckets.medium_max
                else NodeType.SMALL_LLM
            )
            rationale = "needs_tool policy: calculator -> LLM"
        elif use_retriever:
            if estimate.difficulty <= buckets.medium_max:
                llm_type = NodeType.SMALL_LLM
                rationale = (
                    "needs_facts policy: retriever -> small_llm "
                    "(escalates to large if low confidence)"
                )
            else:
                llm_type = NodeType.LARGE_LLM
                rationale = "needs_facts_hard policy: retriever -> large_llm"
        elif estimate.difficulty > buckets.medium_max:
            llm_type = NodeType.LARGE_LLM
            rationale = "hard difficulty without retrieval: large_llm"
        else:
            llm_type = NodeType.SMALL_LLM
            rationale = "easy_no_retrieval policy: small_llm"

        return self._apply_budget_constraints(
            query,
            use_vision=use_vision,
            use_audio=use_audio,
            use_retriever=use_retriever,
            use_calculator=use_calculator,
            llm_type=llm_type,
            use_verifier=use_verifier,
            rationale=rationale,
        )

    def plan_for_system(
        self,
        system: SystemName,
        query: Query,
        estimate: ComplexityEstimate | None = None,
    ) -> Plan:
        """Build plans for baselines and ablations under the same schema."""
        if system == SystemName.ALWAYS_SMALL:
            return self._build_graph(
                use_retriever=False,
                use_calculator=False,
                llm_type=NodeType.SMALL_LLM,
                use_verifier=False,
                rationale="baseline: always_small",
            )
        if system == SystemName.ALWAYS_LARGE_RAG:
            return self._build_graph(
                use_retriever=True,
                use_calculator=False,
                llm_type=NodeType.LARGE_LLM,
                use_verifier=False,
                rationale="baseline: always_large_rag",
            )
        if system == SystemName.NO_ESTIMATOR:
            return self._build_graph(
                use_retriever=False,
                use_calculator=False,
                llm_type=NodeType.SMALL_LLM,
                use_verifier=False,
                rationale="ablation: no_estimator starts at small_llm and relies on escalation",
            )
        assert estimate is not None
        return self.plan(query, estimate)
