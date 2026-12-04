"""Async DAG executor with layer parallelism, prior trace reuse, and sampling."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Awaitable, Callable

from core.config import NeuroRouteConfig
from core.tracker import RunTracker
from core.types import NodeTrace, NodeType, Plan, PlanNode, Query
from executor.clients import ClientRegistry
from executor.retriever import HybridRetriever, cosine_similarity
from tools.calculator import SafeCalculatorTool

_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _extract_numeric_token(text: str) -> str | None:
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def _parse_verifier_json(text: str) -> tuple[float, str]:
    """Parse structured confidence verdict from verifier output cleanly."""
    cleaned = text.strip()
    fence_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(0))
            score = float(obj.get("score", 0.5))
            verdict = str(obj.get("verdict", "")).upper()
            if "score" not in obj and verdict in {"PASS", "YES", "TRUE"}:
                score = 0.9
            elif "score" not in obj and verdict in {"FAIL", "NO", "FALSE"}:
                score = 0.2
            return max(0.0, min(1.0, score)), str(obj.get("reason", ""))
        except Exception:  # noqa: BLE001
            pass

    lower = cleaned.lower()
    if "pass" in lower or "correct" in lower or "accurate" in lower:
        return 0.85, cleaned[:120]
    if "fail" in lower or "incorrect" in lower or "unsafe" in lower:
        return 0.2, cleaned[:120]
    return 0.5, cleaned[:120]


class DAGExecutor:
    """Executes Plan DAG layers concurrently and logs every node via RunTracker."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        clients: ClientRegistry | None = None,
        retriever: HybridRetriever | None = None,
        calculator: SafeCalculatorTool | None = None,
        tracker: RunTracker | None = None,
        enable_self_consistency: bool = True,
        event_callback: Callable[[str, dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> None:
        self.config = config
        self.clients = clients or ClientRegistry(config)
        self.retriever = retriever or HybridRetriever(config)
        self.calculator = calculator or SafeCalculatorTool(config.tools.calculator)
        self.tracker = tracker or RunTracker(config)
        self.enable_self_consistency = enable_self_consistency
        self.event_callback = event_callback

    async def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.event_callback is None:
            return
        res = self.event_callback(event_type, data)
        if asyncio.iscoroutine(res):
            await res

    def _find_reusable_prior(
        self, node: PlanNode, prior: list[NodeTrace] | None
    ) -> NodeTrace | None:
        """Reuse deterministic upstream tool/retrieval traces across escalation rounds."""
        if not prior:
            return None
        if node.type not in {
            NodeType.RETRIEVER,
            NodeType.CALCULATOR,
            NodeType.VISION,
            NodeType.ASR,
        }:
            return None
        for t in prior:
            if t.type == node.type and t.success:
                return t
        return None

    async def _samples_agree(self, a: str, b: str, *, is_numeric: bool) -> bool:
        sc_cfg = self.config.confidence.signals.self_consistency
        if is_numeric or sc_cfg.agreement_metric == "exact_match":
            na, nb = _extract_numeric_token(a), _extract_numeric_token(b)
            if na is not None and nb is not None:
                try:
                    return abs(float(na) - float(nb)) <= 1e-4
                except ValueError:
                    pass
            return " ".join(a.lower().split()) == " ".join(b.lower().split())

        vecs = await asyncio.to_thread(self.retriever.embed, [a, b])
        return cosine_similarity(vecs[0], vecs[1]) >= sc_cfg.agree_threshold

    def _build_llm_prompts(
        self,
        query: Query,
        dep_traces: list[NodeTrace],
        *,
        is_verifier: bool = False,
    ) -> tuple[str, str]:
        context_blocks: list[str] = []
        calc_blocks: list[str] = []
        media_blocks: list[str] = []
        candidate_answer: str | None = None

        for tr in dep_traces:
            if not tr.success:
                continue
            if tr.type == NodeType.RETRIEVER:
                passages = (tr.meta or {}).get("passages") or []
                if passages:
                    formatted = "\n".join(
                        f"[{i + 1}] ({p.get('source_doc', 'doc')}, sim={p.get('dense_score', 0):.2f}): {p.get('text', '')}"
                        for i, p in enumerate(passages)
                    )
                    context_blocks.append(formatted)
                elif tr.output:
                    context_blocks.append(str(tr.output))
            elif tr.type == NodeType.CALCULATOR:
                expr = (tr.meta or {}).get("expression", "")
                calc_blocks.append(
                    f"Exact final calculated answer for ({expr}): {tr.output}\n"
                    f"Report {tr.output} directly as the final value without recalculating or adding terms again."
                )
            elif tr.type == NodeType.VISION and tr.output:
                media_blocks.append(f"Visual inspection of attached image:\n{tr.output}")
            elif tr.type == NodeType.ASR and tr.output:
                media_blocks.append(f"Audio transcript and analysis:\n{tr.output}")
            elif tr.type in {NodeType.SMALL_LLM, NodeType.LARGE_LLM} and tr.output:
                candidate_answer = str(tr.output)

        if is_verifier:
            system = (
                "You are a strict factual and safety verifier. Check whether the candidate answer "
                "accurately and safely answers the user query given any retrieved evidence or calculations. "
                'Respond ONLY with compact JSON: {"verdict": "PASS" or "FAIL", "score": <float 0..1>, "reason": "<max 6 words>"}.'
            )
            parts = [f"User query: {query.text}"]
            if media_blocks:
                parts.append("\n\n".join(media_blocks))
            if context_blocks:
                parts.append("Retrieved evidence:\n" + "\n".join(context_blocks))
            if calc_blocks:
                parts.append("Calculator results:\n" + "\n".join(calc_blocks))
            parts.append(f"Candidate answer:\n{candidate_answer or '(empty)'}")
            return system, "\n\n".join(parts)

        system = (
            "You are a precise, concise assistant. Give the direct answer clearly in 1-3 sentences. "
            "If calculator results are provided, rely on their exact computed values. "
            "If visual or audio analysis is provided, ground your response in those extracted details. "
            "If retrieved evidence is provided, ground your answer in it and do not invent unsupported claims."
        )
        parts = [f"Question: {query.text}"]
        if media_blocks:
            parts.append("\n\n".join(media_blocks))
        if calc_blocks:
            parts.append("Verified calculator output:\n" + "\n".join(calc_blocks))
        if context_blocks:
            parts.append("Retrieved documents:\n" + "\n".join(context_blocks))
        if candidate_answer and not calc_blocks and not context_blocks and not media_blocks:
            parts.append(f"Initial draft:\n{candidate_answer}")
        return system, "\n\n".join(parts)

    async def _run_single_node(
        self,
        node: PlanNode,
        plan_id: str,
        query: Query,
        dep_traces: list[NodeTrace],
    ) -> NodeTrace:
        await self._emit(
            "node_start", {"plan_id": plan_id, "node_id": node.id, "type": node.type.value}
        )

        if node.type == NodeType.RETRIEVER:
            top_k = int(node.params.get("top_k", self.config.retrieval.top_k))

            async def _call_retriever() -> dict[str, Any]:
                res = await self.retriever.search(query.text, top_k=top_k)
                passages = res["passages"]
                joined = "\n\n".join(p["text"] for p in passages)
                return {
                    "output": joined,
                    "preview": f"{len(passages)} passages (max_sim={res['max_similarity']:.2f})",
                    "model_name": self.config.retrieval.embedding_model,
                    "meta": res,
                }

            trace = await self.tracker.record_call(
                node_id=node.id,
                plan_id=plan_id,
                node_type=node.type,
                call=_call_retriever,
                fixed_cost=self.config.retrieval.cost_units,
            )
            await self._emit("node_done", trace.model_dump(mode="json"))
            return trace

        if node.type == NodeType.CALCULATOR:

            async def _call_calc() -> dict[str, Any]:
                res = await self.calculator.run(query.text, **node.params)
                return {
                    "ok": res.ok,
                    "output": res.output,
                    "error": res.error,
                    "model_name": "ast_calculator",
                    "meta": res.meta,
                }

            trace = await self.tracker.record_call(
                node_id=node.id,
                plan_id=plan_id,
                node_type=node.type,
                call=_call_calc,
                fixed_cost=self.config.tools.calculator.cost_units,
            )
            await self._emit("node_done", trace.model_dump(mode="json"))
            return trace

        if node.type in {NodeType.VISION, NodeType.ASR}:
            model_key, model_cfg, client = self.clients.for_node_type(node.type)
            is_vision = node.type == NodeType.VISION

            async def _call_multimodal() -> dict[str, Any]:
                if is_vision:
                    if not query.image_path:
                        raise ValueError("VISION node requires Query.image_path")
                    system_prompt = (
                        "Analyze the provided image carefully and extract every visual detail, text, "
                        "or value relevant to answering the user's request concisely and accurately."
                    )
                    resp = await client.generate(
                        query.text,
                        system=system_prompt,
                        image_path=query.image_path,
                    )
                else:
                    if not query.audio_path:
                        raise ValueError("ASR node requires Query.audio_path")
                    system_prompt = (
                        "Transcribe and analyze the provided audio carefully, extracting speech and "
                        "relevant audio details to answer the user's request concisely."
                    )
                    resp = await client.generate(
                        query.text,
                        system=system_prompt,
                        audio_path=query.audio_path,
                    )
                cost = self.clients.cost_for_response(model_key, resp)
                meta: dict[str, Any] = {
                    "n_samples": 1,
                    "fallback_cost_units": cost,
                    "media_kind": "image" if is_vision else "audio",
                }
                if client.last_error:
                    meta["primary_error"] = client.last_error
                return {
                    "output": resp.text,
                    "tokens_in": resp.tokens_in,
                    "tokens_out": resp.tokens_out,
                    "model_name": resp.model_name,
                    "fallback_used": resp.fallback_used,
                    "meta": meta,
                }

            trace = await self.tracker.record_call(
                node_id=node.id,
                plan_id=plan_id,
                node_type=node.type,
                call=_call_multimodal,
                model_name=model_cfg.name,
                cost_fn=lambda ti, to: round(
                    (ti / 1000.0) * model_cfg.cost_per_1k_input
                    + (to / 1000.0) * model_cfg.cost_per_1k_output,
                    6,
                ),
            )
            await self._emit("node_done", trace.model_dump(mode="json"))
            return trace

        if node.type in {NodeType.SMALL_LLM, NodeType.LARGE_LLM, NodeType.VERIFIER}:
            model_key, model_cfg, client = self.clients.for_node_type(node.type)
            is_verifier = node.type == NodeType.VERIFIER
            system_prompt, user_prompt = self._build_llm_prompts(
                query, dep_traces, is_verifier=is_verifier
            )
            sc_cfg = self.config.confidence.signals.self_consistency
            apply_to_node = node.type == NodeType.SMALL_LLM or sc_cfg.apply_to_large
            use_sc = (
                self.enable_self_consistency
                and sc_cfg.enabled
                and apply_to_node
                and not is_verifier
                and bool(node.params.get("self_consistency", True))
                and sc_cfg.max_samples > 1
            )

            async def _call_llm() -> dict[str, Any]:
                if not use_sc:
                    resp = await client.generate(user_prompt, system=system_prompt)
                    cost = self.clients.cost_for_response(model_key, resp)
                    meta: dict[str, Any] = {
                        "samples": [resp.text],
                        "n_samples": 1,
                        "fallback_cost_units": cost,
                    }
                    if is_verifier:
                        v_score, v_reason = _parse_verifier_json(resp.text)
                        meta["verifier_score"] = v_score
                        meta["verifier_reason"] = v_reason
                    if client.last_error:
                        meta["primary_error"] = client.last_error
                    return {
                        "output": resp.text,
                        "tokens_in": resp.tokens_in,
                        "tokens_out": resp.tokens_out,
                        "model_name": resp.model_name,
                        "fallback_used": resp.fallback_used,
                        "meta": meta,
                    }

                samples: list[str] = []
                total_in = 0
                total_out = 0
                total_cost = 0.0
                any_fallback = False
                last_model = model_cfg.name
                early_exited = False
                has_calc = any(t.type == NodeType.CALCULATOR and t.success for t in dep_traces)

                for idx in range(sc_cfg.max_samples):
                    # Ensure diverse sampling when checking self-consistency
                    sample_temp = (
                        max(model_cfg.temperature, 0.3) if idx > 0 else model_cfg.temperature
                    )
                    resp = await client.generate(
                        user_prompt,
                        system=system_prompt,
                        temperature=sample_temp,
                    )
                    samples.append(resp.text)
                    total_in += resp.tokens_in
                    total_out += resp.tokens_out
                    total_cost += self.clients.cost_for_response(model_key, resp)
                    any_fallback = any_fallback or resp.fallback_used
                    last_model = resp.model_name

                    if len(samples) >= sc_cfg.early_exit_agree:
                        # Check whether the newest sample agrees with any prior sample
                        agree_count = 1
                        for prev in samples[:-1]:
                            if await self._samples_agree(prev, samples[-1], is_numeric=has_calc):
                                agree_count += 1
                        if agree_count >= sc_cfg.early_exit_agree:
                            early_exited = True
                            break

                # Compute self-consistency agreement ratio across drawn samples
                if len(samples) == 1:
                    sc_score = 1.0
                elif early_exited and len(samples) == sc_cfg.early_exit_agree:
                    sc_score = 1.0
                else:
                    agreements = 0
                    pairs = 0
                    for i in range(len(samples)):
                        for j in range(i + 1, len(samples)):
                            pairs += 1
                            if await self._samples_agree(
                                samples[i], samples[j], is_numeric=has_calc
                            ):
                                agreements += 1
                    sc_score = agreements / max(1, pairs)

                meta = {
                    "samples": samples,
                    "n_samples": len(samples),
                    "early_exited": early_exited,
                    "self_consistency": round(sc_score, 4),
                    "fallback_cost_units": total_cost,
                }
                if client.last_error:
                    meta["primary_error"] = client.last_error
                return {
                    "output": samples[-1],
                    "tokens_in": total_in,
                    "tokens_out": total_out,
                    "model_name": last_model,
                    "fallback_used": any_fallback,
                    "meta": meta,
                }

            trace = await self.tracker.record_call(
                node_id=node.id,
                plan_id=plan_id,
                node_type=node.type,
                call=_call_llm,
                model_name=model_cfg.name,
                cost_fn=lambda ti, to: round(
                    (ti / 1000.0) * model_cfg.cost_per_1k_input
                    + (to / 1000.0) * model_cfg.cost_per_1k_output,
                    6,
                ),
            )
            await self._emit("node_done", trace.model_dump(mode="json"))
            return trace

        raise NotImplementedError(f"NodeType {node.type.value} is not implemented in DAGExecutor")

    async def run(
        self, plan: Plan, query: Query, prior: list[NodeTrace] | None = None
    ) -> list[NodeTrace]:
        sem = asyncio.Semaphore(self.config.executor.max_parallel_nodes)
        by_node_id: dict[str, NodeTrace] = {}
        plan_traces: list[NodeTrace] = []

        async def _guarded_exec(node: PlanNode) -> NodeTrace:
            reused = self._find_reusable_prior(node, prior)
            if reused is not None:
                tr = await self.tracker.append_reused(reused, plan.plan_id)
                await self._emit("node_done", tr.model_dump(mode="json"))
                return tr
            dep_traces = [by_node_id[d] for d in node.deps if d in by_node_id]
            async with sem:
                return await self._run_single_node(node, plan.plan_id, query, dep_traces)

        for layer in plan.topological_layers():
            results = await asyncio.gather(*[_guarded_exec(n) for n in layer])
            for node, tr in zip(layer, results, strict=True):
                by_node_id[node.id] = tr
                plan_traces.append(tr)

        return plan_traces
