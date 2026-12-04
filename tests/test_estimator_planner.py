"""Tests for HybridEstimator and DAGPlanner."""

from __future__ import annotations

from core.config import NeuroRouteConfig
from core.types import NodeType, Query, Risk, SystemName
from router.estimator import HybridEstimator
from router.planner import DAGPlanner


def test_estimator_detects_buckets(test_config: NeuroRouteConfig) -> None:
    est = HybridEstimator(test_config.estimator)

    trivial = est.estimate(Query(text="What is the capital of France?"))
    assert trivial.risk == Risk.LOW
    assert trivial.needs_retrieval is False
    assert trivial.needs_tool is False
    assert trivial.difficulty < 0.35

    tool = est.estimate(Query(text="What is 18.5% of 2,340 plus 127?"))
    assert tool.needs_tool is True

    ret = est.estimate(Query(text="According to the paper, what is the rrf_k constant?"))
    assert ret.needs_retrieval is True

    high = est.estimate(
        Query(text="Is it safe to combine ibuprofen with my blood thinner medication?")
    )
    assert high.risk == Risk.HIGH


def test_planner_parallel_nodes_and_budget_clamping(test_config: NeuroRouteConfig) -> None:
    est = HybridEstimator(test_config.estimator)
    planner = DAGPlanner(test_config)

    # Query needing both retrieval and calculator produces parallel Layer 0
    q_both = Query(text="According to the document, calculate 15% of 840 minus 26")
    e_both = est.estimate(q_both)
    assert e_both.needs_retrieval is True and e_both.needs_tool is True
    plan_both = planner.plan(q_both, e_both)
    layers = plan_both.topological_layers()
    assert {n.type for n in layers[0]} == {NodeType.RETRIEVER, NodeType.CALCULATOR}
    assert any(n.type in {NodeType.SMALL_LLM, NodeType.LARGE_LLM} for n in layers[1])

    # High risk includes retriever + large_llm + verifier
    q_high = Query(text="Is this ibuprofen dosage safe with warfarin?")
    e_high = est.estimate(q_high)
    p_high = planner.plan(q_high, e_high)
    types_high = {n.type for n in p_high.nodes}
    assert {NodeType.RETRIEVER, NodeType.LARGE_LLM, NodeType.VERIFIER}.issubset(types_high)

    # Strict budget forces downgrade from high-cost plan
    q_tight = Query(
        text="Is this ibuprofen dosage safe with warfarin?", max_cost_units=0.03, max_latency_ms=600
    )
    p_tight = planner.plan(q_tight, e_high)
    assert NodeType.VERIFIER not in {n.type for n in p_tight.nodes}
    assert NodeType.LARGE_LLM not in {n.type for n in p_tight.nodes}
    assert "budget" in p_tight.rationale

    # Baseline systems
    p_small = planner.plan_for_system(SystemName.ALWAYS_SMALL, q_high)
    assert [n.type for n in p_small.nodes] == [NodeType.SMALL_LLM]
    p_large = planner.plan_for_system(SystemName.ALWAYS_LARGE_RAG, q_high)
    assert [n.type for n in p_large.nodes] == [NodeType.RETRIEVER, NodeType.LARGE_LLM]


def test_planner_vision_and_audio_policies_and_budget(
    test_config: NeuroRouteConfig, tmp_path
) -> None:
    est = HybridEstimator(test_config.estimator)
    planner = DAGPlanner(test_config)

    img = tmp_path / "sample.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    q_vis = Query(text="What color is shown in this image?", image_path=str(img))
    e_vis = est.estimate(q_vis)
    assert e_vis.needs_vision is True
    p_vis = planner.plan(q_vis, e_vis)
    assert [n.type for n in p_vis.nodes] == [NodeType.VISION, NodeType.SMALL_LLM]

    # High-risk multimodal query routes through large_llm + verifier
    q_vis_high = Query(
        text="Verify if this medication dosage label is safe with warfarin?",
        image_path=str(img),
    )
    e_vis_high = est.estimate(q_vis_high)
    p_vis_high = planner.plan(q_vis_high, e_vis_high)
    assert NodeType.VISION in {n.type for n in p_vis_high.nodes}
    assert NodeType.LARGE_LLM in {n.type for n in p_vis_high.nodes}

    # Tight budget downgrades multimodal large_llm to small_llm and can drop verifier
    q_vis_budget = Query(
        text="Verify if this medication dosage label is safe with warfarin?",
        image_path=str(img),
        max_latency_ms=1750,
    )
    p_vis_budget = planner.plan(q_vis_budget, e_vis_high)
    types_budget = {n.type for n in p_vis_budget.nodes}
    assert NodeType.VISION in types_budget
    assert NodeType.VERIFIER not in types_budget
    assert NodeType.LARGE_LLM not in types_budget

    # Audio query plans an ASR node feeding LLM
    aud = tmp_path / "clip.wav"
    aud.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    q_aud = Query(text="Summarize what is spoken in the clip.", audio_path=str(aud))
    e_aud = est.estimate(q_aud)
    assert e_aud.needs_audio is True
    p_aud = planner.plan(q_aud, e_aud)
    assert [n.type for n in p_aud.nodes] == [NodeType.ASR, NodeType.SMALL_LLM]
