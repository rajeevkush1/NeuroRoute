"""Tests for confidence scoring, escalation ladder, hard caps, and NeuroRouteRouter."""

from __future__ import annotations

import pytest

from core.config import NeuroRouteConfig
from core.types import EscalationAction, NodeTrace, NodeType, Query, StopReason, SystemName
from executor.clients import ClientRegistry
from router.confidence import SignalConfidenceScorer
from router.neuroroute import NeuroRouteRouter
from tests.conftest import FakeModelClient, FakeRetriever


async def test_confidence_renormalization_and_low_sim_zeroing(
    test_config: NeuroRouteConfig,
) -> None:
    scorer = SignalConfidenceScorer(
        test_config.confidence, min_retrieval_sim=test_config.retrieval.min_similarity
    )
    traces = [
        NodeTrace(
            node_id="retrieve_1",
            plan_id="p1",
            type=NodeType.RETRIEVER,
            meta={"max_similarity": 0.10},  # below 0.25 -> 0.0
        ),
        NodeTrace(
            node_id="llm_small",
            plan_id="p1",
            type=NodeType.SMALL_LLM,
            meta={"self_consistency": 1.0, "n_samples": 2},
        ),
    ]
    score = await scorer.score(Query(text="test"), traces)
    assert score.signals.retrieval_similarity == 0.0
    assert score.signals.verifier_score is None
    # Weights for self_consistency (0.40) and retrieval_similarity (0.25) renormalize to ~0.6154 / ~0.3846
    assert score.value == pytest.approx(0.40 / 0.65, abs=1e-3)


async def test_abstention_caps_self_consistency(test_config: NeuroRouteConfig) -> None:
    scorer = SignalConfidenceScorer(test_config.confidence)
    traces = [
        NodeTrace(
            node_id="llm_small",
            plan_id="p1",
            type=NodeType.SMALL_LLM,
            output="I don't have direct access to that specification.",
            meta={"self_consistency": 1.0, "n_samples": 2},
        )
    ]
    score = await scorer.score(Query(text="What is the rrf_k constant?"), traces)
    assert score.signals.self_consistency == pytest.approx(0.25)
    assert score.value < test_config.escalation.threshold


async def test_neuroroute_escalates_then_stops_confident(test_config: NeuroRouteConfig) -> None:
    # Small model disagrees on all 3 samples -> low self_consistency -> escalates -> large agrees & verifier passes
    small = FakeModelClient(
        ["alpha", "completely different beta", "totally unrelated gamma"],
        model_name="llama3.2:3b",
    )
    large = FakeModelClient(
        ["The rrf_k constant is 60.", "The rrf_k constant is 60."], model_name="gemini-3.8-flash"
    )
    verifier = FakeModelClient(
        ['{"verdict": "PASS", "score": 0.95, "reason": "grounded"}'], model_name="llama3.2:3b"
    )

    reg = ClientRegistry(
        test_config, overrides={"small": small, "large": large, "verifier": verifier}
    )
    retriever = FakeRetriever(max_similarity=0.88)

    router = NeuroRouteRouter(
        test_config,
        system=SystemName.NEUROROUTE,
        clients=reg,
        retriever=retriever,
        save_to_db=True,
        save_trace_json=True,
    )
    trace = await router.run(Query(text="What is the capital of Mars?"))
    assert trace.stop_reason == StopReason.CONFIDENT
    assert len(trace.escalations) >= 1
    assert trace.escalations[0].action == EscalationAction.ADD_RETRIEVAL
    assert trace.answer is not None


async def test_neuroroute_enforces_hard_caps(test_config: NeuroRouteConfig) -> None:
    test_config.escalation.caps.max_steps = 1
    small = FakeModelClient(["a", "bbbbbbbbbbbb", "cccccccccccc"], model_name="llama3.2:3b")
    large = FakeModelClient(["x", "yyyyyyyyyyyy", "zzzzzzzzzzzz"], model_name="gemini-3.8-flash")
    verifier = FakeModelClient(['{"verdict": "FAIL", "score": 0.1}'], model_name="llama3.2:3b")
    reg = ClientRegistry(
        test_config, overrides={"small": small, "large": large, "verifier": verifier}
    )
    retriever = FakeRetriever(max_similarity=0.10)  # low similarity keeps confidence low

    router = NeuroRouteRouter(
        test_config,
        system=SystemName.NEUROROUTE,
        clients=reg,
        retriever=retriever,
        save_to_db=False,
        save_trace_json=False,
    )
    trace = await router.run(Query(text="Obscure ungrounded question"))
    assert trace.stop_reason == StopReason.MAX_STEPS
    assert trace.low_confidence_flag is True
    assert len(trace.escalations) == 1
