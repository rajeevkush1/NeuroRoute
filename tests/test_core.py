"""Tests for core config, types DAG validation, tracker, and SQLite RunStore."""

from __future__ import annotations

import pytest

from core.config import NeuroRouteConfig
from core.storage import RunStore
from core.tracker import RunTracker
from core.types import NodeType, Plan, PlanNode, Query, RunTrace, StopReason, SystemName


def test_config_hash_deterministic(test_config: NeuroRouteConfig) -> None:
    h1 = test_config.config_hash
    h2 = test_config.model_copy(deep=True).config_hash
    assert h1 == h2
    assert len(h1) == 16


def test_plan_dag_validation_and_layers() -> None:
    plan = Plan(
        nodes=[
            PlanNode(id="ret", type=NodeType.RETRIEVER, deps=[]),
            PlanNode(id="calc", type=NodeType.CALCULATOR, deps=[]),
            PlanNode(id="llm", type=NodeType.SMALL_LLM, deps=["ret", "calc"]),
        ]
    )
    layers = plan.topological_layers()
    assert len(layers) == 2
    assert {n.id for n in layers[0]} == {"ret", "calc"}
    assert [n.id for n in layers[1]] == ["llm"]

    with pytest.raises(ValueError, match="cycle"):
        Plan(
            nodes=[
                PlanNode(id="a", type=NodeType.SMALL_LLM, deps=["b"]),
                PlanNode(id="b", type=NodeType.VERIFIER, deps=["a"]),
            ]
        )


async def test_tracker_records_errors_and_costs(test_config: NeuroRouteConfig) -> None:
    tracker = RunTracker(test_config, run_id="run_test")

    async def _ok() -> dict[str, object]:
        return {"output": "Paris", "tokens_in": 100, "tokens_out": 20, "model_name": "llama3.2:3b"}

    async def _boom() -> dict[str, object]:
        raise TimeoutError("timed out")

    t1 = await tracker.record_call(
        node_id="n1",
        plan_id="p1",
        node_type=NodeType.SMALL_LLM,
        call=_ok,
        cost_fn=lambda ti, to: round((ti + to) / 1000.0 * 0.02, 6),
    )
    t2 = await tracker.record_call(
        node_id="n2",
        plan_id="p1",
        node_type=NodeType.VERIFIER,
        call=_boom,
    )
    assert t1.success is True
    assert t1.cost_units == pytest.approx(0.0024)
    assert t2.success is False
    assert "TimeoutError" in (t2.error or "")


def test_run_store_roundtrip_and_savings(test_config: NeuroRouteConfig) -> None:
    store = RunStore(test_config.learning.run_log_db)
    nr = RunTrace(
        system=SystemName.NEUROROUTE,
        query=Query(id="q1", text="capital of France?"),
        answer="Paris",
        stop_reason=StopReason.CONFIDENT,
    )
    nr.totals.cost_units = 0.05
    nr.totals.latency_ms = 200.0

    base = RunTrace(
        system=SystemName.ALWAYS_LARGE_RAG,
        query=Query(id="q1", text="capital of France?"),
        answer="Paris",
        stop_reason=StopReason.CONFIDENT,
    )
    base.totals.cost_units = 0.20
    base.totals.latency_ms = 800.0

    store.save_run(nr, bucket="trivial", split="validation", correct=True)
    store.save_run(base, bucket="trivial", split="validation", correct=True)

    loaded = store.get_run(nr.run_id)
    assert loaded is not None
    assert loaded.answer == "Paris"

    savings = store.get_savings_stats()
    assert savings["has_baseline"] is True
    assert savings["cost_saved_pct"] == pytest.approx(75.0)
    assert savings["latency_saved_pct"] == pytest.approx(75.0)


def test_retriever_falls_back_to_memory_when_qdrant_locked(
    test_config: NeuroRouteConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from executor import retriever as ret_mod

    ret_mod._QDRANT_LOCAL_CACHE.clear()
    real_qdrant = ret_mod.QdrantClient

    def _fake_qdrant(*args, **kwargs):
        if kwargs.get("path"):
            raise RuntimeError(
                "Storage folder is already accessed by another instance of Qdrant client."
            )
        return real_qdrant(*args, **kwargs)

    monkeypatch.setattr(ret_mod, "QdrantClient", _fake_qdrant)
    hr = ret_mod.HybridRetriever(test_config)
    client = hr._get_client()
    assert client is not None
    ret_mod._QDRANT_LOCAL_CACHE.clear()
