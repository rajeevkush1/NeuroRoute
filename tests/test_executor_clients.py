"""Tests for GeminiClient, OllamaClient, ResilientModelClient fallback, and DAGExecutor."""

from __future__ import annotations

import httpx
import pytest

from core.config import NeuroRouteConfig
from core.tracker import RunTracker
from core.types import NodeType, Plan, PlanNode, Query
from executor.clients import ClientRegistry, GeminiClient, OllamaClient
from executor.dag_runner import DAGExecutor
from tests.conftest import FakeModelClient, FakeRetriever


async def test_gemini_and_ollama_client_parsing(
    test_config: NeuroRouteConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "secret-gemini-key"
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Paris"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 14,
                    "candidatesTokenCount": 3,
                    "thoughtsTokenCount": 2,
                },
            },
        )

    async def _ollama_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"content": "Paris"},
                "prompt_eval_count": 10,
                "eval_count": 2,
            },
        )

    real_async_client = httpx.AsyncClient

    def _mock_client_factory(*args, **kwargs):
        transport = kwargs.pop("transport", None)
        if transport is None:
            # Route based on test variable attached below
            transport = _mock_client_factory.active_transport
        return real_async_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client_factory)

    _mock_client_factory.active_transport = httpx.MockTransport(_gemini_handler)
    g_client = GeminiClient(test_config.models["large"], api_key="secret-gemini-key")
    g_resp = await g_client.generate("Capital of France?", system="Be concise.")
    assert g_resp.text == "Paris"
    assert g_resp.tokens_in == 14
    assert g_resp.tokens_out == 5

    _mock_client_factory.active_transport = httpx.MockTransport(_ollama_handler)
    o_client = OllamaClient(test_config.models["small"], base_url="http://localhost:11434")
    o_resp = await o_client.generate("Capital of France?")
    assert o_resp.text == "Paris"
    assert o_resp.tokens_in == 10
    assert o_resp.tokens_out == 2


async def test_executor_fallback_early_exit_and_prior_reuse(test_config: NeuroRouteConfig) -> None:
    fake_small = FakeModelClient(["Paris", "Paris", "Paris"], model_name="llama3.2:3b")
    fake_large = FakeModelClient([], fail=True, model_name="gemini-3.8-flash")
    fake_ver = FakeModelClient(
        ['{"verdict": "PASS", "score": 0.92, "reason": "ok"}'], model_name="llama3.2:3b"
    )

    reg = ClientRegistry(
        test_config,
        overrides={"small": fake_small, "large": fake_large, "verifier": fake_ver},
    )
    retriever = FakeRetriever()
    tracker = RunTracker(test_config, run_id="run_exec")
    executor = DAGExecutor(test_config, clients=reg, retriever=retriever, tracker=tracker)

    q = Query(text="Capital of France?")
    plan1 = Plan(
        nodes=[
            PlanNode(id="retrieve_1", type=NodeType.RETRIEVER, deps=[]),
            PlanNode(id="llm_small", type=NodeType.SMALL_LLM, deps=["retrieve_1"]),
        ]
    )
    traces1 = await executor.run(plan1, q)
    llm_trace = [t for t in traces1 if t.type == NodeType.SMALL_LLM][0]
    # Early exit after 2 agreeing samples (not 3)
    assert llm_trace.meta["n_samples"] == 2
    assert llm_trace.meta["early_exited"] is True
    assert llm_trace.meta["self_consistency"] == pytest.approx(1.0)

    # Escalated plan with large_llm (fails -> falls back to small) + prior retriever reused
    plan2 = Plan(
        nodes=[
            PlanNode(id="retrieve_1", type=NodeType.RETRIEVER, deps=[]),
            PlanNode(id="llm_large", type=NodeType.LARGE_LLM, deps=["retrieve_1"]),
            PlanNode(id="verify_1", type=NodeType.VERIFIER, deps=["llm_large", "retrieve_1"]),
        ],
        parent_plan_id=plan1.plan_id,
    )
    traces2 = await executor.run(plan2, q, prior=traces1)
    ret2 = [t for t in traces2 if t.type == NodeType.RETRIEVER][0]
    large2 = [t for t in traces2 if t.type == NodeType.LARGE_LLM][0]
    ver2 = [t for t in traces2 if t.type == NodeType.VERIFIER][0]
    assert ret2.meta.get("reused_from_plan") == plan1.plan_id
    assert large2.fallback_used is True
    assert ver2.meta["verifier_score"] == pytest.approx(0.92)


async def test_gemini_vision_audio_payload_and_tracker_recording(
    test_config: NeuroRouteConfig, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import base64
    import json

    img = tmp_path / "chart.png"
    img_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    img.write_bytes(img_bytes)

    aud = tmp_path / "voice.wav"
    aud_bytes = b"RIFF\x00\x00\x00\x00WAVEfmt "
    aud.write_bytes(aud_bytes)

    captured: list[dict] = []

    async def _gemini_media_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "media-secret-key"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Extracted media detail"}]}}],
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 20},
            },
        )

    real_async_client = httpx.AsyncClient

    def _mock_client_factory(*args, **kwargs):
        return real_async_client(transport=httpx.MockTransport(_gemini_media_handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _mock_client_factory)

    v_client = GeminiClient(test_config.models["vision"], api_key="media-secret-key")
    v_resp = await v_client.generate("Read this chart.", image_path=str(img))
    assert v_resp.text == "Extracted media detail"
    v_parts = captured[0]["contents"][0]["parts"]
    assert v_parts[1]["inline_data"]["mime_type"] == "image/png"
    assert v_parts[1]["inline_data"]["data"] == base64.b64encode(img_bytes).decode("ascii")

    a_client = GeminiClient(test_config.models["asr"], api_key="media-secret-key")
    await a_client.generate("Transcribe clip.", audio_path=str(aud))
    a_parts = captured[1]["contents"][0]["parts"]
    assert a_parts[1]["inline_data"]["mime_type"] == "audio/wav"
    assert a_parts[1]["inline_data"]["data"] == base64.b64encode(aud_bytes).decode("ascii")

    # Verify DAGExecutor records VISION node latency & cost through RunTracker
    fake_small = FakeModelClient(["The chart shows 42.", "The chart shows 42."], model_name="small")
    fake_vision = FakeModelClient(["Bar value is 42."], model_name="gemini-3.5-flash-lite")
    reg = ClientRegistry(test_config, overrides={"small": fake_small, "vision": fake_vision})
    tracker = RunTracker(test_config, run_id="run_vision_test")
    executor = DAGExecutor(test_config, clients=reg, retriever=FakeRetriever(), tracker=tracker)
    plan = Plan(
        nodes=[
            PlanNode(id="vision_1", type=NodeType.VISION, deps=[]),
            PlanNode(id="llm_small", type=NodeType.SMALL_LLM, deps=["vision_1"]),
        ]
    )
    traces = await executor.run(plan, Query(text="Read chart", image_path=str(img)))
    vis_trace = [t for t in traces if t.type == NodeType.VISION][0]
    assert vis_trace.success is True
    assert vis_trace.tokens_in > 0
    assert vis_trace.cost_units > 0.0
    assert "Bar value is 42." in fake_small.calls[0]["prompt"]
