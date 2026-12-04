"""Shared offline fixtures for NeuroRoute tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.config import NeuroRouteConfig, load_config
from core.types import ModelResponse


class FakeModelClient:
    """Deterministic fake ModelClient for fast offline testing."""

    def __init__(
        self, responses: list[str] | None = None, *, fail: bool = False, model_name: str = "fake"
    ) -> None:
        self.responses = list(responses or ["42"])
        self.fail = fail
        self.model_name = model_name
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        image_path: str | None = None,
        audio_path: str | None = None,
    ) -> ModelResponse:
        idx = len(self.calls)
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "image_path": image_path,
                "audio_path": audio_path,
            }
        )
        if self.fail:
            raise RuntimeError("simulated model outage")
        text = self.responses[min(idx, len(self.responses) - 1)]
        return ModelResponse(
            text=text,
            tokens_in=max(10, len(prompt) // 4),
            tokens_out=max(4, len(text) // 4),
            model_name=self.model_name,
        )


class FakeRetriever:
    """Deterministic in-memory retriever + trigram embedder without network/ONNX."""

    def __init__(
        self, passages: list[dict[str, Any]] | None = None, *, max_similarity: float = 0.82
    ) -> None:
        self.passages = passages or [
            {
                "id": 1,
                "text": "The rrf_k constant is 60 and min_similarity is 0.25.",
                "source_doc": "hybrid_retrieval_notes.md",
                "title": "hybrid_retrieval_notes",
                "dense_score": max_similarity,
                "rrf_score": 0.032,
            }
        ]
        self.max_similarity = max_similarity
        self.calls: list[str] = []

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        vecs: list[np.ndarray] = []
        for t in texts:
            arr = np.zeros(32, dtype=np.float32)
            cleaned = " ".join(t.lower().split())
            for i in range(max(1, len(cleaned) - 2)):
                tri = cleaned[i : i + 3]
                h = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:8], 16)
                arr[h % 32] += 1.0
            norm = float(np.linalg.norm(arr))
            if norm > 0:
                arr /= norm
            vecs.append(arr)
        return vecs

    async def search(self, query_text: str, *, top_k: int | None = None) -> dict[str, Any]:
        self.calls.append(query_text)
        k = top_k or len(self.passages)
        hits = self.passages[:k]
        sims = [float(p.get("dense_score", self.max_similarity)) for p in hits]
        max_sim = max(sims) if sims else 0.0
        return {
            "passages": hits,
            "max_similarity": max_sim,
            "mean_similarity": sum(sims) / len(sims) if sims else 0.0,
            "grounded": max_sim >= 0.25,
        }

    def ingest_documents(self, docs: list[dict[str, Any]]) -> int:
        return len(docs)


@pytest.fixture
def test_config(tmp_path: Path) -> NeuroRouteConfig:
    cfg = load_config("config.yaml", load_dotenv_file=False)
    cfg.learning.run_log_db = str(tmp_path / "runs.sqlite")
    cfg.logging.trace_dir = str(tmp_path / "traces")
    cfg.estimator.classifier.path = str(tmp_path / "estimator.joblib")
    cfg.confidence.calibration.path = str(tmp_path / "calibrator.joblib")
    cfg.retrieval.local_path = str(tmp_path / "qdrant_db")
    cfg.benchmark.output_dir = str(tmp_path / "results")
    cfg.paths.results_dir = str(tmp_path / "results")
    cfg.paths.models_dir = str(tmp_path / "models")
    return cfg
