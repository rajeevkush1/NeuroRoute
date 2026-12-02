"""Qdrant + FastEmbed hybrid (dense + BM25 RRF) retriever adapter.

Supports connecting to a running Qdrant server via QDRANT_URL with clean
fallback to local disk-backed Qdrant storage when no server is running.
Also shares the FastEmbed embedding model for self-consistency similarity.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import hashlib
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from core.config import NeuroRouteConfig, RetrievalConfig, load_config

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_EMBEDDER_CACHE: dict[tuple[str, int], TextEmbedding] = {}
_QDRANT_LOCAL_CACHE: dict[str, QdrantClient] = {}
logger = logging.getLogger("neuroroute.retriever")


def _close_local_qdrant_clients() -> None:
    for client in list(_QDRANT_LOCAL_CACHE.values()):
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
    _QDRANT_LOCAL_CACHE.clear()


atexit.register(_close_local_qdrant_clients)


def get_embedder(model_name: str, threads: int = 1) -> TextEmbedding:
    """Reuse a single ONNX FastEmbed instance per model to avoid RAM spikes."""
    key = (model_name, threads)
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = TextEmbedding(model_name=model_name, threads=threads)
    return _EMBEDDER_CACHE[key]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return max(0.0, min(1.0, float(np.dot(a, b) / denom)))


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]]) -> list[float]:
    if not query_tokens or not docs_tokens:
        return [0.0] * len(docs_tokens)
    n_docs = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs_tokens:
        df.update(set(d))

    k1 = 1.5
    b = 0.75
    scores: list[float] = []
    for doc in docs_tokens:
        tf = Counter(doc)
        dl = len(doc)
        s = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            freq = tf[q]
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            s += idf * ((freq * (k1 + 1.0)) / max(1e-9, denom))
        scores.append(s)
    return scores


class HybridRetriever:
    """Dense (FastEmbed + Qdrant) + BM25 lexical fusion via Reciprocal Rank Fusion."""

    def __init__(self, config: NeuroRouteConfig) -> None:
        self.config = config
        self.rcfg: RetrievalConfig = config.retrieval
        self._client: QdrantClient | None = None
        self._corpus_cache: list[dict[str, Any]] | None = None

    def _get_client(self) -> QdrantClient:
        if self._client is not None:
            return self._client

        url = self.config.resolve_env(self.rcfg.url_env, "")
        if url:
            try:
                remote = QdrantClient(url=url, timeout=2.0, check_compatibility=False)
                remote.get_collections()
                self._client = remote
                return self._client
            except Exception:  # noqa: BLE001 - fall back to embedded local Qdrant
                pass

        local_dir = str(Path(self.rcfg.local_path).resolve())
        if local_dir not in _QDRANT_LOCAL_CACHE:
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            try:
                _QDRANT_LOCAL_CACHE[local_dir] = QdrantClient(path=local_dir)
            except RuntimeError as exc:
                if "already accessed by another instance" not in str(exc):
                    raise
                logger.warning(
                    "Local Qdrant path %s is locked by another process; using in-memory Qdrant fallback.",
                    local_dir,
                )
                _QDRANT_LOCAL_CACHE[local_dir] = QdrantClient(":memory:")
        self._client = _QDRANT_LOCAL_CACHE[local_dir]
        return self._client

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        embedder = get_embedder(self.rcfg.embedding_model, threads=self.rcfg.onnx_threads)
        vecs = list(embedder.embed(texts, batch_size=self.rcfg.fastembed_batch_size))
        return [np.asarray(v, dtype=np.float32) for v in vecs]

    def ensure_collection(self) -> None:
        client = self._get_client()
        existing = {c.name for c in client.get_collections().collections}
        if self.rcfg.collection not in existing:
            client.create_collection(
                collection_name=self.rcfg.collection,
                vectors_config=qmodels.VectorParams(
                    size=self.rcfg.embedding_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def ingest_documents(self, docs: list[dict[str, Any]]) -> int:
        """Embed and upsert document chunks into Qdrant."""
        if not docs:
            return 0
        self.ensure_collection()
        texts = [str(d["text"]) for d in docs]
        vectors = self.embed(texts)
        points: list[qmodels.PointStruct] = []
        for doc, vec in zip(docs, vectors, strict=True):
            raw_id = f"{doc.get('source_doc', '')}:{doc.get('chunk_id', 0)}:{doc['text'][:64]}"
            pid = int(hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:15], 16)
            points.append(
                qmodels.PointStruct(
                    id=pid,
                    vector=vec.tolist(),
                    payload={
                        "text": doc["text"],
                        "source_doc": doc.get("source_doc", ""),
                        "title": doc.get("title", ""),
                        "chunk_id": doc.get("chunk_id", 0),
                    },
                )
            )
        client = self._get_client()
        client.upsert(collection_name=self.rcfg.collection, points=points)
        self._corpus_cache = None
        return len(points)

    def _load_all_payloads(self) -> list[dict[str, Any]]:
        if self._corpus_cache is not None:
            return self._corpus_cache
        client = self._get_client()
        existing = {c.name for c in client.get_collections().collections}
        if self.rcfg.collection not in existing:
            self._corpus_cache = []
            return []
        all_docs: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            points, next_offset = client.scroll(
                collection_name=self.rcfg.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = dict(p.payload or {})
                payload["_id"] = p.id
                all_docs.append(payload)
            if next_offset is None:
                break
            offset = next_offset
        self._corpus_cache = all_docs
        return all_docs

    def search_sync(self, query_text: str, *, top_k: int | None = None) -> dict[str, Any]:
        k = top_k or self.rcfg.top_k
        client = self._get_client()
        existing = {c.name for c in client.get_collections().collections}
        if self.rcfg.collection not in existing:
            return {
                "passages": [],
                "max_similarity": 0.0,
                "mean_similarity": 0.0,
                "grounded": False,
            }

        q_vec = self.embed([query_text])[0].tolist()
        dense_limit = max(k * 3, 15)
        dense_hits = client.query_points(
            collection_name=self.rcfg.collection,
            query=q_vec,
            limit=dense_limit,
            with_payload=True,
        ).points

        dense_by_id: dict[Any, tuple[int, float, dict[str, Any]]] = {}
        for rank, pt in enumerate(dense_hits, start=1):
            sim = max(0.0, min(1.0, float(pt.score)))
            dense_by_id[pt.id] = (rank, sim, dict(pt.payload or {}))

        if not self.rcfg.hybrid:
            ranked_items = sorted(dense_by_id.items(), key=lambda x: x[1][0])[:k]
            passages = [
                {
                    "id": pid,
                    "text": payload.get("text", ""),
                    "source_doc": payload.get("source_doc", ""),
                    "title": payload.get("title", ""),
                    "dense_score": round(sim, 4),
                    "rrf_score": round(1.0 / (self.rcfg.rrf_k + rank), 6),
                }
                for pid, (rank, sim, payload) in ranked_items
            ]
        else:
            all_docs = self._load_all_payloads()
            q_tokens = _tokenize(query_text)
            docs_tokens = [_tokenize(str(d.get("text", ""))) for d in all_docs]
            bm25 = _bm25_scores(q_tokens, docs_tokens)
            bm25_ranked = sorted(
                zip(all_docs, bm25, strict=True),
                key=lambda x: x[1],
                reverse=True,
            )
            bm25_by_id: dict[Any, tuple[int, float, dict[str, Any]]] = {}
            for rank, (doc, bscore) in enumerate(bm25_ranked[:dense_limit], start=1):
                if bscore > 0:
                    bm25_by_id[doc["_id"]] = (rank, float(bscore), doc)

            candidate_ids = set(dense_by_id.keys()) | set(bm25_by_id.keys())
            fused: list[tuple[float, dict[str, Any]]] = []
            for pid in candidate_ids:
                rrf = 0.0
                dense_sim = 0.0
                bm25_s = 0.0
                payload: dict[str, Any] = {}
                if pid in dense_by_id:
                    d_rank, dense_sim, payload = dense_by_id[pid]
                    rrf += 1.0 / (self.rcfg.rrf_k + d_rank)
                if pid in bm25_by_id:
                    b_rank, bm25_s, b_payload = bm25_by_id[pid]
                    rrf += 1.0 / (self.rcfg.rrf_k + b_rank)
                    if not payload:
                        payload = b_payload
                fused.append(
                    (
                        rrf,
                        {
                            "id": pid,
                            "text": payload.get("text", ""),
                            "source_doc": payload.get("source_doc", ""),
                            "title": payload.get("title", ""),
                            "dense_score": round(dense_sim, 4),
                            "bm25_score": round(bm25_s, 4),
                            "rrf_score": round(rrf, 6),
                        },
                    )
                )
            fused.sort(key=lambda x: x[0], reverse=True)
            passages = [item for _, item in fused[:k]]

        sims = [float(p["dense_score"]) for p in passages]
        max_sim = max(sims) if sims else 0.0
        mean_sim = sum(sims) / len(sims) if sims else 0.0
        return {
            "passages": passages,
            "max_similarity": round(max_sim, 4),
            "mean_similarity": round(mean_sim, 4),
            "grounded": max_sim >= self.rcfg.min_similarity,
        }

    async def search(self, query_text: str, *, top_k: int | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.search_sync, query_text, top_k=top_k)


def load_corpus_chunks(
    corpus_dir: str | Path, *, chunk_chars: int = 420, overlap: int = 60
) -> list[dict[str, Any]]:
    """Read markdown/txt/jsonl corpus documents into overlapping passage chunks."""
    root = Path(corpus_dir)
    if not root.exists():
        return []
    chunks: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".jsonl":
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                chunks.append(
                    {
                        "source_doc": obj.get("source_doc", rel),
                        "title": obj.get("title", path.stem),
                        "chunk_id": idx,
                        "text": str(obj["text"]).strip(),
                    }
                )
        elif path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            buf = ""
            chunk_idx = 0
            for para in paragraphs:
                if len(buf) + len(para) + 2 <= chunk_chars:
                    buf = f"{buf}\n\n{para}".strip()
                else:
                    if buf:
                        chunks.append(
                            {
                                "source_doc": rel,
                                "title": path.stem,
                                "chunk_id": chunk_idx,
                                "text": buf,
                            }
                        )
                        chunk_idx += 1
                    tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
                    buf = f"{tail}\n\n{para}".strip() if tail else para
            if buf:
                chunks.append(
                    {
                        "source_doc": rel,
                        "title": path.stem,
                        "chunk_id": chunk_idx,
                        "text": buf,
                    }
                )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest corpus docs into Qdrant for NeuroRoute")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--corpus", default="data/corpus")
    args = parser.parse_args()

    cfg = load_config(args.config)
    docs = load_corpus_chunks(args.corpus)
    retriever = HybridRetriever(cfg)
    count = retriever.ingest_documents(docs)
    print(f"Ingested {count} chunks into collection '{cfg.retrieval.collection}'.")


if __name__ == "__main__":
    main()
