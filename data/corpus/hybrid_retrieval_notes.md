# Hybrid Retrieval & Grounding Notes

NeuroRoute's retrieval layer indexes document chunks into a Qdrant collection named `neuroroute_docs` using 384-dimensional embeddings produced by `BAAI/bge-small-en-v1.5` via local FastEmbed ONNX inference (`onnx_threads = 1`, `fastembed_batch_size = 4`).

## Hybrid Fusion

When `hybrid = true`, retrieval fuses two complementary signals:
- **Dense Semantic Retrieval**: Cosine similarity search in Qdrant retrieving the top candidate passages.
- **Lexical BM25 Scoring**: Term-frequency / inverse-document-frequency ranking (`k1 = 1.5`, `b = 0.75`) over indexed chunks to preserve exact identifiers, parameter names, and acronyms.

Rankings are merged using Reciprocal Rank Fusion (RRF) with smoothing constant `rrf_k = 60`, computing `sum(1 / (60 + rank_i))`.

## Grounding Threshold

If the maximum dense cosine similarity among retrieved passages is below `min_similarity = 0.25`, the retriever marks `grounded = false` and confidence scoring treats `retrieval_similarity` as `0.0` (no grounding), enabling the escalation ladder to upgrade the model or add verification.
