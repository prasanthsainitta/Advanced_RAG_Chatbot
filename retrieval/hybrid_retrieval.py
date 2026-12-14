"""
Hybrid retrieval: dense + sparse results fused with Reciprocal Rank Fusion.

RRF score for a document = sum over result lists of 1 / (k + rank).
It uses rank positions, so it does not need to compare raw cosine
similarities with BM25 scores, which live on different scales.
"""

from collections import defaultdict

from langchain_core.documents import Document


def reciprocal_rank_fusion(
    result_lists: list[list[Document]],
    k: int = 60,
    top_k: int = 10,
) -> list[Document]:

    scores: dict[str, float] = defaultdict(float)
    documents: dict[str, Document] = {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            chunk_id = doc.metadata["chunk_id"]
            scores[chunk_id] += 1.0 / (k + rank)
            documents.setdefault(chunk_id, doc)

    ranked_ids = sorted(scores, key=scores.get, reverse=True)

    return [documents[chunk_id] for chunk_id in ranked_ids[:top_k]]


def hybrid_search(
    dense_results: list[Document],
    sparse_results: list[Document],
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[Document]:
    """Fuses already-retrieved dense and sparse results."""
    return reciprocal_rank_fusion(
        [dense_results, sparse_results],
        k=rrf_k,
        top_k=top_k,
    )