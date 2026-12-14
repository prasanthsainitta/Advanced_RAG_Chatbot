"""
Cross-encoder reranking.

A cross-encoder scores (question, passage) pairs jointly, which is
more accurate than comparing independent embeddings, but slower.
That is why it is applied only to the small fused candidate set.
"""

from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_cross_encoder(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name)


def rerank(
    question: str,
    documents: list[Document],
    model_name: str,
    top_k: int = 4,
) -> list[dict]:

    if not documents:
        return []

    model = get_cross_encoder(model_name)

    pairs = [(question, doc.page_content) for doc in documents]
    scores = model.predict(pairs)

    ranked = sorted(zip(documents, scores), key=lambda item: item[1], reverse=True)

    return [
        {"document": doc, "score": float(score)}
        for doc, score in ranked[:top_k]
    ]