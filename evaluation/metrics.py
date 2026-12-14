"""
Ranking metrics for retrieval evaluation.

Recall@K : fraction of relevant chunks found in the top K results.
MRR      : mean of 1/rank of the first relevant result per query.
"""


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    hits = relevant & set(retrieved_ids[:k])
    return len(hits) / len(relevant)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(results: list[dict]) -> float:
    """Each item must contain 'retrieved_ids' and 'relevant_ids'."""
    if not results:
        return 0.0
    scores = [
        reciprocal_rank(item["retrieved_ids"], item["relevant_ids"])
        for item in results
    ]
    return sum(scores) / len(scores)


def mean_recall_at_k(results: list[dict], k: int) -> float:
    if not results:
        return 0.0
    scores = [
        recall_at_k(item["retrieved_ids"], item["relevant_ids"], k)
        for item in results
    ]
    return sum(scores) / len(scores)