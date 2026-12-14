from langchain_core.documents import Document

from retrieval.hybrid_retrieval import reciprocal_rank_fusion


def _doc(chunk_id: str) -> Document:
    return Document(page_content=chunk_id, metadata={"chunk_id": chunk_id})


def test_rrf_prefers_documents_found_by_both_retrievers():
    dense = [_doc("a"), _doc("b"), _doc("c")]
    sparse = [_doc("c"), _doc("d"), _doc("a")]

    fused = reciprocal_rank_fusion([dense, sparse], k=60, top_k=3)
    ids = [d.metadata["chunk_id"] for d in fused]

    # "a" and "c" appear in both lists, so they should outrank "b" and "d"
    assert set(ids[:2]) == {"a", "c"}


def test_rrf_respects_top_k():
    dense = [_doc(str(i)) for i in range(10)]
    fused = reciprocal_rank_fusion([dense], top_k=3)
    assert len(fused) == 3


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []], top_k=5) == []