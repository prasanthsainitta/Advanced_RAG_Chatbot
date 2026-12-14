from langchain_core.documents import Document

from generation.citations import (
    build_context,
    extract_cited_ids,
    validate_citations,
)


def _item(source: str, page: int, chunk_id: str, text: str) -> dict:
    return {
        "document": Document(
            page_content=text,
            metadata={"source": source, "page": page, "chunk_id": chunk_id},
        ),
        "score": 1.0,
    }


def test_build_context_assigns_sequential_ids_and_1_based_pages():
    items = [
        _item("policy.pdf", 4, "c1", "Leave is 20 days."),
        _item("handbook.pdf", 0, "c2", "Probation is 3 months."),
    ]
    context, citations = build_context(items)

    assert set(citations) == {"S1", "S2"}
    assert citations["S1"].page == 5
    assert citations["S2"].page == 1
    assert "[S1]" in context and "[S2]" in context


def test_validate_citations_removes_hallucinated_ids():
    _, citations = build_context([_item("a.pdf", 0, "c1", "text")])
    answer = "Leave is 20 days [S1] and bonus is 5% [S9]."

    cleaned, invalid = validate_citations(answer, citations)

    assert "[S9]" not in cleaned
    assert "[S1]" in cleaned
    assert invalid == ["S9"]


def test_extract_cited_ids():
    assert extract_cited_ids("Fact [S1] and [S3][S1].") == {"S1", "S3"}