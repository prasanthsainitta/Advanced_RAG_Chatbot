from langchain_core.documents import Document

from ingestion.chunking import make_chunk_id, split_documents


def test_chunk_ids_are_deterministic():
    docs = [
        Document(
            page_content="word " * 500,
            metadata={"file_hash": "abc123", "source": "a.pdf", "page": 0},
        )
    ]
    first = split_documents(docs, chunk_size=200, chunk_overlap=20)
    second = split_documents(
        [Document(page_content=d.page_content, metadata=dict(d.metadata)) for d in docs],
        chunk_size=200,
        chunk_overlap=20,
    )
    assert [c.metadata["chunk_id"] for c in first] == [
        c.metadata["chunk_id"] for c in second
    ]


def test_chunk_ids_are_unique():
    docs = [
        Document(
            page_content="sentence number one. " * 300,
            metadata={"file_hash": "hashhash", "source": "a.pdf", "page": 0},
        )
    ]
    chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


def test_make_chunk_id_changes_with_text():
    a = make_chunk_id("hash", 0, "text one")
    b = make_chunk_id("hash", 0, "text two")
    assert a != b