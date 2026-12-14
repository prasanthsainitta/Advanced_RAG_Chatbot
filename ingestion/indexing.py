"""
Handles writing chunks into ChromaDB and checking for duplicates.

Duplicate detection distinguishes between a real duplicate and an
indexing error. Errors are raised, not silently swallowed.
"""

from langchain_chroma import Chroma
from langchain_core.documents import Document


class DuplicateDocumentError(Exception):
    """Raised when a file with the same SHA-256 has already been indexed."""


def is_duplicate(vectorstore: Chroma, file_hash: str) -> bool:
    result = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1,
    )
    return bool(result and result.get("ids"))


def add_chunks(vectorstore: Chroma, chunks: list[Document]) -> int:
    if not chunks:
        return 0

    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    vectorstore.add_documents(documents=chunks, ids=ids)
    return len(chunks)


def delete_all(vectorstore: Chroma) -> int:
    data = vectorstore.get()
    ids = data.get("ids", [])
    if ids:
        vectorstore.delete(ids=ids)
    return len(ids)


def list_source_names(vectorstore: Chroma) -> list[str]:
    data = vectorstore.get(include=["metadatas"])
    names = {
        meta["source"]
        for meta in data.get("metadatas", [])
        if meta and meta.get("source")
    }
    return sorted(names)


def has_documents(vectorstore: Chroma) -> bool:
    data = vectorstore.get(limit=1)
    return bool(data.get("ids"))