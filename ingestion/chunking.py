"""
Splits page-level documents into overlapping chunks and assigns
a deterministic, stable chunk_id to each chunk.

Deterministic IDs mean re-indexing the same file produces the same
IDs, which keeps evaluation datasets valid across runs.
"""

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(documents)

    file_hash = chunks[0].metadata.get("file_hash", "") if chunks else ""

    for position, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = position
        chunk.metadata["chunk_id"] = make_chunk_id(
            file_hash=chunk.metadata.get("file_hash", file_hash),
            position=position,
            text=chunk.page_content,
        )

    return chunks


def make_chunk_id(file_hash: str, position: int, text: str) -> str:
    """
    Deterministic ID: same file + same position + same text -> same ID.
    The text hash guards against silent changes if chunking settings change.
    """
    text_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{file_hash[:16]}_{position:05d}_{text_digest}"