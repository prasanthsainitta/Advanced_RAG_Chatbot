"""
Sparse (keyword) retrieval using BM25.

The BM25 index is built from the chunks persisted in ChromaDB, so it
survives app restarts and includes documents uploaded in earlier sessions.
"""

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_chroma import Chroma


def load_all_chunks(vectorstore: Chroma) -> list[Document]:
    data = vectorstore.get(include=["documents", "metadatas"])

    documents: list[Document] = []

    for chunk_id, content, metadata in zip(
        data.get("ids", []),
        data.get("documents", []),
        data.get("metadatas", []),
    ):
        metadata = dict(metadata or {})
        metadata["chunk_id"] = chunk_id
        documents.append(Document(page_content=content, metadata=metadata))

    return documents


def build_bm25_retriever(vectorstore: Chroma) -> BM25Retriever | None:
    documents = load_all_chunks(vectorstore)
    if not documents:
        return None
    return BM25Retriever.from_documents(documents)


def sparse_search(
    bm25_retriever: BM25Retriever | None,
    question: str,
    k: int,
) -> list[Document]:

    if bm25_retriever is None:
        return []

    bm25_retriever.k = k
    return bm25_retriever.invoke(question)