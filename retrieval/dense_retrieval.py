"""
Dense (semantic) retrieval using Gemini embeddings stored in ChromaDB.
"""

from langchain_core.documents import Document
from langchain_chroma import Chroma


def dense_search(
    vectorstore: Chroma,
    question: str,
    k: int,
) -> list[Document]:

    return vectorstore.similarity_search(question, k=k)