"""
Central configuration for the application.

All tunable values are read from environment variables so that
the code never needs to change between machines or experiments.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    google_api_key: str | None

    groq_model: str
    embedding_model: str
    reranker_model: str

    chroma_dir: str
    collection_name: str
    temp_dir: str

    chunk_size: int
    chunk_overlap: int

    dense_k: int
    sparse_k: int
    final_k: int
    rerank_top_k: int

    rrf_k: int = 60
    llm_temperature: float = 0.2


def load_settings() -> Settings:
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),

        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001"),
        reranker_model=os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),

        chroma_dir=os.getenv("CHROMA_DIR", "chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "pdf_documents"),
        temp_dir=os.getenv("TEMP_DIR", "temp"),

        chunk_size=_get_int("CHUNK_SIZE", 1000),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 200),

        dense_k=_get_int("DENSE_K", 10),
        sparse_k=_get_int("SPARSE_K", 10),
        final_k=_get_int("FINAL_K", 10),
        rerank_top_k=_get_int("RERANK_TOP_K", 4),
        rrf_k=_get_int("RRF_K", 60),
    )


settings = load_settings()