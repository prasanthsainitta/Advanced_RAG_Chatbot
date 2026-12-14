"""
Helper to inspect indexed chunks so you can label relevant chunk IDs
for your evaluation questions.

Usage:
    python -m evaluation.build_dataset
"""

from config.settings import settings
from ingestion.indexing import list_source_names
from langchain_chroma import Chroma
from retrieval.sparse_retrieval import load_all_chunks
from evaluation.evaluator import load_dataset  # noqa: F401  (kept for reuse)

from langchain_google_genai import GoogleGenerativeAIEmbeddings


def main() -> None:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
    vectorstore = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )

    print("Sources indexed:", list_source_names(vectorstore))
    print("-" * 80)

    for doc in load_all_chunks(vectorstore):
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"{doc.metadata['chunk_id']}  |  {doc.metadata['source']}  |  {preview}...")


if __name__ == "__main__":
    main()