"""
Checks that the Groq and Gemini API keys work before you run the app.

Usage (from the project root):
    python -m scripts.check_api_keys
"""

from config.settings import settings


def check_gemini_embeddings() -> None:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is missing from .env")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
    vector = embeddings.embed_query("hello world")
    print(f"[OK] Gemini embeddings  model={settings.embedding_model}  dimension={len(vector)}")


def check_groq_llm() -> None:
    from langchain_groq import ChatGroq

    if not settings.groq_api_key:
        raise SystemExit("GROQ_API_KEY is missing from .env")

    llm = ChatGroq(
        model=settings.groq_model,
        groq_api_key=settings.groq_api_key,
        temperature=0,
    )
    response = llm.invoke("Reply with the single word: OK")
    print(f"[OK] Groq LLM          model={settings.groq_model}  reply={response.content!r}")


if __name__ == "__main__":
    check_gemini_embeddings()
    check_groq_llm()
    print("\nAll API keys are working.")