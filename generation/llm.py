from langchain_groq import ChatGroq

from config.settings import Settings


def build_llm(settings: Settings) -> ChatGroq:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    return ChatGroq(
        model=settings.groq_model,
        groq_api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
    )