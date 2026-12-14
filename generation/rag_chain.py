"""
Orchestrates the full question-answering pipeline:

    question -> dense + BM25 -> RRF -> cross-encoder -> LLM -> validated answer
"""

from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq

from config.settings import Settings
from generation.citations import (
    Citation,
    build_context,
    extract_cited_ids,
    format_references,
    validate_citations,
)
from generation.prompts import GREETING_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT
from ingestion.indexing import has_documents
from retrieval.dense_retrieval import dense_search
from retrieval.hybrid_retrieval import hybrid_search
from retrieval.reranker import rerank
from retrieval.sparse_retrieval import build_bm25_retriever, sparse_search


GREETINGS = {
    "hi", "hello", "helo", "hey", "hii", "hiii",
    "good morning", "good afternoon", "good evening",
    "how are you", "how r u",
}


@dataclass
class RAGResult:
    answer: str
    references: list[str] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)


def extract_response_text(response) -> str:
    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and block.get("text"):
                    parts.append(str(block["text"]))
                elif "text" in block:
                    parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()

    return str(content).strip()


def is_greeting(question: str) -> bool:
    return question.lower().strip() in GREETINGS


def format_history(messages: list[dict], last_n: int = 6) -> str:
    lines = []
    for message in messages[-last_n:]:
        role = message.get("role", "").upper()
        content = message.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class RAGPipeline:

    def __init__(
        self,
        settings: Settings,
        vectorstore: Chroma,
        llm: ChatGroq,
        reranker_fn=rerank,
    ):
        self.settings = settings
        self.vectorstore = vectorstore
        self.llm = llm
        self.reranker_fn = reranker_fn
        self._bm25 = None
        self._bm25_dirty = True

    def invalidate_index(self) -> None:
        """Call after uploads or deletions so BM25 is rebuilt."""
        self._bm25_dirty = True

    def _get_bm25(self):
        if self._bm25_dirty:
            self._bm25 = build_bm25_retriever(self.vectorstore)
            self._bm25_dirty = False
        return self._bm25

    def retrieve(self, question: str) -> tuple[list[dict], list]:
        s = self.settings

        dense = dense_search(self.vectorstore, question, k=s.dense_k)
        sparse = sparse_search(self._get_bm25(), question, k=s.sparse_k)

        fused = hybrid_search(
            dense, sparse, rrf_k=s.rrf_k, top_k=s.final_k
        )

        reranked = self.reranker_fn(
            question,
            fused,
            model_name=s.reranker_model,
            top_k=s.rerank_top_k,
        )
        return reranked, fused

    def answer(self, question: str, chat_history: list[dict]) -> RAGResult:

        if is_greeting(question):
            response = (
                ChatPromptTemplate.from_messages(
                    [("system", GREETING_SYSTEM_PROMPT), ("human", "{question}")]
                )
                | self.llm
            ).invoke({"question": question})
            return RAGResult(answer=extract_response_text(response))

        if not has_documents(self.vectorstore):
            return RAGResult(
                answer="📄 Please upload a PDF first so I can answer questions about it."
            )

        reranked, _ = self.retrieve(question)

        if not reranked:
            return RAGResult(
                answer="I couldn't find relevant information in the uploaded documents."
            )

        context, citations = build_context(reranked)

        prompt = ChatPromptTemplate.from_messages(
            [("system", RAG_SYSTEM_PROMPT), ("human", "{question}")]
        )

        response = (prompt | self.llm).invoke(
            {
                "context": context,
                "history": format_history(chat_history),
                "question": question,
            }
        )

        raw_answer = extract_response_text(response)
        clean_answer, invalid = validate_citations(raw_answer, citations)
        cited = extract_cited_ids(clean_answer)

        return RAGResult(
            answer=clean_answer,
            references=format_references(cited, citations),
            retrieved=[
                {
                    "citation_id": cid,
                    "source": c.source,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                }
                for cid, c in citations.items()
            ],
            invalid_citations=invalid,
        )