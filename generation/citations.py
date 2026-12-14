"""
Builds numbered context blocks for the LLM and validates the citations
the LLM produces against the set that was actually provided.
"""

import re
from dataclasses import dataclass

from langchain_core.documents import Document


CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


@dataclass
class Citation:
    citation_id: str
    source: str
    page: int | None
    chunk_id: str | None


def build_context(reranked: list[dict]) -> tuple[str, dict[str, Citation]]:
    """
    Creates the context string and a lookup table from citation ID
    (S1, S2, ...) to its source metadata.
    """
    context_parts: list[str] = []
    citations: dict[str, Citation] = {}

    for index, item in enumerate(reranked, start=1):
        doc: Document = item["document"]
        citation_id = f"S{index}"

        raw_page = doc.metadata.get("page")
        # PyPDFLoader pages are 0-based; display them 1-based
        page = raw_page + 1 if isinstance(raw_page, int) else None

        citation = Citation(
            citation_id=citation_id,
            source=doc.metadata.get("source", "Unknown"),
            page=page,
            chunk_id=doc.metadata.get("chunk_id"),
        )
        citations[citation_id] = citation

        page_label = page if page is not None else "Unknown"
        context_parts.append(
            f"[{citation_id}]\n"
            f"SOURCE: {citation.source}\n"
            f"PAGE: {page_label}\n"
            f"CONTENT:\n{doc.page_content}"
        )

    return "\n\n".join(context_parts), citations


def extract_cited_ids(answer: str) -> set[str]:
    return set(CITATION_PATTERN.findall(answer))


def validate_citations(
    answer: str,
    valid_citations: dict[str, Citation],
) -> tuple[str, list[str]]:
    """
    Removes citation markers that do not match a retrieved chunk and
    returns the cleaned answer plus the list of invalid IDs found.
    """
    invalid: list[str] = []

    def _replace(match: re.Match) -> str:
        cid = match.group(1)
        if cid in valid_citations:
            return match.group(0)
        invalid.append(cid)
        return ""

    cleaned = CITATION_PATTERN.sub(_replace, answer)
    return cleaned, invalid


def format_references(
    cited_ids: set[str],
    citations: dict[str, Citation],
) -> list[str]:
    """Produces readable reference lines for the UI."""
    lines = []
    for cid in sorted(cited_ids, key=lambda x: int(x[1:])):
        c = citations[cid]
        page_text = f", Page {c.page}" if c.page is not None else ""
        lines.append(f"[{cid}] {c.source}{page_text}")
    return lines