"""
Loads PDF files from disk or from Streamlit uploads and computes
SHA-256 hashes for duplicate detection.
"""

import hashlib
import tempfile
from pathlib import Path
from typing import Iterable

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def compute_sha256(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def load_pdf_from_bytes(file_bytes: bytes, filename: str, file_hash: str) -> list[Document]:
    """
    Writes the uploaded bytes to a uniquely named temporary file,
    loads its pages, and attaches metadata.

    A unique temp file avoids collisions when two uploads share a name.
    """
    safe_name = Path(filename).name

    with tempfile.NamedTemporaryFile(
        suffix=".pdf", delete=False
    ) as tmp:
        tmp.write(file_bytes)
        temp_path = Path(tmp.name)

    try:
        loader = PyPDFLoader(str(temp_path))
        pages = loader.load()

        for page in pages:
            page.metadata["source"] = safe_name
            page.metadata["file_hash"] = file_hash
            # PyPDFLoader stores 0-based page index in "page"
            page.metadata["page"] = page.metadata.get("page", 0)

        return pages

    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass


def iter_pdf_paths(folder: str | Path) -> Iterable[Path]:
    """Yields every PDF inside a folder (non-recursive)."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.glob("*.pdf") if p.is_file())
