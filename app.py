"""
Streamlit entry point. Handles only UI concerns; all RAG logic lives
in the ingestion, retrieval, and generation packages.
"""

import streamlit as st
from dataclasses import replace

from config.settings import settings
from generation.llm import build_llm
from generation.rag_chain import RAGPipeline, RAGResult
from ingestion.chunking import split_documents
from ingestion.document_loader import compute_sha256, load_pdf_from_bytes
from ingestion.indexing import (
    add_chunks,
    delete_all,
    is_duplicate,
    list_source_names,
)
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings


st.set_page_config(page_title="AI RAG Chatbot", page_icon="🤖", layout="wide")


# ------------------------------------------------------------
# API key checks
# ------------------------------------------------------------

def _secret(name: str) -> str | None:
    try:
        return st.secrets[name]
    except Exception:
        return None


GROQ_API_KEY = _secret("GROQ_API_KEY") or settings.groq_api_key
GOOGLE_API_KEY = _secret("GOOGLE_API_KEY") or settings.google_api_key

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY is not configured. Add it to your .env file.")
    st.stop()

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY is not configured. Add it to your .env file.")
    st.stop()


# ------------------------------------------------------------
# Cached resources
# ------------------------------------------------------------

@st.cache_resource
def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=GOOGLE_API_KEY,
    )


@st.cache_resource
def get_vectorstore():
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_dir,
    )


@st.cache_resource
def get_pipeline():
    runtime_settings = replace(
        settings,
        groq_api_key=GROQ_API_KEY,
        google_api_key=GOOGLE_API_KEY,
    )
    return RAGPipeline(
        settings=runtime_settings,
        vectorstore=get_vectorstore(),
        llm=build_llm(runtime_settings),
    )

# ------------------------------------------------------------
# Ingestion flow
# ------------------------------------------------------------

def process_uploaded_pdf(uploaded_file) -> tuple[bool, str]:
    filename = uploaded_file.name
    file_bytes = uploaded_file.getvalue()
    file_hash = compute_sha256(file_bytes)

    vectorstore = get_vectorstore()

    # Duplicate check: real errors propagate instead of being hidden.
    if is_duplicate(vectorstore, file_hash):
        return False, f"⚠️ **{filename}** has already been uploaded."

    pages = load_pdf_from_bytes(file_bytes, filename, file_hash)
    if not pages:
        return False, "❌ Could not extract text from the PDF."

    chunks = split_documents(
        pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        return False, "❌ No text chunks were created."

    add_chunks(vectorstore, chunks)
    get_pipeline().invalidate_index()

    return True, (
        f"✅ **{filename}** added.\n\n"
        f"📄 Pages: **{len(pages)}**\n\n"
        f"🧩 Chunks: **{len(chunks)}**"
    )


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.header("📚 Knowledge Base")

    try:
        names = list_source_names(get_vectorstore())
    except Exception as e:
        names = []
        st.error(f"Could not read knowledge base: {e}")

    if names:
        st.write(f"**{len(names)} document(s):**")
        for name in names:
            st.write(f"📄 {name}")
    else:
        st.info("No documents uploaded yet.")

    st.divider()
    st.subheader("⚙️ AI Configuration")
    st.caption(f"Groq model: `{settings.groq_model}`")
    st.caption(f"Embedding: `{settings.embedding_model}`")
    st.caption(f"Reranker: `{settings.reranker_model}`")
    st.caption(f"Retrieval: dense k={settings.dense_k}, BM25 k={settings.sparse_k}, final k={settings.final_k}")

    st.divider()

    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        removed = delete_all(get_vectorstore())
        get_pipeline().invalidate_index()
        st.success(f"Removed {removed} chunks.")
        st.rerun()

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Powered by Groq + Gemini + ChromaDB + BM25 + Cross-encoder")


# ------------------------------------------------------------
# Upload section
# ------------------------------------------------------------

st.title("🤖 AI RAG Chatbot")
st.markdown(
    "Upload PDF documents and ask questions. Answers include chunk-level citations."
)

st.subheader("📄 Upload Documents")

uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files and st.button("🚀 Process PDFs", type="primary"):
    with st.spinner("Processing PDFs..."):
        for uploaded in uploaded_files:
            try:
                ok, message = process_uploaded_pdf(uploaded)
            except Exception as e:
                ok, message = False, f"❌ Error processing **{uploaded.name}**: `{e}`"
            (st.success if ok else st.warning)(message)
    st.rerun()


# ------------------------------------------------------------
# Chat
# ------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

st.subheader("💬 Chat with your documents")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("references"):
            with st.expander("📚 Sources"):
                for ref in message["references"]:
                    st.write(f"📄 {ref}")

question = st.chat_input("Ask something about your PDFs...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = get_pipeline().answer(
                    question, st.session_state.messages[:-1]
                )
            except Exception as e:
                from generation.rag_chain import RAGResult
                result = RAGResult(
                    answer=f"❌ An error occurred while generating the response:\n\n`{e}`"
                )

        st.markdown(result.answer)
        if result.references:
            with st.expander("📚 Sources"):
                for ref in result.references:
                    st.write(f"📄 {ref}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "references": result.references,
        }
    )


st.markdown(
    """
    <div style="text-align: right; padding: 10px;">
        Developed by <b>Sai Prasanth Nitta</b>
    </div>
    """,
    unsafe_allow_html=True,
)