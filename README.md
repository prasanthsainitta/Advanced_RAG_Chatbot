# Advanced RAG Chatbot

A document question-answering system built with LangChain, Gemini embeddings,
ChromaDB, BM25, Reciprocal Rank Fusion (RRF), cross-encoder reranking,
Groq, and Streamlit. Answers cite the exact source chunks they use.

## Architecture

```
PDFs -> PyPDFLoader -> RecursiveCharacterTextSplitter -> stable chunk IDs
     -> Gemini embeddings -> ChromaDB (dense index)
     -> BM25 (sparse index built from ChromaDB chunks)

Question -> Dense search (ChromaDB) + Sparse search (BM25)
         -> RRF fusion -> Cross-encoder reranker -> Top chunks
         -> Groq LLM with [S1]..[Sn] citations -> Citation validation -> Answer
```

## Design decisions

- **Hybrid retrieval.** Dense search handles meaning. BM25 handles exact
  identifiers, codes, and names. RRF merges both rankings by position, so no
  score normalization is needed.
- **Reranking.** A cross-encoder scores each (question, chunk) pair jointly.
  It is more accurate than embedding similarity but slower, so it runs only on
  the fused candidates.
- **Citations.** Each retrieved chunk gets an ID (S1, S2, ...). The prompt
  requires citations, and any citation that does not match a retrieved chunk
  is removed.
- **Stable chunk IDs.** Each ID is built from the file's SHA-256, the chunk
  position, and a hash of the chunk text, so evaluation labels stay valid.

## Evaluation

Metrics: Recall@5, Recall@10, and Mean Reciprocal Rank (MRR).
Dataset: `evaluation/test_dataset.json`, labelled by hand against real chunk IDs.

| Method | Recall@5 | Recall@10 | MRR |
|---|---|---|---|
| Dense | _fill in_ | _fill in_ | _fill in_ |
| BM25 | _fill in_ | _fill in_ | _fill in_ |
| Hybrid (RRF) | _fill in_ | _fill in_ | _fill in_ |
| Hybrid + Reranker | _fill in_ | _fill in_ | _fill in_ |

Run `python -m evaluation.run_evaluation` to reproduce these numbers.
The CSV report is written to `evaluation/reports/`.

## Project structure

```
app.py                    Streamlit UI
config/                   Settings loaded from .env
ingestion/                PDF loading, chunking, ChromaDB indexing
retrieval/                Dense, BM25, RRF, and cross-encoder reranking
generation/               Prompts, citations, RAG chain, LLM factory
evaluation/               Metrics, evaluator, dataset helper, runner
tests/                    Offline unit tests
scripts/                  API key check
```

## Setup

See the full step-by-step guide in `SETUP.md`.

Quick version:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
cp .env.example .env            # then add your keys
python -m scripts.check_api_keys
streamlit run app.py
```

## Tests

```bash
pytest -v
```

The tests run offline and do not need API keys.

## Limitations and future work

- The evaluation dataset is small. Metrics improve with 30 to 50 labelled questions.
- BM25 is rebuilt in memory from ChromaDB at the first query after each upload.
- Azure AI Search could replace ChromaDB and BM25 with a managed hybrid index.