# DocuMind — Grounded PDF Research Assistant

> Production-grade Two-Stage RAG platform with Cross-Encoder Reranking, conversational query rewriting, real-time SSE token streaming, page-level citations, and a 30-query multi-document evaluation suite.

Built with **LangChain · Groq (`openai/gpt-oss-120b`) · ChromaDB · Cross-Encoder Reranker · FastAPI · Vanilla JS**

---

## Interface Preview

**Archival Light Theme (with expanded page citation)**

![DocuMind Light Workspace](docs/preview-light.png)

**Obsidian Dark Theme (Markdown rendering & multi-citation response)**

![DocuMind Dark Workspace](docs/preview-dark.png)

---

## Architecture & Key Features

DocuMind uses a **Two-Stage Retrieval-Augmented Generation Architecture**:

```
[User Query / Contextualized Prompt]
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 1: Bi-Encoder Candidate Search (ChromaDB)         │
│ Model: all-MiniLM-L6-v2 -> Vector Search Top-20 Chunks  │
└──────────────────────────┬──────────────────────────────┘
                           │ 20 Candidate Chunks
                           ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 2: Cross-Encoder Reranking (Joint Attention)       │
│ Model: cross-encoder/ms-marco-MiniLM-L-6-v2             │
│ Scores (query, chunk) pairs -> Selects Top-5 Snippets    │
└──────────────────────────┬──────────────────────────────┘
                           │ Top-5 Reranked Context
                           ▼
┌─────────────────────────────────────────────────────────┐
│ Stage 3: LLM Response Generation (Groq Engine)          │
│ Model: openai/gpt-oss-120b -> Grounded Answer + Citations │
└──────────────────────────┬──────────────────────────────┘
```

### Core Features
- **Two-Stage Retrieval Pipeline**: Combines fast bi-encoder vector retrieval ($K=20$) with Cross-Encoder joint-attention reranking ($K=5$) for higher precision.
- **Session-Isolated Chat Memory**: `X-Session-ID` headers map conversation history to isolated sessions (`DELETE /chat` starts a fresh thread without deleting uploaded PDFs).
- **Standalone Query Contextualization**: Ambiguous follow-up questions (e.g., *"What is the timeout window?"*) are rewritten into standalone search queries using conversation history.
- **Real-Time Token Streaming**: `POST /chat/stream` streams LLM tokens and source citations over Server-Sent Events (SSE), with automatic JSON fallback.
- **Document Lifecycle & Deduplication**: Re-uploading a file automatically replaces old vector chunks; single-file deletion via `DELETE /documents/{filename}` (`404` when absent).
- **30-Query Multi-Document Benchmark**: Built-in evaluation suite (`eval_retrieval.py`) measuring **Hit-Rate@5**, **MRR@5**, **Rank-1 Precision**, and **Hallucination / OOD Resistance** across 93 chunks from two PDFs.

---

## Quick Start

### Option 1: Run with Docker (Recommended — Mac / Linux / Windows)

```bash
# 1. Create backend/.env from backend/.env.example and set GROQ_API_KEY
copy backend\.env.example backend\.env

# 2. Build and start (pre-caches models & persists ChromaDB volume)
docker compose up --build
```

Or build and run directly with `docker`:
```bash
docker build -t documind .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key_here documind
```

### Option 2: Run Locally with Python

```bash
cd backend

# Install dependencies
pip install -r requirements.txt

# Create .env file
copy .env.example .env
# Set your Groq API Key: GROQ_API_KEY=your_key_here

# Start the server
python main.py
```

Access the UI and REST API at: **`http://127.0.0.1:8000`**

---

## Empirical Retrieval & Hallucination Evaluation (30-Query Multi-Doc Suite)

DocuMind includes an evaluation benchmark (`backend/eval_retrieval.py`) across **two documents** (*Attention Is All You Need*, 15 pages / 78 chunks + *Enterprise AI Governance Policy*, 15 pages / 15 chunks = **93 chunks**):
- **24 Answerable Retrieval Queries** (`8` fact lookups, `10` paraphrases, `6` ambiguous multi-turn follow-ups), strictly verified on both **expected text and expected page number**.
- **6 Negative / Unanswerable Queries** (`4` out-of-domain queries + `2` adversarial entity-swap/missing-detail traps) measuring Cross-Encoder confidence separation and hallucination resistance.

Run the benchmark anytime:
```bash
python backend/eval_retrieval.py
```

### Retrieval Performance (24 Answerable Queries — Text + Page Verified)

| Retrieval Architecture | Overall Hit-Rate@5 | Overall MRR@5 | Rank 1 Precision | Fact Lookups (N=8) | Paraphrases (N=10) | Multi-Turn (N=6) |
|---|---|---|---|---|---|---|
| **Baseline Vector Search (Raw Query K=5)** | **87.50%** | **0.6229** | 50.0% | 100.0% HR@5 (0.9062 MRR) | 90.0% HR@5 (0.5667 MRR) | 66.7% HR@5 (0.3389 MRR) |
| **Two-Stage Retrieval (Rerank + Query Rewrite)** | **100.00%** | **0.8437** | **75.0%** | 100.0% HR@5 (0.9167 MRR) | 100.0% HR@5 (0.7583 MRR) | 100.0% HR@5 (0.8889 MRR) |

### Negative / Out-of-Domain Guardrail (6 Unanswerable Queries)

| Metric | Observed Result |
|---|---|
| **Mean Top Cross-Encoder Logit (Answerable vs. OOD)** | **+5.58** vs. **-10.49** |
| **OOD Confidence Rejection (`score < 0`)** | **4 / 4 (100.0%)** |
| **False-Fact Context Grounding (6 Negative Queries)** | **0 / 6 (0.0%)** |
| **Live LLM Abstention Rate (`openai/gpt-oss-120b`)** | **6 / 6 (100.0%)** |

> *(Evaluated end-to-end with live Groq API query rewriting and LLM abstention verification; falls back to `standalone_query` offline if `GROQ_API_KEY` is unset.)*

### Public Industry Benchmark — BEIR SciFact (`5,183` Abstracts, `N=100` Test Queries)

Evaluated DocuMind's retrieval stack (`all-MiniLM-L6-v2` + ChromaDB `K=20` → `ms-marco-MiniLM-L-6-v2`) against the public **BEIR SciFact** test set using `backend/eval_beir.py`:

```bash
python backend/eval_beir.py          # 100 test queries (pass --limit 0 for all 300)
```

| Stage | nDCG@5 | MRR@5 | Recall@5 | nDCG@10 | MRR@10 | Recall@10 | Hit-Rate@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1: Bi-Encoder Only (`all-MiniLM-L6-v2`)** | `0.6882` | `0.6632` | `78.60%` | `0.6996` | `0.6673` | `81.60%` | `83.00%` |
| **Two-Stage: + Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)** | **`0.7124`** | **`0.6955`** | **`79.02%`** | **`0.7376`** | **`0.7030`** | **`86.30%`** | **`87.00%`** |

---

## Unit Testing

DocuMind includes an isolated `unittest` API integration suite (`backend/tests/test_api.py`) using a temporary ChromaDB directory and mocked LLM calls:

```bash
python -m unittest backend/tests/test_api.py -v
```

---

## API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves Frontend Web Application |
| `GET` | `/health` | Server Health Status Check |
| `POST` | `/upload` | Upload PDF (max 20MB, threadpool async, deduplicated) |
| `POST` | `/chat` | Standard JSON Q&A response (`{answer, sources}`) |
| `POST` | `/chat/stream` | Server-Sent Events (SSE) token streaming |
| `DELETE` | `/chat` | Clear session chat history (keeps indexed PDFs) |
| `GET` | `/documents` | List indexed PDF filenames |
| `DELETE` | `/documents/{filename}` | Delete a single PDF and its vector chunks |
| `DELETE` | `/reset` | Clear all documents and all session memories |

---

## Tech Stack

| Layer | Technology | Specification |
|---|---|---|
| **Stage 1 Vector Search** | ChromaDB + HuggingFace | `all-MiniLM-L6-v2` (384-dim, Local CPU) |
| **Stage 2 Reranking** | Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` (Local CPU) |
| **LLM Inference** | Groq Cloud Engine | `openai/gpt-oss-120b` ($\tau=0.2$, `GROQ_MODEL` configurable) |
| **Orchestration** | LangChain LCEL | Query rewriting & session memory |
| **Parsing** | PyMuPDF (`fitz`) | Page-by-page PDF extraction |
| **Backend** | FastAPI + Uvicorn | Async Python 3.11 ASGI Engine |
| **Frontend** | Vanilla JS / CSS3 | Archival light/dark SPA with Markdown rendering & SSE streaming |
