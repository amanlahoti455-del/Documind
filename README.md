# 🤖 DocuMind — Chat With Your Documents

> Production-grade Two-Stage RAG platform with Cross-Encoder Reranking, standalone query rewriting, real-time token streaming, and an empirical 25-question evaluation suite.

Built with **LangChain · Groq (`llama-3.3-70b-versatile`) · ChromaDB · Cross-Encoder Reranker · FastAPI · Vanilla JS**

---

## 🎯 Architecture & Key Features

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
│ Model: llama-3.3-70b-versatile -> Grounded Answer + Citations │
└──────────────────────────┬──────────────────────────────┘
```

### Core Features
- 🧠 **Two-Stage Retrieval Pipeline**: Combines fast bi-encoder vector retrieval ($K=20$) with Cross-Encoder joint-attention reranking ($K=5$) for maximum precision.
- 💬 **Session-Isolated Chat Memory**: `X-Session-ID` headers map conversation history to isolated sessions.
- 🔄 **Standalone Query Contextualization**: Follow-up questions (e.g., *"What is the reporting SLA?"*) are rewritten into standalone search queries using conversational history.
- ⚡ **Real-Time Token Streaming**: `POST /chat/stream` streams LLM tokens via Server-Sent Events (SSE).
- 📄 **Document Lifecycle & Deduplication**: Re-uploading a file automatically replaces old vector chunks; single-file deletion via `DELETE /documents/{filename}`.
- 📊 **25-Question Evaluation Benchmark**: Built-in evaluation suite (`eval_retrieval.py`) measuring **Hit-Rate@5** and **MRR@5** across Fact Lookups, Paraphrases, and Multi-Turn queries over a 15-page reference corpus.

---

## 🚀 Quick Start

### 1. Set Up Environment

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

## 📊 Empirical Retrieval Evaluation (20-Question Academic Benchmark)

DocuMind includes an offline evaluation benchmark suite (`backend/eval_retrieval.py`) evaluated over the landmark 15-page deep learning research paper ***Attention Is All You Need*** (*Vaswani et al., 2017*, 78 dense vector chunks):

Run the benchmark anytime:
```bash
python backend/eval_retrieval.py
```

### Benchmark Metric Results (*Vaswani et al., 2017* Corpus)

| Retrieval Architecture | Overall Hit-Rate@5 | Overall MRR@5 | Rank 1 Precision | Fact Lookups (N=8) | Paraphrases (N=8) | Multi-Turn (N=4) |
|---|---|---|---|---|---|---|
| **Baseline Vector Search (Raw Query K=5)** | **100.00%** | **0.9125** | 85.0% | 100.0% | 100.0% | 100.0% |
| **Two-Stage Retrieval (Rerank + Query Rewrite)** | **100.00%** | **0.9500** | **90.0%** | 100.0% | 100.0% | 100.0% |

> **Key Finding**: Evaluated over a real, dense academic paper, Two-Stage Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) increased Mean Reciprocal Rank from **0.9125 to 0.9500**, successfully reordering candidate snippets from Rank 4 and Rank 2 directly to **Rank 1**.

---

## 🧪 Unit Testing

DocuMind features a zero-dependency `unittest` integration test suite with mocked LLM calls:

```bash
python -m unittest backend/tests/test_api.py
```

---

## 🔌 API Endpoints Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves Frontend Web Application |
| `GET` | `/health` | Server Health Status Check |
| `POST` | `/upload` | Upload PDF (max 20MB, threadpool async, deduplicated) |
| `POST` | `/chat` | Standard JSON Q&A response (`{answer, sources}`) |
| `POST` | `/chat/stream` | Server-Sent Events (SSE) token streaming |
| `GET` | `/documents` | List indexed PDF filenames |
| `DELETE` | `/documents/{filename}` | Delete a single PDF and its vector chunks |
| `DELETE` | `/reset` | Clear all documents and session memory |

---

## 🛠️ Tech Stack

| Layer | Technology | Specification |
|---|---|---|
| **Stage 1 Vector Search** | ChromaDB + HuggingFace | `all-MiniLM-L6-v2` (384-dim, Local CPU) |
| **Stage 2 Reranking** | Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` (Local CPU) |
| **LLM Inference** | Groq Cloud Engine | `llama-3.3-70b-versatile` ($\tau=0.2$) |
| **Orchestration** | LangChain LCEL | Query rewriting & session memory |
| **Parsing** | PyMuPDF (`fitz`) | Page-by-page PDF extraction |
| **Backend** | FastAPI + Uvicorn | Async Python 3.11 ASGI Engine |
| **Frontend** | Vanilla JS / CSS3 | Glassmorphism SPA with SSE streaming |
