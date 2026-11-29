import os
from typing import List, Tuple

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

DEFAULT_CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH") or DEFAULT_CHROMA_DB_PATH
COLLECTION_NAME = "documind_docs"

# ── Embeddings & Reranker Models ──────────────────────────────────────────────
_embeddings = None
_reranker = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        print("[*] Loading embedding model (all-MiniLM-L6-v2)...")
        _embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("[OK] Embedding model ready.")
    return _embeddings


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        print("[*] Loading Cross-Encoder reranker model (ms-marco-MiniLM-L-6-v2)...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        print("[OK] Cross-Encoder reranker model ready.")
    return _reranker


# ── Reranking Logic ───────────────────────────────────────────────────────────
def rerank_documents_with_scores(
    query: str,
    documents: List[Document],
    top_k: int = 5,
) -> List[Tuple[Document, float]]:
    """
    Rerank candidate documents using Cross-Encoder joint attention scoring.
    Returns (Document, score) pairs sorted by descending relevance score.
    """
    if not documents:
        return []

    try:
        reranker = get_reranker()
        pairs = [[query, doc.page_content] for doc in documents]
        scores = reranker.predict(pairs)
        scored_docs = sorted(
            zip(documents, (float(s) for s in scores)),
            key=lambda x: x[1],
            reverse=True,
        )
        return scored_docs[:top_k]
    except Exception as e:
        print(f"Reranker fallback note: {e}")
        return [(doc, 0.0) for doc in documents[:top_k]]


def rerank_documents(query: str, documents: List[Document], top_k: int = 5) -> List[Document]:
    """
    Rerank candidate documents using Cross-Encoder joint attention scoring.
    Inputs: query, candidate documents list (e.g. 20 chunks)
    Returns: top_k reranked documents sorted by relevance score
    """
    return [doc for doc, _ in rerank_documents_with_scores(query, documents, top_k=top_k)]


# ── Vector Store Operations ───────────────────────────────────────────────────
def get_vector_store() -> Chroma:
    """Get or create the persistent ChromaDB vector store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DB_PATH,
    )


def add_documents(documents: List[Document]) -> int:
    """Add chunked documents to ChromaDB."""
    vector_store = get_vector_store()
    vector_store.add_documents(documents)
    return len(documents)


def get_document_list() -> List[str]:
    """Return sorted list of unique uploaded filenames."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        collection = client.get_collection(COLLECTION_NAME)
        results = collection.get(include=["metadatas"])
        sources = sorted(
            {meta.get("source", "Unknown") for meta in results["metadatas"]}
        )
        return sources
    except Exception:
        return []


def delete_document_by_name(filename: str) -> bool:
    """Delete all chunks belonging to a specific filename from ChromaDB.

    Returns True if matching chunks were found and deleted, False otherwise.
    """
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        try:
            collection = client.get_collection(COLLECTION_NAME)
        except Exception:
            return False

        existing = collection.get(where={"source": filename}, include=[])
        if not existing or not existing.get("ids"):
            return False

        collection.delete(where={"source": filename})
        print(f"[OK] Chunks for '{filename}' removed from vector store.")
        return True
    except Exception as e:
        print(f"Delete note ({filename}): {e}")
        return False


def reset_vector_store():
    """Delete all documents from ChromaDB."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        client.delete_collection(COLLECTION_NAME)
        print("[OK] Vector store cleared.")
    except Exception as e:
        print(f"Reset note: {e}")
