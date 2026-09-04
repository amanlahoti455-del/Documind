import os
import sys
import json
import shutil
import tempfile
from typing import Dict, List

# Force UTF-8 output for Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langchain_core.messages import HumanMessage
import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from document_processor import chunk_documents, extract_text_from_pdf
from vector_store import rerank_documents
from rag_pipeline import contextualize_query

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PDF = os.path.join(BASE_DIR, "tests", "fixtures", "attention_is_all_you_need.pdf")
EVAL_SET_PATH = os.path.join(BASE_DIR, "eval_set.json")


def evaluate_pipeline():
    if not os.path.exists(FIXTURE_PDF) or not os.path.exists(EVAL_SET_PATH):
        print("X Fixture PDF or eval_set.json not found.")
        return

    print("======================================================================")
    print(" 🤖 DocuMind Retrieval Benchmark (Attention Is All You Need / 20 Queries)")
    print("======================================================================")

    # 1. Parse & Chunk Fixture PDF
    docs = extract_text_from_pdf(FIXTURE_PDF, "sample_doc.pdf")
    chunks = chunk_documents(docs)
    print(f"[*] Ingested {len(docs)} pages -> {len(chunks)} chunks.\n")

    # 2. Setup Embeddings & Temp Chroma Index
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    tmp_dir = tempfile.mkdtemp()
    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=tmp_dir,
            collection_name="eval_collection",
        )

        with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
            eval_queries: List[Dict] = json.load(f)

        total_queries = len(eval_queries)

        # Metrics accumulators
        base_hits = 0
        base_mrr_sum = 0.0

        rerank_hits = 0
        rerank_mrr_sum = 0.0

        type_metrics = {
            "fact_lookup": {"total": 0, "base_hits": 0, "rerank_hits": 0},
            "paraphrase": {"total": 0, "base_hits": 0, "rerank_hits": 0},
            "multi_turn": {"total": 0, "base_hits": 0, "rerank_hits": 0},
        }

        print(f"{'ID':<4} | {'Type':<12} | {'Baseline (Raw Follow-Up K=5)':<28} | {'Two-Stage (Rerank + Rewrite)':<30}")
        print("-" * 80)

        for q_item in eval_queries:
            q_id = q_item["id"]
            q_type = q_item["type"]
            expected_text = q_item.get("expected_text", "").lower()
            raw_q = q_item.get("raw_question", q_item.get("question", ""))

            # ── 1. Baseline Query (Raw follow-up question, direct Top-5 Vector Search) ──
            base_retriever = vector_store.as_retriever(search_kwargs={"k": 5})
            base_docs = base_retriever.invoke(raw_q)
            base_rank = 0
            for rank, d in enumerate(base_docs, 1):
                if expected_text in d.page_content.lower():
                    base_rank = rank
                    break

            if base_rank > 0:
                base_hits += 1
                base_mrr_sum += 1.0 / base_rank

            # ── 2. Two-Stage Reranked & Contextualized Retrieval ──
            history_msgs = [HumanMessage(content=h) for h in q_item.get("history", [])]
            if history_msgs:
                if os.getenv("GROQ_API_KEY"):
                    search_query = contextualize_query(raw_q, history_msgs)
                else:
                    search_query = q_item.get("standalone_query", raw_q)
            else:
                search_query = raw_q

            candidate_retriever = vector_store.as_retriever(search_kwargs={"k": 20})
            candidates = candidate_retriever.invoke(search_query)
            reranked_docs = rerank_documents(search_query, candidates, top_k=5)

            rerank_rank = 0
            for rank, d in enumerate(reranked_docs, 1):
                if expected_text in d.page_content.lower():
                    rerank_rank = rank
                    break

            if rerank_rank > 0:
                rerank_hits += 1
                rerank_mrr_sum += 1.0 / rerank_rank

            # Record per-type statistics
            if q_type in type_metrics:
                type_metrics[q_type]["total"] += 1
                if base_rank > 0:
                    type_metrics[q_type]["base_hits"] += 1
                if rerank_rank > 0:
                    type_metrics[q_type]["rerank_hits"] += 1

            base_res = f"HIT (Rank {base_rank})" if base_rank > 0 else "MISS"
            rerank_res = f"HIT (Rank {rerank_rank})" if rerank_rank > 0 else "MISS"
            print(f"{q_id:<4} | {q_type:<12} | {base_res:<28} | {rerank_res:<30}")

        # Compute Final Scores
        base_hr5 = (base_hits / total_queries) * 100
        base_mrr = base_mrr_sum / total_queries

        rerank_hr5 = (rerank_hits / total_queries) * 100
        rerank_mrr = rerank_mrr_sum / total_queries

        print("\n======================================================================")
        print(" 📊 Empirical Benchmark Results Summary:")
        print("======================================================================")
        print(f" Total Queries Tested          : {total_queries}")
        print(f" Baseline (Raw Query K=5)      : Hit-Rate@5 = {base_hr5:.2f}%, MRR@5 = {base_mrr:.4f}")
        print(f" Two-Stage (Rerank + Rewrite)  : Hit-Rate@5 = {rerank_hr5:.2f}%, MRR@5 = {rerank_mrr:.4f}")
        print("----------------------------------------------------------------------")
        print(" Category Breakdown (Hit-Rate@5):")
        for cat, stat in type_metrics.items():
            tot = stat["total"]
            if tot > 0:
                b_pct = (stat["base_hits"] / tot) * 100
                r_pct = (stat["rerank_hits"] / tot) * 100
                print(f"   - {cat:<12} (N={tot:<2}) : Baseline = {b_pct:.1f}%  |  Two-Stage Reranked = {r_pct:.1f}%")
        print("======================================================================\n")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    evaluate_pipeline()
