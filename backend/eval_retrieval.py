import os
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import shutil
import statistics
import sys
import tempfile
from typing import Dict, List

# Force UTF-8 output for Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

from document_processor import chunk_documents, extract_text_from_pdf
from rag_pipeline import SYSTEM_PROMPT, contextualize_query, get_llm
from vector_store import rerank_documents_with_scores

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIXTURE_ATTENTION = os.path.join(BASE_DIR, "tests", "fixtures", "attention_is_all_you_need.pdf")
FIXTURE_GOVERNANCE = os.path.join(BASE_DIR, "tests", "fixtures", "sample_doc.pdf")
EVAL_SET_PATH = os.path.join(BASE_DIR, "eval_set.json")

OOD_SCORE_THRESHOLD = 0.0
ABSTENTION_PHRASES = (
    "couldn't find",
    "could not find",
    "not in your uploaded documents",
    "not in the provided context",
    "not mentioned",
    "does not mention",
    "does not specify",
    "no information",
    "not specified",
    "cannot find",
)

load_dotenv(os.path.join(BASE_DIR, ".env"))


def _find_match_rank(docs: List, q_item: Dict) -> int:
    """Return 1-indexed rank of the first chunk matching expected text, page, and source."""
    expected_text = q_item.get("expected_text", "").lower()
    expected_file = q_item.get("expected_file")
    expected_pages = q_item.get("expected_pages")
    if not expected_pages and "expected_page" in q_item:
        expected_pages = [q_item["expected_page"]]

    for rank, doc in enumerate(docs, 1):
        if expected_file and doc.metadata.get("source") != expected_file:
            continue
        if expected_pages and doc.metadata.get("page") not in expected_pages:
            continue
        if expected_text in doc.page_content.lower():
            return rank
    return 0


def _check_llm_abstention(question: str, docs: List) -> bool:
    """Run live QA prompt and verify the LLM refuses to hallucinate out-of-context facts."""
    context = "\n\n---\n\n".join(doc.page_content for doc in docs)
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    answer = (prompt | llm | StrOutputParser()).invoke({"context": context, "question": question})
    lowered = answer.lower()
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)


def evaluate_pipeline():
    if (
        not os.path.exists(FIXTURE_ATTENTION)
        or not os.path.exists(FIXTURE_GOVERNANCE)
        or not os.path.exists(EVAL_SET_PATH)
    ):
        print("X Fixture PDFs or eval_set.json not found.")
        return

    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        eval_queries: List[Dict] = json.load(f)

    answerable_queries = [q for q in eval_queries if q["type"] != "unanswerable"]
    negative_queries = [q for q in eval_queries if q["type"] == "unanswerable"]
    live_llm = bool(os.getenv("GROQ_API_KEY"))

    print("========================================================================================")
    print(f" DocuMind Multi-Doc Evaluation ({len(eval_queries)} Queries: {len(answerable_queries)} Retrieval + {len(negative_queries)} Negative)")
    print("========================================================================================")

    # 1. Parse & Chunk Multi-Document Corpus (Academic Paper + Enterprise Governance Policy)
    docs_attention = extract_text_from_pdf(FIXTURE_ATTENTION, "attention_is_all_you_need.pdf")
    docs_governance = extract_text_from_pdf(FIXTURE_GOVERNANCE, "sample_doc.pdf")
    chunks = chunk_documents(docs_attention + docs_governance)
    print(
        f"[*] Corpus: attention_is_all_you_need.pdf ({len(docs_attention)}p) + "
        f"sample_doc.pdf ({len(docs_governance)}p) -> {len(chunks)} chunks."
    )
    print(
        "[*] LLM Mode: "
        + ("Live Groq API (Query Rewrite + Abstention Check)" if live_llm else "Offline (standalone_query fallback + Cross-Encoder Confidence Gate)")
        + "\n"
    )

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
            collection_name="eval_multi_doc",
        )

        base_hits = 0
        base_p1_hits = 0
        base_mrr_sum = 0.0

        rerank_hits = 0
        rerank_p1_hits = 0
        rerank_mrr_sum = 0.0

        answerable_top_scores: List[float] = []

        type_metrics = {
            "fact_lookup": {"total": 0, "base_hits": 0, "rerank_hits": 0, "base_mrr": 0.0, "rerank_mrr": 0.0},
            "paraphrase": {"total": 0, "base_hits": 0, "rerank_hits": 0, "base_mrr": 0.0, "rerank_mrr": 0.0},
            "multi_turn": {"total": 0, "base_hits": 0, "rerank_hits": 0, "base_mrr": 0.0, "rerank_mrr": 0.0},
        }

        print(f"{'ID':<3} | {'Type':<12} | {'Baseline (K=5)':<18} | {'Two-Stage (K=20->5)':<20} | {'Top CE Score'}")
        print("-" * 76)

        for q_item in answerable_queries:
            q_id = q_item["id"]
            q_type = q_item["type"]
            raw_q = q_item.get("raw_question", q_item.get("question", ""))

            # ── 1. Baseline: Raw query direct Top-5 Vector Search ──
            base_docs = vector_store.similarity_search(raw_q, k=5)
            base_rank = _find_match_rank(base_docs, q_item)

            if base_rank > 0:
                base_hits += 1
                base_mrr_sum += 1.0 / base_rank
                if base_rank == 1:
                    base_p1_hits += 1

            # ── 2. Two-Stage: Contextualize -> Vector K=20 -> Cross-Encoder Top-5 ──
            history_msgs = [HumanMessage(content=h) for h in q_item.get("history", [])]
            if history_msgs:
                search_query = (
                    contextualize_query(raw_q, history_msgs)
                    if live_llm
                    else q_item.get("standalone_query", raw_q)
                )
            else:
                search_query = raw_q

            candidates = vector_store.similarity_search(search_query, k=20)
            scored_reranked = rerank_documents_with_scores(search_query, candidates, top_k=5)

            reranked_docs = [doc for doc, _ in scored_reranked]
            top_ce_score = scored_reranked[0][1] if scored_reranked else -99.0
            answerable_top_scores.append(top_ce_score)

            rerank_rank = _find_match_rank(reranked_docs, q_item)
            if rerank_rank > 0:
                rerank_hits += 1
                rerank_mrr_sum += 1.0 / rerank_rank
                if rerank_rank == 1:
                    rerank_p1_hits += 1

            if q_type in type_metrics:
                stat = type_metrics[q_type]
                stat["total"] += 1
                if base_rank > 0:
                    stat["base_hits"] += 1
                    stat["base_mrr"] += 1.0 / base_rank
                if rerank_rank > 0:
                    stat["rerank_hits"] += 1
                    stat["rerank_mrr"] += 1.0 / rerank_rank

            base_res = f"HIT (Rank {base_rank})" if base_rank > 0 else "MISS"
            rerank_res = f"HIT (Rank {rerank_rank})" if rerank_rank > 0 else "MISS"
            print(f"{q_id:<3} | {q_type:<12} | {base_res:<18} | {rerank_res:<20} | {top_ce_score:>6.2f}")

        # ── 3. Unanswerable / Hallucination Resistance Evaluation ──
        ood_scores: List[float] = []
        ood_rejected = 0
        ood_total = 0
        false_grounding_hits = 0
        llm_abstained = 0

        print("\n--- Negative / Unanswerable Queries (Hallucination Resistance) ---")
        for nq in negative_queries:
            q_text = nq["question"]
            subtype = nq.get("subtype", "ood")
            forbidden = [t.lower() for t in nq.get("forbidden_terms", [])]

            candidates = vector_store.similarity_search(q_text, k=20)
            scored_reranked = rerank_documents_with_scores(q_text, candidates, top_k=5)

            top_docs = [doc for doc, _ in scored_reranked]
            top_ce_score = scored_reranked[0][1] if scored_reranked else -99.0

            matched_forbidden = any(
                term in doc.page_content.lower()
                for doc in top_docs
                for term in forbidden
            )
            if matched_forbidden:
                false_grounding_hits += 1

            status_note = f"CE={top_ce_score:.2f}"
            if subtype == "ood":
                ood_total += 1
                ood_scores.append(top_ce_score)
                if top_ce_score < OOD_SCORE_THRESHOLD:
                    ood_rejected += 1
                    status_note += " (OOD rejected)"
                else:
                    status_note += " (OOD above threshold)"

            if live_llm:
                abstained = _check_llm_abstention(q_text, top_docs)
                if abstained:
                    llm_abstained += 1
                status_note += f" | LLM_Abstain={abstained}"

            print(f"{nq['id']:<3} | {subtype:<12} | {status_note:<38} | {q_text}")

        # Compute Final Retrieval Summary
        n_ans = len(answerable_queries)
        base_hr5 = (base_hits / n_ans) * 100
        base_p1 = (base_p1_hits / n_ans) * 100
        base_mrr = base_mrr_sum / n_ans

        rerank_hr5 = (rerank_hits / n_ans) * 100
        rerank_p1 = (rerank_p1_hits / n_ans) * 100
        rerank_mrr = rerank_mrr_sum / n_ans

        print("\n========================================================================================")
        print(" Empirical Benchmark Summary (Multi-Doc Text + Page Verified)")
        print("========================================================================================")
        print(f" Answerable Queries            : {n_ans} (93 chunks across 2 PDFs)")
        print(
            f" Baseline (Raw Query K=5)      : Hit-Rate@5 = {base_hr5:.2f}%, "
            f"MRR@5 = {base_mrr:.4f}, Rank-1 = {base_p1:.1f}%"
        )
        print(
            f" Two-Stage (Rerank + Rewrite)  : Hit-Rate@5 = {rerank_hr5:.2f}%, "
            f"MRR@5 = {rerank_mrr:.4f}, Rank-1 = {rerank_p1:.1f}%"
        )
        print("----------------------------------------------------------------------------------------")
        print(" Category Breakdown:")
        for cat, stat in type_metrics.items():
            tot = stat["total"]
            if tot > 0:
                b_hr = (stat["base_hits"] / tot) * 100
                r_hr = (stat["rerank_hits"] / tot) * 100
                b_m = stat["base_mrr"] / tot
                r_m = stat["rerank_mrr"] / tot
                print(
                    f"   - {cat:<12} (N={tot:<2}) : Baseline HR@5={b_hr:>5.1f}% MRR={b_m:.4f} | "
                    f"Two-Stage HR@5={r_hr:>5.1f}% MRR={r_m:.4f}"
                )
        print("----------------------------------------------------------------------------------------")
        print(" Hallucination & Out-of-Domain Resistance:")
        mean_ans_ce = statistics.mean(answerable_top_scores) if answerable_top_scores else 0.0
        mean_ood_ce = statistics.mean(ood_scores) if ood_scores else 0.0
        ood_pct = (ood_rejected / ood_total * 100.0) if ood_total else 0.0
        print(f"   - Mean Top Cross-Encoder Score : Answerable = {mean_ans_ce:+.2f} | OOD = {mean_ood_ce:+.2f}")
        print(f"   - OOD Confidence Rejection (<0): {ood_rejected}/{ood_total} ({ood_pct:.1f}%)")
        print(f"   - False-Fact Context Grounding : {false_grounding_hits}/{len(negative_queries)} (0% ideal)")
        if live_llm:
            abst_pct = (llm_abstained / len(negative_queries) * 100.0) if negative_queries else 0.0
            print(f"   - Live LLM Abstention Rate     : {llm_abstained}/{len(negative_queries)} ({abst_pct:.1f}%)")
        else:
            print("   - Live LLM Abstention Rate     : Skipped (set GROQ_API_KEY to evaluate end-to-end)")
        print("========================================================================================\n")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    evaluate_pipeline()
