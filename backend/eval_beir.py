import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import argparse
import csv
import json
import math
import sys
import tempfile
import zipfile
from typing import Dict, List
from urllib.parse import urlparse

import httpx
from langchain_chroma import Chroma
from langchain_core.documents import Document

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from vector_store import get_embeddings, rerank_documents_with_scores

BEIR_SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
CACHE_DIR = os.path.join(tempfile.gettempdir(), "documind_beir_cache")


def _download_and_extract_scifact() -> str:
    dataset_dir = os.path.join(CACHE_DIR, "scifact")
    corpus_path = os.path.join(dataset_dir, "corpus.jsonl")
    if os.path.exists(corpus_path):
        return dataset_dir

    os.makedirs(CACHE_DIR, exist_ok=True)
    zip_path = os.path.join(CACHE_DIR, os.path.basename(urlparse(BEIR_SCIFACT_URL).path))

    print(f"[*] Downloading BEIR SciFact dataset from {BEIR_SCIFACT_URL}...")
    with httpx.stream("GET", BEIR_SCIFACT_URL, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)

    print("[*] Extracting scifact.zip...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(CACHE_DIR)
    return dataset_dir


def _load_beir_scifact(dataset_dir: str):
    corpus_docs: List[Document] = []
    with open(os.path.join(dataset_dir, "corpus.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            content = f"{title}\n{text}".strip() if title else text
            corpus_docs.append(Document(page_content=content, metadata={"doc_id": str(row["_id"])}))

    queries: Dict[str, str] = {}
    with open(os.path.join(dataset_dir, "queries.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]

    qrels: Dict[str, Dict[str, int]] = {}
    with open(os.path.join(dataset_dir, "qrels", "test.tsv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    return corpus_docs, queries, qrels


def _compute_metrics(retrieved_ids: List[str], relevant: Dict[str, int], k: int) -> Dict[str, float]:
    top_k = retrieved_ids[:k]

    hit = 1.0 if any(did in relevant for did in top_k) else 0.0

    mrr = 0.0
    for rank, did in enumerate(top_k, start=1):
        if did in relevant:
            mrr = 1.0 / rank
            break

    matched = sum(1 for did in top_k if did in relevant)
    recall = matched / len(relevant) if relevant else 0.0

    dcg = sum(
        relevant[did] / math.log2(rank + 1)
        for rank, did in enumerate(top_k, start=1)
        if did in relevant
    )
    ideal_rels = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {"hit": hit, "mrr": mrr, "recall": recall, "ndcg": ndcg}


def _get_or_build_scifact_index(corpus_docs: List[Document], embeddings) -> Chroma:
    db_dir = os.path.join(CACHE_DIR, "chroma_scifact")
    vector_store = Chroma(
        collection_name="beir_scifact",
        embedding_function=embeddings,
        persist_directory=db_dir,
    )
    existing_count = vector_store._collection.count()
    if existing_count == len(corpus_docs):
        print(f"[*] Using cached ChromaDB index ({existing_count} SciFact abstracts).")
        return vector_store

    if existing_count > 0:
        vector_store.delete_collection()
        vector_store = Chroma(
            collection_name="beir_scifact",
            embedding_function=embeddings,
            persist_directory=db_dir,
        )

    print(f"[*] Indexing {len(corpus_docs)} SciFact abstracts into ChromaDB (one-time cache)...")
    batch_size = 500
    for start in range(0, len(corpus_docs), batch_size):
        batch = corpus_docs[start : start + batch_size]
        vector_store.add_documents(batch)
        done = min(start + batch_size, len(corpus_docs))
        print(f"    Indexed {done}/{len(corpus_docs)} documents...")
    print("[OK] Indexing complete.")
    return vector_store


def evaluate_beir_scifact(limit: int = 100):
    dataset_dir = _download_and_extract_scifact()
    corpus_docs, queries, qrels = _load_beir_scifact(dataset_dir)

    test_qids = [qid for qid in qrels if qid in queries]
    if limit and limit > 0:
        test_qids = test_qids[:limit]

    print("========================================================================================")
    print(f" DocuMind Public Benchmark: BEIR SciFact ({len(corpus_docs)} abstracts, {len(test_qids)} test queries)")
    print("========================================================================================")

    embeddings = get_embeddings()
    rerank_documents_with_scores("warmup", corpus_docs[:2], top_k=1)

    vector_store = _get_or_build_scifact_index(corpus_docs, embeddings)
    print("\n[*] Running Bi-Encoder vs. Cross-Encoder evaluation...")

    totals = {
        "base_5": {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0},
        "base_10": {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0},
        "rerank_5": {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0},
        "rerank_10": {"hit": 0.0, "mrr": 0.0, "recall": 0.0, "ndcg": 0.0},
    }

    for idx, qid in enumerate(test_qids, start=1):
        query = queries[qid]
        relevant = qrels[qid]

        candidates = vector_store.similarity_search(query, k=20)
        base_ids = [d.metadata["doc_id"] for d in candidates]

        scored_reranked = rerank_documents_with_scores(query, candidates, top_k=10)
        rerank_ids = [d.metadata["doc_id"] for d, _ in scored_reranked]

        for key, ids, k in (
            ("base_5", base_ids, 5),
            ("base_10", base_ids, 10),
            ("rerank_5", rerank_ids, 5),
            ("rerank_10", rerank_ids, 10),
        ):
            m = _compute_metrics(ids, relevant, k)
            for metric_name, val in m.items():
                totals[key][metric_name] += val

        if idx % 20 == 0 or idx == len(test_qids):
            print(f"    Processed {idx}/{len(test_qids)} queries...")

    n = len(test_qids)
    print("\n========================================================================================")
    print(f" BEIR SciFact Results (N={n} queries | all-MiniLM-L6-v2 vs. + ms-marco-MiniLM-L-6-v2)")
    print("========================================================================================")
    for label, key in (
        ("Bi-Encoder Only @5   ", "base_5"),
        ("Two-Stage Rerank @5  ", "rerank_5"),
        ("Bi-Encoder Only @10  ", "base_10"),
        ("Two-Stage Rerank @10 ", "rerank_10"),
    ):
        t = totals[key]
        print(
            f" {label}: nDCG={t['ndcg']/n:.4f} | MRR={t['mrr']/n:.4f} | "
            f"Recall={t['recall']/n*100:.2f}% | Hit-Rate={t['hit']/n*100:.2f}%"
        )
    print("========================================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DocuMind retrieval on public BEIR SciFact.")
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of SciFact test queries to evaluate (0 = all 300).",
    )
    args = parser.parse_args()
    evaluate_beir_scifact(limit=args.limit)
