#!/usr/bin/env bash
set -e
python - <<'PY'
from beir.datasets.data_loader import GenericDataLoader
from src.config import DATASET, TOP_K, RERANK_K, DENSE_MODEL, CROSS_ENCODER
from src.data.download_beir import ensure_beir
from src.bm25.bm25_index import BM25Index
from src.dense.encode_corpus import encode_corpus
from src.dense.faiss_index import DenseIndex
from src.hybrid.hybrid_retriever import HybridRetriever
from src.rerank.cross_encoder import CrossEncoder
from src.utils.metrics import ndcg_at_k, recall_at_k, mrr_at_k
from src.utils.storage import append_jsonl, now_ts, ensure_dir

path = ensure_beir(DATASET)
corpus, queries, qrels = GenericDataLoader(path).load(split="test")
BM = BM25Index(corpus)

# load cached dense or build
import os
from pathlib import Path
cache_dir = Path(f"data/cache/{DATASET}")
cache_dir.mkdir(parents=True, exist_ok=True)
DX = DenseIndex.load(DENSE_MODEL, str(cache_dir))
if DX is None:
    ids, emb = encode_corpus(DENSE_MODEL, corpus)
    DX = DenseIndex(DENSE_MODEL, ids, emb)
    DX.save(str(cache_dir))

HY = HybridRetriever(BM, DX, alpha=0.5)
CE = CrossEncoder(CROSS_ENCODER)

qids = list(queries.keys())[:100]
results = {}
for qid in qids:
    q = queries[qid]
    cands = HY.search(q, top_k=TOP_K)
    rer = CE.rerank(q, cands, corpus, top_k=RERANK_K)
    results[qid] = rer

metrics = {
    "ts": now_ts(),
    "dataset": DATASET,
    "model_dense": DENSE_MODEL,
    "model_cross": CROSS_ENCODER,
    "top_k": TOP_K, "rerank_k": RERANK_K, "alpha": 0.5,
    "ndcg@10": ndcg_at_k(qrels, results, k=10),
    "recall@10": recall_at_k(qrels, results, k=10),
    "mrr@10": mrr_at_k(qrels, results, k=10),
}
ensure_dir("data/logs")
append_jsonl("data/logs/metrics.jsonl", metrics)
print(metrics)
PY
