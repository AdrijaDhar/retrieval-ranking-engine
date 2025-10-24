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

path = ensure_beir(DATASET)
corpus, queries, qrels = GenericDataLoader(path).load(split="test")
BM = BM25Index(corpus)
ids, emb = encode_corpus(DENSE_MODEL, corpus)
DX = DenseIndex(DENSE_MODEL, ids, emb)
HY = HybridRetriever(BM, DX, alpha=0.5)
CE = CrossEncoder(CROSS_ENCODER)

qids = list(queries.keys())[:100]
results = {}
for qid in qids:
    q = queries[qid]
    cands = HY.search(q, top_k=TOP_K)
    rer = CE.rerank(q, cands, corpus, top_k=RERANK_K)
    results[qid] = rer

print("nDCG@10:", ndcg_at_k(qrels, results, k=10))
print("Recall@10:", recall_at_k(qrels, results, k=10))
print("MRR@10:", mrr_at_k(qrels, results, k=10))
PY
