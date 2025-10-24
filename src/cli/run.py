import argparse
import json
from beir.datasets.data_loader import GenericDataLoader
from ..config import DATASET, TOP_K, RERANK_K, DENSE_MODEL, CROSS_ENCODER
from ..data.download_beir import ensure_beir
from ..bm25.bm25_index import BM25Index
from ..dense.encode_corpus import encode_corpus
from ..dense.faiss_index import DenseIndex
from ..hybrid.hybrid_retriever import HybridRetriever
from ..rerank.cross_encoder import CrossEncoder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--query", required=True)
    ap.add_argument("--top_k", type=int, default=TOP_K)
    ap.add_argument("--rerank_k", type=int, default=RERANK_K)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    data_path = ensure_beir(args.dataset)
    corpus, queries, qrels = GenericDataLoader(data_path).load(split="test")

    bm25 = BM25Index(corpus)
    ids, emb = encode_corpus(DENSE_MODEL, corpus)
    dense = DenseIndex(DENSE_MODEL, ids, emb)
    hybrid = HybridRetriever(bm25, dense, alpha=args.alpha)
    ce = CrossEncoder(CROSS_ENCODER)

    cands = hybrid.search(args.query, top_k=args.top_k, mode="weighted")
    reranked = ce.rerank(args.query, cands, corpus, top_k=args.rerank_k)

    results = [{"doc_id": d, "score": s, "title": corpus[d].get("title"), "text": (corpus[d].get("text") or "")[:200]} for d, s in reranked]
    print(json.dumps({"query": args.query, "results": results}, indent=2))

if __name__ == "__main__":
    main()
