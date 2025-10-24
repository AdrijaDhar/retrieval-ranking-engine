#!/usr/bin/env bash
set -e
python -m src.data.download_beir
python - <<'PY'
from beir.datasets.data_loader import GenericDataLoader
from src.config import DATASET, DENSE_MODEL
from src.data.download_beir import ensure_beir
from src.bm25.bm25_index import BM25Index
from src.dense.encode_corpus import encode_corpus
from src.dense.faiss_index import DenseIndex

path = ensure_beir(DATASET)
corpus, _, _ = GenericDataLoader(path).load(split="test")
print("Building BM25...")
bm = BM25Index(corpus)
print("Encoding corpus with:", DENSE_MODEL)
ids, emb = encode_corpus(DENSE_MODEL, corpus)
print("Building FAISS index...")
dx = DenseIndex(DENSE_MODEL, ids, emb)
print("Done. (Kept in-memory for this demo)")
PY
