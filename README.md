# Neural Retrieval & Ranking Engine

Mini search system combining BM25 + Dense Embeddings + Transformer Cross-Encoder re-ranking.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/quickstart.sh
# open http://127.0.0.1:8000/docs and try /search?q=graph+neural+networks
```
