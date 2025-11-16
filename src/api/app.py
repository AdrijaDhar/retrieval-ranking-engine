from fastapi import FastAPI, Query
from pydantic import BaseModel
from ..config import DATASET, TOP_K, RERANK_K, DENSE_MODEL, CROSS_ENCODER
from ..data.download_beir import ensure_beir
from beir.datasets.data_loader import GenericDataLoader
from ..bm25.bm25_index import BM25Index
from ..dense.encode_corpus import encode_corpus
from ..dense.faiss_index import DenseIndex
from ..hybrid.hybrid_retriever import HybridRetriever
from ..rerank.cross_encoder import CrossEncoder
from ..utils.storage import append_jsonl, now_ts, ensure_dir
from fastapi.responses import Response
from fastapi import Body
from ..online.bandit import AlphaBandit
from fastapi import APIRouter
from pathlib import Path
from fastapi import FastAPI, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse, PlainTextResponse
from datetime import datetime
import json
import os
# existing
DATA_PATH = ensure_beir(DATASET)
corpus, queries, qrels = GenericDataLoader(DATA_PATH).load(split="test")






router = APIRouter()

app = FastAPI(title="Neural Retrieval & Ranking API")
LOG_DIR = ensure_dir("data/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
BANDIT_PATH = LOG_DIR / f"bandit_{DATASET}.json"
bandit = AlphaBandit.load(str(BANDIT_PATH))
from ..online.bandit import AlphaBandit

bandit = AlphaBandit.load(str(BANDIT_PATH))


DATA_PATH = ensure_beir(DATASET)

corpus, queries, qrels = GenericDataLoader(DATA_PATH).load(split="test")
from pathlib import Path
CACHE_DIR = Path(f"data/cache/{DATASET}")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

bm25 = BM25Index(corpus)

# Try loading cached dense index
_dense = DenseIndex.load(DENSE_MODEL, str(CACHE_DIR))
if _dense is None:
    ids, emb = encode_corpus(DENSE_MODEL, corpus)
    _dense = DenseIndex(DENSE_MODEL, ids, emb)
    _dense.save(str(CACHE_DIR))

bm25 = BM25Index(corpus)
ids, emb = encode_corpus(DENSE_MODEL, corpus)
_dense = DenseIndex(DENSE_MODEL, ids, emb)
hybrid = HybridRetriever(bm25, _dense, alpha=0.5)
ce = CrossEncoder(CROSS_ENCODER)

class SearchResponse(BaseModel):
    query: str
    shown_alpha: float
    results: list

@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="user query"),
    top_k: int = TOP_K,
    rerank_k: int = RERANK_K,
    alpha: float | None = Query(None, ge=0.0, le=1.0, description="weight for dense in hybrid; if omitted, bandit selects"),
    mode: str = Query("weighted", description="fusion mode: weighted or rrf")
):
    # choose alpha
    shown_alpha = float(alpha) if alpha is not None else float(bandit.select())
    hybrid.alpha = shown_alpha

    # retrieve + rerank
    candidates = hybrid.search(q, top_k=top_k, mode=mode)
    reranked = ce.rerank(q, candidates, corpus, top_k=rerank_k)

    # shape results
    out = []
    for doc_id, score in reranked:
        item = corpus[doc_id]
        out.append({
            "doc_id": doc_id,
            "title": item.get("title"),
            "text": (item.get("text") or "")[:300],
            "score": score
        })

    # log
    from ..utils.storage import append_jsonl, now_ts, ensure_dir
    ensure_dir(LOG_DIR)
    append_jsonl(LOG_DIR / f"search_{DATASET}.jsonl", {
        "ts": now_ts(),
        "dataset": DATASET,
        "query": q,
        "params": {"top_k": top_k, "rerank_k": rerank_k, "alpha": shown_alpha, "mode": mode},
        "results": out
    })

    return {"query": q, "shown_alpha": shown_alpha, "results": out}


@app.post("/feedback")
def feedback(
    q: str = Body(...),
    clicked_doc_id: str = Body(...),
    shown_alpha: float = Body(..., ge=0.0, le=1.0),
    reward: float = Body(1.0, description="1.0 for click; you can pass dwell time or graded reward too")
):
    from ..utils.storage import append_jsonl, now_ts
    # update bandit
    bandit.update(shown_alpha, reward)
    bandit.save(str(BANDIT_PATH))

    # log interaction
    append_jsonl(LOG_DIR / f"feedback_{DATASET}.jsonl", {
        "ts": now_ts(),
        "dataset": DATASET,
        "query": q,
        "clicked_doc_id": clicked_doc_id,
        "alpha": shown_alpha,
        "reward": reward
    })
    return {"ok": True, "alpha_stats": bandit.to_dict()}


from fastapi.responses import Response

@app.get("/")
def home():
    return {
        "message": "Neural Retrieval & Ranking API",
        "try": "/docs or /search?q=your+query"
    }

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/favicon.ico")
def favicon():
    # silence 404s from browsers asking for a favicon
    return Response(content=b"", media_type="image/x-icon")


from fastapi import Request
from datetime import datetime
import json
from pathlib import Path

FEEDBACK_LOG = Path("data/logs/feedback_scifact.jsonl")
BANDIT_STATE = Path("data/logs/bandit_scifact.json")

# at the top of app.py (make sure these are present)
from fastapi import FastAPI, Query, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse, PlainTextResponse
from pydantic import BaseModel
from pathlib import Path
from datetime import datetime
import json, os, traceback

# ... keep your existing objects like: LOG_DIR, BANDIT_PATH, bandit, etc.

class FeedbackIn(BaseModel):
    q: str
    clicked_doc_id: str
    shown_alpha: float
    reward: float = 1.0

@app.post("/feedback")
def feedback(payload: FeedbackIn):
    """
    Accepts: {"q": "...", "clicked_doc_id": "...", "shown_alpha": 0.6, "reward": 1.0}
    Logs JSONL to data/logs/feedback_<dataset>.jsonl and updates bandit state.
    """
    try:
        # 1) Ensure logs dir exists
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fb_log_path = LOG_DIR / f"feedback_{DATASET}.jsonl"

        # 2) Append JSONL line
        record = {
            "ts": datetime.utcnow().isoformat(),
            "dataset": DATASET,
            "query": payload.q,
            "clicked_doc_id": payload.clicked_doc_id,
            "alpha": float(payload.shown_alpha),
            "reward": float(payload.reward),
        }
        with fb_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        # 3) Update bandit (make sure `bandit` and `BANDIT_PATH` exist above)
        bandit.update(float(payload.shown_alpha), float(payload.reward))
        bandit.save(str(BANDIT_PATH))

        return {"ok": True, "saved_to": str(fb_log_path), "alpha_stats": bandit.to_dict()}

    except Exception as e:
        # Print full traceback to server logs and return a readable message
        traceback.print_exc()
        return PlainTextResponse(f"feedback error: {e}", status_code=500)

app.include_router(router)
@app.get("/logs/list")
def list_logs():
    files = []
    for f in sorted(LOG_DIR.glob("*.jsonl")) + sorted(LOG_DIR.glob("*.json")):
        files.append({"name": f.name, "size": f.stat().st_size})
    return {"dir": str(LOG_DIR), "files": files}

@app.get("/logs/tail")
def tail_log(name: str, n: int = 50):
    path = LOG_DIR / name
    if not path.exists():
        return PlainTextResponse("Not found", status_code=404)
    # naive tail
    lines = path.read_text(encoding="utf-8").splitlines()
    return PlainTextResponse("\n".join(lines[-n:]))

@app.get("/logs/download")
def download_log(name: str):
    path = LOG_DIR / name
    if not path.exists():
        return PlainTextResponse("Not found", status_code=404)
    return FileResponse(path, filename=name, media_type="text/plain")
