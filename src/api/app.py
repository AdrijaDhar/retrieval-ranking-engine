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
router = APIRouter()

app = FastAPI(title="Neural Retrieval & Ranking API")
LOG_DIR = ensure_dir("data/logs")
BANDIT_PATH = LOG_DIR / f"bandit_{DATASET}.json"
bandit = AlphaBandit.load(str(BANDIT_PATH))

class SearchResponse(BaseModel):
    query: str
    results: list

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

@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="user query"),
    top_k: int = TOP_K,
    rerank_k: int = RERANK_K,
    alpha: float = Query(0.5, ge=0.0, le=1.0, description="weight for dense in hybrid"),
    mode: str = Query("weighted", description="fusion mode: weighted or rrf")
):
    hybrid.alpha = alpha
    candidates = hybrid.search(q, top_k=top_k, mode=mode)
    reranked = ce.rerank(q, candidates, corpus, top_k=rerank_k)
    out = []
    for doc_id, score in reranked:
        item = corpus[doc_id]
        out.append({
            "doc_id": doc_id,
            "title": item.get("title"),
            "text": (item.get("text") or "")[:300],
            "score": score
        })
    # log to JSONL
    append_jsonl(LOG_DIR / f"search_{DATASET}.jsonl", {
        "ts": now_ts(),
        "dataset": DATASET,
        "query": q,
        "params": {"top_k": top_k, "rerank_k": rerank_k, "alpha": alpha, "mode": mode},
        "results": out
    })
    return {"query": q, "results": out}

@router.post("/feedback")
def feedback(
    q: str = Body(...),
    clicked_doc_id: str = Body(...),
    shown_alpha: float = Body(..., ge=0.0, le=1.0),
    reward: float = Body(1.0, description="1.0 for click, could be dwell-time based")
):
    # update bandit
    bandit.update(shown_alpha, reward)
    bandit.save(str(BANDIT_PATH))

    # also log the feedback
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

@app.post("/feedback")

async def feedback(request: Request):
    data = await request.json()
    data["timestamp"] = datetime.utcnow().isoformat()

    # Append to JSONL log
    FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_LOG, "a") as f:
        f.write(json.dumps(data) + "\n")

    # Optional: basic alpha bandit tracking
    alpha = data.get("shown_alpha")
    reward = data.get("reward", 1.0)
    try:
        if BANDIT_STATE.exists():
            bandit = json.loads(BANDIT_STATE.read_text())
        else:
            bandit = {"alpha_stats": {}}

        if alpha not in bandit["alpha_stats"]:
            bandit["alpha_stats"][alpha] = {"count": 0, "sum_reward": 0.0}

        bandit["alpha_stats"][alpha]["count"] += 1
        bandit["alpha_stats"][alpha]["sum_reward"] += reward
        BANDIT_STATE.write_text(json.dumps(bandit, indent=2))
    except Exception as e:
        print(f"[WARN] Failed to update bandit: {e}")

    return {"status": "ok", "received": data}
app.include_router(router)
