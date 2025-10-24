import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from ..utils.text import normalize
import os, json
import numpy as np
# src/dense/faiss_index.py

# Let type checkers know this symbol exists even if import fails
_FAISS_OK: bool = False

try:
    import faiss  # type: ignore
    _FAISS_OK = True
except Exception:
    _FAISS_OK = False

import os, json
import numpy as np
from sentence_transformers import SentenceTransformer
from ..utils.text import normalize


class DenseIndex:
    def __init__(self, model_name: str, ids, embeddings):
        """
        ids: list[str] aligned with embeddings
        embeddings: np.ndarray [N, D], expected L2-normalized for IP == cosine
        """
        self.model = SentenceTransformer(model_name)
        self.ids = list(ids)
        self.embeddings = np.asarray(embeddings, dtype=np.float32)

        # Build FAISS IP index if available; else fallback to NumPy matmul
        if _FAISS_OK:
            dim = self.embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.embeddings)
        else:
            self.index = None  # fallback path

    def search(self, query: str, top_k: int = 100):
        q_emb = self.model.encode(
            [normalize(query)],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        if _FAISS_OK and self.index is not None:
            D, I = self.index.search(q_emb, top_k)
            return [(self.ids[i], float(D[0][j])) for j, i in enumerate(I[0])]

        # Fallback: cosine similarity via dot product (embeddings & q_emb are normalized)
        sims = (self.embeddings @ q_emb.T).ravel()
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.ids[i], float(sims[i])) for i in top_idx]

    # ---------- Persistence ----------
    def save(self, cache_dir: str):
        os.makedirs(cache_dir, exist_ok=True)
        np.save(os.path.join(cache_dir, "dense_embeddings.npy"), self.embeddings)
        with open(os.path.join(cache_dir, "ids.json"), "w", encoding="utf-8") as f:
            json.dump(self.ids, f)
        if _FAISS_OK and getattr(self, "index", None) is not None:
            faiss.write_index(self.index, os.path.join(cache_dir, "faiss.index"))

    @classmethod
    def load(cls, model_name: str, cache_dir: str):
        ids_path = os.path.join(cache_dir, "ids.json")
        emb_path = os.path.join(cache_dir, "dense_embeddings.npy")
        if not (os.path.exists(ids_path) and os.path.exists(emb_path)):
            return None
        with open(ids_path, "r", encoding="utf-8") as f:
            ids = json.load(f)
        embeddings = np.load(emb_path)
        obj = cls(model_name, ids, embeddings)
        if _FAISS_OK:
            idx_path = os.path.join(cache_dir, "faiss.index")
            if os.path.exists(idx_path):
                obj.index = faiss.read_index(idx_path)
        return obj
