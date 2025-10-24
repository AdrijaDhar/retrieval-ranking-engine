from rank_bm25 import BM25Okapi
from ..utils.text import normalize

class BM25Index:
    def __init__(self, corpus_dict):
        self.doc_ids = list(corpus_dict.keys())
        texts = [normalize((corpus_dict[d].get("title") or "") + " " + (corpus_dict[d].get("text") or "")) for d in self.doc_ids]
        tokenized = [t.split() for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 100):
        toks = normalize(query).split()
        scores = self.bm25.get_scores(toks)
        pairs = list(zip(self.doc_ids, scores))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]
