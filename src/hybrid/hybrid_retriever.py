from collections import defaultdict

def normalize_scores(pairs):
    if not pairs:
        return pairs
    scores = [s for _, s in pairs]
    mn, mx = min(scores), max(scores)
    if mx == mn:
        return [(d, 0.0) for d, _ in pairs]
    return [(d, (s - mn) / (mx - mn)) for d, s in pairs]

class HybridRetriever:
    def __init__(self, bm25_index, dense_index, alpha: float = 0.5):
        self.bm25 = bm25_index
        self.dense = dense_index
        self.alpha = alpha

    def search(self, query: str, top_k: int = 100, mode: str = "weighted"):
        b = normalize_scores(self.bm25.search(query, top_k))
        d = normalize_scores(self.dense.search(query, top_k))
        if mode == "rrf":
            ranks = defaultdict(float)
            for r, (doc, _) in enumerate(b, start=1):
                ranks[doc] += 1.0 / (60 + r)
            for r, (doc, _) in enumerate(d, start=1):
                ranks[doc] += 1.0 / (60 + r)
            merged = list(ranks.items())
        else:
            sb = {doc: s for doc, s in b}
            sd = {doc: s for doc, s in d}
            all_ids = set(sb) | set(sd)
            merged = []
            for doc in all_ids:
                score = (1 - self.alpha) * sb.get(doc, 0.0) + self.alpha * sd.get(doc, 0.0)
                merged.append((doc, score))
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged[:top_k]
