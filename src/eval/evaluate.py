import json
from ..utils.metrics import ndcg_at_k, recall_at_k, mrr_at_k

def evaluate_all(qrels, results, ks=(10, 20, 100)):
    out = {}
    for k in ks:
        out[f"ndcg@{k}"] = ndcg_at_k(qrels, results, k=k)
        out[f"recall@{k}"] = recall_at_k(qrels, results, k=k)
        out[f"mrr@{k}"] = mrr_at_k(qrels, results, k=k)
    return out

if __name__ == "__main__":
    import sys
    qrels = json.load(open(sys.argv[1]))
    results = json.load(open(sys.argv[2]))
    print(json.dumps(evaluate_all(qrels, results), indent=2))
