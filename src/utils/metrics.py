import math

def dcg_at_k(r, k):
    dcg = 0.0
    for i, rel in enumerate(r[:k], start=1):
        dcg += (2**rel - 1) / math.log2(i + 1)
    return dcg

def ndcg_at_k(qrels, results, k=10):
    ndcg_sum, n = 0.0, 0
    for qid, ranked in results.items():
        rels = [qrels.get(qid, {}).get(docid, 0) for docid, _ in ranked]
        ideal = sorted(qrels.get(qid, {}).values(), reverse=True)
        if not ideal:
            continue
        dcg = dcg_at_k(rels, k)
        idcg = dcg_at_k(ideal, k)
        if idcg > 0:
            ndcg_sum += dcg / idcg
            n += 1
    return ndcg_sum / max(n, 1)

def recall_at_k(qrels, results, k=10):
    s, n = 0.0, 0
    for qid, ranked in results.items():
        gold = set([d for d, rel in qrels.get(qid, {}).items() if rel > 0])
        if not gold:
            continue
        topk = set([d for d, _ in ranked[:k]])
        s += len(gold & topk) / len(gold)
        n += 1
    return s / max(n, 1)

def mrr_at_k(qrels, results, k=10):
    s, n = 0.0, 0
    for qid, ranked in results.items():
        rr = 0.0
        for i, (docid, _) in enumerate(ranked[:k], start=1):
            if qrels.get(qid, {}).get(docid, 0) > 0:
                rr = 1.0 / i
                break
        if qrels.get(qid):
            s += rr
            n += 1
    return s / max(n, 1)
