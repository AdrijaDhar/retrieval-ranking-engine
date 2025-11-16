#!/usr/bin/env python3
import json, csv, sys
from pathlib import Path

LOG = Path("data/logs/search_scifact.jsonl")
OUT = Path("data/logs/search_scifact.csv")

if len(sys.argv) > 1:
    LOG = Path(sys.argv[1])
if len(sys.argv) > 2:
    OUT = Path(sys.argv[2])

OUT.parent.mkdir(parents=True, exist_ok=True)

with LOG.open("r", encoding="utf-8") as f, OUT.open("w", newline="", encoding="utf-8") as g:
    writer = csv.writer(g)
    writer.writerow(["ts", "query", "alpha", "mode", "doc_id", "title", "score"])
    for line in f:
        obj = json.loads(line)
        ts = obj.get("ts")
        q = obj.get("query")
        params = obj.get("params", {})
        alpha = params.get("alpha")
        mode = params.get("mode")
        for r in obj.get("results", []):
            writer.writerow([ts, q, alpha, mode, r.get("doc_id"), r.get("title"), r.get("score")])

print(f"Wrote {OUT}")
