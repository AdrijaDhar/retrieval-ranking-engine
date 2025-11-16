#!/usr/bin/env python3
import json, csv, sys
from pathlib import Path

LOG = Path("data/logs/feedback_scifact.jsonl")
OUT = Path("data/logs/feedback_scifact.csv")

if len(sys.argv) > 1:
    LOG = Path(sys.argv[1])
if len(sys.argv) > 2:
    OUT = Path(sys.argv[2])

OUT.parent.mkdir(parents=True, exist_ok=True)

with LOG.open("r", encoding="utf-8") as f, OUT.open("w", newline="", encoding="utf-8") as g:
    writer = csv.writer(g)
    writer.writerow(["ts", "query", "clicked_doc_id", "alpha", "reward"])
    for line in f:
        obj = json.loads(line)
        writer.writerow([
            obj.get("ts"),
            obj.get("query"),
            obj.get("clicked_doc_id"),
            obj.get("alpha"),
            obj.get("reward", 1.0)
        ])

print(f"Wrote {OUT}")
