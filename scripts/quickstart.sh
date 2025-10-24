#!/usr/bin/env bash
set -e
python -m src.data.download_beir
uvicorn src.api.app:app --reload --port 8000
# Open http://127.0.0.1:8000/docs
