import os
from dotenv import load_dotenv

load_dotenv()

DENSE_MODEL = os.getenv("DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CROSS_ENCODER = os.getenv("CROSS_ENCODER", "cross-encoder/ms-marco-MiniLM-L-6-v2")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data")
DATASET = os.getenv("DATASET", "scifact")
TOP_K = int(os.getenv("TOP_K", 100))
RERANK_K = int(os.getenv("RERANK_K", 50))
SEED = 42
