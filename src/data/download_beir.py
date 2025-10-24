import os
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from ..config import DATA_DIR, DATASET

def ensure_beir(dataset: str = DATASET):
    out = os.path.join(DATA_DIR, "beir", dataset)
    if os.path.exists(os.path.join(out, "corpus.jsonl")):
        return out
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    data_path = util.download_and_unzip(url, os.path.join(DATA_DIR, "beir"))
    return data_path

if __name__ == "__main__":
    path = ensure_beir()
    print("Dataset ready at:", path)
