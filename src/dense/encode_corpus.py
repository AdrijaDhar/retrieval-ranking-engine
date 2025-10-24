from sentence_transformers import SentenceTransformer
from ..utils.text import normalize

def encode_corpus(model_name, corpus_dict):
    model = SentenceTransformer(model_name)
    ids = list(corpus_dict.keys())
    texts = [normalize((corpus_dict[d].get("title") or "") + " " + (corpus_dict[d].get("text") or "")) for d in ids]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    return ids, embeddings
