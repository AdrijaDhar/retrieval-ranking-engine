from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

class CrossEncoder:
    def __init__(self, model_name: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def rerank(self, query: str, candidates, corpus_dict, top_k: int = 50):
        pairs = []
        for doc_id, _ in candidates[:top_k]:
            text = (corpus_dict[doc_id].get("title") or "") + " " + (corpus_dict[doc_id].get("text") or "")
            enc = self.tokenizer(query, text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
            logits = self.model(**enc).logits.squeeze().float().item()
            pairs.append((doc_id, logits))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs
