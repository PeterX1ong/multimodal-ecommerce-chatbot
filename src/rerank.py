"""Cross-encoder reranker (second stage for text queries).

The first stage scores the query and each product separately (CLIP vectors, BM25), so it can't
check whether a product actually answers the question. A cross-encoder reads the query and the
product text together and scores the pair, which is slower (one forward pass per pair) but
much more precise, so it is only run on the top ~30 candidates.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M params, trained on MS MARCO passage ranking),
loaded with plain transformers so no extra dependency is needed.
"""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoder:
    def __init__(self, model_name: str = RERANK_MODEL, device: str | None = None, max_length: int = 256):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.max_length = max_length

    @torch.no_grad()
    def score(self, query: str, docs: list[str], batch_size: int = 32) -> np.ndarray:
        """Relevance logit for each (query, doc) pair; higher = more relevant."""
        out = []
        for i in range(0, len(docs), batch_size):
            batch = self.tokenizer([query] * len(docs[i:i + batch_size]), docs[i:i + batch_size],
                                   truncation="only_second", max_length=self.max_length,
                                   padding=True, return_tensors="pt").to(self.device)
            out.append(self.model(**batch).logits[:, 0].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
