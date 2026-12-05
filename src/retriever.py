"""Part 2b: multimodal retrieval over the FAISS indexes.

Two-stage retrieval:
  1. Candidate generation - FAISS search on BOTH indexes (same-modality and cross-modal).
  2. Re-scoring - for every candidate compute
         score = sim(query, same-modality vector) + alpha * sim(query, cross-modal vector)
     e.g. text query: cos(q, product text) + alpha * cos(q, product image).

Why not Reciprocal Rank Fusion? We tried it first: RRF only looks at ranks, so a product
ranked #1 by the strong same-modality search but missing from the weaker cross-modal list
lost to products ranked mediocre in both. Image->product R@1 dropped from 0.998 to 0.743.
Score fusion with alpha=0.5 (tuned in evaluation) keeps image R@1 ~1.0 and lifts text R@5.
Text scores also get a hubness penalty (beta, see __init__).

Hybrid retrieval (text queries): CLIP's text encoder squeezes everything into 77 tokens and matches
"gist", so questions with exact identifiers ("E-flite 13G servo", "MightySkins ... DJI Tello") or
attribute words ("batteries", "material") often miss. A BM25 keyword index over name + description
adds exact lexical matching:  score += gamma * BM25(query, product) / max BM25 for this query.
"""
import re
from dataclasses import dataclass

import faiss
import numpy as np
import pandas as pd
from PIL import Image
from rank_bm25 import BM25Okapi

from src.config import IMAGE_INDEX_IDS_PATH, IMAGE_INDEX_PATH, PRODUCTS_PATH, TEXT_INDEX_PATH
from src.embed import ClipEncoder

DEFAULT_ALPHA = 0.5   # weight of the cross-modal similarity
DEFAULT_BETA = 0.5    # strength of the hubness penalty (text queries)
DEFAULT_GAMMA = 0.5   # weight of the BM25 keyword score (text queries); 0 = CLIP only.
                      # Tuned with `python -m src.evaluate --sweep-gamma`: gains plateau after 0.5, and a
                      # lower weight keeps CLIP in charge of vague queries (higher gamma matched "car ride" literally).

# Field labels from full_text and generic question words carry no product information.
STOPWORDS = set("""
a an and are as at be by can do does for from has have how i in is it its me my of on or our product products
the this that these to was what when where which who why will with you your about name category selling price
specification technical details make sure fits entering model number tell show picture photo image looking
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


@dataclass
class Hit:
    pos: int          # row in products.parquet
    score: float      # fused similarity score
    product: dict


class MultimodalRetriever:
    def __init__(self, encoder: ClipEncoder | None = None, alpha: float = DEFAULT_ALPHA,
                 beta: float = DEFAULT_BETA, gamma: float = DEFAULT_GAMMA):
        self.products = pd.read_parquet(PRODUCTS_PATH)
        self.encoder = encoder or ClipEncoder()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.text_index = faiss.read_index(str(TEXT_INDEX_PATH))
        n = len(self.products)

        # Vectors aligned to product rows, used for exact re-scoring of candidates.
        self.text_vecs = self.text_index.reconstruct_n(0, self.text_index.ntotal)
        self.image_vecs = np.zeros_like(self.text_vecs)
        self.has_image = np.zeros(n, dtype=bool)
        if IMAGE_INDEX_PATH.exists():
            self.image_index = faiss.read_index(str(IMAGE_INDEX_PATH))
            self.image_ids = np.load(IMAGE_INDEX_IDS_PATH)
            self.image_vecs[self.image_ids] = self.image_index.reconstruct_n(0, self.image_index.ntotal)
            self.has_image[self.image_ids] = True
        else:
            self.image_index, self.image_ids = None, None

        # Hubness correction (CSLS-style): generic product texts sit close to *every* query
        # (e.g. "I'd Rather Be Playing Board Games" topped half of all searches). Penalise each
        # product by its mean similarity to its 10 nearest neighbouring products.
        sims, _ = self.text_index.search(self.text_vecs, 11)
        self.text_hubness = sims[:, 1:].mean(axis=1)

        # BM25 keyword index. The name is repeated so title words outweigh long spec text.
        docs = (self.products["name"] + " " + self.products["name"] + " " + self.products["full_text"]).tolist()
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])

    def _bm25_scores(self, text: str) -> np.ndarray:
        """BM25 over all products, scaled to [0, 1] by the best match for this query."""
        scores = self.bm25.get_scores(tokenize(text))
        top = scores.max()
        return scores / top if top > 0 else scores

    # --- stage 1: candidate generation ---
    def _candidates(self, vec: np.ndarray, pool: int) -> set[int]:
        _, idx = self.text_index.search(vec, pool)
        cands = {int(i) for i in idx[0] if i >= 0}
        if self.image_index is not None:
            _, idx = self.image_index.search(vec, pool)
            cands |= {int(self.image_ids[i]) for i in idx[0] if i >= 0}
        return cands

    # --- stage 2: fused scores ---
    def _text_query_scores(self, q: np.ndarray, cands: np.ndarray) -> np.ndarray:
        same = self.text_vecs[cands] @ q
        cross = self.image_vecs[cands] @ q
        if self.has_image.any():  # products without an image get the average cross score (neutral)
            fill = cross[self.has_image[cands]].mean() if self.has_image[cands].any() else 0.0
            cross = np.where(self.has_image[cands], cross, fill)
        return same - self.beta * self.text_hubness[cands] + self.alpha * cross

    def _image_query_scores(self, q: np.ndarray, cands: np.ndarray) -> np.ndarray:
        same = np.where(self.has_image[cands], self.image_vecs[cands] @ q, -1.0)
        cross = self.text_vecs[cands] @ q
        return same + self.alpha * cross

    # --- public API ---
    def search(self, text: str | None = None, image: Image.Image | None = None,
               k: int = 5) -> list[Hit]:
        if not text and image is None:
            return []
        pool = max(k * 10, 50)
        cands, tv, iv, bm25 = set(), None, None, None
        if text:
            tv = self.encoder.encode_text([text])
            cands |= self._candidates(tv, pool)
            if self.gamma > 0:
                bm25 = self._bm25_scores(text)
                cands |= {int(i) for i in np.argsort(-bm25)[:pool] if bm25[i] > 0}
        if image is not None:
            iv = self.encoder.encode_images([image.convert("RGB")])
            cands |= self._candidates(iv, pool)

        cand_arr = np.fromiter(cands, dtype=np.int64)
        scores = np.zeros(len(cand_arr), dtype=np.float32)
        if tv is not None:
            scores += self._text_query_scores(tv[0], cand_arr)
        if bm25 is not None:
            scores += self.gamma * bm25[cand_arr]
        if iv is not None:
            scores += self._image_query_scores(iv[0], cand_arr)

        # The dataset has duplicate listings (same name); keep only the best-scoring one.
        hits, seen_names = [], set()
        for i in np.argsort(-scores):
            pos = int(cand_arr[i])
            name = self.products.at[pos, "name"].strip().lower()
            if name in seen_names:
                continue
            seen_names.add(name)
            hits.append(Hit(pos, float(scores[i]), self.products.iloc[pos].to_dict()))
            if len(hits) == k:
                break
        return hits


if __name__ == "__main__":
    r = MultimodalRetriever()
    for h in r.search(text="wireless bluetooth headphones", k=5):
        print(f"{h.score:.4f}  {h.product['name'][:90]}")
