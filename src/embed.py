"""Part 2a: CLIP embeddings for product text and images, stored in FAISS indexes.

Usage:
    python -m src.embed
"""
import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from src.config import (CLIP_MODEL, IMAGE_INDEX_IDS_PATH, IMAGE_INDEX_PATH, INDEX_DIR,
                        PRODUCTS_PATH, TEXT_INDEX_PATH)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ClipEncoder:
    """Shared text/image encoder. Outputs L2-normalised float32 vectors (cosine = inner product)."""

    def __init__(self, model_name: str = CLIP_MODEL):
        self.model = CLIPModel.from_pretrained(model_name).to(DEVICE).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def encode_text(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.processor(text=texts[i:i + batch_size], return_tensors="pt",
                                   padding=True, truncation=True, max_length=77).to(DEVICE)
            out.append(self._features(self.model.get_text_features(**batch)))
        return self._normalise(torch.cat(out))

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            batch = self.processor(images=images[i:i + batch_size], return_tensors="pt").to(DEVICE)
            out.append(self._features(self.model.get_image_features(**batch)))
        return self._normalise(torch.cat(out))

    @staticmethod
    def _features(out) -> torch.Tensor:
        # transformers<5 returns a tensor; >=5 returns a ModelOutput whose pooler_output is the projected embedding
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    @staticmethod
    def _normalise(t: torch.Tensor) -> np.ndarray:
        t = t / t.norm(dim=-1, keepdim=True)
        return t.cpu().numpy().astype("float32")


def build_index(vectors: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search; ~10k items so no need for ANN
    index.add(vectors)
    return index


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PRODUCTS_PATH)
    enc = ClipEncoder()
    print(f"Encoding on {DEVICE} with {CLIP_MODEL}")

    # Text index: one row per product, same order as products.parquet
    text_vecs = enc.encode_text(df["embed_text"].tolist())
    faiss.write_index(build_index(text_vecs), str(TEXT_INDEX_PATH))
    print(f"Text index: {len(text_vecs)} vectors")

    # Image index: only products that have an image; keep a row -> product mapping
    with_img = df.index[df["image_path"] != ""].to_numpy()
    vecs, kept = [], []
    chunk = 256
    for start in tqdm(range(0, len(with_img), chunk), desc="images"):
        imgs, ids = [], []
        for pos in with_img[start:start + chunk]:
            try:
                imgs.append(Image.open(df.at[pos, "image_path"]).convert("RGB"))
                ids.append(pos)
            except Exception:
                continue
        if imgs:
            vecs.append(enc.encode_images(imgs))
            kept.extend(ids)
    if vecs:
        image_vecs = np.vstack(vecs)
        faiss.write_index(build_index(image_vecs), str(IMAGE_INDEX_PATH))
        np.save(IMAGE_INDEX_IDS_PATH, np.array(kept, dtype="int64"))
        print(f"Image index: {len(image_vecs)} vectors")
    else:
        print("No images found - run `python -m src.download_images` first.")


if __name__ == "__main__":
    main()
