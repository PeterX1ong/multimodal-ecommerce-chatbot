"""Download one image per product and record its local path.

Usage:
    python -m src.download_images            # all products
    python -m src.download_images --limit 500
    python -m src.download_images --second   # each product's 2nd image -> data/images_alt/ (evaluation only)
Re-running skips images already on disk.

The 2nd image is never indexed. src.evaluate uses it as a fair image query: the same product
photographed differently, instead of the exact indexed picture.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from src.config import ALT_IMAGE_DIR, IMAGE_DIR, PRODUCTS_PATH

HEADERS = {"User-Agent": "Mozilla/5.0 (course-project image fetcher)"}
MIN_SIDE = 50  # smaller than this is almost always a placeholder


def fetch(product_id: str, url: str, out_dir=IMAGE_DIR) -> str:
    path = out_dir / f"{product_id}.jpg"
    if path.exists():
        return str(path)
    if not url:
        return ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        if min(img.size) < MIN_SIDE:
            return ""
        img.save(path, "JPEG", quality=90)
        return str(path)
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--second", action="store_true", help="download each product's 2nd image for evaluation")
    args = parser.parse_args()

    if args.second:
        download_second(args.workers)
        return

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PRODUCTS_PATH)
    todo = df if args.limit is None else df.head(args.limit)

    paths = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, r.id, r.image_url): r.id for r in todo.itertuples()}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="images"):
            paths[futures[fut]] = fut.result()

    df["image_path"] = df["id"].map(paths).fillna(df["image_path"]).fillna("")
    df.to_parquet(PRODUCTS_PATH, index=False)
    ok = (df["image_path"] != "").sum()
    print(f"Images on disk: {ok}/{len(df)}")


def download_second(workers: int):
    """2nd image URL of every product that has one. Saved to ALT_IMAGE_DIR; the parquet is not changed."""
    ALT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PRODUCTS_PATH)
    todo = [(r.id, r.image_urls[1]) for r in df.itertuples() if len(r.image_urls) >= 2]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, pid, url, ALT_IMAGE_DIR) for pid, url in todo]
        ok = sum(1 for f in tqdm(as_completed(futures), total=len(futures), desc="2nd images") if f.result())
    print(f"2nd images on disk: {ok}/{len(todo)} -> {ALT_IMAGE_DIR}")


if __name__ == "__main__":
    main()
