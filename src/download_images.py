"""Download one image per product and record its local path.

Usage:
    python -m src.download_images            # all products
    python -m src.download_images --limit 500
Re-running skips images already on disk.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from src.config import IMAGE_DIR, PRODUCTS_PATH

HEADERS = {"User-Agent": "Mozilla/5.0 (course-project image fetcher)"}
MIN_SIDE = 50  # smaller than this is almost always a placeholder


def fetch(product_id: str, url: str) -> str:
    path = IMAGE_DIR / f"{product_id}.jpg"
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
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
