"""Part 1: clean the Amazon Product Dataset 2020 and build product descriptions.

Usage:
    python -m src.preprocess                 # uses the first CSV in data/raw/
    python -m src.preprocess --eda           # also prints column missing-rates
"""
import argparse
import html
import re

import pandas as pd

from src.config import DESCRIPTION_FIELDS, PRODUCTS_PATH, PROCESSED_DIR, RAW_DIR

PLACEHOLDER_IMAGE_PATTERNS = ("transparent-pixel", "no-img", "placeholder")


def find_raw_csv():
    csvs = sorted(RAW_DIR.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"Put the Kaggle CSV in {RAW_DIR}")
    return csvs[0]


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)          # stray HTML tags
    text = text.replace("|", "; ")                 # dataset uses | as a list separator
    text = re.sub(r"Make sure this fits by entering your model number\.?", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ;")


def parse_price(value):
    """'$12.99' or '$10.00 - $20.00' -> 12.99 / 10.0 (first number)."""
    if pd.isna(value):
        return None
    match = re.search(r"\d+(?:[.,]\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def first_valid_image(value) -> str:
    if pd.isna(value):
        return ""
    for url in str(value).split("|"):
        url = url.strip()
        if url.startswith("http") and not any(p in url for p in PLACEHOLDER_IMAGE_PATTERNS):
            return url
    return ""


def all_valid_images(value) -> list:
    if pd.isna(value):
        return []
    return [
        u.strip() for u in str(value).split("|")
        if u.strip().startswith("http") and not any(p in u for p in PLACEHOLDER_IMAGE_PATTERNS)
    ]


def build_full_text(row) -> str:
    """Long description handed to the LLM as context."""
    parts = []
    for field in DESCRIPTION_FIELDS:
        value = row.get(field, "")
        if value:
            parts.append(f"{field}: {value}")
    return "\n".join(parts)


def build_embed_text(row) -> str:
    """Short description for CLIP (77-token limit, so keep the most discriminative fields first)."""
    category_leaf = row["Category"].split(";")[-1].strip() if row["Category"] else ""
    pieces = [row["Product Name"], row.get("Brand Name", ""), category_leaf]
    return ". ".join(p for p in pieces if p)


def eda(df: pd.DataFrame):
    print(f"\nRows: {len(df)}  Columns: {len(df.columns)}")
    missing = df.isna().mean().sort_values()
    print("\nMissing rate per column:")
    print(missing.to_string(float_format=lambda x: f"{x:.1%}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eda", action="store_true")
    args = parser.parse_args()

    raw_path = find_raw_csv()
    print(f"Reading {raw_path.name}")
    df = pd.read_csv(raw_path)
    if args.eda:
        eda(df)

    df = df.drop_duplicates(subset=["Uniq Id"]).copy()
    df = df[df["Product Name"].notna()]
    df = df[df["Product Name"].str.strip().str.len() > 3]  # drops junk names like "-"

    for field in DESCRIPTION_FIELDS:
        if field in df.columns:
            df[field] = df[field].map(clean_text)
        else:
            df[field] = ""

    out = pd.DataFrame({
        "id": df["Uniq Id"].astype(str),
        "name": df["Product Name"],
        "category": df["Category"],
        "price": df["Selling Price"].map(parse_price) if "Selling Price" in df else None,
        "url": df.get("Product Url", ""),
        "image_url": df["Image"].map(first_valid_image),
        "image_urls": df["Image"].map(all_valid_images),
    })
    out["embed_text"] = df.apply(build_embed_text, axis=1).values
    out["full_text"] = df.apply(build_full_text, axis=1).values
    out["image_path"] = ""  # filled by src.download_images
    out = out.reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRODUCTS_PATH, index=False)
    print(f"\nSaved {len(out)} products -> {PRODUCTS_PATH}")
    print(f"With a usable image URL: {(out['image_url'] != '').mean():.1%}")


if __name__ == "__main__":
    main()
