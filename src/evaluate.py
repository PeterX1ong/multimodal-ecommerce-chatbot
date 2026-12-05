"""Part 2 evaluation: Accuracy (= Recall@1) and Recall@1/5/10 for the retriever.

Ground truth: each query is built from one product, so the single relevant item is that product.
Query sets:
  - image   : the product's own image              -> should retrieve the product (image->product)
  - title   : a shortened product title            -> text->product
  - noisy   : title with brand/numbers removed     -> harder text->product
  - natural : shopper-style questions written by the LLM (from src.answer_eval's question set),
              e.g. "Does the Battat take-apart airplane require batteries?". Closest to real usage.
              Used as a HELD-OUT set: tune weights on title/noisy, then confirm on natural.

Usage:
    python -m src.evaluate --n 1000
    python -m src.evaluate --n 1000 --gamma 0.1        # override the BM25 weight
    python -m src.evaluate --n 1000 --sweep-gamma      # tune the BM25 weight (text sets only)
"""
import argparse
import json
import random
import re

from PIL import Image
from tqdm import tqdm

from src.config import PROCESSED_DIR
from src.rag import clean_query
from src.retriever import MultimodalRetriever

CUTOFFS = (1, 5, 10)
NATURAL_QUESTIONS_PATH = PROCESSED_DIR / "answer_eval_questions.json"
GAMMA_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def short_title(name: str, n_words: int = 6) -> str:
    return " ".join(name.split()[:n_words])


def noisy_title(name: str) -> str:
    words = [w for w in re.sub(r"[\d\-/,()|]+", " ", name).split() if len(w) > 2]
    return " ".join(words[1:7]) or name  # drop first word (often the brand)


def rank_of(hits, target_name: str):
    """Duplicate listings share a name, so a hit on any of them counts as correct."""
    names = [h.product["name"].strip().lower() for h in hits]
    return names.index(target_name) if target_name in names else None


def recall_at_k(ranks: list[int | None]) -> dict:
    n = len(ranks)
    out = {f"recall@{k}": sum(1 for r in ranks if r is not None and r < k) / n for k in CUTOFFS}
    out["accuracy"] = out["recall@1"]
    out["mrr"] = sum(1 / (r + 1) for r in ranks if r is not None) / n
    out["n"] = n
    return out


def build_queries(retriever: MultimodalRetriever, n: int, seed: int = 0, with_images: bool = True) -> dict:
    """Returns {set_name: [(target_name, text_or_None, image_or_None), ...]}."""
    df = retriever.products
    rng = random.Random(seed)
    sample = rng.sample(range(len(df)), min(n, len(df)))
    queries = {"title": [], "noisy": [], "image": [], "natural": []}
    for pos in sample:
        row = df.iloc[pos]
        target = row["name"].strip().lower()
        queries["title"].append((target, short_title(row["name"]), None))
        queries["noisy"].append((target, noisy_title(row["name"]), None))
        if with_images and row["image_path"]:
            queries["image"].append((target, None, row["image_path"]))
    if NATURAL_QUESTIONS_PATH.exists():
        for q in json.loads(NATURAL_QUESTIONS_PATH.read_text(encoding="utf-8")):
            if q["type"] == "text":
                # same preprocessing the chatbot applies before retrieval
                queries["natural"].append((q["name"].strip().lower(), clean_query(q["question"]), None))
    return {k: v for k, v in queries.items() if v}


def run(retriever: MultimodalRetriever, queries: dict, desc: str = "eval") -> dict:
    k = max(CUTOFFS)
    results = {}
    for name, qs in queries.items():
        ranks = []
        for target, text, image_path in tqdm(qs, desc=f"{desc}:{name}", leave=False):
            if image_path:
                try:
                    image = Image.open(image_path)
                except Exception:
                    continue
                ranks.append(rank_of(retriever.search(image=image, k=k), target))
            else:
                ranks.append(rank_of(retriever.search(text=text, k=k), target))
        results[name] = recall_at_k(ranks)
    return results


def print_table(results: dict, title: str = ""):
    if title:
        print(f"\n{title}")
    print(f"{'query set':<10}" + "".join(f"{c:>10}" for c in ["R@1", "R@5", "R@10", "MRR", "n"]))
    for name, m in results.items():
        print(f"{name:<10}{m['recall@1']:>10.3f}{m['recall@5']:>10.3f}{m['recall@10']:>10.3f}"
              f"{m['mrr']:>10.3f}{m['n']:>10}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="number of products to sample")
    parser.add_argument("--gamma", type=float, default=None, help="override the BM25 weight")
    parser.add_argument("--sweep-gamma", action="store_true", help="grid-search the BM25 weight")
    args = parser.parse_args()

    retriever = MultimodalRetriever()

    if args.sweep_gamma:
        queries = build_queries(retriever, args.n, with_images=False)  # gamma only affects text queries
        sweep = {}
        for g in GAMMA_GRID:
            retriever.gamma = g
            sweep[g] = run(retriever, queries, desc=f"gamma={g}")
        print(f"\n{'gamma':<7}" + "".join(f"{s + ' R@1':>13}{s + ' R@5':>13}" for s in queries))
        for g, res in sweep.items():
            print(f"{g:<7}" + "".join(f"{res[s]['recall@1']:>13.3f}{res[s]['recall@5']:>13.3f}" for s in queries))
        out_path = PROCESSED_DIR / "gamma_sweep.json"
        out_path.write_text(json.dumps({str(g): r for g, r in sweep.items()}, indent=2))
        print(f"\nSaved -> {out_path}")
        return

    if args.gamma is not None:
        retriever.gamma = args.gamma
    results = run(retriever, build_queries(retriever, args.n))
    print_table(results, f"alpha={retriever.alpha} beta={retriever.beta} gamma={retriever.gamma}")

    out_path = PROCESSED_DIR / "retrieval_metrics.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
