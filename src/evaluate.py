"""Part 2 evaluation: Accuracy (= Recall@1) and Recall@1/5/10 for the retriever.

Ground truth: each query is built from one product, so the single relevant item is that product.
Query sets:
  - image   : the product's own image              -> sanity check only: this exact picture is indexed,
              so it is close to an exact-match lookup and over-states real performance
  - image2  : the product's SECOND image (never indexed, see `download_images --second`) -> the fair
              image test: same product, different photo. Pairs that are near-identical to the
              indexed image are skipped.
  - title   : a shortened product title            -> text->product
  - noisy   : title with brand/numbers removed     -> harder text->product
  - natural : shopper-style questions written by the LLM (from src.answer_eval's question set),
              e.g. "Does the Battat take-apart airplane require batteries?". Closest to real usage.
              Used as a HELD-OUT set: tune weights on title/noisy, then confirm on natural.

Usage:
    python -m src.evaluate --n 1000
    python -m src.evaluate --n 1000 --gamma 0.1        # override the BM25 weight
    python -m src.evaluate --n 1000 --sweep-gamma      # tune the BM25 weight (text sets only)
    python -m src.evaluate --n 1000 --sweep-delta      # tune the cross-encoder reranker weight
    python -m src.evaluate --n 1000 --ablation         # CLIP / +hubness / +BM25 / +rerank table
"""
import argparse
import json
import random
import re
import time

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import ALT_IMAGE_DIR, PROCESSED_DIR
from src.rag import clean_query
from src.retriever import MultimodalRetriever

CUTOFFS = (1, 5, 10)
NATURAL_QUESTIONS_PATH = PROCESSED_DIR / "answer_eval_questions.json"
GAMMA_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
DELTA_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 100.0)   # 100 = rank by the cross-encoder alone


def near_identical(path_a, path_b, threshold: float = 4.0) -> bool:
    """True if two images are the same picture up to resizing/compression (16x16 grey thumbnails)."""
    a, b = (np.asarray(Image.open(p).convert("L").resize((16, 16)), dtype=float) for p in (path_a, path_b))
    return float(np.abs(a - b).mean()) < threshold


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
    out["ndcg@10"] = sum(1 / np.log2(r + 2) for r in ranks if r is not None and r < 10) / n  # one relevant item
    out["n"] = n
    return out


def build_queries(retriever: MultimodalRetriever, n: int, seed: int = 0, with_images: bool = True) -> dict:
    """Returns {set_name: [(target_name, text_or_None, image_or_None), ...]}."""
    df = retriever.products
    rng = random.Random(seed)
    sample = rng.sample(range(len(df)), min(n, len(df)))
    queries = {"title": [], "noisy": [], "image": [], "image2": [], "natural": []}
    for pos in sample:
        row = df.iloc[pos]
        target = row["name"].strip().lower()
        queries["title"].append((target, short_title(row["name"]), None))
        queries["noisy"].append((target, noisy_title(row["name"]), None))
        if with_images and row["image_path"]:
            queries["image"].append((target, None, row["image_path"]))
            alt = ALT_IMAGE_DIR / f"{row['id']}.jpg"
            if alt.exists() and not near_identical(alt, row["image_path"]):
                queries["image2"].append((target, None, str(alt)))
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
        ranks, start = [], time.perf_counter()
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
        results[name]["ms_per_query"] = 1000 * (time.perf_counter() - start) / max(len(ranks), 1)
    return results


def print_table(results: dict, title: str = ""):
    if title:
        print(f"\n{title}")
    print(f"{'query set':<10}" + "".join(f"{c:>10}" for c in ["R@1", "R@5", "R@10", "MRR", "nDCG@10", "ms/q", "n"]))
    for name, m in results.items():
        print(f"{name:<10}{m['recall@1']:>10.3f}{m['recall@5']:>10.3f}{m['recall@10']:>10.3f}"
              f"{m['mrr']:>10.3f}{m['ndcg@10']:>10.3f}{m['ms_per_query']:>10.0f}{m['n']:>10}")


def sweep(retriever, queries: dict, attr: str, grid, out_name: str):
    """Grid-search one retriever weight; print R@1/R@5 per query set and save the results."""
    res = {}
    for v in grid:
        setattr(retriever, attr, v)
        res[v] = run(retriever, queries, desc=f"{attr}={v}")
    print(f"\n{attr:<7}" + "".join(f"{s + ' R@1':>13}{s + ' R@5':>13}" for s in queries) + f"{'ms/q':>8}")
    for v, r in res.items():
        ms = np.mean([r[s]["ms_per_query"] for s in queries])
        print(f"{v:<7}" + "".join(f"{r[s]['recall@1']:>13.3f}{r[s]['recall@5']:>13.3f}" for s in queries) + f"{ms:>8.0f}")
    out_path = PROCESSED_DIR / out_name
    out_path.write_text(json.dumps({str(v): r for v, r in res.items()}, indent=2))
    print(f"\nSaved -> {out_path}")


# Each step adds one component on top of the previous one (alpha = cross-modal fusion is always on).
ABLATION = [
    ("CLIP fusion",          dict(beta=0.0, gamma=0.0, delta=0.0)),
    ("+ hubness",            dict(beta=0.5, gamma=0.0, delta=0.0)),
    ("+ BM25 (hybrid)",      dict(beta=0.5, gamma=0.5, delta=0.0)),
    ("+ rerank",             dict(beta=0.5, gamma=0.5, delta=None)),   # None = the tuned DEFAULT_DELTA
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500, help="number of products to sample")
    parser.add_argument("--gamma", type=float, default=None, help="override the BM25 weight")
    parser.add_argument("--delta", type=float, default=None, help="override the reranker weight")
    parser.add_argument("--sweep-gamma", action="store_true", help="grid-search the BM25 weight")
    parser.add_argument("--sweep-delta", action="store_true", help="grid-search the reranker weight")
    parser.add_argument("--ablation", action="store_true", help="add components one at a time")
    args = parser.parse_args()

    retriever = MultimodalRetriever()

    if args.sweep_gamma or args.sweep_delta:
        # both weights only affect text queries; tune on title/noisy, natural is the held-out check
        queries = build_queries(retriever, args.n, with_images=False)
        if args.sweep_gamma:
            retriever.delta = 0.0
            sweep(retriever, queries, "gamma", GAMMA_GRID, "gamma_sweep.json")
        else:
            sweep(retriever, queries, "delta", DELTA_GRID, "delta_sweep.json")
        return

    if args.ablation:
        queries = build_queries(retriever, args.n)
        queries = {k: v for k, v in queries.items() if k != "image"}  # image = same picture, not informative
        tuned_delta, table = retriever.delta, {}
        for label, params in ABLATION:
            for attr, v in params.items():
                setattr(retriever, attr, tuned_delta if v is None else v)
            table[label] = run(retriever, queries, desc=label)
        print(f"\n{'method':<18}" + "".join(f"{s + ' R@1':>13}{s + ' R@10':>13}" for s in queries))
        for label, res in table.items():
            print(f"{label:<18}" + "".join(f"{res[s]['recall@1']:>13.3f}{res[s]['recall@10']:>13.3f}" for s in queries))
        out_path = PROCESSED_DIR / "ablation.json"
        out_path.write_text(json.dumps(table, indent=2))
        print(f"\nSaved -> {out_path}")
        return

    if args.gamma is not None:
        retriever.gamma = args.gamma
    if args.delta is not None:
        retriever.delta = args.delta
    results = run(retriever, build_queries(retriever, args.n))
    print_table(results, f"alpha={retriever.alpha} beta={retriever.beta} gamma={retriever.gamma} delta={retriever.delta}")

    out_path = PROCESSED_DIR / "retrieval_metrics.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
