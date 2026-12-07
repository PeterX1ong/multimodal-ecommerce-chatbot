"""Evaluation of the price / category filters (src.filters).

1. Extraction accuracy on 36 hand-labelled shopper questions: price bounds and category must match exactly.
   The set includes traps: ages ("under 5"), sizes ("1000 piece", "up to 4 players"), toys named after a
   department ("play kitchen", "baby doll"), and questions with no constraint at all.
2. Constraint satisfaction: for the questions with a price/category constraint, the share of retrieved
   top-5 products that actually satisfy it, with filtering on vs. off (retrieval only, no answer generation).

Usage:
    python -m src.filter_eval
"""
import json
import time

from src.config import PROCESSED_DIR
from src.filters import extract_filters
from src.rag import RagPipeline, clean_query

RESULTS_PATH = PROCESSED_DIR / "filter_eval.json"
N, X = None, None  # readability in the table below

# (question, min_price, max_price, category)
LABELED = [
    # price only
    ("LEGO sets under $50", N, 50, N),
    ("a jigsaw puzzle between $10 and $20", 10, 20, N),
    ("board games for 20 dollars or less", N, 20, N),
    ("stuffed animals over $25", 25, N, N),
    ("gift under 30 bucks for a toddler", N, 30, N),
    ("remote control car with a budget of 100", N, 100, N),
    ("dolls priced below 25", N, 25, N),
    ("a science kit at least $40", 40, N, N),
    ("action figures $10-$15", 10, 15, N),
    ("what puzzles can I get for less than $12?", N, 12, N),
    ("cheap toys under $5", N, 5, N),
    ("Show me drones over $100", 100, N, N),
    # traps: numbers that are not prices
    ("toys for kids under 5", N, N, N),
    ("1000 piece puzzle", N, N, N),
    ("board game for up to 4 players under $30", N, 30, N),
    ("toys under 5 years that cost less than $20", N, 20, N),
    ("a costume for ages 3-5", N, N, N),
    ("a 12 inch doll", N, N, N),
    # category (explicit department) +/- price
    ("Can you recommend baby products under $15?", N, 15, "Baby Products"),
    ("something from the office section", N, N, "Office Products"),
    ("kitchen items for baking", N, N, "Home & Kitchen"),
    ("clothing for kids under $20", N, 20, "Clothing, Shoes & Jewelry"),
    ("sports and outdoors gear for camping", N, N, "Sports & Outdoors"),
    ("arts and crafts supplies under $10", N, 10, "Arts, Crafts & Sewing"),
    ("pet supplies for a cat", N, N, "Pet Supplies"),
    ("I need office supplies between $5 and $15", 5, 15, "Office Products"),
    ("home and kitchen products over $30", 30, N, "Home & Kitchen"),
    ("jewelry for a little girl", N, N, "Clothing, Shoes & Jewelry"),
    # traps: product types that sound like departments but are toys
    ("a play kitchen set for my daughter", N, N, N),
    ("a baby doll that cries", N, N, N),
    ("outdoor toys for summer", N, N, N),
    ("a toy tool set for kids", N, N, N),
    # no constraint
    ("Does the Battat take-apart airplane require batteries?", N, N, N),
    ("What is the price of the Ravensburger puzzle?", N, N, N),
    ("Compare the Melissa & Doug puzzle with the Ravensburger puzzle", N, N, N),
    ("Show me a picture of a stuffed unicorn", N, N, N),
]


def satisfies(product: dict, lo, hi, cat) -> bool:
    price = product.get("price")
    if (lo is not None or hi is not None) and not (price == price and price is not None):  # NaN check
        return False
    if lo is not None and price < lo:
        return False
    if hi is not None and price > hi:
        return False
    if cat and (product.get("category") or "").split(";")[0].strip() != cat:
        return False
    return True


def main():
    pipe = RagPipeline()
    rows, t_total = [], 0.0
    for q, lo, hi, cat in LABELED:
        t = time.perf_counter()
        f = extract_filters(q, pipe.categories)
        t_total += time.perf_counter() - t
        price_ok = (f.min_price == lo) and (f.max_price == hi)
        cat_ok = f.category == cat
        rows.append({"question": q, "expected": {"min_price": lo, "max_price": hi, "category": cat},
                     "got": f.as_dict(), "price_ok": price_ok, "category_ok": cat_ok,
                     "all_ok": price_ok and cat_ok, "query": f.query})

    n = len(rows)
    extraction = {k: sum(r[k] for r in rows) / n for k in ("price_ok", "category_ok", "all_ok")}
    extraction["n"] = n
    extraction["ms_per_question"] = 1000 * t_total / n
    print(f"\nExtraction ({n} labelled questions)")
    print(f"  price exact    {extraction['price_ok']:.3f}")
    print(f"  category exact {extraction['category_ok']:.3f}")
    print(f"  all fields     {extraction['all_ok']:.3f}")
    print(f"  {extraction['ms_per_question']:.0f} ms/question (category LLM call only when a department word appears)")
    misses = [r for r in rows if not r["all_ok"]]
    for r in misses:
        print(f"  MISS: {r['question']!r}  expected {r['expected']}  got {r['got']}")

    # constraint satisfaction of the top-5, filters on vs off (ground-truth constraints, so this
    # measures retrieval, not extraction)
    constrained = [(q, lo, hi, cat) for q, lo, hi, cat in LABELED if lo is not None or hi is not None or cat]
    sat = {"off": 0, "on": 0, "total": 0}
    for q, lo, hi, cat in constrained:
        f = extract_filters(q, pipe.categories, use_llm=False)  # just for the price-stripped query text
        text = clean_query(f.query)
        off = pipe.retriever.search(text=clean_query(q), k=5)
        on = pipe.retriever.search(text=text, k=5, min_price=lo, max_price=hi, category=cat)
        sat["off"] += sum(satisfies(h.product, lo, hi, cat) for h in off)
        sat["on"] += sum(satisfies(h.product, lo, hi, cat) for h in on)
        sat["total"] += 5
    satisfaction = {"filters_off": sat["off"] / sat["total"], "filters_on": sat["on"] / sat["total"],
                    "n_questions": len(constrained)}
    print(f"\nTop-5 products that satisfy the constraint ({len(constrained)} constrained questions)")
    print(f"  filters off  {satisfaction['filters_off']:.3f}")
    print(f"  filters on   {satisfaction['filters_on']:.3f}")

    RESULTS_PATH.write_text(json.dumps({"extraction": extraction, "satisfaction": satisfaction, "rows": rows},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
