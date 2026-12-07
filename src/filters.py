"""Metadata filters pulled out of the shopper's question: price range and top-level category.

  - Price: regular expressions ("under $50", "between 10 and 20 dollars", "$30 or less", "over $100").
    Deterministic, instant, and easy to test; an LLM adds nothing here.
  - Category: the LLM, but only when the question contains a department-like word (CATEGORY_CUES).
    Rules alone fall into traps: "play kitchen set" is a toy, not Home & Kitchen, and
    "baby doll" is in Toys & Games. The LLM is told to set a category only when the shopper
    explicitly names a department, and its answer must be one of the catalog's categories.

The price phrase is removed from the search text, so "$50" doesn't steer CLIP/BM25.
Products without a price (1.5%) never match a price filter; products in "Uncategorized"
(8%) never match a category filter.
"""
import json
import re
from dataclasses import dataclass, field

import pandas as pd

NUM = r"\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:dollars?|bucks|usd)?"
PRICE_PATTERNS = [  # (regex, kind); checked in order, first match wins
    (rf"\bbetween\s+{NUM}\s+(?:and|to|-)\s+{NUM}", "range"),
    (rf"\bfrom\s+{NUM}\s+to\s+{NUM}", "range"),
    (rf"{NUM}\s*(?:-|to)\s*{NUM}(?=\s*(?:dollars?|bucks|usd|price|range|budget)|\s*$)", "range_bare"),
    (rf"\b(?:under|below|less than|cheaper than|lower than|no more than|not more than|at most|up to|max(?:imum)?|within|budget(?: of| is)?)\s+{NUM}", "max"),
    (rf"{NUM}\s+(?:or less|or under|or below|max(?:imum)?)\b", "max"),
    (rf"\b(?:over|above|more than|greater than|at least|min(?:imum)?|starting at)\s+{NUM}", "min"),
    (rf"{NUM}\s+(?:or more|or above|and up|plus)\b", "min"),
]
NON_PRICE_UNITS = r"\s*-?\s*(years?|yrs?|y/o|months?|mos?|pieces?|pcs?|pc|inch(es)?|in\b|ft|feet|foot|cm|mm|lbs?|pounds?|oz|ounces?|players?|kids|people|percent|%)"
PRICE_CONTEXT = r"\b(price[ds]?|cost[s]?|budget|spend|dollars?|bucks|usd)\b"
CHEAP_WORDS = r"\b(cheap|cheapest|inexpensive|affordable|budget|low[- ]cost)\b"  # noted, not turned into a number

# Words that suggest the shopper is naming a department; only then is the LLM asked.
CATEGORY_CUES = re.compile(
    r"(?i)\b(categor(y|ies)|department|section|aisle|baby products?|nursery|kitchen|home|"
    r"cloth(es|ing)|apparel|shoes?|jewel(le)?ry|sports?|outdoors?|fitness|arts?|crafts?|sewing|"
    r"office|stationery|pets?|garden|patio|lawn|beauty|grocery|food|automotive|car parts|"
    r"electronics?|video games?|musical|instruments?|tools?|health|household|industrial|scientific)\b")
# "toys" is deliberately not a cue: Toys & Games is 2/3 of the catalog, so that filter would only drop the
# Uncategorized items, and the cue would trigger an LLM call on almost every question.

CATEGORY_PROMPT = """You extract a department filter for a product search.
Store departments: {categories}

Shopper question: "{question}"

Set "category" ONLY if the shopper explicitly asks for products from a department that matches one in the
list (e.g. "baby products", "something from the office section", "kitchen items", "clothing for kids").
Do NOT infer the department from the product type: a "play kitchen", "toy car" or "baby doll" is a toy, and
many items sit in unexpected departments. If unsure, use null.
Return JSON: {{"category": "<exact department name from the list>" or null}}"""


@dataclass
class Filters:
    min_price: float | None = None
    max_price: float | None = None
    category: str | None = None
    wants_cheap: bool = False            # "cheap" etc. - sort hint for the prompt, not a hard filter
    query: str = ""                      # question with the price phrase removed (used for retrieval)
    relaxed: list[str] = field(default_factory=list)  # filters dropped because nothing matched

    def active(self) -> bool:
        return self.min_price is not None or self.max_price is not None or self.category is not None

    def describe(self) -> str:
        parts = []
        if self.category:
            parts.append(f"category = {self.category}")
        if self.min_price is not None and self.max_price is not None:
            parts.append(f"${self.min_price:g}–${self.max_price:g}")
        elif self.max_price is not None:
            parts.append(f"≤ ${self.max_price:g}")
        elif self.min_price is not None:
            parts.append(f"≥ ${self.min_price:g}")
        return ", ".join(parts)

    def as_dict(self) -> dict:
        return {"min_price": self.min_price, "max_price": self.max_price, "category": self.category}


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def extract_price(question: str) -> tuple[float | None, float | None, str]:
    """-> (min_price, max_price, question with the price phrase removed)."""
    has_context = bool(re.search(PRICE_CONTEXT, question, re.I))
    candidates = []  # (has_currency, pattern order, match, kind)
    for order, (pattern, kind) in enumerate(PRICE_PATTERNS):
        for m in re.finditer(pattern, question, flags=re.I):
            # "under 5 years", "1000 pieces", "up to 4 players" are not prices
            if re.match(NON_PRICE_UNITS, question[m.end():], re.I):
                continue
            # A number is a price only with "$", a currency word, or price talk in the question:
            # "toys for kids under 5" is an age.
            currency = bool(re.search(r"\$|dollar|buck|usd", m.group(0), re.I))
            if currency or has_context:
                candidates.append((not currency, order, m, kind))
    if not candidates:
        return None, None, question
    _, _, m, kind = min(candidates, key=lambda c: (c[0], c[1], c[2].start()))  # prefer an explicit "$"
    nums = [_num(g) for g in m.groups() if g]
    lo, hi = (None, nums[0]) if kind == "max" else (nums[0], None) if kind == "min" else (min(nums), max(nums))
    rest = (question[:m.start()] + " " + question[m.end():]).strip()
    rest = re.sub(r"\b(for|that costs?|costing|priced|with a|with an|with|and|that|which)\s*$", "", rest, flags=re.I)
    return lo, hi, re.sub(r"\s+", " ", rest).strip(" ,")


def top_category(category: str) -> str:
    top = (category or "").split(";")[0].strip()
    return top or "Uncategorized"


def catalog_categories(products: pd.DataFrame) -> list[str]:
    """Top-level categories, most common first, without 'Uncategorized'."""
    counts = products["category"].map(top_category).value_counts()
    return [c for c in counts.index if c != "Uncategorized"]


def extract_category(question: str, categories: list[str], llm=None) -> str | None:
    if not CATEGORY_CUES.search(question):
        return None
    if llm is None:
        from src.llm import chat as llm
    prompt = CATEGORY_PROMPT.format(categories="; ".join(categories), question=question)
    try:
        raw = llm([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=60, json_mode=True)
        cat = json.loads(raw).get("category")
    except Exception:
        return None
    return cat if cat in categories else None  # drop made-up categories


def extract_filters(question: str, categories: list[str], use_llm: bool = True) -> Filters:
    lo, hi, rest = extract_price(question)
    cat = extract_category(rest, categories) if use_llm else None
    return Filters(min_price=lo, max_price=hi, category=cat,
                   wants_cheap=bool(re.search(CHEAP_WORDS, question, re.I)), query=rest or question)
