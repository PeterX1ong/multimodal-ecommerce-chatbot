"""Part 3c: the RAG chain - intent detection -> retrieval -> prompt -> LLM."""
import re
from dataclasses import dataclass, field

from PIL import Image

from src.filters import Filters, catalog_categories, extract_filters
from src.llm import chat
from src.prompts import build_messages
from src.retriever import Hit, MultimodalRetriever

SHOW_IMAGE_PATTERNS = r"\b(show me|picture of|photo of|image of|what does .* look like)\b"
COMPARE_PATTERNS = r"\b(compare|comparison|difference between|vs\.?|versus)\b"


@dataclass
class RagResponse:
    answer: str
    intent: str
    hits: list[Hit] = field(default_factory=list)
    show_images: bool = False
    filters: Filters | None = None


def detect_intent(question: str, has_image: bool) -> str:
    q = question.lower()
    if has_image:
        return "image_query"
    if re.search(SHOW_IMAGE_PATTERNS, q):
        return "show_image"
    if re.search(COMPARE_PATTERNS, q):
        return "compare"
    return "info"


QUERY_FILLER = re.compile(
    r"(?i)\b(can|could|would) you\b|\bplease\b|\b(show|give|tell|find|recommend) me\b|"
    r"\b(a |an )?(picture|photo|image|pic)s? of\b|\bwhat (are|is) the (features|specs|specifications|price) of\b|"
    r"\bwhat (is|are|does)\b|\bhow (do|does|can) i (use )?\b|\bdo you have\b|\bi('m| am) looking for\b|"
    r"\btell me about\b|\blook like\b|[?!.]"
)


def clean_query(text: str) -> str:
    """Strip conversational filler so CLIP embeds the product words, not the question phrasing."""
    cleaned = re.sub(r"\s+", " ", QUERY_FILLER.sub(" ", text)).strip(" ,")
    return cleaned or text


FOLLOWUP_PRONOUN = re.compile(r"(?i)\b(it|its|it's|this|that|they|them|these|those|this one|that one)\b")
# Words that carry no product information in a follow-up ("how much is it", "does it come in blue?" keeps "blue", "come").
FOLLOWUP_NOISE = set(
    "how much many what which who where when why is are was were do does did can could would will should the a an "
    "it its it's this that they them these those one ones of for to in on with about there price cost costs costing "
    "much expensive cheap tell me please you your any have has good old year years age".split()
)


def is_followup(question: str) -> bool:
    """'How much is it?' / 'Is that one waterproof?': refers back to the last products and names none of its own.
    Searching the catalog on such a question returns unrelated products, so the previous turn's products are reused."""
    if not FOLLOWUP_PRONOUN.search(question):
        return False
    words = re.findall(r"[a-z0-9']+", question.lower())
    content = [w for w in words if w not in FOLLOWUP_NOISE]
    return len(content) <= 2


def split_comparison(question: str) -> list[str]:
    """'Compare the Echo Dot with the Nest Mini' -> ['the Echo Dot', 'the Nest Mini']."""
    q = re.sub(r"(?i)^.*?\b(compare|difference between)\b", "", question).strip(" ?.")
    parts = re.split(r"(?i)\s+(?:with|and|vs\.?|versus|to)\s+", q, maxsplit=1)
    return [p.strip() for p in parts if p.strip()] if len(parts) == 2 else [question]


class RagPipeline:
    def __init__(self, retriever: MultimodalRetriever | None = None, use_filters: bool = True):
        self.retriever = retriever or MultimodalRetriever()
        self.categories = catalog_categories(self.retriever.products)
        self.use_filters = use_filters

    def filtered_search(self, f: Filters, k: int, text: str | None = None,
                        image: Image.Image | None = None) -> list[Hit]:
        """Search with the filters; if nothing passes, drop the category, then the price (recorded in f.relaxed)."""
        steps = [f.as_dict()]
        if f.category:
            steps.append({**steps[-1], "category": None})
        if f.min_price is not None or f.max_price is not None:
            steps.append({**steps[-1], "min_price": None, "max_price": None})
        has_price = f.min_price is not None or f.max_price is not None
        for kw in steps:
            hits = self.retriever.search(text=text, image=image, k=k, **kw)
            if hits:
                f.relaxed = []
                if f.category and kw["category"] is None:
                    f.relaxed.append("category")
                if has_price and kw["min_price"] is None and kw["max_price"] is None:
                    f.relaxed.append("price")
                return hits
        return []

    def retrieve(self, question: str, image: Image.Image | None, intent: str, k: int) -> list[Hit]:
        if intent == "compare":
            targets = split_comparison(question)
            if len(targets) == 2:
                # retrieve each product separately so both appear in the context
                per = max(1, k // 2)
                hits, seen = [], set()
                for t in targets:
                    for h in self.retriever.search(text=clean_query(t), k=per):
                        if h.pos not in seen:
                            hits.append(h)
                            seen.add(h.pos)
                return hits
        return self.retriever.search(text=clean_query(question) if question else None, image=image, k=k)

    def answer(self, question: str, image: Image.Image | None = None, k: int = 5,
               prompt_mode: str = "few-shot", history: list[dict] | None = None,
               prev_hits: list[Hit] | None = None, prev_intent: str | None = None) -> RagResponse:
        question = (question or "").strip() or "What is this product and how is it used?"
        intent = detect_intent(question, image is not None)

        # Follow-up about the products already on screen ("How much is it?"): answer from the same products.
        # The question itself has no product words, so a fresh search would return unrelated items.
        if image is None and prev_hits and is_followup(question):
            followup_of_image = prev_intent == "image_query"
            messages = build_messages(question, [h.product for h in prev_hits[:k]], mode=prompt_mode,
                                      history=history, image_uploaded=followup_of_image)
            # keep the previous intent so a second follow-up still knows the products came from a photo
            return RagResponse(answer=chat(messages), intent=prev_intent or "info", hits=prev_hits[:k])

        # Price / category constraints ("under $30", "baby products"). Not for comparisons of named products.
        f = None
        if self.use_filters and intent != "compare":
            f = extract_filters(question, self.categories, use_llm=intent != "image_query")
            if not f.active():
                f = None

        # For image queries the generic question text adds noise to retrieval - search on the image alone.
        if intent == "image_query":
            hits = self.filtered_search(f, k, image=image) if f else self.retriever.search(image=image, k=k)
        elif f:
            hits = self.filtered_search(f, k, text=clean_query(f.query))
        else:
            hits = self.retrieve(question, None, intent, k)

        prompt_question = question
        if f:
            prompt_question += f"\n(Shopper's constraints: {f.describe()}. "
            if f.relaxed:
                prompt_question += (f"No product in the catalog matched the {' and '.join(f.relaxed)} constraint, so the "
                                    "products below are the closest matches WITHOUT it: say so clearly.)")
            else:
                prompt_question += "Every product below already satisfies them; mention each product's price.)"
        context_hits = hits
        if intent == "show_image":
            # The UI shows pictures of the top 3 hits. An instruction alone wasn't enough (with a price filter the
            # model picked the 3 cheapest of 5), so the LLM only sees the 3 pictured products.
            context_hits = hits[:3]
            prompt_question += ("\n(Pictures of these products are displayed to the user next to your reply. "
                                "Briefly introduce them in order, starting with [1]. Do not call any of them 'identified'.)")
        messages = build_messages(prompt_question, [h.product for h in context_hits], mode=prompt_mode,
                                  history=history, image_uploaded=image is not None)
        answer = chat(messages)
        return RagResponse(answer=answer, intent=intent, hits=hits,
                           show_images=intent in ("show_image", "image_query"), filters=f)
