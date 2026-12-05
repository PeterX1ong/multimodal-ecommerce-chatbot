"""Part 3c: the RAG chain - intent detection -> retrieval -> prompt -> LLM."""
import re
from dataclasses import dataclass, field

from PIL import Image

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


def split_comparison(question: str) -> list[str]:
    """'Compare the Echo Dot with the Nest Mini' -> ['the Echo Dot', 'the Nest Mini']."""
    q = re.sub(r"(?i)^.*?\b(compare|difference between)\b", "", question).strip(" ?.")
    parts = re.split(r"(?i)\s+(?:with|and|vs\.?|versus|to)\s+", q, maxsplit=1)
    return [p.strip() for p in parts if p.strip()] if len(parts) == 2 else [question]


class RagPipeline:
    def __init__(self, retriever: MultimodalRetriever | None = None):
        self.retriever = retriever or MultimodalRetriever()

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
               prompt_mode: str = "few-shot", history: list[dict] | None = None) -> RagResponse:
        question = (question or "").strip() or "What is this product and how is it used?"
        intent = detect_intent(question, image is not None)

        # For image queries the generic question text adds noise to retrieval - search on the image alone.
        if intent == "image_query":
            hits = self.retriever.search(image=image, k=k)
        else:
            hits = self.retrieve(question, None, intent, k)

        prompt_question = question
        if intent == "show_image":
            # The UI shows images of the top 3 hits; without this the text often described a different product.
            prompt_question += ("\n(Pictures of products [1]-[3] are displayed to the user next to your reply. "
                                "Briefly introduce those three, starting with [1]. Do not call any of them 'identified'.)")
        messages = build_messages(prompt_question, [h.product for h in hits], mode=prompt_mode,
                                  history=history, image_uploaded=image is not None)
        answer = chat(messages)
        return RagResponse(answer=answer, intent=intent, hits=hits,
                           show_images=intent in ("show_image", "image_query"))
