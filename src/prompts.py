"""Part 3a: prompt templates. Compare zero-shot vs few-shot in the report."""
from src import config

SYSTEM_PROMPT = """You are a helpful e-commerce customer-support assistant.
Answer ONLY using the product information in the CONTEXT block.
If the context does not contain the answer, say you don't have that information - never invent specs or prices.
Uses and instructions follow the same rule: describe only uses, steps or setup that the CONTEXT states.
Never write your own step-by-step "how to use" guide. If the description gives no usage instructions,
say so in one sentence and describe what the product is and what the description says it is for.
Be concise: 2-5 sentences, or a short bullet list for comparisons.
When the user uploaded an image, the IDENTIFIED PRODUCT is the pictured item: name it, then answer about it.
Earlier example conversations (if any) only show the answer FORMAT. Their products are not in the catalog:
never mention them. Only products in the latest CONTEXT exist."""

IDENTIFIED_HEADER = "IDENTIFIED PRODUCT (closest visual match to the uploaded image):"
SIMILAR_HEADER = "OTHER SIMILAR PRODUCTS (only mention if the user asks for alternatives):"

FEW_SHOT_EXAMPLES = [
    {
        "context": "[1] Product Name: Echo Dot (3rd Gen) Smart speaker with Alexa\nCategory: Electronics; Smart Home\n"
                   "Selling Price: $49.99\nAbout Product: Voice control your music; Bluetooth; Control smart home devices",
        "question": "What can the Echo Dot do?",
        "answer": "The Echo Dot (3rd Gen) is a $49.99 smart speaker with Alexa. You can use it to play music by voice, "
                  "connect over Bluetooth, and control compatible smart-home devices.",
    },
    {
        "context": "[1] Product Name: Stainless Steel Water Bottle 32oz\nSelling Price: $19.99\n"
                   "About Product: Double-wall vacuum insulated; keeps drinks cold 24h, hot 12h\n"
                   "[2] Product Name: Plastic Sports Bottle 24oz\nSelling Price: $8.99\nAbout Product: BPA-free; squeeze top",
        "question": "Compare these two bottles.",
        "answer": "- **Stainless Steel 32oz ($19.99):** vacuum insulated, keeps drinks cold 24h / hot 12h.\n"
                  "- **Plastic Sports 24oz ($8.99):** BPA-free with a squeeze top, no insulation.\n"
                  "Pick the steel one for temperature retention, the plastic one for a cheaper, lighter option.",
    },
    {
        # Deliberately NOT a toy: examples from the catalog's main category leaked into real answers.
        "context": "[1] Product Name: Ceramic Coffee Mug 12oz\nSelling Price: $11.50\nAbout Product: Glazed stoneware",
        "question": "Is this mug dishwasher safe?",
        "answer": "I don't have information about whether the Ceramic Coffee Mug is dishwasher safe. "
                  "I can tell you it's a 12oz glazed stoneware mug that costs $11.50.",
    },
    {
        # Image-query example: all other examples are text-only, and without one the few-shot prompt
        # often described a similar product instead of the identified one.
        # The answer only restates the context and admits there are no instructions (it used to say "used for
        # chopping and slicing food", which the context never said - teaching the model to guess uses).
        "context": f"{IDENTIFIED_HEADER}\n"
                   "[1] Product Name: Bamboo Cutting Board, Large, Natural\nSelling Price: $24.00\n"
                   "About Product: Knife-friendly bamboo surface; juice groove; built-in handle\n\n"
                   f"{SIMILAR_HEADER}\n"
                   "[2] Product Name: Bamboo Cutting Board, Small, Dark Brown\nSelling Price: $14.00",
        "question": "What is this product and how do I use it?",
        "answer": "This is the Bamboo Cutting Board, Large, Natural ($24.00). It has a knife-friendly bamboo surface, "
                  "a juice groove and a built-in handle. The description doesn't include usage instructions.",
    },
]


def format_context(products: list[dict], max_chars: int | None = None, image_query: bool = False) -> str:
    max_chars = max_chars or config.CONTEXT_CHARS
    blocks = []
    for i, p in enumerate(products, 1):
        text = p["full_text"]
        # the identified product of an image query is the one being asked about: give it the full budget
        limit = max(max_chars, 1500) if (image_query and i == 1) else max_chars
        if len(text) > limit:
            text = text[:limit] + "..."
        blocks.append(f"[{i}] {text}")
    if image_query and blocks:
        # Image->product retrieval is ~99% R@1, so the top hit IS the pictured product. A separate section works
        # far better than asking an 8B model to "prefer [1]" (with that hint it still described [2] in few-shot).
        out = f"{IDENTIFIED_HEADER}\n{blocks[0]}"
        if len(blocks) > 1:
            out += f"\n\n{SIMILAR_HEADER}\n" + "\n\n".join(blocks[1:])
        return out
    return "\n\n".join(blocks)


def build_messages(question: str, products: list[dict], mode: str = "few-shot",
                   history: list[dict] | None = None, image_uploaded: bool = False) -> list[dict]:
    """mode: 'zero-shot' | 'one-shot' | 'few-shot'."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    n_shots = {"zero-shot": 0, "one-shot": 1, "few-shot": len(FEW_SHOT_EXAMPLES)}[mode]
    for ex in FEW_SHOT_EXAMPLES[:n_shots]:
        messages.append({"role": "user",
                         "content": f"[FORMAT EXAMPLE]\nCONTEXT:\n{ex['context']}\n\nQUESTION: {ex['question']}"})
        messages.append({"role": "assistant", "content": ex["answer"]})

    for turn in (history or [])[-6:]:  # last 3 exchanges
        messages.append({"role": turn["role"], "content": turn["content"]})

    # No "[1] is the best match" hint for text queries: when the right product was retrieved at [5],
    # that hint made the model answer about [1]. Let it match the product name against all candidates.
    messages.append({
        "role": "user",
        "content": f"CONTEXT:\n{format_context(products, image_query=image_uploaded)}\n\nQUESTION: {question}",
    })
    return messages
