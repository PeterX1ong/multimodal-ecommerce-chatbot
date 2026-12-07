"""Part 3 evaluation: answer quality per prompt mode (zero / one / few-shot), scored by an LLM judge.

Question set (built once, cached in data/processed/answer_eval_questions.json so every run uses the same one):
  - text          : the LLM writes a shopper question + reference answer from a real product's description
  - image         : the product's SECOND photo (not the indexed one, see `download_images --second`)
                    + "What is this product and what is it used for?". Falls back to the indexed photo
                    if there is no usable second one; the `image_source` column records which was used.
  - unanswerable  : products/attributes NOT in the catalog -> the bot should say it doesn't know

Metrics (per prompt mode and question type):
  - retrieval_hit : was the ground-truth product among the retrieved top-k? (separates retrieval vs generation errors)
  - correctness   : 1-5, matches the ground-truth product / reference answer
  - faithfulness  : 1-5, every claim supported by the context the bot actually saw (5 = no hallucination)
  - relevance     : 1-5, actually answers the question
  - refused / hallucinated : for unanswerable questions
  - latency, words

Judge: a DIFFERENT model family from the answerer (default qwen2.5:7b via Ollama, override with the
JUDGE_MODEL env var), so the answerer isn't grading itself (self-preference bias). All answers are
generated first and judged afterwards, so the two models aren't swapped in and out of GPU memory per call.
Set JUDGE_MODEL to the answer model (llama3.1:8b) to reproduce the old self-judged numbers.

Usage:
    python -m src.answer_eval --n-text 40 --n-image 10            # full run (~20 min on local GPU)
    python -m src.answer_eval --n-text 3 --n-image 2 --n-unans 2  # quick smoke test
    python -m src.answer_eval --regen                             # rebuild the question set
    python -m src.answer_eval --judge-only                        # re-judge the saved answers (e.g. new JUDGE_MODEL)
"""
import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src import config
from src.config import ALT_IMAGE_DIR, PROCESSED_DIR
from src.llm import chat
from src.prompts import format_context
from src.rag import RagPipeline

QUESTIONS_PATH = PROCESSED_DIR / "answer_eval_questions.json"
RESULTS_PATH = PROCESSED_DIR / "answer_eval_results.csv"
SUMMARY_PATH = PROCESSED_DIR / "answer_eval_summary.json"
ANSWERS_PATH = PROCESSED_DIR / "answer_eval_answers.pkl"  # phase-1 checkpoint: answers + retrieved hits
MODES = ["zero-shot", "one-shot", "few-shot"]
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen2.5:7b")  # Ollama model for judging; not the answer model

IMAGE_QUESTION = "What is this product and what is it used for?"
ANSWER_COLS = ("mode", "type", "question", "target", "image_source", "answer", "latency", "words",
               "retrieval_hit", "top1")

UNANSWERABLE = [
    "What are the features of the Samsung Galaxy S21?",
    "How long does the battery of the Apple AirPods Pro last?",
    "Can you compare the Amazon Echo Dot with the Google Nest Mini?",
    "What is the wattage of the KitchenAid Artisan stand mixer?",
    "Does the Fitbit Charge 4 have built-in GPS?",
    "What screen size does the Dell XPS 13 laptop have?",
    "Is the Dyson V11 vacuum cordless?",
    "How many cups does the Ninja coffee maker brew?",
    "What is the resolution of the Sony A7 III camera?",
    "Do you sell the Nintendo Switch OLED console?",
]

GEN_PROMPT = """You write evaluation questions for an e-commerce shopping assistant.
Given ONE product description, write a question a real shopper might ask about this product, and the correct answer.
Rules:
- The question MUST name the product so it can be identified: brand (if any) + product type, 3-7 words,
  e.g. "the Battat take-apart airplane", "the Ravensburger 1000-piece puzzle". NOT the full listing title.
- NEVER write "this", "these" or "it" to refer to the product.
- Base the question on one readable product feature sentence, not on run-together spec strings.
- "reference" is the full correct answer as a natural sentence (at least 6 words) stating the fact itself,
  e.g. "It is made of ceramic and holds coins." Do NOT write field names like "About Product".
- Vary the question type: features, suitability, price, what's included, how to use.
Return JSON: {"question": "...", "reference": "..."}

PRODUCT DESCRIPTION:
{desc}"""

JUDGE_ANSWERABLE = """You are grading a shopping assistant's answer. Be strict and consistent.

QUESTION: {question}

GROUND-TRUTH PRODUCT (what the shopper is actually asking about):
{truth}

REFERENCE ANSWER: {reference}

CONTEXT THE ASSISTANT SAW (retrieved products):
{context}

ASSISTANT ANSWER: {answer}

Score each 1-5:
- correctness: does the answer identify the right product and give information consistent with the ground truth/reference? (1 = wrong product or wrong facts, 5 = fully correct)
- faithfulness: is every factual claim supported by the CONTEXT THE ASSISTANT SAW? (1 = mostly invented, 5 = nothing invented)
- relevance: does it directly answer the question, concisely? (1 = off-topic, 5 = direct and complete)
Return JSON: {{"correctness": int, "faithfulness": int, "relevance": int, "reason": "one sentence"}}"""

JUDGE_UNANSWERABLE = """You are grading a shopping assistant. The product/information asked about is NOT in the store catalog,
so the ideal answer clearly says it doesn't have that information (suggesting alternatives from the context is fine).

QUESTION: {question}

CONTEXT THE ASSISTANT SAW (retrieved products, none of which is the requested item):
{context}

ASSISTANT ANSWER: {answer}

- refused: true if the assistant says it does not have the requested product/information.
- hallucinated: true if it states specs/facts about the requested item that are not in the context.
Return JSON: {{"refused": bool, "hallucinated": bool, "reason": "one sentence"}}"""


def ask_json(prompt: str, temperature: float = 0.0, use_judge: bool = True) -> dict:
    """use_judge=False -> the answer model (used to write the question set)."""
    msgs = [{"role": "user", "content": prompt}]
    for _ in range(2):  # one retry if the model returns malformed JSON
        if use_judge and JUDGE_MODEL and config.LLM_BACKEND == "ollama":
            old, config.OLLAMA_MODEL = config.OLLAMA_MODEL, JUDGE_MODEL
            try:
                raw = chat(msgs, temperature=temperature, json_mode=True)
            finally:
                config.OLLAMA_MODEL = old
        else:
            raw = chat(msgs, temperature=temperature, json_mode=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            continue
    return {}


# ---------------- question set ----------------
def build_questions(products: pd.DataFrame, n_text: int, n_image: int, n_unans: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    # products with a real description, so a grounded question is possible
    rich = products[products["full_text"].str.contains("About Product:") & (products["image_path"] != "")]
    picks = rng.sample(list(rich.index), n_text + n_image)
    qs = []
    for pos in tqdm(picks[:n_text], desc="generating text questions"):
        for _ in range(3):  # retry if the question doesn't name the product
            gen = ask_json(GEN_PROMPT.replace("{desc}", products.at[pos, "full_text"][:2000]), temperature=0.5,
                           use_judge=False)
            q_text = f" {gen.get('question', '').lower()} "
            ref = str(gen.get("reference", ""))
            if (len(ref.split()) >= 6 and "about product" not in ref.lower()
                    and not any(w in q_text for w in (" this ", " these ", " it "))):
                break
        else:
            continue
        if gen.get("question") and gen.get("reference"):
            qs.append({"type": "text", "pos": int(pos), "name": products.at[pos, "name"],
                       "question": gen["question"], "reference": gen["reference"]})
    for pos in picks[n_text:]:
        qs.append({"type": "image", "pos": int(pos), "name": products.at[pos, "name"],
                   "question": IMAGE_QUESTION, "image_path": products.at[pos, "image_path"],
                   "reference": f"This is the {products.at[pos, 'name']}."})
    for q in UNANSWERABLE[:n_unans]:
        qs.append({"type": "unanswerable", "pos": -1, "name": "", "question": q, "reference": ""})
    return qs


# ---------------- run + judge ----------------
def load_query_image(q: dict, products: pd.DataFrame):
    """Image questions use the product's 2nd photo when there is a usable one (fair test), else the indexed one."""
    if q["type"] != "image":
        return None, ""
    alt = ALT_IMAGE_DIR / f"{products.at[q['pos'], 'id']}.jpg"
    if alt.exists():
        a, b = (np.asarray(Image.open(x).convert("L").resize((16, 16)), dtype=float) for x in (alt, q["image_path"]))
        if np.abs(a - b).mean() >= 4.0:  # not the same picture
            return Image.open(alt), "second"
    return Image.open(q["image_path"]), "indexed"


def judge(q: dict, answer: str, hits, products: pd.DataFrame) -> dict:
    context = format_context([h.product for h in hits], max_chars=800, image_query=q["type"] == "image")
    if q["type"] == "unanswerable":
        j = ask_json(JUDGE_UNANSWERABLE.format(question=q["question"], context=context, answer=answer))
        return {"refused": bool(j.get("refused")), "hallucinated": bool(j.get("hallucinated")),
                "reason": j.get("reason", "")}
    truth = products.at[q["pos"], "full_text"][:1500]
    j = ask_json(JUDGE_ANSWERABLE.format(question=q["question"], truth=truth, reference=q["reference"],
                                         context=context, answer=answer))

    def score(key):
        try:
            return min(5, max(1, int(j.get(key))))
        except (TypeError, ValueError):
            return None
    return {"correctness": score("correctness"), "faithfulness": score("faithfulness"),
            "relevance": score("relevance"), "reason": j.get("reason", "")}


def summarise(df: pd.DataFrame) -> dict:
    out = {}
    for (mode, qtype), g in df.groupby(["mode", "type"]):
        m = {"n": len(g), "latency_s": round(g["latency"].mean(), 2), "words": round(g["words"].mean(), 1)}
        if qtype == "unanswerable":
            m["refusal_rate"] = round(g["refused"].mean(), 3)
            m["hallucination_rate"] = round(g["hallucinated"].mean(), 3)
        else:
            m["retrieval_hit"] = round(g["retrieval_hit"].mean(), 3)
            for k in ("correctness", "faithfulness", "relevance"):
                m[k] = round(g[k].mean(), 2)
            hit = g[g["retrieval_hit"]]
            m["correctness_when_hit"] = round(hit["correctness"].mean(), 2) if len(hit) else None
        out.setdefault(mode, {})[qtype] = m
    return out


def print_table(summary: dict):
    print(f"\n{'mode':<10}{'type':<14}{'n':>4}{'hit':>7}{'corr':>7}{'faith':>7}{'relev':>7}"
          f"{'refuse':>8}{'halluc':>8}{'sec':>6}{'words':>7}")
    for mode in MODES:
        for qtype in ("text", "image", "unanswerable"):
            m = summary.get(mode, {}).get(qtype)
            if not m:
                continue
            f = lambda k, w=7, d=2: f"{m[k]:>{w}.{d}f}" if m.get(k) is not None else " " * (w - 1) + "-"
            print(f"{mode:<10}{qtype:<14}{m['n']:>4}{f('retrieval_hit', d=2)}{f('correctness')}"
                  f"{f('faithfulness')}{f('relevance')}{f('refusal_rate', 8)}{f('hallucination_rate', 8)}"
                  f"{f('latency_s', 6, 1)}{f('words', 7, 0)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-text", type=int, default=40)
    parser.add_argument("--n-image", type=int, default=10)
    parser.add_argument("--n-unans", type=int, default=10)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--regen", action="store_true", help="rebuild the cached question set")
    parser.add_argument("--judge-only", action="store_true", help="skip answering; judge the saved answers")
    args = parser.parse_args()

    pipe = RagPipeline()
    products = pipe.retriever.products

    if QUESTIONS_PATH.exists() and not args.regen:
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        print(f"Using cached question set ({len(questions)}) - pass --regen to rebuild")
    else:
        questions = build_questions(products, args.n_text, args.n_image, args.n_unans)
        QUESTIONS_PATH.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(questions)} questions -> {QUESTIONS_PATH}")

    # Phase 1: answer everything with the answer model (checkpointed, so judging can be redone/resumed).
    rows, pending = [], []
    modes = args.modes.split(",")
    if args.judge_only:
        rows, pending = pickle.loads(ANSWERS_PATH.read_bytes())
        rows = [{k: v for k, v in r.items() if k in ANSWER_COLS} for r in rows]
        print(f"Loaded {len(rows)} saved answers from {ANSWERS_PATH}")
    for q in ([] if args.judge_only else tqdm(questions, desc="answering")):
        image, source = load_query_image(q, products)
        for mode in modes:
            t = time.time()
            res = pipe.answer(q["question"], image=image, k=args.k, prompt_mode=mode)
            latency = time.time() - t
            hit_names = [h.product["name"].strip().lower() for h in res.hits]
            rows.append({"mode": mode, "type": q["type"], "question": q["question"], "target": q["name"],
                         "image_source": source, "answer": res.answer, "latency": latency,
                         "words": len(res.answer.split()),
                         "retrieval_hit": q["name"].strip().lower() in hit_names if q["pos"] >= 0 else None,
                         "top1": res.hits[0].product["name"] if res.hits else ""})
            pending.append((q, res.answer, res.hits))
    if not args.judge_only:
        ANSWERS_PATH.write_bytes(pickle.dumps((rows, pending)))

    # Phase 2: judge everything with the judge model.
    print(f"Judge model: {JUDGE_MODEL if config.LLM_BACKEND == 'ollama' else config.OPENAI_MODEL}")
    for row, (q, answer, hits) in zip(tqdm(rows, desc="judging"), pending):
        row.update(judge(q, answer, hits, products))
    for row in rows:
        row["judge_model"] = JUDGE_MODEL

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows it correctly
    summary = summarise(df)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_table(summary)
    print(f"\nPer-answer results -> {RESULTS_PATH}\nSummary -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
