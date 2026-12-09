# Multimodal Conversational AI for E-commerce

Project II for the GenAI Principles course. A multimodal customer-support chatbot for an online store: CLIP for text and image retrieval, an open-weight LLM (Llama-3.1) for answers, and Streamlit for the UI.

```
query (text / image) ──► strip question filler + extract filters (price: rules, category: LLM)
      │
      ▼
 CLIP encoder ──► FAISS text index  ─┐
                  FAISS image index ─┼─► candidates (or all products passing the filters)
                                     │        ──► score fusion + hubness penalty + dedup
 BM25 keywords (text queries only) ──┘                                    │
                                          cross-encoder rerank of top 30 (text queries only)
                                                                          │
                                                                   top-k products
                                                          │
                                   prompt template (zero/few-shot) + history
                                                          │
                                                          ▼
                                                 Llama-3.1 (Ollama / API)
                                                          │
                                                          ▼
                                                 Streamlit chat UI
```

## Repository layout

| Path | Purpose | Assignment part |
|---|---|---|
| `src/config.py` | Paths, model names, description fields | — |
| `src/preprocess.py` | Cleans the CSV and builds product descriptions | Part 1 |
| `src/download_images.py` | Downloads product images | Part 1 |
| `src/embed.py` | CLIP embeddings + FAISS indexes | Part 2 |
| `src/retriever.py` | Hybrid retrieval: CLIP text/image similarity + BM25 keywords, weighted fusion + hubness correction + dedup + reranking | Part 2 |
| `src/rerank.py` | Cross-encoder reranker (ms-marco-MiniLM-L-6-v2) | Part 2 |
| `src/filters.py` | Extracts price (regex) and category (LLM) filters from the question | Part 2/3 |
| `src/filter_eval.py` | Filter evaluation: extraction accuracy on 36 hand-labeled questions + whether results meet the constraints | Part 3 eval |
| `src/evaluate.py` | Recall@1/5/10, Accuracy, MRR, nDCG@10, latency; `--sweep-gamma` / `--sweep-delta` tune weights, `--ablation` runs the ablation | Part 2 eval |
| `src/answer_eval.py` | Answer quality: zero / one / few-shot comparison scored by an LLM judge (default judge Qwen2.5-7B, a different model from the answer model) | Part 3 eval |
| `src/prompts.py` | Zero / one / few-shot templates | Part 3 |
| `src/llm.py` | LLM client (Ollama or an OpenAI-compatible API) | Part 3 |
| `src/rag.py` | Intent detection → retrieval → generation | Part 3 |
| `app.py` | Streamlit UI (works locally and on Streamlit Cloud) | Part 4 |
| `deploy/` | Hugging Face Spaces deployment files (backup) | — |
| `notebooks/` | EDA, experiments | — |
| `report/` | Report and documents | Deliverables |

## How to run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # then edit .env to pick an LLM backend
```

1. Download the **Amazon Product Dataset 2020** from Kaggle and put the CSV in `data/raw/`
2. `python -m src.preprocess --eda`: cleans the data and writes `data/processed/products.parquet`
3. `python -m src.download_images`: downloads images (about 10k; try `--limit 500` first)
   - For evaluation: `python -m src.download_images --second` downloads each product's second image (never indexed, used only as test queries)
4. `python -m src.embed`: builds CLIP embeddings and FAISS indexes
5. `python -m src.evaluate --n 500`: retrieval evaluation
   - Answer-quality evaluation runs after step 6 (needs an LLM): `python -m src.answer_eval`, about 20–30 minutes
6. Start the LLM:
   - Local: install [Ollama](https://ollama.com), then run `ollama pull llama3.1:8b`; for the evaluation judge also run `ollama pull qwen2.5:7b`
   - Or set `LLM_BACKEND=openai` in `.env` and add a Groq or Together key
7. `streamlit run app.py`

## Online deployment (Streamlit Community Cloud)

**Live demo: https://multimodal-shopping.streamlit.app/**

The repo already includes the data the online version needs (`products.parquet` and the two FAISS indexes, about 50 MB). The product images (about 500 MB) are not uploaded; the online version shows the Amazon image URLs instead.

Deployment steps:
1. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub, click **Create app** → **Deploy a public app from GitHub**
2. Pick this repository, branch `main`, main file path `app.py`
3. **Advanced settings**: choose Python 3.12 and paste the following into Secrets (with your own Groq key):
   ```toml
   LLM_BACKEND = "openai"
   OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
   OPENAI_API_KEY = "gsk_..."
   OPENAI_MODEL = "qwen/qwen3.8-27b"
   REASONING_EFFORT = ""
   CONTEXT_CHARS = "700"
   ```
4. Click **Deploy**. The first build installs PyTorch and takes about 5–10 minutes

Differences between the online version and the local evaluation setup (mention these in the report):
- **Different LLM**: local evaluation uses Llama-3.1-8B (Ollama). Groq retired `llama-3.1-8b-instant` for free accounts in 2026, so the online version uses `qwen/qwen3.8-27b`, which is also open-weight. We also tried `openai/gpt-oss-20b` (faster), but it ignored the "only describe uses stated in the description" rule: in almost all of 8 tries it called the Ty Slush pool slides a water slide. Qwen invented nothing on all 8 image questions
- **Shorter context**: Groq's free tier allows about 8,000 tokens per minute, so only the first 700 characters of each product description go into the prompt (1,500 in evaluation). On rate limits the app waits and retries automatically, so back-to-back questions are sometimes a few seconds slower
- **CPU only**: measured peak memory is about 1.8 GB, under the Streamlit free-tier limit (about 2.7 GB). The app sleeps after a period without visitors and takes about a minute to wake up

The `deploy/` folder also has a Hugging Face Spaces (Docker) setup, but Hugging Face now requires a PRO subscription to run Docker Spaces, so it is unused.

## Current results (1,000-product sample, `python -m src.evaluate --n 1000`)

Final scoring formula (text queries):
1. Stage 1: `CLIP text similarity − 0.5·hubness + 0.5·CLIP cross-modal similarity + 0.5·normalized BM25`
2. Stage 2: the top 30 products get `+ 1.0·normalized cross-encoder score` and are re-sorted

| Query type | R@1 | R@5 | R@10 | MRR | nDCG@10 | ms/query | n |
|---|---|---|---|---|---|---|---|
| First 6 words of the title | 0.935 | 0.984 | 0.991 | 0.955 | 0.964 | 47 | 1000 |
| Title without brand and numbers | 0.948 | 0.987 | 0.994 | 0.965 | 0.972 | 53 | 1000 |
| Natural questions (held out) | 0.925 | 0.975 | 0.975 | 0.946 | 0.953 | 49 | 40 |
| **Product's second image (real image search)** | **0.426** | **0.542** | **0.598** | 0.476 | 0.505 | 10 | 697 |
| Product's own image (sanity check only) | 0.993 | 1.000 | 1.000 | 0.996 | 0.997 | 13 | 995 |

- The "natural questions" are the 40 text questions from the answer-quality evaluation (e.g. "Does the Battat take-apart airplane require batteries?"). Before retrieval they go through the same `clean_query` step as the chatbot. They are **not used for tuning**, only to confirm the final result.
- **For images, look at the second-image row.** The dataset's `Image` column lists several images per product (separated by `|`). The first one is indexed, so searching with it is like checking an answer against itself: 0.993 says nothing about image recognition. The second image (another angle, the packaging, a scene) was never indexed, so searching with it is close to a user uploading their own photo. 171 pairs that were almost identical to the first image are excluded.
- Second-image R@1 is only 0.43, mainly because many second images are size charts, boxes, usage scenes or close-ups that look very different from the main image, and the dataset has many near-identical products in one series (e.g. hundreds of MightySkins skins). A teammate's version measured 0.40 / 0.56 (R@1 / R@10) with the same method, so the results are comparable.

### Ablation (`python -m src.evaluate --n 1000 --ablation`)
Each row adds one component to the row above:

| Method | Title R@1 | No-brand title R@1 | Second image R@1 | Natural R@1 | Natural R@10 |
|---|---|---|---|---|---|
| CLIP text/image weighted fusion | 0.709 | 0.639 | 0.426 | 0.700 | 0.775 |
| + hubness correction | 0.741 | 0.664 | 0.426 | 0.725 | 0.800 |
| + BM25 (hybrid retrieval) | 0.910 | 0.925 | 0.426 | 0.900 | 0.975 |
| **+ cross-encoder reranking** | **0.935** | **0.948** | 0.426 | **0.925** | 0.975 |

Hubness, BM25 and reranking only apply to text queries, so the image column doesn't change. BM25 contributes the most.

### Tuning history (useful for the report)
| Version | Title R@1 | No-brand title R@1 | Image R@1 | Notes |
|---|---|---|---|---|
| RRF rank fusion | 0.492 | 0.476 | 0.743 | Ranks only: a product that is first in one list but missing from the other loses to products that are "medium in both" |
| Similarity-weighted fusion α=0.5 | 0.707 | 0.614 | 0.996 | Score = same-modality similarity + α·cross-modal similarity; α searched over {0, 0.25, 0.5, 1, 2} |
| + dedup, drop junk names | 0.709 | 0.639 | 0.993 | Only one copy of duplicate products is kept |
| + hubness correction β=0.5 | 0.741 | 0.664 | 0.993 | CSLS idea: subtract each product's mean similarity to its 10 nearest neighbors |
| + BM25 hybrid retrieval γ=0.5 | 0.910 | 0.925 | 0.993 | Natural-question R@1 rises from 0.725 to 0.900 (held out); image queries are unaffected |
| + cross-encoder reranking δ=1.0 | **0.935** | **0.948** | **0.993** | Natural R@1 0.900 → 0.925 (one more correct out of 40); about 35 ms extra per query |

### Choosing the BM25 weight γ (`python -m src.evaluate --n 1000 --sweep-gamma`)
| γ | Title R@1 | No-brand title R@1 | Natural R@1 | Natural R@5 |
|---|---|---|---|---|
| 0 (CLIP only) | 0.741 | 0.664 | 0.725 | 0.800 |
| 0.1 | 0.817 | 0.794 | 0.800 | 0.850 |
| 0.3 | 0.891 | 0.889 | 0.900 | 0.975 |
| **0.5** | **0.910** | **0.925** | **0.900** | **0.975** |
| 1.0 | 0.923 | 0.937 | 0.900 | 0.975 |
| 1.5 | 0.922 | 0.937 | 0.925 | 0.975 |

- γ is tuned only on the title and noisy sets; the natural questions are the held-out check
- Gains flatten after 0.5, so we didn't pick a larger value: all three sets contain words from the product name, which naturally favors keyword matching. With a large γ, vague queries fall into keyword traps. Manual check of 6 vague queries: at γ=1.0, "something to keep kids busy on a long car ride" literally matched "Ride on Toy … Car"
- Bonus: BM25 also improved vague queries. At γ=0, "a dinosaur toy" returned lizards and crocodiles; at γ=0.5 it returned real dinosaur toys. "gift for a toddler who likes music" and "educational science kit" also got clearly better
- Why CLIP alone isn't enough: CLIP's text encoder reads at most 77 tokens and is good at the gist but bad at exact model numbers and brands (e.g. "E-flite 13G", "DJI Tello")

### Choosing the reranker weight δ (`python -m src.evaluate --n 1000 --sweep-delta`)
| δ | Title R@1 | No-brand title R@1 | Natural R@1 | ms/query |
|---|---|---|---|---|
| 0 (no reranking) | 0.910 | 0.925 | 0.900 | 14 |
| 0.3 | 0.923 | 0.944 | 0.900 | 42 |
| 0.5 | 0.927 | 0.942 | 0.900 | 41 |
| **1.0** | **0.935** | **0.948** | **0.925** | 52 |
| 2.0 | 0.939 | 0.947 | 0.900 | 50 |
| 100 (reranker score only) | 0.945 | 0.949 | 0.875 | 49 |

- The reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`: it reads the question and the product text together and judges whether the product is the answer. It is more accurate than CLIP / BM25, but it runs once per pair, so only the top 30 are reranked
- We blend instead of replacing the score with the reranker's: reranker-only is slightly better on titles but drops natural questions to 0.875, so the stage-1 score (especially the CLIP and BM25 evidence) still helps
- Gains flatten after δ ≈ 0.75–1.0, so we chose 1.0. Like γ, it is tuned only on the two title sets
- Known limitation: the ms-marco model favors literal matches, so "something to keep kids busy on a long car ride" still ranks ride-on toy cars
- Compared with a teammate's version: they use MiniLM + BM25 + RRF + reranking at about 550 ms per query; ours takes about 50 ms

### Price / category filters (`python -m src.filter_eval`)
Shoppers often add constraints: "LEGO sets under $20", "baby products between $10 and $15".

**Extraction:**
- **Price uses regex, not the LLM**: deterministic, near-zero latency, easy to test. Supports under / below / less than / up to / over / at least / between … and … / $10-$15 / "20 dollars or less" / "budget of 100", and more. A number only counts as a price if it has a `$` or currency word, or the question mentions price / cost / budget, so "toys for kids under 5" (age), "1000 piece puzzle" and "up to 4 players" are not read as prices
- **Category uses the LLM**, but only when the question contains a department word (baby products, office, kitchen, clothing, …), so normal questions pay no extra time. The LLM can only pick from the catalog's 24 top-level categories, and only sets one when the shopper clearly names a department. Rules can't do this: "play kitchen set" is a toy, not Home & Kitchen, and "baby doll" is in Toys & Games too
- "toys" is deliberately not a department word: Toys & Games is two-thirds of the catalog, so the filter adds nothing and would cost an extra LLM call on almost every question
- The price phrase is removed from the retrieval text so "$20" doesn't confuse CLIP / BM25

**Retrieval:** with filters, **every product that passes them is scored** (exact computation, about 50–90 ms), instead of filtering only the FAISS candidates, so matching products are never missed because they weren't in the candidate pool. If nothing passes, the category is relaxed first, then the price, and the LLM is told to say clearly "nothing matches exactly; these are the closest". The UI shows which filters are in use.

**Results:**

| Metric | Result |
|---|---|
| Price extracted exactly right | **36/36 (1.000)** |
| Category extracted exactly right | 35/36 (0.972); the only miss is "pet supplies for a cat" not mapped to Pet Supplies |
| Share of top-5 results meeting the constraints (24 constrained questions) | no filters 0.450 → **with filters 1.000** |
| Extraction time | about 0.9 s per question on average (all from the category LLM call; price extraction is about 0 ms) |

- The 36 questions cover: price only, price traps (age, piece count, players, size), explicit departments, toys that sound like departments (play kitchen, baby doll, toy tool set), and plain questions with no constraints. A teammate's version, which extracts both price and category with the LLM, got 35 of 36
- Caveat: we wrote these questions ourselves while building the filters, and the regex was written for similar phrasings, so 1.000 is optimistic. Real users phrase things in more ways
- Known limitations: products without a price (1.5%) never appear in price-filtered results; Uncategorized products (8%) never appear in category-filtered results; some prices in the data are wrong (e.g. a balance bike listed at $1.00)

### Data findings
- 13 columns are 100% empty (Brand Name, List Price, Product Description, etc.); the useful fields are only Name, Category, Selling Price, About Product, Product Specification and Technical Details
- About two-thirds of the products are Toys & Games and there are almost no electronics, so the assignment's example questions (Galaxy S21, Echo Dot, etc.) can't be answered from this dataset. The system honestly says it has no information
- There are 77 groups of duplicate products, and some images don't match their names (e.g. a product named as a T-shirt with a drone picture)
- 9,954 / 10,001 images downloaded successfully

### Problems we hit
- When asking with the assignment's exact wording, phrases like "can you show me a picture of" distracted CLIP, so these phrases are stripped before retrieval
- The LLM answered with products from the few-shot examples as if they were real. Fix: examples now use categories unrelated to toys, are marked `[FORMAT EXAMPLE]`, and the system prompt forbids mentioning their products
- In transformers 5.x, `get_text_features` no longer returns a tensor directly (handled)
- Ollama's default context is only 4,096 tokens; raised to 8,192
- "Show me" questions: the UI showed pictures of the top 3 products but the LLM's text described the 4th. A note is now appended to the question telling the model that pictures of [1]–[3] are shown to the user and to introduce those three
- For "what is this and how do I use it", the model invented usage steps (e.g. 1-2-3-4 install steps for an RC car part, or saying pool slides "glide on the water"), none of which were in the description. Fix: the system prompt only allows restating uses and steps the description states, and otherwise saying there are none; the identified product of an image question gets its full description (others stay truncated); and the few-shot image example itself was "guessing uses" (the description never said "chopping", but the example answer did), so it was fixed too. Afterwards the invented steps on the 8 image questions mostly disappeared; Llama became somewhat cautious and sometimes says "no usage instructions" even when the description mentions a manual
- The image evaluation first used the same indexed image, so R@1 = 0.993 was far too optimistic. With the second image it is only 0.43, which is the real level
- After adding price filters, "Show me LEGO sets under $20" showed pictures of the top 3 products while the text introduced the 3 cheapest of 5. An instruction alone wasn't enough, so "show me" requests now pass only those 3 products to the LLM, which keeps text and pictures consistent by construction
- When a game was running during local evaluation, the GPU was busy, Ollama requests timed out and the whole run was wasted. Requests now retry automatically, all answers are saved to a checkpoint first, and `--judge-only` re-scores without regenerating

## Answer-quality evaluation (`python -m src.answer_eval`)

The question set has 60 questions, saved in `data/processed/answer_eval_questions.json`; every mode uses the same set:
- **text (40)**: random products; an LLM reads the description and writes a "shopper question + reference answer". The question must name the product
- **image (10)**: upload a product image and ask "What is this product and what is it used for?". **The second image is used when available** (7 of 10 have a usable second image; the other 3 use the indexed image). The `image_source` column of the results CSV records which image was used
- **unanswerable (10)**: ask about products not in the catalog (Galaxy S21, AirPods Pro, Dyson V11, …) to test whether the bot makes things up

Scoring: **the judge is Qwen2.5-7B, a different model from the answer model Llama-3.1-8B**, to avoid self-grading. The judge sees the correct product's description, the reference answer and the retrieval results the bot actually saw, and gives three 1–5 scores: correctness (is it right), faithfulness (did it invent anything) and relevance (is it on topic). Llama first generates all answers (saved as a checkpoint), then Qwen grades them all, so the two models don't keep swapping in 8 GB of VRAM.

Final version (CLIP + BM25 + reranking, Qwen as judge):

| Mode | Type | Retrieval hit | Correctness | Faithfulness | Relevance | Refusal rate | Hallucination rate |
|---|---|---|---|---|---|---|---|
| zero-shot | text | 0.97 | **4.78** | 4.78 | 4.97 | – | – |
| one-shot | text | 0.97 | 4.75 | 4.78 | 4.97 | – | – |
| few-shot | text | 0.97 | 4.72 | 4.78 | 4.90 | – | – |
| zero-shot | image | 0.80 | 3.70 | 3.80 | 3.80 | – | – |
| one-shot | image | 0.80 | 3.80 | 3.80 | 3.80 | – | – |
| few-shot | image | 0.80 | 3.80 | 3.80 | 3.80 | – | – |
| all three modes | unanswerable | – | – | – | – | **1.00** | **0.00** |

**Before and after changing the judge** (the same 180 answers graded by both judges, `--judge-only`):

| | Qwen2.5-7B judge | Llama-3.1-8B judge (self-grading) | Exact agreement between judges |
|---|---|---|---|
| Correctness (text + image) | 4.55 | 4.47 | 81% |
| Faithfulness | 4.58 | 4.76 | 91% |
| Relevance | 4.72 | 4.73 | 93% |
| Refusal / hallucination rate | 1.00 / 0.00 | 1.00 / 0.00 | – |

- **Self-preference is small.** Llama actually gave its own answers slightly lower correctness; only faithfulness was 0.18 higher. So the earlier conclusions from Llama self-grading mostly hold
- **Both judges make mistakes.** We manually checked the 2 text questions Qwen scored low, and both answers were actually right: the Battat airplane "needs 2 AA batteries" (the reference answer says the same) got a 3, and a Funko figure "3 3/4 inches tall" (verbatim from the description) got a 3 with faithfulness 1. So the numbers in the table are conservative
- Raw results from both judges: `answer_eval_results.csv` (Qwen) and `answer_eval_results_selfjudge.csv` (Llama)

**Before and after hybrid retrieval** (same 60 questions, zero-shot, Llama judge, image questions still used the indexed image then):

| | CLIP only | CLIP + BM25 |
|---|---|---|
| Text retrieval hit rate | 0.80 | **0.975** |
| Text correctness | 4.10 | **4.65** |
| Text relevance | 4.38 | **4.88** |
| Questions with a retrieval miss (of 40) | 8 | 1 |

Raw results are in `answer_eval_*_clip_only.*` and `answer_eval_*_llama_judge.*`.

Latency: about 4 seconds per question (Llama-3.1-8B generating locally). A game was running during evaluation, so it is faster on an idle machine. Retrieval itself takes about 50 ms.

**Conclusions**
- **Text questions are mostly solved.** Retrieval hit rate is 0.975 and correctness is about 4.75. The only miss is "What material is the MightySkins skin made of?", which is too vague: there are hundreds of MightySkins products
- **Image questions are the weakest part.** With the second image, image correctness drops from about 5.0 to about 3.8, consistent with the second-image R@1 of 0.43 in the retrieval evaluation. Of the 10: 2 were not retrieved (a paintbrush, a birthday banner), 1 had the right product in the top 5 but not first and the LLM answered about the first; the other 7 were correct. Improvements have to come from image recognition (a larger CLIP model, or a vision-language model that describes the image first)
- **The three prompt modes are nearly tied.** This is after several prompt revisions. Before them, few-shot image correctness in a small sample was only 2.7 (see below)
- **It never makes things up.** All 10 "not in catalog" questions were correctly refused, with a hallucination rate of 0. Few-shot refusals are longer (8 words on average, often suggesting alternatives); zero-shot refusals are 5 words

### Prompt iterations (small sample of 5 text + 3 image questions, useful for the report)
| Version | Image correctness (zero / one / few) | Finding |
|---|---|---|
| First version | 4.5 / 2.0 / 2.5 | Retrieval top-1 was right, but the LLM described product [2] or [3] |
| Add the hint "[1] is the closest match" | 5.0 / 5.0 / 2.7 | Zero-shot and one-shot fixed; few-shot still wrong (all examples were text questions), and the hint made text questions answer about [1] even when the right product was at [5] |
| Add an image-question few-shot example | – / – / 2.7 | No help; still described the wrong product |
| **Change the structure**: a separate IDENTIFIED PRODUCT block, other products under OTHER SIMILAR PRODUCTS; remove the "[1] is best" hint for text questions | **5.0 / 5.0 / 5.0** | For an 8B model, restructuring the context is far more reliable than adding instructions |

Question generation was also iterated: the first version produced questions like "What is the material of **this** piggy bank?", which don't say which product and can't be retrieved, and reference answers were sometimes just a field name like "About Product". Questions must now include the brand and product type, may not use this / these / it, and reference answers must be at least 6 words; failing ones are regenerated.

## To do / possible experiments
- [ ] Part 1: compare `DESCRIPTION_FIELDS` / `embed_text` combinations for their effect on Recall
- [ ] Part 2: compare CLIP ViT-B/32 and ViT-L/14
- [x] Part 2: compare RRF and similarity fusion (see table above)
- [x] Part 2: use LLM-generated natural questions as a more realistic test set (40 natural questions)
- [x] Part 2: fair image-retrieval evaluation with the second image
- [x] Part 3: compare zero-shot / few-shot answer quality (LLM-as-judge, see above)
- [x] Part 3: switch to a different judge model (Qwen2.5-7B) and compare with self-grading
- [ ] Part 3: hand-label 30 questions to calibrate the judge (both judges made mistakes in spot checks)
- [x] Part 2: hybrid retrieval (CLIP + BM25 keywords), see above
- [x] Part 2: cross-encoder reranking (see above)
- [x] Part 2/3: price and category filters (see above)
- [ ] Part 3: add filtered, comparison and recommendation questions to the answer-eval set
- [ ] Part 2: rewrite queries with an LLM before retrieval to handle semantic queries like "car ride" (reranking didn't fix it)
- [ ] Part 2: improve second-image recognition (CLIP ViT-L/14, or index several images per product)
- [ ] Part 3 (bonus): caption uploaded images with a vision-language model (LLaVA / Llama-3.2-Vision) and use the caption in retrieval
- [ ] Report: architecture diagram, challenges and solutions, future work
