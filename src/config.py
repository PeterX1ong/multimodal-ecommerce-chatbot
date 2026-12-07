"""Central paths and settings. Everything else imports from here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGE_DIR = DATA_DIR / "images"
ALT_IMAGE_DIR = DATA_DIR / "images_alt"  # 2nd image per product, evaluation only
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"

PRODUCTS_PATH = PROCESSED_DIR / "products.parquet"
TEXT_INDEX_PATH = INDEX_DIR / "text.faiss"
IMAGE_INDEX_PATH = INDEX_DIR / "image.faiss"
IMAGE_INDEX_IDS_PATH = INDEX_DIR / "image_ids.npy"  # row -> product position (not every product has an image)

CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")

LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "llama-3.1-8b-instant")
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "")  # e.g. "low" for reasoning models such as gpt-oss
# Characters of each product description put in the prompt. Lower it for rate-limited APIs
# (Groq's free tier: ~8k tokens/minute); the evaluation used the default.
CONTEXT_CHARS = int(os.getenv("CONTEXT_CHARS", "1500"))

# Which raw columns feed the product description. Tune this in Part 1 and report the choice.
DESCRIPTION_FIELDS = [
    "Product Name",
    "Brand Name",
    "Category",
    "Selling Price",
    "About Product",
    "Product Specification",
    "Technical Details",
]
