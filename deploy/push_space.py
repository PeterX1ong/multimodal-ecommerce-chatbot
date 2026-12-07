"""Deploy the Streamlit app to a Hugging Face Space (Docker SDK).

Copies only what the app needs (code, products.parquet, FAISS indexes - about 50MB; product images are
loaded from their Amazon URLs instead) into a staging folder and uploads it.

One-time setup:
    hf auth login                         # Hugging Face token with write access
Then:
    python deploy/push_space.py --space <hf-username>/multimodal-shopping-assistant

The Groq key is read from the GROQ_API_KEY environment variable (or .env OPENAI_API_KEY) and stored as a
Space *secret*; it is never written to any file that gets uploaded.
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["app.py", "requirements.txt", "src", "data/processed/products.parquet",
           "data/index/text.faiss", "data/index/image.faiss", "data/index/image_ids.npy"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", required=True, help="<username>/<space-name>")
    parser.add_argument("--model", default=None, help="Groq model id (default: openai/gpt-oss-20b)")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    env = dotenv_values(ROOT / ".env")
    key = os.getenv("GROQ_API_KEY") or env.get("OPENAI_API_KEY")
    model = args.model or "openai/gpt-oss-20b"  # Groq retired llama-3.1-8b-instant for free accounts (2026)
    if not key:
        raise SystemExit("Set GROQ_API_KEY (or OPENAI_API_KEY in .env) first.")

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)

    # LLM settings: the key as a secret, the rest as public variables
    api.add_space_secret(args.space, "OPENAI_API_KEY", key)
    for name, value in {"LLM_BACKEND": "openai", "OPENAI_BASE_URL": "https://api.groq.com/openai/v1",
                        "OPENAI_MODEL": model,
                        # gpt-oss is a reasoning model: keep its hidden reasoning short (fast, fewer tokens)
                        "REASONING_EFFORT": "low" if "gpt-oss" in model else "",
                        # shorter product descriptions keep each question under Groq's free ~8k tokens/minute
                        "CONTEXT_CHARS": "700"}.items():
        api.add_space_variable(args.space, name, value)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for item in INCLUDE:
            src, dst = ROOT / item, stage / item
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, ignore=SKIP) if src.is_dir() else shutil.copy2(src, dst)
        shutil.copy2(ROOT / "deploy" / "Dockerfile", stage / "Dockerfile")
        shutil.copy2(ROOT / "deploy" / "SPACE_README.md", stage / "README.md")
        assert not list(stage.rglob(".env")), "refusing to upload a .env file"
        api.upload_folder(folder_path=stage, repo_id=args.space, repo_type="space",
                          commit_message="Deploy from push_space.py")

    print(f"Uploaded. Build logs and the app: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
