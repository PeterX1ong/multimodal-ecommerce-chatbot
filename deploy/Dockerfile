# Hugging Face Space (Docker SDK) for the Streamlit app.
# Built by deploy/push_space.py, which copies this file to the root of the Space repo.
FROM python:3.11-slim

# Spaces run the container as user 1000; give it a writable home for the Hugging Face model cache.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# CPU-only PyTorch (the default wheel bundles CUDA and is ~2GB larger; Spaces' free hardware has no GPU)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .

# Download CLIP and the reranker at build time, so the first visitor doesn't wait for it.
RUN python -c "from transformers import CLIPModel, CLIPProcessor, AutoModelForSequenceClassification, AutoTokenizer; \
CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32'); \
AutoModelForSequenceClassification.from_pretrained('cross-encoder/ms-marco-MiniLM-L-6-v2'); \
AutoTokenizer.from_pretrained('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 8501
# XSRF/CORS off: behind the Spaces proxy, file uploads otherwise fail with 403.
CMD ["streamlit", "run", "app.py", "--server.port", "8501", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--server.enableXsrfProtection", "false", "--server.enableCORS", "false"]
