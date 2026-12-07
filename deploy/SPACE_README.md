---
title: Multimodal Shopping Assistant
emoji: 🛍️
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 8501
pinned: false
short_description: Multimodal e-commerce chatbot (CLIP + BM25 RAG, Streamlit)
---

# Multimodal Shopping Assistant

Ask about products from the Amazon Product Dataset 2020 by text or by uploading a photo.
Retrieval: CLIP text/image embeddings + BM25 + cross-encoder reranking, with price/category filters.
Answers: an open-weight LLM served by Groq.

Code, evaluation and documentation: https://github.com/PeterX1ong/multimodal-ecommerce-chatbot

Note: the evaluation in the repository was run with Llama-3.1-8B on a local GPU (Ollama);
this demo calls the model through the Groq API instead.
