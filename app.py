"""Part 4: Streamlit UI.

Run:  streamlit run app.py
"""
import os
from pathlib import Path

import streamlit as st
from PIL import Image

# On Streamlit Cloud the LLM settings (LLM_BACKEND, OPENAI_API_KEY, ...) come from the app's Secrets.
# Copy them into the environment before src.config reads it. Locally there is no secrets file and .env is used.
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, (str, int, float)):
            os.environ.setdefault(_key, str(_value))
except Exception:  # no secrets.toml
    pass

from src.config import PRODUCTS_PATH, TEXT_INDEX_PATH  # noqa: E402

st.set_page_config(page_title="Multimodal Shopping Assistant", page_icon="🛍️", layout="wide")

if not PRODUCTS_PATH.exists() or not TEXT_INDEX_PATH.exists():
    st.error("Data not ready. Run `python -m src.preprocess`, `python -m src.download_images`, "
             "then `python -m src.embed` first.")
    st.stop()


@st.cache_resource(show_spinner="Loading CLIP and indexes...")
def load_pipeline():
    from src.rag import RagPipeline
    return RagPipeline()


pipeline = load_pipeline()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Products retrieved (top-k)", 1, 10, 5)
    prompt_mode = st.radio("Prompt mode", ["few-shot", "one-shot", "zero-shot"])
    show_sources = st.checkbox("Show retrieved sources", value=True)
    pipeline.use_filters = st.checkbox("Detect price / category filters", value=True,
                                       help='e.g. "LEGO sets under $20", "baby products between $10 and $15"')
    st.divider()
    st.subheader("Ask about an image")
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    uploaded = st.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"],
                                key=f"uploader_{st.session_state.uploader_key}")
    if uploaded:
        st.image(uploaded, caption="Will be sent with your next message", use_container_width=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("🛍️ Multimodal Shopping Assistant")
st.caption("Ask about products by text, upload a photo, or ask to see a product.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # {role, content, image?, hits?, show_images?}


def render_filters(filters: str | None, relaxed: list[str] | None):
    if filters:
        st.caption(f"🔎 Filters: {filters}")
        if relaxed:
            st.caption(f"⚠️ Nothing matched the {' and '.join(relaxed)} filter, so it was dropped.")


def render_hits(hits, show_images: bool):
    if show_images:
        cols = st.columns(min(len(hits), 3) or 1)
        for col, h in zip(cols, hits[:3]):
            p = h["product"]
            with col:
                if p.get("image_path") and Path(p["image_path"]).exists():
                    st.image(p["image_path"], use_container_width=True)
                elif p.get("image_url"):  # deployed copy ships without the 500MB of images: load from Amazon
                    st.image(p["image_url"], use_container_width=True)
                st.caption(p["name"][:80])
    if show_sources and hits:
        with st.expander(f"Sources ({len(hits)})"):
            for i, h in enumerate(hits, 1):
                p = h["product"]
                price = f" — ${p['price']:.2f}" if p.get("price") == p.get("price") and p.get("price") else ""
                st.markdown(f"**[{i}]** {p['name']}{price}  \n`score={h['score']:.4f}`")


# ---------------- history ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("image") is not None:
            st.image(msg["image"], width=200)
        render_filters(msg.get("filters"), msg.get("relaxed"))
        st.markdown(msg["content"])
        if msg.get("hits"):
            render_hits(msg["hits"], msg.get("show_images", False))

# ---------------- new turn ----------------
prompt = st.chat_input("e.g. What are the features of ... / Compare A with B / Show me a picture of ...")
if prompt or (uploaded and st.sidebar.button("Ask about this image")):
    image = Image.open(uploaded).convert("RGB") if uploaded else None
    question = prompt or "What is this product and how do I use it?"

    with st.chat_message("user"):
        if image is not None:
            st.image(image, width=200)
        st.markdown(question)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    last = next((m for m in reversed(st.session_state.messages) if m.get("rag_hits")), None)
    st.session_state.messages.append({"role": "user", "content": question, "image": image})

    with st.chat_message("assistant"):
        with st.spinner("Searching products..."):
            try:
                res = pipeline.answer(question, image=image, k=top_k,
                                      prompt_mode=prompt_mode, history=history,
                                      prev_hits=last["rag_hits"] if last else None,
                                      prev_intent=last.get("intent") if last else None)
                answer, show_images, rag_hits, intent = res.answer, res.show_images, res.hits, res.intent
                hits = [{"product": h.product, "score": h.score} for h in res.hits]
                filters = res.filters.describe() if res.filters else None
                relaxed = res.filters.relaxed if res.filters else None
            except Exception as e:
                answer, show_images, hits, filters, relaxed = f"⚠️ Error: {e}", False, [], None, None
                rag_hits, intent = [], None
        render_filters(filters, relaxed)
        st.markdown(answer)
        render_hits(hits, show_images)

    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits,
                                      "show_images": show_images, "filters": filters, "relaxed": relaxed,
                                      "rag_hits": rag_hits, "intent": intent})
    if image is not None:  # reset the uploader so the image isn't reused next turn
        st.session_state.uploader_key += 1
        st.rerun()
