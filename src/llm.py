"""Part 3b: thin LLM client. Supports local Ollama or any OpenAI-compatible endpoint (Groq, Together, vLLM)."""
import requests

from src import config


def chat(messages: list[dict], temperature: float = 0.2, max_tokens: int = 512, json_mode: bool = False) -> str:
    """json_mode=True constrains the output to valid JSON (used by the LLM-as-judge evaluation)."""
    if config.LLM_BACKEND == "ollama":
        body = {"model": config.OLLAMA_MODEL, "messages": messages, "stream": False,
                # default num_ctx is 4096; 5 products + few-shot + history needs more room
                "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192}}
        if json_mode:
            body["format"] = "json"
        resp = requests.post(f"{config.OLLAMA_HOST}/api/chat", json=body, timeout=180)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    if config.LLM_BACKEND == "openai":
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is empty - set it in .env")
        body = {"model": config.OPENAI_MODEL, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = requests.post(f"{config.OPENAI_BASE_URL}/chat/completions",
                             headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
                             json=body, timeout=120)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    raise ValueError(f"Unknown LLM_BACKEND: {config.LLM_BACKEND}")
