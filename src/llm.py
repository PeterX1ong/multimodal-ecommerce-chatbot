"""Part 3b: thin LLM client. Supports local Ollama or any OpenAI-compatible endpoint (Groq, Together, vLLM)."""
import re
import time

import requests

from src import config


def _wait_seconds(resp: requests.Response) -> float:
    """How long a 429 asks us to wait: Retry-After, else Groq's token-bucket reset ('33.2s', '1m5s')."""
    for header in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        value = resp.headers.get(header)
        if not value:
            continue
        try:
            return float(value)
        except ValueError:
            m = re.fullmatch(r"(?:(\d+)m)?([\d.]+)s", value)
            if m:
                return 60 * int(m.group(1) or 0) + float(m.group(2))
    return 10.0


def _post(url: str, retries: int = 2, **kwargs) -> requests.Response:
    """POST with retries on timeouts/connection errors (a busy GPU can stall a local model for minutes)
    and on 429 rate limits (Groq's free tier allows ~8k tokens per minute, about 2-3 questions)."""
    errors, rate_limited = 0, 0
    while True:
        try:
            resp = requests.post(url, **kwargs)
        except (requests.Timeout, requests.ConnectionError):
            errors += 1
            if errors > retries:
                raise
            time.sleep(5 * errors)
            continue
        if resp.status_code == 429 and rate_limited < 3:
            rate_limited += 1
            time.sleep(min(_wait_seconds(resp), 60) + 0.5)
            continue
        resp.raise_for_status()
        return resp


def chat(messages: list[dict], temperature: float = 0.2, max_tokens: int = 512, json_mode: bool = False) -> str:
    """json_mode=True constrains the output to valid JSON (used by the LLM-as-judge evaluation)."""
    if config.LLM_BACKEND == "ollama":
        body = {"model": config.OLLAMA_MODEL, "messages": messages, "stream": False,
                # default num_ctx is 4096; 5 products + few-shot + history needs more room
                "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192}}
        if json_mode:
            body["format"] = "json"
        resp = _post(f"{config.OLLAMA_HOST}/api/chat", json=body, timeout=300)
        return resp.json()["message"]["content"].strip()

    if config.LLM_BACKEND == "openai":
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is empty - set it in .env")
        body = {"model": config.OPENAI_MODEL, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        if config.REASONING_EFFORT:  # reasoning models (gpt-oss): reasoning tokens count against max_tokens
            body["reasoning_effort"] = config.REASONING_EFFORT
            body["max_tokens"] = max_tokens + 1024
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        resp = _post(f"{config.OPENAI_BASE_URL}/chat/completions",
                     headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
                     json=body, timeout=120)
        content = resp.json()["choices"][0]["message"].get("content") or ""
        return re.sub(r"(?s)<think>.*?</think>", "", content).strip()  # some models inline their reasoning

    raise ValueError(f"Unknown LLM_BACKEND: {config.LLM_BACKEND}")
