"""One function for every LLM call: OpenRouter + disk cache + tokens/cost/latency for the trace."""
import hashlib
import json
import os
import time
from pathlib import Path

from openai import OpenAI

MODEL = os.getenv("MODEL", "openai/gpt-4.1-mini")

# PRICE_IN, PRICE_OUT = 0.40, 1.60
CACHE = Path("cache")

_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                 timeout=60, max_retries=2)


def chat(messages: list[dict], json_mode: bool = False, temperature: float = 0.0) -> dict:
    """Returns {content, tokens_in, tokens_out, cost_usd, latency_s, cached}."""
    key = hashlib.sha256(json.dumps([MODEL, messages, json_mode, temperature]).encode()).hexdigest()
    path = CACHE / f"{key}.json"
    if path.exists():
        return {**json.loads(path.read_text()), "cost_usd": 0.0, "latency_s": 0.0, "cached": True}

    t0 = time.time()
    r = _client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        response_format={"type": "json_object"} if json_mode else None,
        extra_body={"usage": {"include": True}},
    )
    u = r.usage
    cost = (u.model_extra or {}).get("cost")
    # if cost is None:
    #     cost = (u.prompt_tokens * PRICE_IN + u.completion_tokens * PRICE_OUT) / 1e6
    result = {"content": r.choices[0].message.content, "tokens_in": u.prompt_tokens,
              "tokens_out": u.completion_tokens, "cost_usd": cost, "latency_s": round(time.time() - t0, 2)}

    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(result))
    return {**result, "cached": False}