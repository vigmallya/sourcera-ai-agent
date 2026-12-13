"""Checks that both datasets load and OpenRouter answers. Run before starting the clock."""
import os
import time
from collections import Counter

from dotenv import load_dotenv
from datasets import load_dataset
from openai import OpenAI

load_dotenv()


def check_gnad():
    ds = load_dataset("community-datasets/gnad10")
    names = ds["train"].features["label"].names
    print(f"gnad10: train={len(ds['train'])}, test={len(ds['test'])}")
    print(f"  labels: {names}")
    print(f"  first article: {ds['train'][0]['text'][:120]}...")


def check_aggrefact():
    ds = load_dataset("lytang/LLM-AggreFact", split="test")
    cnn = ds.filter(lambda r: r["dataset"] == "AggreFact-CNN")
    sample = cnn.shuffle(seed=42).select(range(100))
    print(f"AggreFact-CNN: {len(cnn)} rows, sample={len(sample)}")
    print(f"  labels in sample: {dict(Counter(sample['label']))}  (1=supported, 0=not)")


def check_openrouter():
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    t0 = time.time()
    r = client.chat.completions.create(
        model=os.environ["MODEL"],
        messages=[{"role": "user", "content": "Reply with the single word: ok"}],
        max_tokens=5,
        extra_body={"usage": {"include": True}},  # ask OpenRouter to return the cost
    )
    u = r.usage
    cost = getattr(u, "cost", None) or (u.model_extra or {}).get("cost")
    print(f"OpenRouter: '{r.choices[0].message.content.strip()}' from {r.model}")
    print(f"  tokens in/out: {u.prompt_tokens}/{u.completion_tokens}, cost: {cost}, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    for name, fn in [("gnad10", check_gnad), ("AggreFact", check_aggrefact), ("OpenRouter", check_openrouter)]:
        try:
            fn()
            print(f"✅ {name} OK\n")
        except Exception as e:
            print(f"❌ {name} FAILED: {type(e).__name__}: {e}\n")