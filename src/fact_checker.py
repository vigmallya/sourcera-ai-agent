"""Agent tool: does the document support the claim? Returns label, confidence and evidence sentences."""
import json

from src.llm_client import chat

SUPPORTED_AT = 0.8    # confidence >= 0.8 -> supported
UNSUPPORTED_AT = 0.3  # confidence <= 0.3 -> unsupported; in between -> needs_editor
MAX_DOC_CHARS = 8000  # bounds the cost of one check

PROMPT = """You are a careful fact checker for a newsroom.
Decide whether the DOCUMENT supports the CLAIM. Use only the document, not your own knowledge.
The document and the claim may be in different languages (German or English).
A claim is supported only if every part of it is stated or clearly implied by the document.

Reply with JSON only:
{"p_supported": <number 0 to 1: probability that the document supports the claim>,
 "evidence": [<1 or 2 sentences copied exactly from the document, in its original language>]}

DOCUMENT:
{doc}

CLAIM:
{claim}"""


def check_claim(doc: str, claim: str) -> dict:
    """Returns {label, confidence, evidence, usage}. Any failure becomes needs_editor, never a crash."""
    r = chat([{"role": "user", "content": PROMPT.replace("{doc}", doc[:MAX_DOC_CHARS]).replace("{claim}", claim)}],
             json_mode=True)
    usage = {k: r[k] for k in ("tokens_in", "tokens_out", "cost_usd", "latency_s", "cached")}
    try:
        out = json.loads(r["content"])
        p = float(out["p_supported"])
        evidence = [str(e) for e in out.get("evidence", [])][:2]
    except (ValueError, KeyError, TypeError):
        return {"label": "needs_editor", "confidence": None, "evidence": [], "usage": usage,
                "error": "could not parse checker output"}

    if p >= SUPPORTED_AT:
        label = "supported"
    elif p <= UNSUPPORTED_AT:
        label = "unsupported"
    else:
        label = "needs_editor"
    return {"label": label, "confidence": round(p, 3), "evidence": evidence, "usage": usage}