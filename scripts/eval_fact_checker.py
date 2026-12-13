"""Evaluates check_claim on 100 human-labelled AggreFact-CNN claims against an 'always supported' baseline.

Positive class = unsupported claim (label 0). 
'Flagged' = checker did NOT say supported.
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score
from tqdm import tqdm

from src.classifier_model import bootstrap_ci
from src.fact_checker import MAX_DOC_CHARS, check_claim

ds = load_dataset("lytang/LLM-AggreFact", split="test")
sample = ds.filter(lambda r: r["dataset"] == "AggreFact-CNN").shuffle(seed=42).select(range(100))

rows, cost = [], 0.0
for ex in tqdm(sample):
    r = check_claim(ex["doc"], ex["claim"])
    cost += r["usage"]["cost_usd"]
    rows.append({"claim": ex["claim"], "gold": ex["label"], "label": r["label"],
                 "confidence": r["confidence"], "evidence": r["evidence"],
                 "doc_truncated": len(ex["doc"]) > MAX_DOC_CHARS})

is_false = np.array([r["gold"] == 0 for r in rows])                   # truth: claim is unsupported
flagged = np.array([r["label"] != "supported" for r in rows])         # checker: needs a human look
baseline = np.zeros(len(rows), dtype=bool)                            # 'always supported' never flags

def report(pred):
    return {
        "catch_rate": bootstrap_ci(is_false, pred, lambda t, p: recall_score(t, p, zero_division=0)),
        "flag_precision": bootstrap_ci(is_false, pred, lambda t, p: precision_score(t, p, zero_division=0)),
        "balanced_accuracy": bootstrap_ci(is_false, pred, balanced_accuracy_score),
    }

results = {
    "n": len(rows),
    "n_unsupported_gold": int(is_false.sum()),
    "label_counts": {l: sum(r["label"] == l for r in rows) for l in ("supported", "unsupported", "needs_editor")},
    "needs_editor_rate": float(np.mean([r["label"] == "needs_editor" for r in rows])),
    "docs_truncated": sum(r["doc_truncated"] for r in rows),
    "checker": report(flagged),
    "baseline_always_supported": report(baseline),
    "cost_usd": round(cost, 4),
}

Path("outputs").mkdir(exist_ok=True)
Path("outputs/checker_eval.json").write_text(json.dumps({"results": results, "rows": rows}, indent=2, ensure_ascii=False))
print(json.dumps(results, indent=2))