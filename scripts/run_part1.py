"""Part 1: train on train (alpha chosen by 5-fold CV), evaluate once on test, save model and metrics."""
import json
from pathlib import Path

import joblib

from src.classifier_model import MODEL_PATH, evaluate, train
from src.load_data import load_splits

train_set, test_set, names = load_splits()
model, cv = train([a["text"] for a in train_set], [a["label"] for a in train_set])
metrics = evaluate(model, [a["text"] for a in test_set], [a["label"] for a in test_set], names)

Path("models").mkdir(exist_ok=True)
joblib.dump({"model": model, "label_names": names}, MODEL_PATH)
Path("outputs").mkdir(exist_ok=True)
Path("outputs/part1_metrics.json").write_text(json.dumps({"cv": cv, "test": metrics}, indent=2, default=float))

print(f"CV on train: {cv}")
for m in ("accuracy", "macro_f1"):
    v = metrics[m]
    print(f"test {m}: {v['value']:.3f}  95% CI [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
for name in names:
    c = metrics["per_class"][name]
    print(f"  {name:<13} P={c['precision']:.2f} R={c['recall']:.2f} F1={c['f1-score']:.2f} n={int(c['support'])}")