"""Loads the 10kGNAD corpus and gives every article a stable id."""
from functools import lru_cache

from datasets import load_dataset


@lru_cache(maxsize=1)
def load_splits():
    """Returns (train, test, label_names). train/test are lists of dicts: id, text, label."""
    ds = load_dataset("community-datasets/gnad10")
    label_names = ds["train"].features["label"].names
    splits = {}
    for split in ("train", "test"):
        splits[split] = [
            {"id": f"{split}-{i:05d}", "text": row["text"], "label": row["label"]}
            for i, row in enumerate(ds[split])
        ]
    return splits["train"], splits["test"], label_names


@lru_cache(maxsize=1)
def load_archive():
    """All articles (train + test) as the agent's archive: {id: {id, text, label, label_name}}."""
    train, test, names = load_splits()
    return {a["id"]: {**a, "label_name": names[a["label"]]} for a in train + test}