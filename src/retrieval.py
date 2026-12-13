"""Agent tools: BM25 search over all ~10k articles (train + test) and lookup by id."""
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from src.load_data import load_archive


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=1)
def _index():
    archive = load_archive()
    ids = list(archive)
    bm25 = BM25Okapi([tokenize(archive[i]["text"]) for i in ids])
    return bm25, ids, archive


def search_archive(query: str, k: int = 8) -> list[dict]:
    """Returns the k best-matching articles: id, topic, BM25 score, first 300 characters."""
    bm25, ids, archive = _index()
    scores = bm25.get_scores(tokenize(query))
    top = scores.argsort()[::-1][:k]
    return [
        {"id": ids[i], "label": archive[ids[i]]["label_name"], "score": round(float(scores[i]), 2),
         "snippet": archive[ids[i]]["text"][:300]}
        for i in top
    ]


def get_article(article_id: str) -> dict:
    """Returns one article by id, or an error if the id doesn't exist."""
    a = load_archive().get(article_id)
    if a is None:
        return {"error": f"unknown article id: {article_id}"}
    return {"id": a["id"], "label": a["label_name"], "text": a["text"]}