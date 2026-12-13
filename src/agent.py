"""Briefing agent: LangGraph nodes. Each node gets the state and returns only the fields it changes."""
import json
import time
from typing import TypedDict

from src.fact_checker import check_claim
from src.llm_client import MODEL, chat
from src.retrieval import get_article, search_archive
from src.schemas import Briefing, Bullet, DroppedBullet, Trace
from langgraph.graph import END, StateGraph

MAX_LLM_CALLS = 20      # hard limits per briefing
MAX_COST_USD = 0.10
N_SEARCH = 8            # BM25 hits
N_READ = 5              # articles read in full for drafting
ARTICLE_CHARS = 3000    # per article, keeps the draft prompt small


class State(TypedDict, total=False):
    request: str
    hits: list[dict]
    coverage: dict          # {status: covered|partial|none, note}
    articles: dict          # id -> text
    bullets: list[dict]     # text, citations, label, confidence, evidence, rewritten
    dropped: list[dict]
    trace: dict
    budget_hit: bool
    briefing: dict          # the final validated output


def new_trace() -> dict:
    return {"tool_calls": [], "llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "start": time.time()}


def over_budget(trace: dict) -> bool:
    return trace["llm_calls"] >= MAX_LLM_CALLS or trace["cost_usd"] >= MAX_COST_USD


def log_llm(trace: dict, usage: dict):
    trace["llm_calls"] += 1
    trace["tokens_in"] += usage["tokens_in"]
    trace["tokens_out"] += usage["tokens_out"]
    trace["cost_usd"] += usage["cost_usd"]


def log_tool(trace: dict, name: str, args: dict, t0: float):
    trace["tool_calls"].append({"tool": name, "args": args, "latency_s": round(time.time() - t0, 3)})


def parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    

# search and the coverage gate code

def search(state: State) -> dict:
    t0 = time.time()
    hits = search_archive(state["request"], k=N_SEARCH)
    log_tool(state["trace"], "search_archive", {"query": state["request"], "k": N_SEARCH}, t0)
    return {"hits": hits, "trace": state["trace"]}


GATE_PROMPT = """You decide whether a news archive can answer a newsroom request.
The archive has German articles from the Austrian newspaper derStandard, mostly from 2015 and 2016.
Below are the top search results. You only see the first 300 characters of each article,
so do not expect them to answer the request in full; judge whether the articles are ABOUT its subject.
Judge ONLY from these results, not from your own knowledge.
- "covered": 2 or more results are clearly about the specific subject of the request.
- "partial": exactly 1 result is about the subject, or the results are only about a closely related subject.
- "none": no result is about the specific subject. Sharing only general words does not count.
Reply with JSON only: {"status": "covered" | "partial" | "none", "note": "<one sentence: why>"}

REQUEST: {request}

RESULTS:
{results}"""


def coverage_gate(state: State) -> dict:
    trace = state["trace"]
    results = "\n".join(f"[{h['id']}] {h['snippet']}" for h in state["hits"][:N_READ])
    r = chat([{"role": "user", "content": GATE_PROMPT.replace("{request}", state["request"]).replace("{results}", results)}],
             json_mode=True)
    log_llm(trace, r)
    out = parse_json(r["content"]) or {}
    status = out.get("status") if out.get("status") in ("covered", "partial", "none") else "partial"
    return {"coverage": {"status": status, "note": out.get("note", "coverage check could not be parsed")}, "trace": trace}

# draft, verify, rewrite and finalize

DRAFT_PROMPT = """Write a short briefing for a newsroom editor that answers the REQUEST using ONLY the ARTICLES below.
Rules:
- 3 to 5 bullets. Each bullet is ONE sentence, in English.
- Each bullet cites the id(s) of the article(s) it comes from, e.g. ["train-06331"].
- Use only facts stated in the articles. Add nothing from your own knowledge.
- If the articles cannot answer part of the request, leave that part out.
Reply with JSON only: {"bullets": [{"text": "...", "citations": ["..."]}]}

REQUEST: {request}

ARTICLES:
{articles}"""


def draft(state: State) -> dict:
    trace = state["trace"]
    articles = {}
    for h in state["hits"][:N_READ]:
        t0 = time.time()
        articles[h["id"]] = get_article(h["id"])["text"][:ARTICLE_CHARS]
        log_tool(trace, "get_article", {"id": h["id"]}, t0)
    if over_budget(trace):
        return {"articles": articles, "bullets": [], "budget_hit": True, "trace": trace}

    text = "\n\n".join(f"[{i}]\n{t}" for i, t in articles.items())
    r = chat([{"role": "user", "content": DRAFT_PROMPT.replace("{request}", state["request"]).replace("{articles}", text)}],
             json_mode=True, temperature=0.2)
    log_llm(trace, r)

    bullets, dropped = [], []
    for b in ((parse_json(r["content"]) or {}).get("bullets") or [])[:5]:
        cites = [c for c in b.get("citations", []) if c in articles]   # only ids the agent actually read
        if not cites:
            dropped.append({"text": b.get("text", ""), "citations": b.get("citations", []), "reason": "no valid citation"})
            continue
        bullets.append({"text": b["text"], "citations": cites, "label": None, "confidence": None,
                        "evidence": [], "rewritten": False})
    return {"articles": articles, "bullets": bullets, "dropped": dropped, "trace": trace}


def verify(state: State) -> dict:
    trace, dropped, kept, budget_hit = state["trace"], list(state.get("dropped", [])), [], state.get("budget_hit", False)
    for b in state["bullets"]:
        if b["label"] is not None:                       # already checked in an earlier pass
            kept.append(b)
            continue
        if over_budget(trace):                           # never output an unchecked bullet
            dropped.append({"text": b["text"], "citations": b["citations"], "reason": "not checked: budget limit"})
            budget_hit = True
            continue
        best = None
        for cid in b["citations"]:
            t0 = time.time()
            r = check_claim(state["articles"][cid], b["text"])
            log_tool(trace, "check_claim", {"doc": cid, "claim": b["text"]}, t0)
            log_llm(trace, r["usage"])
            if best is None or (r["confidence"] or 0) > (best["confidence"] or 0):
                best = r
        kept.append({**b, "label": best["label"], "confidence": best["confidence"], "evidence": best["evidence"]})
    return {"bullets": kept, "dropped": dropped, "budget_hit": budget_hit, "trace": trace}


REWRITE_PROMPT = """This sentence is not supported by its source article.
Rewrite it as ONE English sentence that states only what the EVIDENCE supports.
Reply with JSON only: {"text": "<rewritten sentence>"}

SENTENCE: {text}

EVIDENCE (from the article):
{evidence}"""


def rewrite(state: State) -> dict:
    trace, out = state["trace"], []
    for b in state["bullets"]:
        if b["label"] != "unsupported" or b["rewritten"]:
            out.append(b)
            continue
        if not b["evidence"] or over_budget(trace):      # nothing to rewrite from -> stays unsupported -> dropped
            out.append({**b, "rewritten": True})
            continue
        r = chat([{"role": "user", "content": REWRITE_PROMPT.replace("{text}", b["text"])
                   .replace("{evidence}", "\n".join(b["evidence"]))}], json_mode=True)
        log_llm(trace, r)
        new_text = (parse_json(r["content"]) or {}).get("text")
        if new_text:
            out.append({**b, "text": new_text, "label": None, "rewritten": True})   # label None -> verify again
        else:
            out.append({**b, "rewritten": True})
    return {"bullets": out, "trace": trace}


def finalize(state: State) -> dict:
    trace, final, dropped = state["trace"], [], list(state.get("dropped", []))
    for b in state.get("bullets", []):
        if b["label"] in ("supported", "needs_editor"):
            final.append(Bullet(text=b["text"], citations=b["citations"], label=b["label"],
                                confidence=b["confidence"], evidence=b["evidence"], rewritten=b["rewritten"]))
        else:
            reason = "unsupported after one rewrite" if b["rewritten"] else "unsupported"
            dropped.append({"text": b["text"], "citations": b["citations"], "reason": reason})

    cov = state.get("coverage", {"status": "none", "note": ""})
    if cov["status"] == "none":
        status = "not_covered"
    elif state.get("budget_hit"):
        status = "budget_exceeded"
    elif len(final) < 3:
        status = "partial"
    else:
        status = "ok"

    briefing = Briefing(
        request=state["request"], status=status, coverage_note=cov["note"], bullets=final[:5],
        dropped=[DroppedBullet(**d) for d in dropped],
        trace=Trace(tool_calls=trace["tool_calls"], llm_calls=trace["llm_calls"], tokens_in=trace["tokens_in"],
                    tokens_out=trace["tokens_out"], cost_usd=round(trace["cost_usd"], 5),
                    latency_s=round(time.time() - trace["start"], 2), model=MODEL),
    )
    return {"briefing": briefing.model_dump()}


#connecting the nodes into a graph

RECURSION_LIMIT = 25   # rule 4: LangGraph's own cap on node steps


def after_gate(state: State) -> str:
    return "finalize" if state["coverage"]["status"] == "none" else "draft"


def after_verify(state: State) -> str:
    needs_rewrite = any(b["label"] == "unsupported" and not b["rewritten"] for b in state["bullets"])
    return "rewrite" if needs_rewrite and not over_budget(state["trace"]) else "finalize"


def build_graph():
    g = StateGraph(State)
    for name, fn in [("search", search), ("coverage_gate", coverage_gate), ("draft", draft),
                     ("verify", verify), ("rewrite", rewrite), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.set_entry_point("search")
    g.add_edge("search", "coverage_gate")
    g.add_conditional_edges("coverage_gate", after_gate, {"draft": "draft", "finalize": "finalize"})
    g.add_edge("draft", "verify")
    g.add_conditional_edges("verify", after_verify, {"rewrite": "rewrite", "finalize": "finalize"})
    g.add_edge("rewrite", "verify")
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = build_graph()


def run_briefing(request: str) -> dict:
    """Runs the agent on one request and returns the validated briefing as a dict."""
    state = GRAPH.invoke({"request": request, "trace": new_trace(), "dropped": []},
                         config={"recursion_limit": RECURSION_LIMIT})
    return state["briefing"]