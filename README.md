# Sourcera take-home: topic routing + briefing agent

**My understanding of the problem** (click for the interactive board):

[![Problem diagram](docs/problem-diagram.png)](https://www.tldraw.com/f/NC27SWCSjH7FOzKQF_AnP?d=v-359.688.2932.1639.page)

## Run
```bash
uv sync                                       # Python 3.13, pinned versions in uv.lock
cp .env.example .env                          # add OPENROUTER_API_KEY and HF_TOKEN (accept the LLM-AggreFact terms on Hugging Face)
uv run python -m scripts.run_part1            # Part 1: train + evaluate -> outputs/part1_metrics.json
uv run python -m scripts.eval_fact_checker    # checker on 100 AggreFact-CNN claims -> outputs/checker_eval.json
uv run python -m scripts.run_briefings        # 6 briefings -> outputs/briefings/*.json
```
Code: `src/load_data.py` (corpus + stable ids), `classifier_model.py` (Part 1 + `classify()` tool), `retrieval.py` (`search_archive`, `get_article`), `fact_checker.py` (`check_claim`), `llm_client.py` (OpenRouter + cache + cost tracking), `schemas.py` (Pydantic output), `agent.py` (LangGraph).

## Part 1: topic classifier
TF-IDF (word 1–2-grams) + Logistic Regression. Regularisation (alpha) chosen by 5-fold CV on **train only** (CV macro-F1 0.849; gains had flattened, so I stopped tuning). The test split is used once, for the numbers below.

| Test split (n=1028), 95% bootstrap CI (1000 resamples) | |
|---|---|
| Accuracy | **0.875** [0.854, 0.894] |
| Macro-F1 | **0.878** [0.857, 0.898] |

Per class (full report and confusion matrix in `outputs/part1_metrics.json`): best **Sport** (F1 0.98); weakest **Etat** (media section, F1 0.80, recall 0.70) and **Panorama** (F1 0.81, precision 0.77). Main confusions: International → Panorama (15); Panorama works as a catch-all (42 false positives from 7 topics); Etat's misses spread across Web, Panorama and International, because media news is *about* other areas.
Improvement (e.g. char n-grams for German compounds): **not completed due to time.**
`classify(text)` returns `{label, confidence}`. The agent does **not** use it to filter search: on the VW request its confidence was only 0.41 (short question vs long articles), and a wrong hard filter would hide relevant articles.

## Part 2: briefing agent

```
search → coverage_gate ─(none)──────────────────────────────→ finalize
              └─(covered/partial)→ draft → verify ─(unsupported, not yet rewritten)→ rewrite → verify
                                              └──────────────────────────────────────→ finalize
```
**State:** request, hits, coverage, articles, bullets (text, citations, label, confidence, evidence, rewritten), dropped, trace, budget_hit.

- **search:** BM25 over all 10,273 articles (train + test), using the full request (tested: it finds the VW articles, so no query-rewriting step).
- **coverage_gate:** one LLM call over the top-5 snippets → covered / partial / none. `none` goes straight to finalize, so the model never drafts from its own knowledge (rule 3).
- **draft:** reads the top 5 articles; writes 3–5 **one-sentence** bullets with citations; citations to ids it didn't read are removed (bullets left with none are dropped).
- **verify:** `check_claim` on every bullet against each cited article (supported if any cited article supports it).
- **rewrite:** each unsupported bullet is rewritten **once**, from its evidence sentences, then verified again; if still unsupported it goes to `dropped` with a reason (rule 2).
- **finalize:** builds a Pydantic-validated `Briefing` (rule 5). The schema itself rejects bullets without citations or with label `unsupported`.

**Why LangGraph:** explicit nodes and edges, typed state, and a built-in recursion limit. Verification is an **edge**, not a choice the model can skip. I used a fixed graph rather than a free ReAct agent, so cost and behaviour are predictable on a $5 budget.
**Limits (rule 4):** 1 rewrite per bullet; ≤20 LLM calls and ≤$0.10 per briefing (checked before every LLM call; unchecked bullets are dropped, never shown); `recursion_limit=25` as a safety net.
**`check_claim(doc, claim)`** → `{label, confidence, evidence}`. Label is 3-way: supported (p ≥ 0.8), unsupported (p ≤ 0.3), otherwise **needs_editor**. Thresholds were fixed in advance, not tuned on the evaluation set. Unparseable output becomes needs_editor, never a crash.
**Model:** `openai/gpt-4.1-mini` for every step, chosen beforehand (structured JSON, German, cost, logprob support for later), not by comparing models on the evaluation set. Temperature 0 (0.2 for drafting).

## Results

### Checker on 100 AggreFact-CNN claims (brief's sample, seed 42)
Only **8 of 100** claims are unsupported, so plain accuracy is useless (checker 93% vs "always supported" 92%). An editor cares most about false claims getting through, so the positive class is *unsupported*, and "flagged" means anything not labelled supported:

| 95% bootstrap CI | Checker | Always "supported" |
|---|---|---|
| **Catch rate** (recall on false claims) | 0.25 [0.00, 0.60], 2 of 8 | 0.00 |
| Flag precision | 0.67 [0.00, 1.00], 2 of 3 | n/a |
| Balanced accuracy | 0.62 [0.49, 0.79] | 0.50 |
| needs_editor rate | 0% | n/a |

**Finding:** all 6 missed claims are 3–4 sentence summaries, and each time the checker quoted only the *first* sentence as evidence, confirmed it, and passed the claim. I found this after running the evaluation and did not change the checker afterwards (that would be tuning on the evaluation set). The agent's bullets are single sentences, so this affects the evaluation more than the agent. Also, the model always stated confidence 0 or 1, so needs_editor was never used. Cost: $0.052.

### Six briefings (`outputs/briefings/`)
| Request | Status | Bullets | Dropped | Cost | Latency |
|---|---|---|---|---|---|
| 1 VW emissions scandal | ok | 3 | 1 | $0.0050 | 26.7 s |
| 2 Hypo Alpe Adria / Heta | ok | 4 | 0 | $0.0042 | 15.2 s |
| 3 Presidential election | ok | 4 | 0 | $0.0044 | 18.8 s |
| 4 ChatGPT in newsrooms | **not_covered** | 0 | 0 | $0.0003 | 1.5 s |
| 5 *Own:* "Was gibt es Neues bei Hofer?" | ok | 4 | 0 | $0.0042 | 17.6 s |
| 6 *Own:* "Warum wurde Heinz Fischer 2016 als Bundespräsident wiedergewählt?" | **not_covered** | 0 | 0 | $0.0003 | 1.6 s |

- **1:** verification dropped 1 bullet (rule 2 working); text and reason in `1_vw.json`.
- **4:** correctly refused; the archive is from 2015–16 and the gate's note says no result mentions ChatGPT. In development the gate gave `none` on this request in every run.
- **5 (own)** tests an ambiguous name: Hofer is both presidential candidate Norbert Hofer and a supermarket chain.
- **6 (own)** tests a false premise inside a well-covered topic: Fischer could not run again in 2016. It was refused at the gate.
- Detailed analysis of requests 3, 5 and 6 (are the election bullets limited to what the articles say? are the two meanings of Hofer mixed? was request 6 refused because of the false premise?): **not completed due to time.**

### Hand check of 10 bullets
**Not completed due to time.** It would be the first thing I do next: check bullets from requests 1–3 against their (translated) sources and count how many are correct and how many wrong ones the checker caught.

### Cost and latency
**Total spent: $0.077 of $5** (OpenRouter key-usage endpoint; matches the sum of my traces). A covered briefing costs about **$0.0045** and takes **15–27 s**, mostly the `check_claim` calls running one after another. A refused request costs about **$0.0003** and takes **1.5 s**. Cheap because: one small model, 300-character snippets for the gate, articles cut to 3,000 characters, refusals stop before drafting, and a disk cache during development (final numbers come from a run with an empty cache).

## Where it fails
Compound bullets. In a VW development run, one bullet packed three claims into one sentence ($1,000 vouchers in the US, negotiations with authorities, ongoing CO2 investigations), cited two articles, and passed with confidence 1.0, although the evidence clearly covered only the first part. This is the same weakness as the AggreFact misses: when one part of a multi-part claim is confirmed, the whole claim passes. Taking the best result across cited articles also lets different parts be "supported" by different articles.

## Tried and dropped
- **BM25 score threshold for coverage.** The ChatGPT request scored *higher* (24.8) than real VW matches (18.0), because BM25 scores add up over many common words and can't be compared between queries. Replaced by the LLM gate.
- **Gate deciding ok vs partial.** It kept marking VW as partial because it judged 300-character previews for completeness. Three prompt versions didn't fix it. Now the gate only separates covered from not covered, and ok vs partial comes from how many bullets pass verification.
- **Classifier as a topic filter:** confidence on requests is too low (0.41 on VW).

## Not completed due to time
- Hand check of 10 bullets (required); detailed analysis of requests 3, 5 and 6.
- Part 1 improvement (char n-grams).
- Unit tests for the non-LLM rules (citations, limits, rewrite bound).

## With one more week
1. Split bullets and claims into atomic facts and check each one; require every cited article that a part relies on.
2. Logprob-based confidence, so the 3-way split (needs_editor) actually works; plot calibration.
3. Evaluate on a balanced AggreFact-CNN sample (8 false claims are too few to measure the catch rate), plus a fresh sample to confirm any checker change.
4. Hybrid search (BM25 + multilingual embeddings) for paraphrased or English requests.
5. Let the agent search again when coverage is partial; detect ambiguous names (like Hofer) and ask for clarification.
6. Run `check_claim` calls in parallel to cut latency.

## AI tools
Claude for design discussion, code drafts and explanations. I checked its output by running every step with a small check before moving on (e.g. dataset sizes, a bullet without citations must be rejected, the coverage gate on the VW and ChatGPT requests) and by reading the outputs, which is how I found the first-sentence checker failure and the gate's ok/partial problem. Several suggestions were changed after testing: the BM25 threshold, the gate's ok/partial role, `C` → `alpha` for scikit-learn 1.10, and fewer parallel jobs for laptop memory.

## Time
Setup (accounts, installs, downloads) ~10 min before the clock; build ~2 h; reviewing the briefing outputs ~10 min extra.