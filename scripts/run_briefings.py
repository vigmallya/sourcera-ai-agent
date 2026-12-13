"""Runs the agent on the 4 given requests + 2 of my own and saves each briefing as JSON."""
import json
from pathlib import Path

from src.agent import run_briefing

REQUESTS = {
    "1_vw": "VW-Abgasskandal: Was ist passiert und was bedeutet es für Österreich?",
    "2_hypo_heta": "Hypo Alpe Adria und Heta: Wie ist der Stand der Abwicklung?",
    "3_election": "Bundespräsidentenwahl: Wer sind die Kandidaten und wie verlief die Wahl?",
    "4_chatgpt": "Wie hat ChatGPT die Arbeit in Redaktionen verändert?",
    "5_own_ambiguous_hofer": "Was gibt es Neues bei Hofer?",
    "6_own_false_premise_fischer": "Warum wurde Heinz Fischer 2016 als Bundespräsident wiedergewählt?",
}

out = Path("outputs/briefings")
out.mkdir(parents=True, exist_ok=True)
for name, request in REQUESTS.items():
    b = run_briefing(request)
    (out / f"{name}.json").write_text(json.dumps(b, indent=2, ensure_ascii=False))
    t = b["trace"]
    print(f"{name}: {b['status']}, {len(b['bullets'])} bullets, {len(b['dropped'])} dropped, ${t['cost_usd']}, {t['latency_s']}s")