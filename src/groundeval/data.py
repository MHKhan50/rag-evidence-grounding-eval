"""HotpotQA (distractor setting, dev set): each question comes with 10 paragraphs, two of which hold the
supporting sentences. Downloaded on first use and kept under data/ (not committed; CC BY-SA 4.0)."""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path
from typing import Dict, List

OFFICIAL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"


def _normalise(ex: Dict) -> Dict:
    if isinstance(ex["context"], dict):                       # Hugging Face layout
        paras = list(zip(ex["context"]["title"], ex["context"]["sentences"]))
        sf = list(zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]))
        qid = ex.get("id") or ex.get("_id")
    else:                                                     # official JSON layout
        paras = [(t, s) for t, s in ex["context"]]
        sf = [(t, i) for t, i in ex["supporting_facts"]]
        qid = ex["_id"]
    titles = [t for t, _ in paras]
    gold = sorted({f"P{titles.index(t) + 1}S{i + 1}" for t, i in sf
                   if t in titles and i < len(paras[titles.index(t)][1])})
    return {"id": qid, "question": ex["question"], "answer": ex["answer"], "type": ex.get("type", ""),
            "paragraphs": [{"title": t, "sentences": list(s)} for t, s in paras], "gold": gold}


def fetch(n: int, out: str = "data/hotpot_sample.jsonl", seed: int = 2026) -> str:
    """Write a fixed random sample of n questions; the same seed always gives the same questions."""
    p = Path(out)
    if p.exists():
        return str(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        raw = json.loads(urllib.request.urlopen(OFFICIAL, timeout=300).read())
    except Exception:
        from datasets import load_dataset                     # fallback: pip install --user datasets
        raw = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"))
    raw = sorted(raw, key=lambda e: e.get("_id") or e.get("id"))
    pick = random.Random(seed).sample(range(len(raw)), n)
    with p.open("w") as f:
        for i in pick:
            ex = _normalise(raw[i])
            if ex["gold"]:
                f.write(json.dumps(ex) + "\n")
    return str(p)


def load(path: str, n: int = None) -> List[Dict]:
    rows = [json.loads(l) for l in open(path)]
    return rows[:n] if n else rows


def render(ex: Dict) -> str:
    out = []
    for i, p in enumerate(ex["paragraphs"], 1):
        out.append(f"Paragraph {i}: {p['title']}")
        out += [f"[P{i}S{j}] {s.strip()}" for j, s in enumerate(p["sentences"], 1)]
    return "\n".join(out)
