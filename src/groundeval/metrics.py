"""SQuAD-style answer scores and citation scores against HotpotQA's gold supporting sentences."""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, List


def norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred: str, gold: str) -> float:
    return float(norm(pred) == norm(gold))


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return float(p == g)
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def citation_scores(cited: List[str], gold: List[str]) -> Dict[str, float]:
    c, g = set(cited), set(gold)
    tp = len(c & g)
    prec = tp / len(c) if c else 0.0
    rec = tp / len(g) if g else 0.0
    return {"cite_p": prec, "cite_r": rec, "cite_f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
            "any_gold": float(tp > 0)}


def supported(answer: str, cited: List[str], ex: Dict) -> bool:
    """The code check: every citation exists, and (for non yes/no answers) the answer appears in a cited sentence."""
    sents = {}
    for i, p in enumerate(ex["paragraphs"], 1):
        for j, s in enumerate(p["sentences"], 1):
            sents[f"P{i}S{j}"] = s
    if not cited or any(c not in sents for c in cited):
        return False
    a = norm(answer)
    if not a:
        return False
    if a in ("yes", "no"):
        return True
    text = " ".join(norm(sents[c]) for c in cited)
    return a in text
