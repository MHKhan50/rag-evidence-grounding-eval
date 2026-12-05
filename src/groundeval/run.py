"""Run models on the sample (resumable), then score everything into results/summary.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

from . import data as D
from . import metrics as M
from .models import chat, parse_cited
from .prompts import ANSWER, CITE, SYSTEM


def run_model(model: str, examples: List[Dict], out_dir: str, ask: Callable = chat) -> Path:
    path = Path(out_dir) / "raw" / f"{model.replace(':', '_')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for k, ex in enumerate(examples, 1):
            if ex["id"] in done:
                continue
            ctx = D.render(ex)
            plain = ask(model, SYSTEM, ANSWER.format(context=ctx, question=ex["question"]), False).strip()
            cited = parse_cited(ask(model, SYSTEM, CITE.format(context=ctx, question=ex["question"]), True))
            f.write(json.dumps({"id": ex["id"], "model": model, "plain": plain, **cited}) + "\n"); f.flush()
            if k % 10 == 0:
                print(f"  {model}: {k}/{len(examples)}", flush=True)
    return path


def score(rows: List[Dict], examples: Dict[str, Dict]) -> List[Dict]:
    out = []
    for r in rows:
        ex = examples[r["id"]]
        c = M.citation_scores(r["citations"], ex["gold"])
        ok = M.supported(r["answer"], r["citations"], ex)
        ids = {f"P{i}S{j}" for i, p in enumerate(ex["paragraphs"], 1) for j in range(1, len(p["sentences"]) + 1)}
        out.append({"id": r["id"], "type": ex["type"],
                    "em_plain": M.em(r["plain"], ex["answer"]), "f1_plain": M.f1(r["plain"], ex["answer"]),
                    "em_cite": M.em(r["answer"], ex["answer"]), "f1_cite": M.f1(r["answer"], ex["answer"]),
                    "valid_json": float(r["valid_json"]), "n_cited": len(r["citations"]),
                    "bad_ids": float(any(x not in ids for x in r["citations"])), "passes_check": float(ok), **c})
    return out


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = r.choice(x, (n, len(x))).mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def summarise(out_dir: str, sample: str) -> Dict:
    examples = {e["id"]: e for e in D.load(sample)}
    res = {}
    for p in sorted((Path(out_dir) / "raw").glob("*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        s = score(rows, examples)
        a = lambda k: np.array([x[k] for x in s])
        passed = a("passes_check") == 1
        correct = a("em_cite") == 1
        res[rows[0]["model"]] = {
            "n": len(s), "em_plain": a("em_plain").mean(), "em_cite": a("em_cite").mean(),
            "f1_plain": a("f1_plain").mean(), "f1_cite": a("f1_cite").mean(),
            "em_cite_minus_plain_ci": boot(a("em_cite") - a("em_plain")),
            "valid_json": a("valid_json").mean(), "bad_ids": a("bad_ids").mean(), "mean_cited": a("n_cited").mean(),
            "cite_p": a("cite_p").mean(), "cite_r": a("cite_r").mean(), "cite_f1": a("cite_f1").mean(),
            "correct_without_gold_citation": float(np.mean(correct & (a("any_gold") == 0))),
            "check_coverage": passed.mean(),
            "em_when_passed": float(a("em_cite")[passed].mean()) if passed.any() else float("nan"),
            "em_when_failed": float(a("em_cite")[~passed].mean()) if (~passed).any() else float("nan"),
            "by_type": {t: {"n": int(sum(x["type"] == t for x in s)),
                            "em_cite": float(np.mean([x["em_cite"] for x in s if x["type"] == t])),
                            "cite_f1": float(np.mean([x["cite_f1"] for x in s if x["type"] == t]))}
                        for t in sorted({x["type"] for x in s})},
        }
    Path(out_dir, "summary.json").write_text(json.dumps(res, indent=1))
    Path(out_dir, "summary.md").write_text(markdown(res))
    return res


def markdown(res: Dict) -> str:
    L = ["| Model | n | EM answer only | EM with citations | Δ EM [95% CI] | Citation P | Citation R | Citation F1 | "
         "Correct, no gold sentence cited | Passes check | EM if passed | EM if failed |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        lo, hi = r["em_cite_minus_plain_ci"]
        L.append(f"| {m} | {r['n']} | {r['em_plain']:.3f} | {r['em_cite']:.3f} | {r['em_cite']-r['em_plain']:+.3f} "
                 f"[{lo:+.3f}, {hi:+.3f}] | {r['cite_p']:.3f} | {r['cite_r']:.3f} | {r['cite_f1']:.3f} | "
                 f"{r['correct_without_gold_citation']*100:.1f}% | {r['check_coverage']*100:.1f}% | "
                 f"{r['em_when_passed']:.3f} | {r['em_when_failed']:.3f} |")
    L += ["", "| Model | valid JSON | cites a non-existent id | sentences cited (mean) | " +
          " | ".join(f"{t} EM / cite F1" for t in next(iter(res.values()))["by_type"]) + " |",
          "|---|---|---|---|" + "---|" * len(next(iter(res.values()))["by_type"])]
    for m, r in res.items():
        L.append(f"| {m} | {r['valid_json']*100:.1f}% | {r['bad_ids']*100:.1f}% | {r['mean_cited']:.2f} | " +
                 " | ".join(f"{v['em_cite']:.3f} / {v['cite_f1']:.3f}" for v in r["by_type"].values()) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evidence-grounding evaluation of local models on HotpotQA (distractor)")
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b", "llama3.1:8b"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sample", default="data/hotpot_sample.jsonl")
    ap.add_argument("--out", default="results")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args(argv)
    D.fetch(a.n, a.sample)
    ex = D.load(a.sample, a.n)
    if not a.summarise_only:
        for m in a.models:
            print(f"{m}: {len(ex)} questions", flush=True)
            run_model(m, ex, a.out)
    print(Path(a.out, "summary.md").read_text() if summarise(a.out, a.sample) else "no results")


if __name__ == "__main__":
    main()
