"""Ablation: why does asking for citations change some models' answers?

The CITE prompt changes three things at once: JSON output, a second task (citing), and the order (answer, then
evidence). Three extra conditions separate them, on the same questions and models:
  json_only   JSON output, no citations              -> effect of JSON mode alone
  cite_first  citations listed before the answer     -> effect of order (evidence first)
  two_step    the plain answer is fixed, then cited  -> citing without touching the answer
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np

from . import data as D
from . import metrics as M
from .models import chat, parse_cited
from .prompts import CITE_FIRST, CITE_GIVEN, JSON_ONLY, SYSTEM
from .run import boot

CONDITIONS = ("json_only", "cite_first", "two_step")


def _answer(text: str) -> str:
    try:
        return str(json.loads(text).get("answer", "")).strip()
    except Exception:
        return ""


def run_model(model: str, examples: List[Dict], plain: Dict[str, str], out_dir: str, ask: Callable = chat) -> Path:
    path = Path(out_dir) / "raw" / f"{model.replace(':', '_')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in path.open()} if path.exists() else set()
    with path.open("a") as f:
        for k, ex in enumerate(examples, 1):
            if ex["id"] in done:
                continue
            ctx, q = D.render(ex), ex["question"]
            try:
                j = _answer(ask(model, SYSTEM, JSON_ONLY.format(context=ctx, question=q), True))
                cf = parse_cited(ask(model, SYSTEM, CITE_FIRST.format(context=ctx, question=q), True))
                ans = plain[ex["id"]]
                ts = parse_cited(ask(model, SYSTEM, CITE_GIVEN.format(context=ctx, question=q, answer=ans), True))
            except Exception as e:   # server error: skip for now; the next run retries this question
                print(f"  {model}: {ex['id']} skipped ({e})", flush=True)
                continue
            f.write(json.dumps({"id": ex["id"], "model": model, "json_only": j,
                                "cite_first": cf, "two_step": {**ts, "answer": ans}}) + "\n"); f.flush()
            if k % 10 == 0:
                print(f"  {model}: {k}/{len(examples)}", flush=True)
    return path


def summarise(out_dir: str, base_dir: str, sample: str) -> Dict:
    examples = {e["id"]: e for e in D.load(sample)}
    res = {}
    for p in sorted((Path(out_dir) / "raw").glob("*.jsonl")):
        rows = [json.loads(l) for l in p.open()]
        base = {json.loads(l)["id"]: json.loads(l) for l in (Path(base_dir) / "raw" / p.name).open()}
        em_plain = np.array([M.em(base[r["id"]]["plain"], examples[r["id"]]["answer"]) for r in rows])
        out = {"n": len(rows), "em_plain": em_plain.mean()}
        conds = {"cite_joint": lambda r: base[r["id"]], "cite_first": lambda r: r["cite_first"],
                 "two_step": lambda r: r["two_step"]}
        jo = np.array([M.em(r["json_only"], examples[r["id"]]["answer"]) for r in rows])
        out["json_only"] = {"em": jo.mean(), "delta_ci": boot(jo - em_plain),
                            "changed": float(np.mean([r["json_only"].strip().lower() !=
                                                      base[r["id"]]["plain"].strip().lower() for r in rows]))}
        for name, get in conds.items():
            em, cp, cr, cf1, ok = [], [], [], [], []
            for r in rows:
                c, ex = get(r), examples[r["id"]]
                em.append(M.em(c["answer"], ex["answer"]))
                s = M.citation_scores(c["citations"], ex["gold"])
                cp.append(s["cite_p"]); cr.append(s["cite_r"]); cf1.append(s["cite_f1"])
                ok.append(float(M.supported(c["answer"], c["citations"], ex)))
            em, ok = np.array(em), np.array(ok)
            out[name] = {"em": em.mean(), "delta_ci": boot(em - em_plain), "cite_p": np.mean(cp),
                         "cite_r": np.mean(cr), "cite_f1": np.mean(cf1), "passes": ok.mean(),
                         "em_passed": float(em[ok == 1].mean()) if ok.any() else float("nan"),
                         "em_failed": float(em[ok == 0].mean()) if (ok == 0).any() else float("nan")}
        res[rows[0]["model"]] = out
    Path(out_dir, "summary.json").write_text(json.dumps(res, indent=1, default=float))
    Path(out_dir, "summary.md").write_text(markdown(res))
    return res


def markdown(res: Dict) -> str:
    L = ["| Model | EM answer only | EM JSON only [Δ CI] | EM joint cite [Δ CI] | EM cite first [Δ CI] | "
         "Cite F1 joint / first / two-step | Passes check joint / first / two-step |", "|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['em']:.3f} [{d['delta_ci'][0]:+.3f}, {d['delta_ci'][1]:+.3f}]"
    for m, r in res.items():
        L.append(f"| {m} | {r['em_plain']:.3f} | {f(r['json_only'])} | {f(r['cite_joint'])} | {f(r['cite_first'])} | "
                 f"{r['cite_joint']['cite_f1']:.3f} / {r['cite_first']['cite_f1']:.3f} / {r['two_step']['cite_f1']:.3f} | "
                 f"{r['cite_joint']['passes']*100:.0f}% / {r['cite_first']['passes']*100:.0f}% / "
                 f"{r['two_step']['passes']*100:.0f}% |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ablation of the citation prompt")
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "qwen2.5:7b", "llama3.2:3b", "llama3.1:8b"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sample", default="data/hotpot_sample.jsonl")
    ap.add_argument("--base", default="results")
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args(argv)
    ex = D.load(a.sample, a.n)
    if not a.summarise_only:
        for m in a.models:
            plain = {json.loads(l)["id"]: json.loads(l)["plain"]
                     for l in (Path(a.base) / "raw" / f"{m.replace(':', '_')}.jsonl").open()}
            print(f"{m}: {len(ex)} questions x 3 conditions", flush=True)
            run_model(m, ex, plain, a.out)
    summarise(a.out, a.base, a.sample)
    print(Path(a.out, "summary.md").read_text())


if __name__ == "__main__":
    main()
