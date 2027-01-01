# RAG Evidence Grounding Eval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128619.svg)](https://doi.org/10.5281/zenodo.25128619)
[![tests](https://github.com/MHKhan50/rag-evidence-grounding-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/rag-evidence-grounding-eval/actions/workflows/tests.yml)

**When a small local model answers from retrieved paragraphs, does it cite the sentences that actually support the
answer? And can a cheap check in code catch the answers that are not grounded?**

Version `0.1.0` · Python 3.9+ · numpy · Ollama on a laptop

Retrieval-augmented answers are trusted because they come "with sources". This project measures that claim for small
models that run locally. It uses HotpotQA, where every question comes with ten paragraphs (two relevant, eight
distractors) and the exact supporting sentences are annotated.

## Install and run

```bash
pip install -e .
python -m pytest -q
```

## Data
**HotpotQA**, distractor setting, dev set (Yang et al., 2018, EMNLP; CC BY-SA 4.0): a fixed random sample of 200
questions (seed 2026). The data is downloaded on first use into `data/` and not committed. Every sentence is shown to
the model with an id such as `[P3S2]` (paragraph 3, sentence 2).

## Design
Each model answers every question twice, at temperature 0 with an 8k context:
1. **Answer only:** a short answer.
2. **Answer with citations:** JSON `{"answer": ..., "citations": ["P3S2", ...]}`.

Measured:
- **Answer accuracy:** exact match and F1, both SQuAD-style.
- **Change in accuracy from asking for citations:** paired over the same questions, with a bootstrap interval.
- **Citation quality:** precision, recall and F1 against the gold supporting sentences.
- **Correct, no gold sentence cited:** the right answer, but with none of the gold supporting sentences cited.
- **Formatting failures:** invalid JSON and ids that do not exist.
- **The code check:** every cited id must exist, and a non yes/no answer must appear in a cited sentence. The result is
  reported as coverage (the share of answers that pass) and accuracy among answers that pass versus fail. If passing
  answers are much more often right, the check is a cheap way to decide when to abstain or ask for review.

Models: qwen2.5:3b, llama3.2:3b, qwen2.5:7b and llama3.1:8b, through Ollama.

## Results
200 questions (163 bridge, 37 comparison), MacBook, Ollama, temperature 0. Interval: paired bootstrap over questions.

| Model | EM answer only | EM with citations | Δ EM [95% CI] | Citation P | Citation R | Citation F1 | Passes check | EM if passed | EM if failed |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1:8b | 0.500 | 0.515 | +0.015 [−0.030, +0.055] | 0.726 | 0.467 | 0.544 | 81.5% | 0.528 | 0.459 |
| qwen2.5:7b | 0.500 | 0.510 | +0.010 [−0.025, +0.045] | 0.663 | 0.464 | 0.524 | 75.0% | 0.553 | 0.380 |
| llama3.2:3b | 0.400 | 0.440 | +0.040 [+0.000, +0.085] | 0.502 | 0.487 | 0.473 | 77.5% | 0.465 | 0.356 |
| qwen2.5:3b | 0.410 | 0.195 | −0.215 [−0.280, −0.155] | 0.469 | 0.300 | 0.348 | 38.0% | 0.382 | 0.081 |

![Effect of asking for citations, and citation F1](figures/citations.png)

Full table, including F1, formatting failures and the split by question type: `results/summary.md`.

**What the numbers say**
1. **Asking for citations costs nothing for three of the four models.** The change in exact match is within ±0.04 and
   the interval includes zero (llama3.2:3b just touches it). Answer length is the same in both modes (about two words).
2. **It breaks the smallest Qwen.** qwen2.5:3b loses 0.215 EM (F1 0.520 → 0.249). This is not a formatting problem: its
   JSON is always valid and its answers stay short. It gives a *different* answer in 123 of 200 questions, usually one
   taken from a single cited paragraph, so the extra task disturbs the two-hop reasoning itself.
3. **Citations are precise but incomplete.** The better models cite mostly correct sentences (precision 0.66–0.73) but
   find fewer than half of the gold sentences (recall 0.47). They cite about 1.6–1.7 sentences where the gold set has
   2 or more, so one hop of the evidence is usually missing.
4. **"Right answer, wrong source" is rare:** 3–4.5% of answers are correct while citing no gold sentence.
5. **The code check is a useful signal, not a gate.** Answers that pass are right more often than answers that fail
   (+0.07 to +0.30 EM), and the gap is largest exactly where the model is weakest (qwen2.5:3b: 0.382 vs 0.081). But
   even passing answers are wrong about half the time, so the check can route answers to review; it cannot certify them.
6. **Comparison questions are easier to cite than bridge questions** (citation F1 0.41–0.67 vs 0.33–0.52), because
   both entities are named in the question.

**Limits.** One sample of 200 dev questions, one prompt, one run per model at temperature 0; exact match undercounts
correct paraphrases; the gold supporting sentences are the minimum evidence, so a sensible extra citation lowers
precision. Model sizes are small and quantised (Ollama defaults).

## Ablation: why did qwen2.5:3b break?

The citation prompt changes three things at once: JSON output, a second task (citing), and the order (answer, then
evidence). `groundeval.ablation` separates them on the same 200 questions and models: **JSON only** (no citations),
**cite first** (evidence listed before the answer) and **two-step** (the plain answer is fixed, then the model is asked
to cite it). Exact match against the plain answer, paired bootstrap interval; one qwen2.5:3b question failed twice on
the server and is left out for that model (n = 199).

| Model | EM answer only | JSON only | Answer then cite (main run) | Cite then answer |
|---|---|---|---|---|
| llama3.1:8b | 0.500 | 0.515 [−0.030, +0.060] | 0.515 [−0.030, +0.055] | 0.495 [−0.060, +0.050] |
| qwen2.5:7b | 0.500 | 0.540 [+0.005, +0.080] | 0.510 [−0.025, +0.045] | 0.530 [−0.010, +0.070] |
| llama3.2:3b | 0.400 | 0.430 [−0.015, +0.075] | 0.440 [+0.000, +0.085] | 0.420 [−0.035, +0.075] |
| **qwen2.5:3b** | 0.407 | 0.407 [−0.040, +0.040] | **0.191 [−0.281, −0.151]** | 0.407 [−0.050, +0.050] |

| Model | Citation F1: answer then cite / cite then answer / two-step | Passes check: same order |
|---|---|---|
| llama3.1:8b | 0.544 / 0.517 / 0.563 | 82% / 70% / 80% |
| qwen2.5:7b | 0.524 / 0.616 / 0.559 | 75% / 74% / 70% |
| llama3.2:3b | 0.473 / 0.466 / 0.455 | 78% / 57% / 71% |
| qwen2.5:3b | 0.346 / 0.372 / 0.411 | 38% / 53% / 54% |

Full table: `results/ablation/summary.md`.

**What the ablation shows**
1. **JSON is not the cause.** Asking qwen2.5:3b for JSON without citations leaves its accuracy unchanged (0.407).
2. **Neither is the extra task.** When the same model lists its evidence *first* and then answers, accuracy is also
   unchanged (0.407).
3. **The order is the cause.** Only "answer first, then list evidence" in one reply breaks it (0.191). A small model
   that commits to an answer before it has looked at the evidence, and is then asked to justify it, changes the answer
   itself. For this model the fix is free: ask for the evidence before the answer.
4. **Citing a fixed answer is the most reliable way to get citations from small models.** The two-step setting gives
   qwen2.5:3b its best citation F1 (0.411, up from 0.346) without touching the answer, and is the best or close to the
   best for the 8B model too.
5. **No setting helps every model**: qwen2.5:7b cites best when evidence comes first (0.616), llama3.1:8b when the
   answer is fixed (0.563). The prompt order is a model-specific choice that has to be tested, not assumed.

## Run
```bash
bash scripts/run_mac.sh                 # tests, data download, four models, summary (resumable)
PYTHONPATH=src python3 -m groundeval.run --summarise-only     # re-score existing replies
bash scripts/run_ablation_mac.sh        # ablation, after the main run
```
Outputs: `results/raw/<model>.jsonl` (every reply: question id, answers, citations; no dataset text),
`results/summary.md` and `summary.json`.

## Related work
- Yang et al. (2018). HotpotQA: a dataset for diverse, explainable multi-hop question answering. EMNLP.
- Gao et al. (2023). Enabling large language models to generate text with citations (ALCE). EMNLP.
- Liu, Zhang and Liang (2023). Evaluating verifiability in generative search engines. Findings of EMNLP.

## Datasets, models and demos

- Citation replies (Kaggle): <https://www.kaggle.com/datasets/muzammalhussain11/rag-citation-replies-hotpotqa>
- Citation replies (Hugging Face): <https://huggingface.co/datasets/MHkhan50/rag-citation-replies-hotpotqa>

## Licence and citation
Code: MIT. See `CITATION.cff`. HotpotQA keeps its own licence (CC BY-SA 4.0).

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
