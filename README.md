# RAG Evidence Grounding Eval

**When a small local model answers from retrieved paragraphs, does it cite the sentences that actually support the
answer? And can a cheap check in code catch the answers that are not grounded?**

Version `0.1.0` · Python 3.9+ · numpy · Ollama on a laptop

Retrieval-augmented answers are trusted because they come "with sources". This project measures that claim for small
models that run locally. It uses HotpotQA, where every question comes with ten paragraphs (two relevant, eight
distractors) and the exact supporting sentences are annotated.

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
To be filled after the run.

## Run
```bash
bash scripts/run_mac.sh                 # tests, data download, four models, summary (resumable)
PYTHONPATH=src python3 -m groundeval.run --summarise-only     # re-score existing replies
```
Outputs: `results/raw/<model>.jsonl` (every reply: question id, answers, citations; no dataset text),
`results/summary.md` and `summary.json`.

## Related work
- Yang et al. (2018). HotpotQA: a dataset for diverse, explainable multi-hop question answering. EMNLP.
- Gao et al. (2023). Enabling large language models to generate text with citations (ALCE). EMNLP.
- Liu, Zhang and Liang (2023). Evaluating verifiability in generative search engines. Findings of EMNLP.

## Licence and citation
Code: MIT. See `CITATION.cff`. HotpotQA keeps its own licence (CC BY-SA 4.0).
