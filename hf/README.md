---
license: cc-by-sa-4.0
language: [en]
task_categories: [question-answering]
tags: [retrieval-augmented-generation, citations, attribution, hotpotqa, local-llm, evaluation]
pretty_name: RAG Citation Replies on HotpotQA (four local models)
size_categories: [1K<n<10K]
---
# RAG Citation Replies on HotpotQA (four local models)

The replies behind the study **"Asking a 3B model to cite its sources halved its accuracy"**: four local models
(llama3.1:8b, qwen2.5:7b, llama3.2:3b, qwen2.5:3b via Ollama, temperature 0) answered 200 HotpotQA distractor-setting
dev questions, plainly and with sentence citations, plus three ablation prompts (JSON only, cite then answer, two-step).

**Code and full write-up:** https://github.com/MHKhan50/rag-evidence-grounding-eval

## Files
- `replies/<model>.jsonl`: main run. Fields: `id` (HotpotQA question id), `model`, `plain` (answer-only reply),
  `answer` and `citations` (sentence ids such as `P3S2`: paragraph 3, sentence 2, in HotpotQA's paragraph order),
  `valid_json`.
- `ablation/replies/<model>.jsonl`: the ablation prompts, same layout plus the prompt condition.
- `summary.json`, `summary.md`, `ablation/summary.*`: the scored results.

No question, paragraph or gold text is included; join on `id` with the HotpotQA dev set (distractor setting) to
score the replies. The repository's code does this.

## Key result
Asking for citations changed exact match by less than 0.04 for three models. qwen2.5:3b fell from 0.41 to 0.19 when it
answered first and cited second; listing the evidence first kept it at 0.41.

## Licence
CC BY-SA 4.0, because the replies are derived from HotpotQA (Yang et al., 2018; CC BY-SA 4.0). Model outputs were
produced by Muzammal Hussain.

## Citation
Hussain, M. (2026). RAG Evidence Grounding Eval. https://github.com/MHKhan50/rag-evidence-grounding-eval
