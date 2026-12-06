#!/bin/bash
# Ablation of the citation prompt: 3 extra conditions x 4 models x 200 questions (about 5-6 hours on an M4).
# Needs the main run's results/raw/*.jsonl. Resumable. Commits and pushes results/ablation when done.
set -e
cd "$(dirname "$0")/.."
curl -s http://localhost:11434/api/tags >/dev/null || { echo "Start Ollama first (open the Ollama app)."; exit 1; }
git pull -q
PYTHONPATH=src python3 -m pytest -q
# Two passes: the second retries any question the server failed on in the first.
PYTHONPATH=src python3 -m groundeval.ablation --n 200
PYTHONPATH=src python3 -m groundeval.ablation --n 200
git add results/ablation
git commit -qm "Ablation results: JSON only, cite first, two-step" && git push -q && echo "Pushed."
