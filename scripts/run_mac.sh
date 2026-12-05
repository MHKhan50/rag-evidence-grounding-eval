#!/bin/bash
# Runs four local models on 200 HotpotQA questions through Ollama (about 3-4 hours on an M4 with 16 GB).
# Resumable: if it stops, run it again and it continues where it left off.
set -e
cd "$(dirname "$0")/.."
curl -s http://localhost:11434/api/tags >/dev/null || { echo "Start Ollama first (open the Ollama app)."; exit 1; }
python3 -m pip install --user -q numpy pytest 2>/dev/null || true
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m groundeval.run --n 200 --models qwen2.5:3b llama3.2:3b qwen2.5:7b llama3.1:8b
