"""Calls to a local Ollama server. Temperature 0 and an 8k context so all ten paragraphs fit."""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Dict, Optional

URL = "http://localhost:11434/api/chat"


def chat(model: str, system: str, user: str, json_mode: bool, retries: int = 3) -> str:
    body = {"model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 300, "seed": 0}}
    if json_mode:
        body["format"] = "json"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
        except Exception:
            if attempt == retries:
                raise
            time.sleep(20 * attempt)
    return ""


def parse_cited(text: str) -> Dict:
    try:
        d = json.loads(text)
    except Exception:
        return {"answer": "", "citations": [], "valid_json": False}
    cites = d.get("citations") or d.get("evidence") or []
    if isinstance(cites, str):
        cites = [cites]
    cites = [str(c).strip().strip("[]").upper() for c in cites if str(c).strip()]
    return {"answer": str(d.get("answer", "")).strip(), "citations": cites, "valid_json": True}
