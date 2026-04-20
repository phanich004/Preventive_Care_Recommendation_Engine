"""
Persistent disk-backed LRU cache for RAG explanations.

Key: hash of (patient feature vector, screening name, LLM model, prompt-version).
Value: the {screening, explanation, sources} dict returned by GuidelineRAG.explain().

Backed by a single JSONL file at engine/explain_cache/cache.jsonl — append-only
to avoid lock contention; the in-memory LRU is compacted on process start.
The cache is safe to delete at any time.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE_DIR  = os.path.join(_HERE, "explain_cache")
_CACHE_FILE = os.path.join(_CACHE_DIR, "cache.jsonl")
_MAX_SIZE   = int(os.environ.get("PCRE_EXPLAIN_CACHE_SIZE", "512"))

# Bump when we change prompt template or patient_summary formatting
_PROMPT_VERSION = "v1"

_LOCK = threading.Lock()
_MEMORY: OrderedDict[str, dict[str, Any]] = OrderedDict()
_LOADED = False


def _feature_vec(patient: dict[str, Any]) -> tuple:
    return (
        int(patient.get("age", 0)),
        str(patient.get("sex", "")),
        round(float(patient.get("bmi", 0.0)), 1),
        int(patient.get("smoker", 0)),
        int(patient.get("diabetes", 0)),
        int(patient.get("hypertension", 0)),
        int(patient.get("family_history_cancer", 0)),
        round(float(patient.get("last_checkup_years", 0.0)), 1),
    )


def _cache_key(patient: dict[str, Any], screening: str) -> str:
    model = os.environ.get("PCRE_OLLAMA_MODEL", "llama3.2")
    payload = json.dumps({
        "f": _feature_vec(patient),
        "s": screening,
        "m": model,
        "v": _PROMPT_VERSION,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    with _LOCK:
        if _LOADED:
            return
        os.makedirs(_CACHE_DIR, exist_ok=True)
        if os.path.exists(_CACHE_FILE):
            with open(_CACHE_FILE, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        _MEMORY[rec["key"]] = rec["value"]
                    except Exception:
                        continue
            # Trim oldest if over limit
            while len(_MEMORY) > _MAX_SIZE:
                _MEMORY.popitem(last=False)
        _LOADED = True


def get(patient: dict[str, Any], screening: str) -> dict[str, Any] | None:
    _ensure_loaded()
    key = _cache_key(patient, screening)
    with _LOCK:
        if key in _MEMORY:
            _MEMORY.move_to_end(key)
            return _MEMORY[key]
    return None


def put(patient: dict[str, Any], screening: str, value: dict[str, Any]) -> None:
    _ensure_loaded()
    key = _cache_key(patient, screening)
    with _LOCK:
        _MEMORY[key] = value
        _MEMORY.move_to_end(key)
        while len(_MEMORY) > _MAX_SIZE:
            _MEMORY.popitem(last=False)
        # Append-only write
        os.makedirs(_CACHE_DIR, exist_ok=True)
        with open(_CACHE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}) + "\n")


def clear() -> None:
    """Drop both in-memory and on-disk state."""
    global _LOADED
    with _LOCK:
        _MEMORY.clear()
        if os.path.exists(_CACHE_FILE):
            os.remove(_CACHE_FILE)
        _LOADED = False


def stats() -> dict[str, int]:
    _ensure_loaded()
    with _LOCK:
        return {"size": len(_MEMORY), "max_size": _MAX_SIZE}
