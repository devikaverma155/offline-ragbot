"""
llm.py — Offline LLM wrapper.

Priority:
  1. Ollama  (recommended — brew install ollama && ollama pull mistral)
  2. GPT4All (fallback    — pip install gpt4all)

Both run 100% locally, no internet needed after model download.
"""

from __future__ import annotations

import json
import logging
import os

import requests

logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
OLLAMA_BASE     = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_GENERATE = f"{OLLAMA_BASE}/api/generate"
OLLAMA_TAGS     = f"{OLLAMA_BASE}/api/tags"

# Model to use — override via env: RAGBOT_MODEL=llama3
DEFAULT_MODEL = os.getenv("RAGBOT_MODEL", "mistral")


# ── Ollama ─────────────────────────────────────────────────────────────────────

def is_ollama_running() -> bool:
    """Return True if the Ollama server is reachable."""
    try:
        r = requests.get(OLLAMA_BASE, timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def list_ollama_models() -> list[str]:
    """Return names of locally available Ollama models."""
    try:
        r = requests.get(OLLAMA_TAGS, timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def _ask_ollama(prompt: str, model: str) -> str:
    """Send a prompt to Ollama and return the full response text."""
    payload = {"model": model, "prompt": prompt, "stream": True}
    try:
        with requests.post(OLLAMA_GENERATE, json=payload, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            parts: list[str] = []
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                chunk = json.loads(raw_line)
                parts.append(chunk.get("response", ""))
                if chunk.get("done"):
                    break
            return "".join(parts).strip()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Ollama is not running.\n"
            "  Start it with:  ollama serve\n"
            "  Pull a model:   ollama pull mistral"
        )


# ── GPT4All fallback ──────────────────────────────────────────────────────────

def _ask_gpt4all(prompt: str) -> str:
    """Send a prompt to GPT4All (fallback when Ollama isn't running)."""
    try:
        from gpt4all import GPT4All  # type: ignore
    except ImportError:
        raise RuntimeError(
            "Neither Ollama nor GPT4All is available.\n"
            "  Option A (recommended): brew install ollama && ollama pull mistral\n"
            "  Option B:               pip install gpt4all"
        )

    model_file = "mistral-7b-instruct-v0.1.Q4_0.gguf"
    gpt = GPT4All(model_file)
    with gpt.chat_session():
        return gpt.generate(prompt, max_tokens=1024)


# ── Public API ────────────────────────────────────────────────────────────────

def ask_llm(prompt: str, model: str = DEFAULT_MODEL) -> str:
    """
    Ask the offline LLM and return its response.

    Uses Ollama if running, otherwise falls back to GPT4All.
    """
    if is_ollama_running():
        return _ask_ollama(prompt, model)
    logger.warning("Ollama not running — falling back to GPT4All")
    return _ask_gpt4all(prompt)


def get_status() -> dict:
    """Return a status dict for display in the CLI."""
    ollama_ok = is_ollama_running()
    models    = list_ollama_models() if ollama_ok else []
    return {
        "ollama_running": ollama_ok,
        "models":         models,
        "active_model":   DEFAULT_MODEL,
    }
