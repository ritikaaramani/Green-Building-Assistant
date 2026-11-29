"""Groq chat completions (OpenAI-compatible) over urllib: no new dependency.

The key is read from GROQ_API_KEY at call time (locally from .env via uvicorn --env-file; on Vercel from the project's
environment settings). It is only ever placed in the Authorization header: never logged, returned or written.
Errors are reported by type and HTTP status only (no response bodies, which could echo request headers).
"""
from __future__ import annotations

import json
import logging
import os
import socket
import urllib.error
import urllib.request

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"   # Groq production model with tool use; replacement for the retired llama-3.1-8b-instant
TIMEOUT_S = float(os.environ.get("GROQ_TIMEOUT_S", "20"))
MAX_TOKENS = 700                       # gpt-oss counts its (low-effort) reasoning in this budget
TEMPERATURE = 0.2
log = logging.getLogger("gba.assistant")


class LLMUnavailable(Exception):
    """No key, a timeout or an HTTP / network error. `reason` is safe to log (never contains the key)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def model() -> str:
    return (os.environ.get("GROQ_MODEL") or "").strip() or DEFAULT_MODEL


def configured() -> bool:
    return bool((os.environ.get("GROQ_API_KEY") or "").strip())


def _post(body: bytes, key: str) -> dict:
    req = urllib.request.Request(ENDPOINT, data=body, method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "green-building-assistant"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def complete(messages: list[dict], post=None) -> str:
    """The assistant message text for `messages`. Raises LLMUnavailable."""
    key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not key:
        raise LLMUnavailable("GROQ_API_KEY is not set")
    m = model()
    payload = {"model": m, "messages": messages, "temperature": TEMPERATURE, "max_completion_tokens": MAX_TOKENS}
    if m.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"
    try:
        res = (post or _post)(json.dumps(payload).encode("utf-8"), key)
    except urllib.error.HTTPError as exc:
        raise LLMUnavailable(f"Groq returned HTTP {exc.code}") from None
    except (TimeoutError, socket.timeout):
        raise LLMUnavailable("Groq timed out") from None
    except urllib.error.URLError as exc:
        kind = "timed out" if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)) else "could not be reached"
        raise LLMUnavailable(f"Groq {kind}") from None
    except (OSError, ValueError) as exc:
        raise LLMUnavailable(f"Groq request failed ({type(exc).__name__})") from None
    try:
        text = res["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LLMUnavailable("Groq returned an unexpected response") from None
    if not text.strip():
        raise LLMUnavailable("Groq returned an empty answer")
    return text.strip()
