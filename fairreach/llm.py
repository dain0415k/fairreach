"""Minimal OpenAI-compatible chat client (stdlib only).

Works with any endpoint that speaks /v1/chat/completions: a local Ollama
server, Groq, Google's Gemini OpenAI-compatible endpoint, OpenAI, etc.
Configure with env vars:
  FR_LLM_BASE_URL  e.g. http://localhost:11434/v1
  FR_LLM_API_KEY   (optional for local servers)
  FR_LLM_MODEL     e.g. llama3.1
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 60, retries: int = 2):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.calls = 0

    @classmethod
    def from_env(cls) -> "LLMClient | None":
        base = os.environ.get("FR_LLM_BASE_URL")
        model = os.environ.get("FR_LLM_MODEL")
        if not base or not model:
            return None
        return cls(base, model, os.environ.get("FR_LLM_API_KEY", ""))

    def chat(self, messages: list[dict]) -> str:
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0.2}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = None
        for attempt in range(self.retries + 1):
            self.calls += 1
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.load(resp)
                return data["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                last = exc
                exc.close()
                if exc.code not in (429, 500, 502, 503, 504):
                    raise LLMError(f"HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last = exc
            time.sleep(min(8, 1.5 * 2 ** attempt))   # exponential backoff
        raise LLMError(f"LLM call failed after retries: {last}")
