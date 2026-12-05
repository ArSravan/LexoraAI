"""Language-model clients and the choice between them.

Locally the answers come from Ollama (generation/ollama_client.py), and nothing leaves the machine. A public demo cannot run a
9B model, so a second client speaks the OpenAI chat protocol, which Groq, Google AI Studio, OpenRouter and OpenAI all offer.
Both clients have the same surface (``chat``, ``status``, ``model``), so the answer pipeline does not know which one it uses.
``make_client()`` picks one from the settings (``LEXORA_LLM_PROVIDER``).

With the hosted client the question and the retrieved passages are sent to the provider; that is the price of running without
a local model, and the application says so (see docs/DEPLOYMENT.md).
"""
from __future__ import annotations

import json
import re
import time
from typing import Callable
from urllib.parse import urlparse

import requests

from config import get_settings
from generation.ollama_client import ChatResult, OllamaClient, OllamaError

_THINK = re.compile(r"<think>.*?</think>", re.S)
_OPTIONAL = ("stream_options", "response_format", "seed")      # parameters some providers refuse: dropped, once, on a 400


class OpenAICompatClient:
    """A client for any API that implements ``/chat/completions`` with streaming."""
    provider = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 120.0, temperature: float = 0.1,
                 max_tokens: int = 1024, seed: int = 42):
        self.base_url = base_url.rstrip("/")
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self.temperature, self.max_tokens, self.seed = temperature, max_tokens, seed
        self._refused: set[str] = set()            # optional parameters this provider rejected: remembered

    @classmethod
    def from_settings(cls) -> "OpenAICompatClient":
        s = get_settings()
        return cls(s.llm_base_url, s.llm_api_key, s.llm_model or s.ollama_model, s.llm_timeout, s.ollama_temperature,
                   s.ollama_num_predict, s.seed)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    @property
    def host(self) -> str:
        return urlparse(self.base_url).netloc or self.base_url

    # ------------------------------------------------------------------ status
    def list_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=8)
        except requests.RequestException as e:
            raise OllamaError(f"Cannot reach the model API at {self.host}: {e}") from e
        if r.status_code in (401, 403):
            raise OllamaError(f"The model API at {self.host} rejected the API key (HTTP {r.status_code}).")
        if not r.ok:
            raise OllamaError(f"The model API at {self.host} answered HTTP {r.status_code} to /models.")
        try:
            return [m["id"] for m in r.json().get("data", [])]
        except (ValueError, KeyError, TypeError) as e:
            raise OllamaError(f"The model API at {self.host} returned an unexpected /models reply.") from e

    def status(self) -> dict:
        base = {"provider": "openai", "base_url": self.base_url, "host": self.host, "model": self.model, "version": None}
        if not (self.base_url and self.api_key and self.model):
            missing = [n for n, v in (("LEXORA_LLM_BASE_URL", self.base_url), ("LEXORA_LLM_API_KEY", self.api_key),
                                      ("LEXORA_LLM_MODEL", self.model)) if not v]
            return {**base, "connected": False, "model_available": False, "models": [], "error": "Not configured: " + ", ".join(missing)}
        try:
            models = self.list_models()
        except OllamaError as e:
            return {**base, "connected": False, "model_available": False, "models": [], "error": str(e)}
        # a provider may not list every usable model: an empty list is "unknown", not "missing"
        available = (not models) or self.model in models or f"models/{self.model}" in models
        return {**base, "connected": True, "model_available": available, "models": models[:40], "error": ""}

    # ------------------------------------------------------------------ chat
    def _payload(self, messages, fmt, options) -> dict:
        options = options or {}
        p = {"model": self.model, "messages": messages, "stream": True,
             "temperature": options.get("temperature", self.temperature),
             "max_tokens": options.get("num_predict", self.max_tokens)}
        if "seed" not in self._refused:
            p["seed"] = options.get("seed", self.seed)
        if "stream_options" not in self._refused:
            p["stream_options"] = {"include_usage": True}
        if fmt is not None and "response_format" not in self._refused:
            p["response_format"] = {"type": "json_object"}       # the answer schema is also in the prompt
        return p

    def _post(self, payload: dict, retried_rate_limit: bool = False):
        if not (self.base_url and self.api_key and self.model):
            raise OllamaError("The hosted model is not configured: set LEXORA_LLM_BASE_URL, LEXORA_LLM_API_KEY and LEXORA_LLM_MODEL.")
        try:
            r = requests.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=payload, stream=True,
                              timeout=(8, self.timeout))
        except requests.ConnectionError as e:
            raise OllamaError(f"The model API at {self.host} is not reachable.") from e
        except requests.Timeout as e:
            raise OllamaError(f"The model API at {self.host} timed out after {self.timeout:.0f}s.") from e
        if r.status_code in (401, 403):
            raise OllamaError(f"The model API at {self.host} rejected the API key (HTTP {r.status_code}).")
        if r.status_code == 404:
            raise OllamaError(f"The model API at {self.host} does not know the model '{self.model}' (or the base URL is wrong).")
        if r.status_code == 429:
            wait = min(float(r.headers.get("Retry-After", "5") or 5), 20.0)
            if not retried_rate_limit:
                time.sleep(wait)
                return self._post(payload, retried_rate_limit=True)
            raise OllamaError(f"The model API at {self.host} is rate-limiting this key (HTTP 429). Try again in a minute.")
        if r.status_code == 400:
            for name in _OPTIONAL:
                if name in payload and name in r.text.lower():
                    self._refused.add(name)                       # this provider does not accept it: remember, retry without
                    return self._post({k: v for k, v in payload.items() if k != name}, retried_rate_limit)
        if not r.ok:
            raise OllamaError(f"The model API at {self.host} answered HTTP {r.status_code}: {r.text[:300]}")
        return r

    def chat(self, messages: list[dict], fmt=None, options: dict | None = None, think: str | None = None,
             on_token: Callable[[str], None] | None = None) -> ChatResult:
        """One chat completion, streamed internally; ``on_token`` sees each piece. ``think`` is ignored (no such option)."""
        started = time.perf_counter()
        r = self._post(self._payload(messages, fmt, options))
        parts: list[str] = []
        usage: dict = {}
        try:
            for raw in r.iter_lines():
                if not raw:
                    continue
                line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    raise OllamaError(f"The model API reported an error: {chunk['error']}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        parts.append(piece)
                        if on_token:
                            on_token(piece)
        except requests.RequestException as e:
            raise OllamaError(f"The model API stream was interrupted: {e}") from e
        except ValueError as e:
            raise OllamaError(f"The model API sent an unreadable stream: {e}") from e
        content = _THINK.sub("", "".join(parts)).strip()
        prompt = usage.get("prompt_tokens") or len(json.dumps(messages)) // 4          # an estimate when the provider reports none
        completion = usage.get("completion_tokens") or len("".join(parts)) // 4
        return ChatResult(content=content, model=self.model, prompt_tokens=int(prompt), completion_tokens=int(completion),
                          total_seconds=time.perf_counter() - started, raw={"usage": usage})


def make_client():
    """The client chosen by ``LEXORA_LLM_PROVIDER`` (default: the local Ollama)."""
    provider = get_settings().llm_provider.strip().lower()
    if provider == "openai":
        return OpenAICompatClient.from_settings()
    if provider in ("", "ollama"):
        return OllamaClient.from_settings()
    raise OllamaError(f"LEXORA_LLM_PROVIDER must be 'ollama' or 'openai', not '{provider}'.")
