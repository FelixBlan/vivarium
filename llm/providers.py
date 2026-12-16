"""Clients LLM interchangeables, sans dépendance (urllib seulement).

- `OpenAICompatible` : tout service qui parle l'API « chat completions » (Gemini, Groq,
  OpenRouter, Mistral, OpenAI, LM Studio, vLLM, llama.cpp server, Ollama /v1...).
- `Ollama` : l'API native d'Ollama, pour un petit modèle local.
- `MockLLM` : réponses déterministes générées par règles, pour les tests et les démos hors ligne.

Chaque client compte ses appels, ses jetons et sa latence (`stats`), sait réessayer avec
attente exponentielle sur les erreurs 429/5xx, et peut mettre les réponses en cache disque.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .config import CACHE_DIR, Settings

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}


class LLMError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0
    cached: bool = False


@dataclass
class Stats:
    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    by_task: dict = field(default_factory=dict)

    def add(self, c: Completion, task: str) -> None:
        self.calls += 1
        self.cached += int(c.cached)
        self.prompt_tokens += c.prompt_tokens
        self.completion_tokens += c.completion_tokens
        self.seconds += c.latency
        self.by_task[task] = self.by_task.get(task, 0) + 1

    def as_dict(self) -> dict:
        return {
            "calls": self.calls, "cached": self.cached, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 2), "by_task": self.by_task,
        }


class LLM:
    """Interface commune. `task` sert au journal, au cache et au fournisseur factice."""

    name = "llm"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.stats = Stats()

    @property
    def model(self) -> str:
        return self.settings.model or self.name

    def chat(self, messages: list[Message], *, task: str = "chat", temperature: float | None = None,
             max_tokens: int = 2048, json_mode: bool = False) -> Completion:
        temperature = self.settings.temperature if temperature is None else temperature
        key = None
        if self.settings.cache:
            blob = json.dumps([self.name, self.model, messages, temperature, max_tokens, json_mode], sort_keys=True)
            key = hashlib.sha256(blob.encode()).hexdigest()[:24]
            path = CACHE_DIR / f"{key}.json"
            if path.is_file():
                c = Completion(**json.loads(path.read_text(encoding="utf-8")))
                c.cached = True
                self.stats.add(c, task)
                return c
        start = time.perf_counter()
        c = self._complete(messages, task=task, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
        c.latency = time.perf_counter() - start
        self.stats.add(c, task)
        if key:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            (CACHE_DIR / f"{key}.json").write_text(json.dumps(c.__dict__, ensure_ascii=False), encoding="utf-8")
        return c

    def _complete(self, messages, *, task, temperature, max_tokens, json_mode) -> Completion:  # pragma: no cover
        raise NotImplementedError


def _post(url: str, payload: dict, headers: dict, timeout: float, retries: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            last = LLMError(f"HTTP {e.code} sur {url} : {body}")
            last.status = e.code  # type: ignore[attr-defined]
            if e.code not in (408, 409, 429, 500, 502, 503, 504):
                raise last from None
            retry_after = e.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** attempt + random.random()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = LLMError(f"connexion impossible à {url} : {e}")
            wait = 2 ** attempt + random.random()
        if attempt < retries:
            time.sleep(min(wait, 30))
    raise last  # type: ignore[misc]


class OpenAICompatible(LLM):
    name = "openai-compatible"

    def __init__(self, settings: Settings):
        super().__init__(settings)
        if not settings.base_url:
            raise LLMError("LLM_BASE_URL manquant")
        self._json_ok = True

    def _complete(self, messages, *, task, temperature, max_tokens, json_mode) -> Completion:
        # Modèle surchargé ou épuisé (503/429) : on bascule sur les modèles de secours, dans l'ordre.
        models = [self.settings.model] + [m for m in self.settings.fallback_models if m != self.settings.model]
        for i, model in enumerate(models):
            try:
                return self._complete_one(model, messages, temperature, max_tokens, json_mode, last=i == len(models) - 1)
            except LLMError as e:
                if i == len(models) - 1 or getattr(e, "status", None) not in (429, 503, 504, None):
                    raise
        raise AssertionError("inaccessible")

    def _complete_one(self, model, messages, temperature, max_tokens, json_mode, last) -> Completion:
        retries = self.settings.max_retries if last else 1
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if self.settings.reasoning_effort:
            payload["reasoning_effort"] = self.settings.reasoning_effort
        if json_mode and self._json_ok:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {}
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        try:
            data = _post(url, payload, headers, self.settings.timeout, retries)
        except LLMError as e:
            # Certains serveurs refusent `response_format` : on réessaie sans, une fois pour toutes.
            if json_mode and self._json_ok and getattr(e, "status", None) == 400:
                self._json_ok = False
                payload.pop("response_format", None)
                data = _post(url, payload, headers, self.settings.timeout, retries)
            else:
                raise
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"réponse inattendue : {json.dumps(data)[:300]}") from None
        if not text and choice.get("finish_reason") == "length":
            raise LLMError("réponse vide : limite de jetons atteinte (le modèle a tout dépensé à réfléchir)")
        usage = data.get("usage") or {}
        return Completion(text, data.get("model", model), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


class Ollama(LLM):
    name = "ollama"

    def _complete(self, messages, *, task, temperature, max_tokens, json_mode) -> Completion:
        # Modèle surchargé ou épuisé (503/429) : on bascule sur les modèles de secours, dans l'ordre.
        models = [self.settings.model] + [m for m in self.settings.fallback_models if m != self.settings.model]
        for i, model in enumerate(models):
            try:
                return self._complete_one(model, messages, temperature, max_tokens, json_mode, last=i == len(models) - 1)
            except LLMError as e:
                if i == len(models) - 1 or getattr(e, "status", None) not in (429, 503, 504, None):
                    raise
        raise AssertionError("inaccessible")

    def _complete_one(self, model, messages, temperature, max_tokens, json_mode, last) -> Completion:
        retries = self.settings.max_retries if last else 1
        payload = {"model": model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature, "num_predict": max_tokens}}
        if json_mode:
            payload["format"] = "json"
        url = (self.settings.base_url or "http://localhost:11434").rstrip("/") + "/api/chat"
        data = _post(url, payload, {}, self.settings.timeout, self.settings.max_retries)
        return Completion(data["message"]["content"], self.settings.model, data.get("prompt_eval_count", 0), data.get("eval_count", 0))


def make_llm(settings: Settings | None = None, **overrides) -> LLM:
    settings = settings or Settings.from_env(**overrides)
    if settings.provider == "mock":
        from .mock import MockLLM
        return MockLLM(settings)
    if settings.provider == "ollama":
        return Ollama(settings)
    return OpenAICompatible(settings)
