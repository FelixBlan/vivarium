"""Réglages de la couche LLM, lus dans l'environnement puis dans `llm/.env`.

Rien n'est obligatoire : sans clé, le fournisseur `mock` (hors ligne, déterministe) est utilisé,
ce qui permet de lancer toute la chaîne et les tests sans réseau.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

LLM_DIR = Path(__file__).resolve().parent
ROOT = LLM_DIR.parent
OUT_DIR = LLM_DIR / "out"
CACHE_DIR = ROOT / "runs" / "llm-cache"

# Préréglages de fournisseurs compatibles avec l'API « chat completions » d'OpenAI.
PRESETS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.5-flash"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct:free"),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "lmstudio": ("http://localhost:1234/v1", "local-model"),
    "ollama": ("http://localhost:11434", "qwen2.5:3b"),
}


def load_dotenv(path: Path) -> None:
    """Lecteur minimal de fichier .env (sans dépendance). N'écrase pas l'environnement."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class Settings:
    provider: str = "mock"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    timeout: float = 90.0
    max_retries: int = 4
    cache: bool = False
    node: str = "node"
    reasoning_effort: str = ""
    fallback_models: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        load_dotenv(LLM_DIR / ".env")
        load_dotenv(ROOT / ".env")
        env = os.environ.get
        api_key = env("LLM_API_KEY", "")
        provider = (env("LLM_PROVIDER") or ("gemini" if api_key else "mock")).lower()
        preset_url, preset_model = PRESETS.get(provider, ("", ""))
        s = cls(
            provider=provider,
            base_url=env("LLM_BASE_URL", "") or preset_url,
            api_key=api_key,
            model=env("LLM_MODEL", "") or preset_model,
            temperature=float(env("LLM_TEMPERATURE", "0.7")),
            timeout=float(env("LLM_TIMEOUT", "90")),
            max_retries=int(env("LLM_MAX_RETRIES", "4")),
            cache=env("LLM_CACHE", "0") not in ("0", "", "false", "no"),
            node=env("NODE_BIN", "node"),
            fallback_models=[m.strip() for m in env("LLM_FALLBACK_MODELS", "gemini-flash-latest,gemini-flash-lite-latest" if provider == "gemini" else "").split(",") if m.strip()],
            reasoning_effort=env("LLM_REASONING_EFFORT", "low" if provider == "gemini" else ""),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(s, k, v)
        if s.provider in PRESETS and not s.base_url:
            s.base_url = PRESETS[s.provider][0]
        if s.provider in PRESETS and not s.model:
            s.model = PRESETS[s.provider][1]
        return s

    def describe(self) -> str:
        if self.provider == "mock":
            return "mock (hors ligne)"
        return f"{self.provider} · {self.model} · {self.base_url}"
