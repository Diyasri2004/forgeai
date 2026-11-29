"""Settings, read from environment variables (or a .env file).

Everything model-related is configurable so the same code runs on a local
Ollama model, Groq's free tier, OpenRouter, or any OpenAI-compatible server.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader (KEY=VALUE per line). Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Settings:
    backend: str = "openai"          # "openai" (any OpenAI-compatible server) or "mock"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "llama3.1:8b"       # builds + runs the agent
    judge_model: str = "llama3.1:8b"  # SHOULD differ from `model` (self-preference bias)
    timeout_s: float = 120.0
    max_retries: int = 5

    @property
    def judge_is_same_model(self) -> bool:
        return self.judge_model == self.model

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(Path.cwd() / ".env")
        model = os.getenv("FORGE_MODEL", cls.model)
        return cls(
            backend=os.getenv("FORGE_BACKEND", cls.backend),
            base_url=os.getenv("FORGE_BASE_URL", cls.base_url).rstrip("/"),
            api_key=os.getenv("FORGE_API_KEY", cls.api_key),
            model=model,
            judge_model=os.getenv("FORGE_JUDGE_MODEL", model),
            timeout_s=float(os.getenv("FORGE_TIMEOUT_S", cls.timeout_s)),
            max_retries=int(os.getenv("FORGE_MAX_RETRIES", cls.max_retries)),
        )
