"""Configuration loaded from the process environment and local .env file."""

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

load_dotenv(override=False)

ProviderName = Literal["google", "openrouter"]


@dataclass(frozen=True)
class LLMSettings:
    provider: ProviderName
    model: str
    api_key: str | None


def get_llm_settings() -> LLMSettings:
    provider = os.getenv("MEMORY_LLM_PROVIDER", "google").strip().lower()
    if provider not in ("google", "openrouter"):
        raise ValueError("MEMORY_LLM_PROVIDER must be 'google' or 'openrouter'")

    model = os.getenv("MEMORY_LLM_MODEL", "").strip()
    if not model:
        raise ValueError("MEMORY_LLM_MODEL must name the selected provider's model")

    key_name = "GEMINI_API_KEY" if provider == "google" else "OPENROUTER_API_KEY"
    api_key = os.getenv(key_name, "").strip()
    if not api_key:
        raise ValueError(f"{key_name} is required when MEMORY_LLM_PROVIDER={provider}")

    return LLMSettings(provider=provider, model=model, api_key=api_key)
