"""Configuration loaded from the process environment and local .env file."""

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

load_dotenv(override=False)

ProviderName = Literal["google", "openrouter"]
GeminiThinkingLevel = Literal["low", "medium", "high"]


def get_gemini_thinking_level() -> GeminiThinkingLevel:
    """Use low reasoning for the extraction task unless explicitly overridden."""
    value = os.getenv("MEMORY_GEMINI_THINKING_LEVEL", "low").strip().lower()
    if value not in {"low", "medium", "high"}:
        raise ValueError(
            "MEMORY_GEMINI_THINKING_LEVEL must be 'low', 'medium', or 'high'"
        )
    return value  # type: ignore[return-value]


@dataclass(frozen=True)
class LLMSettings:
    provider: ProviderName
    model: str
    api_key: str


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: Literal["google"]
    model: str
    api_key: str
    dimensions: int


def get_embedding_settings() -> EmbeddingSettings:
    provider = os.getenv("MEMORY_EMBEDDING_PROVIDER", "google").strip().lower()
    if provider != "google":
        raise ValueError("MEMORY_EMBEDDING_PROVIDER currently supports only 'google'")
    model = os.getenv("MEMORY_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    if not model:
        raise ValueError("MEMORY_EMBEDDING_MODEL must name an embedding model")
    dimensions_text = os.getenv("MEMORY_EMBEDDING_DIMENSIONS", "768").strip()
    try:
        dimensions = int(dimensions_text)
    except ValueError as exc:
        raise ValueError("MEMORY_EMBEDDING_DIMENSIONS must be an integer") from exc
    if dimensions != 768:
        raise ValueError(
            "MEMORY_EMBEDDING_DIMENSIONS is fixed at 768 for the current database schema"
        )
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required for Google embeddings")
    return EmbeddingSettings(
        provider="google", model=model, api_key=api_key, dimensions=dimensions
    )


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
