"""Configuration loaded from the process environment and local .env file."""

import os
from urllib.parse import quote, urlsplit
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from agentic_memory.models import TenantLLMProfile
from dotenv import load_dotenv

load_dotenv(override=False)


def get_mongo_connection() -> tuple[str, str]:
    """Build Atlas URI from a host template and separately stored credentials."""
    template = os.getenv("MONGO_DB_URI_TEMPLATE", "").strip()
    username = os.getenv("MONGO_DB_USER_NAME", "").strip()
    password = os.getenv("MONGO_DB_USER_PASSWORD", "")
    database = os.getenv("MONGO_DB_NAME", "agentic_memory").strip() or "agentic_memory"
    parsed = urlsplit(template)
    if not template or not username or not password:
        raise RuntimeError("MongoDB persistence requires MONGO_DB_URI_TEMPLATE, MONGO_DB_USER_NAME, and MONGO_DB_USER_PASSWORD")
    if parsed.scheme not in {"mongodb", "mongodb+srv"} or not parsed.hostname:
        raise RuntimeError("MONGO_DB_URI_TEMPLATE must be a MongoDB Atlas connection URI")
    host = parsed.netloc.rsplit("@", 1)[-1]
    options = parsed.query or "retryWrites=true&w=majority&appName=AgenticMemory"
    uri = f"{parsed.scheme}://{quote(username, safe='')}:{quote(password, safe='')}@{host}/{quote(database, safe='')}?{options}"
    return uri, database


def validate_hosted_storage_configuration() -> None:
    """Prevent hosted API/worker processes from silently using ephemeral stores."""
    if os.getenv("APP_ENV", "local").strip().casefold() == "local":
        return
    persistence = os.getenv("PERSISTENCE_PROVIDER", "sqlalchemy").strip().casefold()
    if persistence != "mongodb":
        raise RuntimeError("Hosted Agentic Memory requires PERSISTENCE_PROVIDER=mongodb")
    from agentic_memory.memory.vector_store import get_pinecone_settings, get_vector_store_provider
    if get_vector_store_provider() != "pinecone":
        raise RuntimeError("Hosted Agentic Memory requires MEMORY_VECTOR_STORE=pinecone")
    get_mongo_connection()
    get_pinecone_settings()
    if get_vector_store_provider() != "pinecone":
        get_embedding_settings()
    get_llm_settings()

ProviderName = Literal["google", "openrouter"]
GeminiThinkingLevel = Literal["low", "medium", "high"]


def get_episode_retention_days() -> int:
    """Return configured default TTL in days; zero means retain until manual deletion."""
    value = os.getenv("MEMORY_EPISODE_RETENTION_DAYS", "0").strip()
    try:
        days = int(value)
    except ValueError as exc:
        raise ValueError("MEMORY_EPISODE_RETENTION_DAYS must be a non-negative integer") from exc
    if days < 0:
        raise ValueError("MEMORY_EPISODE_RETENTION_DAYS must be a non-negative integer")
    return days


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


def get_tenant_llm_settings(session: Session | object, tenant_id: str) -> LLMSettings:
    """Resolve a tenant profile while keeping its credential outside the DB.

    The database holds only the name of an environment variable provisioned by
    the operator. A later deployment can replace this resolver with a managed
    secret manager without changing the worker or stored profile contract.
    """
    profile = session.get(TenantLLMProfile, tenant_id) if isinstance(session, Session) else session.get(TenantLLMProfile, tenant_id)  # type: ignore[attr-defined]
    if profile is None:
        return get_llm_settings()

    if profile.provider not in ("google", "openrouter"):
        raise ValueError("Tenant extraction profile has an unsupported provider")
    expected_prefix = (
        "TENANT_GEMINI_" if profile.provider == "google" else "TENANT_OPENROUTER_"
    )
    if not profile.credential_env_name.startswith(expected_prefix):
        raise ValueError("Tenant credential reference must use its provider namespace")
    api_key = os.getenv(profile.credential_env_name, "").strip()
    if not api_key:
        raise ValueError(
            f"Configured tenant credential {profile.credential_env_name} is missing"
        )
    if not profile.model.strip():
        raise ValueError("Tenant extraction profile must name a model")
    return LLMSettings(
        provider=profile.provider,
        model=profile.model,
        api_key=api_key,
    )
