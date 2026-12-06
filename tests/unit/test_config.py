import pytest

from agentic_memory.config import get_llm_settings, get_tenant_llm_settings
from agentic_memory.models import TenantLLMProfile


@pytest.mark.parametrize(
    ("provider", "key_name", "expected_model"),
    [
        ("google", "GEMINI_API_KEY", "gemini-3.8-flash"),
        ("openrouter", "OPENROUTER_API_KEY", "openrouter/free"),
    ],
)
def test_provider_settings_select_the_matching_key_and_model(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    key_name: str,
    expected_model: str,
) -> None:
    monkeypatch.setenv("MEMORY_LLM_PROVIDER", provider)
    monkeypatch.setenv("MEMORY_LLM_MODEL", expected_model)
    monkeypatch.setenv(key_name, "unit-test-key")

    settings = get_llm_settings()

    assert settings.provider == provider
    assert settings.model == expected_model
    assert settings.api_key == "unit-test-key"


def test_provider_name_is_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORY_LLM_PROVIDER", " GOOGLE ")
    monkeypatch.setenv("MEMORY_LLM_MODEL", "model-name")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    assert get_llm_settings().provider == "google"


def test_missing_provider_defaults_to_google(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEMORY_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("MEMORY_LLM_MODEL", "model-name")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    assert get_llm_settings().provider == "google"


@pytest.mark.parametrize(
    ("provider", "model", "key_name", "message"),
    [
        ("unsupported", "model", "GEMINI_API_KEY", "MEMORY_LLM_PROVIDER"),
        ("google", "", "GEMINI_API_KEY", "MEMORY_LLM_MODEL"),
        ("google", "model", "GEMINI_API_KEY", "GEMINI_API_KEY"),
        ("openrouter", "model", "OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
    ],
)
def test_invalid_or_incomplete_provider_settings_fail_safely(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    key_name: str,
    message: str,
) -> None:
    monkeypatch.setenv("MEMORY_LLM_PROVIDER", provider)
    monkeypatch.setenv("MEMORY_LLM_MODEL", model)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match=message):
        get_llm_settings()


def test_tenant_profile_reads_secret_by_reference_without_storing_it(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TENANT_GEMINI_CUSTOMER_A", "tenant-secret")
    db_session.add(
        TenantLLMProfile(
            tenant_id="customer-a",
            provider="google",
            model="gemini-3.5-flash-lite",
            credential_env_name="TENANT_GEMINI_CUSTOMER_A",
        )
    )
    db_session.flush()

    settings = get_tenant_llm_settings(db_session, "customer-a")

    assert settings.provider == "google"
    assert settings.model == "gemini-3.5-flash-lite"
    assert settings.api_key == "tenant-secret"
    stored = db_session.get(TenantLLMProfile, "customer-a")
    assert stored is not None
    assert "tenant-secret" not in repr(stored)


def test_tenant_profile_rejects_missing_or_wrong_namespace_secret(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_session.add(
        TenantLLMProfile(
            tenant_id="customer-b",
            provider="google",
            model="gemini-model",
            credential_env_name="TENANT_OPENROUTER_CUSTOMER_B",
        )
    )
    db_session.flush()
    monkeypatch.delenv("TENANT_OPENROUTER_CUSTOMER_B", raising=False)

    with pytest.raises(ValueError, match="provider namespace"):
        get_tenant_llm_settings(db_session, "customer-b")
