import pytest

from agentic_memory.config import get_llm_settings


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
