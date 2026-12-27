from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agentic_memory.config import LLMSettings
from agentic_memory.config import get_gemini_thinking_level
from agentic_memory.memory import extraction
from agentic_memory.memory.extraction import (
    ExtractionResult,
    GoogleMemoryExtractor,
    MemoryCandidate,
    OpenRouterMemoryExtractor,
)
from agentic_memory.models import Episode


def sample_episode() -> Episode:
    return Episode(
        id="episode-1",
        tenant_id="local",
        user_id="user-1",
        agent_id=None,
        session_id=None,
        source="conversation",
        content="I prefer Python.",
        occurred_at=datetime.now(timezone.utc),
        attributes={},
    )


def test_extraction_result_accepts_valid_memories() -> None:
    result = ExtractionResult.model_validate_json(
        '{"memories":[{"memory_type":"semantic",'
        '"content":"Prefers Python","confidence":0.9}]}'
    )

    assert result.memories == [
        MemoryCandidate(
            memory_type="semantic", content="Prefers Python", confidence=0.9
        )
    ]


def test_extraction_instruction_respects_agent_selected_memory_types() -> None:
    episode = sample_episode()
    episode.attributes = {"memory_types": ["semantic", "procedural"]}

    instruction = extraction._system_instruction(episode)

    assert "Only extract memories of these selected types: procedural, semantic" in instruction


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        '{"memories":[{"memory_type":"unknown","content":"x","confidence":0.8}]}',
        '{"memories":[{"memory_type":"semantic","content":" ","confidence":0.8}]}',
        '{"memories":[{"memory_type":"semantic","content":"x","confidence":1.1}]}',
        '{"memories":[],"unexpected":"value"}',
        '{"memories":[{"memory_type":"semantic","content":"x",'
        '"confidence":0.8,"unexpected":"value"}]}',
        '{"memories":['
        + ",".join(
            '{"memory_type":"semantic","content":"memory", "confidence":0.8}'
            for _ in range(11)
        )
        + "]}",
    ],
)
def test_extraction_result_rejects_bad_or_oversized_model_output(payload: str) -> None:
    with pytest.raises((ValidationError, ValueError)):
        ExtractionResult.model_validate_json(payload)


def test_google_adapter_uses_selected_model_and_validates_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = GoogleMemoryExtractor(
        LLMSettings(provider="google", model="chosen-model", api_key="fake-key")
    )
    captured: dict[str, object] = {}

    def fake_generate_content(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            text=(
                '{"memories":[{"memory_type":"semantic",'
                '"content":"Prefers Python","confidence":0.9}]}'
            )
        )

    monkeypatch.setattr(extractor._client.models, "generate_content", fake_generate_content)
    result = extractor.extract(sample_episode())
    extractor.close()

    assert captured["model"] == "chosen-model"
    assert "I prefer Python." in str(captured["contents"])
    config = captured["config"]
    assert config.thinking_config.thinking_level.value == "LOW"
    assert config.temperature is None
    assert result[0].memory_type == "semantic"


@pytest.mark.parametrize("level", ["low", "medium", "high"])
def test_gemini_thinking_level_can_be_configured(
    monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    monkeypatch.setenv("MEMORY_GEMINI_THINKING_LEVEL", level)

    assert get_gemini_thinking_level() == level


def test_gemini_thinking_level_rejects_unsupported_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_GEMINI_THINKING_LEVEL", "minimal")

    with pytest.raises(ValueError, match="low.*medium.*high"):
        get_gemini_thinking_level()


def test_google_client_uses_bounded_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    captured: dict[str, object] = {}
    fake_client = SimpleNamespace(models=SimpleNamespace(), close=lambda: None)

    def fake_create_client(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return fake_client

    monkeypatch.setattr(genai, "Client", fake_create_client)
    extractor = GoogleMemoryExtractor(
        LLMSettings(provider="google", model="chosen-model", api_key="fake-key")
    )

    http_options = captured["http_options"]
    assert http_options.timeout == 60_000
    assert http_options.retry_options.attempts == 2
    assert http_options.retry_options.max_delay == 4.0
    extractor.close()


def test_google_adapter_rejects_empty_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = GoogleMemoryExtractor(
        LLMSettings(provider="google", model="chosen-model", api_key="fake-key")
    )
    monkeypatch.setattr(
        extractor._client.models,
        "generate_content",
        lambda **_kwargs: SimpleNamespace(text=None),
    )

    with pytest.raises(ValueError, match="no extraction result"):
        extractor.extract(sample_episode())
    extractor.close()


def test_openrouter_adapter_uses_configured_model_and_validates_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = OpenRouterMemoryExtractor(
        LLMSettings(provider="openrouter", model="chosen-model:free", api_key="fake-key")
    )
    captured: dict[str, object] = {}

    def fake_create(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            '{"memories":[{"memory_type":"procedural",'
                            '"content":"Use Python","confidence":0.8}]}'
                        )
                    )
                )
            ]
        )

    monkeypatch.setattr(
        extractor._client.chat.completions, "create", fake_create
    )
    result = extractor.extract(sample_episode())
    extractor.close()

    assert captured["model"] == "chosen-model:free"
    assert captured["response_format"] == {"type": "json_object"}
    assert result[0].memory_type == "procedural"


def test_openrouter_adapter_rejects_empty_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extractor = OpenRouterMemoryExtractor(
        LLMSettings(provider="openrouter", model="chosen-model", api_key="fake-key")
    )
    monkeypatch.setattr(
        extractor._client.chat.completions,
        "create",
        lambda **_kwargs: SimpleNamespace(choices=[]),
    )

    with pytest.raises(ValueError, match="no extraction result"):
        extractor.extract(sample_episode())
    extractor.close()


def test_factory_selects_adapter_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MEMORY_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("MEMORY_LLM_MODEL", "chosen-model:free")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key")

    extractor = extraction.create_memory_extractor()
    assert isinstance(extractor, OpenRouterMemoryExtractor)
    extractor.close()
