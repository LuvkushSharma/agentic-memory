from contextlib import contextmanager

from agentic_memory import observability


def test_tracing_is_a_noop_without_both_credentials(monkeypatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(
        observability,
        "_get_langfuse_client",
        lambda: (_ for _ in ()).throw(AssertionError("client should not initialize")),
    )

    with observability.observation("test.span") as span:
        assert span is None
    observability.flush_traces()


def test_tracing_exports_only_explicit_metadata_when_enabled(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeSpan:
        def update(self, **kwargs: object) -> None:
            captured["update"] = kwargs

    @contextmanager
    def fake_observation(**kwargs: object):
        captured["start"] = kwargs
        yield FakeSpan()

    class FakeClient:
        start_as_current_observation = staticmethod(fake_observation)

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-test")
    monkeypatch.setattr(observability, "_get_langfuse_client", lambda: FakeClient())

    with observability.observation(
        "memory.extraction",
        as_type="generation",
        model="test-model",
        input_metadata={"episode_id": "episode-1"},
        metadata={"provider": "google"},
    ) as span:
        assert span is not None
        span.update(output={"memory_count": 1})

    assert captured["start"] == {
        "as_type": "generation",
        "name": "memory.extraction",
        "model": "test-model",
        "input": {"episode_id": "episode-1"},
        "metadata": {"provider": "google"},
    }
    assert captured["update"] == {"output": {"memory_count": 1}}


def test_langfuse_initialization_failure_does_not_break_the_request(monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-test")
    monkeypatch.setattr(
        observability,
        "_get_langfuse_client",
        lambda: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    with observability.observation("test.span") as span:
        assert span is None
