from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MemoryType = Literal["episodic", "semantic", "procedural"]


class MemoryScope(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    user_id: str | None = Field(default=None, min_length=1, max_length=256)
    agent_id: str | None = Field(default=None, min_length=1, max_length=256)
    session_id: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def require_scope(self) -> "MemoryScope":
        if not any((self.user_id, self.agent_id, self.session_id)):
            raise ValueError("At least one of user_id, agent_id, or session_id is required")
        return self


class MemoryCreateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    scope: MemoryScope
    memory_type: MemoryType
    content: str = Field(min_length=1, max_length=20_000)
    episode_id: str | None = Field(default=None, min_length=1, max_length=36)
    confidence: float | None = Field(default=None, ge=0, le=1)
    valid_from: datetime | None = None
    valid_until: datetime | None = None
    metadata: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_validity_period(self) -> "MemoryCreateRequest":
        if self.valid_from is not None:
            self.valid_from = _normalize_datetime(self.valid_from)
        if self.valid_until is not None:
            self.valid_until = _normalize_datetime(self.valid_until)
        if (
            self.valid_from is not None
            and self.valid_until is not None
            and self.valid_until <= self.valid_from
        ):
            raise ValueError("valid_until must be later than valid_from")
        return self


def _normalize_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class MemoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    scope: MemoryScope
    memory_type: MemoryType
    content: str
    episode_id: str | None
    confidence: float | None
    valid_from: datetime | None
    valid_until: datetime | None
    status: str
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, object]


class MemorySearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2_000)
    scope: MemoryScope
    memory_types: list[MemoryType] | None = None
    mode: Literal["lexical", "semantic", "hybrid"] = Field(
        default="hybrid",
        description="Hybrid combines lexical and vector rankings; lexical matches terms only.",
    )
    limit: int = Field(default=10, ge=1, le=50)


class MemorySearchItem(MemoryResponse):
    score: float = Field(
        description="Mode-specific ranking score: term overlap, cosine similarity, or RRF."
    )


class MemorySearchResponse(BaseModel):
    query: str
    retrieval_method: Literal["lexical", "semantic", "hybrid"]
    results: list[MemorySearchItem]
