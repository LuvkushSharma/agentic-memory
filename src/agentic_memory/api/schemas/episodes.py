from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentic_memory.api.schemas.memories import MemoryScope


class EpisodeCreateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    scope: MemoryScope
    source: str = Field(default="conversation", min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=50_000)
    occurred_at: datetime | None = None
    expires_at: datetime | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class EpisodeResponse(BaseModel):
    id: str
    scope: MemoryScope
    source: str
    content: str
    occurred_at: datetime
    expires_at: datetime | None
    created_at: datetime
    metadata: dict[str, object]


class EpisodeIngestResponse(BaseModel):
    episode_id: str
    operation_id: str
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"]


class OperationResponse(BaseModel):
    id: str
    episode_id: str
    status: Literal["pending", "running", "succeeded", "failed", "cancelled"]
    created_at: datetime
    finished_at: datetime | None
    error_summary: str | None
    attempt_count: int
    max_attempts: int
    next_attempt_at: datetime | None


class OperationListResponse(BaseModel):
    items: list[OperationResponse]
    next_cursor: str | None
