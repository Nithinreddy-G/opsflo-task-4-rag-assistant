from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    text: str
    distance: float = Field(ge=0)


class GenerationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    answer: str = Field(min_length=1, max_length=4000)


class RAGResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    supported: bool
    sources: list[str]
    retrieved_chunks: list[RetrievedChunk]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
