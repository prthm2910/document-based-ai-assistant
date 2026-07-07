from datetime import datetime, timezone
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A single chunk of text from a document, ready for embedding."""

    id: UUID = Field(default_factory=uuid4)
    doc_id: UUID
    text: str
    page_num: int | None = None
    heading: str | None = None
    bbox: list[float] | None = None
    metadata: dict = Field(default_factory=dict)


class Document(BaseModel):
    """Metadata about an uploaded document."""

    id: UUID
    title: str
    filename: str
    page_count: int = 0
    chunk_count: int = 0
    pages: list[dict] = Field(default_factory=list)
    """Per-page data for building the sidebar (populated after parse)."""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Citation(BaseModel):
    """A source citation linking an answer claim back to a chunk."""

    id: int
    chunk_id: UUID
    page_num: int | None = None
    heading: str | None = None
    bbox: list[float] | None = None
    snippet: str
    text: str = ""


class QueryResult(BaseModel):
    """The final structured result of a query."""

    answer: str
    citations: list[Citation]
