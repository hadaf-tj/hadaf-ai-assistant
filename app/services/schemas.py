"""Data schemas for Chat API, session memory, and agent orchestration."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single message in a conversational thread."""

    role: str = Field(
        description="Role of the author: 'user', 'assistant', or 'system'"
    )
    content: str = Field(description="Text content of the message")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp",
    )


class SourceCitation(BaseModel):
    """Citation pointing to a knowledge base document or section."""

    title: str = Field(description="Document title")
    source: str = Field(description="Source file path or identifier")
    section: str | None = Field(default=None, description="Section heading")
    breadcrumbs: str | None = Field(
        default=None, description="Heading hierarchy breadcrumbs"
    )


class ChatRequest(BaseModel):
    """User chat request payload."""

    message: str = Field(
        min_length=1,
        max_length=4000,
        description="User question or input prompt",
    )
    session_id: str | None = Field(
        default=None,
        description="Unique session identifier. A new UUID is generated if omitted.",
    )
    language: str | None = Field(
        default=None,
        pattern="^(ru|tg|en|auto)$",
        description="Target language: 'ru', 'tg', 'en', or None/'auto' for automatic language detection",
    )


class ChatResponse(BaseModel):
    """Assistant chat response payload."""

    session_id: str = Field(description="Session ID of the conversation")
    response: str = Field(description="Assistant response text")
    language: str = Field(description="Language of the response")
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="Knowledge base sources retrieved for grounding the answer",
    )
    tool_calls_executed: list[str] = Field(
        default_factory=list,
        description="List of backend API tools invoked during generation",
    )
