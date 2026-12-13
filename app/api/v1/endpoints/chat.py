"""Chat API endpoint and lightweight Issue #2 mock responder."""

import uuid
from typing import Annotated, Protocol

from fastapi import APIRouter, Depends, status

from app.services.language import detect_language
from app.services.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["Chat"])

_MOCK_TEMPLATES: dict[str, str] = {
    "en": (
        "[Mock Response] This is a temporary mock reply from Hadaf AI Assistant "
        "(real LLM integration is pending). Received: {message}"
    ),
    "ru": (
        "[Mock Response] Это временный тестовый ответ ИИ-ассистента Ҳадаф "
        "(интеграция с реальной LLM будет добавлена позже). Получено: {message}"
    ),
    "tg": (
        "[Mock Response] Ин посухи санҷишии муваққатии ассистенти Ҳадаф аст "
        "(ҳамгироӣ бо LLM-и воқеӣ баъдан илова мешавад). Қабул шуд: {message}"
    ),
}


class ChatServiceProtocol(Protocol):
    """Dependency boundary for processing chat requests."""

    async def process_chat(self, request: ChatRequest) -> ChatResponse:
        """Process a validated chat request and return a structured response."""


class MockChatService:
    """Deterministic mock chat service for Issue #2 prior to LLM integration."""

    async def process_chat(self, request: ChatRequest) -> ChatResponse:
        """Return a deterministic temporary mock response in the detected language."""
        session_id = request.session_id or str(uuid.uuid4())
        effective_language = (
            request.language
            if (request.language and request.language != "auto")
            else detect_language(request.message)
        )
        template = _MOCK_TEMPLATES.get(effective_language, _MOCK_TEMPLATES["ru"])
        mock_reply = template.format(message=request.message)

        return ChatResponse(
            session_id=session_id,
            response=mock_reply,
            language=effective_language,
            sources=[],
            tool_calls_executed=[],
        )


_default_chat_service = MockChatService()


def get_chat_service() -> ChatServiceProtocol:
    """FastAPI dependency provider for the chat service boundary."""
    return _default_chat_service


@router.post(
    "/chat",
    status_code=status.HTTP_200_OK,
    summary="Send Chat Message",
    response_model=ChatResponse,
)
async def chat_endpoint(
    request: ChatRequest,
    chat_service: Annotated[ChatServiceProtocol, Depends(get_chat_service)],
) -> ChatResponse:
    """Validate a user chat request and return a mock assistant response."""
    return await chat_service.process_chat(request)
