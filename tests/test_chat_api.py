"""Standalone API tests for GitHub Issue #2 (FastAPI Chat Endpoint)."""

import pytest
from starlette.testclient import TestClient

from app.api.v1.endpoints.chat import get_chat_service
from app.core.config import Settings
from app.main import app, create_application
from app.services.schemas import ChatRequest, ChatResponse

client = TestClient(app)


@pytest.mark.parametrize("path", ["/api/chat", "/api/v1/chat"])
def test_chat_routes_return_deterministic_mock_response(path: str) -> None:
    """Both /api/chat and /api/v1/chat succeed with identical deterministic mock schema."""
    payload = {
        "message": "What is the platform commission?",
        "session_id": "test-session-123",
        "language": "en",
    }

    first = client.post(path, json=payload)
    second = client.post(path, json=payload)

    assert first.status_code == 200
    assert second.status_code == 200

    data_first = first.json()
    data_second = second.json()

    assert data_first == data_second
    assert data_first["session_id"] == "test-session-123"
    assert data_first["language"] == "en"
    assert "mock" in data_first["response"].lower()
    assert data_first["sources"] == []
    assert data_first["tool_calls_executed"] == []


def test_both_chat_routes_return_compatible_response_schemas() -> None:
    """Ensure /api/chat and /api/v1/chat share identical response structure and content."""
    payload = {
        "message": "Какая комиссия на платформе?",
        "session_id": "shared-session",
        "language": "ru",
    }

    res_legacy = client.post("/api/chat", json=payload)
    res_v1 = client.post("/api/v1/chat", json=payload)

    assert res_legacy.status_code == 200
    assert res_v1.status_code == 200
    assert set(res_legacy.json().keys()) == {
        "session_id",
        "response",
        "language",
        "sources",
        "tool_calls_executed",
    }
    assert res_legacy.json() == res_v1.json()


def test_chat_generates_session_id_and_detects_language_when_omitted() -> None:
    """Omitted session_id generates a UUID and omitted language triggers detection."""
    res_tg = client.post("/api/chat", json={"message": "Салом, комиссия чанд аст?"})
    assert res_tg.status_code == 200
    data_tg = res_tg.json()
    assert data_tg["session_id"]
    assert data_tg["language"] == "tg"
    assert "mock" in data_tg["response"].lower()

    res_auto = client.post(
        "/api/v1/chat",
        json={"message": "Hello, how does Hadaf work?", "language": "auto"},
    )
    assert res_auto.status_code == 200
    assert res_auto.json()["language"] == "en"


@pytest.mark.parametrize("path", ["/api/chat", "/api/v1/chat"])
def test_chat_validation_empty_message(path: str) -> None:
    """Empty message must return HTTP 422."""
    response = client.post(path, json={"message": "", "language": "ru"})
    assert response.status_code == 422


@pytest.mark.parametrize("path", ["/api/chat", "/api/v1/chat"])
def test_chat_validation_missing_message(path: str) -> None:
    """Missing required message field must return HTTP 422."""
    response = client.post(path, json={"language": "ru"})
    assert response.status_code == 422


@pytest.mark.parametrize("path", ["/api/chat", "/api/v1/chat"])
def test_chat_validation_message_too_long(path: str) -> None:
    """Message exceeding 4000 characters must return HTTP 422."""
    response = client.post(path, json={"message": "a" * 4001, "language": "en"})
    assert response.status_code == 422


@pytest.mark.parametrize("invalid_lang", ["fr", "uz", "de"])
def test_chat_validation_unsupported_language(invalid_lang: str) -> None:
    """Unsupported language codes must return HTTP 422."""
    for path in ("/api/chat", "/api/v1/chat"):
        response = client.post(
            path,
            json={"message": "Hello", "language": invalid_lang},
        )
        assert response.status_code == 422


def test_swagger_docs_and_openapi_include_both_chat_routes() -> None:
    """Swagger UI and OpenAPI JSON are accessible and list both chat endpoints."""
    docs_res = client.get("/docs")
    assert docs_res.status_code == 200

    openapi_res = client.get("/openapi.json")
    assert openapi_res.status_code == 200
    schema = openapi_res.json()
    paths = schema.get("paths", {})

    assert "/api/chat" in paths
    assert "post" in paths["/api/chat"]
    assert "/api/v1/chat" in paths
    assert "post" in paths["/api/v1/chat"]


def test_cors_preflight_for_configured_allowed_origin() -> None:
    """CORS preflight returns allow-origin headers for configured origins."""
    response = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert response.status_code == 200
    assert (
        response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    )
    assert response.headers.get("access-control-allow-credentials") == "true"


def test_cors_wildcard_disables_allow_credentials_safely() -> None:
    """Wildcard CORS origins must automatically disable allow_credentials."""
    wildcard_settings = Settings(CORS_ORIGINS="*")
    assert wildcard_settings.CORS_ORIGINS == ["*"]
    assert wildcard_settings.cors_allow_credentials is False

    csv_settings = Settings(CORS_ORIGINS="https://hadaf.tj, http://localhost:3000")
    assert csv_settings.CORS_ORIGINS == ["https://hadaf.tj", "http://localhost:3000"]
    assert csv_settings.cors_allow_credentials is True


def test_chat_service_dependency_boundary_override() -> None:
    """Verify get_chat_service dependency can be swapped cleanly in future Issue #3."""

    class CustomStubService:
        async def process_chat(self, request: ChatRequest) -> ChatResponse:
            return ChatResponse(
                session_id=request.session_id or "custom-session",
                response="custom dependency override",
                language="en",
            )

    local_app = create_application()
    local_app.dependency_overrides[get_chat_service] = lambda: CustomStubService()

    try:
        local_client = TestClient(local_app)
        res = local_client.post("/api/chat", json={"message": "Hello"})
        assert res.status_code == 200
        assert res.json()["response"] == "custom dependency override"
    finally:
        local_app.dependency_overrides.clear()
