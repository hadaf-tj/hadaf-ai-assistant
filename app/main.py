"""Hadaf AI Assistant - Main Application Entry Point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import settings


def create_application() -> FastAPI:
    """Application factory for the FastAPI instance."""
    application = FastAPI(
        title=settings.APP_NAME,
        description="AI Assistant and Support Agent for the Hadaf Platform",
        version="0.1.0",
        debug=settings.DEBUG,
    )

    # Configure CORS safely (avoid allow_credentials=True with wildcard origin)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount the same chat router under both /api/chat and /api/v1/chat
    application.include_router(api_router, prefix="/api")
    if settings.API_V1_PREFIX != "/api":
        application.include_router(api_router, prefix=settings.API_V1_PREFIX)

    return application


app = create_application()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.DEBUG,
    )
