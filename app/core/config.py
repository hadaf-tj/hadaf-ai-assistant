"""Application configuration settings."""

import os
from pathlib import Path

from pydantic import field_validator

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:  # pragma: no cover
    from pydantic import BaseModel as BaseSettings  # type: ignore

    class SettingsConfigDict:  # type: ignore
        def __init__(self, **kwargs):
            pass


_DEFAULT_CORS_ORIGINS = ["http://localhost:3000", "http://localhost:8000"]


def _resolve_docs_path() -> str:
    env_path = os.environ.get("DOCS_BASE_PATH")
    if env_path and Path(env_path).exists():
        return str(Path(env_path).resolve())

    # 1. Check local docs inside hadaf-ai-assistant/docs
    local_docs = Path(__file__).resolve().parent.parent.parent / "docs"
    if local_docs.exists() and local_docs.is_dir():
        return str(local_docs.resolve())

    # 2. Check sibling hadaf-docs directory (monorepo / local dev)
    sibling_docs = Path(__file__).resolve().parent.parent.parent.parent / "hadaf-docs"
    if sibling_docs.exists() and sibling_docs.is_dir():
        return str(sibling_docs.resolve())

    # 3. Docker paths
    for p in [Path("/app/docs"), Path("/app/hadaf-docs"), Path("/hadaf-docs")]:
        if p.exists() and p.is_dir():
            return str(p.resolve())

    return str(local_docs.resolve())


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    APP_NAME: str = "hadaf-ai-assistant"
    APP_ENV: str = "local"
    APP_HOST: str = "0.0.0.0"
    APP_PORT: int = 8001
    DEBUG: bool = True
    LOG_LEVEL: str = "info"

    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: list[str] | str = list(_DEFAULT_CORS_ORIGINS)

    # Backend Integration
    HADAF_BACKEND_URL: str = "http://localhost:8000/api/v1"
    HADAF_BACKEND_TIMEOUT: float = 10.0

    # Redis Configuration
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str | None = None
    SESSION_TTL_SECONDS: int = 86400  # 24 hours
    MEMORY_BACKEND: str = "in_memory"  # "in_memory", "redis", "auto"

    # LLM Provider Configuration
    LLM_PROVIDER: str = "mock"  # "mock", "openai", "gemini"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_API_KEY: str | None = None
    LLM_BASE_URL: str | None = None
    LLM_TEMPERATURE: float = 0.2

    # Gemini Configuration (if using Gemini directly)
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-1.5-flash"

    # RAG Configuration
    DOCS_BASE_PATH: str = _resolve_docs_path()
    RAG_CHUNK_SIZE: int = 800
    RAG_CHUNK_OVERLAP: int = 100
    RAG_TOP_K: int = 4
    RAG_DEFAULT_DOCS: list[str] = [
        "product/charter.md",
        "product/platform-bible.md",
    ]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: str | list[str]) -> list[str]:
        if isinstance(v, str):
            origins = [i.strip() for i in v.split(",") if i.strip()]
            return origins or list(_DEFAULT_CORS_ORIGINS)
        if isinstance(v, list):
            origins = [str(i).strip() for i in v if str(i).strip()]
            return origins or list(_DEFAULT_CORS_ORIGINS)
        return list(_DEFAULT_CORS_ORIGINS)

    @property
    def cors_allow_credentials(self) -> bool:
        """Disable credentials when wildcard origin is configured (CORS spec requirement)."""
        return "*" not in self.CORS_ORIGINS

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
