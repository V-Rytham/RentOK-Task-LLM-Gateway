from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    database_url: str = "sqlite+aiosqlite:///./gateway.db"
    admin_secret: str = "dev-admin-secret"

    groq_api_key: str = ""
    gemini_api_key: str = ""

    primary_provider: str = "groq"
    primary_base_url: str = "https://api.groq.com/openai/v1"
    primary_default_model: str = "openai/gpt-oss-20b"

    fallback_provider: str = "gemini"
    fallback_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    fallback_default_model: str = "gemini-3.8-flash"

    provider_timeout_seconds: float = 15.0
    primary_max_retries: int = 1
    default_max_tokens_reserve: int = 1024

    # Semantic Cache (optional stretch)
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.93
    semantic_cache_ttl_seconds: int = 86400
    embedding_model: str = "gemini-embedding-001"
    embedding_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    @property
    def normalized_database_url(self) -> str:
        """Ensure postgres:// or postgresql:// URLs use the asyncpg driver."""
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            return "postgresql+asyncpg://" + url[len("postgres://") :]
        if url.startswith("postgresql://") and "+asyncpg" not in url:
            return "postgresql+asyncpg://" + url[len("postgresql://") :]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
