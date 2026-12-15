from pathlib import Path
import httpx
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import Settings
from app.db import create_db_engine, init_db
from app.main import app


@pytest_asyncio.fixture
async def client(tmp_path: Path):
    db_file = tmp_path / "test_gateway.db"
    settings = Settings(
        app_env="test",
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        admin_secret="test-admin-secret",
        groq_api_key="real-groq-secret-never-leaked",
        gemini_api_key="real-gemini-secret-never-leaked",
        primary_base_url="https://api.groq.com/openai/v1",
        fallback_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        provider_timeout_seconds=5.0,
        primary_max_retries=1,
        default_max_tokens_reserve=1024,
    )

    engine = create_db_engine(settings.normalized_database_url)
    await init_db(engine)

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_maker = async_sessionmaker(engine, expire_on_commit=False)
    app.state.http_client = httpx.AsyncClient()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac

    await app.state.http_client.aclose()
    await engine.dispose()
