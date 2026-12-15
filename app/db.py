from datetime import datetime, timezone
from typing import AsyncGenerator
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    case,
    event,
    func,
    select,
    update,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class VirtualKey(Base):
    __tablename__ = "virtual_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(16), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    budget_limit_usd: Mapped[float] = mapped_column(Float, nullable=False)
    spent_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class UsageLog(Base):
    __tablename__ = "usage_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    virtual_key_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("virtual_keys.id", ondelete="CASCADE"), index=True, nullable=False
    )
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    provider_used: Mapped[str] = mapped_column(String(32), nullable=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tokens_in: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_out: Mapped[int] = mapped_column(Integer, nullable=False)
    is_estimated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cache_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cost_saved_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False, default=200)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class SemanticCacheEntry(Base):
    __tablename__ = "semantic_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_json: Mapped[str] = mapped_column(Text, nullable=False)
    response_json: Mapped[str] = mapped_column(Text, nullable=False)
    tokens_in: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_out: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


def _prepare_async_url_and_args(database_url: str) -> tuple[str, dict]:
    """Handle SQLite and Postgres/Neon connection quirks cleanly."""
    if database_url.startswith("sqlite"):
        return database_url, {"check_same_thread": False}

    parsed = urlparse(database_url)
    query = parse_qs(parsed.query)
    connect_args: dict = {}

    # asyncpg uses 'ssl=require' via connect_args instead of 'sslmode=require' in URL
    sslmode = query.pop("sslmode", None)
    query.pop("channel_binding", None)
    if sslmode and sslmode[0] in ("require", "verify-ca", "verify-full"):
        connect_args["ssl"] = "require"

    clean_query = urlencode(query, doseq=True)
    clean_url = urlunparse(parsed._replace(query=clean_query))
    return clean_url, connect_args


def create_db_engine(database_url: str) -> AsyncEngine:
    clean_url, connect_args = _prepare_async_url_and_args(database_url)
    engine = create_async_engine(
        clean_url,
        echo=False,
        pool_pre_ping=True,
        connect_args=connect_args,
    )

    if clean_url.startswith("sqlite"):

        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=5000;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


async def init_db(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_key_by_hash(session: AsyncSession, key_hash: str) -> VirtualKey | None:
    result = await session.execute(select(VirtualKey).where(VirtualKey.key_hash == key_hash))
    return result.scalar_one_or_none()


async def reserve_budget(
    session: AsyncSession, key_hash: str, reserve_usd: float
) -> VirtualKey | None:
    """Atomically reserve worst-case cost on a virtual key.

    Returns the updated VirtualKey if active and within budget, else None.
    """
    stmt = (
        update(VirtualKey)
        .where(
            VirtualKey.key_hash == key_hash,
            VirtualKey.is_active.is_(True),
            VirtualKey.spent_usd + reserve_usd <= VirtualKey.budget_limit_usd,
        )
        .values(spent_usd=VirtualKey.spent_usd + reserve_usd)
        .returning(VirtualKey)
    )
    result = await session.execute(stmt)
    row = result.scalar_one_or_none()
    await session.commit()
    return row


async def reconcile_and_log(
    session: AsyncSession,
    *,
    key_id: int,
    reserved_usd: float,
    actual_cost_usd: float,
    model: str,
    provider_used: str,
    fallback_used: bool,
    tokens_in: int,
    tokens_out: int,
    is_estimated: bool,
    latency_ms: int,
    status_code: int = 200,
    cache_hit: bool = False,
    cost_saved_usd: float = 0.0,
) -> float:
    """Reconcile pre-flight reservation with actual cost and persist usage log atomically."""
    delta = actual_cost_usd - reserved_usd
    clamped_spent = case(
        (VirtualKey.spent_usd + delta < 0.0, 0.0),
        else_=VirtualKey.spent_usd + delta,
    )
    stmt = (
        update(VirtualKey)
        .where(VirtualKey.id == key_id)
        .values(spent_usd=clamped_spent)
        .returning(VirtualKey.spent_usd, VirtualKey.budget_limit_usd)
    )
    res = await session.execute(stmt)
    spent_usd, budget_limit_usd = res.one()

    log_entry = UsageLog(
        virtual_key_id=key_id,
        model=model,
        provider_used=provider_used,
        fallback_used=fallback_used,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        is_estimated=is_estimated,
        cache_hit=cache_hit,
        cost_saved_usd=cost_saved_usd,
        cost_usd=actual_cost_usd,
        latency_ms=latency_ms,
        status_code=status_code,
    )
    session.add(log_entry)
    await session.commit()
    return max(0.0, round(budget_limit_usd - spent_usd, 8))


async def refund_reservation(
    session: AsyncSession, key_id: int, reserved_usd: float
) -> None:
    """Refund pre-flight reservation if all upstream providers fail."""
    clamped_spent = case(
        (VirtualKey.spent_usd - reserved_usd < 0.0, 0.0),
        else_=VirtualKey.spent_usd - reserved_usd,
    )
    stmt = (
        update(VirtualKey)
        .where(VirtualKey.id == key_id)
        .values(spent_usd=clamped_spent)
    )
    await session.execute(stmt)
    await session.commit()
