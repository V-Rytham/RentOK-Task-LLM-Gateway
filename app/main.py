from contextlib import asynccontextmanager
import json
import time
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import JSONResponse
import httpx
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.cache import (
    fetch_embedding,
    is_cacheable,
    lookup_semantic_cache,
    store_semantic_cache,
)
from app.config import Settings, get_settings
from app.db import (
    SemanticCacheEntry,
    UsageLog,
    VirtualKey,
    create_db_engine,
    get_key_by_hash,
    init_db,
    reconcile_and_log,
    refund_reservation,
    reserve_budget,
)
from app.pricing import USD_TO_INR, calculate_cost_usd, estimate_max_reservation_usd
from app.providers import UpstreamError, call_with_fallback
from app.schemas import (
    CacheStatsResponse,
    ChatCompletionRequest,
    CreateKeyRequest,
    CreateKeyResponse,
    UsageLogOut,
    UsageSummaryResponse,
)
from app.security import (
    extract_bearer_token,
    generate_virtual_key,
    hash_key,
    verify_admin_secret,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    engine = create_db_engine(settings.normalized_database_url)
    await init_db(engine)

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_maker = async_sessionmaker(engine, expire_on_commit=False)
    app.state.http_client = httpx.AsyncClient()
    try:
        yield
    finally:
        await app.state.http_client.aclose()
        await engine.dispose()


app = FastAPI(
    title="Minimal LLM Gateway",
    version="0.1.0",
    description="Virtual API keys, per-key budget enforcement, usage logging, and provider fallback.",
    lifespan=lifespan,
)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    session_maker: async_sessionmaker[AsyncSession] = app.state.session_maker
    async with session_maker() as session:
        yield session


def get_app_settings() -> Settings:
    return getattr(app.state, "settings", None) or get_settings()


def get_http_client() -> httpx.AsyncClient:
    return app.state.http_client


@app.get("/health")
async def health(settings: Settings = Depends(get_app_settings)):
    return {
        "status": "ok",
        "primary_provider": settings.primary_provider,
        "fallback_provider": settings.fallback_provider,
    }


@app.post(
    "/admin/keys",
    response_model=CreateKeyResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_virtual_key(
    body: CreateKeyRequest,
    x_admin_secret: str | None = Header(default=None),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
):
    verify_admin_secret(x_admin_secret, settings)
    raw_key, key_prefix, key_hash = generate_virtual_key()

    record = VirtualKey(
        name=body.name,
        key_prefix=key_prefix,
        key_hash=key_hash,
        budget_limit_usd=body.budget_limit_usd,
        spent_usd=0.0,
        is_active=True,
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)

    return CreateKeyResponse(
        id=record.id,
        name=record.name,
        virtual_key=raw_key,
        key_prefix=record.key_prefix,
        budget_limit_usd=record.budget_limit_usd,
        created_at=record.created_at,
    )


@app.get("/usage", response_model=UsageSummaryResponse)
async def get_usage(
    key: str | None = Query(default=None, description="Virtual API key (gw_...)"),
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_db_session),
):
    raw_key = key or extract_bearer_token(authorization)
    vkey = await get_key_by_hash(session, hash_key(raw_key))
    if not vkey:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid virtual key.",
        )

    agg_res = await session.execute(
        select(
            func.count(UsageLog.id),
            func.coalesce(func.sum(case((UsageLog.cache_hit.is_(True), 1), else_=0)), 0),
            func.coalesce(func.sum(UsageLog.cost_saved_usd), 0.0),
        ).where(UsageLog.virtual_key_id == vkey.id)
    )
    total_requests, cache_hits, total_cost_saved = agg_res.one()
    total_requests = int(total_requests or 0)
    cache_hits = int(cache_hits or 0)
    cache_misses = max(0, total_requests - cache_hits)
    hit_rate = round(cache_hits / total_requests, 4) if total_requests > 0 else 0.0

    logs_res = await session.execute(
        select(UsageLog)
        .where(UsageLog.virtual_key_id == vkey.id)
        .order_by(UsageLog.id.desc())
        .limit(20)
    )
    logs = logs_res.scalars().all()

    remaining_usd = max(0.0, round(vkey.budget_limit_usd - vkey.spent_usd, 8))
    return UsageSummaryResponse(
        key_prefix=vkey.key_prefix,
        name=vkey.name,
        is_active=vkey.is_active,
        budget_limit_usd=vkey.budget_limit_usd,
        spent_usd=round(vkey.spent_usd, 8),
        remaining_usd=remaining_usd,
        spent_inr=round(vkey.spent_usd * USD_TO_INR, 4),
        budget_limit_inr=round(vkey.budget_limit_usd * USD_TO_INR, 4),
        total_requests=total_requests,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        cache_hit_rate=hit_rate,
        total_cost_saved_usd=round(float(total_cost_saved or 0.0), 8),
        recent_logs=[
            UsageLogOut(
                id=log.id,
                model=log.model,
                provider_used=log.provider_used,
                fallback_used=log.fallback_used,
                tokens_in=log.tokens_in,
                tokens_out=log.tokens_out,
                is_estimated=log.is_estimated,
                cache_hit=log.cache_hit,
                cost_saved_usd=log.cost_saved_usd,
                cost_usd=log.cost_usd,
                latency_ms=log.latency_ms,
                status_code=log.status_code,
                created_at=log.created_at,
            )
            for log in logs
        ],
    )


@app.get("/cache/stats", response_model=CacheStatsResponse)
async def get_cache_stats(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
):
    entries_count = int(
        (await session.execute(select(func.count(SemanticCacheEntry.id)))).scalar_one() or 0
    )
    agg_res = await session.execute(
        select(
            func.count(UsageLog.id),
            func.coalesce(func.sum(case((UsageLog.cache_hit.is_(True), 1), else_=0)), 0),
            func.coalesce(func.sum(UsageLog.cost_saved_usd), 0.0),
        )
    )
    total_requests, cache_hits, total_cost_saved = agg_res.one()
    total_requests = int(total_requests or 0)
    cache_hits = int(cache_hits or 0)
    cache_misses = max(0, total_requests - cache_hits)
    hit_rate = round(cache_hits / total_requests, 4) if total_requests > 0 else 0.0

    return CacheStatsResponse(
        enabled=settings.semantic_cache_enabled,
        similarity_threshold=settings.semantic_cache_threshold,
        total_cached_entries=entries_count,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        cache_hit_rate=hit_rate,
        total_cost_saved_usd=round(float(total_cost_saved or 0.0), 8),
    )


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    authorization: str | None = Header(default=None),
    x_force_primary_fail: str | None = Header(default=None),
    x_no_cache: str | None = Header(default=None),
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
    http_client: httpx.AsyncClient = Depends(get_http_client),
):
    if body.stream:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Streaming is not supported by this gateway; set stream=false.",
        )

    raw_key = extract_bearer_token(authorization)
    key_hash = hash_key(raw_key)

    messages_dicts = [{"role": m.role, "content": m.content} for m in body.messages]
    target_model = body.model or settings.primary_default_model
    reserve_max_tokens = body.max_tokens or settings.default_max_tokens_reserve
    reserved_usd = estimate_max_reservation_usd(
        target_model, messages_dicts, reserve_max_tokens
    )

    vkey = await reserve_budget(session, key_hash, reserved_usd)
    if vkey is None:
        existing = await get_key_by_hash(session, key_hash)
        if existing is None or not existing.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or inactive virtual key.",
            )
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=(
                f"Budget exhausted for key '{existing.key_prefix}...'. "
                f"Spent ${existing.spent_usd:.6f} of ${existing.budget_limit_usd:.6f} limit."
            ),
        )

    start = time.perf_counter()
    no_cache = (x_no_cache or "").lower() == "true"
    cacheable = settings.semantic_cache_enabled and is_cacheable(
        messages_dicts, body.temperature, no_cache
    )
    prompt_embedding: list[float] | None = None

    if cacheable:
        prompt_embedding = await fetch_embedding(
            http_client, settings, messages_dicts[0]["content"]
        )
        if prompt_embedding is not None:
            hit = await lookup_semantic_cache(
                session,
                model=target_model,
                embedding=prompt_embedding,
                threshold=settings.semantic_cache_threshold,
                ttl_seconds=settings.semantic_cache_ttl_seconds,
            )
            if hit is not None:
                entry, sim_score = hit
                latency_ms = int((time.perf_counter() - start) * 1000)
                remaining_usd = await reconcile_and_log(
                    session,
                    key_id=vkey.id,
                    reserved_usd=reserved_usd,
                    actual_cost_usd=0.0,
                    model=entry.model,
                    provider_used="cache",
                    fallback_used=False,
                    tokens_in=entry.tokens_in,
                    tokens_out=entry.tokens_out,
                    is_estimated=False,
                    latency_ms=latency_ms,
                    status_code=200,
                    cache_hit=True,
                    cost_saved_usd=entry.estimated_cost_usd,
                )
                return JSONResponse(
                    content=json.loads(entry.response_json),
                    status_code=status.HTTP_200_OK,
                    headers={
                        "X-Gateway-Provider": "cache",
                        "X-Gateway-Model": entry.model,
                        "X-Gateway-Fallback-Used": "false",
                        "X-Gateway-Cache": "HIT",
                        "X-Gateway-Cache-Similarity": f"{sim_score:.4f}",
                        "X-Gateway-Cost-USD": "0.00000000",
                        "X-Gateway-Cost-Saved-USD": f"{entry.estimated_cost_usd:.8f}",
                        "X-Gateway-Remaining-Budget-USD": f"{remaining_usd:.8f}",
                    },
                )

    force_fail = (x_force_primary_fail or "").lower() == "true"
    try:
        result = await call_with_fallback(
            http_client,
            settings,
            requested_model=body.model,
            messages=messages_dicts,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            force_primary_fail=force_fail,
        )
    except UpstreamError as exc:
        await refund_reservation(session, vkey.id, reserved_usd)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except Exception:
        await refund_reservation(session, vkey.id, reserved_usd)
        raise

    latency_ms = int((time.perf_counter() - start) * 1000)
    actual_cost_usd = calculate_cost_usd(
        result.model_used, result.tokens_in, result.tokens_out
    )
    remaining_usd = await reconcile_and_log(
        session,
        key_id=vkey.id,
        reserved_usd=reserved_usd,
        actual_cost_usd=actual_cost_usd,
        model=result.model_used,
        provider_used=result.provider_used,
        fallback_used=result.fallback_used,
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        is_estimated=result.is_estimated,
        latency_ms=latency_ms,
        status_code=200,
        cache_hit=False,
        cost_saved_usd=0.0,
    )

    if cacheable and prompt_embedding is not None:
        await store_semantic_cache(
            session,
            model=target_model,
            prompt_text=messages_dicts[0]["content"],
            embedding=prompt_embedding,
            response_payload=result.payload,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            estimated_cost_usd=actual_cost_usd,
        )

    return JSONResponse(
        content=result.payload,
        status_code=status.HTTP_200_OK,
        headers={
            "X-Gateway-Provider": result.provider_used,
            "X-Gateway-Model": result.model_used,
            "X-Gateway-Fallback-Used": "true" if result.fallback_used else "false",
            "X-Gateway-Cache": "MISS" if cacheable else "BYPASS",
            "X-Gateway-Cost-USD": f"{actual_cost_usd:.8f}",
            "X-Gateway-Remaining-Budget-USD": f"{remaining_usd:.8f}",
        },
    )
