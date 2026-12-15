from datetime import datetime, timedelta, timezone
import json
import math
import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db import SemanticCacheEntry


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def is_cacheable(
    messages: list[dict[str, str]],
    temperature: float | None,
    no_cache: bool,
) -> bool:
    """Only cache single-turn, low-temperature prompts when not explicitly bypassed."""
    if no_cache:
        return False
    if len(messages) != 1:
        return False
    if temperature is not None and temperature > 0.3:
        return False
    return True


async def fetch_embedding(
    client: httpx.AsyncClient,
    settings: Settings,
    text: str,
) -> list[float] | None:
    """Fetch prompt embedding from Gemini API. Fails open (returns None) on error."""
    if not settings.gemini_api_key:
        return None
    url = (
        f"{settings.embedding_base_url.rstrip('/')}/models/"
        f"{settings.embedding_model}:embedContent?key={settings.gemini_api_key}"
    )
    try:
        resp = await client.post(
            url,
            json={"content": {"parts": [{"text": text}]}},
            timeout=3.0,
        )
        if resp.status_code >= 400:
            return None
        data = resp.json()
        values = data.get("embedding", {}).get("values")
        if isinstance(values, list) and values:
            return [float(v) for v in values]
    except Exception:
        return None
    return None


async def lookup_semantic_cache(
    session: AsyncSession,
    *,
    model: str,
    embedding: list[float],
    threshold: float,
    ttl_seconds: int,
) -> tuple[SemanticCacheEntry, float] | None:
    """Find the most similar non-expired cached response for the given model."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=ttl_seconds)
    stmt = (
        select(SemanticCacheEntry)
        .where(
            SemanticCacheEntry.model == model,
            SemanticCacheEntry.created_at >= cutoff,
        )
        .order_by(SemanticCacheEntry.id.desc())
        .limit(200)
    )
    result = await session.execute(stmt)
    entries = result.scalars().all()

    best_entry: SemanticCacheEntry | None = None
    best_score = -1.0
    for entry in entries:
        try:
            vec = json.loads(entry.embedding_json)
        except Exception:
            continue
        score = cosine_similarity(embedding, vec)
        if score >= threshold and score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is not None:
        return best_entry, best_score
    return None


async def store_semantic_cache(
    session: AsyncSession,
    *,
    model: str,
    prompt_text: str,
    embedding: list[float],
    response_payload: dict,
    tokens_in: int,
    tokens_out: int,
    estimated_cost_usd: float,
) -> None:
    """Persist a new semantic cache entry."""
    entry = SemanticCacheEntry(
        model=model,
        prompt_text=prompt_text,
        embedding_json=json.dumps(embedding),
        response_json=json.dumps(response_payload),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        estimated_cost_usd=estimated_cost_usd,
    )
    session.add(entry)
    await session.commit()
