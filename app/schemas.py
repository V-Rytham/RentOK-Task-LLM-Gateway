from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    stream: bool = False


class CreateKeyRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    budget_limit_usd: float = Field(gt=0.0, le=1000.0)


class CreateKeyResponse(BaseModel):
    id: int
    name: str
    virtual_key: str
    key_prefix: str
    budget_limit_usd: float
    created_at: datetime


class UsageLogOut(BaseModel):
    id: int
    model: str
    provider_used: str
    fallback_used: bool
    tokens_in: int
    tokens_out: int
    is_estimated: bool
    cache_hit: bool
    cost_saved_usd: float
    cost_usd: float
    latency_ms: int
    status_code: int
    created_at: datetime


class UsageSummaryResponse(BaseModel):
    key_prefix: str
    name: str
    is_active: bool
    budget_limit_usd: float
    spent_usd: float
    remaining_usd: float
    spent_inr: float
    budget_limit_inr: float
    total_requests: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    total_cost_saved_usd: float
    recent_logs: list[UsageLogOut]


class CacheStatsResponse(BaseModel):
    enabled: bool
    similarity_threshold: float
    total_cached_entries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    total_cost_saved_usd: float
