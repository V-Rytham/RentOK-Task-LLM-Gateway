import asyncio
import httpx
import pytest
import respx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


async def _create_key(client: httpx.AsyncClient, name: str, budget_usd: float) -> str:
    resp = await client.post(
        "/admin/keys",
        json={"name": name, "budget_limit_usd": budget_usd},
        headers={"X-Admin-Secret": "test-admin-secret"},
    )
    assert resp.status_code == 201
    return resp.json()["virtual_key"]


@pytest.mark.asyncio
async def test_health_check(client: httpx.AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["primary_provider"] == "groq"
    assert data["fallback_provider"] == "gemini"


@pytest.mark.asyncio
async def test_admin_key_creation_requires_secret(client: httpx.AsyncClient):
    bad = await client.post("/admin/keys", json={"name": "dev", "budget_limit_usd": 1.0})
    assert bad.status_code == 401

    good = await client.post(
        "/admin/keys",
        json={"name": "dev", "budget_limit_usd": 1.0},
        headers={"X-Admin-Secret": "test-admin-secret"},
    )
    assert good.status_code == 201
    body = good.json()
    assert body["virtual_key"].startswith("gw_")
    assert body["budget_limit_usd"] == 1.0


@pytest.mark.asyncio
async def test_chat_requires_valid_virtual_key(client: httpx.AsyncClient):
    missing = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
    )
    assert missing.status_code == 401

    invalid = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer gw_nonexistent"},
    )
    assert invalid.status_code == 401


@pytest.mark.asyncio
@respx.mock
async def test_proxy_success_logs_usage_and_headers(client: httpx.AsyncClient):
    vkey = await _create_key(client, "app-1", 1.0)

    route = respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert resp.status_code == 200
    assert route.called
    # Verify real provider key was sent upstream, not virtual key
    sent_auth = route.calls[0].request.headers["Authorization"]
    assert sent_auth == "Bearer real-groq-secret-never-leaked"

    assert resp.headers["X-Gateway-Provider"] == "groq"
    assert resp.headers["X-Gateway-Fallback-Used"] == "false"
    # 100 * 0.05/1M + 50 * 0.08/1M = 0.000005 + 0.000004 = 0.000009
    assert float(resp.headers["X-Gateway-Cost-USD"]) == pytest.approx(0.000009, abs=1e-8)

    usage = await client.get(f"/usage?key={vkey}")
    assert usage.status_code == 200
    u = usage.json()
    assert u["total_requests"] == 1
    assert u["spent_usd"] == pytest.approx(0.000009, abs=1e-8)
    assert u["recent_logs"][0]["tokens_in"] == 100
    assert u["recent_logs"][0]["tokens_out"] == 50
    assert u["recent_logs"][0]["is_estimated"] is False


@pytest.mark.asyncio
@respx.mock
async def test_budget_enforcement_blocks_over_budget(client: httpx.AsyncClient):
    # Tiny budget: enough for 1 small reservation (max_tokens=10 -> ~0.000001), not 2
    vkey = await _create_key(client, "tiny", 0.000002)

    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )
    )

    first = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert first.status_code == 200

    # Second request asks for max_tokens=100 -> exceeds remaining budget -> blocked cleanly
    second = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi again"}], "max_tokens": 100},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert second.status_code == 402
    assert "Budget exhausted" in second.json()["detail"]


@pytest.mark.asyncio
@respx.mock
async def test_fallback_to_gemini_on_primary_503(client: httpx.AsyncClient):
    vkey = await _create_key(client, "fallback-test", 1.0)

    groq_route = respx.post(GROQ_URL).mock(return_value=httpx.Response(503, text="upstream down"))
    gemini_route = respx.post(GEMINI_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "gem-1",
                "model": "gemini-2.0-flash",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "From Gemini"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 25},
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert resp.status_code == 200
    assert groq_route.call_count == 2  # 1 initial + 1 retry
    assert gemini_route.call_count == 1
    assert resp.headers["X-Gateway-Provider"] == "gemini"
    assert resp.headers["X-Gateway-Fallback-Used"] == "true"

    usage = await client.get(f"/usage?key={vkey}")
    assert usage.json()["recent_logs"][0]["fallback_used"] is True
    assert usage.json()["recent_logs"][0]["provider_used"] == "gemini"


@pytest.mark.asyncio
@respx.mock
async def test_both_providers_fail_refunds_reservation(client: httpx.AsyncClient):
    vkey = await _create_key(client, "refund-test", 1.0)

    respx.post(GROQ_URL).mock(return_value=httpx.Response(500, text="err"))
    respx.post(GEMINI_URL).mock(return_value=httpx.Response(502, text="err"))

    resp = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert resp.status_code == 502

    usage = await client.get(f"/usage?key={vkey}")
    u = usage.json()
    assert u["spent_usd"] == 0.0
    assert u["total_requests"] == 0


@pytest.mark.asyncio
@respx.mock
async def test_missing_usage_falls_back_to_char_estimation(client: httpx.AsyncClient):
    vkey = await _create_key(client, "est-test", 1.0)

    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "no-usage",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "12345678"}}],
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "abcd"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert resp.status_code == 200

    usage = await client.get(f"/usage?key={vkey}")
    log = usage.json()["recent_logs"][0]
    assert log["is_estimated"] is True
    assert log["tokens_out"] == 2  # 8 chars / 4
    assert log["cost_usd"] > 0


@pytest.mark.asyncio
@respx.mock
async def test_concurrent_requests_near_budget_never_overspend(client: httpx.AsyncClient):
    # Max reserve for max_tokens=100 on llama-3.1-8b-instant is ~0.0000085.
    # Budget allows exactly 1 reservation, not 2.
    vkey = await _create_key(client, "race-test", 0.000012)

    async def slow_groq(request):
        await asyncio.sleep(0.15)
        return httpx.Response(
            200,
            json={
                "id": "race",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                # Actual cost = 100*0.05/1M + 80*0.08/1M = 0.0000114 (leaves 0.0000006 < reserve)
                "usage": {"prompt_tokens": 100, "completion_tokens": 80},
            },
        )

    respx.post(GROQ_URL).mock(side_effect=slow_groq)

    async def fire():
        return await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            headers={"Authorization": f"Bearer {vkey}", "X-No-Cache": "true"},
        )

    responses = await asyncio.gather(*(fire() for _ in range(5)))
    statuses = [r.status_code for r in responses]
    assert statuses.count(200) == 1
    assert statuses.count(402) == 4


EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-001:embedContent"
)


@pytest.mark.asyncio
@respx.mock
async def test_semantic_cache_hit_saves_cost_and_skips_llm(client: httpx.AsyncClient):
    vkey = await _create_key(client, "cache-test", 1.0)

    # First embedding: [1, 0, 0], second embedding: [0.99, 0.1, 0] (cos sim ~0.995 >= 0.93)
    respx.post(EMBED_URL).mock(
        side_effect=[
            httpx.Response(200, json={"embedding": {"values": [1.0, 0.0, 0.0]}}),
            httpx.Response(200, json={"embedding": {"values": [0.99, 0.1, 0.0]}}),
        ]
    )
    groq_route = respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-cache-1",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )
    )

    first = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Capital of France?"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert first.status_code == 200
    assert first.headers["X-Gateway-Cache"] == "MISS"
    assert groq_route.call_count == 1

    second = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "What is France's capital city?"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert second.status_code == 200
    assert second.headers["X-Gateway-Cache"] == "HIT"
    assert second.headers["X-Gateway-Provider"] == "cache"
    assert float(second.headers["X-Gateway-Cost-USD"]) == 0.0
    assert float(second.headers["X-Gateway-Cost-Saved-USD"]) == pytest.approx(0.000009, abs=1e-8)
    assert groq_route.call_count == 1  # Upstream LLM was NOT called on cache hit

    usage = (await client.get(f"/usage?key={vkey}")).json()
    assert usage["cache_hits"] == 1
    assert usage["cache_misses"] == 1
    assert usage["cache_hit_rate"] == pytest.approx(0.5)
    assert usage["total_cost_saved_usd"] == pytest.approx(0.000009, abs=1e-8)

    stats = (await client.get("/cache/stats")).json()
    assert stats["total_cached_entries"] == 1
    assert stats["cache_hits"] == 1
    assert stats["cache_hit_rate"] == pytest.approx(0.5)


@pytest.mark.asyncio
@respx.mock
async def test_semantic_cache_below_threshold_is_miss(client: httpx.AsyncClient):
    vkey = await _create_key(client, "cache-miss-test", 1.0)

    # Orthogonal vectors -> cosine similarity = 0.0 < 0.93
    respx.post(EMBED_URL).mock(
        side_effect=[
            httpx.Response(200, json={"embedding": {"values": [1.0, 0.0, 0.0]}}),
            httpx.Response(200, json={"embedding": {"values": [0.0, 1.0, 0.0]}}),
        ]
    )
    groq_route = respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-miss",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
        )
    )

    r1 = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Capital of France?"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    r2 = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Capital of Japan?"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert r1.headers["X-Gateway-Cache"] == "MISS"
    assert r2.headers["X-Gateway-Cache"] == "MISS"
    assert groq_route.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_semantic_cache_embedding_error_fails_open(client: httpx.AsyncClient):
    vkey = await _create_key(client, "cache-fail-open", 1.0)

    respx.post(EMBED_URL).mock(return_value=httpx.Response(500, text="embed error"))
    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-open",
                "model": "llama-3.1-8b-instant",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64},
        headers={"Authorization": f"Bearer {vkey}"},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Gateway-Cache"] == "MISS"

