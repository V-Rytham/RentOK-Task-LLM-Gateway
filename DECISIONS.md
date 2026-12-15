# Architectural & Engineering Decisions (`DECISIONS.md`)

## What I Built
I built a minimal, non-streaming HTTP LLM gateway in Python (FastAPI + SQLAlchemy Async + `httpx`) that sits between callers and upstream LLM providers (Groq as primary, Google Gemini as fallback). Callers authenticate with gateway-issued virtual keys (`gw_...`, stored as SHA-256 hashes) so real provider credentials remain strictly server-side. Every request passes through an atomic pre-flight budget reservation, calls the upstream provider with bounded retry/fallback, and synchronously reconciles actual token cost and audit logs to the database before returning.

---

## Moving Parts & Request Lifecycle

```text
Client (Authorization: Bearer gw_...)
  │
  ▼
[1. FastAPI / Pydantic] ── Rejects stream=true (400) & invalid payloads (422)
  │
  ▼
[2. Auth & Atomic Budget Reserve (DB)]
  │  UPDATE virtual_keys SET spent_usd = spent_usd + reserved
  │  WHERE key_hash = :h AND is_active AND spent_usd + reserved <= budget_limit_usd
  ├──▶ Missing/Invalid key -> 401 Unauthorized
  └──▶ Over budget         -> 402 Payment Required (blocks before any LLM call)
  │
  ▼
[3. Provider Router (httpx.AsyncClient)]
  ├──▶ Primary: Groq (15s timeout, 1 retry on 5xx/network blip, immediate fallback on 429/timeout)
  └──▶ Fallback: Gemini OpenAI-compat endpoint (15s timeout)
       └──▶ Both fail -> Refund reserved budget in DB, return 502/504
  │
  ▼
[4. Cost Calculation & Sync DB Commit]
  │  actual_cost = (tokens_in * in_rate + tokens_out * out_rate) / 1M
  │  (falls back to ~4 chars/token heuristic if provider omits usage)
  │  Reconcile spent_usd + INSERT usage_logs row
  │
  ▼
[5. HTTP 200 Response]
  JSON body + X-Gateway-Provider, X-Gateway-Fallback-Used, X-Gateway-Cost-USD, X-Gateway-Remaining-Budget-USD
```

*(Note: Built from scratch—no external boilerplate used.)*

---

## 5 Most Important Decisions

### 1. Language & Framework: Python + FastAPI (Async)
* **Options considered:** Python + FastAPI, Node.js/TypeScript + Hono/Express, Go + Gin.
* **Picked:** Python + FastAPI (`uvicorn` + `httpx.AsyncClient`).
* **Tradeoff accepted:** Slightly higher memory footprint (~80–120 MB) and no compile-time type checking across the entire codebase compared to Go/TypeScript. Worth it because the workload is 99% I/O-bound (waiting on LLM APIs and DB), Pydantic v2 gives strict boundary validation, and `/docs` provides an instant test UI without building a frontend.

### 2. Non-Streaming Only (`stream: false`)
* **Options considered:** Non-streaming JSON responses vs. SSE token streaming.
* **Picked:** Non-streaming only (explicitly rejecting `stream: true` with `400`).
* **Tradeoff accepted:** Higher time-to-first-byte for callers on long completions. Worth it because non-streaming responses include exact `prompt_tokens` and `completion_tokens` in a single JSON payload, making cost calculation, atomic budget reconciliation, and fallback clean and deterministic without mid-stream disconnects or SSE chunk buffering.

### 3. Budgeting Unit: Estimated USD Cost (with INR view)
* **Options considered:** Request count, flat token count, split input/output token counts, or estimated cost.
* **Picked:** Estimated USD cost per key (`tokens_in * in_rate + tokens_out * out_rate`), using a server-side pricing table (and a conservative default rate for unknown models).
* **Tradeoff accepted:** Requires maintaining a server-side pricing table that can drift if providers change prices. Worth it because request counts ignore payload size, flat token counts ignore 3x–10x input/output and 20x+ model price differences, and split token buckets strand unused quota.

### 4. Synchronous Logging Before Response
* **Options considered:** Synchronous DB commit before returning `200` vs. async `BackgroundTasks` after returning `200`.
* **Picked:** Synchronous logging inside the request coroutine.
* **Tradeoff accepted:** Adds ~5–15 ms of latency per request and couples request success to DB availability. Worth it because it guarantees zero lost spend records on container restarts and ensures immediate read-your-writes consistency for `GET /usage` and subsequent budget checks.

### 5. Datastore: PostgreSQL (Neon) in Prod + SQLite in Tests
* **Options considered:** SQLite on local disk, Redis, PostgreSQL.
* **Picked:** SQLAlchemy Async supporting PostgreSQL (`asyncpg`) in production and SQLite (`aiosqlite`) for zero-setup offline tests.
* **Tradeoff accepted:** Slightly more ORM/URL-handling code than raw `sqlite3`. Necessary because free container hosts (Render/Railway) have ephemeral filesystems that wipe local SQLite files on redeploy, and Postgres gives true row-level locking for concurrent budget updates.

---

## First-Principles Question: Why Enforce Budgets at the Gateway Instead of Trusting Callers?
1. **Security & blast radius:** Callers (frontends, scripts, internal tools, third-party integrations) are untrusted or buggy. A single `while True` retry bug or leaked client key can burn thousands of dollars in minutes if the caller is responsible for stopping itself.
2. **Single source of truth & credential isolation:** Only the gateway holds the real provider key and sees every request across all callers. If you trust callers to self-report usage or enforce their own limits, you have no central kill switch, no consistent pricing logic, and no protection against a modified client skipping its local check.

---

## Concurrency: Two Requests on a Near-Exhausted Key at the Exact Same Millisecond
* **Handled.** A naive `SELECT spent` → `call LLM` → `UPDATE spent` flow has a classic TOCTOU race condition where two concurrent requests both read enough remaining budget, both call the LLM, and overspend the key.
* **How it's solved:** Every request runs an **atomic conditional `UPDATE ... WHERE spent_usd + reserved <= budget_limit_usd RETURNING ...`** *before* calling the LLM, locking that single row in Postgres and reserving the worst-case cost (`estimated_in + max_tokens`). The first request succeeds; the second sees `0` rows updated and is immediately rejected with `402`. After the LLM responds, the gateway reconciles `spent_usd` to the actual token cost (or refunds the reservation if both providers fail).
* **Verified:** Covered by `test_concurrent_requests_near_budget_never_overspend` (5 simultaneous requests on a key with budget for 1 → exactly 1 succeeds, 4 get `402`).

---

## Fallback Policy & Why
1. **Error classification:** Only upstream/transient failures (`TimeoutException`, `RequestError`, `429`, `5xx`) trigger retry/fallback. Client errors (`400`/`422`) and provider auth errors (`401`/`403`) fail fast—retrying a malformed prompt wastes time, and falling back on `401` hides broken server config.
2. **Bounded execution:** Primary (Groq) gets a `15s` timeout + **1 quick retry (`300ms`)** on `5xx`/network errors, but **immediate fallback** on `429` or timeout (avoiding stacked timeouts or hammering a rate-limited upstream). Secondary (Gemini) gets 1 attempt (`15s` timeout), billed at Gemini's own model rate, with `X-Gateway-Fallback-Used: true`. If both fail, the pre-flight reservation is refunded and the caller receives `502`/`504`.

---

## What I Deliberately Did NOT Build (and Why)
* **Frontend / Dashboard UI:** Not scored; FastAPI's `/docs` + `GET /usage?key=...` covers inspection with zero UI hours spent.
* **Conversation / Chat History Storage:** An LLM gateway is stateless like OpenAI's API; storing prompt/response text adds privacy/PII risk and scope without helping budget or routing.

---

## Stretch Implemented: Semantic Caching
* **How it works:** After auth and budget reservation, single-turn low-temperature (`<= 0.3`) prompts are embedded via Gemini's `text-embedding-004` API and compared (cosine similarity, threshold `0.93`, 24h TTL) against recent cached entries for the same model.
* **Why Gemini API + pure-Python cosine similarity instead of local `sentence-transformers`:** Free-tier containers (Render/Railway) have ~512 MB RAM; PyTorch + local embedding models risk OOM crashes. Calling the embedding API and running pure-Python cosine similarity uses zero extra RAM and **fails open** (falls through to the LLM on embedding error/timeout).
* **Metrics:** Cache hits refund the reservation (`$0.00` actual cost) and log `cache_hit=true` + `cost_saved_usd` in `usage_logs`, exposed via `GET /usage` and `GET /cache/stats`.

---

## Least Confident Decision: Pre-Flight Reservation with Default `max_tokens=1024`
* **Why it's good:** It strictly prevents concurrent overspend—even if 10 requests hit simultaneously on a key with $0.001 left, total spend can never exceed `budget_limit_usd`.
* **Why it's awkward:** If a caller omits `max_tokens` on a key that has `$0.00005` left (enough for a short 20-token reply, but less than a 1024-token reservation), they get `402 Budget exhausted` even though `spent_usd < budget_limit_usd`. A softer check (`spent_usd < budget_limit_usd` without pre-reservation) avoids false rejections for low-balance keys at the cost of allowing a slight 1-request overspend. I chose strictness (`fail closed`), which is safer for billing but less forgiving on the final few cents of a key.

---

## Where It Breaks & What I'd Do With One More Week
* **Where it breaks:**
  1. **Hardcoded pricing table:** If Groq or Gemini changes token prices, the code must be redeployed.
  2. **No per-minute rate limiting (RPM/TPM):** A caller with a large budget could still trigger upstream provider `429`s for other keys sharing the same server-side Groq key.
  3. **No streaming (`stream: true`):** Interactive chat UIs that expect token-by-token typing cannot use this gateway yet.
* **With one more week:**
  1. Add **Redis sliding-window rate limiting** per virtual key to protect shared upstream RPM quotas.
  2. Support **SSE streaming** with `stream_options: {"include_usage": true}` and graceful disconnect accounting.
  3. Move model pricing and provider routing weights into DB/config with hot reload, plus a **cheap-vs-capable router** for short prompts.
