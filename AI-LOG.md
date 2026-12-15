# AI Usage Log (`AI-LOG.md`)

## 1. Which AI Tools / Models I Used, and For What
* **Antigravity (Gemini 4 Hydrogen):**
  * First-principles architecture planning (comparing streaming vs. non-streaming, cost vs. token quotas, SQLite vs. Postgres, sync vs. async logging, stateless architecture).
  * Building the initial structure of the FastAPI service (`app/main.py`, `app/db.py`, `app/providers.py`, `app/pricing.py`, `app/security.py`).
  * Writing the `pytest` + `respx` test suite and drafting `DECISIONS.md` / `README.md`.

## 2. One Place the AI Was Wrong or Misleading, and How I Caught It
* **What happened:** When discussing async FastAPI concurrency early in planning, the initial explanation used the phrase *"a single FastAPI/Uvicorn worker handles hundreds of concurrent in-flight LLM requests"*—which initially led me to think FastAPI was spawning worker threads per request to wait on the LLM and DB.
* **How I caught it:** I traced the lifecycle step-by-step and asked explicitly what those "thread-like workers" were called. That clarified that FastAPI uses **coroutines on a single-threaded `asyncio` event loop** (cooperative `await` yielding on socket I/O), *not* OS threads per request—which also explained why we needed atomic SQL updates rather than Python thread locks.

## 3. One Place I Overrode / Pushed Back on the AI's Suggestion, and Why
* **What happened:** The AI initially presented both **tokens** (including split `max_input_tokens` / `max_output_tokens` limits) and **₹/USD cost** as reasonable options for per-key budgeting.
* **Why I pushed back:** I questioned why token caps wouldn't work just as well and pressed for concrete proof comparing the two. Once we worked through real numbers, I explicitly locked in **₹/USD cost**—defended by the fact that our gateway relies on **multiple LLM providers** (Groq primary + Gemini fallback) with very different per-token rates. A token cap cannot bound actual spend when a request falls back from one provider/model to another, whereas a unified cost cap normalizes spend across all providers.

## 4. How I Stayed in Control of Code I Didn't Type by Hand
* **Secrets & Auth (`app/security.py`, `.env.example`, `.gitignore`):**
  * Verified `.gitignore` excludes `.env`, `.env.*`, and `*.db` before creating any config files.
  * Checked `app/security.py` to confirm virtual keys are hashed with SHA-256 before DB storage, `ADMIN_SECRET` uses `secrets.compare_digest`, and `tests/test_gateway.py` explicitly asserts the upstream request receives `GROQ_API_KEY` rather than the caller's virtual key.
* **Budget Logic (`app/db.py`, `app/main.py`):**
  * Walked through the SQL `UPDATE ... WHERE spent_usd + reserved <= budget_limit_usd RETURNING ...` statement and verified via `test_concurrent_requests_near_budget_never_overspend` (5 concurrent calls via `asyncio.gather`) that only 1 succeeds and 4 are blocked with `402`.
* **Provider & Fallback Call (`app/providers.py`):**
  * Audited status code handling (`400`/`422` fail fast, `401`/`403` fail fast as `502`, `5xx` retries once, `429`/timeout falls back immediately, and `refund_reservation` runs if both providers fail).

## 5. Something I Had to Learn From Scratch This Weekend, and How I Got Up to Speed
* **Atomic pre-flight budget reservation:** Reserving the worst-case cost in the database *before* calling the LLM, then adjusting the balance to the actual token cost once the provider responds (or refunding it if the call fails).
* **Budgeting strategy:** Why a unified ₹/USD cost cap fits a multi-provider gateway better than flat or split token limits, since different providers and models have very different per-token rates.
* **Concurrency (`asyncio` event loop):** How FastAPI handles hundreds of waiting LLM/DB calls on a single thread using coroutines (`await`) instead of spawning OS threads per request.
* **DB locking and atomicity:** How a single conditional `UPDATE ... WHERE spent + reserved <= limit` locks the key row in the database, preventing race conditions and overspending when two requests arrive at the exact same millisecond.
* **How I got up to speed:** I traced the request lifecycle step by step from first principles, challenged the edge cases (like two tabs firing at once), and verified the locking behavior with a 5-way concurrent test (`asyncio.gather`).
