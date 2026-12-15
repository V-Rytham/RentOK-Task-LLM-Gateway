# Minimal LLM Gateway

A minimal HTTP LLM gateway built with **FastAPI**, **SQLAlchemy (Async)**, and **PostgreSQL** (SQLite for local tests).

## Features
* **Virtual API Keys:** Callers authenticate with gateway-issued `gw_...` keys (stored as SHA-256 hashes); real provider keys stay server-side.
* **Per-Key Cost Budgets:** Atomic pre-flight reservation + post-response reconciliation blocks over-budget keys (`402`).
* **Fallback & Resilience:** Bounded timeout (`15s`), 1 retry on `5xx`, and automatic fallback from Groq (`openai/gpt-oss-20b`) to Gemini (`gemini-3.8-flash`).
* **Usage Logging:** Synchronous per-request logging (`GET /usage?key=...`).
* **Semantic Caching (Stretch):** Embeds single-turn, low-temperature prompts via `gemini-embedding-001` and serves cosine-similar hits (`>= 0.93`) at `$0.00` cost (`GET /cache/stats`).

## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY, GEMINI_API_KEY, ADMIN_SECRET
uvicorn app.main:app --reload
```

## Tests
```bash
pytest -v
```

## Example Request
```bash
curl -i -X POST https://minimal-llm-gateway-stc7.onrender.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer gw_YOUR_VIRTUAL_KEY" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 64}'
```

See [DECISIONS.md](./DECISIONS.md) and [AI-LOG.md](./AI-LOG.md) for architecture and engineering notes.
