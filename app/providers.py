import asyncio
from dataclasses import dataclass
import httpx

from app.config import Settings
from app.pricing import estimate_input_tokens, estimate_tokens_from_text


@dataclass
class ProviderResult:
    payload: dict
    provider_used: str
    model_used: str
    fallback_used: bool
    tokens_in: int
    tokens_out: int
    is_estimated: bool


class UpstreamError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _ProviderHTTPError(Exception):
    def __init__(self, status_code: int, body: str):
        super().__init__(body)
        self.status_code = status_code
        self.body = body


async def _post_chat_completion(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
    timeout_seconds: float,
) -> dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens

    resp = await client.post(
        url,
        json=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=timeout_seconds,
    )
    if resp.status_code >= 400:
        raise _ProviderHTTPError(resp.status_code, resp.text[:500])
    return resp.json()


def _extract_usage(
    payload: dict, messages: list[dict[str, str]]
) -> tuple[int, int, bool]:
    """Return (tokens_in, tokens_out, is_estimated) from provider payload."""
    usage = payload.get("usage")
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
            return prompt_tokens, completion_tokens, False

    # Fallback heuristic when a provider omits usage metadata
    tokens_in = estimate_input_tokens(messages)
    out_text = ""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {})
        if isinstance(msg, dict):
            out_text = msg.get("content") or ""
    tokens_out = estimate_tokens_from_text(out_text)
    return tokens_in, tokens_out, True


async def call_with_fallback(
    client: httpx.AsyncClient,
    settings: Settings,
    *,
    requested_model: str | None,
    messages: list[dict[str, str]],
    temperature: float | None,
    max_tokens: int | None,
    force_primary_fail: bool = False,
) -> ProviderResult:
    """Call primary provider with bounded retry, falling back to secondary on upstream failure."""
    primary_model = requested_model or settings.primary_default_model
    primary_error_reason = "primary not configured"

    if not settings.groq_api_key and settings.primary_provider == "groq" and not force_primary_fail:
        primary_error_reason = "primary API key not configured"
    elif force_primary_fail:
        primary_error_reason = "forced primary failure via X-Force-Primary-Fail"
    else:
        primary_api_key = settings.groq_api_key
        attempts = 1 + max(0, settings.primary_max_retries)
        for attempt in range(attempts):
            try:
                payload = await _post_chat_completion(
                    client,
                    base_url=settings.primary_base_url,
                    api_key=primary_api_key,
                    model=primary_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_seconds=settings.provider_timeout_seconds,
                )
                tokens_in, tokens_out, is_estimated = _extract_usage(payload, messages)
                return ProviderResult(
                    payload=payload,
                    provider_used=settings.primary_provider,
                    model_used=payload.get("model") or primary_model,
                    fallback_used=False,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    is_estimated=is_estimated,
                )
            except _ProviderHTTPError as exc:
                if exc.status_code in (400, 422):
                    raise UpstreamError(400, f"Upstream rejected request: {exc.body}")
                if exc.status_code in (401, 403):
                    raise UpstreamError(502, "Primary provider credentials rejected.")
                if exc.status_code == 429:
                    primary_error_reason = "primary rate limited (429)"
                    break  # Don't retry a 429; immediately fall back
                primary_error_reason = f"primary HTTP {exc.status_code}: {exc.body}"
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.3)
            except httpx.TimeoutException:
                primary_error_reason = "primary request timed out"
                break  # Don't stack timeouts; immediately fall back
            except httpx.RequestError as exc:
                primary_error_reason = f"primary network error: {exc}"
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.3)

    # Fallback provider attempt
    fallback_api_key = settings.gemini_api_key
    if not fallback_api_key:
        raise UpstreamError(
            502,
            f"Primary provider failed ({primary_error_reason}) and no fallback provider key is configured.",
        )

    fallback_model = settings.fallback_default_model
    try:
        payload = await _post_chat_completion(
            client,
            base_url=settings.fallback_base_url,
            api_key=fallback_api_key,
            model=fallback_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=settings.provider_timeout_seconds,
        )
        tokens_in, tokens_out, is_estimated = _extract_usage(payload, messages)
        return ProviderResult(
            payload=payload,
            provider_used=settings.fallback_provider,
            model_used=payload.get("model") or fallback_model,
            fallback_used=True,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            is_estimated=is_estimated,
        )
    except httpx.TimeoutException:
        raise UpstreamError(
            504,
            f"Primary failed ({primary_error_reason}); fallback provider timed out.",
        )
    except _ProviderHTTPError as exc:
        raise UpstreamError(
            502,
            f"Primary failed ({primary_error_reason}); fallback failed with HTTP {exc.status_code}: {exc.body}",
        )
    except httpx.RequestError as exc:
        raise UpstreamError(
            502,
            f"Primary failed ({primary_error_reason}); fallback network error: {exc}",
        )
