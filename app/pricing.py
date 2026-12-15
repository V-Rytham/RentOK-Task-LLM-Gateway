import math

# Published-style pricing in USD per 1,000,000 tokens: (input_rate, output_rate)
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "meta-llama/llama-4-scout-17b-16e-instruct": (0.11, 0.34),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
}

# Conservative fail-safe rate for any unconfigured model so it never bills as $0.
DEFAULT_RATE_PER_1M_USD: tuple[float, float] = (1.00, 2.00)

USD_TO_INR: float = 85.0


def get_model_rates_usd(model: str) -> tuple[float, float]:
    """Return (input_per_1m_usd, output_per_1m_usd) for a model."""
    return MODEL_PRICING_PER_1M_USD.get(model, DEFAULT_RATE_PER_1M_USD)


def estimate_tokens_from_text(text: str) -> int:
    """Heuristic token estimate (~4 characters per token for English text)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_input_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate prompt tokens from a list of chat messages."""
    total = 0
    for msg in messages:
        total += 4  # per-message framing overhead
        total += estimate_tokens_from_text(msg.get("content", ""))
    return max(1, total)


def calculate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    """Compute USD cost rounded to 8 decimal places."""
    in_rate, out_rate = get_model_rates_usd(model)
    cost = (tokens_in / 1_000_000) * in_rate + (tokens_out / 1_000_000) * out_rate
    return round(cost, 8)


def estimate_max_reservation_usd(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
) -> float:
    """Estimate worst-case request cost for pre-flight atomic budget reservation."""
    est_in = estimate_input_tokens(messages)
    return calculate_cost_usd(model, est_in, max_tokens)
