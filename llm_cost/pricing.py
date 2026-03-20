# Pricing per 1M tokens (input, output) in USD
# These are the built-in defaults.
# To override or add models, edit ~/.llm_cost/prices.json
# Updated: 2025
from __future__ import annotations

import json
import os
from pathlib import Path

_BUILTIN_PRICING: dict[str, dict[str, float]] = {
    # OpenAI
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-4": {"input": 30.00, "output": 60.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "o1": {"input": 15.00, "output": 60.00},
    "o1-mini": {"input": 3.00, "output": 12.00},
    "o3-mini": {"input": 1.10, "output": 4.40},
    # Anthropic
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-3-5-sonnet-20240620": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    "claude-opus-4-5": {"input": 15.00, "output": 75.00},
    # Gemini
    "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}

# Aliases for common shorthand model names → canonical name
ALIASES: dict[str, str] = {
    "gpt-4o-mini-2024-07-18": "gpt-4o-mini",
    "gpt-4o-2024-11-20": "gpt-4o",
    "gpt-4o-2024-08-06": "gpt-4o",
    "gpt-4o-2024-05-13": "gpt-4o",
    "claude-3-5-sonnet-latest": "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-latest": "claude-3-5-haiku-20241022",
}

_PRICES_FILE = Path(
    os.environ.get("LLM_COST_PRICES", Path.home() / ".llm_cost" / "prices.json")
)


def _load_user_prices() -> dict[str, dict[str, float]]:
    """Load user-defined prices from config file. Returns {} if file absent or invalid."""
    if not _PRICES_FILE.exists():
        return {}
    try:
        data = json.loads(_PRICES_FILE.read_text())
        if not isinstance(data, dict):
            return {}
        # Validate shape: {model: {input: float, output: float}}
        validated: dict[str, dict[str, float]] = {}
        for model, prices in data.items():
            if isinstance(prices, dict) and "input" in prices and "output" in prices:
                validated[model] = {
                    "input": float(prices["input"]),
                    "output": float(prices["output"]),
                }
        return validated
    except (json.JSONDecodeError, ValueError, OSError):
        return {}


def _get_pricing() -> dict[str, dict[str, float]]:
    """Merge builtin prices with user overrides. User config takes precedence."""
    merged = dict(_BUILTIN_PRICING)
    merged.update(_load_user_prices())
    return merged


# Public alias kept for compatibility (CLI reads PRICING directly)
@property  # type: ignore[misc]
def _pricing_proxy():
    return _get_pricing()


def get_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate cost in USD for a given model and token counts."""
    pricing = _get_pricing()
    resolved = ALIASES.get(model, model)
    prices = pricing.get(resolved)
    if prices is None:
        return 0.0
    cost = (input_tokens / 1_000_000) * prices["input"]
    cost += (output_tokens / 1_000_000) * prices["output"]
    return round(cost, 8)


def list_models() -> list[str]:
    return sorted(_get_pricing().keys())


def get_prices_file() -> Path:
    return _PRICES_FILE


def write_example_prices_file() -> Path:
    """Create an example prices.json with current effective prices if it doesn't exist."""
    path = _PRICES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            json.dumps(
                {
                    "# Comment": "Add or override model prices here (USD per 1M tokens)",
                    "my-custom-model": {"input": 1.00, "output": 3.00},
                },
                indent=2,
            )
        )
    return path


# Keep PRICING as a module-level name for backward compat with CLI
# (CLI does `from .pricing import PRICING`)
PRICING = _BUILTIN_PRICING  # CLI merges user prices explicitly via _get_pricing()
