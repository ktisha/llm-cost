"""
Example 05: Custom prices config — tracking a self-hosted or private model.

Use case: you run a fine-tuned model behind an OpenAI-compatible API
(e.g. vLLM, Ollama with OpenAI adapter, Azure OpenAI with custom pricing).
The model name won't be in llm-cost's built-in table, so you register it
in ~/.llm_cost/prices.json.

Setup:
    Create ~/.llm_cost/prices.json with:
    {
      "my-finetuned-llama": {"input": 0.50, "output": 1.00},
      "gpt-4o-mini": {"input": 0.10, "output": 0.40}
    }

    The second entry overrides the built-in gpt-4o-mini price — useful
    if you have a negotiated rate or use Azure pricing.

Run:
    python examples/05_custom_prices.py
"""

import json
import os
import tempfile
from pathlib import Path

# ── Demo: set up a temporary prices.json so this example is self-contained ───
_demo_prices = {
    "my-finetuned-llama": {"input": 0.50, "output": 1.00},
    "gpt-4o-mini": {"input": 0.10, "output": 0.40},  # overrides built-in 0.15/0.60
}

_tmp = tempfile.NamedTemporaryFile(
    mode="w", suffix=".json", delete=False
)
json.dump(_demo_prices, _tmp)
_tmp.close()
os.environ["LLM_COST_PRICES"] = _tmp.name
# ─────────────────────────────────────────────────────────────────────────────

from llm_cost import track_cost, get_cost, list_models
from llm_cost.pricing import _get_pricing


def show_effective_prices() -> None:
    """Print the merged pricing table (builtin + user config)."""
    from llm_cost.pricing import _BUILTIN_PRICING
    pricing = _get_pricing()

    print(f"\n{'Model':<45} {'Input':>8} {'Output':>8} {'Source':>8}")
    print("-" * 73)
    for model, prices in sorted(pricing.items()):
        source = "builtin" if model in _BUILTIN_PRICING else "custom"
        marker = " ◀" if source == "custom" else ""
        print(
            f"{model:<45} {prices['input']:>7.3f} {prices['output']:>7.3f}"
            f" {source:>8}{marker}"
        )
    print()


def demo_cost_calculation() -> None:
    """Show that custom prices are used in cost calculations."""
    cases = [
        ("my-finetuned-llama", 10_000, 5_000),
        ("gpt-4o-mini", 10_000, 5_000),   # uses overridden price 0.10/0.40, not 0.15/0.60
        ("gpt-4o", 10_000, 5_000),         # uses built-in price, not in custom config
    ]

    print(f"{'Model':<30} {'Input tok':>10} {'Output tok':>11} {'Cost':>12}")
    print("-" * 67)
    for model, inp, out in cases:
        cost = get_cost(model, inp, out)
        print(f"{model:<30} {inp:>10,} {out:>11,} ${cost:>11.6f}")
    print()


if __name__ == "__main__":
    print("=== Effective pricing table (builtin + custom config) ===")
    show_effective_prices()

    print("=== Cost calculations with custom prices ===")
    demo_cost_calculation()

    # Cleanup temp file
    os.unlink(_tmp.name)

    print("Tip: create ~/.llm_cost/prices.json to make custom prices permanent.")
    print("     Run `llm-cost prices --edit` to open it in your editor.")
    print("     Run `llm-cost models` to see the merged table with source column.")
