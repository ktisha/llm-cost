"""
Example 04: Multi-provider comparison — OpenAI vs Anthropic on the same task.

Useful for:
- Comparing cost vs quality across providers
- Tracking which model you actually use in production

Run:
    export OPENAI_API_KEY=sk-...
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/04_multi_provider.py
"""

import openai
import anthropic
from llm_cost import track_cost, get_summary, get_total, clear_all

openai_client = openai.OpenAI()
anthropic_client = anthropic.Anthropic()

TASK_PROMPT = "Write a haiku about software bugs."


# ── OpenAI variants ───────────────────────────────────────────────────────────

@track_cost(label="openai.gpt4o-mini", verbose=True)
def ask_gpt4o_mini(prompt: str) -> str:
    r = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100,
    )
    return r.choices[0].message.content


@track_cost(label="openai.gpt4o", verbose=True)
def ask_gpt4o(prompt: str) -> str:
    r = openai_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=100,
    )
    return r.choices[0].message.content


# ── Anthropic variants ────────────────────────────────────────────────────────

@track_cost(label="anthropic.haiku", verbose=True)
def ask_haiku(prompt: str) -> str:
    r = anthropic_client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text


@track_cost(label="anthropic.sonnet", verbose=True)
def ask_sonnet(prompt: str) -> str:
    r = anthropic_client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text


# ── Comparison runner ─────────────────────────────────────────────────────────

def compare(prompt: str) -> None:
    models = [
        ("GPT-4o mini", ask_gpt4o_mini),
        ("GPT-4o", ask_gpt4o),
        ("Claude Haiku", ask_haiku),
        ("Claude Sonnet", ask_sonnet),
    ]
    print(f"Prompt: {prompt!r}\n")
    for name, fn in models:
        result = fn(prompt)
        print(f"[{name}]\n{result}\n")


if __name__ == "__main__":
    clear_all()

    compare(TASK_PROMPT)

    # Cost comparison table
    print("=" * 70)
    print(f"{'Model':<30} {'Cost':>10} {'Input tok':>10} {'Output tok':>11}")
    print("-" * 70)

    rows = get_summary()
    for row in rows:
        print(
            f"{row['label']:<30} "
            f"${row['cost_usd']:>9.6f} "
            f"{row['input_tok']:>10} "
            f"{row['output_tok']:>11}"
        )

    total = get_total()
    print("-" * 70)
    print(
        f"{'TOTAL':<30} "
        f"${total['cost_usd']:>9.6f} "
        f"{total['input_tok']:>10} "
        f"{total['output_tok']:>11}"
    )

    # Cheapest model
    if rows:
        cheapest = min(rows, key=lambda r: r["cost_usd"])
        print(f"\nCheapest: {cheapest['label']} (${cheapest['cost_usd']:.6f})")
