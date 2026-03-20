"""
Example 08: Async streaming with OpenAI and Anthropic.

Typical use case: FastAPI endpoint or any asyncio-based application.

Run:
    export OPENAI_API_KEY=sk-...
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/08_async_streaming.py
"""

import asyncio
import openai
import anthropic
from llm_cost import track_cost, get_summary, get_total

openai_client = openai.AsyncOpenAI()
anthropic_client = anthropic.AsyncAnthropic()


# ── OpenAI async streaming ────────────────────────────────────────────────────

@track_cost(label="async-openai", verbose=True)
async def ask_openai_async(prompt: str) -> str:
    result = []
    stream = await openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            print(delta, end="", flush=True)
            result.append(delta)
    print()
    return "".join(result)


# ── Anthropic async streaming ─────────────────────────────────────────────────

@track_cost(label="async-anthropic", verbose=True)
async def ask_anthropic_async(prompt: str) -> str:
    result = []
    stream = await anthropic_client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    async for event in stream:
        if event.type == "content_block_delta" and hasattr(event.delta, "text"):
            print(event.delta.text, end="", flush=True)
            result.append(event.delta.text)
    print()
    return "".join(result)


# ── FastAPI-style parallel execution ─────────────────────────────────────────

@track_cost(label="parallel-batch", verbose=True)
async def ask_parallel(prompts: list[str]) -> list[str]:
    """Run multiple LLM calls concurrently under a single label."""
    async def one(prompt):
        r = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=20,
        )
        return r.choices[0].message.content

    return await asyncio.gather(*[one(p) for p in prompts])


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    print("=== OpenAI async stream ===\n")
    await ask_openai_async("Name three programming languages in a comma-separated list.")

    print("\n=== Anthropic async stream ===\n")
    await ask_anthropic_async("What is the speed of light? One sentence.")

    print("\n=== Parallel batch (3 concurrent calls, one label) ===\n")
    answers = await ask_parallel([
        "Capital of Japan?",
        "Capital of Germany?",
        "Capital of Brazil?",
    ])
    for q, a in zip(["Japan", "Germany", "Brazil"], answers):
        print(f"  {q}: {a}")

    print("\n--- Session costs ---")
    for row in get_summary():
        total_tok = row["input_tok"] + row["output_tok"]
        print(f"  {row['label']}: ${row['cost_usd']:.6f} ({total_tok} tokens, {row['calls']} calls)")
    total = get_total()
    print(f"  TOTAL: ${total['cost_usd']:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
