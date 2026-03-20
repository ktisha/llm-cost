"""
Example 06: OpenAI streaming with @track_cost decorator.

llm-cost automatically injects stream_options={"include_usage": True}
and reads token usage from the final chunk — no changes to your code needed.

Run:
    export OPENAI_API_KEY=sk-...
    python examples/06_openai_streaming.py
"""

import openai
from llm_cost import track_cost, get_summary, get_total

client = openai.OpenAI()


@track_cost(verbose=True)
def ask_stream(prompt: str) -> str:
    """Stream a response and return the full text."""
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        # No need to set stream_options — llm-cost adds it automatically
    )
    result = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            print(delta, end="", flush=True)
            result.append(delta)
    print()
    return "".join(result)


@track_cost(label="stream-summarizer", verbose=True)
def summarize_stream(text: str) -> str:
    """Stream a summary."""
    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Summarize in one sentence."},
            {"role": "user", "content": text},
        ],
        stream=True,
    )
    result = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            print(delta, end="", flush=True)
            result.append(delta)
    print()
    return "".join(result)


if __name__ == "__main__":
    print("=== Streaming response ===\n")
    ask_stream("Count from 1 to 5, one number per line.")

    print("\n=== Streaming summary ===\n")
    summarize_stream(
        "The Python programming language was created by Guido van Rossum "
        "and first released in 1991. It emphasizes code readability and "
        "supports multiple programming paradigms."
    )

    print("\n--- Session costs ---")
    for row in get_summary():
        total_tok = row["input_tok"] + row["output_tok"]
        print(f"  {row['label']}: ${row['cost_usd']:.6f} ({total_tok} tokens, {row['calls']} calls)")
    total = get_total()
    print(f"  TOTAL: ${total['cost_usd']:.6f}")
