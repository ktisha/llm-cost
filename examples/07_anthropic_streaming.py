"""
Example 07: Anthropic streaming with @track_cost decorator.

llm-cost reads token usage from message_start / message_delta events
that Anthropic always includes in the stream — no extra configuration needed.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/07_anthropic_streaming.py
"""

import anthropic
from llm_cost import track_cost, get_summary, get_total

client = anthropic.Anthropic()


@track_cost(verbose=True)
def ask_claude_stream(prompt: str) -> str:
    """Stream a response from Claude and return full text."""
    result = []
    with client.messages.stream(
        model="claude-3-5-haiku-20241022",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for chunk in stream:
            # stream yields MessageStreamEvent objects
            if chunk.type == "content_block_delta":
                delta = chunk.delta.text if hasattr(chunk.delta, "text") else ""
                print(delta, end="", flush=True)
                result.append(delta)
    print()
    return "".join(result)


@track_cost(label="claude-raw-stream", verbose=True)
def ask_claude_raw_stream(prompt: str) -> str:
    """Stream using low-level messages.create(stream=True) — raw SSE events."""
    result = []
    with client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    ) as stream:
        for event in stream:
            # Anthropic raw stream yields typed events:
            # RawMessageStartEvent, RawContentBlockDeltaEvent, RawMessageDeltaEvent, etc.
            if event.type == "content_block_delta" and hasattr(event.delta, "text"):
                print(event.delta.text, end="", flush=True)
                result.append(event.delta.text)
    print()
    return "".join(result)


if __name__ == "__main__":
    print("=== Claude streaming (high-level .stream()) ===\n")
    ask_claude_stream("List three benefits of Python in bullet points.")

    print("\n=== Claude streaming (raw create + stream=True) ===\n")
    ask_claude_raw_stream("What is 12 * 8? Just the number.")

    print("\n--- Session costs ---")
    for row in get_summary():
        total_tok = row["input_tok"] + row["output_tok"]
        print(f"  {row['label']}: ${row['cost_usd']:.6f} ({total_tok} tokens, {row['calls']} calls)")
    total = get_total()
    print(f"  TOTAL: ${total['cost_usd']:.6f}")
