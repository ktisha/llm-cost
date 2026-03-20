"""
Example 02: Anthropic Claude usage with @track_cost decorator.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/02_anthropic_basic.py
"""

import anthropic
from llm_cost import track_cost

client = anthropic.Anthropic()


@track_cost(label="claude-chat", verbose=True)
def ask_claude(prompt: str) -> str:
    response = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


@track_cost(label="claude-analyst", verbose=True)
def analyze_sentiment(text: str) -> str:
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=128,
        system="Classify the sentiment of the text as POSITIVE, NEGATIVE, or NEUTRAL. Reply with one word only.",
        messages=[{"role": "user", "content": text}],
    )
    return response.content[0].text.strip()


if __name__ == "__main__":
    answer = ask_claude("Explain Python decorators in one paragraph.")
    print(f"\nClaude says:\n{answer}\n")

    reviews = [
        "This product is absolutely amazing, I love it!",
        "Terrible experience, would not recommend.",
        "It arrived on time. Works as described.",
    ]

    print("Sentiment analysis:")
    for review in reviews:
        sentiment = analyze_sentiment(review)
        print(f"  [{sentiment}] {review}")

    from llm_cost import get_summary, get_total
    print("\n--- Session costs ---")
    for row in get_summary():
        print(f"  {row['label']}: ${row['cost_usd']:.6f} ({row['input_tok']}→{row['output_tok']} tokens)")
    total = get_total()
    print(f"  TOTAL: ${total['cost_usd']:.6f}")
