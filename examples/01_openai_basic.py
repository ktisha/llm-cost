"""
Example 01: Basic OpenAI usage with @track_cost decorator.

Run:
    export OPENAI_API_KEY=sk-...
    python examples/01_openai_basic.py
"""

import openai
from llm_cost import track_cost

client = openai.OpenAI()


# Minimal: label is auto-derived from function name → "01_openai_basic.ask"
@track_cost(verbose=True)
def ask(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# With explicit label and per-call budget alert
@track_cost(label="summarizer", verbose=True, budget=0.05)
def summarize(text: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "Summarize the following text in 2 sentences."},
            {"role": "user", "content": text},
        ],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    answer = ask("What is the capital of France?")
    print(f"\nAnswer: {answer}\n")

    summary = summarize(
        "Large language models (LLMs) are neural networks trained on vast amounts of text data. "
        "They can generate coherent text, answer questions, write code, and perform many other "
        "language tasks. Popular examples include GPT-4, Claude, and Gemini."
    )
    print(f"Summary: {summary}\n")

    # Show accumulated costs
    from llm_cost import get_summary, get_total
    print("\n--- Session costs ---")
    for row in get_summary():
        total_tok = row["input_tok"] + row["output_tok"]
        print(f"  {row['label']}: ${row['cost_usd']:.6f} ({total_tok} tokens, {row['calls']} calls)")
    total = get_total()
    print(f"  TOTAL: ${total['cost_usd']:.6f}")
