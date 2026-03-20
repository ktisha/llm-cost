"""
Example 03: RAG pipeline — tracking cost across multiple steps.

Demonstrates:
- TrackCostContext for grouping related calls under one label
- Comparing cost of different pipeline stages
- Budget guard to catch runaway experiments

Run:
    export OPENAI_API_KEY=sk-...
    python examples/03_rag_pipeline.py
"""

import openai
from llm_cost import track_cost, TrackCostContext, get_summary, get_total, clear_all

client = openai.OpenAI()

# ── Step 1: Embed query (cheap, high volume) ─────────────────────────────────

@track_cost(label="rag.embed", verbose=True)
def embed(text: str) -> list[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return response.data[0].embedding


# ── Step 2: Generate answer given retrieved context ──────────────────────────

@track_cost(label="rag.generate", verbose=True)
def generate_answer(question: str, context: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Answer the question using only the provided context. Be concise.",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content


# ── Step 3: Run an experiment — track all calls as one group ─────────────────

def run_experiment(questions: list[str], context: str) -> None:
    """Run a batch of questions and track total cost as a single experiment."""
    with TrackCostContext("experiment.batch", verbose=True) as g:
        for question in questions:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": f"Context: {context}\n\nQ: {question}"},
                ],
            )
            g.track(response)
            print(f"  Q: {question}")
            print(f"  A: {response.choices[0].message.content}\n")

    print(f"Experiment total: ${g.total_cost:.6f} for {len(g.calls)} calls\n")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    clear_all()  # fresh start for this demo

    CONTEXT = (
        "llm-cost is a lightweight Python package for tracking LLM API costs. "
        "It works with OpenAI, Anthropic, and Gemini. "
        "Install with: pip install llm-cost. "
        "Use the @track_cost decorator on any function that calls an LLM."
    )

    # Individual tracked calls
    print("=== Individual calls ===\n")
    vec = embed("How do I install llm-cost?")
    print(f"Embedding dim: {len(vec)}\n")

    answer = generate_answer("How do I install llm-cost?", CONTEXT)
    print(f"Answer: {answer}\n")

    # Batch experiment
    print("=== Batch experiment ===\n")
    questions = [
        "What providers does llm-cost support?",
        "How do I track costs for a function?",
        "Where is usage data stored?",
    ]
    run_experiment(questions, CONTEXT)

    # Cost breakdown
    print("=== Cost breakdown ===\n")
    for row in get_summary():
        total_tok = row["input_tok"] + row["output_tok"]
        print(
            f"  {row['label']:<30} "
            f"${row['cost_usd']:.6f}  "
            f"({total_tok:,} tokens, {row['calls']} call{'s' if row['calls'] > 1 else ''})"
        )
    total = get_total()
    print(f"\n  {'TOTAL':<30} ${total['cost_usd']:.6f}  ({total['calls']} calls)")
