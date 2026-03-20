# llm-cost

Python package for tracking LLM API costs per function. Zero runtime dependencies.

```
pip install llm-cost
```

## How it works

Wraps OpenAI/Anthropic SDK calls via monkey-patching. Each `@track_cost`-decorated function captures all LLM calls made inside it and writes token usage + cost to a local SQLite database (`~/.llm_cost/usage.db`).

## Usage

```python
from llm_cost import track_cost
import openai

client = openai.OpenAI()

@track_cost
def ask(prompt: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content

ask("What is the capital of France?")
# [llm-cost] ask: $0.0001 (312 tokens, gpt-4o-mini, 423ms)
```

```bash
llm-cost status

Label                               Model                          Calls     Tokens         Cost
-------------------------------------------------------------------------------------------------
bot.handle_message                  gpt-4o-mini                     912      4.2M       $0.8820
rag.retrieve_and_answer             claude-3-5-sonnet-20241022       45      890.0k      $3.2400
experiments.test_new_prompt         gpt-4o                            8       32.0k      $0.3840
-------------------------------------------------------------------------------------------------
TOTAL                                                               965      5.1M        $4.5060
```

## Decorator options

```python
@track_cost(label="rag-pipeline", verbose=True, budget=0.10)
def rag_query(question): ...
```

| Option | Default | Description |
|---|---|---|
| `label` | `module.qualname` | Key in the status table |
| `verbose` | `False` | Print cost after each call |
| `budget` | `None` | Warn if a single call exceeds this USD amount |

## Context manager

For cases where you want to group multiple calls without decorating a function:

```python
from llm_cost import TrackCostContext

with TrackCostContext("batch-experiment", verbose=True) as g:
    for item in dataset:
        resp = client.chat.completions.create(...)
        g.track(resp)
# [llm-cost] batch-experiment: $1.2340 total (50 calls)
```

## Streaming

Works with both sync and async streaming — no extra setup needed:

```python
@track_cost
def stream_answer(prompt: str):
    for chunk in client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    ):
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
```

## Custom prices

Create `~/.llm_cost/prices.json` to add models or override built-in prices:

```json
{
  "my-fine-tuned-model": { "input": 3.00, "output": 6.00 },
  "gpt-4o-mini": { "input": 0.10, "output": 0.50 }
}
```

Units are USD per 1M tokens. Run `llm-cost models` to see all built-in prices.

## Supported models

OpenAI: `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `gpt-3.5-turbo`, `o1`, `o1-mini`, `o3-mini`
Anthropic: `claude-3-5-sonnet`, `claude-3-5-haiku`, `claude-3-opus`, `claude-3-haiku`
Google: `gemini-1.5-pro`, `gemini-1.5-flash`, `gemini-2.0-flash`

Unknown models record 0 cost — no error.

## CLI

```bash
llm-cost status                  # breakdown by label + model
llm-cost status --today          # today only
llm-cost status --since 2025-06-01
llm-cost models                  # list models and prices
llm-cost prices                  # show custom prices config
llm-cost prices --edit           # open config in $EDITOR
llm-cost clear                   # wipe DB (asks for confirmation)
llm-cost clear -y
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `LLM_COST_DB` | `~/.llm_cost/usage.db` | SQLite database path |
| `LLM_COST_VERBOSE` | `0` | Set to `1` for inline cost output globally |
| `LLM_COST_PRICES` | `~/.llm_cost/prices.json` | Custom prices config path |

## Requirements

Python 3.10+. No runtime dependencies.

## License

MIT
