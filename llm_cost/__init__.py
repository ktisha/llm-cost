"""
llm-cost — lightweight LLM cost tracking for Python.

Quick start:
    from llm_cost import track_cost

    @track_cost
    def ask(prompt):
        return openai.chat.completions.create(model="gpt-4o-mini", messages=[...])

    # or with options
    @track_cost(label="rag-pipeline", verbose=True)
    def ask(prompt): ...

    # context manager
    from llm_cost import TrackCostContext
    with TrackCostContext("experiment") as g:
        resp = client.chat.completions.create(...)
        g.track(resp)
"""

from .middleware import track_cost, TrackCostContext
from .pricing import get_cost, list_models
from .storage import get_summary, get_total, clear_all

__version__ = "0.1.0"
__all__ = [
    "track_cost",
    "TrackCostContext",
    "get_cost",
    "list_models",
    "get_summary",
    "get_total",
    "clear_all",
]
