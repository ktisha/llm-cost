"""
Core interception logic for llm-cost.

Supports:
  - OpenAI SDK (openai>=1.0)
  - Anthropic SDK (anthropic>=0.20)
  - Raw dict responses with 'usage' key (generic)

How @track_cost works:
  The decorator patches openai / anthropic SDK methods for the duration of
  the wrapped function call, so it captures usage regardless of what the
  function returns. This means the user's function can return a string,
  a parsed object, or anything else — llm-cost still sees the raw response.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from typing import Any, Callable

from .pricing import get_cost
from .storage import record_call


# ---------------------------------------------------------------------------
# Token extraction helpers
# ---------------------------------------------------------------------------

def _extract_openai(response: Any) -> tuple[str, int, int]:
    model = getattr(response, "model", "unknown")
    usage = getattr(response, "usage", None)
    if usage is None:
        return model, 0, 0
    input_tok = getattr(usage, "prompt_tokens", 0) or 0
    output_tok = getattr(usage, "completion_tokens", 0) or 0
    return model, input_tok, output_tok


def _extract_anthropic(response: Any) -> tuple[str, int, int]:
    model = getattr(response, "model", "unknown")
    usage = getattr(response, "usage", None)
    if usage is None:
        return model, 0, 0
    input_tok = getattr(usage, "input_tokens", 0) or 0
    output_tok = getattr(usage, "output_tokens", 0) or 0
    return model, input_tok, output_tok


def _extract_dict(response: dict) -> tuple[str, int, int]:
    model = response.get("model", "unknown")
    usage = response.get("usage", {})
    input_tok = usage.get("prompt_tokens", usage.get("input_tokens", 0))
    output_tok = usage.get("completion_tokens", usage.get("output_tokens", 0))
    return model, input_tok, output_tok


def _detect_provider(response: Any) -> str:
    module = type(response).__module__ or ""
    if "anthropic" in module:
        return "anthropic"
    if "openai" in module:
        return "openai"
    if "google" in module or "gemini" in module:
        return "gemini"
    return "unknown"


def _is_llm_response(obj: Any) -> bool:
    """Return True if obj looks like an OpenAI or Anthropic API response."""
    provider = _detect_provider(obj)
    if provider in ("openai", "anthropic", "gemini"):
        return True
    # Generic dict with usage key
    if isinstance(obj, dict) and "usage" in obj and "model" in obj:
        return True
    return False


def _extract_tokens(response: Any) -> tuple[str, int, int]:
    if isinstance(response, dict):
        return _extract_dict(response)
    provider = _detect_provider(response)
    if provider == "anthropic":
        return _extract_anthropic(response)
    return _extract_openai(response)


# ---------------------------------------------------------------------------
# SDK patching — intercept LLM calls made inside a guarded function
# ---------------------------------------------------------------------------

_patch_lock = threading.Lock()
_active_collectors: threading.local = threading.local()


def _get_collectors() -> list:
    if not hasattr(_active_collectors, "stack"):
        _active_collectors.stack = []
    return _active_collectors.stack


def _notify_collectors(response: Any) -> None:
    """Called every time a patched SDK method returns a response."""
    for collector in _get_collectors():
        collector(response)


def _is_stream(obj: Any) -> bool:
    """Return True if obj is a streaming iterator from OpenAI or Anthropic SDK."""
    module = type(obj).__module__ or ""
    return ("openai" in module or "anthropic" in module) and hasattr(obj, "__iter__")


def _is_async_stream(obj: Any) -> bool:
    module = type(obj).__module__ or ""
    return ("openai" in module or "anthropic" in module) and hasattr(obj, "__aiter__")


class _StreamUsageAccumulator:
    """
    Accumulates token usage across streaming chunks.

    OpenAI: the final chunk carries full usage (prompt + completion tokens)
            when stream_options={"include_usage": True} is set.

    Anthropic: RawMessageStartEvent.message has input_tokens + model;
               RawMessageDeltaEvent.usage has output_tokens.
               We accumulate both and notify at stream end.
    """

    def __init__(self) -> None:
        self.model: str = "unknown"
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self._notified = False

    def feed(self, chunk: Any) -> None:
        module = type(chunk).__module__ or ""

        if "openai" in module:
            # Final chunk with usage (requires stream_options include_usage)
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                self.model = getattr(chunk, "model", self.model) or self.model
                self.input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                self.output_tokens = getattr(usage, "completion_tokens", 0) or 0

        elif "anthropic" in module:
            event_type = getattr(chunk, "type", None)
            if event_type == "message_start":
                msg = getattr(chunk, "message", None)
                if msg is not None:
                    self.model = getattr(msg, "model", self.model) or self.model
                    usage = getattr(msg, "usage", None)
                    if usage is not None:
                        self.input_tokens = getattr(usage, "input_tokens", 0) or 0
            elif event_type == "message_delta":
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    self.output_tokens = getattr(usage, "output_tokens", 0) or 0

    def notify_if_ready(self) -> None:
        """Notify collectors if we have enough data and haven't already notified."""
        if self._notified:
            return
        if self.input_tokens > 0 or self.output_tokens > 0:
            self._notify()

    def _notify(self) -> None:
        if self._notified or not _get_collectors():
            return
        # Build a minimal dict-like object collectors can extract from
        _notify_collectors({
            "model": self.model,
            "usage": {
                "prompt_tokens": self.input_tokens,
                "completion_tokens": self.output_tokens,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            },
        })
        self._notified = True


def _wrap_stream(stream: Any) -> Any:
    """Wrap a sync stream: pass chunks through unchanged, notify collectors at stream end."""
    acc = _StreamUsageAccumulator()
    try:
        for chunk in stream:
            acc.feed(chunk)
            yield chunk
    finally:
        acc.notify_if_ready()


async def _wrap_async_stream(stream: Any) -> Any:
    """Wrap an async stream: pass chunks through unchanged, notify collectors at stream end."""
    acc = _StreamUsageAccumulator()
    try:
        async for chunk in stream:
            acc.feed(chunk)
            yield chunk
    finally:
        acc.notify_if_ready()


def _make_patch(original: Callable) -> Callable:
    @functools.wraps(original)
    def patched(*args, **kwargs):
        # Auto-inject stream_options to get usage in the final chunk
        if kwargs.get("stream") is True:
            kwargs.setdefault("stream_options", {})
            kwargs["stream_options"].setdefault("include_usage", True)

        result = original(*args, **kwargs)

        if _is_llm_response(result):
            _notify_collectors(result)
        elif _is_stream(result) and not _is_async_stream(result):
            return _wrap_stream(result)
        return result
    return patched


def _make_async_patch(original: Callable) -> Callable:
    @functools.wraps(original)
    async def patched(*args, **kwargs):
        if kwargs.get("stream") is True:
            kwargs.setdefault("stream_options", {})
            kwargs["stream_options"].setdefault("include_usage", True)

        result = await original(*args, **kwargs)

        if _is_llm_response(result):
            _notify_collectors(result)
        elif _is_async_stream(result):
            return _wrap_async_stream(result)
        return result
    return patched


# Methods we patch: (module_path, attribute_path, is_async)
_PATCH_TARGETS = [
    # OpenAI sync
    ("openai.resources.chat.completions", "Completions.create",      False),
    ("openai.resources.completions",      "Completions.create",      False),
    ("openai.resources.embeddings",       "Embeddings.create",       False),
    # OpenAI async
    ("openai.resources.chat.completions", "AsyncCompletions.create", True),
    ("openai.resources.completions",      "AsyncCompletions.create", True),
    ("openai.resources.embeddings",       "AsyncEmbeddings.create",  True),
    # Anthropic sync
    ("anthropic.resources.messages",      "Messages.create",         False),
    # Anthropic async
    ("anthropic.resources.messages",      "AsyncMessages.create",    True),
]

_originals: dict[str, Callable] = {}


def _patch_sdks() -> None:
    """Monkey-patch known SDK methods once, globally."""
    import importlib
    import warnings

    patched_count = 0

    for module_path, attr_path, is_async in _PATCH_TARGETS:
        try:
            mod = importlib.import_module(module_path)
        except ImportError:
            continue

        parts = attr_path.split(".")
        obj = mod
        for part in parts[:-1]:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is None:
            continue

        method_name = parts[-1]
        original = getattr(obj, method_name, None)
        if original is None or getattr(original, "_llm_cost_patched", False):
            continue

        key = f"{module_path}.{attr_path}"
        _originals[key] = original
        patched = _make_async_patch(original) if is_async else _make_patch(original)
        patched._llm_cost_patched = True  # type: ignore[attr-defined]
        setattr(obj, method_name, patched)
        patched_count += 1

    if patched_count == 0:
        warnings.warn(
            "[llm-cost] No supported SDK methods found to patch. "
            "Make sure openai or anthropic is installed. "
            "Cost tracking will not work.",
            stacklevel=4,
        )


# Patch lazily on first use
_sdk_patched = False


def _ensure_patched() -> None:
    global _sdk_patched
    if not _sdk_patched:
        with _patch_lock:
            if not _sdk_patched:
                _patch_sdks()
                _sdk_patched = True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _make_label(fn: Callable, label: str | None) -> str:
    if label:
        return label
    module = getattr(fn, "__module__", "") or ""
    qualname = getattr(fn, "__qualname__", fn.__name__)
    if module and module != "__main__":
        short_module = module.split(".")[-1]
        return f"{short_module}.{qualname}"
    return qualname


def track_cost(
    fn: Callable | None = None,
    *,
    label: str | None = None,
    api_key: str | None = None,
    verbose: bool | None = None,
    budget: float | None = None,
):
    """
    Decorator that tracks LLM call cost.

    Works regardless of what the decorated function returns — llm-cost
    intercepts the SDK response before the function processes it.

    Usage:
        @track_cost
        def ask(prompt):
            response = client.chat.completions.create(...)
            return response.choices[0].message.content  # returning str is fine

        @track_cost(label="rag", verbose=True)
        def ask(prompt): ...
    """
    _verbose = verbose if verbose is not None else os.environ.get("LLM_COST_VERBOSE", "0") != "0"
    _api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")

    def decorator(func: Callable) -> Callable:
        _label = _make_label(func, label)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _ensure_patched()

            captured: list[Any] = []

            def collector(response: Any) -> None:
                captured.append(response)

            collectors = _get_collectors()
            collectors.append(collector)
            t0 = time.monotonic()
            try:
                result = func(*args, **kwargs)
            finally:
                latency_ms = int((time.monotonic() - t0) * 1000)
                collectors.remove(collector)

            # Aggregate all captured SDK responses (one function may call LLM multiple times)
            if captured:
                for response in captured:
                    model, input_tok, output_tok = _extract_tokens(response)
                    cost = get_cost(model, input_tok, output_tok)
                    provider = _detect_provider(response)
                    record_call(
                        label=_label,
                        model=model,
                        input_tokens=input_tok,
                        output_tokens=output_tok,
                        cost_usd=cost,
                        api_key=_api_key,
                        provider=provider,
                        latency_ms=latency_ms,
                    )
                    if _verbose:
                        total_tok = input_tok + output_tok
                        cost_str = f"${cost:.6f}" if cost < 0.01 else f"${cost:.4f}"
                        print(
                            f"[llm-cost] {_label}: {cost_str} "
                            f"({total_tok:,} tokens, {model}, {latency_ms}ms)"
                        )
                    if budget is not None and cost > budget:
                        import warnings
                        warnings.warn(
                            f"[llm-cost] BUDGET EXCEEDED: {_label} cost ${cost:.4f} > limit ${budget:.4f}",
                            stacklevel=2,
                        )
            else:
                # Fallback: function returned the response directly (old pattern)
                if _is_llm_response(result):
                    model, input_tok, output_tok = _extract_tokens(result)
                    cost = get_cost(model, input_tok, output_tok)
                    provider = _detect_provider(result)
                    record_call(
                        label=_label,
                        model=model,
                        input_tokens=input_tok,
                        output_tokens=output_tok,
                        cost_usd=cost,
                        api_key=_api_key,
                        provider=provider,
                        latency_ms=latency_ms,
                    )
                    if _verbose:
                        total_tok = input_tok + output_tok
                        cost_str = f"${cost:.6f}" if cost < 0.01 else f"${cost:.4f}"
                        print(
                            f"[llm-cost] {_label}: {cost_str} "
                            f"({total_tok:,} tokens, {model}, {latency_ms}ms)"
                        )

            return result

        return wrapper

    if fn is not None:
        return decorator(fn)

    return decorator


class TrackCostContext:
    """
    Context manager for tracking a block of LLM calls under a single label.

    with TrackCostContext("experiment") as g:
        response = client.chat.completions.create(...)
        g.track(response)
    """

    def __init__(self, label: str, verbose: bool = False):
        self.label = label
        self.verbose = verbose
        self.total_cost = 0.0
        self.calls: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.verbose and self.calls:
            print(f"[llm-cost] {self.label}: ${self.total_cost:.4f} total ({len(self.calls)} calls)")

    def track(self, response: Any) -> Any:
        model, input_tok, output_tok = _extract_tokens(response)
        cost = get_cost(model, input_tok, output_tok)
        provider = _detect_provider(response)
        record_call(
            label=self.label,
            model=model,
            input_tokens=input_tok,
            output_tokens=output_tok,
            cost_usd=cost,
            provider=provider,
        )
        self.total_cost += cost
        self.calls.append({"model": model, "cost": cost})
        return response
