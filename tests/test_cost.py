"""
Tests for llm-cost core functionality.
Run with: pytest
"""

import os
import tempfile
import pytest

# Point the DB to a temp file so tests don't pollute user's data
@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setenv("LLM_COST_DB", str(db))
    # Reset the thread-local connection so each test gets a fresh DB
    import llm_cost.storage as storage
    storage._local.conn = None
    yield
    storage._local.conn = None


# ---------------------------------------------------------------------------
# pricing — user config
# ---------------------------------------------------------------------------

class TestUserPrices:
    def test_user_override_takes_precedence(self, tmp_path, monkeypatch):
        import json
        import llm_cost.pricing as pricing_mod

        prices_file = tmp_path / "prices.json"
        prices_file.write_text(json.dumps({"gpt-4o-mini": {"input": 99.0, "output": 99.0}}))
        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", prices_file)

        from llm_cost.pricing import get_cost
        cost = get_cost("gpt-4o-mini", 1_000_000, 0)
        assert cost == 99.0

    def test_custom_model_added(self, tmp_path, monkeypatch):
        import json
        import llm_cost.pricing as pricing_mod

        prices_file = tmp_path / "prices.json"
        prices_file.write_text(json.dumps({"my-llm": {"input": 2.0, "output": 4.0}}))
        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", prices_file)

        from llm_cost.pricing import get_cost
        assert get_cost("my-llm", 1_000_000, 0) == 2.0

    def test_missing_file_uses_builtin(self, tmp_path, monkeypatch):
        import llm_cost.pricing as pricing_mod

        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", tmp_path / "nonexistent.json")

        from llm_cost.pricing import get_cost
        cost = get_cost("gpt-4o-mini", 1_000_000, 1_000_000)
        assert abs(cost - 0.75) < 1e-6

    def test_invalid_json_falls_back_silently(self, tmp_path, monkeypatch):
        import llm_cost.pricing as pricing_mod

        prices_file = tmp_path / "prices.json"
        prices_file.write_text("not valid json {{")
        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", prices_file)

        from llm_cost.pricing import get_cost
        # Should not raise, should fall back to builtin
        cost = get_cost("gpt-4o-mini", 1_000_000, 0)
        assert cost == 0.15

    def test_partial_entry_skipped(self, tmp_path, monkeypatch):
        import json
        import llm_cost.pricing as pricing_mod

        prices_file = tmp_path / "prices.json"
        prices_file.write_text(json.dumps({
            "bad-model": {"input": 1.0},          # missing output — skipped
            "good-model": {"input": 1.0, "output": 2.0},
        }))
        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", prices_file)

        from llm_cost.pricing import get_cost
        assert get_cost("good-model", 1_000_000, 0) == 1.0
        assert get_cost("bad-model", 1_000_000, 0) == 0.0  # not loaded


# ---------------------------------------------------------------------------
# pricing
# ---------------------------------------------------------------------------

class TestPricing:
    def test_known_model(self):
        from llm_cost.pricing import get_cost
        cost = get_cost("gpt-4o-mini", 1_000_000, 1_000_000)
        assert abs(cost - 0.75) < 1e-6  # 0.15 + 0.60

    def test_unknown_model_returns_zero(self):
        from llm_cost.pricing import get_cost
        assert get_cost("unknown-model-xyz", 100_000, 100_000) == 0.0

    def test_alias_resolved(self):
        from llm_cost.pricing import get_cost
        cost_alias = get_cost("gpt-4o-2024-11-20", 1_000_000, 0)
        cost_canonical = get_cost("gpt-4o", 1_000_000, 0)
        assert cost_alias == cost_canonical

    def test_zero_tokens(self):
        from llm_cost.pricing import get_cost
        assert get_cost("gpt-4o", 0, 0) == 0.0


# ---------------------------------------------------------------------------
# storage
# ---------------------------------------------------------------------------

class TestStorage:
    def test_record_and_summary(self):
        from llm_cost.storage import record_call, get_summary, get_total
        record_call("test_fn", "gpt-4o-mini", 1000, 500, 0.00045)
        rows = get_summary()
        assert len(rows) == 1
        assert rows[0]["label"] == "test_fn"
        assert rows[0]["input_tok"] == 1000

    def test_total_aggregation(self):
        from llm_cost.storage import record_call, get_total
        record_call("fn_a", "gpt-4o-mini", 1000, 500, 0.001)
        record_call("fn_b", "gpt-4o", 2000, 1000, 0.005)
        total = get_total()
        assert total["calls"] == 2
        assert abs(total["cost_usd"] - 0.006) < 1e-9

    def test_clear(self):
        from llm_cost.storage import record_call, clear_all, get_total
        record_call("fn", "gpt-4o-mini", 100, 50, 0.0001)
        clear_all()
        total = get_total()
        assert total["calls"] == 0

    def test_key_masking(self):
        from llm_cost.storage import _mask_key
        assert _mask_key("sk-abcdefgh1234") == "sk-a...1234"
        assert _mask_key(None) is None
        assert _mask_key("ab") == "***"


# ---------------------------------------------------------------------------
# cost decorator
# ---------------------------------------------------------------------------

class _FakeUsage:
    def __init__(self, prompt_tokens, completion_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeOpenAIResponse:
    """Simulates an openai.types.chat.ChatCompletion response."""
    __module__ = "openai.types.chat.chat_completion"

    def __init__(self, model, input_tok, output_tok):
        self.model = model
        self.usage = _FakeUsage(input_tok, output_tok)
        self.choices = []


def _fake_sdk_call(response: "_FakeOpenAIResponse") -> "_FakeOpenAIResponse":
    """Simulates what a patched SDK method does: notifies collectors then returns."""
    from llm_cost.middleware import _notify_collectors, _is_llm_response
    if _is_llm_response(response):
        _notify_collectors(response)
    return response


class TestCostDecorator:
    def test_decorator_records_call(self):
        from llm_cost import track_cost
        from llm_cost.storage import get_summary

        @track_cost
        def my_llm_call():
            return _fake_sdk_call(_FakeOpenAIResponse("gpt-4o-mini", 1000, 500))

        my_llm_call()
        rows = get_summary()
        assert len(rows) == 1
        assert rows[0]["model"] == "gpt-4o-mini"

    def test_decorator_with_label(self):
        from llm_cost import track_cost
        from llm_cost.storage import get_summary

        @track_cost(label="custom-label")
        def my_fn():
            return _fake_sdk_call(_FakeOpenAIResponse("gpt-4o", 500, 200))

        my_fn()
        rows = get_summary()
        assert rows[0]["label"] == "custom-label"

    def test_decorator_returns_original_response(self):
        from llm_cost import track_cost

        @track_cost
        def my_fn():
            return _fake_sdk_call(_FakeOpenAIResponse("gpt-4o-mini", 100, 50))

        result = my_fn()
        assert isinstance(result, _FakeOpenAIResponse)

    def test_verbose_output(self, capsys):
        from llm_cost import track_cost

        @track_cost(verbose=True)
        def my_fn():
            return _fake_sdk_call(_FakeOpenAIResponse("gpt-4o-mini", 1000, 500))

        my_fn()
        captured = capsys.readouterr()
        assert "llm-cost" in captured.out
        assert "gpt-4o-mini" in captured.out

    def test_budget_warning(self):
        from llm_cost import track_cost
        import warnings

        @track_cost(budget=0.000001)  # ridiculously low budget
        def my_fn():
            return _fake_sdk_call(_FakeOpenAIResponse("gpt-4o", 100_000, 50_000))

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            my_fn()
            assert any("BUDGET EXCEEDED" in str(warning.message) for warning in w)


# ---------------------------------------------------------------------------
# TrackCostContext
# ---------------------------------------------------------------------------

class TestTrackCostContext:
    def test_context_tracks_response(self):
        from llm_cost import TrackCostContext
        from llm_cost.storage import get_summary

        with TrackCostContext("ctx-test") as g:
            g.track(_FakeOpenAIResponse("gpt-4o-mini", 500, 200))

        rows = get_summary()
        assert rows[0]["label"] == "ctx-test"

    def test_context_accumulates_cost(self):
        from llm_cost import TrackCostContext

        with TrackCostContext("ctx-test") as g:
            g.track(_FakeOpenAIResponse("gpt-4o-mini", 1_000_000, 0))
            g.track(_FakeOpenAIResponse("gpt-4o-mini", 1_000_000, 0))

        assert abs(g.total_cost - 0.30) < 1e-6  # 2 × 0.15


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

class _FakeOpenAIChunk:
    """Simulates a ChatCompletionChunk with usage (final chunk from OpenAI stream)."""
    __module__ = "openai.types.chat.chat_completion_chunk"

    def __init__(self, model, prompt_tokens, completion_tokens):
        self.model = model
        self.usage = _FakeUsage(prompt_tokens, completion_tokens)
        self.choices = []


class _FakeAnthropicStartEvent:
    __module__ = "anthropic.types.raw_message_start_event"

    class _Msg:
        def __init__(self, model, input_tokens):
            self.model = model
            class _U:
                pass
            u = _U()
            u.input_tokens = input_tokens
            self.usage = u

    def __init__(self, model, input_tokens):
        self.type = "message_start"
        self.message = self._Msg(model, input_tokens)


class _FakeAnthropicDeltaEvent:
    __module__ = "anthropic.types.raw_message_delta_event"

    def __init__(self, output_tokens):
        self.type = "message_delta"
        class _U:
            pass
        u = _U()
        u.output_tokens = output_tokens
        self.usage = u


class TestStreaming:
    def test_openai_stream_accumulates_usage(self):
        from llm_cost.middleware import _StreamUsageAccumulator
        acc = _StreamUsageAccumulator()
        # Feed normal chunks (no usage)
        for _ in range(3):
            acc.feed(_FakeOpenAIChunk("gpt-4o-mini", 0, 0))
        # Feed final chunk with usage
        acc.feed(_FakeOpenAIChunk("gpt-4o-mini", 100, 50))
        assert acc.input_tokens == 100
        assert acc.output_tokens == 50
        assert acc.model == "gpt-4o-mini"

    def test_anthropic_stream_accumulates_usage(self):
        from llm_cost.middleware import _StreamUsageAccumulator
        acc = _StreamUsageAccumulator()
        acc.feed(_FakeAnthropicStartEvent("claude-3-5-haiku-20241022", 80))
        acc.feed(_FakeAnthropicDeltaEvent(40))
        assert acc.input_tokens == 80
        assert acc.output_tokens == 40
        assert acc.model == "claude-3-5-haiku-20241022"

    def test_cost_records_streaming_call(self):
        from llm_cost import track_cost
        from llm_cost.middleware import _notify_collectors, _get_collectors
        from llm_cost.storage import get_summary

        def fake_stream():
            # Simulate: 3 text chunks then final chunk with usage
            for _ in range(3):
                yield _FakeOpenAIChunk("gpt-4o-mini", 0, 0)
            yield _FakeOpenAIChunk("gpt-4o-mini", 100, 50)

        @track_cost
        def my_fn():
            from llm_cost.middleware import _wrap_stream
            return list(_wrap_stream(fake_stream()))

        my_fn()
        rows = get_summary()
        assert len(rows) == 1
        assert rows[0]["input_tok"] == 100
        assert rows[0]["output_tok"] == 50


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class TestCLI:
    def _run(self, args: list[str], input_text: str = "") -> tuple[int, str]:
        """Invoke CLI main() and capture stdout."""
        import io
        import sys
        from llm_cost.cli import main

        stdout_capture = io.StringIO()
        old_stdout = sys.stdout
        old_argv = sys.argv
        sys.stdout = stdout_capture
        sys.argv = ["llm-cost"] + args
        exit_code = 0
        try:
            main()
        except SystemExit as e:
            exit_code = e.code or 0
        finally:
            sys.stdout = old_stdout
            sys.argv = old_argv
        return exit_code, stdout_capture.getvalue()

    def test_status_empty(self):
        code, out = self._run(["status"])
        assert code == 0
        assert "No calls recorded" in out

    def test_status_with_data(self):
        from llm_cost.storage import record_call
        record_call("my.func", "gpt-4o-mini", 1000, 500, 0.00045)
        code, out = self._run(["status"])
        assert code == 0
        assert "my.func" in out
        assert "gpt-4o-mini" in out
        assert "TOTAL" in out

    def test_status_today_flag(self):
        from llm_cost.storage import record_call
        record_call("fn", "gpt-4o-mini", 100, 50, 0.0001)
        code, out = self._run(["status", "--today"])
        assert code == 0
        assert "fn" in out

    def test_models_lists_models(self):
        code, out = self._run(["models"])
        assert code == 0
        assert "gpt-4o" in out
        assert "claude" in out
        assert "Input" in out
        assert "builtin" in out

    def test_prices_no_config(self, tmp_path, monkeypatch):
        import llm_cost.pricing as pricing_mod
        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", tmp_path / "prices.json")
        code, out = self._run(["prices"])
        assert code == 0
        assert "No custom prices" in out

    def test_prices_with_config(self, tmp_path, monkeypatch):
        import json
        import llm_cost.pricing as pricing_mod
        p = tmp_path / "prices.json"
        p.write_text(json.dumps({"my-model": {"input": 1.0, "output": 2.0}}))
        monkeypatch.setattr(pricing_mod, "_PRICES_FILE", p)
        code, out = self._run(["prices"])
        assert code == 0
        assert "my-model" in out

    def test_clear_with_yes_flag(self):
        from llm_cost.storage import record_call, get_total
        record_call("fn", "gpt-4o-mini", 100, 50, 0.0001)
        assert get_total()["calls"] == 1
        code, out = self._run(["clear", "-y"])
        assert code == 0
        assert get_total()["calls"] == 0

    def test_no_command_shows_help(self):
        code, out = self._run([])
        assert code == 0
