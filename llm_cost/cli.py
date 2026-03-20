"""
CLI entry point: llm-cost

Commands:
    llm-cost status          — show cost breakdown
    llm-cost status --today  — only today's calls
    llm-cost clear           — wipe local DB
    llm-cost models          — list supported models with prices
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone


def _fmt_cost(cost: float) -> str:
    if cost < 0.01:
        return f"${cost:.6f}"
    return f"${cost:.4f}"


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def cmd_status(args: argparse.Namespace) -> None:
    from .storage import get_summary, get_total

    since = None
    if args.today:
        since = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00")
    elif args.since:
        since = args.since

    rows = get_summary(since=since)
    total = get_total(since=since)

    if not rows:
        print("No calls recorded yet.")
        print("Tip: decorate your LLM calls with @track_cost and they will appear here.")
        return

    # Header
    period = f" (since {since})" if since else " (all time)"
    print(f"\nllm-cost usage{period}\n")
    print(f"{'Label':<35} {'Model':<30} {'Calls':>6} {'Tokens':>10} {'Cost':>12}")
    print("-" * 97)

    for row in rows:
        total_tok = (row["input_tok"] or 0) + (row["output_tok"] or 0)
        print(
            f"{row['label']:<35} {row['model']:<30} "
            f"{row['calls']:>6} {_fmt_tokens(total_tok):>10} {_fmt_cost(row['cost_usd']):>12}"
        )

    print("-" * 97)
    grand_total_tok = (total["input_tok"] or 0) + (total["output_tok"] or 0)
    print(
        f"{'TOTAL':<35} {'':<30} "
        f"{total['calls']:>6} {_fmt_tokens(grand_total_tok):>10} {_fmt_cost(total['cost_usd'] or 0):>12}"
    )
    print()


def cmd_clear(args: argparse.Namespace) -> None:
    from .storage import clear_all

    if not args.yes:
        confirm = input("Clear all recorded usage data? [y/N] ").strip().lower()
        if confirm != "y":
            print("Aborted.")
            return
    clear_all()
    print("Usage data cleared.")


def cmd_models(args: argparse.Namespace) -> None:
    from .pricing import _get_pricing, _BUILTIN_PRICING

    pricing = _get_pricing()
    print(f"\n{'Model':<45} {'Input $/1M':>12} {'Output $/1M':>12} {'Source':>8}")
    print("-" * 81)
    for model, prices in sorted(pricing.items()):
        source = "builtin" if model in _BUILTIN_PRICING else "custom"
        print(
            f"{model:<45} {prices['input']:>11.3f} {prices['output']:>11.3f} {source:>8}"
        )
    print()


def cmd_prices(args: argparse.Namespace) -> None:
    from .pricing import get_prices_file, _load_user_prices

    path = get_prices_file()

    if args.edit:
        import subprocess
        import platform

        # Create file with example content if it doesn't exist
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            import json
            path.write_text(
                json.dumps(
                    {"my-custom-model": {"input": 1.00, "output": 3.00}},
                    indent=2,
                )
            )

        if platform.system() == "Windows":
            # On Windows use 'start' to open with the default associated app
            subprocess.run(["start", "", str(path)], shell=True)
        else:
            editor = (
                args.editor
                or os.environ.get("VISUAL")
                or os.environ.get("EDITOR")
                or "nano"
            )
            subprocess.run([editor, str(path)])
        return

    user = _load_user_prices()
    print(f"\nPrices config: {path}")

    if not user:
        if path.exists():
            print("File exists but contains no valid entries.")
        else:
            print("No custom prices file found (using built-in defaults).")
        print(f"\nTo add custom prices, run: llm-cost prices --edit")
        print("Format: {\"model-name\": {\"input\": 1.00, \"output\": 3.00}}")
        return

    print(f"\n{'Model':<45} {'Input $/1M':>12} {'Output $/1M':>12}")
    print("-" * 71)
    for model, prices in sorted(user.items()):
        print(f"{model:<45} {prices['input']:>11.3f} {prices['output']:>11.3f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm-cost",
        description="Track and report LLM API usage costs.",
    )
    sub = parser.add_subparsers(dest="command")

    # status
    status_p = sub.add_parser("status", help="Show cost breakdown")
    status_p.add_argument("--today", action="store_true", help="Only show today's calls")
    status_p.add_argument("--since", metavar="ISO_DATE", help="Filter from date (e.g. 2025-01-01)")
    status_p.set_defaults(func=cmd_status)

    # clear
    clear_p = sub.add_parser("clear", help="Wipe all recorded data")
    clear_p.add_argument("-y", "--yes", action="store_true", help="Skip confirmation")
    clear_p.set_defaults(func=cmd_clear)

    # models
    models_p = sub.add_parser("models", help="List all models and effective prices")
    models_p.set_defaults(func=cmd_models)

    # prices
    prices_p = sub.add_parser("prices", help="Show or edit custom prices config")
    prices_p.add_argument(
        "--edit", action="store_true", help="Open prices.json in $EDITOR"
    )
    prices_p.add_argument(
        "--editor", metavar="CMD", help="Editor to use (overrides $EDITOR)"
    )
    prices_p.set_defaults(func=cmd_prices)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
