from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from local_harness.app import run_app
from local_harness.benchmark import run_benchmark
from local_harness.config import load_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local-only Ollama harness")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    parser.add_argument("--model", type=str, default=None, help="Override configured model")
    parser.add_argument("--host", type=str, default=None, help="Override Ollama host")
    parser.add_argument("--num-ctx", type=int, default=None, help="Override Ollama num_ctx")
    parser.add_argument(
        "--allow-shell",
        action="store_true",
        help="Enable run_shell tool for this run",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Run non-interactive latency benchmark with this prompt",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    if args.model:
        config = replace(config, model=args.model)
    if args.host:
        config = replace(config, ollama_host=args.host)
    if args.num_ctx is not None and args.num_ctx > 0:
        config = replace(config, num_ctx=args.num_ctx)
    if args.allow_shell:
        config = replace(config, allow_shell=True)

    if args.benchmark:
        first_token, total, chars = run_benchmark(config, args.benchmark)
        first_token_text = "n/a" if first_token is None else f"{first_token:.2f}s"
        print(f"model={config.model}")
        print(f"host={config.ollama_host}")
        print(f"first_token={first_token_text}")
        print(f"total_time={total:.2f}s")
        print(f"chars={chars}")
        return

    run_app(config)


if __name__ == "__main__":
    main()

