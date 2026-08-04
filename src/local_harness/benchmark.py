from __future__ import annotations

from time import perf_counter

from local_harness.config import HarnessConfig
from local_harness.llm import OllamaEngine


def run_benchmark(config: HarnessConfig, prompt: str) -> tuple[float | None, float, int]:
    engine = OllamaEngine(
        host=config.ollama_host,
        model=config.model,
        keep_alive=config.keep_alive,
        num_ctx=config.num_ctx,
    )
    started = perf_counter()
    first_token_latency: float | None = None
    total_chars = 0

    messages = [{"role": "user", "content": prompt}]
    for chunk in engine.stream(messages, "You are a concise assistant."):
        if first_token_latency is None:
            first_token_latency = perf_counter() - started
        total_chars += len(chunk)

    total_latency = perf_counter() - started
    return first_token_latency, total_latency, total_chars

