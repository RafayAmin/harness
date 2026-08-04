from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
from json import JSONDecodeError
import re
from time import perf_counter, sleep

from ollama import Client

from local_harness.events import TextDelta, ThinkingDelta


TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class StreamTagParser:
    def __init__(self) -> None:
        self._buffer = ""
        self._in_thinking = False

    def feed(self, chunk: str) -> list[ThinkingDelta | TextDelta]:
        self._buffer += chunk
        events: list[ThinkingDelta | TextDelta] = []
        while self._buffer:
            if self._in_thinking:
                end_tag = "</think>"
                end_at = self._buffer.find(end_tag)
                if end_at == -1:
                    keep = len(end_tag) - 1
                    if len(self._buffer) <= keep:
                        break
                    events.append(ThinkingDelta(content=self._buffer[:-keep]))
                    self._buffer = self._buffer[-keep:]
                    break
                if end_at > 0:
                    events.append(ThinkingDelta(content=self._buffer[:end_at]))
                self._buffer = self._buffer[end_at + len(end_tag) :]
                self._in_thinking = False
                continue

            start_tag = "<think>"
            start_at = self._buffer.find(start_tag)
            if start_at == -1:
                keep = len(start_tag) - 1
                if len(self._buffer) <= keep:
                    break
                events.append(TextDelta(content=self._buffer[:-keep]))
                self._buffer = self._buffer[-keep:]
                break
            if start_at > 0:
                events.append(TextDelta(content=self._buffer[:start_at]))
            self._buffer = self._buffer[start_at + len(start_tag) :]
            self._in_thinking = True
        return events

    def flush(self) -> list[ThinkingDelta | TextDelta]:
        if not self._buffer:
            return []
        if self._in_thinking:
            event = ThinkingDelta(content=self._buffer)
        else:
            event = TextDelta(content=self._buffer)
        self._buffer = ""
        return [event]


@dataclass(slots=True)
class ParsedToolCall:
    name: str
    args: dict[str, object]


class OllamaEngine:
    def __init__(self, host: str, model: str, keep_alive: str, num_ctx: int) -> None:
        self._client = Client(host=host)
        self._model = model
        self._keep_alive = keep_alive
        self._num_ctx = num_ctx

    def _wait_for_ollama(self, timeout_seconds: float = 60.0) -> None:
        deadline = perf_counter() + timeout_seconds
        while True:
            try:
                self._client.list()
                return
            except ConnectionError as error:
                if perf_counter() >= deadline:
                    raise ConnectionError(
                        "Failed to connect to Ollama after waiting for it to become available."
                    ) from error
                sleep(1.0)

    def _chat(
        self,
        *,
        messages: list[dict[str, str]],
        stream: bool,
        options: dict[str, int],
        think: bool | str | None = None,
    ) -> object:
        last_error: ConnectionError | None = None
        for attempt in range(3):
            self._wait_for_ollama()
            try:
                return self._client.chat(
                    model=self._model,
                    messages=messages,
                    stream=stream,
                    keep_alive=self._keep_alive,
                    options=options,
                    think=think,
                )
            except ConnectionError as error:
                last_error = error
                if attempt == 2:
                    raise
                sleep(1.0 * (attempt + 1))
        if last_error is not None:
            raise last_error

    def warmup(self, system_prompt: str) -> None:
        """Load model into VRAM and seed the KV prefix cache with the system prompt.

        Using the chat API here is intentional: real turns also use chat, so both
        calls share the same prompt serialization format (Qwen3 chat template).
        llama.cpp can then reuse the cached KV states for the system-prompt tokens
        on every subsequent turn — only new user tokens need prefilling.
        """
        self._chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ""},
            ],
            stream=False,
            options={"num_ctx": self._num_ctx, "num_predict": 1},
        )

    def generate_single(self, messages: list[dict[str, str]], system_prompt: str) -> str:
        """Non-streaming single response used for summary generation."""
        payload = [{"role": "system", "content": system_prompt}, *messages]
        system_token_estimate = len(system_prompt) // 4
        response = self._chat(
            messages=payload,
            stream=False,
            options={"num_ctx": self._num_ctx, "num_keep": system_token_estimate},
        )
        if isinstance(response, dict):
            message = response.get("message", {})
            if isinstance(message, dict):
                return str(message.get("content", ""))
            return ""
        message = getattr(response, "message", None)
        return str(getattr(message, "content", "") or "")

    def stream(self, messages: list[dict[str, str]], system_prompt: str) -> Iterator[str]:
        payload = [{"role": "system", "content": system_prompt}, *messages]
        # num_keep pins the system prompt tokens so llama.cpp never evicts them
        # from the KV cache, even as conversation history grows.
        system_token_estimate = len(system_prompt) // 4
        stream = self._chat(
            messages=payload,
            stream=True,
            options={"num_ctx": self._num_ctx, "num_keep": system_token_estimate},
            think=True,
        )
        for chunk in stream:
            if isinstance(chunk, dict):
                message = chunk.get("message")
                if isinstance(message, dict):
                    thinking = message.get("thinking")
                    if isinstance(thinking, str) and thinking:
                        yield f"<think>{thinking}</think>"
                    content = message.get("content", "")
                    if isinstance(content, str) and content:
                        yield content
                continue

            message = getattr(chunk, "message", None)
            thinking = getattr(message, "thinking", "")
            if isinstance(thinking, str) and thinking:
                yield f"<think>{thinking}</think>"
            content = getattr(message, "content", "")
            if isinstance(content, str) and content:
                yield content


def extract_tool_call(text: str) -> ParsedToolCall | None:
    match = TOOL_CALL_PATTERN.search(text)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except JSONDecodeError:
        return None
    name = payload.get("name")
    args = payload.get("args", {})
    if not isinstance(name, str):
        return None
    if not isinstance(args, dict):
        return None
    return ParsedToolCall(name=name, args=args)

