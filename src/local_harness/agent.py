from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
import re
from threading import Event, Lock, Thread
from time import perf_counter, sleep

from local_harness.config import HarnessConfig
from local_harness.events import ContextSummary, Status, ToolCall, ToolResult, WarmupStatus
from local_harness.history import SessionHistory
from local_harness.instructions import load_instruction_bundle
from local_harness.llm import OllamaEngine, StreamTagParser, extract_tool_call
from local_harness.tools import ToolExecutor


EventEmitter = Callable[[object], None]
ApprovalHandler = Callable[[str, dict[str, object]], bool]

THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)

SYSTEM_PROMPT_HEADER = """You are a local coding harness agent.
Rules:
1) Keep responses concise unless asked for detail.
2) If a tool is needed, emit a single tool call in this exact format:
<tool_call>{"name":"read_file","args":{"path":"relative/or/absolute/path"}}</tool_call>
3) Available tools:
   - read_file(path: str, max_chars?: int)
   - write_file(path: str, content: str, mode?: "overwrite"|"append")
   - run_shell(command: str)
4) After receiving tool results, continue the task and answer directly.
"""

SUMMARY_REQUEST = (
    "SYSTEM: Context window is approaching its limit. "
    "Generate a concise session recap (max 600 words) covering: "
    "goals of this session, key decisions and reasoning, files changed or read, "
    "important findings, and what remains pending. "
    "Be precise — include file paths and key values where relevant. "
    "This recap will replace conversation history to free context space."
)


def _estimate_tokens(texts: list[str]) -> int:
    """Rough token estimate: 4 chars ≈ 1 token (good enough for threshold checks)."""
    return sum(len(t) for t in texts) // 4


class HarnessAgent:
    def __init__(self, config: HarnessConfig) -> None:
        self._config = config
        # Instructions and tools are loaded ONCE here at construction time.
        # Nothing is re-loaded per request.
        instruction_bundle = load_instruction_bundle(config.instruction_files)
        self._system_prompt = SYSTEM_PROMPT_HEADER
        if instruction_bundle:
            self._system_prompt = f"{SYSTEM_PROMPT_HEADER}\n\n{instruction_bundle}"
        self._system_tokens = _estimate_tokens([self._system_prompt])

        self._engine = OllamaEngine(
            host=config.ollama_host,
            model=config.model,
            keep_alive=config.keep_alive,
            num_ctx=config.num_ctx,
        )
        self._tools = ToolExecutor(config)
        self._history = SessionHistory(config.session_dir)
        self._messages: list[dict[str, str]] = []
        self._total_tokens: int = self._system_tokens
        self._summary_lock = Lock()
        self._summarizing = False

    # ── public properties ────────────────────────────────────────────────────

    @property
    def session_file(self) -> str:
        return str(self._history.session_file)

    @property
    def model(self) -> str:
        return self._config.model

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    # ── warmup (called once at session start in a background thread) ─────────

    def warmup(self, emit: EventEmitter) -> None:
        emit(WarmupStatus(state="warming_up", detail=f"Loading {self._config.model} into VRAM and seeding KV cache..."))
        try:
            self._engine.warmup(self._system_prompt)
            emit(WarmupStatus(state="ready", detail=f"{self._config.model} is ready"))
        except Exception as error:
            emit(WarmupStatus(state="failed", detail=str(error)))

    # ── model switch ─────────────────────────────────────────────────────────

    def set_model(self, model: str) -> None:
        self._config = replace(self._config, model=model)
        self._engine = OllamaEngine(
            host=self._config.ollama_host,
            model=self._config.model,
            keep_alive=self._config.keep_alive,
            num_ctx=self._config.num_ctx,
        )

    # ── context reset ─────────────────────────────────────────────────────────

    def reset_context(self) -> None:
        with self._summary_lock:
            self._messages.clear()
            self._total_tokens = self._system_tokens
            self._summarizing = False

    # ── main turn ─────────────────────────────────────────────────────────────

    def run_turn(
        self,
        user_prompt: str,
        emit: EventEmitter,
        approve: ApprovalHandler | None = None,
    ) -> None:
        self._append_message("user", user_prompt)
        self._history.append("user", user_prompt)
        emit(Status(content="Contacting local model..."))
        turn_started = perf_counter()
        first_token_seen = Event()
        stop_wait_status = Event()

        def wait_notifier() -> None:
            while not stop_wait_status.is_set():
                sleep(5)
                if stop_wait_status.is_set() or first_token_seen.is_set():
                    return
                elapsed = perf_counter() - turn_started
                emit(Status(content=f"Still waiting for first token... {elapsed:.0f}s"))

        notifier = Thread(target=wait_notifier, daemon=True)
        notifier.start()

        try:
            for _ in range(self._config.max_tool_rounds + 1):
                parser = StreamTagParser()
                full_chunks: list[str] = []
                first_chunk_at: float | None = None

                # Snapshot under lock so a concurrent recap swap doesn't affect
                # the in-flight request.
                with self._summary_lock:
                    messages_snapshot = list(self._messages)

                for chunk in self._engine.stream(messages_snapshot, self._system_prompt):
                    if first_chunk_at is None:
                        first_chunk_at = perf_counter()
                        first_token_seen.set()
                        emit(Status(content=f"First token in {first_chunk_at - turn_started:.2f}s"))
                    full_chunks.append(chunk)
                    for event in parser.feed(chunk):
                        emit(event)

                for event in parser.flush():
                    emit(event)

                assistant_text = "".join(full_chunks).strip()
                # Store thinking-stripped version to keep context lean
                assistant_for_context = THINK_BLOCK_PATTERN.sub("", assistant_text).strip()
                self._append_message("assistant", assistant_for_context)
                self._history.append("assistant", assistant_text)

                parsed = extract_tool_call(assistant_text)
                if parsed is None:
                    elapsed = perf_counter() - turn_started
                    emit(Status(content=f"Response complete in {elapsed:.2f}s  ctx≈{self._total_tokens // 1000}k"))
                    # Context management happens AFTER the response is fully delivered
                    self._check_and_manage_context(emit)
                    return

                emit(ToolCall(name=parsed.name, args=parsed.args))

                if parsed.name in {"write_file", "run_shell"} and approve is not None:
                    if not approve(parsed.name, parsed.args):
                        tool_result_obj = ToolResult(
                            name=parsed.name,
                            output="Denied by user approval gate.",
                            success=False,
                        )
                        emit(tool_result_obj)
                        tool_success = False
                        tool_output = tool_result_obj.output
                    else:
                        executed = self._tools.execute(parsed.name, parsed.args)
                        emit(ToolResult(name=parsed.name, output=executed.output, success=executed.success))
                        tool_success = executed.success
                        tool_output = executed.output
                else:
                    executed = self._tools.execute(parsed.name, parsed.args)
                    emit(ToolResult(name=parsed.name, output=executed.output, success=executed.success))
                    tool_success = executed.success
                    tool_output = executed.output

                tool_feedback = json.dumps(
                    {
                        "tool_result": {
                            "name": parsed.name,
                            "success": tool_success,
                            "output": tool_output[: self._config.max_tool_feedback_chars],
                        }
                    },
                    ensure_ascii=False,
                )
                self._append_message("user", tool_feedback)
                self._history.append("user", tool_feedback)

            emit(Status(content="Stopped after max tool rounds."))
            self._check_and_manage_context(emit)

        finally:
            stop_wait_status.set()

    # ── context management ────────────────────────────────────────────────────

    def _check_and_manage_context(self, emit: EventEmitter) -> None:
        """Trigger a background recap whenever either threshold is crossed.

        No hard clear ever happens.  The recap thread runs concurrently so the
        user can keep sending messages immediately.  Context is swapped in
        atomically once the recap finishes.
        """
        if self._total_tokens < self._config.summary_threshold_tokens:
            return

        with self._summary_lock:
            if self._summarizing:
                # A recap is already in flight — just report progress
                emit(Status(content=f"Recap in progress — ctx≈{self._total_tokens // 1000}k"))
                return
            self._summarizing = True

        urgency = (
            "emergency" if self._total_tokens >= self._config.hard_limit_tokens else "scheduled"
        )
        emit(Status(content=f"Context at {self._total_tokens // 1000}k — starting {urgency} recap in background"))
        Thread(
            target=self._background_summary,
            args=(emit,),
            daemon=True,
            name="harness-summary",
        ).start()

    def _background_summary(self, emit: EventEmitter) -> None:
        """Generate a session recap and swap the message list atomically."""
        try:
            # Snapshot the current messages so we summarise what exists right now.
            # New messages may arrive during generation; they are appended to the
            # live list and will appear in the next turn as usual.
            with self._summary_lock:
                snapshot = list(self._messages)
                tokens_before = self._total_tokens

            summary_messages = [
                *snapshot,
                {"role": "user", "content": SUMMARY_REQUEST},
            ]
            try:
                summary = self._engine.generate_single(summary_messages, self._system_prompt)
            except Exception as error:
                emit(Status(content=f"Recap generation failed: {error}"))
                return

            if not summary.strip():
                emit(Status(content="Recap came back empty — keeping current context."))
                return

            recap_message = {
                "role": "assistant",
                "content": f"[Session recap — previous context summarized]\n\n{summary}",
            }

            # Atomic swap: keep any messages that arrived AFTER the snapshot,
            # prepend the recap so the model always has full context.
            with self._summary_lock:
                messages_added_since = self._messages[len(snapshot):]
                self._messages = [recap_message, *messages_added_since]
                self._total_tokens = self._system_tokens + _estimate_tokens(
                    [m.get("content", "") for m in self._messages]
                )

            self._history.append("assistant", f"[AUTO SUMMARY]\n{summary}")
            emit(ContextSummary(
                summary=summary,
                tokens_before=tokens_before,
                tokens_after=self._total_tokens,
            ))
        finally:
            with self._summary_lock:
                self._summarizing = False

    # ── message store ─────────────────────────────────────────────────────────

    def _append_message(self, role: str, content: str) -> None:
        with self._summary_lock:
            self._messages.append({"role": role, "content": content})
            self._total_tokens = self._system_tokens + _estimate_tokens(
                [m.get("content", "") for m in self._messages]
            )
            max_messages = max(self._config.max_context_messages, 2)
            if len(self._messages) > max_messages:
                self._messages = self._messages[-max_messages:]
                self._total_tokens = self._system_tokens + _estimate_tokens(
                    [m.get("content", "") for m in self._messages]
                )
