from __future__ import annotations

import asyncio
from dataclasses import replace
from threading import Event, Lock
from typing import cast

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, Input, RichLog, Static

from local_harness.agent import HarnessAgent
from local_harness.benchmark import run_benchmark
from local_harness.config import HarnessConfig
from local_harness.events import (
    ContextSummary,
    Status,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolResult,
    WarmupStatus,
)


class HarnessApp(App[None]):
    CSS = """
    Screen {
        layout: vertical;
    }

    #status-line {
        height: 1;
        color: black;
        background: cyan;
        padding: 0 1;
    }

    #main {
        height: 1fr;
    }

    #left-pane {
        width: 1fr;
        border: solid cyan;
    }

    #activity {
        height: 1fr;
    }

    #right-pane {
        width: 2fr;
    }

    #thinking-panel {
        height: 40%;
        border: solid green;
    }

    #thinking {
        height: 1fr;
        padding: 0 1;
        overflow-y: auto;
    }

    #output-panel {
        height: 1fr;
        border: solid white;
    }

    #output {
        height: 1fr;
        padding: 0 1;
        overflow-y: auto;
    }

    #prompt {
        dock: bottom;
    }

    #command-line {
        height: 1;
        color: black;
        background: grey;
        padding: 0 1;
    }
    """

    BINDINGS = [
        ("ctrl+l", "clear_logs", "Clear"),
    ]

    def __init__(self, config: HarnessConfig) -> None:
        super().__init__()
        self._config = config
        # Agent is constructed once — instructions loaded here, not per request
        self._agent = HarnessAgent(config)
        self._busy = False
        self._warmup_done = False
        self._thinking_text = ""
        self._response_text = ""
        self._approval_lock = Lock()
        self._approval_event: Event | None = None
        self._approval_decision: bool | None = None
        self._pending_tool: tuple[str, dict[str, object]] | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="status-line")
        with Horizontal(id="main"):
            with Vertical(id="left-pane"):
                yield Static("Activity", id="activity-title")
                yield RichLog(id="activity", wrap=True, highlight=True, markup=True, auto_scroll=False)
            with Vertical(id="right-pane"):
                with Vertical(id="thinking-panel"):
                    yield Static("Thinking", id="thinking-title")
                    yield Static("", id="thinking")
                with Vertical(id="output-panel"):
                    yield Static("Response", id="output-title")
                    yield Static("", id="output")
        yield Static(
            "Commands: /tools  /model [name]  /reset  /history  /benchmark [prompt]  /clear  /exit",
            id="command-line",
        )
        yield Input(placeholder="Enter prompt...", id="prompt")
        yield Footer()

    def on_mount(self) -> None:
        self._activity_write("[bold green]Harness initialized[/]")
        self._activity_write(f"Model: {self._agent.model}")
        self._activity_write(f"Ollama host: {self._config.ollama_host}")
        self._activity_write(f"num_ctx: {self._config.num_ctx}")
        self._activity_write(f"summary at: {self._config.summary_threshold_tokens // 1000}k tokens")
        self._activity_write(f"Session file: {self._agent.session_file}")
        self._activity_write("[bold yellow]⚠ GPU: GTX 1650 (4GB VRAM) — qwen3:8b is 6GB, ~60% runs on CPU. First-token ~40-60s is the hardware floor.[/]")
        self._set_status("warming_up")
        # Lock input until warmup finishes — premature submissions queue behind the
        # warmup inside Ollama and defeat KV prefix cache seeding entirely.
        prompt = self._prompt()
        prompt.disabled = True
        prompt.placeholder = "Warming up model — please wait..."
        prompt.focus()
        asyncio.get_event_loop().create_task(self._run_warmup())

    async def _run_warmup(self) -> None:
        await asyncio.to_thread(self._agent.warmup, self._emit_from_worker)

    # ── input handling ────────────────────────────────────────────────────────

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        raw = event.value.strip()
        if not raw:
            return

        self._prompt().value = ""

        if self._is_waiting_approval():
            self._handle_approval_command(raw)
            return

        if raw == "/exit":
            self.exit()
            return
        if raw == "/history":
            self._activity_write(f"[yellow]{self._agent.session_file}[/]")
            return
        if raw == "/reset":
            if self._busy:
                self._activity_write("[yellow]Cannot reset while running.[/]")
                return
            self._agent.reset_context()
            self._activity_write("[green]Conversation context cleared.[/]")
            self._set_status("idle")
            return
        if raw == "/tools":
            self._activity_write("[cyan]read_file(path, max_chars?)")
            self._activity_write("[cyan]write_file(path, content, mode?) [approval required]")
            self._activity_write("[cyan]run_shell(command) [approval required]")
            self._activity_write(f"Shell enabled: {self._config.allow_shell}")
            return
        if raw.startswith("/model"):
            await self._handle_model_command(raw)
            return
        if raw == "/clear":
            self.action_clear_logs()
            return
        if raw.startswith("/benchmark"):
            await self._handle_benchmark_command(raw)
            return
        if self._busy:
            self._activity_write("[yellow]Wait for current task to finish.[/]")
            return

        self._append_output(f"[bold]You:[/bold] {raw}\n\n")
        self._busy = True
        self._set_status("running")
        self._prompt().disabled = True
        try:
            await asyncio.to_thread(
                self._agent.run_turn,
                raw,
                self._emit_from_worker,
                self._request_approval_from_worker,
            )
        except Exception as error:
            self._activity_write(f"[red]Agent error:[/] {error}")
            self._set_status("error")
        finally:
            self._append_output("\n─────────────────────────────────────\n\n")
            self._prompt().disabled = False
            self._busy = False
            self._set_status("idle")
            self._prompt().focus()

    def action_clear_logs(self) -> None:
        self._thinking_text = ""
        self._response_text = ""
        self._thinking().update("")
        self._output().update("")
        self._activity().clear()
        self._activity_write("[green]Cleared[/]")

    # ── event rendering ───────────────────────────────────────────────────────

    def _emit_from_worker(self, event: object) -> None:
        self.call_from_thread(self._render_event, event)

    def _render_event(self, event: object) -> None:
        if isinstance(event, ThinkingDelta):
            self._append_thinking(event.content)
            return
        if isinstance(event, TextDelta):
            self._append_output(event.content)
            return
        if isinstance(event, ToolCall):
            self._activity_write(f"[cyan]tool_call[/] {event.name}")
            self._activity_write(str(event.args), scroll_end=False)
            return
        if isinstance(event, ToolResult):
            label = "success" if event.success else "failed"
            self._activity_write(f"[magenta]tool_result[/] {event.name} ({label})")
            self._activity_write(event.output, scroll_end=False)
            return
        if isinstance(event, WarmupStatus):
            if event.state == "warming_up":
                self._activity_write(f"[yellow]Warming up:[/] {event.detail}")
                self._set_status("warming_up")
            elif event.state == "ready":
                self._warmup_done = True
                self._activity_write(f"[bold green]Ready:[/] {event.detail}")
                self._set_status("idle")
                prompt = self._prompt()
                prompt.disabled = False
                prompt.placeholder = "Enter prompt..."
                prompt.focus()
            else:
                self._activity_write(f"[red]Warmup failed:[/] {event.detail}")
                self._set_status("idle")
                # Still unlock input so user isn't permanently locked out
                prompt = self._prompt()
                prompt.disabled = False
                prompt.placeholder = "Enter prompt (warmup failed — first response may be slow)..."
                prompt.focus()
            return
        if isinstance(event, ContextSummary):
            self._activity_write(
                f"[bold yellow]Session recap generated[/] "
                f"({event.tokens_before // 1000}k → {event.tokens_after // 1000}k tokens)"
            )
            self._append_output(
                f"\n\n--- SESSION RECAP ---\n{event.summary}\n--- END RECAP ---\n\n"
            )
            self._set_status("idle")
            return
        if isinstance(event, Status):
            if event.content.startswith("Still waiting for first token"):
                self._set_status("waiting", event.content)
                return
            self._activity_write(f"[green]{event.content}[/]")
            if event.content.startswith("First token in"):
                self._set_status("running", event.content)
            elif "Response complete" in event.content:
                self._set_status("idle", event.content)
            return

    # ── slash command handlers ────────────────────────────────────────────────

    async def _handle_model_command(self, raw: str) -> None:
        parts = raw.split(maxsplit=1)
        if len(parts) == 1:
            self._activity_write(f"[yellow]Current model: {self._agent.model}[/]")
            return
        if self._busy:
            self._activity_write("[yellow]Cannot switch model while running.[/]")
            return
        model = parts[1].strip()
        if not model:
            self._activity_write("[yellow]Usage: /model qwen3:8b[/]")
            return
        self._agent.set_model(model)
        self._warmup_done = False
        self._activity_write(f"[green]Model set to {model} — warming up...[/]")
        self._set_status("warming_up")
        prompt = self._prompt()
        prompt.disabled = True
        prompt.placeholder = "Warming up model — please wait..."
        asyncio.get_event_loop().create_task(self._run_warmup())

    async def _handle_benchmark_command(self, raw: str) -> None:
        if self._busy:
            self._activity_write("[yellow]Cannot benchmark while running.[/]")
            return
        parts = raw.split(maxsplit=1)
        prompt = "Say hello in one short sentence."
        if len(parts) > 1 and parts[1].strip():
            prompt = parts[1].strip()
        self._activity_write(f"[cyan]Benchmarking:[/] {prompt}")
        self._set_status("benchmark")
        benchmark_config = replace(self._config, model=self._agent.model)
        try:
            first_token, total, chars = await asyncio.to_thread(run_benchmark, benchmark_config, prompt)
            first_token_text = "n/a" if first_token is None else f"{first_token:.2f}s"
            self._activity_write(f"[green]first_token[/] {first_token_text}")
            self._activity_write(f"[green]total_time[/] {total:.2f}s")
            self._activity_write(f"[green]chars[/] {chars}")
        except Exception as error:
            self._activity_write(f"[red]Benchmark error:[/] {error}")
        self._set_status("idle")

    # ── approval gate ─────────────────────────────────────────────────────────

    def _request_approval_from_worker(self, tool: str, args: dict[str, object]) -> bool:
        with self._approval_lock:
            self._approval_event = Event()
            self._approval_decision = None
            self._pending_tool = (tool, args)
        self.call_from_thread(self._show_approval_prompt, tool, args)
        assert self._approval_event is not None
        self._approval_event.wait()
        with self._approval_lock:
            decision = bool(self._approval_decision)
            self._approval_event = None
            self._approval_decision = None
            self._pending_tool = None
        return decision

    def _show_approval_prompt(self, tool: str, args: dict[str, object]) -> None:
        self._activity_write(f"[yellow]Approval required:[/] {tool}")
        self._activity_write(str(args), scroll_end=False)
        self._activity_write("[yellow]Type /approve or /deny[/]")
        self._set_status("approval")

    def _handle_approval_command(self, raw: str) -> None:
        if raw not in {"/approve", "/deny"}:
            self._activity_write("[yellow]Waiting for approval: type /approve or /deny[/]")
            return
        decision = raw == "/approve"
        with self._approval_lock:
            if self._approval_event is None:
                return
            self._approval_decision = decision
            self._approval_event.set()
        self._activity_write("[green]Approved[/]" if decision else "[red]Denied[/]")
        self._set_status("running")

    def _is_waiting_approval(self) -> bool:
        with self._approval_lock:
            return self._approval_event is not None and self._approval_decision is None

    # ── status bar ────────────────────────────────────────────────────────────

    def _set_status(self, state: str, detail: str = "") -> None:
        tokens = self._agent.total_tokens
        ctx_display = f"{tokens // 1000}k" if tokens >= 1000 else str(tokens)
        pending = f" | pending={self._pending_tool[0]}" if self._pending_tool else ""
        message = f"mode=local | model={self._agent.model} | ctx={ctx_display} | state={state}{pending}"
        if detail:
            message = f"{message} | {detail}"
        self.query_one("#status-line", Static).update(message)

    # ── widget helpers ────────────────────────────────────────────────────────

    def _activity_write(self, message: str, scroll_end: bool = True) -> None:
        self._activity().write(message, scroll_end=scroll_end)

    def _append_thinking(self, text: str) -> None:
        self._thinking_text += text
        self._thinking().update(self._thinking_text[-20000:])

    def _append_output(self, text: str) -> None:
        self._response_text += text
        self._output().update(self._response_text[-40000:])

    def _thinking(self) -> Static:
        return cast(Static, self.query_one("#thinking", Static))

    def _activity(self) -> RichLog:
        return cast(RichLog, self.query_one("#activity", RichLog))

    def _output(self) -> Static:
        return cast(Static, self.query_one("#output", Static))

    def _prompt(self) -> Input:
        return cast(Input, self.query_one("#prompt", Input))


def run_app(config: HarnessConfig) -> None:
    app = HarnessApp(replace(config))
    app.run()
