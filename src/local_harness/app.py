from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import re
from threading import Event, Lock
from time import monotonic
from typing import cast

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Collapsible, Footer, Header, Input, RichLog, Static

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


class TurnBlock(Vertical):
    def __init__(
        self,
        prompt: str,
        *,
        speaker: str = "You",
        show_thinking: bool = True,
    ) -> None:
        super().__init__(classes="turn-block")
        self._prompt = prompt
        self._speaker = speaker
        self._show_thinking = show_thinking
        self._prompt_widget = Static(classes="prompt-block")
        self._thinking_sections: list[tuple[Collapsible, Static]] = []
        self._current_thinking: tuple[Collapsible, Static] | None = None
        self._current_thinking_text = ""
        self._current_response_widget: Static | None = None
        self._current_response_raw = ""
        self._current_response_clean = ""
        self._pending_tool_tag = ""

    def compose(self) -> ComposeResult:
        label = "You" if self._speaker == "You" else self._speaker
        self._prompt_widget.update(f"{label}\n{self._prompt}")
        yield self._prompt_widget

    def _create_thinking_section(self) -> tuple[Collapsible, Static]:
        body = Static(classes="thinking-body")
        collapsible = Collapsible(
            body,
            title="Thinking",
            collapsed=False,
            collapsed_symbol="+",
            expanded_symbol="-",
            classes="thinking-collapsible",
        )
        self.mount(collapsible)
        self._thinking_sections.append((collapsible, body))
        return collapsible, body

    def _create_response_section(self) -> Static:
        widget = Static(classes="response-block")
        self.mount(widget)
        return widget

    def _collapse_current_thinking(self) -> None:
        if self._current_thinking is None:
            return
        collapsible, _ = self._current_thinking
        if self._current_thinking_text.strip():
            collapsible.collapsed = True
        else:
            collapsible.display = False
        self._current_thinking = None
        self._current_thinking_text = ""

    def _sanitize_response_chunk(self, text: str) -> str:
        had_pending_tag = bool(self._pending_tool_tag)
        chunk = f"{self._pending_tool_tag}{text}"
        self._pending_tool_tag = ""

        if "<tool_call>" not in chunk and "</tool_call>" not in chunk:
            return chunk

        if "<tool_call>" in chunk and "</tool_call>" not in chunk:
            start = chunk.index("<tool_call>")
            self._pending_tool_tag = chunk[start:]
            return chunk[:start]

        if had_pending_tag and "</tool_call>" in chunk:
            end = chunk.index("</tool_call>") + len("</tool_call>")
            remainder = chunk[end:]
            return remainder

        return re.sub(r"<tool_call>\s*\{.*?\}\s*</tool_call>", "", chunk, flags=re.DOTALL)

    def append_thinking(self, text: str) -> None:
        if not self._show_thinking:
            return
        cleaned = text.replace("<think>", "").replace("</think>", "")
        if not cleaned:
            return
        if self._current_thinking is None:
            self._current_response_widget = None
            self._current_response_raw = ""
            self._current_response_clean = ""
            self._current_thinking = self._create_thinking_section()
            self._current_thinking_text = ""
        _, body = self._current_thinking
        self._current_thinking_text += cleaned
        body.update(self._current_thinking_text)

    def append_response(self, text: str) -> None:
        if not text:
            return
        self._collapse_current_thinking()
        if self._current_response_widget is None:
            self._current_response_widget = self._create_response_section()
            self._current_response_raw = ""
            self._current_response_clean = ""

        sanitized = self._sanitize_response_chunk(text)
        if not sanitized and self._pending_tool_tag:
            return

        self._current_response_raw += sanitized
        self._current_response_clean = re.sub(
            r"<tool_call>\s*\{.*?\}\s*</tool_call>",
            "",
            self._current_response_raw,
            flags=re.DOTALL,
        )
        self._current_response_widget.update(self._current_response_clean)

    def add_tool_call(self, name: str, args: dict[str, object]) -> None:
        self._collapse_current_thinking()
        self._current_response_widget = None
        self._current_response_raw = ""
        self._current_response_clean = ""
        self._pending_tool_tag = ""
        payload = json.dumps(args, ensure_ascii=False)
        widget = Static(f"Tool call  {name}\n{payload}", classes="tool-call-block")
        self.mount(widget)

    def add_tool_result(self, name: str, output: str, success: bool) -> None:
        self._collapse_current_thinking()
        self._current_response_widget = None
        self._current_response_raw = ""
        self._current_response_clean = ""
        self._pending_tool_tag = ""
        status = "success" if success else "failed"
        widget = Static(f"Tool result  {name} ({status})\n{output}", classes="tool-result-block")
        self.mount(widget)

    def finalize(self) -> None:
        self._collapse_current_thinking()


class HarnessApp(App[None]):
    CSS = """
    Screen {
        layout: vertical;
        background: #0b0f14;
    }

    #status-line {
        height: 1;
        color: #081318;
        background: #18d9e8;
        padding: 0 1;
    }

    #main {
        height: 1fr;
        padding: 0 1 1 1;
    }

    #left-pane {
        width: 38;
        min-width: 30;
        max-width: 46;
        border: solid #1a3038;
        background: #0f141a;
        margin-right: 1;
    }

    #right-pane {
        height: 1fr;
        border: solid #1a3038;
        background: #0f141a;
    }

    .pane-title {
        height: 1;
        padding: 0 1;
        color: #95a9b3;
        background: #141b22;
    }

    #activity {
        height: 1fr;
        padding: 0 1;
    }

    #activity-help {
        height: auto;
        color: #6f8894;
        padding: 0 1 1 1;
    }

    #conversation-scroll {
        height: 1fr;
        overflow-x: auto;
        overflow-y: auto;
        padding: 0 1 1 1;
    }

    #composer {
        height: auto;
        border-top: solid #1a3038;
        background: #111821;
        padding: 1;
    }

    .turn-block {
        height: auto;
        margin-bottom: 1;
        padding-bottom: 1;
        border-bottom: hkey #1d2630;
    }

    .prompt-block {
        background: #1b2430;
        color: #eef4f7;
        padding: 1;
        border-left: solid #23cfe0;
        height: auto;
    }

    .thinking-collapsible {
        margin-top: 1;
        background: #13171c;
        border-left: solid #3ed46f;
        height: auto;
    }

    .thinking-body {
        color: #afbcc6;
        padding: 0 1;
        height: auto;
    }

    .response-block {
        margin-top: 1;
        padding: 1;
        color: #edf3f6;
        background: #0f141a;
        height: auto;
    }

    .tool-call-block {
        margin-top: 1;
        padding: 1;
        border-left: solid #2abed1;
        background: #11212a;
        color: #d7edf2;
        height: auto;
    }

    .tool-result-block {
        margin-top: 1;
        padding: 1;
        border-left: solid #bf5cff;
        background: #211525;
        color: #f1dffb;
        height: auto;
    }

    #prompt {
        border: solid #2a3540;
        background: #0e1319;
        color: #eef3f6;
    }

    #composer-help {
        height: auto;
        color: #748b97;
        padding: 1 0 0 0;
    }

    #question-bar {
        display: none;
        height: auto;
        padding: 1;
        margin-bottom: 1;
        border: solid #5b9cff;
        background: #111a2a;
    }

    #question-title {
        color: #dbe8ff;
    }

    #question-body {
        color: #b6c9ef;
        margin-top: 1;
    }

    #approval-bar {
        display: none;
        height: auto;
        padding: 1;
        margin-bottom: 1;
        border: solid #e4ad39;
        background: #21180a;
    }

    #approval-title {
        color: #fff0ca;
    }

    #approval-args {
        color: #dccda7;
        margin-top: 1;
    }

    #approval-actions {
        margin-top: 1;
        height: auto;
    }

    #approval-approve {
        margin-right: 2;
    }
    """

    BINDINGS = [
        ("ctrl+y", "approve_pending", "Approve"),
        ("ctrl+n", "deny_pending", "Deny"),
    ]

    def __init__(self, config: HarnessConfig) -> None:
        super().__init__()
        self._config = config
        self._agent = HarnessAgent(config)
        self._busy = False
        self._turn_task: asyncio.Task[None] | None = None
        self._warmup_done = False
        self._interrupt_event = Event()
        self._last_escape_at = 0.0
        self._approval_lock = Lock()
        self._approval_event: Event | None = None
        self._approval_decision: bool | None = None
        self._question_lock = Lock()
        self._question_event: Event | None = None
        self._question_answer: str | None = None
        self._pending_question: dict[str, object] | None = None
        self._pending_tool: tuple[str, dict[str, object]] | None = None
        self._current_turn: TurnBlock | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="status-line")
        with Horizontal(id="main"):
            with Vertical(id="left-pane"):
                yield Static("Activity", classes="pane-title")
                yield RichLog(id="activity", wrap=True, highlight=True, markup=True, auto_scroll=False)
                yield Static("Commands: /tools /model /reset /history /benchmark /exit", id="activity-help")
            with Vertical(id="right-pane"):
                yield Static("Session", classes="pane-title")
                yield VerticalScroll(id="conversation-scroll")
                with Vertical(id="composer"):
                    with Vertical(id="question-bar"):
                        yield Static("", id="question-title")
                        yield Static("", id="question-body")
                    with Vertical(id="approval-bar"):
                        yield Static("", id="approval-title")
                        yield Static("", id="approval-args")
                        with Horizontal(id="approval-actions"):
                            yield Button("Approve", id="approval-approve", variant="success")
                            yield Button("Deny", id="approval-deny", variant="error")
                    yield Input(placeholder="Enter prompt...", id="prompt")
                    yield Static(
                        "Enter to send  |  Approval: Enter/ Ctrl+Y approve, Ctrl+N deny, or type /approve / /deny  |  Esc Esc interrupts current turn",
                        id="composer-help",
                    )
        yield Footer()

    def on_mount(self) -> None:
        self._activity_write("[bold green]Harness initialized[/]")
        self._activity_write(f"Model: {self._agent.model}")
        self._activity_write(f"Ollama host: {self._config.ollama_host}")
        self._activity_write(f"num_ctx: {self._config.num_ctx}")
        self._activity_write(f"summary at: {self._config.summary_threshold_tokens // 1000}k tokens")
        self._activity_write(f"Session file: {self._agent.session_file}")
        self._set_status("warming_up")
        prompt = self._prompt()
        prompt.disabled = True
        prompt.placeholder = "Warming up model - please wait..."
        prompt.focus()
        asyncio.get_event_loop().create_task(self._run_warmup())

    async def _run_warmup(self) -> None:
        await asyncio.to_thread(self._agent.warmup, self._emit_from_worker)

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        raw = event.value.strip()
        if not raw:
            return

        self._prompt().value = ""

        if raw in {"/approve", "/deny"}:
            if not self._is_waiting_approval():
                self._activity_write("[yellow]No approval is pending.[/]")
                return
            self._handle_approval_command(raw)
            return

        if self._is_waiting_question():
            self._handle_question_answer(raw)
            return

        if self._is_waiting_approval():
            self._activity_write("[yellow]Approval pending. Use the buttons or type /approve or /deny.[/]")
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
            self._activity_write("[cyan]list_dir(path?, max_depth?, max_entries?) [approval required outside workspace]")
            self._activity_write("[cyan]find_path(query, root?, case_sensitive?, include_dirs?, max_results?) [approval required outside workspace]")
            self._activity_write("[cyan]outline(path) [approval required outside workspace]")
            self._activity_write("[cyan]find_symbol(symbol, root?, path_glob?, max_results?) [approval required outside workspace]")
            self._activity_write("[cyan]find_references(symbol, root?, path_glob?, max_results?, case_sensitive?) [approval required outside workspace]")
            self._activity_write("[cyan]read_file(path, max_chars?) [approval required outside workspace]")
            self._activity_write("[cyan]glob(pattern, base_path?, max_results?) [approval required outside workspace]")
            self._activity_write("[cyan]grep(pattern, path?, file_glob?, case_sensitive?, max_matches?) [approval required outside workspace]")
            self._activity_write("[cyan]edit(path, old_text, new_text, replace_all?, expected_occurrences?) [approval required]")
            self._activity_write("[cyan]write_file(path, content, mode?) [approval required]")
            self._activity_write("[cyan]apply_patch(patch) [approval required]")
            self._activity_write("[cyan]todowrite(action?, id?, title?, status?, details?)")
            self._activity_write("[cyan]question(prompt, context?)")
            self._activity_write("[cyan]skill_list(max_results?)")
            self._activity_write("[cyan]skill_load(name, max_chars?)")
            self._activity_write("[cyan]plugin_list()")
            self._activity_write("[cyan]plugin_call(name, payload?) [approval depends on plugin config]")
            self._activity_write("[cyan]mcp_list_servers()")
            self._activity_write("[cyan]mcp_list_tools(server?, max_results?)")
            self._activity_write("[cyan]mcp_call_tool(server, tool, arguments?) [approval depends on server config]")
            self._activity_write("[cyan]run_shell(command) [approval required]")
            self._activity_write("[cyan]webfetch(url, max_chars?, raw?) [approval required]")
            self._activity_write("[cyan]websearch(query, max_results?) [approval required]")
            self._activity_write("[cyan]extract_links(url, same_domain_only?, max_results?) [approval required]")
            self._activity_write("[cyan]crawl_site(start_url, max_pages?, same_domain_only?, max_chars_per_page?) [approval required]")
            self._activity_write(f"Shell enabled: {self._config.allow_shell}")
            return
        if raw.startswith("/model"):
            await self._handle_model_command(raw)
            return
        if raw.startswith("/benchmark"):
            await self._handle_benchmark_command(raw)
            return
        if self._busy:
            self._activity_write("[yellow]Wait for current task to finish.[/]")
            return

        await self._start_turn(raw)
        self._busy = True
        self._interrupt_event.clear()
        self._last_escape_at = 0.0
        self._set_status("running")
        self._prompt().disabled = True
        self._turn_task = asyncio.create_task(self._run_agent_turn(raw))

    async def action_clear_logs(self) -> None:
        for child in list(self._conversation().children):
            await child.remove()
        self._current_turn = None
        self._activity().clear()
        self._activity_write("[green]Cleared[/]")

    async def _run_agent_turn(self, raw: str) -> None:
        try:
            await asyncio.to_thread(
                self._agent.run_turn,
                raw,
                self._emit_from_worker,
                self._request_approval_from_worker,
                self._request_question_from_worker,
                self._should_stop_turn,
            )
        except InterruptedError:
            self._activity_write("[yellow]Current turn interrupted.[/]")
        except Exception as error:
            self._activity_write(f"[red]Agent error:[/] {error}")
            self._set_status("error")
        finally:
            with self._approval_lock:
                self._approval_event = None
                self._approval_decision = None
                self._pending_tool = None
            with self._question_lock:
                self._question_event = None
                self._question_answer = None
                self._pending_question = None
            self.query_one("#question-bar", Vertical).display = False
            self.query_one("#approval-bar", Vertical).display = False
            if self._current_turn is not None:
                self._current_turn.finalize()
            self._prompt().disabled = False
            self._busy = False
            self._turn_task = None
            self._interrupt_event.clear()
            self._last_escape_at = 0.0
            self._set_status("idle")
            self._prompt().focus()

    def on_key(self, event) -> None:
        key = getattr(event, "key", "")
        if key == "escape" and self._busy:
            event.stop()
            self._handle_escape_interrupt()
            return
        if not self._is_waiting_approval():
            return
        if self._is_waiting_question():
            return
        prompt = self._prompt()
        pending_text = prompt.value.strip()
        if key == "enter":
            if pending_text in {"", "/approve"}:
                event.stop()
                self.action_approve_pending()
                return
            if pending_text == "/deny":
                event.stop()
                self.action_deny_pending()
                return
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
            if self._current_turn is not None:
                self._current_turn.add_tool_call(event.name, event.args)
                self._conversation().scroll_end(animate=False, immediate=True, x_axis=False)
            return
        if isinstance(event, ToolResult):
            if self._current_turn is not None:
                self._current_turn.add_tool_result(event.name, event.output, event.success)
                self._conversation().scroll_end(animate=False, immediate=True, x_axis=False)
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
                prompt = self._prompt()
                prompt.disabled = False
                prompt.placeholder = "Enter prompt (warmup failed - first response may be slow)..."
                prompt.focus()
            return
        if isinstance(event, ContextSummary):
            self._activity_write(
                f"[bold yellow]Session recap generated[/] "
                f"({event.tokens_before // 1000}k -> {event.tokens_after // 1000}k tokens)"
            )
            asyncio.get_event_loop().create_task(
                self._append_system_turn(
                    "Session recap",
                    f"--- SESSION RECAP ---\n{event.summary}\n--- END RECAP ---",
                )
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
                if self._current_turn is not None:
                    self._current_turn.finalize()
                self._set_status("idle", event.content)
            return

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
        self._activity_write(f"[green]Model set to {model} - warming up...[/]")
        self._set_status("warming_up")
        prompt = self._prompt()
        prompt.disabled = True
        prompt.placeholder = "Warming up model - please wait..."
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

    def _request_approval_from_worker(self, tool: str, args: dict[str, object]) -> bool:
        with self._approval_lock:
            self._approval_event = Event()
            self._approval_decision = None
            self._pending_tool = (tool, args)
        self.call_from_thread(self._show_approval_prompt, tool, args)
        while True:
            with self._approval_lock:
                approval_event = self._approval_event
            assert approval_event is not None
            if approval_event.wait(0.1):
                break
            if self._should_stop_turn():
                raise InterruptedError("Interrupted by user.")
        with self._approval_lock:
            decision = bool(self._approval_decision)
            self._approval_event = None
            self._approval_decision = None
            self._pending_tool = None
        return decision

    def _show_approval_prompt(self, tool: str, args: dict[str, object]) -> None:
        self._activity_write(f"[yellow]Approval required:[/] {tool}")
        self._activity_write(str(args), scroll_end=False)
        self._set_status("approval")
        self.query_one("#question-bar", Vertical).display = False
        approval_bar = self.query_one("#approval-bar", Vertical)
        self.query_one("#approval-title", Static).update(f"Approval required: {tool}")
        self.query_one("#approval-args", Static).update(str(args))
        approval_bar.display = True
        prompt = self._prompt()
        prompt.value = ""
        prompt.disabled = False
        prompt.placeholder = "Approval pending - Enter approves, Esc denies, or type /approve / /deny"
        self.call_after_refresh(prompt.focus)

    def _complete_approval(self, decision: bool) -> None:
        with self._approval_lock:
            if self._approval_event is None:
                return
            self._approval_decision = decision
            self._approval_event.set()
        self.query_one("#approval-bar", Vertical).display = False
        prompt = self._prompt()
        prompt.value = ""
        prompt.disabled = True
        prompt.placeholder = "Agent is working..."
        self._activity_write("[green]Approved[/]" if decision else "[red]Denied[/]")
        self._set_status("running")

    def _request_question_from_worker(self, prompt_text: str, args: dict[str, object]) -> str:
        with self._question_lock:
            self._question_event = Event()
            self._question_answer = None
            self._pending_question = {"prompt": prompt_text, "args": args}
        self.call_from_thread(self._show_question_prompt, prompt_text, args)
        while True:
            with self._question_lock:
                question_event = self._question_event
            assert question_event is not None
            if question_event.wait(0.1):
                break
            if self._should_stop_turn():
                raise InterruptedError("Interrupted by user.")
        with self._question_lock:
            answer = self._question_answer or ""
            self._question_event = None
            self._question_answer = None
            self._pending_question = None
        return answer

    def _show_question_prompt(self, prompt_text: str, args: dict[str, object]) -> None:
        self._activity_write(f"[yellow]Question:[/] {prompt_text}")
        context = args.get("context")
        question_bar = self.query_one("#question-bar", Vertical)
        self.query_one("#question-title", Static).update(f"Question: {prompt_text}")
        self.query_one("#question-body", Static).update(str(context) if context else "Type your answer below and press Enter.")
        question_bar.display = True
        self.query_one("#approval-bar", Vertical).display = False
        prompt = self._prompt()
        prompt.value = ""
        prompt.disabled = False
        prompt.placeholder = "Answer the question and press Enter"
        self.call_after_refresh(prompt.focus)

    def _handle_question_answer(self, answer: str) -> None:
        with self._question_lock:
            if self._question_event is None:
                return
            self._question_answer = answer
            self._question_event.set()
        self.query_one("#question-bar", Vertical).display = False
        prompt = self._prompt()
        prompt.value = ""
        prompt.disabled = True
        prompt.placeholder = "Agent is working..."
        self._activity_write(f"[green]Answered question:[/] {answer}")
        self._set_status("running")

    def action_approve_pending(self) -> None:
        if not self._is_waiting_approval():
            return
        self._complete_approval(True)

    def action_deny_pending(self) -> None:
        if not self._is_waiting_approval():
            return
        self._complete_approval(False)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "approval-approve":
            self.action_approve_pending()
            return
        if event.button.id == "approval-deny":
            self.action_deny_pending()
            return

    def _handle_approval_command(self, raw: str) -> None:
        if raw not in {"/approve", "/deny"}:
            self._activity_write("[yellow]Waiting for approval: type /approve or /deny[/]")
            return
        decision = raw == "/approve"
        self._complete_approval(decision)

    def _is_waiting_approval(self) -> bool:
        with self._approval_lock:
            return self._approval_event is not None and self._approval_decision is None

    def _is_waiting_question(self) -> bool:
        with self._question_lock:
            return self._question_event is not None and self._question_answer is None

    def _should_stop_turn(self) -> bool:
        return self._interrupt_event.is_set()

    def _handle_escape_interrupt(self) -> None:
        now = monotonic()
        if now - self._last_escape_at <= 1.5:
            self._interrupt_event.set()
            self.query_one("#question-bar", Vertical).display = False
            self.query_one("#approval-bar", Vertical).display = False
            self._activity_write("[red]Interrupt requested.[/]")
            prompt = self._prompt()
            prompt.value = ""
            prompt.disabled = True
            prompt.placeholder = "Interrupting current turn..."
            return
        self._last_escape_at = now
        self._activity_write("[yellow]Press Esc again to interrupt the current turn.[/]")

    def _set_status(self, state: str, detail: str = "") -> None:
        tokens = self._agent.total_tokens
        ctx_display = f"{tokens // 1000}k" if tokens >= 1000 else str(tokens)
        pending = f" | pending={self._pending_tool[0]}" if self._pending_tool else ""
        message = f"mode=local | model={self._agent.model} | ctx={ctx_display} | state={state}{pending}"
        if detail:
            message = f"{message} | {detail}"
        self.query_one("#status-line", Static).update(message)

    async def _start_turn(self, prompt: str) -> None:
        turn = TurnBlock(prompt)
        await self._conversation().mount(turn)
        self._current_turn = turn
        self._conversation().scroll_end(animate=False, immediate=True, x_axis=False)

    async def _append_system_turn(self, title: str, body: str) -> None:
        turn = TurnBlock(title, speaker="System", show_thinking=False)
        await self._conversation().mount(turn)
        turn.append_response(body)
        self._conversation().scroll_end(animate=False, immediate=True, x_axis=False)

    def _activity_write(self, message: str, scroll_end: bool = True) -> None:
        self._activity().write(message, scroll_end=scroll_end)

    def _append_thinking(self, text: str) -> None:
        if self._current_turn is None:
            return
        self._current_turn.append_thinking(text)
        self._conversation().scroll_end(animate=False, immediate=True, x_axis=False)

    def _append_output(self, text: str) -> None:
        if self._current_turn is None:
            return
        self._current_turn.append_response(text)
        self._conversation().scroll_end(animate=False, immediate=True, x_axis=False)

    def _activity(self) -> RichLog:
        return cast(RichLog, self.query_one("#activity", RichLog))

    def _conversation(self) -> VerticalScroll:
        return cast(VerticalScroll, self.query_one("#conversation-scroll", VerticalScroll))

    def _prompt(self) -> Input:
        return cast(Input, self.query_one("#prompt", Input))


def run_app(config: HarnessConfig) -> None:
    app = HarnessApp(replace(config))
    app.run()

