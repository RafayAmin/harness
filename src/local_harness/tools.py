from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from local_harness.config import HarnessConfig


@dataclass(slots=True)
class ToolExecutionResult:
    output: str
    success: bool


class ToolExecutor:
    def __init__(self, config: HarnessConfig) -> None:
        self._config = config

    def execute(self, name: str, args: dict[str, object]) -> ToolExecutionResult:
        try:
            if name == "read_file":
                return self._read_file(args)
            if name == "write_file":
                return self._write_file(args)
            if name == "run_shell":
                return self._run_shell(args)
            return ToolExecutionResult(output=f"Unknown tool: {name}", success=False)
        except ValueError as error:
            return ToolExecutionResult(output=str(error), success=False)
        except OSError as error:
            return ToolExecutionResult(output=str(error), success=False)

    def _read_file(self, args: dict[str, object]) -> ToolExecutionResult:
        path_raw = args.get("path")
        if not isinstance(path_raw, str) or not path_raw.strip():
            return ToolExecutionResult(output="read_file requires a non-empty 'path'.", success=False)

        max_chars_raw = args.get("max_chars", 8000)
        max_chars = 8000
        if isinstance(max_chars_raw, int) and max_chars_raw > 0:
            max_chars = max_chars_raw

        file_path = self._resolve_path(path_raw)
        if not file_path.exists():
            return ToolExecutionResult(output=f"File not found: {file_path}", success=False)
        if file_path.is_dir():
            return ToolExecutionResult(output=f"Path is a directory: {file_path}", success=False)

        text = file_path.read_text(encoding="utf-8")
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]"
        return ToolExecutionResult(output=text, success=True)

    def _write_file(self, args: dict[str, object]) -> ToolExecutionResult:
        path_raw = args.get("path")
        content_raw = args.get("content", "")
        mode_raw = args.get("mode", "overwrite")

        if not isinstance(path_raw, str) or not path_raw.strip():
            return ToolExecutionResult(output="write_file requires a non-empty 'path'.", success=False)
        if not isinstance(content_raw, str):
            return ToolExecutionResult(output="write_file requires 'content' as string.", success=False)
        if mode_raw not in {"overwrite", "append"}:
            return ToolExecutionResult(output="write_file mode must be 'overwrite' or 'append'.", success=False)

        file_path = self._resolve_path(path_raw)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if mode_raw == "append" else "w"
        with file_path.open(mode, encoding="utf-8") as handle:
            handle.write(content_raw)
        return ToolExecutionResult(output=f"Wrote {len(content_raw)} chars to {file_path}", success=True)

    def _run_shell(self, args: dict[str, object]) -> ToolExecutionResult:
        if not self._config.allow_shell:
            return ToolExecutionResult(output="run_shell is disabled by config (allow_shell=false).", success=False)

        command_raw = args.get("command")
        if not isinstance(command_raw, str) or not command_raw.strip():
            return ToolExecutionResult(output="run_shell requires a non-empty 'command'.", success=False)

        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                command_raw,
            ],
            cwd=self._config.workspace_root,
            capture_output=True,
            text=True,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        if not output.strip():
            output = f"Command exited with code {completed.returncode} and no output."
        return ToolExecutionResult(output=output, success=completed.returncode == 0)

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = (self._config.workspace_root / candidate).resolve()
        else:
            candidate = candidate.resolve()

        workspace = self._config.workspace_root.resolve()
        if not str(candidate).startswith(str(workspace)):
            raise ValueError(f"Path escapes workspace root: {candidate}")
        return candidate
