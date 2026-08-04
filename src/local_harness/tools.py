from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import glob as globlib
from html import unescape
import ast
import os
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse
from urllib.request import Request, urlopen
import re
import subprocess
import json
from time import monotonic

from local_harness.config import HarnessConfig, MCPServerConfig, PluginToolConfig

ALWAYS_APPROVAL_REQUIRED_TOOLS = frozenset(
    {"edit", "write_file", "run_shell", "apply_patch", "webfetch", "websearch", "extract_links", "crawl_site"}
)


@dataclass(slots=True)
class ToolExecutionResult:
    output: str
    success: bool


class ToolExecutor:
    def __init__(self, config: HarnessConfig) -> None:
        self._config = config
        self._plugin_tools = {tool.name: tool for tool in config.plugin_tools}
        self._mcp_servers = {server.name: server for server in config.mcp_servers}

    def requires_approval(self, name: str, args: dict[str, object]) -> bool:
        if name == "plugin_call":
            plugin_name = args.get("name")
            if isinstance(plugin_name, str):
                plugin = self._plugin_tools.get(plugin_name)
                if plugin is not None:
                    return plugin.requires_approval
        if name == "mcp_call_tool":
            server_name = args.get("server")
            if isinstance(server_name, str):
                server = self._mcp_servers.get(server_name)
                if server is not None:
                    return server.requires_approval
        if name in ALWAYS_APPROVAL_REQUIRED_TOOLS:
            return True
        if name not in {"read_file", "glob", "grep", "list_dir", "find_path", "outline", "find_symbol", "find_references"}:
            return False

        candidate = self._approval_target_path(name, args)
        if candidate is None:
            return False
        return self._is_outside_workspace(candidate)

    def execute(self, name: str, args: dict[str, object], *, approved: bool = False) -> ToolExecutionResult:
        try:
            if self.requires_approval(name, args) and not approved:
                return ToolExecutionResult(
                    output=f"{name} was blocked because explicit user approval was not granted.",
                    success=False,
                )
            if name == "read_file":
                return self._read_file(args)
            if name == "list_dir":
                return self._list_dir(args)
            if name == "find_path":
                return self._find_path(args)
            if name == "outline":
                return self._outline(args)
            if name == "find_symbol":
                return self._find_symbol(args)
            if name == "find_references":
                return self._find_references(args)
            if name == "glob":
                return self._glob(args)
            if name == "grep":
                return self._grep(args)
            if name == "edit":
                return self._edit(args)
            if name == "write_file":
                return self._write_file(args)
            if name == "apply_patch":
                return self._apply_patch(args)
            if name == "todowrite":
                return self._todowrite(args)
            if name == "skill_list":
                return self._skill_list(args)
            if name == "skill_load":
                return self._skill_load(args)
            if name == "plugin_list":
                return self._plugin_list(args)
            if name == "plugin_call":
                return self._plugin_call(args)
            if name == "mcp_list_servers":
                return self._mcp_list_servers(args)
            if name == "mcp_list_tools":
                return self._mcp_list_tools(args)
            if name == "mcp_call_tool":
                return self._mcp_call_tool(args)
            if name == "run_shell":
                return self._run_shell(args)
            if name == "webfetch":
                return self._webfetch(args)
            if name == "websearch":
                return self._websearch(args)
            if name == "extract_links":
                return self._extract_links(args)
            if name == "crawl_site":
                return self._crawl_site(args)
            return ToolExecutionResult(output=f"Unknown tool: {name}", success=False)
        except ValueError as error:
            return ToolExecutionResult(output=str(error), success=False)
        except RuntimeError as error:
            return ToolExecutionResult(output=str(error), success=False)
        except TimeoutError as error:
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

    def _glob(self, args: dict[str, object]) -> ToolExecutionResult:
        pattern_raw = args.get("pattern")
        if not isinstance(pattern_raw, str) or not pattern_raw.strip():
            return ToolExecutionResult(output="glob requires a non-empty 'pattern'.", success=False)

        max_results_raw = args.get("max_results", 100)
        max_results = 100
        if isinstance(max_results_raw, int) and max_results_raw > 0:
            max_results = max_results_raw

        base_path_raw = args.get("base_path")
        base_path = self._config.workspace_root.resolve()
        if isinstance(base_path_raw, str) and base_path_raw.strip():
            base_path = self._resolve_path(base_path_raw)

        if Path(pattern_raw).is_absolute():
            search_pattern = pattern_raw
        else:
            search_pattern = str(base_path / pattern_raw)

        matches = sorted(globlib.glob(search_pattern, recursive=True))
        if not matches:
            return ToolExecutionResult(output="No matches found.", success=True)

        rendered: list[str] = []
        for match in matches[:max_results]:
            candidate = Path(match).resolve()
            try:
                display = str(candidate.relative_to(base_path))
            except ValueError:
                display = str(candidate)
            rendered.append(display)

        if len(matches) > max_results:
            rendered.append(f"...[truncated {len(matches) - max_results} more matches]")
        return ToolExecutionResult(output="\n".join(rendered), success=True)

    def _list_dir(self, args: dict[str, object]) -> ToolExecutionResult:
        path_raw = args.get("path", ".")
        if not isinstance(path_raw, str) or not path_raw.strip():
            path_raw = "."
        target = self._resolve_path(path_raw)
        if not target.exists():
            return ToolExecutionResult(output=f"Path not found: {target}", success=False)
        if not target.is_dir():
            return ToolExecutionResult(output=f"Path is not a directory: {target}", success=False)

        max_depth_raw = args.get("max_depth", 2)
        max_depth = 2
        if isinstance(max_depth_raw, int) and max_depth_raw >= 0:
            max_depth = max_depth_raw

        max_entries_raw = args.get("max_entries", 200)
        max_entries = 200
        if isinstance(max_entries_raw, int) and max_entries_raw > 0:
            max_entries = max_entries_raw

        root_depth = len(target.parts)
        entries: list[str] = [f"{target}"]
        count = 0

        for current_root, dirnames, filenames in os.walk(target):
            current_path = Path(current_root)
            depth = len(current_path.parts) - root_depth
            if depth >= max_depth:
                dirnames[:] = []

            dirnames.sort()
            filenames.sort()

            child_indent = "  " * (depth + 1)
            for dirname in dirnames:
                entries.append(f"{child_indent}[{dirname}]")
                count += 1
                if count >= max_entries:
                    entries.append("...[truncated]")
                    return ToolExecutionResult(output="\n".join(entries), success=True)
            for filename in filenames:
                entries.append(f"{child_indent}{filename}")
                count += 1
                if count >= max_entries:
                    entries.append("...[truncated]")
                    return ToolExecutionResult(output="\n".join(entries), success=True)

        return ToolExecutionResult(output="\n".join(entries), success=True)

    def _find_path(self, args: dict[str, object]) -> ToolExecutionResult:
        query_raw = args.get("query")
        if not isinstance(query_raw, str) or not query_raw.strip():
            return ToolExecutionResult(output="find_path requires a non-empty 'query'.", success=False)

        root_raw = args.get("root", ".")
        if not isinstance(root_raw, str) or not root_raw.strip():
            root_raw = "."
        root = self._resolve_path(root_raw)
        if not root.exists():
            return ToolExecutionResult(output=f"Path not found: {root}", success=False)
        if not root.is_dir():
            return ToolExecutionResult(output=f"Path is not a directory: {root}", success=False)

        case_sensitive = bool(args.get("case_sensitive", False))
        include_dirs = bool(args.get("include_dirs", True))
        max_results_raw = args.get("max_results", 100)
        max_results = 100
        if isinstance(max_results_raw, int) and max_results_raw > 0:
            max_results = max_results_raw

        needle = query_raw if case_sensitive else query_raw.lower()
        matches: list[str] = []

        for current_root, dirnames, filenames in os.walk(root):
            current_path = Path(current_root)
            if include_dirs:
                for dirname in sorted(dirnames):
                    haystack = dirname if case_sensitive else dirname.lower()
                    if needle in haystack:
                        matches.append(str((current_path / dirname).resolve()))
                        if len(matches) >= max_results:
                            matches.append("...[truncated]")
                            return ToolExecutionResult(output="\n".join(matches), success=True)
            for filename in sorted(filenames):
                haystack = filename if case_sensitive else filename.lower()
                if needle in haystack:
                    matches.append(str((current_path / filename).resolve()))
                    if len(matches) >= max_results:
                        matches.append("...[truncated]")
                        return ToolExecutionResult(output="\n".join(matches), success=True)

        if not matches:
            return ToolExecutionResult(output="No path matches found.", success=True)
        return ToolExecutionResult(output="\n".join(matches), success=True)

    def _grep(self, args: dict[str, object]) -> ToolExecutionResult:
        pattern_raw = args.get("pattern")
        if not isinstance(pattern_raw, str) or not pattern_raw.strip():
            return ToolExecutionResult(output="grep requires a non-empty 'pattern'.", success=False)

        path_raw = args.get("path", ".")
        if not isinstance(path_raw, str) or not path_raw.strip():
            path_raw = "."
        target = self._resolve_path(path_raw)

        file_glob_raw = args.get("file_glob", "**/*")
        file_glob = file_glob_raw if isinstance(file_glob_raw, str) and file_glob_raw.strip() else "**/*"
        case_sensitive = bool(args.get("case_sensitive", False))
        max_matches_raw = args.get("max_matches", 100)
        max_matches = 100
        if isinstance(max_matches_raw, int) and max_matches_raw > 0:
            max_matches = max_matches_raw

        flags = re.MULTILINE
        if not case_sensitive:
            flags |= re.IGNORECASE
        try:
            compiled = re.compile(pattern_raw, flags)
        except re.error as error:
            return ToolExecutionResult(output=f"Invalid regex: {error}", success=False)

        files: list[Path]
        if target.is_file():
            files = [target]
        else:
            files = [path for path in target.rglob(file_glob) if path.is_file()]

        matches: list[str] = []
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for line_number, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    matches.append(f"{file_path}:{line_number}: {line.strip()}")
                    if len(matches) >= max_matches:
                        matches.append("...[truncated]")
                        return ToolExecutionResult(output="\n".join(matches), success=True)

        if not matches:
            return ToolExecutionResult(output="No matches found.", success=True)
        return ToolExecutionResult(output="\n".join(matches), success=True)

    def _outline(self, args: dict[str, object]) -> ToolExecutionResult:
        path_raw = args.get("path")
        if not isinstance(path_raw, str) or not path_raw.strip():
            return ToolExecutionResult(output="outline requires a non-empty 'path'.", success=False)
        file_path = self._resolve_path(path_raw)
        if not file_path.exists():
            return ToolExecutionResult(output=f"File not found: {file_path}", success=False)
        if file_path.is_dir():
            return ToolExecutionResult(output=f"Path is a directory: {file_path}", success=False)

        suffix = file_path.suffix.lower()
        if suffix in {".py", ".pyi"}:
            return self._outline_python(file_path)
        return self._outline_generic(file_path)

    def _find_symbol(self, args: dict[str, object]) -> ToolExecutionResult:
        symbol_raw = args.get("symbol")
        if not isinstance(symbol_raw, str) or not symbol_raw.strip():
            return ToolExecutionResult(output="find_symbol requires a non-empty 'symbol'.", success=False)
        root = self._resolve_search_root(args.get("root", "."))
        path_glob = self._normalize_optional_str(args.get("path_glob")) or "**/*"
        max_results = self._parse_positive_int(args.get("max_results"), 100)
        pattern = re.compile(
            rf"^\s*(?:async\s+def|def|class|function|const|let|var|export\s+function|export\s+class)\s+{re.escape(symbol_raw)}\b|^\s*{re.escape(symbol_raw)}\s*[:=]",
            re.IGNORECASE,
        )
        return self._search_files(root, path_glob, pattern, max_results, definitions_only=True)

    def _find_references(self, args: dict[str, object]) -> ToolExecutionResult:
        symbol_raw = args.get("symbol")
        if not isinstance(symbol_raw, str) or not symbol_raw.strip():
            return ToolExecutionResult(output="find_references requires a non-empty 'symbol'.", success=False)
        root = self._resolve_search_root(args.get("root", "."))
        path_glob = self._normalize_optional_str(args.get("path_glob")) or "**/*"
        max_results = self._parse_positive_int(args.get("max_results"), 100)
        case_sensitive = bool(args.get("case_sensitive", True))
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(rf"\b{re.escape(symbol_raw)}\b", flags)
        return self._search_files(root, path_glob, pattern, max_results, definitions_only=False)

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

    def _edit(self, args: dict[str, object]) -> ToolExecutionResult:
        path_raw = args.get("path")
        old_text_raw = args.get("old_text")
        new_text_raw = args.get("new_text", "")
        replace_all = bool(args.get("replace_all", False))
        expected_occurrences_raw = args.get("expected_occurrences")

        if not isinstance(path_raw, str) or not path_raw.strip():
            return ToolExecutionResult(output="edit requires a non-empty 'path'.", success=False)
        if not isinstance(old_text_raw, str) or not old_text_raw:
            return ToolExecutionResult(output="edit requires a non-empty 'old_text'.", success=False)
        if not isinstance(new_text_raw, str):
            return ToolExecutionResult(output="edit requires 'new_text' as string.", success=False)

        file_path = self._resolve_path(path_raw)
        if not file_path.exists():
            return ToolExecutionResult(output=f"File not found: {file_path}", success=False)
        if file_path.is_dir():
            return ToolExecutionResult(output=f"Path is a directory: {file_path}", success=False)

        text = file_path.read_text(encoding="utf-8")
        occurrences = text.count(old_text_raw)
        if occurrences == 0:
            return ToolExecutionResult(output="edit could not find the requested text to replace.", success=False)

        if isinstance(expected_occurrences_raw, int) and expected_occurrences_raw >= 0 and occurrences != expected_occurrences_raw:
            return ToolExecutionResult(
                output=f"edit expected {expected_occurrences_raw} occurrences but found {occurrences}.",
                success=False,
            )

        if not replace_all and occurrences > 1 and expected_occurrences_raw is None:
            return ToolExecutionResult(
                output=f"edit found {occurrences} occurrences. Set replace_all=true or expected_occurrences explicitly.",
                success=False,
            )

        if replace_all:
            updated = text.replace(old_text_raw, new_text_raw)
            replaced = occurrences
        else:
            updated = text.replace(old_text_raw, new_text_raw, 1)
            replaced = 1

        file_path.write_text(updated, encoding="utf-8")
        return ToolExecutionResult(output=f"Edited {file_path} ({replaced} replacement{'s' if replaced != 1 else ''}).", success=True)

    def _apply_patch(self, args: dict[str, object]) -> ToolExecutionResult:
        patch_raw = args.get("patch")
        if not isinstance(patch_raw, str) or not patch_raw.strip():
            return ToolExecutionResult(output="apply_patch requires a non-empty 'patch'.", success=False)

        completed = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=self._config.workspace_root,
            input=patch_raw,
            capture_output=True,
            text=True,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        if not output.strip():
            output = "Patch applied successfully." if completed.returncode == 0 else "Patch failed with no output."
        return ToolExecutionResult(output=output, success=completed.returncode == 0)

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

    def _todowrite(self, args: dict[str, object]) -> ToolExecutionResult:
        action_raw = args.get("action", "list")
        action = action_raw.strip().lower() if isinstance(action_raw, str) and action_raw.strip() else "list"
        todos = self._load_session_todos()

        if action == "list":
            if not todos:
                return ToolExecutionResult(output="No todos.", success=True)
            return ToolExecutionResult(output=json.dumps(todos, ensure_ascii=False, indent=2), success=True)

        if action == "clear":
            self._save_session_todos([])
            return ToolExecutionResult(output="Cleared all session todos.", success=True)

        if action == "add":
            title = args.get("title")
            if not isinstance(title, str) or not title.strip():
                return ToolExecutionResult(output="todowrite add requires a non-empty 'title'.", success=False)
            todo_id = args.get("id")
            todo = {
                "id": str(todo_id).strip() if todo_id is not None and str(todo_id).strip() else datetime.now().strftime("todo-%Y%m%d-%H%M%S"),
                "title": title.strip(),
                "status": str(args.get("status", "pending")).strip() or "pending",
                "details": str(args.get("details", "")).strip(),
            }
            todos.append(todo)
            self._save_session_todos(todos)
            return ToolExecutionResult(output=json.dumps(todo, ensure_ascii=False, indent=2), success=True)

        todo_id = args.get("id")
        if not isinstance(todo_id, str) or not todo_id.strip():
            return ToolExecutionResult(output=f"todowrite {action} requires a non-empty 'id'.", success=False)

        index = next((i for i, item in enumerate(todos) if item.get("id") == todo_id), None)
        if index is None:
            return ToolExecutionResult(output=f"Todo not found: {todo_id}", success=False)

        if action == "remove":
            removed = todos.pop(index)
            self._save_session_todos(todos)
            return ToolExecutionResult(output=json.dumps(removed, ensure_ascii=False, indent=2), success=True)

        if action == "update":
            for key in ("title", "status", "details"):
                value = args.get(key)
                if isinstance(value, str):
                    todos[index][key] = value
            self._save_session_todos(todos)
            return ToolExecutionResult(output=json.dumps(todos[index], ensure_ascii=False, indent=2), success=True)

        return ToolExecutionResult(output=f"Unsupported todowrite action: {action}", success=False)

    def _skill_list(self, args: dict[str, object]) -> ToolExecutionResult:
        max_results = self._parse_positive_int(args.get("max_results"), 100)
        skills = self._discover_skills()
        if not skills:
            return ToolExecutionResult(output="No skills found.", success=True)
        lines = [f"{name}: {path}" for name, path in list(skills.items())[:max_results]]
        if len(skills) > max_results:
            lines.append(f"...[truncated {len(skills) - max_results} more skills]")
        return ToolExecutionResult(output="\n".join(lines), success=True)

    def _skill_load(self, args: dict[str, object]) -> ToolExecutionResult:
        name_raw = args.get("name")
        if not isinstance(name_raw, str) or not name_raw.strip():
            return ToolExecutionResult(output="skill_load requires a non-empty 'name'.", success=False)
        skills = self._discover_skills()
        lookup = self._normalize_skill_name(name_raw)
        skill_path = skills.get(lookup)
        if skill_path is None:
            return ToolExecutionResult(output=f"Skill not found: {name_raw}", success=False)
        content = skill_path.read_text(encoding="utf-8")
        max_chars = self._parse_positive_int(args.get("max_chars"), 8000)
        if len(content) > max_chars:
            content = content[:max_chars] + "\n...[truncated]"
        return ToolExecutionResult(output=f"Skill: {skill_path}\n\n{content}", success=True)

    def _plugin_list(self, args: dict[str, object]) -> ToolExecutionResult:
        if not self._plugin_tools:
            return ToolExecutionResult(output="No plugin tools configured.", success=True)
        lines = [
            f"{tool.name}: {tool.description} (approval={'yes' if tool.requires_approval else 'no'})"
            for tool in self._plugin_tools.values()
        ]
        return ToolExecutionResult(output="\n".join(lines), success=True)

    def _plugin_call(self, args: dict[str, object]) -> ToolExecutionResult:
        name_raw = args.get("name")
        if not isinstance(name_raw, str) or not name_raw.strip():
            return ToolExecutionResult(output="plugin_call requires a non-empty 'name'.", success=False)
        plugin = self._plugin_tools.get(name_raw.strip())
        if plugin is None:
            return ToolExecutionResult(output=f"Plugin not found: {name_raw}", success=False)

        payload = args.get("payload", {})
        stdin_text = json.dumps(payload, ensure_ascii=False)
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", plugin.command],
            cwd=self._config.workspace_root,
            input=stdin_text,
            capture_output=True,
            text=True,
            check=False,
        )
        output = (completed.stdout or "") + (completed.stderr or "")
        if not output.strip():
            output = f"Plugin exited with code {completed.returncode} and no output."
        return ToolExecutionResult(output=output, success=completed.returncode == 0)

    def _mcp_list_servers(self, args: dict[str, object]) -> ToolExecutionResult:
        if not self._mcp_servers:
            return ToolExecutionResult(output="No MCP servers configured.", success=True)
        lines = [
            f"{server.name}: {server.command} {' '.join(server.args)} (approval={'yes' if server.requires_approval else 'no'})".strip()
            for server in self._mcp_servers.values()
        ]
        return ToolExecutionResult(output="\n".join(lines), success=True)

    def _mcp_list_tools(self, args: dict[str, object]) -> ToolExecutionResult:
        server_name = args.get("server")
        max_results = self._parse_positive_int(args.get("max_results"), 200)
        if isinstance(server_name, str) and server_name.strip():
            server = self._mcp_servers.get(server_name.strip())
            if server is None:
                return ToolExecutionResult(output=f"MCP server not found: {server_name}", success=False)
            tools = self._mcp_request_tools(server)
            return ToolExecutionResult(output=self._render_mcp_tools({server.name: tools}, max_results), success=True)

        if not self._mcp_servers:
            return ToolExecutionResult(output="No MCP servers configured.", success=True)
        collected: dict[str, list[dict[str, object]]] = {}
        for server in self._mcp_servers.values():
            collected[server.name] = self._mcp_request_tools(server)
        return ToolExecutionResult(output=self._render_mcp_tools(collected, max_results), success=True)

    def _mcp_call_tool(self, args: dict[str, object]) -> ToolExecutionResult:
        server_name = args.get("server")
        tool_name = args.get("tool")
        if not isinstance(server_name, str) or not server_name.strip():
            return ToolExecutionResult(output="mcp_call_tool requires a non-empty 'server'.", success=False)
        if not isinstance(tool_name, str) or not tool_name.strip():
            return ToolExecutionResult(output="mcp_call_tool requires a non-empty 'tool'.", success=False)
        server = self._mcp_servers.get(server_name.strip())
        if server is None:
            return ToolExecutionResult(output=f"MCP server not found: {server_name}", success=False)

        arguments = args.get("arguments", {})
        if not isinstance(arguments, dict):
            return ToolExecutionResult(output="mcp_call_tool requires 'arguments' as an object.", success=False)
        result = self._mcp_call(server, tool_name.strip(), arguments)
        return ToolExecutionResult(output=self._render_mcp_call_result(result), success=not bool(result.get("isError")))

    def _webfetch(self, args: dict[str, object]) -> ToolExecutionResult:
        url_raw = args.get("url")
        if not isinstance(url_raw, str) or not url_raw.strip():
            return ToolExecutionResult(output="webfetch requires a non-empty 'url'.", success=False)

        max_chars_raw = args.get("max_chars", 8000)
        max_chars = 8000
        if isinstance(max_chars_raw, int) and max_chars_raw > 0:
            max_chars = max_chars_raw
        raw = bool(args.get("raw", False))

        final_url, status_code, content_type, text = self._fetch_url(url_raw)
        if not raw and "html" in content_type.lower():
            text = self._html_to_text(text)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[truncated]"
        header = f"URL: {final_url}\nStatus: {status_code}\nContent-Type: {content_type}\n"
        return ToolExecutionResult(output=f"{header}\n{text}", success=True)

    def _websearch(self, args: dict[str, object]) -> ToolExecutionResult:
        query_raw = args.get("query")
        if not isinstance(query_raw, str) or not query_raw.strip():
            return ToolExecutionResult(output="websearch requires a non-empty 'query'.", success=False)

        max_results_raw = args.get("max_results", 5)
        max_results = 5
        if isinstance(max_results_raw, int) and max_results_raw > 0:
            max_results = max_results_raw

        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query_raw)}"
        _, _, _, html = self._fetch_url(url)
        results = self._parse_duckduckgo_results(html, max_results)
        if not results:
            return ToolExecutionResult(output="No search results found.", success=True)
        return ToolExecutionResult(output="\n\n".join(results), success=True)

    def _extract_links(self, args: dict[str, object]) -> ToolExecutionResult:
        url_raw = args.get("url")
        if not isinstance(url_raw, str) or not url_raw.strip():
            return ToolExecutionResult(output="extract_links requires a non-empty 'url'.", success=False)

        same_domain_only = bool(args.get("same_domain_only", True))
        max_results_raw = args.get("max_results", 100)
        max_results = 100
        if isinstance(max_results_raw, int) and max_results_raw > 0:
            max_results = max_results_raw

        final_url, _, _, html = self._fetch_url(url_raw)
        links = self._extract_links_from_html(final_url, html, same_domain_only=same_domain_only, max_results=max_results)
        if not links:
            return ToolExecutionResult(output="No links found.", success=True)
        lines = []
        for index, (href, text) in enumerate(links, start=1):
            line = f"{index}. {href}"
            if text:
                line = f"{line}\n   {text}"
            lines.append(line)
        return ToolExecutionResult(output="\n".join(lines), success=True)

    def _crawl_site(self, args: dict[str, object]) -> ToolExecutionResult:
        start_url = args.get("start_url")
        if not isinstance(start_url, str) or not start_url.strip():
            return ToolExecutionResult(output="crawl_site requires a non-empty 'start_url'.", success=False)

        max_pages_raw = args.get("max_pages", 5)
        max_pages = 5
        if isinstance(max_pages_raw, int) and max_pages_raw > 0:
            max_pages = max_pages_raw
        same_domain_only = bool(args.get("same_domain_only", True))
        max_chars_per_page_raw = args.get("max_chars_per_page", 400)
        max_chars_per_page = 400
        if isinstance(max_chars_per_page_raw, int) and max_chars_per_page_raw > 0:
            max_chars_per_page = max_chars_per_page_raw

        queue = [start_url]
        visited: set[str] = set()
        reports: list[str] = []

        while queue and len(visited) < max_pages:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            try:
                final_url, status_code, content_type, html = self._fetch_url(current)
            except OSError as error:
                reports.append(f"URL: {current}\nError: {error}")
                continue

            text = self._html_to_text(html)
            title_match = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
            title = self._html_to_text(title_match.group(1)) if title_match else ""
            summary = text[:max_chars_per_page].strip()
            report = f"URL: {final_url}\nStatus: {status_code}\nContent-Type: {content_type}"
            if title:
                report = f"{report}\nTitle: {title}"
            if summary:
                report = f"{report}\nSummary: {summary}"
            reports.append(report)

            for href, _ in self._extract_links_from_html(final_url, html, same_domain_only=same_domain_only, max_results=200):
                if href not in visited and href not in queue and len(visited) + len(queue) < max_pages * 4:
                    queue.append(href)

        if not reports:
            return ToolExecutionResult(output="No pages crawled.", success=True)
        return ToolExecutionResult(output="\n\n---\n\n".join(reports), success=True)

    def _resolve_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = (self._config.workspace_root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        return candidate

    def _approval_target_path(self, name: str, args: dict[str, object]) -> Path | None:
        if name == "read_file":
            raw_path = args.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                return self._resolve_path(raw_path)
            return None
        if name == "list_dir":
            raw_path = args.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                return self._resolve_path(raw_path)
            return self._config.workspace_root.resolve()
        if name == "find_path":
            raw_path = args.get("root")
            if isinstance(raw_path, str) and raw_path.strip():
                return self._resolve_path(raw_path)
            return self._config.workspace_root.resolve()
        if name in {"outline", "find_symbol", "find_references"}:
            raw_path = args.get("path") if name == "outline" else args.get("root")
            if isinstance(raw_path, str) and raw_path.strip():
                return self._resolve_path(raw_path)
            return self._config.workspace_root.resolve()
        if name == "grep":
            raw_path = args.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                return self._resolve_path(raw_path)
            return self._config.workspace_root.resolve()
        if name == "glob":
            base_path = args.get("base_path")
            if isinstance(base_path, str) and base_path.strip():
                return self._resolve_path(base_path)
            pattern = args.get("pattern")
            if isinstance(pattern, str) and Path(pattern).is_absolute():
                prefix = re.split(r"[*?\[]", pattern, maxsplit=1)[0]
                if prefix:
                    return Path(prefix).expanduser().resolve()
            return self._config.workspace_root.resolve()
        return None

    def _is_outside_workspace(self, candidate: Path) -> bool:
        workspace = self._config.workspace_root.resolve()
        try:
            candidate.relative_to(workspace)
        except ValueError:
            return True
        return False

    def _fetch_url(self, url: str) -> tuple[str, int, str, str]:
        request = Request(url, headers={"User-Agent": "local-harness/0.1"})
        with urlopen(request, timeout=20) as response:
            final_url = response.geturl()
            status_code = getattr(response, "status", 200)
            content_type = response.headers.get("Content-Type", "unknown")
            charset = response.headers.get_content_charset() or "utf-8"
            body = response.read().decode(charset, errors="replace")
        return final_url, status_code, content_type, body

    def _html_to_text(self, html: str) -> str:
        stripped = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
        stripped = re.sub(r"(?i)<br\s*/?>", "\n", stripped)
        stripped = re.sub(r"(?i)</p\s*>", "\n\n", stripped)
        stripped = re.sub(r"(?s)<[^>]+>", " ", stripped)
        stripped = unescape(stripped)
        stripped = re.sub(r"\r", "", stripped)
        stripped = re.sub(r"\n[ \t]+", "\n", stripped)
        stripped = re.sub(r"[ \t]{2,}", " ", stripped)
        stripped = re.sub(r"\n{3,}", "\n\n", stripped)
        return stripped.strip()

    def _parse_duckduckgo_results(self, html: str, max_results: int) -> list[str]:
        pattern = re.compile(
            r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>(?P<body>.*?)(?=<a[^>]*class="result__a"|$)',
            re.DOTALL,
        )
        results: list[str] = []
        for index, match in enumerate(pattern.finditer(html), start=1):
            href = unescape(match.group("href"))
            title = self._html_to_text(match.group("title"))
            snippet_match = re.search(r'<a[^>]*class="result__snippet"[^>]*>(?P<snippet>.*?)</a>', match.group("body"), re.DOTALL)
            if snippet_match is None:
                snippet_match = re.search(r'<div[^>]*class="result__snippet"[^>]*>(?P<snippet>.*?)</div>', match.group("body"), re.DOTALL)
            snippet = self._html_to_text(snippet_match.group("snippet")) if snippet_match else ""
            parsed = urlparse(href)
            if parsed.netloc.endswith("duckduckgo.com"):
                uddg = parse_qs(parsed.query).get("uddg")
                if uddg:
                    href = uddg[0]
            entry = f"{index}. {title}\n{href}"
            if snippet:
                entry = f"{entry}\n{snippet}"
            results.append(entry)
            if len(results) >= max_results:
                break
        return results

    def _extract_links_from_html(
        self,
        base_url: str,
        html: str,
        *,
        same_domain_only: bool,
        max_results: int,
    ) -> list[tuple[str, str]]:
        pattern = re.compile(r'<a[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<label>.*?)</a>', re.DOTALL | re.IGNORECASE)
        base_host = urlparse(base_url).netloc.lower()
        links: list[tuple[str, str]] = []
        seen: set[str] = set()
        for match in pattern.finditer(html):
            href = unescape(match.group("href")).strip()
            if not href or href.startswith("#") or href.startswith("javascript:") or href.startswith("mailto:"):
                continue
            absolute = urljoin(base_url, href)
            parsed = urlparse(absolute)
            if parsed.scheme not in {"http", "https"}:
                continue
            if same_domain_only and parsed.netloc.lower() != base_host:
                continue
            normalized = parsed._replace(fragment="").geturl()
            if normalized in seen:
                continue
            seen.add(normalized)
            label = self._html_to_text(match.group("label"))
            links.append((normalized, label))
            if len(links) >= max_results:
                break
        return links

    def _session_todo_file(self) -> Path:
        self._config.session_dir.mkdir(parents=True, exist_ok=True)
        return self._config.session_dir / "todos.json"

    def _load_session_todos(self) -> list[dict[str, str]]:
        path = self._session_todo_file()
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        return [item for item in data if isinstance(item, dict)]

    def _save_session_todos(self, todos: list[dict[str, str]]) -> None:
        path = self._session_todo_file()
        path.write_text(json.dumps(todos, ensure_ascii=False, indent=2), encoding="utf-8")

    def _mcp_request_tools(self, server: MCPServerConfig) -> list[dict[str, object]]:
        with self._mcp_session(server) as session:
            result = session.request("tools/list", {})
        tools = result.get("tools", [])
        if not isinstance(tools, list):
            return []
        return [tool for tool in tools if isinstance(tool, dict)]

    def _mcp_call(self, server: MCPServerConfig, tool_name: str, arguments: dict[str, object]) -> dict[str, object]:
        with self._mcp_session(server) as session:
            result = session.request("tools/call", {"name": tool_name, "arguments": arguments})
        if isinstance(result, dict):
            return result
        return {"content": [{"type": "text", "text": str(result)}]}

    def _outline_python(self, file_path: Path) -> ToolExecutionResult:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        lines: list[str] = []

        def visit(body: list[ast.stmt], indent: int) -> None:
            prefix = "  " * indent
            for node in body:
                if isinstance(node, ast.ClassDef):
                    lines.append(f"{prefix}class {node.name} @ line {node.lineno}")
                    visit(node.body, indent + 1)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    label = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                    lines.append(f"{prefix}{label} {node.name} @ line {node.lineno}")

        visit(tree.body, 0)
        if not lines:
            return ToolExecutionResult(output="No outline entries found.", success=True)
        return ToolExecutionResult(output="\n".join(lines), success=True)

    def _outline_generic(self, file_path: Path) -> ToolExecutionResult:
        patterns = [
            re.compile(r"^\s*(class|function)\s+([A-Za-z_][A-Za-z0-9_]*)"),
            re.compile(r"^\s*(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)\s*=>"),
            re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:async\s*)?\("),
        ]
        lines: list[str] = []
        for line_number, line in enumerate(file_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            for pattern in patterns:
                match = pattern.search(line)
                if match:
                    name = match.group(2) if match.lastindex and match.lastindex >= 2 else match.group(1)
                    lines.append(f"{name} @ line {line_number}")
                    break
        if not lines:
            return ToolExecutionResult(output="No outline entries found.", success=True)
        return ToolExecutionResult(output="\n".join(lines), success=True)

    def _resolve_search_root(self, raw_root: object) -> Path:
        if isinstance(raw_root, str) and raw_root.strip():
            root = self._resolve_path(raw_root)
        else:
            root = self._config.workspace_root.resolve()
        return root

    def _search_files(
        self,
        root: Path,
        path_glob: str,
        pattern: re.Pattern[str],
        max_results: int,
        *,
        definitions_only: bool,
    ) -> ToolExecutionResult:
        if not root.exists():
            return ToolExecutionResult(output=f"Path not found: {root}", success=False)
        if root.is_file():
            files = [root]
        else:
            files = [path for path in root.rglob(path_glob) if path.is_file()]

        matches: list[str] = []
        for file_path in files:
            try:
                lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for line_number, line in enumerate(lines, start=1):
                if not pattern.search(line):
                    continue
                if definitions_only and "TODO" in line:
                    continue
                matches.append(f"{file_path}:{line_number}: {line.strip()}")
                if len(matches) >= max_results:
                    matches.append("...[truncated]")
                    return ToolExecutionResult(output="\n".join(matches), success=True)
        if not matches:
            return ToolExecutionResult(output="No matches found.", success=True)
        return ToolExecutionResult(output="\n".join(matches), success=True)

    def _normalize_optional_str(self, value: object) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _parse_positive_int(self, value: object, fallback: int) -> int:
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str) and value.isdigit():
            parsed = int(value)
            if parsed > 0:
                return parsed
        return fallback

    def _discover_skills(self) -> dict[str, Path]:
        skills: dict[str, Path] = {}
        for base in self._config.skill_dirs:
            expanded = base.expanduser()
            if not expanded.exists():
                continue
            for pattern in ("**/skill.md", "**/*.skill.md", "**/*.skill.txt", "**/*.skill"):
                for path in expanded.glob(pattern):
                    if not path.is_file():
                        continue
                    key = self._skill_key(path)
                    skills.setdefault(key, path.resolve())
        return dict(sorted(skills.items()))

    def _skill_key(self, path: Path) -> str:
        if path.name.lower() == "skill.md":
            return self._normalize_skill_name(path.parent.name)
        name = self._normalize_skill_name(path.stem)
        if name.endswith(".skill"):
            name = name[:-6]
        return name

    def _normalize_skill_name(self, value: str) -> str:
        normalized = value.strip().lower()
        normalized = re.sub(r"^[^a-z0-9]+", "", normalized)
        return normalized

    def _render_mcp_tools(self, grouped_tools: dict[str, list[dict[str, object]]], max_results: int) -> str:
        lines: list[str] = []
        count = 0
        for server_name, tools in grouped_tools.items():
            lines.append(f"[{server_name}]")
            for tool in tools:
                name = str(tool.get("name", "")).strip() or "<unnamed>"
                description = str(tool.get("description", "")).strip()
                line = f"- {name}"
                if description:
                    line = f"{line}: {description}"
                lines.append(line)
                count += 1
                if count >= max_results:
                    lines.append("...[truncated]")
                    return "\n".join(lines)
        return "\n".join(lines) if lines else "No MCP tools found."

    def _render_mcp_call_result(self, result: dict[str, object]) -> str:
        content = result.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue
                item_type = str(item.get("type", "")).strip()
                if item_type == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False, indent=2))
            rendered = "\n\n".join(part for part in parts if part.strip())
            if rendered:
                return rendered
        structured = result.get("structuredContent")
        if structured is not None:
            return json.dumps(structured, ensure_ascii=False, indent=2)
        return json.dumps(result, ensure_ascii=False, indent=2)

    def _mcp_session(self, server: MCPServerConfig) -> "_MCPSession":
        return _MCPSession(server, self._config.workspace_root)


class _MCPSession:
    def __init__(self, server: MCPServerConfig, workspace_root: Path) -> None:
        self._server = server
        self._workspace_root = workspace_root
        self._process: subprocess.Popen[bytes] | None = None
        self._request_id = 0

    def __enter__(self) -> "_MCPSession":
        env = os.environ.copy()
        env.update(self._server.env)
        command = [self._server.command, *self._server.args]
        self._process = subprocess.Popen(
            command,
            cwd=str((self._server.cwd or self._workspace_root).resolve()),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "local-harness", "version": "0.1.0"},
            },
        )
        self.notify("notifications/initialized", {})
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._process is None:
            return
        if self._process.stdin:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        try:
            self._process.terminate()
            self._process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._process.kill()
            except OSError:
                pass

    def notify(self, method: str, params: dict[str, object]) -> None:
        self._write_message({"jsonrpc": "2.0", "method": method, "params": params})

    def request(self, method: str, params: dict[str, object]) -> dict[str, object]:
        self._request_id += 1
        request_id = self._request_id
        self._write_message({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        deadline = monotonic() + 15.0
        while True:
            message = self._read_message_with_timeout(max(0.1, deadline - monotonic()))
            if message.get("id") != request_id:
                continue
            error = message.get("error")
            if isinstance(error, dict):
                raise RuntimeError(f"{method} failed: {error.get('message', 'Unknown MCP error')}")
            result = message.get("result")
            if isinstance(result, dict):
                return result
            if result is None:
                return {}
            return {"value": result}

    def _write_message(self, payload: dict[str, object]) -> None:
        if self._process is None or self._process.stdin is None:
            raise RuntimeError("MCP process is not running.")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self._process.stdin.write(header)
        self._process.stdin.write(body)
        self._process.stdin.flush()

    def _read_message_with_timeout(self, timeout_seconds: float) -> dict[str, object]:
        holder: dict[str, object] = {}
        error_holder: dict[str, BaseException] = {}

        def runner() -> None:
            try:
                holder["message"] = self._read_message()
            except BaseException as exc:  # pragma: no cover - forwarded below
                error_holder["error"] = exc

        thread = Thread(target=runner, daemon=True)
        thread.start()
        thread.join(timeout=max(0.1, timeout_seconds))
        if thread.is_alive():
            raise TimeoutError(f"MCP server '{self._server.name}' did not respond in time.")
        if "error" in error_holder:
            raise error_holder["error"]
        message = holder.get("message")
        if isinstance(message, dict):
            return message
        raise RuntimeError(f"MCP server '{self._server.name}' returned an invalid response.")

    def _read_message(self) -> dict[str, object]:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("MCP process is not running.")
        headers: dict[str, str] = {}
        while True:
            raw_line = self._process.stdout.readline()
            if not raw_line:
                raise RuntimeError(f"MCP server '{self._server.name}' closed the stream.{self._read_stderr()}")
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                break
            key, _, value = line.partition(":")
            headers[key.lower().strip()] = value.strip()
        length_value = headers.get("content-length")
        if not length_value or not length_value.isdigit():
            raise RuntimeError(f"MCP server '{self._server.name}' sent a response without Content-Length.")
        payload = self._process.stdout.read(int(length_value))
        if not payload:
            raise RuntimeError(f"MCP server '{self._server.name}' returned an empty response body.")
        message = json.loads(payload.decode("utf-8"))
        if not isinstance(message, dict):
            raise RuntimeError(f"MCP server '{self._server.name}' returned non-object JSON.")
        return message

    def _read_stderr(self) -> str:
        if self._process is None or self._process.stderr is None:
            return ""
        try:
            payload = self._process.stderr.read1(4096)
        except OSError:
            return ""
        if not payload:
            return ""
        text = payload.decode("utf-8", errors="replace").strip()
        return f" stderr: {text}" if text else ""

