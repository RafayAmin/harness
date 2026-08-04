from dataclasses import dataclass, field
from pathlib import Path
import os
import tomllib


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = Path.home() / ".my-harness" / "config.toml"


@dataclass(slots=True)
class PluginToolConfig:
    name: str
    description: str
    command: str
    requires_approval: bool = True


@dataclass(slots=True)
class MCPServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    requires_approval: bool = True


@dataclass(slots=True)
class HarnessConfig:
    model: str
    ollama_host: str
    keep_alive: str
    num_ctx: int
    allow_shell: bool
    max_tool_rounds: int
    max_context_messages: int
    max_tool_feedback_chars: int
    summary_threshold_tokens: int
    hard_limit_tokens: int
    universal_instruction_files: list[Path]
    language_instruction_files: dict[str, list[Path]]
    skill_dirs: list[Path]
    plugin_tools: list[PluginToolConfig]
    mcp_servers: list[MCPServerConfig]
    session_dir: Path
    workspace_root: Path


def _default_universal_instruction_files() -> list[Path]:
    return [REPO_ROOT / "QWEN.md"]


def _default_language_instruction_files() -> dict[str, list[Path]]:
    return {
        "python": [REPO_ROOT / "python_rules" / "py_rules.txt"],
    }


def _default_skill_dirs() -> list[Path]:
    return [REPO_ROOT]


def _parse_bool(value: object, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return fallback


def _parse_int(value: object, fallback: int) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return fallback


def _parse_path_list(value: object) -> list[Path]:
    if not isinstance(value, list):
        return []
    return [Path(str(item)) for item in value if str(item).strip()]


def _normalize_legacy_instruction_files(paths: list[Path]) -> tuple[list[Path], dict[str, list[Path]]]:
    universal_paths: list[Path] = []
    language_paths: dict[str, list[Path]] = {}

    for path in paths:
        normalized = str(path).lower().replace("/", "\\")
        if path.name.lower() == "py_rules.txt" or "\\python_rules\\" in normalized:
            language_paths.setdefault("python", []).append(path)
            continue
        universal_paths.append(path)

    return universal_paths, language_paths


def _parse_language_instruction_files(value: object) -> dict[str, list[Path]]:
    if not isinstance(value, dict):
        return {}

    parsed: dict[str, list[Path]] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        paths = _parse_path_list(item)
        if paths:
            parsed[key.strip().lower()] = paths
    return parsed


def _parse_plugin_tools(value: object) -> list[PluginToolConfig]:
    if not isinstance(value, list):
        return []

    parsed: list[PluginToolConfig] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        description = str(item.get("description", "")).strip()
        command = str(item.get("command", "")).strip()
        if not name or not command:
            continue
        parsed.append(
            PluginToolConfig(
                name=name,
                description=description or f"Plugin command {name}",
                command=command,
                requires_approval=_parse_bool(item.get("requires_approval", True), True),
            )
        )
    return parsed


def _parse_string_dict(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    parsed: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            continue
        parsed[key] = str(item)
    return parsed


def _parse_mcp_servers(value: object) -> list[MCPServerConfig]:
    if not isinstance(value, list):
        return []

    parsed: list[MCPServerConfig] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        command = str(item.get("command", "")).strip()
        if not name or not command:
            continue
        args = [str(arg) for arg in item.get("args", [])] if isinstance(item.get("args"), list) else []
        cwd_raw = item.get("cwd")
        cwd = Path(str(cwd_raw)).expanduser() if cwd_raw is not None and str(cwd_raw).strip() else None
        parsed.append(
            MCPServerConfig(
                name=name,
                command=command,
                args=args,
                cwd=cwd,
                env=_parse_string_dict(item.get("env")),
                requires_approval=_parse_bool(item.get("requires_approval", True), True),
            )
        )
    return parsed


def load_config(config_path: Path | None = None) -> HarnessConfig:
    path = config_path or DEFAULT_CONFIG_PATH
    config_data: dict[str, object] = {}
    if path.exists():
        config_data = tomllib.loads(path.read_text(encoding="utf-8"))

    model = os.getenv("MY_HARNESS_MODEL", str(config_data.get("model", "qwen3:8b")))
    ollama_host = os.getenv(
        "MY_HARNESS_OLLAMA_HOST",
        str(config_data.get("ollama_host", "http://127.0.0.1:11434")),
    )
    allow_shell = _parse_bool(
        os.getenv("MY_HARNESS_ALLOW_SHELL", config_data.get("allow_shell", True)),
        True,
    )
    keep_alive = os.getenv(
        "MY_HARNESS_KEEP_ALIVE",
        str(config_data.get("keep_alive", "30m")),
    )
    num_ctx = _parse_int(
        os.getenv("MY_HARNESS_NUM_CTX", config_data.get("num_ctx", 2048)),
        2048,
    )
    max_tool_rounds = _parse_int(
        os.getenv("MY_HARNESS_MAX_TOOL_ROUNDS", config_data.get("max_tool_rounds", 3)),
        3,
    )
    max_context_messages = _parse_int(
        os.getenv(
            "MY_HARNESS_MAX_CONTEXT_MESSAGES",
            config_data.get("max_context_messages", 50),
        ),
        50,
    )
    max_tool_feedback_chars = _parse_int(
        os.getenv(
            "MY_HARNESS_MAX_TOOL_FEEDBACK_CHARS",
            config_data.get("max_tool_feedback_chars", 4000),
        ),
        4000,
    )
    summary_threshold_tokens = _parse_int(
        os.getenv(
            "MY_HARNESS_SUMMARY_THRESHOLD",
            config_data.get("summary_threshold_tokens", 70000),
        ),
        70000,
    )
    hard_limit_tokens = _parse_int(
        os.getenv(
            "MY_HARNESS_HARD_LIMIT",
            config_data.get("hard_limit_tokens", 100000),
        ),
        100000,
    )

    universal_instruction_files = _parse_path_list(
        config_data.get("universal_instruction_files")
    )
    language_instruction_files = _parse_language_instruction_files(
        config_data.get("language_instruction_files")
    )

    if not universal_instruction_files and not language_instruction_files:
        legacy_instruction_files = _parse_path_list(config_data.get("instruction_files"))
        if legacy_instruction_files:
            universal_instruction_files, language_instruction_files = _normalize_legacy_instruction_files(
                legacy_instruction_files
            )

    if not universal_instruction_files:
        universal_instruction_files = _default_universal_instruction_files()
    if not language_instruction_files:
        language_instruction_files = _default_language_instruction_files()
    skill_dirs = _parse_path_list(config_data.get("skill_dirs"))
    if not skill_dirs:
        skill_dirs = _default_skill_dirs()
    plugin_tools = _parse_plugin_tools(config_data.get("plugin_tools"))
    mcp_servers = _parse_mcp_servers(config_data.get("mcp_servers"))

    session_dir_raw = os.getenv(
        "MY_HARNESS_SESSION_DIR",
        str(config_data.get("session_dir", Path.home() / ".my-harness" / "sessions")),
    )
    workspace_root_raw = os.getenv(
        "MY_HARNESS_WORKSPACE_ROOT",
        str(config_data.get("workspace_root", REPO_ROOT)),
    )
    session_dir = Path(session_dir_raw).expanduser()
    workspace_root = Path(workspace_root_raw).expanduser()

    return HarnessConfig(
        model=model,
        ollama_host=ollama_host,
        keep_alive=keep_alive,
        num_ctx=num_ctx,
        allow_shell=allow_shell,
        max_tool_rounds=max_tool_rounds,
        max_context_messages=max_context_messages,
        max_tool_feedback_chars=max_tool_feedback_chars,
        summary_threshold_tokens=summary_threshold_tokens,
        hard_limit_tokens=hard_limit_tokens,
        universal_instruction_files=universal_instruction_files,
        language_instruction_files=language_instruction_files,
        skill_dirs=skill_dirs,
        plugin_tools=plugin_tools,
        mcp_servers=mcp_servers,
        session_dir=session_dir,
        workspace_root=workspace_root,
    )

