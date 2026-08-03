from dataclasses import dataclass
from pathlib import Path
import os
import tomllib


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = Path.home() / ".my-harness" / "config.toml"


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
    instruction_files: list[Path]
    session_dir: Path
    workspace_root: Path


def _default_instruction_files() -> list[Path]:
    return [
        REPO_ROOT / "QWEN.md",
        REPO_ROOT / "python_rules" / "py_rules.txt",
    ]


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
        os.getenv("MY_HARNESS_ALLOW_SHELL", config_data.get("allow_shell", False)),
        False,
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

    instruction_paths: list[Path]
    config_instruction_files = config_data.get("instruction_files")
    if isinstance(config_instruction_files, list) and config_instruction_files:
        instruction_paths = [Path(str(item)) for item in config_instruction_files]
    else:
        instruction_paths = _default_instruction_files()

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
        instruction_files=instruction_paths,
        session_dir=session_dir,
        workspace_root=workspace_root,
    )
