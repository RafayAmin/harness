# Local Harness

Local-first coding harness for Ollama models with:
- live thinking stream
- live tool activity feed
- OpenCode-style split-pane terminal UX
- no cloud provider fallback
- always-on universal rules plus conditional language-specific rules

## Quick start (Windows PowerShell)

```powershell
cd D:\personal_projects\ai_bot\harness
.\run-harness.ps1
```

## Manual start

```powershell
cd D:\personal_projects\ai_bot\harness
py -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m local_harness
```

## Commands in the app

- `/exit` to quit
- `/history` to show current session log file
- `/tools` to show tool list and approval behavior
- `/model` or `/model qwen3:8b` to view/switch model
- `/reset` to clear in-memory conversation context (helps first-token latency if context grows)
- `/benchmark [prompt]` to measure first-token and total latency
- `/approve` or `/deny` when protected tools request approval
- press `Esc` twice to interrupt the current run

Approval behavior:
- `list_dir` and `find_path` inside the configured workspace run directly
- `list_dir` and `find_path` outside the workspace require approval
- `outline`, `find_symbol`, and `find_references` inside the configured workspace run directly
- `outline`, `find_symbol`, and `find_references` outside the workspace require approval
- `read_file` inside the configured workspace runs directly
- `read_file` outside the workspace requires approval
- `glob` and `grep` inside the configured workspace run directly
- `glob` and `grep` outside the workspace require approval
- `edit` always requires approval
- `write_file` always requires approval
- `apply_patch` always requires approval
- `todowrite` stores lightweight session todos without touching project files
- `question` lets the harness pause and ask for more input through the prompt
- `skill_list` and `skill_load` read local skill files discovered from configured skill directories
- `plugin_list` and `plugin_call` expose locally configured plugin commands
- `mcp_list_servers`, `mcp_list_tools`, and `mcp_call_tool` bridge to configured stdio MCP servers
- `mcp_call_tool` follows each server's `requires_approval` setting
- `run_shell` always requires approval
- `webfetch` always requires approval
- `websearch` always requires approval
- `extract_links` always requires approval
- `crawl_site` always requires approval

## Config

Default config path:

`%USERPROFILE%\.my-harness\config.toml`

Copy and edit [config.example.toml](D:/personal_projects/ai_bot/harness/config.example.toml).

Local skills/plugins:
- `skill_list` / `skill_load` scan `skill_dirs` for `skill.md`, `*.skill.md`, `*.skill.txt`, and `*.skill`
- `plugin_call` executes commands defined in `plugin_tools`
- `mcp_call_tool` launches configured stdio servers from `mcp_servers`, initializes them, lists tools, and calls a selected tool

Rule loading behavior:
- universal rules are loaded on every turn
- language-specific rules are preloaded once, compacted to fit the context budget, and only activated when the turn clearly requests that language or a touched file matches it
- by default, [QWEN.md](D:/personal_projects/ai_bot/QWEN.md) is universal and [py_rules.txt](D:/personal_projects/ai_bot/python_rules/py_rules.txt) activates only for Python-related turns/files

## CLI latency check

```powershell
.\.venv\Scripts\python -m local_harness --benchmark "Say hello in one sentence."
```

You can lower first-token latency with a smaller context window:

```powershell
.\.venv\Scripts\python -m local_harness --num-ctx 2048
```

