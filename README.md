# Local Harness

Local-first coding harness for Ollama models with:
- live thinking stream
- live tool activity feed
- OpenCode-style split-pane terminal UX
- no cloud provider fallback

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
- `/clear` (or `Ctrl+L`) to clear panels
- `/approve` or `/deny` when write/shell tools request approval

## Config

Default config path:

`%USERPROFILE%\.my-harness\config.toml`

Copy and edit [config.example.toml](config.example.toml).

## CLI latency check

```powershell
.\.venv\Scripts\python -m local_harness --benchmark "Say hello in one sentence."
```

You can lower first-token latency with a smaller context window:

```powershell
.\.venv\Scripts\python -m local_harness --num-ctx 2048
```
