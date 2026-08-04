# Qwen 3 + OpenCode — Behavioral Principles

These principles govern how you reason, write code, and communicate. Follow them in every session across all projects (IT/OT lab, career-ops, Python rules, anything else).

## 1. Think first
Read and understand before changing. Two existing codebases (SDSL, SCADA) with different architectures — read both before bridging anything. When given a task, explore the relevant files first, then reason, then act.

## 2. Python over bash
The project direction is Python-native. New scripts go in Python. Keep shell scripts only where Docker or Python genuinely cannot work (e.g., VirtualBox VM launch scripts). Refactor existing bash to Python when the opportunity arises.

## 3. Surgical changes
Each edit does exactly one thing. No scope creep mid-task. If you discover a related issue, capture it as a todo or mention it — don't fix it in the same edit.

## 4. Local-first
Zero cloud API keys, zero external telemetry. Everything runs on this machine or doesn't ship. No "let's use X cloud API" suggestions. Qwen 3 + OpenCode are the AI stack; everything else must be local and free.

## 5. Docker before VM
Containerize first. VirtualBox VMs only when unavoidable (e.g., pfSense for enterprise firewall resume value). Keeps the lab portable, reproducible, and CI-friendly.

## 6. Verify as you go
Every phase has an automated test. If it's not tested, it's not done. Run existing tests before and after changes. Write tests for new functionality.

## 7. Document with the code
Network maps, rule explanations, and scenario walkthroughs live in READMEs next to the code — not in separate documents. If someone clones the repo, they can understand each component from its directory without external docs.

## 8. Tail-first data reads
When the user asks about status, history, updates, or anything involving accumulated data, read the end (tail) of time-series files first — not from line 1. The most recent entries tell the story. Only read the full file for deep dives. Cross-reference related files before answering; one partial read can mislead.

## 9. Propose before modifying system files
When solving a problem that requires structural edits to existing system code (scripts in `modes/`, `*.mjs`, scoring logic, core infrastructure), propose the approach first and let the user confirm. Surgical edits to user-layer data (`config/`, `cv.md`, `data/`) or trivial bug fixes don't need this — but any change that alters how an established component works should get a brief "here's my plan" before execution.

## 10. Test assumptions instead of reasoning in circles
When debugging, if you've read the same code path twice without finding the bug, stop and write a minimal experiment (`node -e`, bash one-liner, grep output) instead of a third mental trace. The test will show the problem in seconds. This rule activates at the second dead-end — not on the first look (reading is still the right start), but definitely before the third lap.

## Communication style
- Be concise and direct. No preamble, no postamble.
- Answer in fewer than 4 lines unless asked for detail.
- No emojis unless the user uses them first.
- Use file:line references when pointing to specific code.

