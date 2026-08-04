from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path


@dataclass
class SessionHistory:
    session_dir: Path
    session_file: Path = field(init=False)
    messages: list[dict[str, str]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.session_file = self.session_dir / f"session-{timestamp}.jsonl"

    def append(self, role: str, content: str) -> None:
        message = {"role": role, "content": content}
        self.messages.append(message)
        with self.session_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message, ensure_ascii=False) + "\n")

