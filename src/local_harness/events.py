from dataclasses import dataclass, field


@dataclass(slots=True)
class ThinkingDelta:
    content: str


@dataclass(slots=True)
class TextDelta:
    content: str


@dataclass(slots=True)
class ToolCall:
    name: str
    args: dict[str, object]


@dataclass(slots=True)
class ToolResult:
    name: str
    output: str
    success: bool


@dataclass(slots=True)
class Status:
    content: str


@dataclass(slots=True)
class WarmupStatus:
    state: str   # "warming_up" | "ready" | "failed"
    detail: str = field(default="")


@dataclass(slots=True)
class ContextSummary:
    summary: str
    tokens_before: int
    tokens_after: int

