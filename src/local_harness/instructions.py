from pathlib import Path


def load_instruction_bundle(paths: list[Path]) -> str:
    sections: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        sections.append(f"## Source: {path}\n{text}")
    return "\n\n".join(sections)
