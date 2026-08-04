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


def load_instruction_bundles(path_map: dict[str, list[Path]]) -> dict[str, str]:
    bundles: dict[str, str] = {}
    for name, paths in path_map.items():
        bundle = load_instruction_bundle(paths)
        if bundle:
            bundles[name] = bundle
    return bundles


def condense_instruction_bundle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text

    selected: list[str] = []
    used = 0
    last_blank = True

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            if selected and not last_blank:
                selected.append("")
                used += 1
                last_blank = True
            continue

        keep = stripped.startswith("#") or stripped.startswith("- ") or stripped[:2].isdigit()
        if not keep:
            continue

        addition = len(line) + 1
        if selected and used + addition > max_chars:
            break
        selected.append(line)
        used += addition
        last_blank = False

    condensed = "\n".join(selected).strip()
    if not condensed:
        condensed = text[: max(0, max_chars - 16)].rstrip()
    if len(condensed) < len(text):
        condensed = f"{condensed}\n\n[truncated for context budget]"
    return condensed

