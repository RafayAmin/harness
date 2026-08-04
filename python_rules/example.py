"""Example module following py_rules.txt conventions."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config(path: Path) -> dict:
    """Load configuration from a JSON file."""
    if not path.exists():
        logger.warning("Config file %s not found, using defaults", path)
        return {}

    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse config %s: %s", path, exc)
        return {}


def analyze_items(items: list[str]) -> dict[str, int]:
    """Count occurrences of each item."""
    counts = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts


def main() -> None:
    """Entry point."""
    config = load_config(Path("config.json"))
    items = config.get("items", [])
    result = analyze_items(items)
    logger.info("Analysis complete: %d unique items", len(result))


if __name__ == "__main__":
    main()

