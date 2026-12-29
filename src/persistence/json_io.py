"""Atomic, strict JSON output for reproducible experiment manifests."""
import json
from pathlib import Path


def write_json(path: Path, value: object) -> None:
    """Replace a complete JSON document; reject NaN and infinity."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
