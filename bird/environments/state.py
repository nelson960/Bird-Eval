"""Environment state tracking and state diffing.

Allows capturing state of files or mock environments before and after
agent runs to verify side effects and correct task execution.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def capture_file_state(directory: str | Path) -> dict[str, str]:
    """Capture the state of all files in a directory by computing md5 hashes.

    Args:
        directory: Path to the directory.

    Returns:
        Dict mapping relative file paths to md5 hex digests.
    """
    state = {}
    base_path = Path(directory).expanduser().resolve()
    if not base_path.exists():
        return state

    for path in base_path.glob("**/*"):
        if path.is_file():
            rel_path = str(path.relative_to(base_path))
            try:
                content = path.read_bytes()
                state[rel_path] = hashlib.md5(content).hexdigest()
            except Exception:
                # Skip files we can't read
                pass
    return state


def compute_state_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute difference between before and after states.

    Returns:
        Dict detailing created, modified, and deleted keys.
    """
    created = {}
    modified = {}
    deleted = []

    for key, val in after.items():
        if key not in before:
            created[key] = val
        elif before[key] != val:
            modified[key] = {"before": before[key], "after": val}

    for key in before:
        if key not in after:
            deleted.append(key)

    return {
        "created": created,
        "modified": modified,
        "deleted": deleted
    }
