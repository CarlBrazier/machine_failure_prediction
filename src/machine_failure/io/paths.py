"""Path helper."""

from __future__ import annotations
from pathlib import Path


def ensure_parent_dir(path: Path) -> None:
    """Create the parent directory for a path if it doesn't exist."""
    path.parent.mkdir(parents=True, exist_ok=True)