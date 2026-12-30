"""Model serialisation."""

from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib


def save_model(model: Any, path: Path) -> None:
    """Persist a fitted model/pipeline."""
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Load a fitted model/pipeline."""
    return joblib.load(path)