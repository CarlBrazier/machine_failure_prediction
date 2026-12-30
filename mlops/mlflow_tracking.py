"""MLflow experiment tracking (place holder).

Keeps MLflow out of core training logic. MLflow API calls are
isolated here so swapping trackers only touches this file.

"""

from __future__ import annotations
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Generator, Mapping, Optional
from machine_failure.schemas import AppConfig

@dataclass
class MLflowTracker:
    """Tracker when MLflow is configured. (Place holder)"""

    tracking_uri: Optional[str] = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI")
    )
    experiment_name: str = field(
        default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "machine-failure")
    )

    @classmethod
    def from_env(cls) -> "MLflowTracker":
        return cls()

    @property
    def enabled(self) -> bool:
        if self.tracking_uri is None:
            return False
        try:
            import mlflow
            return True
        except ImportError:
            return False

    @contextmanager
    def start_run(
        self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None
    ) -> Generator[None, None, None]:
        """Wraps mlflow.start_run() when enabled, otherwise a no-op."""
        yield

    def log_config(self, cfg: AppConfig) -> None:
        """Log flattened config as mlflow params."""

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log evaluation metrics."""

    def log_artifact(self, path: Path) -> None:
        """Log a file artifact (model, metrics JSON, plot)."""
