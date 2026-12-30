"""MLOps model registry (placeholder).

Re-exports ModelFactory and ModelRegistry from src/ and adds an MLflow-backed
subclass stub showing where model versioning and stage promotion would go.

"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from machine_failure.models.registry import ModelFactory, ModelRegistry

__all__ = ["ModelFactory", "ModelRegistry", "MLflowModelRegistry"]

@dataclass
class MLflowModelRegistry(ModelRegistry):
    """Production model registry backed by MLflow.

    Would handle artifact logging, model versioning (staging -> prod),
    and loading production models.
    """

    tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )

    @classmethod
    def from_env(cls) -> "MLflowModelRegistry":
        return cls()

    def register(self, model_path: Path, metadata: dict) -> None:
        raise NotImplementedError("Requires mlflow — see docs/mlflow.md")

    def transition_stage(self, model_name: str, version: int, stage: str) -> None:
        raise NotImplementedError("Requires mlflow — see docs/mlflow.md")
