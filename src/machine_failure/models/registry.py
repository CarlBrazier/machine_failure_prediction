"""Model registry and model factory."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class ModelFactory:
    """Create estimators from a config name + parameters."""

    name: str
    params: Dict[str, Any]

    def build(self) -> Any:
        if self.name == "logistic_regression":
            return LogisticRegression(**self.params)
        if self.name == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError as e:
                raise ImportError(
                    "LightGBM is not installed. Run: pip install lightgbm"
                ) from e
            return LGBMClassifier(**self.params)
        raise ValueError(f"Unknown model name: {self.name!r}")


class ModelRegistry:
    """Stub for a production model registry.

    In production this would push artifacts to cloud storage,
    register model versions in MLflow, and handle stage promotion.
    """

    def register(self, model_path, metadata: dict) -> None:
        raise NotImplementedError("Production stub.")