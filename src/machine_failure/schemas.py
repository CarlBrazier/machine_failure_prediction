"""Typed config and schema definitions."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Literal
from pydantic import BaseModel, Field, ConfigDict


class DataConfig(BaseModel):
    csv_path: Path
    target: str = "fail"


class SplitConfig(BaseModel):
    test_size: float = Field(ge=0.0, le=0.9, default=0.2)
    val_size: float = Field(ge=0.0, le=0.9, default=0.2)
    random_state: int = 42
    stratify: bool = True


class FeatureConfig(BaseModel):
    """Controls EDA-motivated feature engineering.

    When feature_engineering=True, EDAFeatureBuilder adds VOC_x_AQ, temp_band,
    and uss_critical. When False, raw sensor columns are passed through unchanged.
    """

    feature_engineering: bool = False
    voc_aq_interaction: bool = True
    temperature_band: bool = True
    uss_critical: bool = True


class ModelConfig(BaseModel):
    name: Literal["logistic_regression", "lightgbm"] = "logistic_regression"
    params: Dict[str, Any] = Field(default_factory=dict)


class TrainingConfig(BaseModel):
    """Training and threshold configuration.

    - fixed: use `threshold` value directly
    - f1: pick the threshold that maximises F1 on validation
    """

    threshold_mode: Literal["fixed", "f1"] = "fixed"
    threshold: float = Field(ge=0.0, le=1.0, default=0.5)


class ArtifactsConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_path: Path = Path("artifacts/models/model.joblib")
    metrics_path: Path = Path("artifacts/metrics/metrics.json")
    report_path: Path = Path("docs/results.md")


class AppConfig(BaseModel):
    data: DataConfig
    split: SplitConfig = SplitConfig()
    features: FeatureConfig = FeatureConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    artifacts: ArtifactsConfig = ArtifactsConfig()