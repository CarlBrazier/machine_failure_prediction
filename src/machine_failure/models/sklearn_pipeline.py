"""Build scikit-learn pipelines."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
from sklearn.pipeline import Pipeline
from machine_failure.features.build import EDAFeatureBuilder, IdentityFeatureBuilder
from machine_failure.features.preprocessing import PreprocessorFactory
from machine_failure.models.registry import ModelFactory
from machine_failure.schemas import FeatureConfig


@dataclass(frozen=True)
class PipelineBuilder:
    """Build an end-to-end feature_builder -> preprocess -> model pipeline."""

    model_name: str
    model_params: Dict[str, Any]
    with_scaling: bool = True
    feature_cfg: FeatureConfig = None

    def __post_init__(self) -> None:
        if self.feature_cfg is None:
            object.__setattr__(self, "feature_cfg", FeatureConfig())

    def build(self) -> Pipeline:
        cfg = self.feature_cfg

        if cfg.feature_engineering:
            feature_builder = EDAFeatureBuilder(
                voc_aq_interaction=cfg.voc_aq_interaction,
                temperature_band=cfg.temperature_band,
                uss_critical=cfg.uss_critical,
            )
        else:
            feature_builder = IdentityFeatureBuilder()

        pre = PreprocessorFactory(
            with_scaling=self.with_scaling,
            with_engineered=cfg.feature_engineering,
        ).build()

        est = ModelFactory(name=self.model_name, params=self.model_params).build()

        return Pipeline(
            steps=[
                ("feature_builder", feature_builder),
                ("preprocess", pre),
                ("model", est),
            ]
        )