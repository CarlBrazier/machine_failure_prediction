"""Training orchestration."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
from machine_failure.evaluation.metrics import compute_binary_metrics
from machine_failure.evaluation.thresholds import (
    ThresholdSelectionResult,
    select_threshold_fixed,
    select_threshold_by_f1,
)
from machine_failure.io.paths import ensure_parent_dir
from machine_failure.models.base import TrainedModel
from machine_failure.models.sklearn_pipeline import PipelineBuilder
from machine_failure.schemas import TrainingConfig
from machine_failure.serving.serialisation import save_model


@dataclass(frozen=True)
class Trainer:
    """Train a model pipeline and return metrics."""

    pipeline_builder: PipelineBuilder

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        target: str,
        training_cfg: TrainingConfig,
    ) -> Tuple[TrainedModel, Dict[str, float], ThresholdSelectionResult]:
        """Fit on train, select threshold on val, compute metrics on val.

        Returns:
            trained: fitted sklearn Pipeline wrapped in TrainedModel.
            metrics: validation metrics computed at the selected threshold.
            threshold_result: selected threshold and selection details.
        """
        pipeline = self.pipeline_builder.build()

        X_train, y_train = train_df.drop(columns=[target]), train_df[target]
        X_val, y_val = val_df.drop(columns=[target]), val_df[target]

        pipeline.fit(X_train, y_train)
        probs = pipeline.predict_proba(X_val)[:, 1]

        threshold_result = self._select_threshold(y_val, probs, training_cfg)
        metrics = compute_binary_metrics(
            y_true=y_val, y_prob=probs, threshold=threshold_result.threshold
        )

        metrics["threshold_mode"] = threshold_result.mode
        metrics["threshold_details"] = threshold_result.details

        return TrainedModel(pipeline=pipeline), metrics, threshold_result

    @staticmethod
    def _select_threshold(
        y_val: pd.Series, probs, training_cfg: TrainingConfig
    ) -> ThresholdSelectionResult:
        if training_cfg.threshold_mode == "fixed":
            return select_threshold_fixed(training_cfg.threshold)
        elif training_cfg.threshold_mode == "f1":
            return select_threshold_by_f1(y_true=y_val, y_prob=probs)

        raise ValueError(f"Unknown threshold_mode: {training_cfg.threshold_mode}")

    def save(self, trained: TrainedModel, path: Path) -> None:
        ensure_parent_dir(path)
        save_model(trained.pipeline, path)