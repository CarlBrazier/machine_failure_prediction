from __future__ import annotations
import pandas as pd
from machine_failure.models.sklearn_pipeline import PipelineBuilder
from machine_failure.schemas import TrainingConfig
from machine_failure.training.trainer import Trainer


def test_trainer_fits_and_returns_metrics(toy_df: pd.DataFrame) -> None:
    train_df = toy_df.iloc[:3].copy()
    val_df = toy_df.iloc[3:].copy()

    builder = PipelineBuilder(
        model_name="logistic_regression",
        model_params={"max_iter": 1000, "class_weight": "balanced"},
        with_scaling=True,
    )
    trainer = Trainer(pipeline_builder=builder)

    trained, metrics, thr = trainer.fit(
        train_df,
        val_df,
        target="fail",
        training_cfg=TrainingConfig(threshold_mode="fixed", threshold=0.5),
    )

    assert trained.pipeline is not None
    assert "accuracy" in metrics
    assert thr.threshold == 0.5
