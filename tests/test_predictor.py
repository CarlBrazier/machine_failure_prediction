from __future__ import annotations
from pathlib import Path
import pandas as pd
from machine_failure.models.sklearn_pipeline import PipelineBuilder
from machine_failure.schemas import TrainingConfig
from machine_failure.training.trainer import Trainer
from machine_failure.serving.predictor import Predictor


def test_predictor_contract(tmp_path: Path, toy_df: pd.DataFrame) -> None:
    train_df = toy_df.iloc[:3].copy()
    val_df = toy_df.iloc[3:].copy()

    builder = PipelineBuilder(
        model_name="logistic_regression",
        model_params={"max_iter": 1000, "class_weight": "balanced"},
        with_scaling=True,
    )
    trainer = Trainer(pipeline_builder=builder)
    trained, _metrics, _thr = trainer.fit(
        train_df,
        val_df,
        target="fail",
        training_cfg=TrainingConfig(threshold_mode="fixed", threshold=0.5),
    )

    model_path = tmp_path / "model.joblib"
    trainer.save(trained, model_path)

    pred = Predictor(model_path=model_path)
    probs = pred.predict_proba(toy_df.drop(columns=["fail"]))
    assert len(probs) == len(toy_df)
    assert probs.between(0.0, 1.0).all()
