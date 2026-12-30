"""Prediction service."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from machine_failure.constants import feature_columns
from machine_failure.io.dataset import validate_schema
from machine_failure.serving.serialisation import load_model


@dataclass(frozen=True)
class Predictor:
    """Load a model pipeline and perform predictions."""

    model_path: Path
    target: str = "fail"

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        tmp = df.copy()
        if self.target not in tmp.columns:
            tmp[self.target] = 0
        validate_schema(tmp, target=self.target, features=feature_columns)

        model = load_model(self.model_path)
        probs = model.predict_proba(df[feature_columns])[:, 1]
        return pd.Series(probs, name="fail_probability")

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> pd.Series:
        proba = self.predict_proba(df)
        return (proba >= threshold).astype(int).rename("fail_pred")