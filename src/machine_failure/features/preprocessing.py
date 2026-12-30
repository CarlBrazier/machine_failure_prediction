"""Feature preprocessing."""

from __future__ import annotations
from dataclasses import dataclass
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from machine_failure.constants import feature_columns, engineered_columns


@dataclass(frozen=True)
class PreprocessorFactory:
    """Factory for building preprocessing transformers.

    Handles both raw sensor data columns and EDA-engineered columns
    (present only when feature_engineering=True in config). All numeric columns
    go through the same impute-then-scale pipeline for simplicity.
    """

    with_scaling: bool = True
    with_engineered: bool = False

    def build(self) -> ColumnTransformer:
        """Build a ColumnTransformer for numeric features."""
        steps: list = [("imputer", SimpleImputer(strategy="median"))]
        if self.with_scaling:
            steps.append(("scaler", StandardScaler()))

        numeric_pipeline = Pipeline(steps=steps)

        columns = list(feature_columns)
        if self.with_engineered:
            columns = columns + list(engineered_columns)

        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, columns),
            ],
            remainder="drop",
        )