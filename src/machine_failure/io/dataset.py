"""Dataset loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import pandas as pd
from machine_failure.constants import feature_columns
from machine_failure.exceptions import DataValidationError


@dataclass(frozen=True)
class Dataset:
    """A validated dataset wrapper."""

    df: pd.DataFrame
    target: str

    @property
    def X(self) -> pd.DataFrame:
        return self.df[feature_columns].copy()

    @property
    def y(self) -> pd.Series:
        return self.df[self.target].copy()


def load_csv(path: Path, target: str) -> Dataset:
    """Load and validate a CSV dataset."""
    df = pd.read_csv(path)
    validate_schema(df, target=target, features=feature_columns)
    return Dataset(df=df, target=target)


def validate_schema(df: pd.DataFrame, target: str, features: Sequence[str]) -> None:
    """Validate that the dataset has the expected columns and target is binary."""
    missing = [c for c in [*features, target] if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    for c in features:
        if not pd.api.types.is_numeric_dtype(df[c]):
            try:
                pd.to_numeric(df[c])
            except Exception as e:
                raise DataValidationError(f"Feature column '{c}' must be numeric.") from e

    unique = set(df[target].dropna().unique().tolist())
    if not unique.issubset({0, 1}):
        raise DataValidationError(f"Target '{target}' must be binary in {{0,1}}. Got: {sorted(unique)}")