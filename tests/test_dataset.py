from __future__ import annotations
import pandas as pd
import pytest
from machine_failure.constants import feature_columns
from machine_failure.exceptions import DataValidationError
from machine_failure.io.dataset import validate_schema


def test_validate_schema_passes(toy_df: pd.DataFrame) -> None:
    validate_schema(toy_df, target="fail", features=feature_columns)


def test_validate_schema_missing_column_raises(toy_df: pd.DataFrame) -> None:
    df = toy_df.drop(columns=[feature_columns[0]])
    with pytest.raises(DataValidationError):
        validate_schema(df, target="fail", features=feature_columns)


def test_validate_schema_non_binary_target_raises(toy_df: pd.DataFrame) -> None:
    df = toy_df.copy()
    df["fail"] = [0, 2, 1, 0]
    with pytest.raises(DataValidationError):
        validate_schema(df, target="fail", features=feature_columns)