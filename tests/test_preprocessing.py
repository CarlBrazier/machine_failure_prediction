from __future__ import annotations
import pandas as pd
from machine_failure.features.preprocessing import PreprocessorFactory
from machine_failure.constants import feature_columns


def test_preprocessor_outputs_correct_shape(toy_df: pd.DataFrame) -> None:
    X = toy_df[feature_columns]
    pre = PreprocessorFactory(with_scaling=True).build()
    Xt = pre.fit_transform(X)
    assert Xt.shape == (len(X), len(feature_columns))