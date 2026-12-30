from __future__ import annotations
import numpy as np
import pandas as pd

from machine_failure.evaluation.thresholds import (
    select_threshold_fixed,
    select_threshold_by_f1,
)

def test_select_threshold_fixed() -> None:
    res = select_threshold_fixed(0.7)
    assert res.threshold == 0.7
    assert res.mode == "fixed"

def test_select_threshold_by_f1_returns_valid_threshold() -> None:
    y_true = pd.Series([1, 1, 0, 0])
    y_prob = np.array([0.9, 0.6, 0.4, 0.1])
    res = select_threshold_by_f1(y_true, y_prob)
    assert 0.0 <= res.threshold <= 1.0
    assert res.mode == "f1"
    assert "f1" in res.details
    assert "precision" in res.details
    assert "recall" in res.details
