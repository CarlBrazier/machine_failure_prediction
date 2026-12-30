from __future__ import annotations
import numpy as np
import pandas as pd
from machine_failure.evaluation.metrics import compute_binary_metrics

def test_metrics_keys_present() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    for k in ["accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]:
        assert k in m