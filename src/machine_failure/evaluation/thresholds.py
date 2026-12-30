"""Threshold selection strategies for converting probabilities to binary decisions."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ThresholdMode = Literal["fixed", "f1"]

@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Result of a threshold selection routine."""

    threshold: float
    mode: ThresholdMode
    details: dict


def _confusion_at_threshold(
    y_true: pd.Series, y_prob: np.ndarray, threshold: float
) -> Tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp) at the given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def select_threshold_fixed(threshold: float) -> ThresholdSelectionResult:
    """Use a fixed threshold (no optimisation)."""
    return ThresholdSelectionResult(
        threshold=float(threshold),
        mode="fixed",
        details={"threshold": float(threshold)},
    )
    

def select_threshold_by_f1(
    y_true: pd.Series, y_prob: np.ndarray
) -> ThresholdSelectionResult:
    """Pick the threshold that maximises F1 on the given labels/probabilities.

    Looks at every unique predicted probability as a candidate. Ties are broken
    by preferring the more balanced precision/recall, then if tied again a lower 
    threshold to air on the side of caution given industry context.
    """
    thresholds = np.unique(y_prob)
    best = None

    for t in thresholds:
        tn, fp, fn, tp = _confusion_at_threshold(y_true, y_prob, float(t))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        balance_gap = abs(precision - recall)
        key = (-f1, balance_gap, float(t))

        result = ThresholdSelectionResult(
            threshold=float(t),
            mode="f1",
            details={
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "balance_gap": float(balance_gap),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        )

        if best is None or key < best[0]:
            best = (key, result)

    if best is None:
        return ThresholdSelectionResult(
            threshold=0.5,
            mode="f1",
            details={"note": "No thresholds found; defaulted to 0.5"},
        )

    return best[1]