"""Model interfaces."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
import numpy as np
import pandas as pd


class ProbabilisticClassifier(Protocol):
    """A minimal protocol for probabilistic binary classifiers."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ProbabilisticClassifier": ...
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class TrainedModel:
    """Container for a fitted model pipeline."""

    pipeline: ProbabilisticClassifier