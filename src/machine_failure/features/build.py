"""Feature engineering.

EDA-motivated transformations:

1. VOC_x_AQ  — interaction capturing the joint failure zone at high VOC + high AQ.
2. temp_band — three ordinal risk bands (low/transitional/high) from the
   temperature failure-rate chart.
3. uss_critical — binary flag for USS <= 2 where failure rate drops sharply.

Tree models (LightGBM) find these interactions natively so these features
primarily help the logistic regression close the gap.
"""

from __future__ import annotations
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class IdentityFeatureBuilder(BaseEstimator, TransformerMixin):
    """No-op transformer — returns input unchanged.

    Used when feature engineering is disabled so the pipeline shape stays the same.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "IdentityFeatureBuilder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.copy()


class EDAFeatureBuilder(BaseEstimator, TransformerMixin):
    """Add EDA engineered features."""

    def __init__(
        self,
        voc_aq_interaction: bool = True,
        temperature_band: bool = True,
        uss_critical: bool = True,
    ) -> None:
        self.voc_aq_interaction = voc_aq_interaction
        self.temperature_band = temperature_band
        self.uss_critical = uss_critical

    def fit(self, X: pd.DataFrame, y=None) -> "EDAFeatureBuilder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()

        if self.voc_aq_interaction:
            out["VOC_x_AQ"] = out["VOC"] * out["AQ"]

        if self.temperature_band:
            out["temp_band"] = pd.cut(
                out["Temperature"],
                bins=[-float("inf"), 10, 14, float("inf")],
                labels=[0, 1, 2],
            ).astype(int)

        if self.uss_critical:
            out["uss_critical"] = (out["USS"] <= 2).astype(int)

        return out