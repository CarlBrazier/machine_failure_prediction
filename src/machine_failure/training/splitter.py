"""Train/val/test splitting.

Uses stratified splitting by default to preserve class proportions. Falls back
to unstratified when the dataset is too small for stratification rules.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Splitter:
    """Deterministic dataset splitting with optional stratification."""

    test_size: float
    val_size: float
    random_state: int
    stratify: bool = True

    @staticmethod
    def _safe_stratify(series: pd.Series, n_samples_out: int) -> pd.Series | None:
        """Return series if stratification is feasible, else None."""
        vc = series.value_counts(dropna=False)
        if len(vc) < 2:
            return None
        if vc.min() < 2:
            return None
        if n_samples_out < len(vc):
            return None
        return series

    def split(
        self, df: pd.DataFrame, target: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split into train/val/test.

        Note: ``val_size`` is interpreted as a fraction of the *full* dataset, but is taken
        from the remaining data after the test split.
        """
        n = len(df)
        n_test = max(1, int(round(self.test_size * n)))
        strat = None
        if self.stratify:
            strat = self._safe_stratify(df[target], n_samples_out=n_test)

        train_val, test = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=strat,
        )

        remaining = 1.0 - self.test_size
        val_fraction = (self.val_size / remaining) if remaining > 0 else 0.0
        val_fraction = min(max(val_fraction, 0.0), 0.9)

        n_tv = len(train_val)
        n_val = max(1, int(round(val_fraction * n_tv))) if n_tv > 1 else 0

        strat2 = None
        if self.stratify and n_tv > 0:
            strat2 = self._safe_stratify(train_val[target], n_samples_out=n_val)

        train, val = train_test_split(
            train_val,
            test_size=val_fraction,
            random_state=self.random_state,
            stratify=strat2,
        )
        return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)