from __future__ import annotations
import pandas as pd
from machine_failure.training.splitter import Splitter

def test_splitter_sizes(toy_df: pd.DataFrame) -> None:
    splitter = Splitter(test_size=0.25, val_size=0.25, random_state=0, stratify=True)
    train, val, test = splitter.split(toy_df, target="fail")
    assert len(train) + len(val) + len(test) == len(toy_df)
    assert len(test) == 1
    assert len(val) == 1
    assert len(train) == 2