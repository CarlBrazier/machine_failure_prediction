from __future__ import annotations
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]
SRC = project_root / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import pytest
from machine_failure.constants import feature_columns


@pytest.fixture()
def toy_df() -> pd.DataFrame:
    data = {c: [1.0, 2.0, 3.0, 4.0] for c in feature_columns}
    data["fail"] = [0, 0, 1, 1]
    return pd.DataFrame(data)