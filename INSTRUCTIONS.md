# Instructions

Quick-start guide to run the machine failure prediction project.

## 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## 2. Run tests

```bash
pytest -v
```

## 3. Run the full pipeline

To run with LightGBM:
```bash
pip install lightgbm
```

The simplest way to reproduce everything — trains all configs, evaluates on the held-out test set, generates predictions and comparison plots:

```bash
python main.py
```

Outputs in `artifacts/`:

- `artifacts/models/logreg.joblib` — serialised baseline pipeline
- `artifacts/metrics/logreg_val.json`, `logreg_test.json` — validation and test metrics
- `artifacts/predictions/logreg.csv` — predictions on full dataset
- `artifacts/plots/` — confusion matrices, ROC / PR curves, feature importance, model comparison

The same structure repeats for `logreg_engineered` and `lgbm` (if LightGBM is installed).

## 4. Individual CLI commands (optional)

### Train
```bash
python -m machine_failure.cli train --config configs/base.yaml
```

### Evaluate on test set
```bash
python -m machine_failure.cli evaluate --config configs/base.yaml
```

### Predict
```bash
python -m machine_failure.cli predict \
  --model artifacts/models/logreg.joblib \
  --input data/raw/data.csv \
  --output artifacts/predictions/logreg.csv \
  --threshold 0.5
```

## Notes

- Threshold selection is configurable via `training.threshold_mode` in the YAML configs (`fixed` or `f1`).
- LightGBM is optional — the pipeline skips it if not installed.
- Artifacts aren't stored in Git. Run `python main.py` to generate them.