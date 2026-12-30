# Machine Failure Prediction

## Task Overview
This project predicts whether a machine will fail, based on its sensor readings. It compares logistic regression with LightGBM.

## Data
The dataset isn't included in this repo. To run the project:

1. Download it from [Kaggle](https://www.kaggle.com/datasets/umerrtx/machine-failure-prediction-using-sensor-data).
2. Save the CSV as `data/raw/data.csv`.

## Data Dictionary
- **footfall**: number of people or objects passing the machine.
- **tempMode**: The temperature setting of the machine.
- **AQ**: Air quality index near the machine.
- **USS**: Ultrasonic sensor data, indicating proximity measurements.
- **CS**: Current sensor readings, indicating the electrical current ussage of the machine.
- **VOC**: Volotile organic compounds level detected near the machine.
- **RP**: Rational position or RPM (revolutions per minute) of the machine parts.
- **IP**: Input pressure to the machine.
- **Temperature**: The operating temperature of the machine.
- **fail**: Binary indicator of machine failure (1 for failure, 0 for no failure).

## Project Overview

The project is structured as an installable Python package under `src/` with config-driven training, so experiments are reproducible and easy to extend.

Key decisions:
- **EDA-driven feature engineering** — the notebook (`notebooks/EDA.ipynb`) identified three useful features: a `VOC × AQ` interaction, temperature bands, and a binary USS critical flag. These are baked into the sklearn pipeline so they apply identically at training and serving time.
- **Configurable threshold selection** — rather than hardcoding 0.5, the threshold strategy is set in the YAML config. Currently supports a fixed value or F1-maximisation on the validation set. F1 was chosen due to the balance between precision and recall, with more business context (costs associated with call outs to machines flagged for failure) I would've implemented a Profit/Cost matrices.
- **Three model configs** — a baseline logistic regression, a logistic regression with engineered features, and LightGBM for comparison.

See `INSTRUCTIONS.md` for how to run everything.

---

## EDA Findings

Full exploratory analysis is in `notebooks/EDA.ipynb`. The key takeaways that shaped modelling decisions:

**VOC is the strongest single predictor.** Failure rate is under 10% for VOC ≤ 2, jumps to ~75%+ from VOC=4, and hits ~95% at VOC=6. Followed by AQ (0.58) and USS (-0.47).

**VOC and AQ are most informative together.** The heatmap of failure rate by VOC × AQ bins reveals a clear high-failure zone when both are elevated simultaneously (VOC ≥ 4 and AQ ≥ 5). The `VOC_x_AQ` interaction term captures this for the logistic regression.

**USS has a threshold effect.** Failure rate jumps when USS drops to 1–2 (close proximity readings). Rather than relying on the linear model to learn this, `uss_critical` flags USS ≤ 2 as a binary indicator.

**Correlation structure.** VOC has a strong correlation with failure (0.80), AQ is moderate (0.58) and Temperature is weak (0.19). footfall has a weak *negative* correlation — high-traffic machines fail less, possibly because they're better maintained or are newer equipment.

**footfall has heavy right skew** with a few extreme outliers (>3000). This doesn't cause issues for tree models but the logistic regression benefits from scaling this variable. This is handled with StandardScaler in the preprocessing pipeline.

---

## Approach

The project runs three experiments to compare modelling strategies:

1. **Logistic regression (baseline)** — raw sensor features, scaled, with class-weight balancing. Simple, interpretable, and fast.
2. **Logistic regression + feature engineering** — adds the three EDA-motivated features above. Tests whether these interactions help a linear model.
3. **LightGBM** — gradient-boosted trees on raw features. Can find non-linear patterns and interactions automatically, so no manual feature engineering needed.

All three use the same 60/20/20 stratified train/val/test split (seed 42). Decision thresholds are selected by maximising F1 on the validation set rather than using a fixed 0.5 cutoff — this gives each model its best operating point.

For the test evaluation, models are refit on train+val combined, then scored on the held-out test set using the threshold chosen on val. This avoids leaking threshold tuning information into the test results.

---

## Results

### Test set performance

| Model                                | ROC-AUC | PR-AUC | F1    | Precision | Recall |
|--------------------------------------|---------|--------|-------|-----------|--------|
| Logistic Regression                  | 0.966   | 0.947  | 0.901 | 0.944     | 0.861  |
| Logistic Regression + Engineering    | 0.964   | 0.948  | 0.893 | 0.944     | 0.848  |
| LightGBM                             | 0.968   | 0.959  | 0.826 | 0.966     | 0.722  |

Per-model result reports (validation and test metrics with threshold details) are in docs/.

### Interpretation

All three models achieve strong discrimination (ROC-AUC ~0.96–0.97), meaning they can reliably rank machines by failure risk. The differences between them are small, which suggests the underlying signal is fairly linear and well-captured by the base features without any additional feature engineering.

The **baseline logistic regression is the best overall model** — it has the highest F1 (0.901) and the best balance of precision and recall. Which if I assume this machine is a Pigeon Detector or some other form of specialised C-UAS, I would expect it to be costly to have these machines repaired or for a specialist technician to be called out, but due to the machines purpose of protecting open air spaces whether it be military or public I would not want the algorithm missing too many failures. Baseline LogReg catches 86% of failures while keeping false alarms low (only 4 false positives on the test set).

**Feature engineering didn't help** the logistic regression on this dataset. The engineered features added marginal complexity without improving discrimination of the binary dependent variable. This could be because the scaler + class weights already handle the non-linearities well enough on this data size with the baseline LogReg model, or because the interaction effect (VOC x AQ) is weaker indicator than the baseline figures hence why it didn't add anything meaningful to the model.

**LightGBM has the highest precision (0.966) but sacrifices recall (0.722).** The F1-optimal threshold ended up very high (0.989), meaning it's extremely conservative (only flagging a failure when it's almost certain) this is great for products with expensive call out/repair charges but given the assumed business context of this being a pigeon detector we would not want to sacrifice too much recall. This results in 22 missed failures vs 11 for the logistic regression. The high ROC-AUC shows the model *can* rank well, but the threshold selection pushes it toward a conservative operating point.

### Which model to deploy?

For a predictive maintenance use case, **missing a real failure is typically more costly than a false alarm** — an unplanned breakdown causes downtime, potential safety risk, and expensive repairs, while a false alarm just triggers an unnecessary inspection. This makes recall the more slightly important metric as the reputational risk of the machines failing too much in a military or civilian protecting context would be more costly than more recalls. Given the uncertainty of the business context I have decided to prioritise the F1 score due to the balance it provides.

The baseline logistic regression is my recommended model: it catches the most failures (86% recall), has a good F1, and is simple to explain to stakeholders. It's also easier to maintain and debug in production than a boosted tree ensemble.

If the operational context changes (e.g., inspection capacity is limited and false alarms are costly), the LightGBM model's high-precision mode could be more appropriate — but for general-purpose failure alerting, logistic regression is my pick.

---

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"

python main.py
```

> LightGBM is optional — install with `pip install lightgbm` if you want it included, otherwise it's skipped automatically.

All outputs go to `artifacts/` (models, metrics JSON, predictions CSV, plots).

## Tests

```bash
pytest -v
```

Covers dataset validation, splitting, threshold selection, preprocessing shapes, feature transforms, and the serving layer.

## Docker

```bash
docker build -t machine-failure -f docker/Dockerfile .
docker run --rm -v ${PWD}/artifacts:/app/artifacts machine-failure train --config configs/base.yaml
```

## Threshold Modes

Set `training.threshold_mode` in any YAML config:

- `fixed` — use the value in `threshold` directly (default 0.5)
- `f1` — pick the threshold that maximises F1 on the validation set
