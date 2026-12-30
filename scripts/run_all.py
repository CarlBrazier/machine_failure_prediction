"""Run all experiment configs end-to-end and generate comparison plots.

Usage (from project root, with venv active):
    python scripts/run_all.py

Trains each config, evaluates on test, runs predictions, then generates
per-model and cross-model comparison plots. All outputs in artifacts/.
"""

from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List
import yaml

project_root = Path(__file__).resolve().parents[1]
src = project_root / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))

from machine_failure.cli import cmd_evaluate, cmd_predict, cmd_train
from machine_failure.evaluation.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_precision_recall_curves,
    plot_probability_distributions,
    plot_roc_curves,
)
from machine_failure.io.dataset import load_csv
from machine_failure.logging_config import configure_logging
from machine_failure.schemas import AppConfig
from machine_failure.serving.serialisation import load_model
from machine_failure.training.splitter import Splitter
from machine_failure.constants import feature_columns, engineered_columns

logger = configure_logging()

configs = [
    project_root / "configs" / "base.yaml",
    project_root / "configs" / "model_logreg_engineered.yaml",
    project_root / "configs" / "model_lgbm.yaml",
]

visualisation_path = project_root / "artifacts" / "plots"


def _lightgbm_available() -> bool:
    return importlib.util.find_spec("lightgbm") is not None


def _load_app_config(config_path: Path) -> AppConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)
    return AppConfig.model_validate(raw)


def _load_test_split(cfg: AppConfig) -> tuple:
    """Re-create the identical test split used during evaluate."""
    ds = load_csv(cfg.data.csv_path, target=cfg.data.target)
    splitter = Splitter(
        test_size=cfg.split.test_size,
        val_size=cfg.split.val_size,
        random_state=cfg.split.random_state,
        stratify=cfg.split.stratify,
    )
    _, _, test_df = splitter.split(ds.df, target=cfg.data.target)
    X_test = test_df.drop(columns=[cfg.data.target])
    y_test = test_df[cfg.data.target]
    return X_test, y_test


def _fe_name(cfg: AppConfig) -> str:
    eng = " + Engineering" if cfg.features.feature_engineering else ""
    return f"{cfg.model.name.replace('_', ' ').title()}{eng}"


def run_config(config_path: Path) -> Dict | None:
    """Train, evaluate, predict for one config. Returns result dict for plotting."""
    cfg = _load_app_config(config_path)

    if cfg.model.name == "lightgbm" and not _lightgbm_available():
        logger.warning(
            "Skipping %s — lightgbm is not installed. "
            "Run: pip install lightgbm",
            config_path.name,
        )
        return None

    name = _fe_name(cfg)
    logger.info("=" * 60)
    logger.info("Config : %s", config_path.name)
    logger.info("Model  : %s", name)
    logger.info("=" * 60)

    logger.info("Step 1/3 — Training …")
    cmd_train(config_path)

    logger.info("Step 2/3 — Evaluating on test set …")
    cmd_evaluate(config_path)
    
    stem = cfg.artifacts.model_path.stem
    metrics_test_path = cfg.artifacts.metrics_path.with_name(f"{stem}_test.json")
    with open(metrics_test_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    logger.info("Step 3/3 — Generating predictions …")
    pred_path = project_root / "artifacts" / "predictions" / f"{cfg.artifacts.model_path.stem}.csv"
    cmd_predict(
        model_path=cfg.artifacts.model_path,
        input_path=cfg.data.csv_path,
        output_path=pred_path,
        threshold=metrics.get("threshold", 0.5),
    )

    pipeline = load_model(cfg.artifacts.model_path)
    X_test, y_test = _load_test_split(cfg)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    threshold = float(metrics.get("threshold", 0.5))

    return {
        "name": name,
        "config": cfg,
        "pipeline": pipeline,
        "y_true": y_test,
        "y_prob": y_prob,
        "threshold": threshold,
        "metrics": metrics,
    }


def generate_per_model_plots(result: Dict) -> None:
    """Confusion matrix and feature importance for a single model."""
    name = result["name"]
    safe_name = name.lower().replace(" ", "_").replace("+", "").replace("__", "_")
    logger.info("Plotting confusion matrix for %s …", name)
    plot_confusion_matrix(
        y_true=result["y_true"],
        y_prob=result["y_prob"],
        threshold=result["threshold"],
        model_name=name,
        output_path=visualisation_path / f"confusion_matrix_{safe_name}.png",
    )

    logger.info("Plotting feature importance for %s …", name)
    
    feature_names = list(feature_columns)
    if result["config"].features.feature_engineering:
        feature_names += list(engineered_columns)

    plot_feature_importance(
        pipeline=result["pipeline"],
        feature_names=feature_names,
        model_name=name,
        output_path=visualisation_path / f"feature_importance_{safe_name}.png",
    )


def generate_comparison_plots(results: List[Dict]) -> None:
    """ROC, PR, comparison bar chart, probability distributions across all models."""

    logger.info("Plotting ROC curves …")
    plot_roc_curves(
        results=results,
        output_path=visualisation_path / "roc_curves.png",
    )

    logger.info("Plotting Precision-Recall curves …")
    plot_precision_recall_curves(
        results=results,
        output_path=visualisation_path / "precision_recall_curves.png",
    )

    logger.info("Plotting model comparison bar chart …")
    plot_model_comparison(
        results=results,
        output_path=visualisation_path / "model_comparison.png",
    )

    logger.info("Plotting probability distributions …")
    plot_probability_distributions(
        results=results,
        output_path=visualisation_path / "probability_distributions.png",
    )


def print_summary(results: List[Dict]) -> None:
    """Print a clean results table directly to stdout, bypassing the logger."""
    metric_keys   = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]

    model_col = 36
    val_col   = 12
    total_w   = model_col + val_col * len(metric_keys)

    top    = "+" + "-" * (total_w - 2) + "+"
    bottom = "+" + "-" * (total_w - 2) + "+"
    div    = "+" + "-" * (total_w - 2) + "+"

    header = "|  " + f"{'Model':<{model_col - 3}}" + "".join(
        f"{lbl:>{val_col}}" for lbl in metric_labels
    ) + "|"

    print()
    print(top)
    print(f"|{'  Results -- Test Set Metrics':^{total_w - 2}}|")
    print(div)
    print(header)
    print(div)

    for r in results:
        row = "|  " + f"{r['name']:<{model_col - 3}}"
        for k in metric_keys:
            v = r["metrics"].get(k, float("nan"))
            row += f"{v:>{val_col}.4f}"
        row += "|"
        print(row)

    print(bottom)
    print()


def main() -> None:
    logger.info("run_all.py - training, evaluating and plotting all configs")

    results = []
    for config_path in configs:
        result = run_config(config_path)
        if result is not None:
            generate_per_model_plots(result)
            results.append(result)

    if not results:
        logger.error("No models completed successfully.")
        sys.exit(1)

    generate_comparison_plots(results)
    print_summary(results)

    print("  Artifacts written to:")
    print("    Models      ->  artifacts/models/")
    print("    Metrics     ->  artifacts/metrics/")
    print("    Predictions ->  artifacts/predictions/")
    print("    Plots       ->  artifacts/plots/")
    print()


if __name__ == "__main__":
    main()