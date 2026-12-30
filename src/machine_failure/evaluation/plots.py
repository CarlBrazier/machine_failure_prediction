"""Evaluation plots.

Accepts pre-computed values so plots can be generated without re-fitting.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

brand_colours = {
    'red':   '#E4002B',
    'blue':  '#176DAA',
    'dark':  '#5B6770',
    'mid':   '#A7A8AA',
    'light': '#E6E7E8',
    'bg':    '#FFFFFF',
}

model_colours = ["#176DAA", "#E4002B", "#2CA02C"]

dpi_setting = 150

def _apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor":  brand_colours["bg"],
        "axes.facecolor":    brand_colours["bg"],
        "axes.edgecolor":    brand_colours["light"],
        "axes.linewidth":    1.0,
        "text.color":        brand_colours["dark"],
        "axes.labelcolor":   brand_colours["dark"],
        "xtick.color":       brand_colours["dark"],
        "ytick.color":       brand_colours["dark"],
        "axes.titlecolor":   brand_colours["dark"],
        "axes.grid":         True,
        "grid.color":        brand_colours["light"],
        "grid.linestyle":    "-",
        "grid.linewidth":    0.8,
        "axes.titlesize":    12,
        "axes.labelsize":    10,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "figure.constrained_layout.use": True,
    })


def plot_confusion_matrix(
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
    output_path: Path,
) -> None:
    """Confusion matrix heatmap for a single model."""
    _apply_style()
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Failure", "Failure"],
    )
    disp.plot(
        ax=ax,
        colorbar=False,
        cmap=plt.cm.Blues,
    )
    for text in ax.texts:
        text.set_color(brand_colours["dark"])

    ax.set_title(
        f"Confusion Matrix — {model_name}\n(threshold = {threshold:.2f})",
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi_setting, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    results: List[Dict],
    output_path: Path,
) -> None:
    """Overlay ROC curves for multiple models on one axes."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 5))

    for i, r in enumerate(results):
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        auc = float(np.trapezoid(tpr, fpr))
        colour = model_colours[i % len(model_colours)]
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{r['name']}  (AUC = {auc:.3f})")

        # Mark operating point at chosen threshold
        y_pred = (r["y_prob"] >= r["threshold"]).astype(int)
        tn, fp, fn, tp = confusion_matrix(r["y_true"], y_pred, labels=[0, 1]).ravel()
        op_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        op_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ax.scatter([op_fpr], [op_tpr], color=colour, s=80, zorder=5,
                   marker="D", edgecolors="white", linewidths=0.8)

    ax.plot([0, 1], [0, 1], color=brand_colours["mid"], linestyle="--",
            linewidth=1, label="Random classifier")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison\n(◆ = operating point at selected threshold)",
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi_setting, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall_curves(
    results: List[Dict],
    output_path: Path,
) -> None:
    """Overlay Precision-Recall curves for multiple models."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 5))

    base_rate = None

    for i, r in enumerate(results):
        precision, recall, _ = precision_recall_curve(r["y_true"], r["y_prob"])
        pr_auc = float(abs(np.trapezoid(precision, recall)))
        colour = model_colours[i % len(model_colours)]
        ax.plot(recall, precision, color=colour, linewidth=2,
                label=f"{r['name']}  (AUC = {pr_auc:.3f})")

        y_pred = (r["y_prob"] >= r["threshold"]).astype(int)
        op_p = precision_score(r["y_true"], y_pred, zero_division=0)
        op_r = recall_score(r["y_true"], y_pred, zero_division=0)
        ax.scatter([op_r], [op_p], color=colour, s=80, zorder=5,
                   marker="D", edgecolors="white", linewidths=0.8)

        if base_rate is None:
            base_rate = float(np.mean(r["y_true"]))

    if base_rate is not None:
        ax.axhline(base_rate, color=brand_colours["mid"], linestyle="--", linewidth=1,
                   label=f"Base rate ({base_rate:.1%})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Model Comparison\n(◆ = operating point at selected threshold)",
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi_setting, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    pipeline,
    feature_names: List[str],
    model_name: str,
    output_path: Path,
) -> None:
    """Horizontal bar chart of feature importances or coefficients."""
    _apply_style()

    estimator = pipeline.named_steps.get("model") or pipeline.steps[-1][1]

    importances: Optional[np.ndarray] = None
    label = "Importance"

    if hasattr(estimator, "coef_"):
        importances = estimator.coef_[0]
        label = "Coefficient (standardised)"
    elif hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        label = "Feature Importance (gain)"

    if importances is None:
        return

    names = feature_names
    try:
        pre = pipeline.named_steps.get("preprocess")
        if pre is not None and hasattr(pre, "get_feature_names_out"):
            out_names = pre.get_feature_names_out()
            if len(out_names) == len(importances):
                names = [n.split("__")[-1] for n in out_names]
    except Exception:
        pass

    if len(names) != len(importances):
        names = [f"f{i}" for i in range(len(importances))]

    order = np.argsort(np.abs(importances))
    sorted_names = [names[i] for i in order]
    sorted_vals = importances[order]

    colours = [brand_colours["red"] if v >= 0 else brand_colours["blue"] for v in sorted_vals]

    fig, ax = plt.subplots(figsize=(7, max(4, len(names) * 0.4)))
    ax.barh(sorted_names, sorted_vals, color=colours,
            edgecolor=brand_colours["bg"], linewidth=0.8)
    for name, val in zip(sorted_names, sorted_vals): # NOTE: Values at end of bars
        ax.text(
            val + (0.02 if val >= 0 else -0.02),
            name,
            f"{val:.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
            color=brand_colours["dark"],
        )
    ax.axvline(0, color=brand_colours["dark"], linewidth=0.8)
    ax.set_xlabel(label)
    ax.set_title(f"Feature Importance — {model_name}", fontweight="bold")

    ax.legend(handles=[
        Patch(color=brand_colours["red"],  label="Positive → increases failure probability"),
        Patch(color=brand_colours["blue"], label="Negative → decreases failure probability"),
    ], fontsize=8, loc="lower right")

    ax.spines[["top", "right"]].set_visible(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi_setting, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    results: List[Dict],
    output_path: Path,
) -> None:
    """Grouped bar chart comparing key metrics across models."""
    _apply_style()

    metric_keys = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"]

    n_models = len(results)
    n_metrics = len(metric_keys)
    x = np.arange(n_metrics)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, r in enumerate(results):
        vals = [r["metrics"].get(k, 0.0) for k in metric_keys]
        offset = (i - (n_models - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals,
            width=width * 0.9,
            color=model_colours[i % len(model_colours)],
            label=r["name"],
            edgecolor=brand_colours["bg"],
            linewidth=0.5,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=7, color=brand_colours["dark"],
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Test Set Metrics", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi_setting, bbox_inches="tight")
    plt.close(fig)


def plot_probability_distributions(
    results: List[Dict],
    output_path: Path,
) -> None:
    """Predicted probability distributions split by true class, one subplot per model."""
    _apply_style()
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        probs = r["y_prob"]
        y_true = np.asarray(r["y_true"])

        ax.hist(probs[y_true == 0], bins=30, alpha=0.6, color=brand_colours["blue"],
                label="No Failure", density=True)
        ax.hist(probs[y_true == 1], bins=30, alpha=0.6, color=brand_colours["red"],
                label="Failure", density=True)
        ax.axvline(r["threshold"], color=brand_colours["dark"], linestyle="--",
                   linewidth=1.5, label=f"Threshold ({r['threshold']:.2f})")

        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Density")
        ax.set_title(r["name"], fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Predicted Probability Distributions by True Class",
                 fontsize=13, fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi_setting, bbox_inches="tight")
    plt.close(fig)