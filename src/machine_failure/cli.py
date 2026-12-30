"""Command line interface."""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any, Dict
import pandas as pd
import yaml
from machine_failure.io.dataset import load_csv
from machine_failure.logging_config import configure_logging
from machine_failure.schemas import AppConfig
from machine_failure.training.splitter import Splitter
from machine_failure.training.trainer import Trainer
from machine_failure.models.sklearn_pipeline import PipelineBuilder
from machine_failure.evaluation.metrics import compute_binary_metrics
from machine_failure.evaluation.report import write_metrics_json, write_results_md
from machine_failure.serving.predictor import Predictor


logger = configure_logging()


def load_config(path: Path) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)
    return AppConfig.model_validate(raw)


def cmd_train(config_path: Path) -> None:
    cfg = load_config(config_path)
    ds = load_csv(cfg.data.csv_path, target=cfg.data.target)

    splitter = Splitter(
        test_size=cfg.split.test_size,
        val_size=cfg.split.val_size,
        random_state=cfg.split.random_state,
        stratify=cfg.split.stratify,
    )
    train_df, val_df, _test_df = splitter.split(ds.df, target=cfg.data.target)

    builder = PipelineBuilder(
        model_name=cfg.model.name,
        model_params=cfg.model.params,
        with_scaling=True,
        feature_cfg=cfg.features,
    )
    trainer = Trainer(pipeline_builder=builder)

    trained, val_metrics, thr = trainer.fit(
        train_df=train_df,
        val_df=val_df,
        target=cfg.data.target,
        training_cfg=cfg.training,
    )

    trainer.save(trained, cfg.artifacts.model_path)
    write_metrics_json(val_metrics, cfg.artifacts.metrics_path)
    write_results_md(
        val_metrics,
        model_name=cfg.model.name,
        threshold=thr.threshold,
        threshold_mode=thr.mode,
        threshold_details=thr.details,
        path=cfg.artifacts.report_path,
    )

    logger.info("Training complete.")
    logger.info("Saved model to %s", cfg.artifacts.model_path)
    logger.info("Selected threshold (mode=%s): %.4f", thr.mode, thr.threshold)

def cmd_evaluate(config_path: Path) -> None:
    """Evaluate on held-out test set.

    1) Fit on train, select threshold on val
    2) Refit on train+val
    3) Evaluate on test with the val-selected threshold
    """
    cfg = load_config(config_path)
    ds = load_csv(cfg.data.csv_path, target=cfg.data.target)

    splitter = Splitter(
        test_size=cfg.split.test_size,
        val_size=cfg.split.val_size,
        random_state=cfg.split.random_state,
        stratify=cfg.split.stratify,
    )
    train_df, val_df, test_df = splitter.split(ds.df, target=cfg.data.target)

    builder = PipelineBuilder(model_name=cfg.model.name, model_params=cfg.model.params, with_scaling=True, feature_cfg=cfg.features)

    trainer = Trainer(pipeline_builder=builder)
    _trained_tmp, _val_metrics, thr = trainer.fit(
        train_df=train_df,
        val_df=val_df,
        target=cfg.data.target,
        training_cfg=cfg.training,
    )

    trainval = pd.concat([train_df, val_df], axis=0, ignore_index=True)
    pipeline = builder.build()
    pipeline.fit(trainval.drop(columns=[cfg.data.target]), trainval[cfg.data.target])

    probs = pipeline.predict_proba(test_df.drop(columns=[cfg.data.target]))[:, 1]
    metrics = compute_binary_metrics(test_df[cfg.data.target], probs, threshold=thr.threshold)
    metrics["threshold"] = float(thr.threshold)

    stem = cfg.artifacts.model_path.stem
    eval_path = cfg.artifacts.metrics_path.with_name(f"{stem}_test.json")
    write_metrics_json(metrics, eval_path)

    report_path = cfg.artifacts.report_path.with_name(f"results_{stem}_test.md")
    write_results_md(
        metrics,
        model_name=cfg.model.name,
        threshold=thr.threshold,
        threshold_mode=thr.mode,
        threshold_details=thr.details,
        path=report_path,
    )

    logger.info("Evaluation complete.")
    logger.info("Saved test metrics to %s", eval_path)
    logger.info("Used threshold (mode=%s): %.4f", thr.mode, thr.threshold)

def cmd_predict(model_path: Path, input_path: Path, output_path: Path, threshold: float) -> None:
    df = pd.read_csv(input_path)
    predictor = Predictor(model_path=model_path)
    proba = predictor.predict_proba(df)
    pred = (proba >= threshold).astype(int).rename("fail_pred")
    out = pd.concat([df.reset_index(drop=True), proba, pred], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    logger.info("Wrote predictions to %s", output_path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="machine_failure")
    sub = p.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a model and persist artifacts.")
    p_train.add_argument("--config", type=Path, required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate on test split.")
    p_eval.add_argument("--config", type=Path, required=True)

    p_pred = sub.add_parser("predict", help="Predict from a CSV file.")
    p_pred.add_argument("--model", type=Path, required=True)
    p_pred.add_argument("--input", type=Path, required=True)
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--threshold", type=float, default=0.5)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args.config)
    elif args.command == "evaluate":
        cmd_evaluate(args.config)
    elif args.command == "predict":
        cmd_predict(args.model, args.input, args.output, args.threshold)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()