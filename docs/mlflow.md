# MLflow Integration

MLflow is not activated but placeholders are in `mlops/` to show where it would be.

The core package (`src/machine_failure/`) is independent of experiment tracking — all tracking is isolated to `mlops/mlflow_tracking.py` and `mlops/mlops_registry.py`.

## To activate

```bash
pip install mlflow
mlflow server --host 127.0.0.1 --port 5000
export MLFLOW_TRACKING_URI=http://localhost:5000
```

Then in `cli.py`, after training:

```python
from mlops.mlflow_tracking import MLflowTracker

tracker = MLflowTracker.from_env()
with tracker.start_run(run_name=cfg.model.name):
    tracker.log_config(cfg)
    tracker.log_metrics(val_metrics)
    tracker.log_artifact(cfg.artifacts.model_path)
```
