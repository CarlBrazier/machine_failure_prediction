"""Report writing utilities."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping, Optional
from machine_failure.io.paths import ensure_parent_dir

def write_metrics_json(metrics: Mapping[str, Any], path: Path) -> None:
    """Writes metrics as JSONs."""
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(metrics), f, indent=2, sort_keys=True)


def write_results_md(
    metrics: Mapping[str, Any],
    model_name: str,
    threshold: float,
    threshold_mode: str,
    threshold_details: Optional[Mapping[str, Any]],
    path: Path,
) -> None:
    """Write a markdown results report."""
    ensure_parent_dir(path)
    lines = []
    lines.append("# Results")
    lines.append("")
    lines.append(f"Model: **{model_name}**")
    lines.append(f"Threshold mode: **{threshold_mode}**")
    lines.append(f"Selected threshold: **{float(threshold):.4f}**")
    if threshold_details:
        lines.append("")
        lines.append("## Threshold selection details")
        for k in sorted(threshold_details.keys()):
            v = threshold_details[k]
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Metrics (validation/test depending on command)")
    for k in sorted(metrics.keys()):
        v = metrics[k]
        if isinstance(v, float) and (v != v):
            lines.append(f"- {k}: NaN")
        else:
            lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Notes")
    lines.append("- Threshold choice should reflect operational costs (missed failures vs false alarms) and alert capacity.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")