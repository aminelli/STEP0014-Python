"""Flask dashboard for reviewing the Wine model comparison results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from flask import Flask, abort, render_template, send_from_directory, url_for

from wine_analysis import (
    CONFUSION_CLASS_CSV,
    CONFUSION_MATRIX_FILES,
    CONFUSION_METRICS_JSON,
    CONFUSION_SUMMARY_CSV,
    FEATURE_IMPORTANCE_CSV,
    FEATURE_IMPORTANCE_JSON,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
CHART_OUTPUTS = {"feature_projections.png", "model_predictions.png"}
ALLOWED_OUTPUTS = CHART_OUTPUTS | set(CONFUSION_MATRIX_FILES.values())
ALLOWED_OUTPUTS |= {
    CONFUSION_CLASS_CSV,
    CONFUSION_SUMMARY_CSV,
    FEATURE_IMPORTANCE_CSV,
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision (macro)",
    "recall_macro": "Recall (macro)",
    "f1_macro": "F1 (macro)",
    "precision_weighted": "Precision (weighted)",
    "recall_weighted": "Recall (weighted)",
    "f1_weighted": "F1 (weighted)",
}

app = Flask(__name__)


def load_results() -> list[dict[str, Any]]:
    """Read model metrics from the analysis CSV, returning clear errors."""
    metrics_path = OUTPUT_DIR / "metrics.csv"
    if not metrics_path.is_file():
        return []

    with metrics_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in METRIC_LABELS:
            row[key] = float(row[key])
    return rows


def load_confusion_metrics() -> dict[str, dict[str, Any]]:
    """Load matrix-derived metrics for the dashboard when a report exists."""
    report_path = OUTPUT_DIR / CONFUSION_METRICS_JSON
    if not report_path.is_file():
        return {}
    with report_path.open(encoding="utf-8") as file:
        report = json.load(file)
    return report["models"]


def load_feature_importance() -> dict[str, Any]:
    """Load permutation-importance results for the feature dashboard."""
    report_path = OUTPUT_DIR / FEATURE_IMPORTANCE_JSON
    if not report_path.is_file():
        return {}
    with report_path.open(encoding="utf-8") as file:
        return json.load(file)


@app.get("/")
def dashboard():
    results = load_results()
    all_confusion_metrics = load_confusion_metrics()
    feature_report = load_feature_importance()
    best_model = max(results, key=lambda row: row["f1_macro"]) if results else None
    metric_data = [
        {
            "key": key,
            "label": label,
            "values": [
                {"model": row["model"], "value": row[key]} for row in results
            ],
        }
        for key, label in METRIC_LABELS.items()
    ]
    confusion_data = [
        {
            "model": model_name,
            "url": url_for("output_file", filename=filename),
            **all_confusion_metrics[model_name],
        }
        for model_name, filename in CONFUSION_MATRIX_FILES.items()
        if (OUTPUT_DIR / filename).is_file()
        and model_name in all_confusion_metrics
    ]
    feature_data = [
        {
            "model": model_name,
            **report,
        }
        for model_name, report in feature_report.get("models", {}).items()
    ]
    return render_template(
        "dashboard.html",
        results=results,
        best_model=best_model,
        metric_labels=METRIC_LABELS,
        metric_data=metric_data,
        charts_available=all((OUTPUT_DIR / name).is_file() for name in CHART_OUTPUTS),
        confusion_data=confusion_data,
        confusion_summary_csv=CONFUSION_SUMMARY_CSV,
        confusion_class_csv=CONFUSION_CLASS_CSV,
        confusion_metrics_available=all(
            (OUTPUT_DIR / filename).is_file()
            for filename in (CONFUSION_SUMMARY_CSV, CONFUSION_CLASS_CSV)
        ),
        feature_data=feature_data,
        feature_scoring=feature_report.get("scoring", "f1_macro"),
        feature_repeats=feature_report.get("n_repeats"),
        feature_importance_csv=FEATURE_IMPORTANCE_CSV,
        feature_importance_available=(OUTPUT_DIR / FEATURE_IMPORTANCE_CSV).is_file(),
    )


@app.get("/outputs/<path:filename>")
def output_file(filename: str):
    if filename not in ALLOWED_OUTPUTS:
        abort(404)
    if not (OUTPUT_DIR / filename).is_file():
        abort(404)
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
