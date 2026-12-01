import csv
import json

import app as dashboard_app
from wine_analysis import (
    CONFUSION_CLASS_CSV,
    CONFUSION_METRICS_JSON,
    CONFUSION_SUMMARY_CSV,
    FEATURE_IMPORTANCE_CSV,
    FEATURE_IMPORTANCE_JSON,
)


def _write_metrics(path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "precision_weighted",
                "recall_weighted",
                "f1_weighted",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "model": "SVM",
                "accuracy": 0.9,
                "precision_macro": 0.9,
                "recall_macro": 0.9,
                "f1_macro": 0.9,
                "precision_weighted": 0.9,
                "recall_weighted": 0.9,
                "f1_weighted": 0.9,
            }
        )


def _write_confusion_metrics(path):
    class_metrics = {
        "class": "class_0",
        "support": 3,
        "predicted_support": 3,
        "tp": 3,
        "fp": 0,
        "fn": 0,
        "tn": 2,
        "prevalence": 0.6,
        "precision": 1.0,
        "recall": 1.0,
        "sensitivity": 1.0,
        "specificity": 1.0,
        "f1": 1.0,
        "f0_5": 1.0,
        "f2": 1.0,
        "jaccard": 1.0,
        "npv": 1.0,
        "fpr": 0.0,
        "fnr": 0.0,
        "fdr": 0.0,
        "for": 0.0,
        "one_vs_rest_accuracy": 1.0,
        "balanced_accuracy": 1.0,
        "g_mean": 1.0,
        "youden_j": 1.0,
        "markedness": 1.0,
        "mcc": 1.0,
    }
    averages = {
        average: {
            metric: 0.9
            for metric in (
                "precision",
                "recall",
                "specificity",
                "f1",
                "f0_5",
                "f2",
                "jaccard",
                "npv",
                "fpr",
                "fnr",
                "fdr",
                "for",
                "one_vs_rest_accuracy",
                "balanced_accuracy",
                "g_mean",
                "youden_j",
                "markedness",
                "mcc",
            )
        }
        for average in ("macro", "weighted", "micro")
    }
    path.write_text(
        json.dumps(
            {
                "models": {
                    "SVM": {
                        "summary": {
                            "sample_count": 5,
                            "accuracy": 0.9,
                            "error_rate": 0.1,
                            "balanced_accuracy": 0.9,
                            "mcc_multiclass": 0.8,
                            "cohen_kappa": 0.75,
                        },
                        "averages": averages,
                        "classes": [class_metrics],
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def _write_feature_importance(path):
    path.write_text(
        json.dumps(
            {
                "scoring": "f1_macro",
                "n_repeats": 30,
                "random_state": 42,
                "models": {
                    "SVM": {
                        "role": "RBF classifier",
                        "baseline_f1_macro": 0.9,
                        "features": [
                            {
                                "model": "SVM",
                                "model_role": "RBF classifier",
                                "feature": "alcohol",
                                "mean_f1_drop": 0.1,
                                "std_f1_drop": 0.01,
                                "rank": 1,
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_dashboard_renders_metrics_and_comparison_chart(tmp_path, monkeypatch):
    _write_metrics(tmp_path / "metrics.csv")
    _write_confusion_metrics(tmp_path / CONFUSION_METRICS_JSON)
    _write_feature_importance(tmp_path / FEATURE_IMPORTANCE_JSON)
    (tmp_path / "feature_projections.png").write_bytes(b"test-image")
    (tmp_path / "model_predictions.png").write_bytes(b"test-image")
    (tmp_path / "confusion_matrix_svm.png").write_bytes(b"test-matrix")
    (tmp_path / CONFUSION_SUMMARY_CSV).write_text("model,accuracy\nSVM,0.9\n")
    (tmp_path / CONFUSION_CLASS_CSV).write_text("model,class,f1\nSVM,class_0,1.0\n")
    (tmp_path / FEATURE_IMPORTANCE_CSV).write_text("model,feature\nSVM,alcohol\n")
    monkeypatch.setattr(dashboard_app, "OUTPUT_DIR", tmp_path)
    dashboard_app.app.config.update(TESTING=True)

    response = dashboard_app.app.test_client().get("/")

    assert response.status_code == 200
    assert b"SVM" in response.data
    assert b"F1 macro" in response.data
    assert b"metric-select" in response.data
    assert b"confusion-select" in response.data
    assert b"confusion_matrix_svm.png" in response.data
    assert b"Metriche one-vs-rest per classe" in response.data
    assert b"mcc_multiclass" in response.data
    assert b"confusion_summary.csv" in response.data
    assert b"feature-model-select" in response.data
    assert b"Importanza delle feature" in response.data
    assert b"feature_importance.csv" in response.data
    assert b"feature_projections.png" in response.data


def test_output_route_serves_confusion_matrices(tmp_path, monkeypatch):
    filename = "confusion_matrix_svm.png"
    (tmp_path / filename).write_bytes(b"confusion-matrix")
    monkeypatch.setattr(dashboard_app, "OUTPUT_DIR", tmp_path)

    response = dashboard_app.app.test_client().get(f"/outputs/{filename}")

    assert response.status_code == 200
    assert response.data == b"confusion-matrix"


def test_output_route_serves_feature_importance_csv(tmp_path, monkeypatch):
    (tmp_path / FEATURE_IMPORTANCE_CSV).write_text("feature,mean_f1_drop\nx,0.1\n")
    monkeypatch.setattr(dashboard_app, "OUTPUT_DIR", tmp_path)

    response = dashboard_app.app.test_client().get(
        f"/outputs/{FEATURE_IMPORTANCE_CSV}"
    )

    assert response.status_code == 200
    assert b"mean_f1_drop" in response.data


def test_dashboard_shows_action_when_results_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard_app, "OUTPUT_DIR", tmp_path)
    dashboard_app.app.config.update(TESTING=True)

    response = dashboard_app.app.test_client().get("/")

    assert response.status_code == 200
    assert "Non ci sono ancora risultati".encode() in response.data
    assert b"python wine_analysis.py" in response.data


def test_output_route_only_serves_known_chart_files(tmp_path, monkeypatch):
    (tmp_path / "feature_projections.png").write_bytes(b"known-chart")
    (tmp_path / "private.txt").write_text("not public", encoding="utf-8")
    monkeypatch.setattr(dashboard_app, "OUTPUT_DIR", tmp_path)
    client = dashboard_app.app.test_client()

    image_response = client.get("/outputs/feature_projections.png")
    private_response = client.get("/outputs/private.txt")

    assert image_response.status_code == 200
    assert image_response.data == b"known-chart"
    assert private_response.status_code == 404
