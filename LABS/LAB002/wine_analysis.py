"""Reproducible comparison of classifiers on the public UCI Wine dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from estimators import RegularizedDiscriminantAnalysis
from onnx_export import export_onnx_models


RANDOM_STATE = 42
TEST_SIZE = 0.25
MODEL_NAMES = (
    "SVM",
    "Naive Bayes",
    "QDA",
    "FDA",
    "RDA",
    "PCA + SVM",
)
CONFUSION_MATRIX_FILES = {
    "SVM": "confusion_matrix_svm.png",
    "Naive Bayes": "confusion_matrix_naive_bayes.png",
    "QDA": "confusion_matrix_qda.png",
    "FDA": "confusion_matrix_fda.png",
    "RDA": "confusion_matrix_rda.png",
    "PCA + SVM": "confusion_matrix_pca_svm.png",
}
CONFUSION_METRICS_JSON = "confusion_metrics.json"
CONFUSION_SUMMARY_CSV = "confusion_summary.csv"
CONFUSION_CLASS_CSV = "confusion_class_metrics.csv"
FEATURE_IMPORTANCE_JSON = "feature_importance.json"
FEATURE_IMPORTANCE_CSV = "feature_importance.csv"
FEATURE_IMPORTANCE_REPEATS = 30
MODEL_ARTIFACT_FILES = {
    "SVM": "svm.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "QDA": "qda.joblib",
    "FDA": "fda.joblib",
    "RDA": "rda.joblib",
    "PCA + SVM": "pca_svm.joblib",
}
MODEL_MANIFEST_FILE = "manifest.json"
MODEL_ROLES = {
    "SVM": "Margine non lineare RBF: ogni feature influenza la posizione del campione rispetto ai confini decisionali.",
    "Naive Bayes": "Probabilita di classe da distribuzioni gaussiane per feature, assumendo indipendenza condizionale.",
    "QDA": "Distribuzione gaussiana per classe con media e covarianza specifiche; il confine puo essere quadratico.",
    "FDA": "Direzioni lineari che massimizzano la separazione tra classi rispetto alla variabilita interna.",
    "RDA": "Separazione quadratica con covarianze specifiche di classe regolarizzate verso covarianza pooled e sferica.",
    "PCA + SVM": "Le feature originali sono proiettate su due componenti PCA prima della SVM; l'importanza misura l'effetto indiretto tramite la proiezione.",
}
CLASS_METRIC_FIELDS = (
    "tp",
    "fp",
    "fn",
    "tn",
    "support",
    "predicted_support",
    "prevalence",
    "precision",
    "recall",
    "sensitivity",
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
AVERAGE_METRIC_FIELDS = (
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


def load_dataset() -> tuple[NDArray[np.float64], NDArray[Any], list[str], list[str]]:
    """Load the bundled, public UCI Wine dataset from scikit-learn."""
    dataset = load_wine()
    return (
        np.asarray(dataset.data, dtype=np.float64),
        np.asarray(dataset.target),
        list(dataset.feature_names),
        list(dataset.target_names),
    )


def build_models() -> dict[str, Pipeline]:
    """Create preprocessing and classifier pipelines fitted only on training data."""
    return {
        "SVM": Pipeline(
            [("scaler", StandardScaler()), ("classifier", SVC(kernel="rbf"))]
        ),
        "Naive Bayes": Pipeline(
            [("scaler", StandardScaler()), ("classifier", GaussianNB())]
        ),
        "QDA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", QuadraticDiscriminantAnalysis(reg_param=0.05)),
            ]
        ),
        "FDA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LinearDiscriminantAnalysis(solver="svd")),
            ]
        ),
        "RDA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", RegularizedDiscriminantAnalysis()),
            ]
        ),
        "PCA + SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
                ("classifier", SVC(kernel="rbf")),
            ]
        ),
    }


def calculate_metrics(
    y_true: NDArray[Any], y_predicted: NDArray[Any]
) -> dict[str, float]:
    """Calculate class-balanced and support-weighted classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "precision_macro": float(
            precision_score(y_true, y_predicted, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_predicted, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_predicted, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_predicted, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_predicted, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_predicted, average="weighted", zero_division=0)
        ),
    }


def _scatter_classes(
    axis: plt.Axes,
    coordinates: NDArray[np.float64],
    labels: NDArray[Any],
    class_names: list[str],
) -> None:
    colors = plt.get_cmap("tab10")
    for class_index, class_name in enumerate(class_names):
        mask = labels == class_index
        if np.any(mask):
            axis.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                label=class_name,
                color=colors(class_index),
                alpha=0.8,
                edgecolors="white",
                linewidths=0.4,
                s=36,
            )


def save_feature_scatter(
    output_path: Path,
    X_train: NDArray[np.float64],
    X_test: NDArray[np.float64],
    y_train: NDArray[Any],
    y_test: NDArray[Any],
    feature_names: list[str],
    class_names: list[str],
) -> NDArray[np.float64]:
    """Save test-set scatter projections; fit all projections on training data."""
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_train_scaled)
    pca_test = pca.transform(X_test_scaled)
    fda = LinearDiscriminantAnalysis(n_components=2, solver="svd").fit(
        X_train_scaled, y_train
    )
    fda_test = fda.transform(X_test_scaled)

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    _scatter_classes(axes[0], X_test[:, :2], y_test, class_names)
    axes[0].set_title("Feature originali (test)")
    axes[0].set_xlabel(feature_names[0])
    axes[0].set_ylabel(feature_names[1])

    pca_variance = float(pca.explained_variance_ratio_.sum() * 100.0)
    _scatter_classes(axes[1], pca_test, y_test, class_names)
    axes[1].set_title(f"PCA a 2 componenti (varianza: {pca_variance:.1f}%)")
    axes[1].set_xlabel("Componente principale 1")
    axes[1].set_ylabel("Componente principale 2")

    _scatter_classes(axes[2], fda_test, y_test, class_names)
    axes[2].set_title("FDA / LDA (test)")
    axes[2].set_xlabel("Discriminante lineare 1")
    axes[2].set_ylabel("Discriminante lineare 2")

    for axis in axes:
        axis.legend(title="Classe", fontsize=8)
        axis.grid(alpha=0.2)
    figure.suptitle("Dataset originale e proiezioni — campioni di test")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return pca_test


def save_model_predictions(
    output_path: Path,
    coordinates: NDArray[np.float64],
    predictions: dict[str, NDArray[Any]],
    class_names: list[str],
) -> None:
    """Plot test predictions in one shared PCA projection for comparison."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    for axis, model_name in zip(axes.flat, MODEL_NAMES, strict=True):
        _scatter_classes(axis, coordinates, predictions[model_name], class_names)
        axis.set_title(model_name)
        axis.set_xlabel("Componente principale 1")
        axis.set_ylabel("Componente principale 2")
        axis.grid(alpha=0.2)
        axis.legend(title="Classe predetta", fontsize=8)

    figure.suptitle(
        "Predizioni sui campioni di test, visualizzate nella proiezione PCA comune"
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_confusion_matrix(
    output_path: Path,
    model_name: str,
    y_true: NDArray[Any],
    y_predicted: NDArray[Any],
    class_names: list[str],
) -> NDArray[np.int64]:
    """Save a labeled confusion matrix for a model's held-out predictions."""
    matrix = confusion_matrix(
        y_true,
        y_predicted,
        labels=np.arange(len(class_names)),
    )
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Numero di campioni")
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Classe predetta",
        ylabel="Classe reale",
        title=model_name,
    )
    axis.tick_params(axis="x", labelrotation=30)
    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[row_index, column_index] > threshold
                    else "black"
                ),
                fontweight="bold",
            )
    figure.suptitle("Matrice di confusione — test set")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return matrix


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _f_beta(
    precision: float | None, recall: float | None, beta: float
) -> float | None:
    if precision is None or recall is None:
        return None
    beta_squared = beta**2
    return _safe_ratio(
        (1.0 + beta_squared) * precision * recall,
        beta_squared * precision + recall,
    )


def _average_class_metric(
    classes: list[dict[str, int | float | None]],
    metric: str,
    weights: NDArray[np.float64] | None = None,
) -> float:
    values = np.array(
        [0.0 if row[metric] is None else float(row[metric]) for row in classes]
    )
    return float(np.average(values, weights=weights))


def calculate_confusion_metrics(
    matrix: NDArray[Any], class_names: list[str]
) -> dict[str, Any]:
    """Derive standard multiclass and one-vs-rest measures from a confusion matrix.

    Undefined per-class ratios are ``None``. Macro and support-weighted averages
    use zero for those undefined entries, matching the project's zero-division
    convention for aggregate classification metrics.
    """
    counts = np.asarray(matrix)
    if (
        counts.ndim != 2
        or counts.shape[0] != counts.shape[1]
        or counts.shape[0] != len(class_names)
        or counts.size == 0
    ):
        raise ValueError("The confusion matrix must be square and match class_names.")
    if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("The confusion matrix must contain non-negative integer counts.")

    counts = counts.astype(np.int64, copy=False)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("Cannot calculate metrics from an empty confusion matrix.")

    class_metrics: list[dict[str, int | float | None]] = []
    for index, class_name in enumerate(class_names):
        tp = int(counts[index, index])
        fp = int(counts[:, index].sum()) - tp
        fn = int(counts[index, :].sum()) - tp
        tn = total - tp - fp - fn
        support = tp + fn
        predicted_support = tp + fp

        precision = _safe_ratio(tp, tp + fp)
        recall = _safe_ratio(tp, tp + fn)
        specificity = _safe_ratio(tn, tn + fp)
        npv = _safe_ratio(tn, tn + fn)
        f1 = _f_beta(precision, recall, beta=1.0)
        fpr = _safe_ratio(fp, fp + tn)
        fnr = _safe_ratio(fn, fn + tp)
        fdr = _safe_ratio(fp, fp + tp)
        false_omission_rate = _safe_ratio(fn, fn + tn)
        balanced_accuracy = (
            None
            if recall is None or specificity is None
            else (recall + specificity) / 2.0
        )
        class_mcc_denominator = np.sqrt(
            (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        )
        class_mcc = _safe_ratio(tp * tn - fp * fn, float(class_mcc_denominator))

        class_metrics.append(
            {
                "class": class_name,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "support": support,
                "predicted_support": predicted_support,
                "prevalence": support / total,
                "precision": precision,
                "recall": recall,
                "sensitivity": recall,
                "specificity": specificity,
                "f1": f1,
                "f0_5": _f_beta(precision, recall, beta=0.5),
                "f2": _f_beta(precision, recall, beta=2.0),
                "jaccard": _safe_ratio(tp, tp + fp + fn),
                "npv": npv,
                "fpr": fpr,
                "fnr": fnr,
                "fdr": fdr,
                "for": false_omission_rate,
                "one_vs_rest_accuracy": _safe_ratio(tp + tn, total),
                "balanced_accuracy": balanced_accuracy,
                "g_mean": (
                    None
                    if recall is None or specificity is None
                    else float(np.sqrt(recall * specificity))
                ),
                "youden_j": (
                    None
                    if recall is None or specificity is None
                    else recall + specificity - 1.0
                ),
                "markedness": (
                    None if precision is None or npv is None else precision + npv - 1.0
                ),
                "mcc": class_mcc,
            }
        )

    supports = np.array([int(row["support"]) for row in class_metrics], dtype=float)
    averages: dict[str, dict[str, float | None]] = {}
    for average_name, weights in (
        ("macro", None),
        ("weighted", supports),
    ):
        averages[average_name] = {
            metric: _average_class_metric(class_metrics, metric, weights)
            for metric in AVERAGE_METRIC_FIELDS
        }

    true_positive = int(np.trace(counts))
    false_positive = int(counts.sum(axis=0).sum()) - true_positive
    false_negative = int(counts.sum(axis=1).sum()) - true_positive
    micro_precision = _safe_ratio(true_positive, true_positive + false_positive)
    micro_recall = _safe_ratio(true_positive, true_positive + false_negative)
    averages["micro"] = {
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": _f_beta(micro_precision, micro_recall, beta=1.0),
        "f0_5": _f_beta(micro_precision, micro_recall, beta=0.5),
        "f2": _f_beta(micro_precision, micro_recall, beta=2.0),
        "jaccard": _safe_ratio(
            true_positive, true_positive + false_positive + false_negative
        ),
    }

    true_supports = counts.sum(axis=1).astype(float)
    predicted_supports = counts.sum(axis=0).astype(float)
    accuracy = float(true_positive / total)
    expected_accuracy = float(np.dot(true_supports, predicted_supports) / total**2)
    mcc_denominator = np.sqrt(
        (total**2 - np.dot(predicted_supports, predicted_supports))
        * (total**2 - np.dot(true_supports, true_supports))
    )
    summary = {
        "sample_count": total,
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "balanced_accuracy": averages["macro"]["recall"],
        "mcc_multiclass": _safe_ratio(
            total * true_positive - np.dot(true_supports, predicted_supports),
            float(mcc_denominator),
        ),
        "cohen_kappa": _safe_ratio(
            accuracy - expected_accuracy, 1.0 - expected_accuracy
        ),
    }
    return {"summary": summary, "averages": averages, "classes": class_metrics}


def save_confusion_metric_reports(
    output_dir: Path, model_reports: dict[str, dict[str, Any]]
) -> None:
    """Persist full matrix-derived metrics as JSON and two analysis-friendly CSVs."""
    json_path = output_dir / CONFUSION_METRICS_JSON
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {"models": model_reports},
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    summary_fields = [
        "model",
        "sample_count",
        "accuracy",
        "error_rate",
        "balanced_accuracy",
        "mcc_multiclass",
        "cohen_kappa",
        *[
            f"{average}_{metric}"
            for average in ("macro", "weighted", "micro")
            for metric in AVERAGE_METRIC_FIELDS
        ],
    ]
    with (output_dir / CONFUSION_SUMMARY_CSV).open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=summary_fields)
        writer.writeheader()
        for model_name, report in model_reports.items():
            row: dict[str, Any] = {"model": model_name, **report["summary"]}
            row.update(
                {
                    f"{average}_{metric}": value
                    for average, values in report["averages"].items()
                    for metric, value in values.items()
                }
            )
            writer.writerow(row)

    class_fields = ["model", "class", *CLASS_METRIC_FIELDS]
    with (output_dir / CONFUSION_CLASS_CSV).open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=class_fields)
        writer.writeheader()
        for model_name, report in model_reports.items():
            for class_row in report["classes"]:
                writer.writerow({"model": model_name, **class_row})


def calculate_feature_importance(
    model: Pipeline,
    model_name: str,
    X_test: NDArray[np.float64],
    y_test: NDArray[Any],
    feature_names: list[str],
) -> list[dict[str, str | float | int]]:
    """Estimate each raw input feature's effect on held-out macro F1."""
    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=FEATURE_IMPORTANCE_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    order = np.argsort(-importance.importances_mean, kind="stable")
    return [
        {
            "model": model_name,
            "model_role": MODEL_ROLES[model_name],
            "feature": feature_names[index],
            "mean_f1_drop": float(importance.importances_mean[index]),
            "std_f1_drop": float(importance.importances_std[index]),
            "rank": rank,
        }
        for rank, index in enumerate(order, start=1)
    ]


def save_feature_importance_reports(
    output_dir: Path, model_reports: dict[str, dict[str, Any]]
) -> None:
    """Save permutation importance as a JSON dashboard report and flat CSV."""
    with (output_dir / FEATURE_IMPORTANCE_JSON).open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "scoring": "f1_macro",
                "n_repeats": FEATURE_IMPORTANCE_REPEATS,
                "random_state": RANDOM_STATE,
                "models": model_reports,
            },
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    fields = [
        "model",
        "model_role",
        "baseline_f1_macro",
        "feature",
        "rank",
        "mean_f1_drop",
        "std_f1_drop",
        "scoring",
        "n_repeats",
    ]
    with (output_dir / FEATURE_IMPORTANCE_CSV).open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for model_name, report in model_reports.items():
            for feature in report["features"]:
                writer.writerow(
                    {
                        "model": model_name,
                        "model_role": report["role"],
                        "baseline_f1_macro": report["baseline_f1_macro"],
                        **feature,
                        "scoring": "f1_macro",
                        "n_repeats": FEATURE_IMPORTANCE_REPEATS,
                    }
                )


def save_model_artifacts(
    output_dir: Path,
    fitted_models: dict[str, Pipeline],
    feature_names: list[str],
    class_names: list[str],
    training_sample_count: int,
    test_sample_count: int,
) -> Path:
    """Persist fitted pipelines and a manifest under ``output_dir/models``."""
    if set(fitted_models) != set(MODEL_ARTIFACT_FILES):
        raise ValueError("A fitted pipeline is required for every configured model.")

    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_metadata: dict[str, dict[str, str]] = {}
    for model_name, model in fitted_models.items():
        filename = MODEL_ARTIFACT_FILES[model_name]
        joblib.dump(model, models_dir / filename, compress=3)
        model_metadata[model_name] = {
            "file": filename,
            "role": MODEL_ROLES[model_name],
        }

    manifest = {
        "format": "joblib",
        "format_version": 1,
        "dataset": "UCI Wine via sklearn.datasets.load_wine",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_sample_count": training_sample_count,
        "test_sample_count": test_sample_count,
        "feature_names": feature_names,
        "class_names": class_names,
        "models": model_metadata,
    }
    with (models_dir / MODEL_MANIFEST_FILE).open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    return models_dir


def load_saved_model(model_dir: Path, model_name: str) -> Pipeline:
    """Load a persisted pipeline by its display name from a trusted directory."""
    if model_name not in MODEL_ARTIFACT_FILES:
        raise ValueError(
            f"Unknown model {model_name!r}; expected one of {tuple(MODEL_ARTIFACT_FILES)}."
        )
    artifact_path = model_dir / MODEL_ARTIFACT_FILES[model_name]
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {artifact_path}")

    model = joblib.load(artifact_path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Saved artifact is not a scikit-learn Pipeline: {artifact_path}")
    return model


def run_analysis(output_dir: Path) -> list[dict[str, float | str]]:
    """Fit, evaluate, and save the complete reproducible comparison."""
    X, y, feature_names, class_names = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    pca_test = save_feature_scatter(
        output_dir / "feature_projections.png",
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        class_names,
    )

    results: list[dict[str, float | str]] = []
    predictions: dict[str, NDArray[Any]] = {}
    confusion_reports: dict[str, dict[str, Any]] = {}
    feature_reports: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}
    for model_name, model in build_models().items():
        model.fit(X_train, y_train)
        fitted_models[model_name] = model
        predicted = model.predict(X_test)
        predictions[model_name] = predicted
        model_metrics = calculate_metrics(y_test, predicted)
        results.append({"model": model_name, **model_metrics})
        feature_reports[model_name] = {
            "role": MODEL_ROLES[model_name],
            "baseline_f1_macro": model_metrics["f1_macro"],
            "features": calculate_feature_importance(
                model,
                model_name,
                X_test,
                y_test,
                feature_names,
            ),
        }
        matrix = save_confusion_matrix(
            output_dir / CONFUSION_MATRIX_FILES[model_name],
            model_name,
            y_test,
            predicted,
            class_names,
        )
        confusion_reports[model_name] = calculate_confusion_metrics(
            matrix, class_names
        )

    save_model_predictions(
        output_dir / "model_predictions.png",
        pca_test,
        predictions,
        class_names,
    )

    metric_fields = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ]
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", *metric_fields])
        writer.writeheader()
        writer.writerows(results)
    save_confusion_metric_reports(output_dir, confusion_reports)
    save_feature_importance_reports(output_dir, feature_reports)
    models_dir = save_model_artifacts(
        output_dir,
        fitted_models,
        feature_names,
        class_names,
        X_train.shape[0],
        X_test.shape[0],
    )
    onnx_report = export_onnx_models(
        fitted_models,
        models_dir,
        X_test,
        predictions,
    )
    manifest_path = models_dir / MODEL_MANIFEST_FILE
    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    manifest["onnx"] = onnx_report
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Confronta classificatori e proiezioni sul dataset UCI Wine."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Cartella in cui salvare metriche e grafici (default: outputs).",
    )
    args = parser.parse_args()

    results = run_analysis(args.output_dir)
    print(f"Risultati salvati in: {args.output_dir.resolve()}")
    print(f"{'Modello':<14} {'Accuracy':>10} {'F1 macro':>10} {'F1 weighted':>13}")
    for result in results:
        print(
            f"{result['model']:<14} {result['accuracy']:>10.3f} "
            f"{result['f1_macro']:>10.3f} {result['f1_weighted']:>13.3f}"
        )


if __name__ == "__main__":
    main()


