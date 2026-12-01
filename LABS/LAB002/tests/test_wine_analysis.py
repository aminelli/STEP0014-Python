import csv
import json

import numpy as np
import pytest
from sklearn.datasets import load_wine

from wine_analysis import (
    CONFUSION_CLASS_CSV,
    CONFUSION_MATRIX_FILES,
    CONFUSION_METRICS_JSON,
    CONFUSION_SUMMARY_CSV,
    FEATURE_IMPORTANCE_CSV,
    FEATURE_IMPORTANCE_JSON,
    RegularizedDiscriminantAnalysis,
    build_models,
    calculate_confusion_metrics,
    load_saved_model,
    run_analysis,
    save_confusion_matrix,
)


def test_rda_fits_and_predicts_all_classes() -> None:
    dataset = load_wine()
    model = RegularizedDiscriminantAnalysis().fit(dataset.data, dataset.target)

    predictions = model.predict(dataset.data[:12])

    assert predictions.shape == (12,)
    assert set(predictions).issubset(set(dataset.target))
    assert np.isfinite(model._class_scores(dataset.data[:12])).all()


@pytest.mark.parametrize(
    ("parameter", "value"),
    [("alpha", -0.1), ("gamma", 1.1), ("covariance_floor", 0.0)],
)
def test_rda_rejects_invalid_regularization(
    parameter: str, value: float
) -> None:
    with pytest.raises(ValueError):
        RegularizedDiscriminantAnalysis(**{parameter: value}).fit(
            np.array([[0.0], [1.0], [2.0], [3.0]]),
            np.array([0, 0, 1, 1]),
        )


def test_model_pipelines_include_expected_comparisons() -> None:
    models = build_models()

    assert tuple(models) == (
        "SVM",
        "Naive Bayes",
        "QDA",
        "FDA",
        "RDA",
        "PCA + SVM",
    )
    assert "pca" in models["PCA + SVM"].named_steps


def test_confusion_matrix_counts_match_predictions(tmp_path) -> None:
    matrix = save_confusion_matrix(
        tmp_path / "confusion_matrix.png",
        "Test model",
        np.array([0, 0, 1, 1, 2]),
        np.array([0, 1, 1, 2, 2]),
        ["class_0", "class_1", "class_2"],
    )

    np.testing.assert_array_equal(
        matrix,
        np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]]),
    )
    assert (tmp_path / "confusion_matrix.png").is_file()


def test_confusion_metrics_include_multiclass_and_per_class_coefficients() -> None:
    report = calculate_confusion_metrics(
        np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]]),
        ["class_0", "class_1", "class_2"],
    )

    assert report["summary"]["sample_count"] == 5
    assert report["summary"]["accuracy"] == pytest.approx(0.6)
    assert report["summary"]["mcc_multiclass"] == pytest.approx(0.4375)
    assert report["summary"]["cohen_kappa"] == pytest.approx(0.4117647)
    assert report["averages"]["macro"]["precision"] == pytest.approx(2 / 3)
    assert report["averages"]["micro"]["f1"] == pytest.approx(0.6)
    assert report["classes"][0]["specificity"] == pytest.approx(1.0)
    assert report["classes"][0]["f1"] == pytest.approx(2 / 3)
    assert report["classes"][0]["tp"] == 1
    assert report["classes"][0]["fn"] == 1


def test_undefined_per_class_metrics_are_marked_as_missing() -> None:
    report = calculate_confusion_metrics(
        np.array([[3, 0], [1, 0]]),
        ["class_0", "class_1"],
    )

    assert report["classes"][1]["precision"] is None
    assert report["classes"][1]["f1"] is None
    assert report["averages"]["macro"]["precision"] == pytest.approx(0.375)


def test_run_analysis_saves_metrics_and_scatter_plots(tmp_path) -> None:
    results = run_analysis(tmp_path)

    assert [result["model"] for result in results] == [
        "SVM",
        "Naive Bayes",
        "QDA",
        "FDA",
        "RDA",
        "PCA + SVM",
    ]
    assert all(0.0 <= result["accuracy"] <= 1.0 for result in results)
    with (tmp_path / "metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 6
    assert {"precision_macro", "recall_macro", "f1_macro"}.issubset(rows[0])
    for filename in ("feature_projections.png", "model_predictions.png"):
        assert (tmp_path / filename).is_file()
        assert (tmp_path / filename).stat().st_size > 0
    for filename in CONFUSION_MATRIX_FILES.values():
        assert (tmp_path / filename).is_file()
        assert (tmp_path / filename).stat().st_size > 0
    with (tmp_path / CONFUSION_METRICS_JSON).open(encoding="utf-8") as file:
        report = json.load(file)
    assert len(report["models"]) == 6
    with (tmp_path / CONFUSION_SUMMARY_CSV).open(
        newline="", encoding="utf-8"
    ) as file:
        assert len(list(csv.DictReader(file))) == 6
    with (tmp_path / CONFUSION_CLASS_CSV).open(
        newline="", encoding="utf-8"
    ) as file:
        assert len(list(csv.DictReader(file))) == 18
    with (tmp_path / FEATURE_IMPORTANCE_JSON).open(encoding="utf-8") as file:
        feature_report = json.load(file)
    assert feature_report["scoring"] == "f1_macro"
    assert len(feature_report["models"]) == 6
    assert all(
        len(report["features"]) == 13
        for report in feature_report["models"].values()
    )
    with (tmp_path / FEATURE_IMPORTANCE_CSV).open(
        newline="", encoding="utf-8"
    ) as file:
        feature_rows = list(csv.DictReader(file))
    assert len(feature_rows) == 78
    assert {"mean_f1_drop", "std_f1_drop", "rank"}.issubset(feature_rows[0])

    models_dir = tmp_path / "models"
    with (models_dir / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    assert manifest["training_sample_count"] + manifest["test_sample_count"] == 178
    assert len(manifest["feature_names"]) == 13
    assert len(manifest["models"]) == 6
    for model_name in manifest["models"]:
        reloaded_model = load_saved_model(models_dir, model_name)
        assert reloaded_model.predict(load_wine().data[:5]).shape == (5,)
        assert (models_dir / manifest["models"][model_name]["file"]).is_file()
    onnx_report = manifest["onnx"]
    assert len(onnx_report["models"]) == 6
    assert onnx_report["compaction"] == "ONNX graph optimization with onnxoptimizer"
    for model_report in onnx_report["models"].values():
        assert model_report["quantization"] in {"dynamic_int8", "float32"}
        assert model_report["validation_predictions_match"] is True
        assert (models_dir / "onnx" / model_report["file"]).is_file()
