"""ONNX export, quantization, and graph optimization for Wine classifiers."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxoptimizer
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import to_onnx
from sklearn.pipeline import Pipeline

from estimators import RegularizedDiscriminantAnalysis


LOGGER = logging.getLogger(__name__)
ONNX_OPSET = 17
QUANTIZABLE_OPS = {"Gemm", "MatMul"}
QUANTIZED_OPS = {
    "DynamicQuantizeMatMul",
    "MatMulInteger",
    "MatMulIntegerToFloat",
    "QLinearMatMul",
}


def _convert_rda(model: Pipeline) -> onnx.ModelProto:
    """Build an ONNX graph for the project's regularized discriminant model."""
    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]
    if not isinstance(classifier, RegularizedDiscriminantAnalysis):
        raise TypeError("The custom RDA converter requires an RDA classifier.")

    feature_count = classifier.n_features_in_
    initializers = [
        numpy_helper.from_array(
            np.asarray(scaler.mean_, dtype=np.float32), name="scaler_mean"
        ),
        numpy_helper.from_array(
            np.asarray(scaler.scale_, dtype=np.float32), name="scaler_scale"
        ),
    ]
    nodes = [
        helper.make_node("Sub", ["input", "scaler_mean"], ["centered_input"]),
        helper.make_node("Div", ["centered_input", "scaler_scale"], ["scaled_input"]),
    ]

    class_score_names: list[str] = []
    for index, covariance in enumerate(classifier.covariances_):
        mean_name = f"class_{index}_mean"
        precision_name = f"class_{index}_precision"
        offset_name = f"class_{index}_offset"
        centered_name = f"class_{index}_centered"
        transformed_name = f"class_{index}_transformed"
        product_name = f"class_{index}_product"
        distance_name = f"class_{index}_distance"
        score_name = f"class_{index}_score"
        initializers.extend(
            [
                numpy_helper.from_array(
                    np.asarray(classifier.means_[index], dtype=np.float32),
                    name=mean_name,
                ),
                numpy_helper.from_array(
                    np.asarray(np.linalg.inv(covariance), dtype=np.float32),
                    name=precision_name,
                ),
                numpy_helper.from_array(
                    np.asarray(
                        [
                            np.log(classifier.priors_[index])
                            - 0.5 * np.linalg.slogdet(covariance)[1]
                        ],
                        dtype=np.float32,
                    ),
                    name=offset_name,
                ),
            ]
        )
        axes_name = f"class_{index}_reduce_axis"
        initializers.append(
            numpy_helper.from_array(np.asarray([1], dtype=np.int64), name=axes_name)
        )
        nodes.extend(
            [
                helper.make_node(
                    "Sub", ["scaled_input", mean_name], [centered_name]
                ),
                helper.make_node(
                    "MatMul", [centered_name, precision_name], [transformed_name]
                ),
                helper.make_node(
                    "Mul", [centered_name, transformed_name], [product_name]
                ),
                helper.make_node(
                    "ReduceSum",
                    [product_name, axes_name],
                    [distance_name],
                    keepdims=1,
                ),
                helper.make_node(
                    "Mul",
                    [distance_name, "negative_half"],
                    [f"class_{index}_scaled_distance"],
                ),
                helper.make_node(
                    "Add",
                    [f"class_{index}_scaled_distance", offset_name],
                    [score_name],
                ),
            ]
        )
        class_score_names.append(score_name)

    initializers.append(
        numpy_helper.from_array(np.asarray([-0.5], dtype=np.float32), name="negative_half")
    )
    nodes.extend(
        [
            helper.make_node("Concat", class_score_names, ["class_scores"], axis=1),
            helper.make_node("ArgMax", ["class_scores"], ["predicted_index"], axis=1),
        ]
    )

    classes = np.asarray(classifier.classes_)
    if not np.issubdtype(classes.dtype, np.integer):
        raise TypeError("The RDA ONNX converter currently requires integer class labels.")
    initializers.append(
        numpy_helper.from_array(classes.astype(np.int64), name="class_labels")
    )
    nodes.append(
        helper.make_node(
            "Gather", ["class_labels", "predicted_index"], ["label"], axis=0
        )
    )

    graph = helper.make_graph(
        nodes,
        "RegularizedDiscriminantAnalysis",
        [
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT, [None, feature_count]
            )
        ],
        [helper.make_tensor_value_info("label", TensorProto.INT64, [None])],
        initializer=initializers,
    )
    model_proto = helper.make_model(
        graph,
        producer_name="LAB002",
        opset_imports=[helper.make_opsetid("", ONNX_OPSET)],
    )
    onnx.checker.check_model(model_proto)
    return model_proto


def _convert_model(model_name: str, model: Pipeline, sample: np.ndarray) -> onnx.ModelProto:
    if model_name == "RDA":
        return _convert_rda(model)
    return to_onnx(model, sample.astype(np.float32), target_opset=ONNX_OPSET)


def _optimize_model(input_path: Path, output_path: Path) -> None:
    model = onnx.load(input_path)
    optimized = onnxoptimizer.optimize(model)
    optimized = onnx.shape_inference.infer_shapes(optimized)
    onnx.checker.check_model(optimized)
    onnx.save_model(optimized, output_path)


def _predict_onnx(model_path: Path, samples: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: samples.astype(np.float32)})
    if not outputs:
        raise RuntimeError(f"ONNX model produced no outputs: {model_path}")
    return np.asarray(outputs[0]).reshape(-1)


def export_onnx_models(
    fitted_models: dict[str, Pipeline],
    models_dir: Path,
    validation_samples: np.ndarray,
    expected_predictions: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Export all classifiers with INT8 quantization and optimized graph fallback."""
    onnx_dir = models_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    model_reports: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="onnx-export-", dir=onnx_dir) as temp_dir:
        temp_path = Path(temp_dir)
        for model_name, model in fitted_models.items():
            filename = model_name.lower().replace(" + ", "_").replace(" ", "_")
            source_path = temp_path / f"{filename}.fp32.onnx"
            quantized_path = temp_path / f"{filename}.int8.onnx"
            optimized_float_path = temp_path / f"{filename}.optimized-fp32.onnx"
            final_path = onnx_dir / f"{filename}.onnx"

            converted = _convert_model(model_name, model, validation_samples[:1])
            onnx.checker.check_model(converted)
            onnx.save_model(converted, source_path)
            expected = np.asarray(expected_predictions[model_name]).reshape(-1)
            source_prediction = _predict_onnx(source_path, validation_samples)
            if not np.array_equal(source_prediction, expected):
                raise ValueError(
                    f"FP32 ONNX predictions differ from scikit-learn for {model_name}."
                )

            quantization = "float32"
            fallback_reason: str | None = None
            graph_has_quantizable_ops = any(
                node.domain in ("", "ai.onnx") and node.op_type in QUANTIZABLE_OPS
                for node in converted.graph.node
            )
            if graph_has_quantizable_ops:
                try:
                    quantize_dynamic(
                        str(source_path),
                        str(quantized_path),
                        weight_type=QuantType.QInt8,
                        per_channel=True,
                    )
                except (ValueError, RuntimeError) as error:
                    fallback_reason = f"quantization_failed: {error}"
                    LOGGER.warning("%s: %s", model_name, fallback_reason)
                else:
                    quantized_graph = onnx.load(quantized_path)
                    has_int8_ops = any(
                        node.op_type in QUANTIZED_OPS
                        or node.op_type.startswith("QLinear")
                        for node in quantized_graph.graph.node
                    )
                    if has_int8_ops:
                        optimized_quantized_path = temp_path / (
                            f"{filename}.optimized-int8.onnx"
                        )
                        _optimize_model(quantized_path, optimized_quantized_path)
                        quantized_prediction = _predict_onnx(
                            optimized_quantized_path, validation_samples
                        )
                        if np.array_equal(quantized_prediction, expected):
                            quantization = "dynamic_int8"
                            _optimize_model(quantized_path, final_path)
                        else:
                            fallback_reason = (
                                "quantized_predictions_differ_on_validation"
                            )
                    else:
                        fallback_reason = "no_int8_operators_after_quantization"
            else:
                fallback_reason = "no_supported_quantizable_operators"

            if quantization == "float32":
                _optimize_model(source_path, optimized_float_path)
                optimized_prediction = _predict_onnx(
                    optimized_float_path, validation_samples
                )
                if not np.array_equal(optimized_prediction, expected):
                    raise ValueError(
                        f"Optimized FP32 ONNX predictions differ from "
                        f"scikit-learn for {model_name}."
                    )
                onnx.save_model(onnx.load(optimized_float_path), final_path)

            model_reports[model_name] = {
                "file": final_path.name,
                "quantization": quantization,
                "fallback_reason": fallback_reason,
                "size_bytes": final_path.stat().st_size,
                "validation_predictions_match": True,
            }

    return {
        "format": "ONNX",
        "quantization_method": "ONNX Runtime dynamic signed INT8 where supported",
        "compaction": "ONNX graph optimization with onnxoptimizer",
        "validation": "Predictions must match the scikit-learn pipeline exactly.",
        "directory": "onnx",
        "models": model_reports,
    }
