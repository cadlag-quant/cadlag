# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Predictive validation stage for training pipelines."""

from __future__ import annotations

import asyncio
import contextlib
import math
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl

from cadlag_ce.core import user_code
from cadlag_ce.core.validation_criteria import PREDICTIVE_CRITERIA
from cadlag_ce.execution.model_runtime import create_model_runtime
from cadlag_ce.pipeline.input_shaper import SlidingWindowShaper, sample_window_end_rows
from cadlag_ce.pipeline.stages.trainer_execution import OwnedFolder, trainer_file_module
from cadlag_ce.pipeline.types import (
    PipelineError,
    PredictiveMetrics,
    StageResult,
    TrainingContext,
    ValidationConfig,
    applied_criteria,
    criteria_record,
    predictive_misses,
)

if TYPE_CHECKING:
    from cadlag_ce.core.domain import PredictionOutput

_INFER_ENTRY = "cadlag_ce.pipeline.stages.predictive_validation:infer_entry"


_ZERO_FORECAST_BUILDERS = frozenset({"cadlag_sdk.labels:ForwardReturn", "cadlag_sdk.labels:ForwardChange"})
_SOURCE_FORECAST_BUILDER = "cadlag_sdk.labels:ForwardValue"


async def stage_predictive_validation(context: TrainingContext) -> StageResult:
    """Compute predictive metrics on validation samples and apply the predictive validation gate."""
    registry = _require_registry(context)
    if not context.model_version_id:
        return StageResult(status="FAILED", error="PredictiveValidation requires model_version_id")

    model_artifact = await registry.model.get(context.model_version_id)
    context.__dict__["_model_artifact"] = model_artifact
    await registry.model.update_status(context.model_version_id, "VALIDATING")

    predictions = await asyncio.to_thread(_predict_on_val, context)
    # The last read of a cancel: one received after it leaves the ordinary result.
    control = context.config.get("run_control")
    if control is not None and control.cause is not None:
        control.took_effect = True
        return StageResult(status="FAILED", error=control.stop_message)
    criteria = applied_criteria(context.validation_config)
    metrics = _metrics_for_predictions(context, predictions, criteria)
    samples_scored = int(predictions["samples_scored"])
    misses = predictive_misses(
        metrics, criteria, [f"dim_{index}" for index in range(len(predictions["label_columns"]))]
    )
    context.predictive_metrics = metrics
    context.predictive_pass = not misses

    # The criteria applied are kept beside the measured values, so the verdict can be recomputed later.
    output = {
        "predictive_metrics": metrics.__dict__,
        "samples_scored": samples_scored,
        "criteria": criteria_record(criteria, PREDICTIVE_CRITERIA[metrics.output_type]),
    }
    if context.predictive_pass:
        await registry.model.update_status(context.model_version_id, "VALIDATED")
        return StageResult(status="COMPLETED", output=output)

    return StageResult(
        status="FAILED",
        output=output,
        error=f"Predictive validation gate failed: {'; '.join(misses)}",
    )


def _predict_on_val(context: TrainingContext) -> dict[str, Any]:
    """Run batch inference on the validation partition's sample rows only."""
    model_artifact = context.__dict__.get("_model_artifact")
    if model_artifact is None:
        raise PipelineError("PredictiveValidation requires a loaded model artifact")
    if context.val_data is None:
        raise PipelineError("PredictiveValidation requires val_data")
    if "timestamp" not in context.val_data.columns:
        raise PipelineError("PredictiveValidation requires a 'timestamp' column on val_data")

    model_config = _model_config(model_artifact)
    output_type = str(model_config.get("output_type", "classification"))
    label_columns = _registered_label_columns(model_config, output_type, context.val_data.columns)

    shaper = context.config.get("input_shaper")
    if shaper is None:
        shaper = SlidingWindowShaper()
    samples, timestamps = shaper.shape_batch(context.val_data, model_config)

    window_size = max(int(model_config.get("window_size", 1)), 1)
    valid_rows = sample_window_end_rows(context.val_data, label_columns, window_size)
    val_timestamps = context.val_data["timestamp"].to_list()
    sample_ts_to_row = {val_timestamps[int(row)]: int(row) for row in valid_rows}

    keep_sample_indices: list[int] = []
    keep_val_rows: list[int] = []
    for idx, ts in enumerate(timestamps):
        row = sample_ts_to_row.get(ts)
        if row is not None:
            keep_sample_indices.append(idx)
            keep_val_rows.append(row)

    if not keep_sample_indices:
        raise PipelineError("No validation window ends on a sample row")

    filtered_samples = samples[keep_sample_indices]
    if output_type == "multi_output":
        actual = cast("list[Any]", context.val_data.select(label_columns).to_numpy()[keep_val_rows].tolist())
    else:
        col_values = context.val_data[label_columns[0]].to_list()
        actual = [col_values[row] for row in keep_val_rows]

    predicted = _run_inference(
        InferenceCall(
            model_artifact=model_artifact,
            samples=filtered_samples,
            output_type=output_type,
            trainer_file=trainer_file_module(context.trainer_module),
        ),
        context.config.get("run_control"),
    )
    return {
        "output_type": output_type,
        "actual": actual,
        "predicted": predicted,
        "class_indices": _class_indices(context.label_schema, model_config)
        if output_type == "classification"
        else None,
        "samples_scored": len(actual),
        "timestamps": [val_timestamps[row] for row in keep_val_rows],
        "label_columns": label_columns,
    }


@dataclass
class InferenceCall:
    """The gate's inference for one model, handed to the inference runner.

    Attributes:
        model_artifact: The registered model.
        samples: The shaped validation samples.
        output_type: The model's output type.
        trainer_file: The module name and file of a trainer named by a file path, whose classes the model may use.
        on_start: Receives the running call, so it can be stopped.
    """

    model_artifact: Any
    samples: Any
    output_type: str
    trainer_file: tuple[str, str] | None = None
    on_start: Callable[[user_code.ChildCall], None] | None = None


def infer_in_child(call: InferenceCall) -> list[Any]:
    """Load the model and predict on the samples in a new child process; return the predicted values only.

    The samples go to a private scratch folder that is removed when the call ends.
    """
    artifact = call.model_artifact
    scratch = OwnedFolder.made(Path(tempfile.mkdtemp(prefix="cadlag-gate-")), "scratch folder")
    try:
        samples_path = scratch.path / "samples.npy"
        np.save(samples_path, np.asarray(call.samples), allow_pickle=False)
        payload = {
            "model": {
                "framework": artifact.framework,
                "model_path": str(artifact.model_path),
                "model_file": artifact.model_file,
                "config_json": user_code.json_value(_model_config(artifact)),
            },
            "samples_path": str(samples_path),
            "output_type": call.output_type,
            "trainer_file": list(call.trainer_file) if call.trainer_file is not None else None,
        }
        return list(user_code.run(_INFER_ENTRY, payload, timeout=None, on_start=call.on_start))
    finally:
        scratch.discard()


def infer_in_process(call: InferenceCall) -> list[Any]:
    """Run the same inference in this process on the model object given, for tests."""
    if call.on_start is not None:
        call.on_start(user_code.ChildCall(None, time.monotonic()))
    return _predict_values(call.model_artifact, call.samples, call.output_type)


run_inference: Callable[[InferenceCall], list[Any]] = infer_in_child
"""The inference runner the stage calls; tests may set it to :func:`infer_in_process`."""


def infer_entry(payload: dict[str, Any]) -> list[Any]:
    """In the gate's child: load the model, predict on the samples and return the predicted values."""
    artifact = SimpleNamespace(**payload["model"])
    samples = np.load(payload["samples_path"], allow_pickle=False)
    trainer_file = payload["trainer_file"]
    importable = (
        user_code.file_module_importable(trainer_file[0], trainer_file[1])
        if trainer_file is not None
        else contextlib.nullcontext()
    )
    with importable:
        return cast("list[Any]", user_code.json_value(_predict_values(artifact, samples, payload["output_type"])))


def _predict_values(model_artifact: Any, samples: Any, output_type: str) -> list[Any]:
    runtime = create_model_runtime(model_artifact.framework)
    runtime.load(model_artifact)
    return [_prediction_value(output_type, prediction) for prediction in runtime.predict_batch(samples)]


def _run_inference(call: InferenceCall, control: Any = None) -> list[Any]:
    if control is not None:
        if control.cause is not None:
            control.took_effect = True
            raise PipelineError(control.stop_message)
        call.on_start = control.attach
    try:
        return run_inference(call)
    except user_code.UserCodeStartError as exc:
        if control is not None and (control.cause is not None or exc.shutting_down):
            # Refused for the server's shutdown, which stops the run before its cause reaches this thread.
            control.took_effect = True
            raise PipelineError(control.stop_message if control.cause is not None else str(exc)) from exc
        raise PipelineError(str(exc)) from exc
    except user_code.UserCodeError as exc:
        if control is not None and control.cause is not None:
            control.took_effect = True
            raise PipelineError(control.stop_message) from exc
        if exc.kind == "raised":
            raise PipelineError(str(exc)) from exc
        raise PipelineError(f"The validation inference process {exc}") from exc
    finally:
        if control is not None:
            control.detach()


def _registered_label_columns(
    model_config: Mapping[str, Any],
    output_type: str,
    columns: list[str],
) -> list[str]:
    raw = model_config.get("label_columns")
    if raw is None or isinstance(raw, str):
        raise PipelineError("Registered model config must specify 'label_columns' for predictive validation")
    label_columns = [str(col) for col in raw]
    if not label_columns:
        raise PipelineError("Registered model config 'label_columns' must be non-empty for predictive validation")
    if output_type != "multi_output" and len(label_columns) != 1:
        raise PipelineError(f"A single-output model needs one label column, got {label_columns}")
    absent = [col for col in label_columns if col not in columns]
    if absent:
        raise PipelineError(f"Label columns {absent} not found for predictive validation")
    return label_columns


def _detect_leakage(
    context: TrainingContext,
    output_type: str,
    *,
    criteria: ValidationConfig,
    accuracy: float | None = None,
    r_squared: float | None = None,
    per_output_metrics: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any] | None:
    """Detect temporal overlap and suspiciously high predictive metrics; a limit of ``None`` is off."""
    findings: dict[str, Any] = {}
    temporal = _temporal_overlap_finding(context, criteria.max_overlap_bars)
    if temporal is not None:
        findings["temporal_overlap"] = temporal

    limit = criteria.max_accuracy if output_type == "classification" else criteria.max_r_squared
    if limit is None:
        return findings or None
    suspicion = {"threshold": limit, "severity": "SUSPICION"}
    if output_type == "classification" and accuracy is not None and accuracy > limit:
        findings["high_accuracy_flag"] = {"accuracy": accuracy, **suspicion}
    elif output_type == "regression" and r_squared is not None and r_squared > limit:
        findings["high_r_squared_flag"] = {"r_squared": r_squared, **suspicion}
    elif output_type == "multi_output":
        above = {name: row["r_squared"] for name, row in (per_output_metrics or {}).items() if row["r_squared"] > limit}
        if above:
            findings["high_r_squared_flag"] = {"r_squared": above, **suspicion}

    return findings or None


def _metrics_for_predictions(
    context: TrainingContext, predictions: dict[str, Any], criteria: ValidationConfig
) -> PredictiveMetrics:
    output_type = str(predictions["output_type"])
    actual = predictions["actual"]
    predicted = predictions["predicted"]
    label_columns = list(predictions["label_columns"])
    overlap_bars = _overlap_count(context)
    if output_type == "classification":
        actual_classes = _require_class_indices(actual, predictions["class_indices"])
        predicted_classes = [int(value) for value in predicted]
        accuracy = _accuracy(actual_classes, predicted_classes)
        precision, recall, f1_score = _weighted_classification_metrics(actual_classes, predicted_classes)
        majority_class = _majority_class(context, label_columns)
        leakage = _detect_leakage(context, output_type, criteria=criteria, accuracy=accuracy)
        return PredictiveMetrics(
            output_type="classification",
            accuracy=accuracy,
            f1_score=f1_score,
            precision=precision,
            recall=recall,
            majority_class=majority_class,
            majority_class_accuracy=(
                _accuracy(actual_classes, [majority_class] * len(actual_classes))
                if majority_class is not None
                else None
            ),
            leakage_findings=leakage,
            leakage_detected=bool(leakage),
            overlap_bars=overlap_bars,
        )
    if output_type == "regression":
        actual_values = [float(value) for value in actual]
        predicted_values = [float(value) for value in predicted]
        mae = _mae(actual_values, predicted_values)
        rmse = _rmse(actual_values, predicted_values)
        r_squared = _r_squared(actual_values, predicted_values)
        forecasts = _naive_forecast(context, predictions, label_columns)
        leakage = _detect_leakage(context, output_type, criteria=criteria, r_squared=r_squared)
        return PredictiveMetrics(
            output_type="regression",
            mae=mae,
            rmse=rmse,
            r_squared=r_squared,
            naive_forecast_rmse=_rmse(actual_values, forecasts[0]) if forecasts is not None else None,
            leakage_findings=leakage,
            leakage_detected=bool(leakage),
            overlap_bars=overlap_bars,
        )
    if output_type == "multi_output":
        per_output = _multi_output_metrics(actual, predicted, _naive_forecast(context, predictions, label_columns))
        leakage = _detect_leakage(context, output_type, criteria=criteria, per_output_metrics=per_output)
        return PredictiveMetrics(
            output_type="multi_output",
            per_output_metrics=per_output,
            leakage_findings=leakage,
            leakage_detected=bool(leakage),
            overlap_bars=overlap_bars,
        )
    raise PipelineError(f"Unknown output_type: {output_type}")


def _training_sample_rows(context: TrainingContext, label_columns: Sequence[str]) -> pl.DataFrame | None:
    """Return the label columns of the training split's sample rows, or ``None`` when there is no such row.

    A sample row has a value in every label column. A baseline reads no feature window, so no window size applies.
    """
    train_df = context.train_data
    if train_df is None or any(column not in train_df.columns for column in label_columns):
        return None
    rows = sample_window_end_rows(train_df, label_columns, 1)
    if len(rows) == 0:
        return None
    return cast("pl.DataFrame", train_df.select(label_columns)[rows])


def _majority_class(context: TrainingContext, label_columns: Sequence[str]) -> int | None:
    """Return the most common class among the training sample rows, the lowest class index on a tie."""
    samples = _training_sample_rows(context, label_columns)
    if samples is None:
        return None
    counts = Counter(int(value) for value in samples[label_columns[0]].to_list())
    return min(counts, key=lambda label: (-counts[label], label))


def _naive_forecast(
    context: TrainingContext, predictions: Mapping[str, Any], label_columns: Sequence[str]
) -> list[list[float]] | None:
    """Return each output's naive forecast of the scored samples, or ``None`` when it cannot be read.

    The label's builder decides the forecast: zero for a forward return or change, the ``source`` value of the
    sample's own bar for a forward value, and the training sample rows' mean for any other builder.
    """
    timestamps = predictions["timestamps"]
    builder = context.label.builder if context.label is not None else None
    if builder in _ZERO_FORECAST_BUILDERS:
        return [[0.0] * len(timestamps) for _ in label_columns]
    if context.label is not None and builder == _SOURCE_FORECAST_BUILDER:
        source = context.label.params["source"]
        if source not in context.val_data.columns:
            return None
        by_timestamp = dict(
            zip(context.val_data["timestamp"].to_list(), context.val_data[source].to_list(), strict=True)
        )
        values = [by_timestamp[timestamp] for timestamp in timestamps]
        if any(value is None or not math.isfinite(value) for value in values):
            return None
        return [[float(value) for value in values] for _ in label_columns]
    samples = _training_sample_rows(context, label_columns)
    if samples is None:
        return None
    return [[math.fsum(samples[column].to_list()) / samples.height] * len(timestamps) for column in label_columns]


def _overlap_count(context: TrainingContext) -> int | None:
    """Return how many training rows are at or after the first validation bar, or ``None`` when not measurable."""
    train_df = context.train_data
    val_df = context.val_data
    if train_df is None or val_df is None:
        return None
    if "timestamp" not in train_df.columns or "timestamp" not in val_df.columns:
        return None
    return int(train_df.filter(pl.col("timestamp") >= val_df["timestamp"].min()).height)


def _temporal_overlap_finding(context: TrainingContext, max_overlap_bars: int | None) -> dict[str, Any] | None:
    overlap_rows = _overlap_count(context)
    if max_overlap_bars is None or overlap_rows is None or overlap_rows <= max_overlap_bars:
        return None
    return {
        "train_end": str(context.train_data["timestamp"].max()),
        "val_start": str(context.val_data["timestamp"].min()),
        "overlap_bars": overlap_rows,
        "max_allowed_bars": max_overlap_bars,
        "severity": "CRITICAL",
    }


def _model_config(model_artifact: Any) -> dict[str, Any]:
    config_json = model_artifact.config_json
    if isinstance(config_json, dict):
        return dict(config_json)
    if hasattr(config_json, "model_dump"):
        return dict(config_json.model_dump())
    if hasattr(config_json, "__dict__"):
        return dict(config_json.__dict__)
    raise PipelineError("Model artifact config_json must be a dictionary-like value")


def _class_indices(label_schema: Mapping[str, Any] | None, model_config: Mapping[str, Any]) -> set[int] | None:
    """Return the valid class indices ``0 .. n_classes - 1`` from the label schema (or model config fallback)."""
    if isinstance(label_schema, Mapping):
        columns = label_schema.get("columns")
        if isinstance(columns, list | tuple) and len(columns) == 1 and isinstance(columns[0], Mapping):
            col = columns[0]
            if col.get("type") == "class" and col.get("n_classes") is not None:
                return set(range(int(col["n_classes"])))
    mapping = model_config.get("class_mapping")
    if isinstance(mapping, Mapping) and mapping:
        return {int(key) for key in mapping}
    count = model_config.get("n_classes")
    if count is None:
        dims = model_config.get("output_dims")
        count = dims[0] if isinstance(dims, list) and dims else None
    return set(range(int(count))) if count is not None else None


def _require_class_indices(actual: list[Any], valid: set[int] | None) -> list[int]:
    """Return *actual* as integers, or raise when a value is not a class index of the label schema."""
    classes: list[int] = []
    for position, value in enumerate(actual):
        is_index = (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and float(value).is_integer()
            and (valid is None or int(value) in valid)
        )
        if not is_index:
            expected = f"one of {sorted(valid)}" if valid is not None else "an integer"
            raise PipelineError(
                f"Classification actual {value!r} at validation row {position} is not a class index; expected {expected}"
            )
        classes.append(int(value))
    return classes


def _prediction_value(output_type: str, prediction: PredictionOutput) -> Any:
    if output_type == "classification":
        # The class of such a prediction means nothing, yet it could match enough labels to pass the gate.
        if not all(math.isfinite(value) for value in (prediction.probabilities or {}).values()):
            raise PipelineError("The model predicted a class probability that is not finite")
        return prediction.predicted_class
    if output_type == "regression":
        return prediction.predicted_value
    if output_type == "multi_output":
        return prediction.predicted_values
    raise PipelineError(f"Unknown output_type: {output_type}")


def _accuracy(actual: list[int], predicted: list[int]) -> float:
    _ensure_same_length(actual, predicted)
    return sum(1 for left, right in zip(actual, predicted, strict=True) if left == right) / len(actual)


def _weighted_classification_metrics(actual: list[int], predicted: list[int]) -> tuple[float, float, float]:
    _ensure_same_length(actual, predicted)
    labels = sorted(set(actual) | set(predicted))
    total = len(actual)
    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0
    for label in labels:
        support = sum(1 for value in actual if value == label)
        if support == 0:
            continue
        true_positive = sum(
            1 for left, right in zip(actual, predicted, strict=True) if left == label and right == label
        )
        false_positive = sum(
            1 for left, right in zip(actual, predicted, strict=True) if left != label and right == label
        )
        false_negative = sum(
            1 for left, right in zip(actual, predicted, strict=True) if left == label and right != label
        )
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        weight = support / total
        weighted_precision += precision * weight
        weighted_recall += recall * weight
        weighted_f1 += f1_score * weight
    return weighted_precision, weighted_recall, weighted_f1


def _mae(actual: list[float], predicted: list[float]) -> float:
    _ensure_same_length(actual, predicted)
    return sum(abs(left - right) for left, right in zip(actual, predicted, strict=True)) / len(actual)


def _rmse(actual: list[float], predicted: list[float]) -> float:
    _ensure_same_length(actual, predicted)
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(actual, predicted, strict=True)) / len(actual))


def _r_squared(actual: list[float], predicted: list[float]) -> float:
    _ensure_same_length(actual, predicted)
    mean_actual = sum(actual) / len(actual)
    residual = sum((left - right) ** 2 for left, right in zip(actual, predicted, strict=True))
    total = sum((left - mean_actual) ** 2 for left in actual)
    if total == 0:
        return 1.0 if residual == 0 else 0.0
    return 1 - residual / total


def _multi_output_metrics(
    actual: list[Any], predicted: list[Any], forecasts: list[list[float]] | None
) -> dict[str, dict[str, float]]:
    _ensure_same_length(actual, predicted)
    if not actual:
        return {}
    output_count = len(actual[0])
    metrics: dict[str, dict[str, float]] = {}
    for index in range(output_count):
        actual_values = [float(row[index]) for row in actual]
        predicted_values = [float(row[index]) for row in predicted]
        metrics[f"dim_{index}"] = {
            "mae": _mae(actual_values, predicted_values),
            "rmse": _rmse(actual_values, predicted_values),
            "r_squared": _r_squared(actual_values, predicted_values),
        }
        if forecasts is not None:
            metrics[f"dim_{index}"]["naive_forecast_rmse"] = _rmse(actual_values, forecasts[index])
    return metrics


def _ensure_same_length(actual: list[Any], predicted: list[Any]) -> None:
    if not actual:
        raise PipelineError("Predictive validation requires at least one validation prediction")
    if len(actual) != len(predicted):
        raise PipelineError(f"Prediction count mismatch: actual={len(actual)}, predicted={len(predicted)}")


def _require_registry(context: TrainingContext) -> Any:
    registry = context.config.get("registry")
    if registry is None:
        raise PipelineError("TrainingContext.config['registry'] is required for PredictiveValidation")
    return registry
