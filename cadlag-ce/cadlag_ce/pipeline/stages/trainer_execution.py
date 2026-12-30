# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.





"""Trainer execution stage for training pipelines."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import inspect
import logging
import math
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, is_dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import polars as pl

from cadlag_ce.core import user_code
from cadlag_ce.core.artifact_hash import feature_file
from cadlag_ce.core.protocols import ArtifactManifest, InputShaper, TrainerInterface, TrainingResult
from cadlag_ce.pipeline.input_shaper import SlidingWindowShaper, default_feature_list, sample_window_end_rows
from cadlag_ce.pipeline.trainer_adapter import MLFrameworkTrainerAdapter
from cadlag_ce.pipeline.types import (
    PipelineError,
    StageResult,
    TrainingConfig,
    TrainingContext,
    default_training_config,
    training_default_warning,
)
from cadlag_ce.registry import RegisterModelRequest
from cadlag_ce.registry.experiment_tracker import ExperimentWriter
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

logger = logging.getLogger(__name__)
_T = TypeVar("_T")
EXPERIMENT_END_OWNED = "experiment_end_owned"
"""The context config key this stage sets once it makes the bound experiment's terminal call; no one else makes it."""
_TRAIN_ENTRY = "cadlag_ce.pipeline.stages.trainer_execution:train_entry"
_REQUIRED_TRAINER_METHODS = ("configure", "build_model", "fit", "save", "load")
_FRAMEWORK_MARKER_METHODS = ("set_config", "save_model")
_PROVENANCE_COLUMNS = ("provider", "data_type")
_MODEL_CONFIG_KEYS = (
    "feature_list",
    "feature_columns",
    "label_columns",
    "label_schema",
    "window_size",
    "output_type",
    "output_dims",
    "n_classes",
)


def label_output_contract(
    label_schema: Mapping[str, Any],
    hyperparameters: Mapping[str, Any],
    class_mapping: Mapping[int, str] | None,
) -> dict[str, Any]:
    """Derive the model output contract from a label schema and validate request overrides.

    Maps a trainable label schema to ``output_type``, ``n_classes`` and ``output_dims``,
    verifies that any restated keys in *hyperparameters* agree with the schema, and
    checks *class_mapping* presence and keys against the label type.

    Raises:
        ValueError: If *label_schema* is not trainable, a hyperparameter contradicts
            the derived output contract, or *class_mapping* is missing, invalid, or
            provided for a float label schema.
    """
    columns = label_schema.get("columns")
    if not isinstance(columns, list | tuple) or not columns:
        raise ValueError(f"Unsupported label_schema for training: {dict(label_schema)!r}")

    parsed: list[tuple[str, int | None]] = []
    for col in columns:
        if not isinstance(col, Mapping):
            raise ValueError(f"Unsupported label_schema for training: {dict(label_schema)!r}")
        col_type = col.get("type")
        col_classes = col.get("n_classes")
        if col_type not in {"float", "class"}:
            raise ValueError(f"Unsupported label_schema for training: {dict(label_schema)!r}")
        if col_type == "class":
            if isinstance(col_classes, bool) or not isinstance(col_classes, int) or col_classes < 2:
                raise ValueError(f"Unsupported label_schema for training: {dict(label_schema)!r}")
            parsed.append(("class", col_classes))
        else:
            parsed.append(("float", None))

    contract: dict[str, Any]
    if len(parsed) == 1 and parsed[0][0] == "float":
        contract = {"output_type": "regression", "n_classes": None, "output_dims": [1]}
    elif len(parsed) == 1 and parsed[0][0] == "class":
        n_classes = parsed[0][1]
        assert n_classes is not None
        contract = {"output_type": "classification", "n_classes": n_classes, "output_dims": [n_classes]}
    elif len(parsed) >= 2 and all(col_type == "float" for col_type, _ in parsed):
        contract = {"output_type": "multi_output", "n_classes": None, "output_dims": [len(parsed)]}
    else:
        raise ValueError(f"Unsupported label_schema for training: {dict(label_schema)!r}")

    if "output_type" in hyperparameters and hyperparameters["output_type"] is not None:
        hp_output_type = str(hyperparameters["output_type"])
        if hp_output_type != contract["output_type"]:
            raise ValueError(
                f"hyperparameters['output_type']={hp_output_type!r} contradicts "
                f"label schema output_type={contract['output_type']!r}"
            )

    if "n_classes" in hyperparameters and hyperparameters["n_classes"] is not None:
        hp_n_classes = hyperparameters["n_classes"]
        if (
            isinstance(hp_n_classes, bool)
            or not isinstance(hp_n_classes, int)
            or contract["n_classes"] is None
            or hp_n_classes != contract["n_classes"]
        ):
            raise ValueError(
                f"hyperparameters['n_classes']={hp_n_classes!r} contradicts "
                f"label schema n_classes={contract['n_classes']!r}"
            )

    if "output_dims" in hyperparameters and hyperparameters["output_dims"] is not None:
        hp_dims_raw = hyperparameters["output_dims"]
        valid_dims = (
            isinstance(hp_dims_raw, list | tuple)
            and all(isinstance(v, int) and not isinstance(v, bool) for v in hp_dims_raw)
            and list(hp_dims_raw) == contract["output_dims"]
        )
        if not valid_dims:
            raise ValueError(
                f"hyperparameters['output_dims']={hp_dims_raw!r} contradicts "
                f"label schema output_dims={contract['output_dims']!r}"
            )

    if contract["output_type"] == "classification":
        expected_n = int(contract["n_classes"])
        if class_mapping is None:
            raise ValueError(f"class_mapping is required for a classification label schema (n_classes={expected_n})")
        expected_keys = set(range(expected_n))
        if (
            any(isinstance(k, bool) or not isinstance(k, int) for k in class_mapping)
            or set(class_mapping.keys()) != expected_keys
        ):
            raise ValueError(f"class_mapping keys {sorted(class_mapping, key=str)} must be exactly 0..{expected_n - 1}")
    elif class_mapping is not None:
        raise ValueError("class_mapping is not allowed for a float label schema")

    return contract



def trainer_frames(
    train_data: pl.DataFrame, label_columns: Sequence[str], horizon: int, fraction: float, window_size: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Cut the joined training split by time into the two frames a trainer's ``fit()`` receives.

    The training part is the first ``n * (1 - fraction)`` rows, rounded down on the decimal value of *fraction*,
    and the slice is the rest. The labels of the training part's last *horizon* rows are null, since they read
    bars of the slice; those rows stay as context.

    Raises:
        PipelineError: If the training part or the slice holds no sample window of *window_size* rows.
    """
    cut = math.floor(train_data.height * (1 - Fraction(str(fraction))))
    before_horizon = pl.int_range(pl.len()) < cut - horizon
    train_part = train_data[:cut].with_columns(
        pl.when(before_horizon).then(pl.col(name)).otherwise(None).alias(name) for name in label_columns
    )
    trainer_slice = train_data[cut:]
    for side, frame in (("training part", train_part), ("slice", trainer_slice)):
        if not len(sample_window_end_rows(frame, label_columns, window_size)):
            raise PipelineError(
                f"The {side} of the training split holds no sample window: {frame.height} of its {train_data.height} "
                f"rows, window_size={window_size}, trainer_val_fraction={fraction}"
            )
    return train_part, trainer_slice


async def stage_trainer_execution(context: TrainingContext) -> StageResult:
    """Join features and labels, train a model, persist its artifact, and register model lineage."""
    registry = _require_registry(context)
    if not context.label_columns:
        raise PipelineError("TrainerExecution requires label_columns; LabelMaterialize must run first")
    if context.label_schema is None:
        raise PipelineError("TrainerExecution requires label_schema; LabelMaterialize must run first")
    if not context.label_path:
        raise PipelineError("TrainerExecution requires label_path; LabelMaterialize must run first")
    if not context.val_label_path:
        raise PipelineError("TrainerExecution requires val_label_path; LabelMaterialize must run first")

    try:
        contract = label_output_contract(context.label_schema, context.training_config, context.class_mapping)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc

    if not context.materialized_feature_path:
        raise PipelineError("TrainerExecution requires materialized_feature_path")
    if not context.val_materialized_feature_path:
        raise PipelineError("TrainerExecution requires val_materialized_feature_path")
    label_store = _require_label_store(context)

    train_data, val_data, training_range = await asyncio.to_thread(
        _join_both_partitions,
        context.materialized_feature_path,
        context.label_path,
        context.val_materialized_feature_path,
        context.val_label_path,
        label_store,
        list(context.label_columns),
    )
    context.train_data = train_data
    context.val_data = val_data

    filled_defaults, warnings = await _fill_training_defaults(context, _training_defaults(context), train_data.columns)

    # From here on every outcome, an error included, is returned with the defaults this stage reported.
    try:
        training_config = _build_training_config(context, contract, filled_defaults)
        train_part, trainer_slice = trainer_frames(
            train_data,
            context.label_columns,
            int(context.label_schema["horizon"]),
            context.trainer_val_fraction,
            int(training_config["window_size"]),
        )
        run_folder = await _claim(context)
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc), warnings=warnings)
    artifact_dir = run_folder.path
    writer = _experiment_writer(context, registry)
    control: Any = context.config.get("run_control")
    keep_folder = False
    removal = _FolderRemoval(run_folder)
    # Where the run is: the folder's removal after an outside cancel of the stage depends on it. While the trainer
    # may run, its worker owns the removal; once the trainer has ended and nothing is published, the stage owes it.
    phase = "training"
    try:
        try:
            try:
                training_result, manifest = await _run_trainer(
                    context, training_config, train_part, trainer_slice, run_folder, writer
                )
            except Exception:
                # The trainer has ended, or never began: the folder holds only unpublished output.
                phase = "unpublished"
                raise
            phase = "unpublished"
            if writer is not None:
                await writer.drain()
                if writer.reported_failure is not None:
                    raise PipelineError(f"The trainer reported a failure: {writer.reported_failure}")
            await asyncio.to_thread(_check_manifest_file, manifest, artifact_dir)
            context.__dict__["artifact_manifest"] = manifest

            version_tag = f"{context.model_name}-{context.run_id}"
            training_feeds = await _training_feeds(registry, context)
            register_request = _register_model_request(
                context,
                manifest,
                training_result,
                training_config,
                version_tag,
                artifact_dir,
                contract,
                training_feeds,
                training_range,
                trainer_slice["timestamp"][0],
            )
            # The path is published only while it still names the folder this run claimed.
            await asyncio.to_thread(_check_run_folder, run_folder)
            phase = "registering"
            model_artifact, registration_warnings = await _register(registry, register_request, control)
            phase = "registered"
        except (_RegistrationUnresolvedError, _ForeignRegistrationError, _RunFolderChangedError) as exc:
            # Whether the model was registered is unknown, another row under the run's tag may use the folder, or
            # the path no longer names the folder this run claimed: what is there is kept.
            keep_folder = True
            error = str(exc)
        except Exception as exc:
            error = control.stop_message if _stopped(control) else str(exc)
        else:
            warnings.extend(registration_warnings)
            if writer is not None:
                context.config[EXPERIMENT_END_OWNED] = True
                await writer.finish_success()
                warnings.extend(writer.warnings)
            context.model_version_id = str(model_artifact.id)
            return StageResult(
                status="COMPLETED",
                output={
                    "model_version_id": context.model_version_id,
                    "version_tag": version_tag,
                    "training_range_recorded": True,
                },
                warnings=warnings,
            )
        # The outcome is known before anything more is awaited: the folder is kept, or its removal is owed even if
        # the stage is ended from outside while it writes the experiment's end.
        phase = "kept" if keep_folder else "unpublished"
        if _stopped(control):
            control.took_effect = True
        # The experiment's end is written before the folder is removed, so a removal that stalls cannot hold it back.
        if writer is not None:
            context.config[EXPERIMENT_END_OWNED] = True
            await writer.finish_failure(control.experiment_detail if _stopped(control) else error)
            warnings.extend(writer.warnings)
        if not keep_folder:
            removal_warning = await removal.run()
            if removal_warning is not None:
                warnings.append(removal_warning)
        return StageResult(status="FAILED", error=error, warnings=warnings)
    except asyncio.CancelledError:
        # The stage itself is ended, as at the end of the shutdown wait: output known to be unpublished is removed,
        # on a thread of its own unless its removal has already begun, and no write of its run follows. While the
        # trainer may run, its removal waits for the trainer.
        if phase == "unpublished":
            removal.in_background()
        if writer is not None:
            await writer.abort()
        raise


def _stopped(control: Any) -> bool:
    return control is not None and control.cause is not None


@dataclass
class TrainingCall:
    """One run's training, handed to the trainer runner.

    Attributes:
        trainer_module: The trainer's module path or file path.
        training_config: The trainer config.
        train_data: The training part of the joined training split.
        val_data: The slice from the end of the joined training split.
        artifact_dir: The run's model folder, claimed for the run.
        input_shaper: The input shaper the server holds, or ``None`` for the built-in default.
        report: Whether the trainer gets a callback that reports to the run's experiment.
        on_event: Receives each reported call, in order.
        on_start: Receives the running call, so it can be stopped.
    """

    trainer_module: str | None
    training_config: dict[str, Any]
    train_data: pl.DataFrame
    val_data: pl.DataFrame
    artifact_dir: Path
    input_shaper: Any = None
    report: bool = False
    on_event: Callable[[Any], None] | None = None
    on_start: Callable[[user_code.ChildCall], None] | None = None


def train_in_child(call: TrainingCall) -> tuple[Any, ArtifactManifest]:
    """Run the trainer's load, configure, build, fit and save in a new child process; return its result and manifest.

    The two frames go to a private scratch folder that is removed when the call ends.
    """
    scratch = OwnedFolder.made(Path(tempfile.mkdtemp(prefix="cadlag-training-")), "scratch folder")
    try:
        train_path, val_path = scratch.path / "train.parquet", scratch.path / "val.parquet"
        call.train_data.write_parquet(train_path)
        call.val_data.write_parquet(val_path)
        payload = {
            "trainer_module": call.trainer_module,
            "training_config": user_code.json_value(call.training_config),
            "train_path": str(train_path),
            "val_path": str(val_path),
            "artifact_dir": str(call.artifact_dir),
            "shaper": _shaper_spec(call.input_shaper),
            "report": call.report,
        }
        reply = user_code.run(_TRAIN_ENTRY, payload, timeout=None, on_event=call.on_event, on_start=call.on_start)
    finally:
        scratch.discard()
    manifest = dict(reply["manifest"])
    return reply["training_result"], ArtifactManifest(
        filename=str(manifest["filename"]),
        framework=str(manifest["framework"]),
        output_dims=list(manifest["output_dims"]),
        feature_names=list(manifest["feature_names"]),
        config_json=dict(manifest["config_json"]),
        extra_files=manifest.get("extra_files"),
    )


def train_in_process(call: TrainingCall) -> tuple[Any, ArtifactManifest]:
    """Run the same training in this process with the objects given, for tests; an error is raised as a child's is."""
    emit = call.on_event if call.on_event is not None else (lambda _event: None)
    callbacks: list[Any] = [ReportingCallback(emit)] if call.report else []
    if call.on_start is not None:
        call.on_start(user_code.ChildCall(None, time.monotonic()))
    try:
        return _train(
            call.trainer_module,
            call.training_config,
            call.train_data,
            call.val_data,
            callbacks,
            call.artifact_dir,
            input_shaper=call.input_shaper,
        )
    except Exception as exc:
        raise user_code.UserCodeError(
            str(exc), kind="raised", error_type=type(exc).__name__, is_value_error=isinstance(exc, ValueError)
        ) from exc


run_training: Callable[[TrainingCall], tuple[Any, ArtifactManifest]] = train_in_child
"""The trainer runner the stage calls; tests may set it to :func:`train_in_process`."""


def train_entry(payload: dict[str, Any]) -> dict[str, Any]:
    """In the training child: read the frames, train, save, and return the result and manifest fields."""
    training_config = payload["training_config"]
    callbacks: list[Any] = [ReportingCallback(user_code.emit)] if payload["report"] else []
    spec = payload["shaper"]
    model_config = training_config.get("model_config") or {}
    training_result, manifest = _train(
        payload["trainer_module"],
        training_config,
        pl.read_parquet(payload["train_path"]),
        pl.read_parquet(payload["val_path"]),
        callbacks,
        Path(payload["artifact_dir"]),
        shaper_factory=lambda: _build_shaper(spec, model_config),
    )
    return {
        "training_result": user_code.json_value(_to_plain_dict(training_result)),
        "manifest": user_code.json_value(_to_plain_dict(manifest)),
    }


class ReportingCallback:
    """An experiment callback that reports each call to the process that runs the trainer.

    It keeps the terminal rule of an experiment callback: a second call of the same end does nothing, and
    the opposite end raises ``InvalidTransitionError``.
    """

    def __init__(self, emit: Callable[[Any], None]) -> None:
        self._emit = emit
        self._ended: str | None = None

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        """Report one epoch's metrics."""
        self._emit({"kind": "epoch", "epoch": int(epoch), "metrics": {str(k): float(v) for k, v in metrics.items()}})

    def on_training_end(self, final_metrics: dict[str, float] | None = None) -> None:
        """Report the end of training."""
        if self._end("COMPLETED"):
            final = None if final_metrics is None else {str(k): float(v) for k, v in final_metrics.items()}
            self._emit({"kind": "end", "final_metrics": final})

    def on_training_failed(self, error_detail: str) -> None:
        """Report a training failure."""
        if self._end("FAILED"):
            self._emit({"kind": "failed", "error_detail": str(error_detail)})

    def _end(self, status: str) -> bool:
        if self._ended == status:
            return False
        if self._ended is not None:
            raise InvalidTransitionError(f"Cannot transition experiment from {self._ended!r} to {status!r}.")
        self._ended = status
        return True


def _shaper_spec(shaper: Any) -> dict[str, str] | None:
    if shaper is None or type(shaper) is SlidingWindowShaper:
        return None
    cls = type(shaper)
    return {"module": cls.__module__, "name": cls.__qualname__}


def _build_shaper(spec: Mapping[str, str] | None, model_config: Mapping[str, Any]) -> InputShaper:
    """Build the input shaper the server holds, in the training child, by the class's opt-in class method."""
    if spec is None:
        return SlidingWindowShaper()
    name = f"{spec['module']}.{spec['name']}"
    try:
        cls = getattr(importlib.import_module(spec["module"]), spec["name"])
    except Exception as exc:
        raise PipelineError(f"Input shaper {name} cannot be imported in the training process: {exc}") from exc
    factory = getattr(cls, "from_model_config", None)
    if not callable(factory):
        raise PipelineError(
            f"Input shaper {name} cannot be rebuilt in the training process: it has no from_model_config class method"
        )
    try:
        shaper = factory(dict(model_config))
    except Exception as exc:
        raise PipelineError(f"Input shaper {name} could not be built by from_model_config: {exc}") from exc
    if not isinstance(shaper, InputShaper):
        raise PipelineError(
            f"Input shaper {name}.from_model_config returned {type(shaper).__name__}, not an input shaper"
        )
    return shaper


async def _run_trainer(
    context: TrainingContext,
    training_config: dict[str, Any],
    train_data: pl.DataFrame,
    val_data: pl.DataFrame,
    run_folder: OwnedFolder,
    writer: ExperimentWriter | None,
) -> tuple[Any, ArtifactManifest]:
    loop = asyncio.get_running_loop()
    control: Any = context.config.get("run_control")

    def on_event(event: Any) -> None:
        if writer is not None:
            with contextlib.suppress(RuntimeError):
                # The loop is gone only when the stage was ended from outside; nothing is written then.
                loop.call_soon_threadsafe(writer.put, event)

    if _stopped(control):
        raise PipelineError(control.stop_message)
    started: list[user_code.ChildCall] = []

    def on_start(child_call: user_code.ChildCall) -> None:
        started.append(child_call)
        if control is not None:
            control.attach(child_call)

    call = TrainingCall(
        trainer_module=context.trainer_module,
        training_config=training_config,
        train_data=train_data,
        val_data=val_data,
        artifact_dir=run_folder.path,
        input_shaper=context.config.get("input_shaper"),
        report=writer is not None,
        on_event=on_event,
        on_start=on_start,
    )
    worker = _OwnedWorker(lambda: run_training(call), run_folder.discard)
    try:
        return await worker.run()
    except asyncio.CancelledError:
        # The stage is ended from outside: the trainer is stopped, and its folder removed once it has stopped.
        for child_call in started:
            child_call.kill()
        raise
    except user_code.UserCodeStartError as exc:
        raise PipelineError(str(exc)) from exc
    except user_code.UserCodeError as exc:
        if exc.kind == "raised":
            raise PipelineError(str(exc)) from exc
        raise PipelineError(f"The training process {exc}") from exc
    finally:
        if control is not None:
            control.detach()


class _OwnedWorker(Generic[_T]):
    """Run a call on a worker thread; if its awaiting task is cancelled, run *cleanup* once the call cannot run on.

    Cancelled before the thread began the call, the call never runs and *cleanup* runs at once; cancelled while
    it runs, *cleanup* runs when it returns. *cleanup* always runs on a thread, never on the event loop.
    """

    def __init__(self, work: Callable[[], _T], cleanup: Callable[[], None]) -> None:
        self._work = work
        self._cleanup = cleanup
        self._lock = threading.Lock()
        self._began = False
        self._finished = False
        self._abandoned = False

    def _run_in_thread(self) -> _T | None:
        with self._lock:
            if self._abandoned:
                return None
            self._began = True
        try:
            return self._work()
        finally:
            with self._lock:
                self._finished = True
                abandoned = self._abandoned
            if abandoned:
                self._cleanup()

    async def run(self) -> _T:
        try:
            return cast("_T", await asyncio.to_thread(self._run_in_thread))
        except asyncio.CancelledError:
            with self._lock:
                self._abandoned = True
                stopped = self._finished or not self._began
            if stopped:
                _in_background(self._cleanup)
            raise


class _FolderRemoval:
    """The run folder's one removal, off the event loop; a cancel of the task awaiting it never loses it."""

    def __init__(self, run_folder: OwnedFolder) -> None:
        self._run_folder = run_folder
        self._lock = threading.Lock()
        self._begun = False

    def _begin(self) -> bool:
        with self._lock:
            begun, self._begun = self._begun, True
        return not begun

    def _remove(self) -> str | None:
        return self._run_folder.remove() if self._begin() else None

    async def run(self) -> str | None:
        """Remove the folder on a worker thread; return a warning if it could not be removed."""
        return await asyncio.to_thread(self._remove)

    def in_background(self) -> None:
        """Remove the folder on a thread of its own, unless its removal has already begun."""
        if self._begin():
            _in_background(self._run_folder.discard)


def _in_background(work: Callable[[], None]) -> None:
    """Run *work* on a thread of its own, so a slow folder operation neither blocks the event loop nor waits for it."""
    threading.Thread(target=work, name="cadlag-run-folder-cleanup").start()


async def _claim(context: TrainingContext) -> OwnedFolder:
    """Claim the run's model folder on a worker thread.

    If the stage is cancelled while the claim runs, a folder the claim then creates is still the run's own, and it
    is removed once the claim has returned; a folder that already existed is never removed.
    """
    claimed: list[OwnedFolder] = []

    def claim() -> OwnedFolder:
        claimed.append(_claim_run_folder(context))
        return claimed[0]

    def release() -> None:
        for folder in claimed:
            folder.discard()

    return await _OwnedWorker(claim, release).run()


class _RegistrationUnresolvedError(Exception):
    """Whether the model was registered could not be read back, so its folder is kept."""


async def _register(registry: Any, request: RegisterModelRequest, control: Any) -> tuple[Any, list[str]]:
    """Register the run's model; an error is read back by version tag, so a model already registered stands.

    A stop read just before the call registers nothing; one that arrives while the call is pending waits for it.
    """
    if _stopped(control):
        raise PipelineError(control.stop_message)
    try:
        artifact = await registry.model.register_or_get(request)
    except Exception as exc:
        lookup = getattr(registry.model, "get_by_version_tag", None)
        if lookup is None:
            raise
        try:
            artifact = await lookup(request.version_tag)
        except Exception as read_exc:
            raise _RegistrationUnresolvedError(
                f"{exc}; whether model {request.version_tag} was registered could not be read back ({read_exc}), "
                f"so its folder {request.model_path} is kept"
            ) from exc
        if artifact is None:
            raise
        _require_same_output(artifact, request)
        return artifact, [f"Model {request.version_tag} was registered, but its registration then reported: {exc}"]
    _require_same_output(artifact, request)
    return artifact, []


class _ForeignRegistrationError(PipelineError):
    """Another model is registered under the run's version tag, so the run's folder, which it may use, is kept."""


def _require_same_output(artifact: Any, request: RegisterModelRequest) -> None:
    if str(artifact.model_path) == request.model_path and artifact.model_file == request.model_file:
        return
    raise _ForeignRegistrationError(
        f"A model with version tag {request.version_tag} is already registered at "
        f"{artifact.model_path}/{artifact.model_file}; this run's model was not registered, "
        f"and its folder {request.model_path} is kept"
    )


def _models_root(context: TrainingContext) -> Path:
    return Path(str(context.config.get("lakehouse_root", "lakehouse"))) / "models"


# A model name in more than one part is stored under one folder named from its hash, so that each run folder is
# exactly FAMILY/RUN_ID of the models folder; a one-part name that begins with the prefix is hashed too.
_HASHED_FAMILY_PREFIX = "name-sha256-"


def _model_family(model_name: str) -> str:
    """Return the one folder of the models folder that holds the runs of *model_name*."""
    parts = model_name.split("/")
    if model_name.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        raise PipelineError(
            f"The model name {model_name!r} cannot name a model folder: it is absolute or has an empty, '.' or '..' part"
        )
    if len(parts) == 1 and not model_name.startswith(_HASHED_FAMILY_PREFIX):
        return model_name
    return _HASHED_FAMILY_PREFIX + hashlib.sha256(model_name.encode("utf-8")).hexdigest()


def _claim_run_folder(context: TrainingContext) -> OwnedFolder:
    """Create the run's model folder ``FAMILY/RUN_ID`` of the models folder; it must not exist yet."""
    root = _models_root(context)
    artifact_dir = _artifact_dir(context)
    _check_run_folder_layout(root, artifact_dir)
    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    family = os.open(artifact_dir.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # The family folder may have been replaced by a link since the check: the folder opened must be the one
        # the path names once the check has passed again.
        _check_run_folder_layout(root, artifact_dir)
        if not os.path.samestat(os.fstat(family), os.stat(artifact_dir.parent)):
            raise PipelineError(f"The model folder {artifact_dir} is outside the models folder {root}")
        try:
            os.mkdir(artifact_dir.name, dir_fd=family)
        except FileExistsError as exc:
            raise PipelineError(f"The model folder {artifact_dir} already exists") from exc
        folder = os.stat(artifact_dir.name, dir_fd=family, follow_symlinks=False)
        return OwnedFolder(artifact_dir, "model folder", _identity(os.fstat(family)), _identity(folder), root)
    finally:
        os.close(family)


class _RunFolderChangedError(PipelineError):
    """The run folder's path no longer names the folder the run claimed, so nothing at it is published or removed."""


def _check_run_folder(run_folder: OwnedFolder) -> None:
    try:
        run_folder.check()
    except OSError as exc:
        raise _RunFolderChangedError(
            f"The model folder {run_folder.path} is no longer the folder this run created ({exc}); "
            "this run's model was not registered, and what is at that path is kept"
        ) from exc


def _identity(status: os.stat_result) -> tuple[int, int]:
    return status.st_dev, status.st_ino


class FolderChangedError(OSError):
    """A folder's path no longer names the folder that was made there."""


@dataclass(frozen=True)
class OwnedFolder:
    """A folder made for one call, known by its own identity and its parent's as well as by its path.

    Its path is acted on only while it still names that folder in that parent, and, given a root, while the parent
    is a folder directly below the root. A folder moved aside, or a folder or link put at its path or its parent's,
    is never taken for it: it is neither published nor removed.

    Attributes:
        path: The folder's path.
        kind: The folder's name in messages.
        parent_identity: The device and inode of the folder's parent when the folder was made.
        identity: The device and inode of the folder when it was made.
        root: The folder whose direct child the parent must be, or ``None``.
    """

    path: Path
    kind: str
    parent_identity: tuple[int, int]
    identity: tuple[int, int]
    root: Path | None = None

    @classmethod
    def made(cls, path: Path, kind: str) -> OwnedFolder:
        """Record *path*, a folder this process has just made, and its parent."""
        return cls(path, kind, _identity(os.stat(path.parent)), _identity(os.lstat(path)))

    def _open_parent(self) -> int:
        """Open the parent, once the path is confirmed to name this folder in it; the caller closes it."""
        if self.root is not None:
            try:
                _check_run_folder_layout(self.root, self.path)
            except PipelineError as exc:
                raise FolderChangedError(str(exc)) from exc
        parent = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if _identity(os.fstat(parent)) != self.parent_identity:
                raise FolderChangedError(f"the folder that holds {self.path} has been replaced")
            folder = os.stat(self.path.name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISDIR(folder.st_mode) or _identity(folder) != self.identity:
                raise FolderChangedError(f"{self.path} has been replaced")
        except BaseException:
            os.close(parent)
            raise
        return parent

    def check(self) -> None:
        """Raise ``OSError`` unless the path still names this folder; ``FolderChangedError`` if it names another."""
        os.close(self._open_parent())

    def remove(self) -> str | None:
        """Remove the folder if its path still names it, else leave what is there; return a warning if not removed.

        A folder already gone is no warning.
        """
        try:
            parent = self._open_parent()
        except FileNotFoundError:
            return None
        except OSError as exc:
            return f"The {self.kind} {self.path} was not removed: {exc}"
        try:
            # Removed through the parent confirmed above, so a later change of the parent's path cannot redirect it.
            shutil.rmtree(self.path.name, dir_fd=parent)
        except FileNotFoundError:
            pass
        except OSError as exc:
            return f"The {self.kind} {self.path} could not be removed: {exc}"
        finally:
            os.close(parent)
        return None

    def discard(self) -> None:
        """Remove the folder as :meth:`remove` does, logging a warning in place of returning it."""
        warning = self.remove()
        if warning is not None:
            logger.warning("%s", warning)


def _check_run_folder_layout(root: Path, artifact_dir: Path) -> None:
    # A link loop raises RuntimeError from resolve() on Python 3.11 and OSError on later versions.
    try:
        resolved_root = root.resolve()
        family = artifact_dir.parent.resolve()
        resolved = artifact_dir.resolve()
    except (OSError, RuntimeError) as exc:
        raise PipelineError(f"The model folder {artifact_dir} cannot be resolved: {exc}") from exc
    if family.parent != resolved_root or resolved.parent != family:
        raise PipelineError(f"The model folder {artifact_dir} is outside the models folder {root}")


def _check_manifest_file(manifest: ArtifactManifest, artifact_dir: Path) -> None:
    try:
        folder = artifact_dir.resolve()
        path = (artifact_dir / manifest.filename).resolve()
    except (OSError, RuntimeError) as exc:
        raise PipelineError(
            f"The trainer's manifest file {manifest.filename} in the model folder {artifact_dir} cannot be resolved: "
            f"{exc}"
        ) from exc
    if not path.is_relative_to(folder) or path == folder:
        raise PipelineError(f"The trainer's manifest names a file outside the model folder: {manifest.filename}")


def _training_defaults(context: TrainingContext) -> TrainingConfig:
    defaults = context.config.get("training_defaults")
    return defaults if isinstance(defaults, TrainingConfig) else default_training_config()


def _left_out(hyperparameters: Mapping[str, Any], key: str) -> bool:
    return hyperparameters.get(key) is None


async def _fill_training_defaults(
    context: TrainingContext,
    defaults: TrainingConfig,
    train_columns: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    """Fill each training setting the request left out, reporting one warning and one applied entry for each.

    Returns the filled settings and their warnings, in the order the defaults are reported.
    """
    given = context.training_config
    filled_defaults: dict[str, Any] = {}
    warnings: list[str] = []

    def apply_default(key: str, value: Any, *config_keys: str) -> None:
        for config_key in config_keys or (key,):
            filled_defaults[config_key] = value
        context.training_defaults_applied[key] = value
        warnings.append(training_default_warning(key, value))

    if _left_out(given, "window_size"):
        apply_default("window_size", defaults.window_size)
    if _left_out(given, "feature_list") and _left_out(given, "feature_columns"):
        feature_list = default_feature_list(list(train_columns), {"label_columns": context.label_columns})
        apply_default("feature_list", feature_list, "feature_list", "feature_columns")
    if _left_out(given, "epochs"):
        apply_default("epochs", defaults.epochs)
    if _left_out(given, "batch_size"):
        apply_default("batch_size", defaults.batch_size)
    if _left_out(given, "learning_rate"):
        apply_default("learning_rate", defaults.learning_rate)
    if _left_out(given, "device"):
        device = defaults.device
        if device == "auto":
            device = await asyncio.to_thread(_resolve_auto_device, context.framework)
        apply_default("device", device)
    return filled_defaults, warnings


def _resolve_auto_device(framework: str) -> str:
    """Return ``cuda`` when the framework sees a GPU, else ``cpu``.

    A framework that fails to import, or whose GPU probe fails, for any reason gives ``cpu``.
    """
    try:
        if framework == "pytorch":
            torch = importlib.import_module("torch")
            return "cuda" if torch.cuda.is_available() else "cpu"
        if framework == "tensorflow":
            tensorflow = importlib.import_module("tensorflow")
            return "cuda" if tensorflow.config.list_physical_devices("GPU") else "cpu"
    except Exception:
        # A framework import that breaks (a protobuf mismatch raises TypeError) must not fail the run.
        return "cpu"
    return "cpu"


def _train(
    trainer_module: str | None,
    training_config: dict[str, Any],
    train_data: pl.DataFrame,
    val_data: pl.DataFrame,
    callbacks: list[Any],
    artifact_dir: Path,
    *,
    input_shaper: Any = None,
    shaper_factory: Callable[[], Any] | None = None,
) -> tuple[TrainingResult, ArtifactManifest]:
    """Load the trainer and execute configure, build_model, fit, and save in one process."""
    trainer = _load_trainer_or_adapter(trainer_module, input_shaper=input_shaper, shaper_factory=shaper_factory)
    trainer.configure(training_config)
    trainer.build_model()
    training_result = trainer.fit(train_data, val_data, callbacks)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = trainer.save(str(artifact_dir))
    return training_result, manifest


def _join_both_partitions(
    train_feature_path: str,
    train_label_path: str,
    val_feature_path: str,
    val_label_path: str,
    label_store: Any,
    label_columns: Sequence[str],
) -> tuple[pl.DataFrame, pl.DataFrame, tuple[datetime, datetime]]:
    """Join both partitions; return the two frames and the first and last bar of the training feature file."""
    train_data, training_range = _join_partition(
        train_feature_path, train_label_path, label_store, label_columns, "train"
    )
    val_data, _val_range = _join_partition(val_feature_path, val_label_path, label_store, label_columns, "val")
    if training_range is None:
        raise PipelineError("train partition feature file holds no rows")
    return train_data, val_data, training_range


def _normalize_utc_timestamp(frame: pl.DataFrame, *, target_dtype: pl.DataType | None = None) -> pl.DataFrame:
    if "timestamp" not in frame.columns:
        return frame
    dtype = frame.schema["timestamp"]
    if isinstance(dtype, pl.Datetime):
        stamps = pl.col("timestamp").dt
        expr = stamps.replace_time_zone("UTC") if dtype.time_zone is None else stamps.convert_time_zone("UTC")
        if isinstance(target_dtype, pl.Datetime) and target_dtype.time_unit != dtype.time_unit:
            expr = expr.dt.cast_time_unit(target_dtype.time_unit)
        return frame.with_columns(expr)
    return frame


def _join_partition(
    feature_path: str,
    label_path: str,
    label_store: Any,
    label_columns: Sequence[str],
    partition: str,
) -> tuple[pl.DataFrame, tuple[datetime, datetime] | None]:
    """Load one partition's feature and label files, join 1:1 by UTC timestamp, and drop trailing non-samples.

    Also returns the first and last timestamp of the feature file, the dropped rows included, or ``None`` for a
    file without rows.
    """
    try:
        labels_raw = label_store.load(label_path)
    except pl.exceptions.ColumnNotFoundError as exc:
        # LabelStore.load sorts by timestamp, so a label file without it fails there.
        raise PipelineError(f"{partition} partition label file must contain 'timestamp'") from exc
    labels = _normalize_utc_timestamp(labels_raw).sort("timestamp")

    features_raw = pl.read_parquet(feature_file(feature_path))
    if "timestamp" not in features_raw.columns:
        raise PipelineError(f"{partition} partition feature file must contain 'timestamp'")
    label_ts_dtype = labels.schema.get("timestamp")
    features = _normalize_utc_timestamp(features_raw, target_dtype=label_ts_dtype).sort("timestamp")

    feature_timestamps = features["timestamp"].to_list()
    label_timestamps = labels["timestamp"].to_list()
    if len(set(feature_timestamps)) != len(feature_timestamps):
        raise PipelineError(f"{partition} partition feature file has duplicate timestamps")
    if len(set(label_timestamps)) != len(label_timestamps):
        raise PipelineError(f"{partition} partition label file has duplicate timestamps")

    for feature_ts, label_ts in zip(feature_timestamps, label_timestamps, strict=False):
        if feature_ts != label_ts:
            first_diff = min(feature_ts, label_ts)
            raise PipelineError(
                f"{partition} partition feature and label timestamps differ; first differing timestamp: {first_diff}"
            )
    if len(feature_timestamps) != len(label_timestamps):
        first_diff = (
            feature_timestamps[len(label_timestamps)]
            if len(feature_timestamps) > len(label_timestamps)
            else label_timestamps[len(feature_timestamps)]
        )
        raise PipelineError(
            f"{partition} partition feature and label timestamps differ; first differing timestamp: {first_diff}"
        )

    features = features.drop([name for name in _PROVENANCE_COLUMNS if name in features.columns])
    joined = features.join(labels, on="timestamp", how="inner", validate="1:1").sort("timestamp")

    missing_labels = [name for name in label_columns if name not in joined.columns]
    if missing_labels:
        raise PipelineError(f"{partition} partition label file is missing columns {missing_labels}")

    file_range = (feature_timestamps[0], feature_timestamps[-1]) if feature_timestamps else None
    sample_rows = sample_window_end_rows(joined, label_columns, 1)
    if len(sample_rows) == 0:
        return joined.clear(), file_range
    return joined.head(int(sample_rows[-1]) + 1), file_range


class _AmbiguousTrainerError(PipelineError):
    """More than one trainer qualifies at the same priority."""


def _discover_trainer(trainer_module: str) -> TrainerInterface:
    """Load and instantiate a concrete trainer implementation."""
    module = _import_trainer_module(trainer_module)
    partial_candidates: list[tuple[type[Any], list[str]]] = []
    local: dict[int, type[Any]] = {}
    imported: dict[int, type[Any]] = {}
    for value in vars(module).values():
        if not inspect.isclass(value) or inspect.isabstract(value) or value is TrainerInterface:
            continue
        if _looks_like_framework_impl(value):
            continue
        if any(hasattr(value, method) for method in _REQUIRED_TRAINER_METHODS):
            missing_methods = [
                method for method in _REQUIRED_TRAINER_METHODS if not callable(getattr(value, method, None))
            ]
            if missing_methods:
                partial_candidates.append((value, missing_methods))
                continue
            group = local if value.__module__ == module.__name__ else imported
            group[id(value)] = value

    candidates = local or imported
    if len(candidates) > 1:
        names = sorted(
            cls.__qualname__ if local else f"{cls.__module__}.{cls.__qualname__}" for cls in candidates.values()
        )
        raise _AmbiguousTrainerError(
            f"Multiple trainers in {trainer_module}: {', '.join(names)}. "
            "Keep one trainer class in this module or set trainer_module_path to a module that defines only "
            "the trainer you want."
        )
    if candidates:
        trainer_cls = next(iter(candidates.values()))
        return cast("TrainerInterface", trainer_cls())

    if partial_candidates:
        trainer_cls, missing_methods = partial_candidates[0]
        raise PipelineError(f"Trainer {trainer_cls.__name__} is missing required methods: {', '.join(missing_methods)}")
    raise PipelineError(f"No TrainerInterface implementation found in {trainer_module}")


def _load_trainer_or_adapter(
    trainer_module: str | None,
    *,
    input_shaper: Any = None,
    shaper_factory: Callable[[], Any] | None = None,
) -> TrainerInterface:
    if not trainer_module:
        raise PipelineError("trainer_module_path is required for training")
    try:
        return _discover_trainer(trainer_module)
    except _AmbiguousTrainerError:
        raise
    except PipelineError as exc:
        framework_impl = _load_framework_impl(trainer_module)
        if framework_impl is None:
            raise exc
        shaper = shaper_factory() if shaper_factory is not None else input_shaper
        return MLFrameworkTrainerAdapter(framework_impl, input_shaper=shaper)


def _load_framework_impl(trainer_module: str) -> Any | None:
    module = _import_trainer_module(trainer_module)
    for value in vars(module).values():
        if inspect.isclass(value) and not inspect.isabstract(value) and _looks_like_framework_impl(value):
            return value()
    return None


def trainer_file_module(trainer_module: str | None) -> tuple[str, str] | None:
    """For a trainer named by a file path, the module name it is loaded under and the file's path; else ``None``."""
    if not trainer_module:
        return None
    path = Path(trainer_module)
    if not path.exists():
        return None
    # One module name of one component: a dot or any other character a name cannot hold becomes an underscore.
    return f"cadlag_dynamic_trainer_{re.sub(r'[^0-9A-Za-z_]', '_', path.stem)}", str(path)


def _import_trainer_module(trainer_module: str) -> ModuleType:
    file_module = trainer_file_module(trainer_module)
    if file_module is not None:
        try:
            return user_code.load_file_module(*file_module)
        except ImportError as exc:
            raise PipelineError(f"Unable to import trainer module from {trainer_module}: {exc}") from exc
    try:
        return importlib.import_module(trainer_module)
    except ImportError as exc:
        raise PipelineError(f"Unable to import trainer module '{trainer_module}': {exc}") from exc


def _looks_like_framework_impl(cls: type[Any]) -> bool:
    return all(callable(getattr(cls, method, None)) for method in _FRAMEWORK_MARKER_METHODS)


def _require_registry(context: TrainingContext) -> Any:
    registry = context.config.get("registry")
    if registry is None:
        raise PipelineError("TrainingContext.config['registry'] is required for TrainerExecution")
    return registry


def _require_label_store(context: TrainingContext) -> Any:
    data_service = context.config.get("data_service")
    label_store = getattr(data_service, "label_store", None)
    if label_store is None:
        raise PipelineError("TrainingContext.config['data_service'].label_store is required for TrainerExecution")
    return label_store


def _build_training_config(
    context: TrainingContext,
    contract: Mapping[str, Any],
    filled_defaults: Mapping[str, Any],
) -> dict[str, Any]:
    # The request's hyperparameters come first and pass through unchanged, then the filled defaults,
    # then the platform keys, which win over a hyperparameter of the same name.
    config: dict[str, Any] = dict(context.training_config)
    config.update(filled_defaults)
    feature_list = _feature_list(config)
    config.update(
        {
            "feature_list": feature_list,
            "feature_columns": feature_list,
            "label_columns": list(context.label_columns or []),
            "label_schema": dict(context.label_schema or {}),
            "output_type": str(contract["output_type"]),
            "output_dims": list(contract["output_dims"]),
            "n_classes": contract["n_classes"],
        }
    )
    config["model_config"] = {key: config[key] for key in _MODEL_CONFIG_KEYS if config.get(key) is not None}
    return config


def _experiment_writer(context: TrainingContext, registry: Any) -> ExperimentWriter | None:
    if not context.experiment_id:
        return None
    tracker = getattr(registry, "experiment", None)
    if tracker is None or not hasattr(tracker, "log_metric"):
        return None
    return ExperimentWriter(tracker, context.experiment_id)


def _artifact_dir(context: TrainingContext) -> Path:
    return _models_root(context) / _model_family(context.model_name) / context.run_id


async def _training_feeds(registry: Any, context: TrainingContext) -> dict[str, list[dict[str, Any]]]:
    """For each dataset version the model trains and validates on, the provenance that version records.

    A version frozen without any records an empty list.
    """
    feeds: dict[str, list[dict[str, Any]]] = {}
    for version_id in _unique_ids(context.dataset_version_id, context.val_dataset_version_id):
        version = await registry.dataset.resolve_version(version_id)
        feeds[version_id] = list((version.metadata or {}).get("provenance", []))
    return feeds


def _register_model_request(
    context: TrainingContext,
    manifest: ArtifactManifest,
    training_result: TrainingResult,
    training_config: dict[str, Any],
    version_tag: str,
    artifact_dir: Path,
    contract: Mapping[str, Any],
    training_feeds: Mapping[str, list[dict[str, Any]]],
    training_range: tuple[datetime, datetime],
    trainer_val_start: datetime,
) -> RegisterModelRequest:
    config_json = _model_config_json(
        context,
        manifest,
        training_result,
        training_config,
        version_tag,
        contract,
        training_feeds,
        training_range,
        trainer_val_start,
    )
    return RegisterModelRequest(
        model_name=context.model_name,
        version_tag=version_tag,
        framework=context.framework,
        model_path=str(artifact_dir),
        model_file=manifest.filename,
        config_json=config_json,
        metadata={"training_metrics": user_code.storable(_to_plain_dict(training_result))},
    )


def _parse_manifest_class_mapping(raw_mapping: Any) -> dict[int, str]:
    if not isinstance(raw_mapping, Mapping):
        raise PipelineError(f"Manifest class_mapping must be a mapping, got {type(raw_mapping).__name__}")
    parsed: dict[int, str] = {}
    for key, value in raw_mapping.items():
        if isinstance(key, bool):
            raise PipelineError(f"Manifest class_mapping has invalid key {key!r}")
        try:
            int_key = int(key)
        except (TypeError, ValueError) as exc:
            raise PipelineError(f"Manifest class_mapping has non-integer key {key!r}") from exc
        parsed[int_key] = str(value)
    return parsed


def _model_config_json(
    context: TrainingContext,
    manifest: ArtifactManifest,
    training_result: TrainingResult,
    training_config: dict[str, Any],
    version_tag: str,
    contract: Mapping[str, Any],
    training_feeds: Mapping[str, list[dict[str, Any]]],
    training_range: tuple[datetime, datetime],
    trainer_val_start: datetime,
) -> dict[str, Any]:
    config_json = dict(manifest.config_json)
    feature_names = list(manifest.feature_names or config_json.get("feature_list") or _feature_list(training_config))
    output_type = str(contract["output_type"])
    output_dims = list(contract["output_dims"])
    n_classes = contract["n_classes"]
    window_size = int(config_json.get("window_size", training_config["window_size"]))

    registered_class_mapping = (
        dict(context.class_mapping) if output_type == "classification" and context.class_mapping is not None else None
    )
    if "class_mapping" in manifest.config_json and manifest.config_json["class_mapping"] is not None:
        manifest_mapping = _parse_manifest_class_mapping(manifest.config_json["class_mapping"])
        if manifest_mapping != registered_class_mapping:
            raise PipelineError(
                f"Manifest class_mapping {manifest_mapping!r} differs from registered "
                f"class_mapping {registered_class_mapping!r}"
            )

    config_json.update(
        {
            "model_name": context.model_name,
            "version_tag": version_tag,
            "framework": context.framework,
            "model_file": manifest.filename,
            "feature_list": feature_names,
            "feature_names": feature_names,
            "window_size": window_size,
            "n_features": int(config_json.get("n_features", len(feature_names))),
            "input_dims": list(config_json.get("input_dims", [window_size, len(feature_names)])),
            "output_type": output_type,
            "output_dims": output_dims,
            "label_columns": list(context.label_columns or []),
            "training_dataset_version_ids": _unique_ids(context.dataset_version_id, context.val_dataset_version_id),
            "training_feeds": {version_id: list(feeds) for version_id, feeds in training_feeds.items()},
            "training_range_start": training_range[0].astimezone(UTC).isoformat(),
            "training_range_end": training_range[1].astimezone(UTC).isoformat(),
            "trainer_val_start": trainer_val_start.astimezone(UTC).isoformat(),
            "training_feature_set_version_ids": _unique_ids(
                context.feature_set_version_id,
                context.val_feature_set_version_id,
            ),
            "training_label_set_version_ids": _unique_ids(
                context.label_set_version_id,
                context.val_label_set_version_id,
            ),
            "training_defaults_applied": dict(context.training_defaults_applied) or None,
            "extras": {
                "training_config": training_config,
                "manifest": _to_plain_dict(manifest),
                "training_metrics": user_code.storable(_to_plain_dict(training_result)),
            },
        }
    )
    trainer_file = trainer_file_module(context.trainer_module)
    if trainer_file is not None:
        module, path = trainer_file
        config_json["extras"]["trainer_file"] = {"module": module, "path": str(Path(path).absolute())}
    if context.interval is not None:
        config_json["interval"] = context.interval
    if output_type == "classification":
        config_json["n_classes"] = int(n_classes)
        config_json["class_mapping"] = registered_class_mapping
    else:
        config_json.pop("n_classes", None)
        config_json.pop("class_mapping", None)
    return config_json


def _feature_list(config: dict[str, Any]) -> list[str]:
    raw = config.get("feature_list") or config.get("feature_columns")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list | tuple):
        return [str(item) for item in raw]
    return []


def _unique_ids(*values: str | None) -> list[str]:
    result: list[str] = []
    for value in values:
        if value is not None and value not in result:
            result.append(value)
    return result


def _to_plain_dict(value: Any) -> dict[str, Any]:
    if is_dataclass(value):
        return dict(value.__dict__)
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    if isinstance(value, dict):
        return dict(value)
    return {}
