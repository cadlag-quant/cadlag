# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Label materialization, storage and recomputation on top of the SDK label builder contract."""

from __future__ import annotations

import hashlib
import importlib
import platform
import re
import shutil
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl

from cadlag_ce.core import user_code
from cadlag_ce.core.artifact_hash import feature_file
from cadlag_ce.data.feature_store import _polars_to_pandas
from cadlag_sdk.labels import (
    BaseLabelBuilder,
    LabelBuildError,
    LabelSchema,
    LabelSpec,
    check_label_builder_conformance,
    compose_labels,
)

_PROVENANCE_COLUMNS = ("provider", "data_type")
_LABEL_FILE_NAME = "labels.parquet"
_BUILDER_PATH_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
_PLATFORM_PACKAGES = ("cadlag_ce", "cadlag_sdk", "cadlag_pro")

LABEL_IDENTITY_TIMEOUT_SECONDS = 60.0
"""How long a user label builder's import, ``version`` and ``schema()`` may take."""
LABEL_BUILD_TIMEOUT_SECONDS = 3600.0
"""How long a user label builder's materialization of one partition, or its replay, may take."""


@dataclass
class LabelMaterializationResult:
    """Outcome of materializing one label version from one feature file."""

    row_count: int
    sample_count: int
    content_hash: str
    storage_uri: str
    class_counts: dict[str, dict[int, int]] = field(default_factory=dict)
    checked_positions: list[int] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=dict)


def _read_input(feature_storage_uri: str) -> tuple[pl.Series, pd.DataFrame]:
    """Read a feature file and return its UTC timestamps and the label builder's input frame."""
    features = pl.read_parquet(feature_file(feature_storage_uri))
    dtype = features.schema["timestamp"]
    if isinstance(dtype, pl.Datetime):
        # one UTC normalisation feeds both the label file's timestamps and the builder's index
        stamps = pl.col("timestamp").dt
        features = features.with_columns(
            stamps.replace_time_zone("UTC") if dtype.time_zone is None else stamps.convert_time_zone("UTC")
        )
    timestamps = features["timestamp"]
    data = _polars_to_pandas(features.drop([name for name in _PROVENANCE_COLUMNS if name in features.columns]))
    return timestamps, data


def _label_columns(timestamps: pl.Series, labels: pd.DataFrame) -> pl.DataFrame:
    """Return the label file layout: ``timestamp`` and the label columns, as ``Float64`` or ``Int64``."""
    columns = [timestamps.alias("timestamp")]
    for name in labels.columns:
        series = labels[name].reset_index(drop=True)
        target = pl.Float64 if pd.api.types.is_float_dtype(series.dtype) else pl.Int64
        columns.append(cast("pl.Series", pl.from_pandas(series)).cast(target).alias(str(name)))
    return pl.DataFrame(columns)


def resolve_label_builder(path: str) -> BaseLabelBuilder:
    """Import the label builder named by *path* and return an instance of it.

    Raises:
        LabelBuildError: If *path* is malformed, does not import, does not name
            a ``BaseLabelBuilder`` subclass, lacks a valid ``version`` or cannot
            be instantiated with no arguments. The error names *path*.
    """
    if not isinstance(path, str) or not _BUILDER_PATH_RE.fullmatch(path):
        raise LabelBuildError(f"label builder path {path!r} must have the form 'package.module:ClassName'")
    module_name, _, class_name = path.partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise LabelBuildError(f"label builder path {path!r} does not import: {exc}") from exc
    cls = getattr(module, class_name, None)
    if not (isinstance(cls, type) and issubclass(cls, BaseLabelBuilder)):
        raise LabelBuildError(f"label builder path {path!r} does not name a BaseLabelBuilder subclass")
    version = getattr(cls, "version", None)
    if version is None:
        raise LabelBuildError(f"label builder {path!r} declares no version")
    if not isinstance(version, str) or not version or any(char.isspace() for char in version):
        raise LabelBuildError(
            f"label builder {path!r} version {version!r} must be a non-empty string with no whitespace"
        )
    try:
        return cls()
    except Exception as exc:
        raise LabelBuildError(f"label builder {path!r} cannot be created with no arguments: {exc}") from exc


def is_user_label_builder(path: str) -> bool:
    """Return whether *path* names a module outside the Cadlag platform packages."""
    return path.partition(":")[0].split(".", maxsplit=1)[0] not in _PLATFORM_PACKAGES


def run_user_label_builder(builder: str, entry: str, payload: dict[str, Any], *, timeout: float) -> Any:
    """Run *entry* for the user label builder *builder* in a new child process.

    Raises:
        LabelBuildError: If the builder raised, if the child stopped without a result or if it ran out of
            time. The error names *builder*; a builder ``ValueError`` keeps its message, any other error
            is prefixed with its class name.
        UserCodeStartError: If the child process could not be started.
    """
    try:
        return user_code.run(entry, payload, timeout=timeout, skip=_PLATFORM_PACKAGES)
    except user_code.UserCodeError as exc:
        if exc.kind == "timeout":
            text = f"label builder {builder!r} did not finish within {timeout:g} seconds"
        elif exc.kind == "stopped":
            text = f"label builder {builder!r} {exc}"
        else:
            text = str(exc) if exc.is_value_error else f"{exc.error_type}: {exc}"
            if builder not in text:
                text = f"{text} (label builder {builder!r})"
        raise LabelBuildError(text) from None


def loaded_builder_source(builder_class: type) -> tuple[str, str]:
    """Return the source text and SHA-256 of the module that defines *builder_class*, as it was compiled.

    Raises:
        ValueError: If the module was not compiled from a readable UTF-8 ``.py`` file in this process.
    """
    module_name = builder_class.__module__
    loaded = user_code.loaded_source(module_name)
    if loaded is None:
        raise ValueError(f"label builder module {module_name!r} source is unreadable")
    try:
        text = loaded.data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"label builder module {module_name!r} source is unreadable: {exc}") from exc
    return text, loaded.sha256


def _label_value_hash(labels: pd.DataFrame) -> str:
    """Return the value hash of a label frame: lowercase hex SHA-256 over the encoded rows."""
    fields: list[tuple[str, str]] = [("timestamp", "<i8")]
    for position, name in enumerate(labels.columns):
        dtype = labels[name].dtype
        if pd.api.types.is_float_dtype(dtype):
            value_type = "<f8"
        elif pd.api.types.is_integer_dtype(dtype):
            value_type = "<i8"
        else:
            raise TypeError(f"label column {name!r} has dtype {dtype}; only Float64 and Int64 are hashed")
        fields.extend([(f"null{position}", "u1"), (f"value{position}", value_type)])
    rows = np.zeros(len(labels), dtype=np.dtype(fields))
    index = labels.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("label frame must have a DatetimeIndex")
    rows["timestamp"] = index.tz_convert("UTC").as_unit("ns").asi8
    for position, name in enumerate(labels.columns):
        column = labels[name]
        null = column.isna().to_numpy(dtype="bool")
        rows[f"null{position}"] = null.astype("uint8")
        if pd.api.types.is_float_dtype(column.dtype):
            values = column.to_numpy(dtype="float64", na_value=np.nan)
            # -0.0 is written as 0.0 and a null as eight zero bytes
            rows[f"value{position}"] = np.where(null | (values == 0.0), 0.0, values)
        else:
            rows[f"value{position}"] = column.to_numpy(dtype="int64", na_value=0)
    return hashlib.sha256(rows.tobytes()).hexdigest()


def _sample_mask(labels: pd.DataFrame) -> Any:
    return labels.notna().all(axis=1).to_numpy(dtype="bool")


def _class_counts(labels: pd.DataFrame, schema: LabelSchema) -> dict[str, dict[int, int]]:
    """Count the sample rows of every class index of every ``class`` column."""
    sample = _sample_mask(labels)
    counts: dict[str, dict[int, int]] = {}
    for column in schema.columns:
        if column.type != "class":
            continue
        n_classes = column.n_classes or 0
        values = labels[column.name].to_numpy(dtype="int64", na_value=0)[sample]
        per_class = np.bincount(values, minlength=n_classes)
        counts[column.name] = {index: int(per_class[index]) for index in range(n_classes)}
    return counts



def _environment_record(spec: LabelSpec) -> dict[str, str]:
    """Return the environment record of a label version."""
    top_level = spec.builder.partition(":")[0].partition(".")[0]
    distributions = metadata.packages_distributions().get(top_level) or []
    distribution = sorted(distributions)[0] if distributions else ""
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "builder_distribution": distribution,
        "builder_distribution_version": metadata.version(distribution) if distribution else "",
    }


class LabelStore:
    """Materializes, stores and reads label files, one file per label version."""

    def __init__(self, labels_root: str) -> None:
        self.labels_root = labels_root

    def materialize(
        self,
        feature_storage_uri: str,
        spec: LabelSpec,
        label_set_version_id: str,
        check_rows: int,
    ) -> LabelMaterializationResult:
        """Build, check and write the labels of one version from one feature file.

        Every rule failure is raised before the label directory is created. The
        file is written once: a second call for the same version raises
        ``FileExistsError``.
        """
        timestamps, data = _read_input(feature_storage_uri)
        labels = compose_labels(data, spec)
        checked_positions = check_label_builder_conformance(data, spec, check_rows)
        schema = resolve_label_builder(spec.builder).schema(spec.params)
        frame = _label_columns(timestamps, labels)
        content_hash = _label_value_hash(labels)
        environment = _environment_record(spec)

        directory = Path(self.labels_root) / label_set_version_id
        directory.mkdir(parents=True, exist_ok=False)
        path = directory / _LABEL_FILE_NAME
        try:
            frame.write_parquet(path, compression="zstd", compression_level=3)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return LabelMaterializationResult(
            row_count=len(labels),
            sample_count=int(_sample_mask(labels).sum()),
            content_hash=content_hash,
            storage_uri=str(path),
            class_counts=_class_counts(labels, schema),
            checked_positions=checked_positions,
            environment=environment,
        )

    def load(self, storage_uri: str) -> pl.DataFrame:
        """Read a label file: ``timestamp`` and the label columns, sorted by timestamp."""
        return pl.read_parquet(storage_uri).sort("timestamp")

    def recompute(self, feature_storage_uri: str, spec: LabelSpec) -> pl.DataFrame:
        """Recompute a version's labels from its feature file with the installed builder, writing nothing."""
        timestamps, data = _read_input(feature_storage_uri)
        return _label_columns(timestamps, compose_labels(data, spec)).sort("timestamp")


def materialize_labels(
    store: LabelStore,
    feature_storage_uri: str,
    spec: LabelSpec,
    label_set_version_id: str,
    check_rows: int,
    *,
    source_sha256: str | None = None,
) -> LabelMaterializationResult:
    """Materialize one label version: a platform builder in this process, a user builder in a child process.

    The child refuses before it builds anything when the module that defines the builder class is no
    longer the source whose SHA-256 is *source_sha256*. When the child fails, a label directory it left
    for this version is removed.

    Raises:
        LabelBuildError: On a builder or label rule failure, a changed module, a child that stopped
            without a result or ran out of time.
        UserCodeStartError: If the child process could not be started.
    """
    if not is_user_label_builder(spec.builder):
        return store.materialize(feature_storage_uri, spec, label_set_version_id, check_rows)
    directory = Path(store.labels_root) / label_set_version_id
    existed = directory.exists()
    try:
        reply = run_user_label_builder(
            spec.builder,
            "cadlag_ce.data.label_store:_materialize_in_child",
            {
                "labels_root": store.labels_root,
                "feature_storage_uri": feature_storage_uri,
                "spec": spec.model_dump(mode="json"),
                "label_set_version_id": label_set_version_id,
                "check_rows": check_rows,
                "source_sha256": source_sha256,
            },
            timeout=LABEL_BUILD_TIMEOUT_SECONDS,
        )
    except LabelBuildError:
        if not existed:
            shutil.rmtree(directory, ignore_errors=True)
        raise
    reply["class_counts"] = {
        column: {int(index): count for index, count in counts.items()}
        for column, counts in reply["class_counts"].items()
    }
    return LabelMaterializationResult(**reply)


def _materialize_in_child(payload: dict[str, Any]) -> dict[str, Any]:
    spec = LabelSpec.model_validate(payload["spec"])
    if payload["source_sha256"] is not None:
        builder_class = type(resolve_label_builder(spec.builder))
        _, sha256 = loaded_builder_source(builder_class)
        if sha256 != payload["source_sha256"]:
            raise LabelBuildError(
                f"label builder module {builder_class.__module__!r} changed while this run was using it; "
                "a changed builder module needs a new builder version and a new label set name"
            )
    store = LabelStore(payload["labels_root"])
    result = store.materialize(
        payload["feature_storage_uri"], spec, payload["label_set_version_id"], payload["check_rows"]
    )
    return asdict(result)
