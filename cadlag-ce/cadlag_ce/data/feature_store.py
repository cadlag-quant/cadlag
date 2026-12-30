# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.




"""Feature computation and retrieval on top of the feature builder contract."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import asdict
from datetime import UTC, date, datetime, time
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import duckdb
import pandas as pd
import polars as pl
import structlog

from cadlag_ce.core import user_code
from cadlag_ce.core.artifact_hash import feature_file
from cadlag_ce.data.types import MaterializationResult
from cadlag_sdk.features import (
    FeatureBuildError,
    FeatureBuilderSet,
    as_feature_config,
    compose_features,
    compose_features_for_bar,
    discover_feature_builders,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cadlag_sdk.features import BaseFeatureBuilder, FeatureConfig, FeatureFrame

log = structlog.get_logger("data")

FEATURE_BUILD_TIMEOUT_SECONDS = 3600.0
"""How long one feature build in a child process may run, in seconds."""


class FeatureStoreError(Exception):
    """Raised on Polars↔pandas boundary violations."""


class ChildFeatureBuildError(FeatureBuildError):
    """A feature build in a child process failed.

    Attributes:
        stopped_at_shutdown: Whether the server's shutdown stopped the build's process.
    """

    def __init__(self, message: str, *, stopped_at_shutdown: bool) -> None:
        super().__init__(message)
        self.stopped_at_shutdown = stopped_at_shutdown


_NULLABLE_INT_TYPES = frozenset(
    {
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    }
)


def _polars_to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """Convert Polars DataFrame to pandas with UTC datetime index.

    Nullable integer columns are restored to ``pd.Int64Dtype()`` so that
    ``null`` stays as ``pd.NA`` rather than being coerced to ``NaN``/``float64``.
    """
    pdf = df.to_pandas()
    if "timestamp" in pdf.columns:
        if not pd.api.types.is_datetime64_any_dtype(pdf["timestamp"]):
            pdf["timestamp"] = pd.to_datetime(pdf["timestamp"], utc=True)
        elif pdf["timestamp"].dt.tz is None:
            pdf["timestamp"] = pdf["timestamp"].dt.tz_localize("UTC")
        pdf = pdf.set_index("timestamp")
    for i, col in enumerate(df.columns):
        pl_dtype = df.dtypes[i]
        if pl_dtype in _NULLABLE_INT_TYPES and col in pdf.columns:
            pdf[col] = pdf[col].astype(pd.Int64Dtype())
    return pdf


def _pandas_to_polars(pdf: pd.DataFrame) -> pl.DataFrame:
    """Convert pandas DataFrame back to Polars, rejecting duplicate columns."""
    if len(pdf.columns) != len(set(pdf.columns)):
        raise FeatureStoreError("Duplicate column names in feature output")
    pdf_reset = pdf.reset_index()
    for col in pdf_reset.columns:
        dtype = pdf_reset[col].dtype
        if dtype.kind == "f" or hasattr(dtype, "na_value") or str(dtype).startswith("Int"):
            pdf_reset[col] = pdf_reset[col].astype("object").where(pdf_reset[col].notna(), None)
    return pl.from_pandas(pdf_reset)


def _end_bound_text(value: str) -> str:
    """A range end as the text DuckDB compares: a date-only end is the last second of its day, in UTC."""
    try:
        day = date.fromisoformat(value)
    except ValueError:
        return value
    return datetime.combine(day, time(23, 59, 59), tzinfo=UTC).isoformat()


class FeatureStore:
    """Feature computation and retrieval.

    Features are computed by the builders installed through the
    ``cadlag.features`` entry-point group, unless ``builders`` (keyed by
    group-key prefix) is given.
    """

    def __init__(self, parquet_root: str, *, builders: Mapping[str, BaseFeatureBuilder] | None = None) -> None:
        self.parquet_root = parquet_root
        self._builders: FeatureBuilderSet | None = None if builders is None else FeatureBuilderSet(builders)
        self._discovery_lock = Lock()

    def _builder_set(self) -> FeatureBuilderSet:
        if self._builders is None:
            with self._discovery_lock:
                if self._builders is None:
                    self._builders = discover_feature_builders()
        return self._builders

    def require_builders(self, config: dict[str, Any] | FeatureConfig) -> None:
        """Resolve all feature groups using the same builders as per-bar computation."""
        groups = as_feature_config(config).groups
        builders = self._builder_set()
        for key in groups:
            builders.resolve(key)

    def compute_for_bar(
        self,
        bar: Any,
        history_buffer: list[Any],
        config: dict[str, Any] | FeatureConfig,
    ) -> dict[str, Any]:
        """Compute the current bar's features from the earlier bars in *history_buffer*.

        Returns an empty dict while the history is too short for every feature.
        """
        return dict(compose_features_for_bar(bar, history_buffer, config, self._builder_set()))

    def _compute(self, pdf: pd.DataFrame, config: dict[str, Any] | FeatureConfig) -> FeatureFrame:
        return compose_features(pdf, config, self._builder_set())

    def compute_features(
        self,
        ohlcv: pl.DataFrame,
        config: dict[str, Any] | FeatureConfig,
    ) -> pl.DataFrame:
        """Batch feature computation without the leading warmup rows. Returns flat Polars DataFrame."""
        return _pandas_to_polars(self._compute(_polars_to_pandas(ohlcv), config).frame)

    def load_materialized(
        self,
        feature_set_version_id: str,
        storage_uri: str,
    ) -> pl.DataFrame:
        """Load pre-computed features from Parquet via DuckDB.

        The file is the one the version's ``storage_uri`` names; a directory holds
        ``features.parquet``. No path is derived from the version ID.
        """
        path = str(feature_file(storage_uri))
        with duckdb.connect() as conn:
            conn.execute("SET TimeZone = 'UTC'")  # UTC-labelled timestamps whatever zone the process runs in
            result = conn.execute("SELECT * FROM read_parquet(?)", [path]).pl()
            return result

    def materialize_range(
        self,
        feature_set_version_id: str,
        storage_uri: str,
        dataset_version_id: str | None = None,
        start: str | None = None,
        end: str | None = None,
        preceding_rows: int = 0,
    ) -> pl.DataFrame:
        """Read a range plus a bounded number of preceding available rows.

        The end is inclusive: a date-only ``end`` covers its whole day.
        """
        if preceding_rows < 0 or (preceding_rows and start is None):
            raise ValueError("preceding_rows must be nonnegative and requires start")
        path = str(feature_file(storage_uri))
        filters: list[str] = []
        params: list[Any] = [path]
        if start:
            filters.append("timestamp >= ?")
            params.append(start)
        if end:
            filters.append("timestamp <= ?")
            params.append(_end_bound_text(end))
        query = "SELECT * FROM read_parquet(?)"
        if filters:
            query += " WHERE " + " AND ".join(filters)
        if preceding_rows:
            query = (
                "(" + query + ") UNION ALL "
                "(SELECT * FROM read_parquet(?) WHERE timestamp < ? ORDER BY timestamp DESC LIMIT ?)"
            )
            params.extend([path, start, preceding_rows])
        query += " ORDER BY timestamp"
        with duckdb.connect() as conn:
            conn.execute("SET TimeZone = 'UTC'")  # date-string bounds are UTC, whatever zone the process runs in
            return conn.execute(query, params).pl()

    def compute_features_for_range(
        self,
        ohlcv_with_warmup: pl.DataFrame,
        feature_lookback: int,
        config: dict[str, Any] | FeatureConfig,
    ) -> pl.DataFrame:
        """Batch feature computation over a warmup-padded range.

        The computation trims the leading warmup rows once, so this method
        returns ``compute_features`` output directly. ``feature_lookback`` is
        used only to warn when the trimmed warmup differs from it (indicating a
        misconfigured warmup buffer).
        """
        result = self._compute(_polars_to_pandas(ohlcv_with_warmup), config)
        features = _pandas_to_polars(result.frame)
        observed_drop = result.lookback
        if feature_lookback > 0 and observed_drop != feature_lookback:
            log.warning(
                "compute_features_for_range.lookback_mismatch",
                expected_lookback=feature_lookback,
                observed_drop=observed_drop,
            )
        return features

    def materialize(
        self,
        ohlcv: pl.DataFrame,
        feature_config: dict[str, Any] | FeatureConfig,
        output_path: str,
    ) -> MaterializationResult:
        """Compute features for the entire dataset and write flat Parquet.

        Every computation error is raised before the output directory is created.
        The written file holds features only (the input columns and declared
        features, with no label columns). ``feature_lookback`` is the number of
        leading warmup rows, which the file does not hold, so ``usable_rows``
        equals ``row_count``.
        """
        pdf = _polars_to_pandas(ohlcv)
        result = self._compute(pdf, feature_config)
        features_pl = _pandas_to_polars(result.frame)
        Path(output_path).mkdir(parents=True, exist_ok=True)
        parquet_path = f"{output_path}/features.parquet"
        features_pl.write_parquet(parquet_path, compression="snappy")

        feature_lookback = result.lookback


        usable_rows = len(features_pl)
        feature_schema = {col: str(dtype) for col, dtype in zip(features_pl.columns, features_pl.dtypes, strict=False)}
        content_hash = hashlib.sha256(Path(parquet_path).read_bytes()).hexdigest()

        return MaterializationResult(
            row_count=len(features_pl),
            column_count=len(features_pl.columns),
            storage_uri=output_path,
            feature_schema=feature_schema,
            feature_lookback=feature_lookback,
            usable_rows=usable_rows,
            content_hash=content_hash,
        )


def materialize_features(
    ohlcv_path: str,
    feature_config: dict[str, Any] | FeatureConfig,
    output_path: str,
) -> MaterializationResult:
    """Build one feature file in a new child process, with the feature builders as they are on disk.

    The child reads the OHLCV Parquet file at *ohlcv_path*, discovers the installed ``cadlag.features``
    providers and calls :meth:`FeatureStore.materialize`, which writes ``features.parquet`` under
    *output_path*. When the child fails, an output folder that did not exist before the call is removed.

    Raises:
        ChildFeatureBuildError: If a builder or provider raised, if the child stopped without a result, or if
            it did not finish within ``FEATURE_BUILD_TIMEOUT_SECONDS``. An error raised as a ``ValueError``
            keeps its message; any other is prefixed with its class name. The error records whether the
            server's shutdown stopped the child.
        UserCodeStartError: If the child process could not be started.
    """
    config = feature_config if isinstance(feature_config, dict) else feature_config.model_dump(mode="json")
    directory = Path(output_path)
    existed = directory.exists()
    timeout = FEATURE_BUILD_TIMEOUT_SECONDS
    try:
        reply = user_code.run(
            "cadlag_ce.data.feature_store:_materialize_in_child",
            {"ohlcv_path": ohlcv_path, "feature_config": config, "output_path": output_path},
            timeout=timeout,
        )
    except user_code.UserCodeError as exc:
        if not existed:
            shutil.rmtree(directory, ignore_errors=True)
        if exc.kind == "timeout":
            text = f"feature build did not finish within {timeout:g} seconds"
        elif exc.kind == "stopped":
            text = f"feature build {exc}"
        else:
            text = str(exc) if exc.is_value_error else f"{exc.error_type}: {exc}"
        raise ChildFeatureBuildError(text, stopped_at_shutdown=exc.at_shutdown) from None
    return MaterializationResult(**reply)


def _materialize_in_child(payload: dict[str, Any]) -> dict[str, Any]:
    store = FeatureStore(str(Path(payload["output_path"]).parent))
    result = store.materialize(
        pl.read_parquet(payload["ohlcv_path"]), payload["feature_config"], payload["output_path"]
    )
    return asdict(result)
