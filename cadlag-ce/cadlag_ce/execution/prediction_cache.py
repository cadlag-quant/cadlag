# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Prediction cache: store, retrieve, detect gaps, generate on demand.

Used by: SimulationEngine._run_research(), _run_sweep()
NOT used by: _run_simulation() (per-bar ModelRuntime.predict() instead), _run_backtrader()
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import polars as pl
import structlog

from cadlag_ce.core.domain import PredictionOutput
from cadlag_ce.core.exceptions import InvalidBindingError, MissingFeatureConfigError
from cadlag_ce.execution.model_runtime import create_model_runtime

if TYPE_CHECKING:
    from cadlag_ce.core.protocols import InputShaper
    from cadlag_ce.data.data_service import DataService
    from cadlag_ce.registry.model_registry import ModelArtifact

__all__ = ["MissingFeatureConfigError", "PredictionCacheService"]

log = structlog.get_logger("execution")

_INTERVAL_SECONDS: dict[str, int] = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1_800,
    "H1": 3_600,
    "H4": 14_400,
    "D1": 86_400,
    "W1": 604_800,
    "MN1": 2_592_000,
}


def _lineage_feature_uri(feature_set_version_id: str, feature_storage_uri: str | None) -> str:
    """Return the materialized feature file's URI, which the lineage path requires."""
    if not feature_storage_uri:
        raise InvalidBindingError(
            f"feature set version {feature_set_version_id} has no materialized feature file: its storage_uri is empty"
        )
    return feature_storage_uri


class PredictionCacheService:
    """Prediction cache: store, retrieve, detect gaps, generate on demand.

    Tier: CE (basic). Pro extension: parallel gap generation, intelligent caching.

    Used by: SimulationEngine._run_research(), _run_sweep()
    NOT used by: _run_simulation() (per-bar ModelRuntime.predict() instead), _run_backtrader()
    """

    def __init__(self, data_service: DataService, input_shaper: InputShaper) -> None:
        self.data_service = data_service
        self.input_shaper = input_shaper

    def resolve_predictions(
        self,
        model_version: ModelArtifact,
        start: datetime,
        end: datetime,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
        feature_config: dict[str, Any] | None = None,
        feature_lookback: int = 0,
        symbol: str | None = None,
        interval: str | None = None,
        feature_storage_uri: str | None = None,
    ) -> dict[datetime, PredictionOutput]:
        """Main entry. Returns complete predictions dict keyed by bar timestamp.

        The ExecutionRouter resolves and validates dataset/feature-set IDs and
        feature metadata before constructing ResolvedBindings. If either cache
        lineage ID is absent, this method follows the ephemeral path using the
        caller-supplied feature_config and feature_lookback, then returns
        request-local predictions without loading or writing persistent cache rows.

        Steps:
        1. Use caller-resolved dataset_version_id / feature_set_version_id when both exist
        2. Load cached predictions from DataService (PG/Parquet) only for persisted cache lineage
        3. Detect gaps in the requested range
        4. Generate missing predictions (advisory lock + batch predict + persistent write when lineage IDs exist)
        5. Return merged dict
        """
        persist_cache = bool(dataset_version_id and feature_set_version_id)
        if persist_cache:
            feature_storage_uri = _lineage_feature_uri(str(feature_set_version_id), feature_storage_uri)

        cached = (
            self._load_cached(
                model_version,
                start,
                end,
                dataset_version_id,
                feature_set_version_id,
            )
            if persist_cache
            else {}
        )

        resolved_symbol = symbol or model_version.config_json.get("symbol")
        resolved_interval = interval or model_version.config_json.get("interval", "D1")
        if not resolved_symbol:
            raise ValueError("Prediction gap detection requires symbol")

        model_config = model_version.config_json
        window_context = max(int(model_config.get("window_size", 1)) - 1, 0)
        if persist_cache:
            inputs = self.data_service.feature_store.materialize_range(
                feature_set_version_id=feature_set_version_id,  # type: ignore[arg-type]
                storage_uri=feature_storage_uri,  # type: ignore[arg-type]
                dataset_version_id=dataset_version_id,
                start=start.isoformat(),
                end=end.isoformat(),
                preceding_rows=window_context,
            )
        else:
            if feature_config is None:
                raise MissingFeatureConfigError("On-the-fly prediction requires ResolvedBindings.feature_config.")
            inputs = self._raw_context(
                resolved_symbol,
                resolved_interval,
                start,
                end,
                max(feature_lookback, 0) + window_context,
            )
        inputs = self._ordered_inputs(inputs)
        available = inputs["timestamp"].to_list() if not inputs.is_empty() else []
        targets = [ts for ts in available if start <= ts <= end]
        gaps = self._detect_gaps(
            set(cached.keys()),
            resolved_symbol,
            start,
            end,
            resolved_interval,
            available_timestamps=targets,
        )

        if gaps:
            generated = self._generate_predictions(
                model_version,
                gaps,
                dataset_version_id,
                feature_set_version_id,
                feature_config,
                feature_lookback,
                resolved_symbol,
                resolved_interval,
                feature_storage_uri,
                inputs=inputs,
            )
            cached.update(generated)

        return cached

    def _load_cached(
        self,
        model_version: ModelArtifact,
        start: datetime,
        end: datetime,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
    ) -> dict[datetime, PredictionOutput]:
        """Load from PostgreSQL (primary) -> Parquet (fallback).

        Persistent cache lookup requires both lineage IDs. Callers that omit
        either ID use the ephemeral path and skip this method.
        """
        model_version_id = str(model_version.id)
        # Normalize datetimes to ISO strings for DataService boundary
        rows = self.data_service.query_predictions(
            model_version_id=model_version_id,
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            dataset_version_id=dataset_version_id,
            feature_set_version_id=feature_set_version_id,
        )
        if not rows.is_empty():
            return {
                row["timestamp"]: self._row_to_prediction_output(row, model_version)
                for row in rows.iter_rows(named=True)
            }

        return {}

    def _detect_gaps(
        self,
        existing_timestamps: set[datetime],
        symbol: str,
        requested_start: datetime,
        requested_end: datetime,
        interval: str,
        available_timestamps: list[datetime] | None = None,
    ) -> list[tuple[datetime, datetime]]:
        """Range-aware gap detection. Returns contiguous missing date ranges.

        Detects which specific sub-ranges are missing and only generates
        predictions for those gaps, avoiding redundant computation. Resolution
        supplies actual input timestamps; standalone grid queries retain the
        DataService interval-candidate behavior.
        """
        expected = (
            available_timestamps
            if available_timestamps is not None
            else self.data_service.generate_bar_timestamps(symbol, interval, requested_start, requested_end)
        )
        missing = sorted(set(expected) - existing_timestamps)
        if not missing:
            return []

        # Coalesce contiguous missing timestamps into gap ranges.
        # Adjacent timestamps within 1.5x interval are coalesced to handle
        # W1/MN1 approximate intervals and market-holiday gaps.
        interval_sec = self._interval_seconds(interval)
        gaps: list[tuple[datetime, datetime]] = []
        gap_start = missing[0]
        prev = missing[0]
        for ts in missing[1:]:
            if (ts - prev).total_seconds() > interval_sec * 1.5:
                gaps.append((gap_start, prev))
                gap_start = ts
            prev = ts
        gaps.append((gap_start, prev))
        return gaps

    def _generate_predictions(
        self,
        model_version: ModelArtifact,
        gaps: list[tuple[datetime, datetime]],
        dataset_version_id: str | None,
        feature_set_version_id: str | None,
        feature_config: dict[str, Any] | None,
        feature_lookback: int,
        symbol: str | None = None,
        interval: str | None = None,
        feature_storage_uri: str | None = None,
        *,
        inputs: pl.DataFrame | None = None,
    ) -> dict[datetime, PredictionOutput]:
        """Generate predictions for gap ranges only.

        Advisory lock PER GAP (SHA-256 of model:gap_start:gap_end -> bigint).

        Two feature resolution paths:
        - Path 1 (materialized): dataset_version_id AND feature_set_version_id provided
              → materialize_range() with window_size - 1 pre-gap feature rows (promotion-grade)
        - Path 2 (on-the-fly): either lineage ID is absent → use the
              caller-supplied ResolvedBindings feature_config and feature_lookback
              → query OHLCV with total warmup → compute_features_for_range()
        """
        if dataset_version_id and feature_set_version_id:
            feature_storage_uri = _lineage_feature_uri(feature_set_version_id, feature_storage_uri)
        model_version_id = str(model_version.id)
        model_config = (
            model_version.config_json
            if isinstance(model_version.config_json, dict)
            else model_version.config_json.__dict__
        )
        window_size = max(int(model_config.get("window_size", 1)), 1)
        feature_warmup_bars = max(feature_lookback, 0)
        window_warmup_bars = max(window_size - 1, 0)
        raw_warmup_bars = feature_warmup_bars + window_warmup_bars

        # interval is resolved by resolve_predictions before calling this method
        assert interval is not None, "interval must be resolved before _generate_predictions"
        assert symbol is not None, "symbol must be resolved before _generate_predictions"
        resolved_interval = interval

        runtime = None
        result: dict[datetime, PredictionOutput] = {}
        for gap_start, gap_end in gaps:
            lock_key = hashlib.sha256(
                f"{model_version_id}:{gap_start}:{gap_end}".encode(),
            ).hexdigest()[:16]
            lock_id = int(lock_key, 16) % (2**63)
            has_lineage = bool(dataset_version_id and feature_set_version_id)
            with self.data_service.prediction_cache_lock(lock_id):
                existing = (
                    self._load_cached(model_version, gap_start, gap_end, dataset_version_id, feature_set_version_id)
                    if has_lineage
                    else {}
                )
                existing = {ts: pred for ts, pred in existing.items() if gap_start <= ts <= gap_end}
                result.update(existing)

                if has_lineage:
                    features = (
                        inputs
                        if inputs is not None
                        else self.data_service.feature_store.materialize_range(
                            feature_set_version_id=feature_set_version_id,  # type: ignore[arg-type]
                            storage_uri=feature_storage_uri,  # type: ignore[arg-type]
                            dataset_version_id=dataset_version_id,
                            start=gap_start.isoformat(),
                            end=gap_end.isoformat(),
                            preceding_rows=window_warmup_bars,
                        )
                    )
                    features = self._gap_context(self._ordered_inputs(features), gap_start, gap_end, window_warmup_bars)
                    available = features["timestamp"].to_list() if not features.is_empty() else []
                    remaining = {ts for ts in available if gap_start <= ts <= gap_end} - existing.keys()
                    eligible = set(available[window_warmup_bars:]) & remaining
                else:
                    if feature_config is None:
                        raise MissingFeatureConfigError(
                            "On-the-fly prediction requires ResolvedBindings.feature_config.",
                        )
                    raw = (
                        inputs
                        if inputs is not None
                        else self._raw_context(
                            symbol,
                            resolved_interval,
                            gap_start,
                            gap_end,
                            raw_warmup_bars,
                        )
                    )
                    raw = self._gap_context(self._ordered_inputs(raw), gap_start, gap_end, raw_warmup_bars)
                    available = raw["timestamp"].to_list() if not raw.is_empty() else []
                    remaining = {ts for ts in available if gap_start <= ts <= gap_end} - existing.keys()
                    eligible = set(available[raw_warmup_bars:]) & remaining
                    features = (
                        self.data_service.feature_store.compute_features_for_range(
                            ohlcv_with_warmup=raw,
                            feature_lookback=feature_warmup_bars,
                            config=feature_config,
                        )
                        if eligible
                        else pl.DataFrame()
                    )
                    features = self._ordered_inputs(features)

                insufficient = (set(available) & remaining) - eligible
                if insufficient:
                    log.warning(
                        "prediction_cache.insufficient_history",
                        model_version_id=model_version_id,
                        timestamps=[ts.isoformat() for ts in sorted(insufficient)],
                        required_preceding_rows=raw_warmup_bars if not has_lineage else window_warmup_bars,
                    )
                if not eligible:
                    continue

                samples, timestamps = self.input_shaper.shape_batch(features, model_config)
                if len(timestamps) != len(set(timestamps)) or len(samples) != len(timestamps):
                    raise ValueError("Prediction cache malformed shaping output")
                indices = [i for i, ts in enumerate(timestamps) if ts in eligible]
                targets = [timestamps[i] for i in indices]
                if set(targets) != eligible:
                    raise ValueError("Prediction cache missing eligible prediction inputs")
                if runtime is None:
                    runtime = create_model_runtime(model_version.framework)
                    runtime.load(model_version)
                raw_predictions = runtime.predict_batch(samples[indices])
                if len(raw_predictions) != len(targets):
                    raise ValueError("Prediction cache missing eligible prediction outputs")
                predictions = [
                    self._stamp_prediction(pred, ts, model_version)
                    for pred, ts in zip(raw_predictions, targets, strict=True)
                ]
                completed = existing.keys() | {p.timestamp for p in predictions}
                if not eligible <= completed:
                    raise ValueError("Prediction cache incomplete eligible targets")
                if has_lineage:
                    self._write_persistent_cache(
                        model_version_id,
                        dataset_version_id,  # type: ignore[arg-type]
                        feature_set_version_id,  # type: ignore[arg-type]
                        predictions,
                    )
                result.update({p.timestamp: p for p in predictions})
        return result

    def _raw_context(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        preceding_rows: int,
    ) -> pl.DataFrame:
        """Expand a bounded lookback only until actual predecessor rows suffice."""
        floor = datetime.min.replace(tzinfo=UTC)
        maximum = start - floor
        lookback = min(
            maximum,
            timedelta(
                seconds=min(
                    maximum.total_seconds(),
                    self._interval_seconds(interval) * preceding_rows,
                )
            ),
        )
        for _ in range(64):
            window_start = start - lookback
            frame = self._ordered_inputs(
                self.data_service.query_ohlcv(
                    symbol=symbol,
                    interval=interval,
                    start_date=window_start.isoformat(),
                    end_date=end.isoformat(),
                )
            )
            if frame.is_empty():
                return frame
            prior_count = frame.filter(pl.col("timestamp") < start).height
            if prior_count >= preceding_rows or window_start == floor:
                return self._gap_context(frame, start, end, preceding_rows)
            lookback = min(maximum, lookback + lookback)
        raise ValueError("Prediction cache history acquisition exceeded lookback limit")

    @staticmethod
    def _gap_context(frame: pl.DataFrame, start: datetime, end: datetime, preceding_rows: int) -> pl.DataFrame:
        """Select each gap's own predecessor rows without discarding off-grid bars."""
        if frame.is_empty():
            return frame
        prior = frame.filter(pl.col("timestamp") < start).tail(preceding_rows)
        requested = frame.filter((pl.col("timestamp") >= start) & (pl.col("timestamp") <= end))
        return pl.concat([prior, requested])

    @staticmethod
    def _ordered_inputs(frame: pl.DataFrame) -> pl.DataFrame:
        """Reject ambiguous rows before shaping chronological windows."""
        if frame.is_empty():
            return frame
        if "timestamp" not in frame.columns or frame["timestamp"].null_count():
            raise ValueError("Prediction cache inputs require non-null timestamps")
        if frame["timestamp"].n_unique() != frame.height:
            raise ValueError("Prediction cache inputs require unique timestamps")
        return frame.sort("timestamp")

    def _write_persistent_cache(
        self,
        model_version_id: str,
        dataset_version_id: str,
        feature_set_version_id: str,
        predictions: list[PredictionOutput],
    ) -> None:
        """Write predictions to both PostgreSQL and Parquet."""
        frame = self._predictions_to_frame(
            model_version_id,
            dataset_version_id,
            feature_set_version_id,
            predictions,
        )
        self.data_service.write_predictions_sync(
            frame,
            model_version_id,
            dataset_version_id,
            feature_set_version_id,
        )

    def _predictions_to_frame(
        self,
        model_version_id: str,
        dataset_version_id: str,
        feature_set_version_id: str,
        predictions: list[PredictionOutput],
    ) -> pl.DataFrame:
        """Convert a list of PredictionOutput to a Polars DataFrame for persistence."""
        rows: list[dict[str, Any]] = []
        for p in predictions:
            output: dict[str, Any]
            if p.output_type == "classification":
                output = {
                    "predicted_class": p.predicted_class,
                    "probabilities": {str(k): v for k, v in (p.probabilities or {}).items()},
                }
            elif p.output_type == "regression":
                output = {"predicted_value": p.predicted_value}
            elif p.output_type == "multi_output":
                output = {"predicted_values": p.predicted_values}
            else:
                output = {}

            rows.append(
                {
                    "model_version_id": model_version_id,
                    "dataset_version_id": dataset_version_id,
                    "feature_set_version_id": feature_set_version_id,
                    "timestamp": p.timestamp,
                    "output_type": p.output_type,
                    "output": json.dumps(output),
                    "confidence": p.confidence,
                }
            )

        return pl.DataFrame(rows)

    def _row_to_prediction_output(
        self,
        row: dict[str, Any],
        model_version: ModelArtifact,
    ) -> PredictionOutput:
        """Deserialize predictions table row (output_type + JSONB) into PredictionOutput."""
        output_type = row["output_type"]
        output = row["output"]
        if isinstance(output, str):
            output = json.loads(output)

        model_config = (
            model_version.config_json
            if isinstance(model_version.config_json, dict)
            else model_version.config_json.__dict__
        )

        if output_type == "classification":
            # Normalize integer keys from JSON string keys
            probabilities = {int(class_id): probability for class_id, probability in output["probabilities"].items()}
            class_mapping = model_config.get("class_mapping")
            raw_output: dict[str, Any] = dict(output)
            raw_output["probabilities"] = probabilities
            raw_output.setdefault("model_version_id", str(model_version.id))
            metadata: dict[str, Any] | None = {"class_mapping": class_mapping} if class_mapping is not None else None
            return PredictionOutput(
                output_type="classification",
                predicted_class=output["predicted_class"],
                probabilities=probabilities,
                confidence=row.get("confidence", 1.0),
                raw_output=raw_output,
                model_version=model_version.version_tag,
                timestamp=row["timestamp"],
                metadata=metadata,
            )
        elif output_type == "regression":
            raw_output_reg: dict[str, Any] = dict(output)
            raw_output_reg.setdefault("model_version_id", str(model_version.id))
            return PredictionOutput(
                output_type="regression",
                predicted_value=output["predicted_value"],
                confidence=row.get("confidence", 1.0),
                raw_output=raw_output_reg,
                model_version=model_version.version_tag,
                timestamp=row["timestamp"],
            )
        elif output_type == "multi_output":
            raw_output_multi: dict[str, Any] = dict(output)
            raw_output_multi.setdefault("model_version_id", str(model_version.id))
            return PredictionOutput(
                output_type="multi_output",
                predicted_values=output["predicted_values"],
                confidence=row.get("confidence", 1.0),
                raw_output=raw_output_multi,
                model_version=model_version.version_tag,
                timestamp=row["timestamp"],
            )
        else:
            raise ValueError(
                f"Unknown output_type in predictions row: {output_type}",
            )

    def _stamp_prediction(
        self,
        prediction: PredictionOutput,
        timestamp: datetime,
        model_version: ModelArtifact,
    ) -> PredictionOutput:
        """Return a copy keyed to the requested bar timestamp and model lineage."""
        return prediction.with_execution_lineage(
            model_version.id,
            model_version=model_version.version_tag,
            timestamp=timestamp,
        )

    @staticmethod
    def _interval_seconds(interval: str) -> int:
        """Convert interval string to seconds for coalescing and raw lookback.

        Mirrors the DataService/QueryEngine interval set. Prediction resolution
        discovers targets from actual input rows, independent of the interval grid.
        """
        if interval not in _INTERVAL_SECONDS:
            raise ValueError(f"Unknown interval: {interval!r}. Supported intervals: {sorted(_INTERVAL_SECONDS)}")
        return _INTERVAL_SECONDS[interval]
