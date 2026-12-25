# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Immutable dataset snapshots for reproducible training and validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from cadlag_ce.data.types import SnapshotResult

if TYPE_CHECKING:
    import polars as pl


class DatasetSnapshotManager:
    """Create immutable dataset snapshots for reproducibility."""

    def __init__(self, parquet_root: str) -> None:
        self.parquet_root = parquet_root

    def create_snapshot(
        self,
        ohlcv: pl.DataFrame,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        dataset_id: str,
        version_tag: str,
    ) -> SnapshotResult:
        """Freeze current OHLCV data into an immutable Parquet snapshot.

        Aggregates per-row provenance (provider, data_type) into version-level
        provenance (sorted distinct source_providers, single dataset_type).
        Raises if the input slice mixes data_types.
        """

        if len(ohlcv) == 0:
            raise ValueError(
                f"cannot freeze an empty range: no {symbol} {interval} bars from {start_date} to {end_date}"
            )

        required = {"provider", "data_type"}
        missing = required - set(ohlcv.columns)
        if missing:
            raise ValueError(f"create_snapshot: input DataFrame missing provenance columns {sorted(missing)}")

        distinct_types = ohlcv.select("data_type").unique().to_series().to_list()
        if len(distinct_types) != 1:
            raise ValueError(
                f"create_snapshot: single-type invariant violated — slice contains data_types={distinct_types}"
            )
        dataset_type = distinct_types[0]

        source_providers = sorted({str(p) for p in ohlcv.select("provider").unique().to_series().to_list()})

        path = Path(self.parquet_root) / "snapshots" / dataset_id / version_tag
        path.mkdir(parents=True, exist_ok=True)
        filepath = path / "data.parquet"
        ohlcv.write_parquet(filepath)

        content_hash = hashlib.sha256(filepath.read_bytes()).hexdigest()

        return SnapshotResult(
            storage_uri=str(path),
            content_hash=content_hash,
            row_count=len(ohlcv),
            dataset_type=dataset_type,
            source_providers=source_providers,
        )
