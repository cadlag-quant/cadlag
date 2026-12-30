# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""DuckDB catalog of the Parquet data available in the lakehouse."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb

from cadlag_ce.data.ohlcv_manifest import ohlcv_directory, read_listed


class LakehouseCatalog:
    """Catalog of available Parquet data in the lakehouse."""

    def __init__(self, parquet_root: str) -> None:
        self.root = Path(parquet_root)

    def list_symbols(self) -> list[str]:
        """List all available symbols in the OHLCV lakehouse."""
        ohlcv_path = self.root / "ohlcv"
        if not ohlcv_path.exists():
            return []

        return [
            d.name.removeprefix("symbol=") for d in ohlcv_path.iterdir() if d.is_dir() and d.name.startswith("symbol=")
        ]

    def list_intervals(self, symbol: str) -> list[str]:
        """List available intervals for a symbol."""
        path = self.root / "ohlcv" / f"symbol={symbol}"
        if not path.exists():
            return []

        return [
            d.name.removeprefix("interval=") for d in path.iterdir() if d.is_dir() and d.name.startswith("interval=")
        ]

    def get_date_range(self, symbol: str, interval: str) -> tuple[datetime, datetime]:
        """Get min/max timestamps available for a symbol+interval, from the files its manifest lists."""

        def read(paths: list[Path]) -> tuple[datetime, datetime]:
            with duckdb.connect() as conn:
                conn.execute("SET TimeZone = 'UTC'")  # UTC-labelled timestamps whatever zone the process runs in
                result = conn.execute(
                    """
                    SELECT MIN(timestamp) as min_date, MAX(timestamp) as max_date
                    FROM read_parquet(?)
                    """,
                    [[str(path) for path in paths]],
                ).fetchone()
            if result is None or result[0] is None or result[1] is None:
                return datetime.min, datetime.min
            return result[0], result[1]

        return read_listed(ohlcv_directory(self.root, symbol, interval), read, (datetime.min, datetime.min))

    def get_row_count(self, symbol: str, interval: str) -> int:
        """Get the row count for a symbol+interval: each timestamp of the manifest's listed files once."""

        def read(paths: list[Path]) -> int:
            with duckdb.connect() as conn:
                result = conn.execute(
                    "SELECT COUNT(DISTINCT timestamp) FROM read_parquet(?)", [[str(path) for path in paths]]
                ).fetchone()
            return int(result[0]) if result else 0

        return read_listed(ohlcv_directory(self.root, symbol, interval), read, 0)
