# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Thin MT5 ingest command backed by the Cadlag SDK client."""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

from cadlag_sdk.client import CadlagClient

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_ingest_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Build the request body for the platform data ingest endpoint."""
    dataset_name = args.dataset_name or f"starter-{args.symbol.lower()}-{args.interval.lower()}"
    payload: dict[str, Any] = {
        "source": args.source,
        "source_id": args.source_id,
        "symbol": args.symbol,
        "interval": args.interval,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "dataset_name": dataset_name,
    }
    if args.dataset_id:
        payload["dataset_id"] = args.dataset_id
    if args.file_path:
        payload["file_path"] = args.file_path
    return payload


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest OHLCV data from an MT5 broker registration.")
    parser.add_argument("--base-url", default="http://localhost:8000", help="Cadlag API base URL.")
    parser.add_argument("--source", default="broker", choices=["broker", "csv", "parquet", "api"])
    parser.add_argument("--source-id", default="mt5", help="Broker registration key or source routing handle.")
    parser.add_argument("--symbol", required=True, help="Trading symbol to ingest.")
    parser.add_argument("--interval", required=True, help="Bar interval such as H1 or D1.")
    parser.add_argument("--start-date", required=True, help="Inclusive start date, ISO format.")
    parser.add_argument("--end-date", required=True, help="Inclusive end date, ISO format.")
    parser.add_argument("--dataset-id", default=None, help="Existing dataset family ID.")
    parser.add_argument("--dataset-name", default=None, help="Dataset family name to resolve or create.")
    parser.add_argument("--file-path", default=None, help="CSV or Parquet path when using file-backed sources.")
    parser.add_argument("--verify-readback", action="store_true", help="Query OHLCV rows after ingest.")
    parser.add_argument("--readback-source", default="auto", help="Readback source selector for the SDK data query.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Starter MT5 ingest command."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    payload = build_ingest_payload(args)

    with CadlagClient(base_url=args.base_url) as client:
        ingest_result = client.data.ingest(**payload)
        print(json.dumps({"ingest": _jsonable(ingest_result)}, indent=2, sort_keys=True, default=str))
        if args.verify_readback:
            bars = client.data.query_ohlcv(
                args.symbol,
                args.interval,
                args.start_date,
                args.end_date,
                source=args.readback_source,
            )
            print(json.dumps({"readback_rows": len(bars)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
