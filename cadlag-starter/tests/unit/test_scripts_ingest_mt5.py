# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter MT5 ingest command."""

from __future__ import annotations

import argparse
from typing import Any

from cadlag_starter.scripts import ingest_mt5


def test_cli_builds_data_ingest_payload() -> None:
    args = argparse.Namespace(
        source="broker",
        source_id="mt5_demo",
        symbol="EURUSD",
        interval="H1",
        start_date="2026-01-01",
        end_date="2026-01-02",
        dataset_id=None,
        dataset_name=None,
        file_path=None,
    )

    payload = ingest_mt5.build_ingest_payload(args)

    assert payload == {
        "source": "broker",
        "source_id": "mt5_demo",
        "symbol": "EURUSD",
        "interval": "H1",
        "start_date": "2026-01-01",
        "end_date": "2026-01-02",
        "dataset_name": "starter-eurusd-h1",
    }


class _FakeDataClient:
    def __init__(self) -> None:
        self.ingest_payload: dict[str, Any] | None = None
        self.query_args: tuple[Any, ...] | None = None
        self.query_kwargs: dict[str, Any] | None = None

    def ingest(self, **payload: Any) -> dict[str, Any]:
        self.ingest_payload = payload
        return {"rows_written": 3, "dataset_name": payload["dataset_name"]}

    def query_ohlcv(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.query_args = args
        self.query_kwargs = kwargs
        return [{"close": 1.0}, {"close": 1.1}]


class _FakeClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url
        self.data = _FakeDataClient()

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def test_cli_invokes_sdk_data_client(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    fake_client = _FakeClient(base_url="http://testserver")
    monkeypatch.setattr(ingest_mt5, "CadlagClient", lambda base_url: fake_client)

    result = ingest_mt5.main(
        [
            "--base-url",
            "http://testserver",
            "--symbol",
            "EURUSD",
            "--interval",
            "H1",
            "--start-date",
            "2026-01-01",
            "--end-date",
            "2026-01-02",
            "--dataset-name",
            "starter-demo",
        ]
    )

    assert result == 0
    assert fake_client.data.ingest_payload is not None
    assert fake_client.data.ingest_payload["dataset_name"] == "starter-demo"
    assert "rows_written" in capsys.readouterr().out


def test_cli_sends_the_shipped_broker_id_without_source_id_flag(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    fake_client = _FakeClient(base_url="http://testserver")
    monkeypatch.setattr(ingest_mt5, "CadlagClient", lambda base_url: fake_client)

    ingest_mt5.main(
        [
            "--base-url",
            "http://testserver",
            "--symbol",
            "EURUSD",
            "--interval",
            "H1",
            "--start-date",
            "2026-01-01",
            "--end-date",
            "2026-01-02",
        ]
    )

    assert fake_client.data.ingest_payload is not None
    assert fake_client.data.ingest_payload["source_id"] == "mt5"


def test_cli_can_verify_queryable_readback(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    fake_client = _FakeClient(base_url="http://testserver")
    monkeypatch.setattr(ingest_mt5, "CadlagClient", lambda base_url: fake_client)

    result = ingest_mt5.main(
        [
            "--base-url",
            "http://testserver",
            "--symbol",
            "EURUSD",
            "--interval",
            "H1",
            "--start-date",
            "2026-01-01",
            "--end-date",
            "2026-01-02",
            "--verify-readback",
        ]
    )

    assert result == 0
    assert fake_client.data.query_args == ("EURUSD", "H1", "2026-01-01", "2026-01-02")
    assert fake_client.data.query_kwargs == {"source": "auto"}
    assert "readback_rows" in capsys.readouterr().out
