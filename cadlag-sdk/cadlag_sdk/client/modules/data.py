# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.

"""Data route SDK client."""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any, Literal

from cadlag_sdk.client.models.data import (
    CatalogResponse,
    IngestResultResponse,
    MarketDataStatusResponse,
    OHLCVBarResponse,
    PredictionRow,
)
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/data"


def _iso(value: datetime | str | None) -> str | None:
    return value.isoformat() if isinstance(value, datetime) else value


def _ingest_body(**values: Any) -> dict[str, Any]:
    """The request body: every argument that was set, with a datetime bound as an ISO 8601 string."""
    for bound in ("replace_start", "replace_end"):
        values[bound] = _iso(values[bound])
    return _params(**values)


def _read_timeout_kwargs(read_timeout: float | None) -> dict[str, Any]:
    return {} if read_timeout is None else {"read_timeout": read_timeout}


def _warn_ingest(result: IngestResultResponse) -> IngestResultResponse:
    """Raise one ``UserWarning`` for each notice an ingest result carries: conflicts, frozen versions, QuestDB."""
    if result.value_conflicts > 0:
        examples = ", ".join(moment.isoformat() for moment in result.value_conflict_examples)
        warnings.warn(
            f"{result.value_conflicts} offered bar(s) matched a stored timestamp with different values and were "
            f"not stored (for example at {examples}). To overwrite a range with the new values, ingest it with "
            'on_existing="replace".',
            UserWarning,
            stacklevel=3,
        )
    if result.affected_dataset_versions:
        tags = ", ".join(version.version_tag for version in result.affected_dataset_versions)
        warnings.warn(
            f"The replaced range overlaps {len(result.affected_dataset_versions)} frozen dataset version(s): {tags}. "
            "Those versions were not changed; a re-freeze uses the new bars.",
            UserWarning,
            stacklevel=3,
        )
    if result.questdb_pending:
        warnings.warn(
            "The replace succeeded and reads are correct, but QuestDB has not caught up yet. It is resynced at "
            "the next ingest of that symbol and interval, at restart, or by `cadlag maintenance resync-questdb`. "
            'Until then a read forced to source="questdb" may return the range as it was before the replace, in '
            "whole or in part.",
            UserWarning,
            stacklevel=3,
        )
    return result


class DataClient(_SyncModuleClient):
    """Ingest OHLCV data and read bars, the catalog and predictions."""

    def ingest(
        self,
        *,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        start_date: str | None = None,
        end_date: str | None = None,
        dataset_id: str | None = None,
        dataset_name: str | None = None,
        file_path: str | None = None,
        provider: str | None = None,
        on_existing: Literal["keep", "replace"] = "keep",
        replace_start: datetime | str | None = None,
        replace_end: datetime | str | None = None,
        read_timeout: float | None = None,
    ) -> IngestResultResponse:
        """Ingest bars of one symbol and interval, in ``keep`` mode (the default) or ``replace`` mode.

        ``keep`` needs ``start_date`` and ``end_date``, stores only the timestamps not yet stored and
        leaves a stored bar as it is. ``replace`` needs ``replace_start`` and ``replace_end`` (UTC, inclusive
        on the bar open time; a ``datetime`` without an offset is read as UTC), takes no dates, and makes
        the stored range equal the new data. One of ``dataset_id`` or ``dataset_name`` names the dataset.

        A ``UserWarning`` is raised for each notice the result carries: value conflicts of a keep ingest,
        frozen dataset versions that a replace overlaps, and a QuestDB range that has not caught up.

        The ingest may wait for an OHLCV lock for up to ``ohlcv.lock_wait_seconds`` (300 s by default),
        longer than the default read timeout. ``read_timeout`` (seconds) replaces the configured read timeout
        for this call: pass a value above that wait plus the time the ingest takes to get a ``ConflictError``
        (409), which means no stored bar was changed, rather than a timeout. A ``TimeoutError`` leaves the
        outcome unknown, because the request is a POST that is not retried and the server may still run it.
        A keep ingest is safe to repeat. Check a timed-out replace, as the OHLCV replace guide describes,
        before repeating it.
        """
        body = _ingest_body(
            source=source,
            source_id=source_id,
            symbol=symbol,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            file_path=file_path,
            provider=provider,
            on_existing=on_existing,
            replace_start=replace_start,
            replace_end=replace_end,
        )
        result = self._model(
            "POST", f"{_BASE}/ingest", IngestResultResponse, json=body, **_read_timeout_kwargs(read_timeout)
        )
        return _warn_ingest(result)

    def query_ohlcv(
        self, symbol: str, interval: str, start_date: str, end_date: str, source: str = "auto"
    ) -> list[OHLCVBarResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/ohlcv",
            OHLCVBarResponse,
            params={
                "symbol": symbol,
                "interval": interval,
                "start_date": start_date,
                "end_date": end_date,
                "source": source,
            },
        )

    def get_catalog(self) -> CatalogResponse:
        return self._model("GET", f"{_BASE}/catalog", CatalogResponse)

    def query_predictions(
        self,
        model_version_id: str,
        start_date: str,
        end_date: str,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
    ) -> list[PredictionRow]:
        return self._model_list(
            "GET",
            f"{_BASE}/predictions",
            PredictionRow,
            params=_params(
                model_version_id=model_version_id,
                start_date=start_date,
                end_date=end_date,
                dataset_version_id=dataset_version_id,
                feature_set_version_id=feature_set_version_id,
            ),
        )

    def get_market_data_status(self) -> MarketDataStatusResponse:
        return self._model("GET", f"{_BASE}/market-data/status", MarketDataStatusResponse)


class AsyncDataClient(_AsyncModuleClient):
    """Ingest OHLCV data and read bars, the catalog and predictions."""

    async def ingest(
        self,
        *,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        start_date: str | None = None,
        end_date: str | None = None,
        dataset_id: str | None = None,
        dataset_name: str | None = None,
        file_path: str | None = None,
        provider: str | None = None,
        on_existing: Literal["keep", "replace"] = "keep",
        replace_start: datetime | str | None = None,
        replace_end: datetime | str | None = None,
        read_timeout: float | None = None,
    ) -> IngestResultResponse:
        """Ingest bars of one symbol and interval, in ``keep`` mode (the default) or ``replace`` mode.

        The arguments, the warnings, the lock wait and the ``read_timeout`` override are those of
        ``DataClient.ingest()``.
        """
        body = _ingest_body(
            source=source,
            source_id=source_id,
            symbol=symbol,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            file_path=file_path,
            provider=provider,
            on_existing=on_existing,
            replace_start=replace_start,
            replace_end=replace_end,
        )
        result = await self._model(
            "POST", f"{_BASE}/ingest", IngestResultResponse, json=body, **_read_timeout_kwargs(read_timeout)
        )
        return _warn_ingest(result)

    async def query_ohlcv(
        self, symbol: str, interval: str, start_date: str, end_date: str, source: str = "auto"
    ) -> list[OHLCVBarResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/ohlcv",
            OHLCVBarResponse,
            params={
                "symbol": symbol,
                "interval": interval,
                "start_date": start_date,
                "end_date": end_date,
                "source": source,
            },
        )

    async def get_catalog(self) -> CatalogResponse:
        return await self._model("GET", f"{_BASE}/catalog", CatalogResponse)

    async def query_predictions(
        self,
        model_version_id: str,
        start_date: str,
        end_date: str,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
    ) -> list[PredictionRow]:
        return await self._model_list(
            "GET",
            f"{_BASE}/predictions",
            PredictionRow,
            params=_params(
                model_version_id=model_version_id,
                start_date=start_date,
                end_date=end_date,
                dataset_version_id=dataset_version_id,
                feature_set_version_id=feature_set_version_id,
            ),
        )

    async def get_market_data_status(self) -> MarketDataStatusResponse:
        return await self._model("GET", f"{_BASE}/market-data/status", MarketDataStatusResponse)


__all__ = ["AsyncDataClient", "DataClient"]
