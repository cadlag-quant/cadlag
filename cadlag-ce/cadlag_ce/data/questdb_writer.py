# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""QuestDB writer that streams time-series rows over ILP and verifies them by read-back."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
import psycopg2
import structlog
from questdb import Protocol as Protocol
from questdb import Sender as Sender

from cadlag_ce.data.questdb_init import SUPPORTED_INTERVALS

if TYPE_CHECKING:
    from collections.abc import Sequence

    import polars as pl

log = structlog.get_logger("data")

_PG_CONNECT_TIMEOUT_S = 5
_FLAG_BATCH_SIZE = 500
_CONFIRM_FIRST_DELAY_S = 0.05
_CONFIRM_MAX_DELAY_S = 0.5


def _utc_naive(value: datetime) -> datetime:
    """A timestamp as naive UTC, so stored values (naive) and incoming values (tz-aware) compare equal."""
    if value.tzinfo is not None:
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def _is_null(value: Any) -> bool:
    """A missing value: QuestDB stores a ``DOUBLE`` NaN as null, so null and NaN are one class."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _same_value(stored: Any, new: Any) -> bool:
    """Whether a stored value equals a new one, null and NaN counting as equal to each other only."""
    if _is_null(stored) or _is_null(new):
        return _is_null(stored) and _is_null(new)
    return float(stored) == float(new)


class QuestDBWriter:
    """Write time-series data to QuestDB via ILP (Influx Line Protocol).

    QuestDB default ports (configurable via platform.yaml / env vars):
    - 9009: ILP ingestion  (CADLAG_QDB_ILP_PORT)
    - 8812: PG wire protocol (read queries)  (CADLAG_QDB_PG_PORT)
    - 9000: Web console  (CADLAG_QDB_HTTP_PORT)
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.host = config.get("host", "localhost")
        self.ilp_port = config.get("ilp_port", 9009)
        self.pg_port = config.get("pg_port", 8812)
        self.http_port = config.get("http_port", 9000)
        self.pg_user = config.get("pg_user", "admin")
        self.pg_password = config.get("pg_password", "quest")

    async def health_check(self) -> dict[str, Any]:
        """Probe QuestDB readiness via REST /exec. Returns status dict."""
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(
                    f"http://{self.host}:{self.http_port}/exec",
                    params={"query": "SELECT version()", "count": "true"},
                )
                resp.raise_for_status()
                data = resp.json()
                return {
                    "status": "healthy",
                    "server_version": data.get("dataset", [["unknown"]])[0][0],
                }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    def write_ohlcv(self, data: pl.DataFrame, symbol: str, interval: str, *, upsert: bool = False) -> int:
        """Stream OHLCV rows to QuestDB via ILP. SYNCHRONOUS — MUST be called
        via asyncio.to_thread() to avoid blocking the event loop.

        With ``upsert=False`` (the default) rows whose timestamp is already stored, unflagged, for the symbol
        are not sent; ``write_ohlcv_counted`` also reports how many were left out. With ``upsert=True`` every
        row is sent, with no stored-timestamp read and no read-back, and the table's dedup key replaces the
        stored row; ``confirm_replace`` is the read-back of such a write.

        Every row is sent with ``removed = false``. Returns the number of rows offered (keep) or sent (upsert).
        """

        if not upsert:
            return self.write_ohlcv_counted(data, symbol, interval)[0]
        self._require_interval(interval)
        if len(data) == 0:
            return 0
        self._send_rows(data, symbol, interval)
        return len(data)

    @staticmethod
    def _require_interval(interval: str) -> None:
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Unsupported interval '{interval}'. Must be one of: {sorted(SUPPORTED_INTERVALS)}")

    def write_ohlcv_counted(self, data: pl.DataFrame, symbol: str, interval: str) -> tuple[int, int]:
        """Stream OHLCV rows to QuestDB and return ``(rows_offered, rows_dropped)``.

        SYNCHRONOUS — MUST be called via asyncio.to_thread() to avoid blocking the event loop.

        The first row stored for a symbol and timestamp is kept. Before sending, the timestamps already
        stored, unflagged, for the symbol in the written range are read over PG wire; a row whose timestamp is
        stored, or repeats an earlier row of the same batch, is not sent and counts as dropped. A timestamp held
        only by a row flagged as removed is sent, and the write clears the flag. If the stored timestamps cannot
        be read (PG wire down, a missing table, or a table created without the ``removed`` column), the call
        raises ``RuntimeError`` before any row is sent: the table's ``DEDUP UPSERT KEYS`` would replace a stored
        bar with the incoming one.

        Uses time.sleep() for verification retries — safe because the entire
        method runs in a thread via to_thread(). Do NOT call directly from
        async code without wrapping.

        Includes post-flush read-back verification via PG wire (~50ms) to catch
        silent ILP ingestion failures (fire-and-forget protocol, no ACK): a warning is logged when the
        range's unflagged rows grow by fewer rows than were sent.
        """



        self._require_interval(interval)
        import polars as pl

        offered = len(data)
        if offered == 0:
            return 0, 0

        bounds = (str(data["timestamp"].min()), str(data["timestamp"].max()))
        stored = self._stored_timestamps(symbol, interval, bounds)
        seen = set(stored)
        keep: list[bool] = []
        for ts in data["timestamp"].to_list():
            key = _utc_naive(ts)
            keep.append(key not in seen)
            seen.add(key)
        to_send = data.filter(pl.Series(keep, dtype=pl.Boolean))
        dropped = offered - len(to_send)

        if len(to_send) > 0:
            self._send_rows(to_send, symbol, interval)
            self._verify_write(symbol, interval, bounds, len(to_send), len(stored))

        return offered, dropped

    def _send_rows(self, to_send: pl.DataFrame, symbol: str, interval: str) -> None:
        """Send rows over ILP, each with ``removed = false``, and flush."""
        with Sender(Protocol.Tcp, host=self.host, port=self.ilp_port) as sender:
            for row in to_send.iter_rows(named=True):
                sender.row(
                    f"ohlcv_{interval}",
                    symbols={
                        "symbol": symbol,
                        "provider": row["provider"],
                        "data_type": row["data_type"],
                    },
                    columns={
                        "open": row["open"],
                        "high": row["high"],
                        "low": row["low"],
                        "close": row["close"],
                        "volume": row["volume"],
                        "removed": False,
                    },
                    at=row["timestamp"],
                )
            sender.flush()

    def flag_removed(self, symbol: str, interval: str, timestamps: Sequence[datetime]) -> None:
        """Mark the bars at exactly these timestamps as removed. SYNCHRONOUS — call via asyncio.to_thread().

        Runs ``UPDATE ... SET removed = true`` on the symbol's rows at the given timestamps, in batches of
        500 keys. An ``UPDATE`` is not yet visible to a read when it returns; ``confirm_replace`` waits for it.
        Errors propagate.
        """


        self._require_interval(interval)
        keys = [_utc_naive(ts) for ts in timestamps]
        if not keys:
            return
        conn = self._connect()
        try:
            conn.autocommit = True
            cur = conn.cursor()
            for start in range(0, len(keys), _FLAG_BATCH_SIZE):
                batch = keys[start : start + _FLAG_BATCH_SIZE]
                placeholders = ", ".join(["%s"] * len(batch))
                cur.execute(
                    f"UPDATE ohlcv_{interval} SET removed = true WHERE symbol = %s AND timestamp IN ({placeholders})",
                    (symbol, *batch),
                )
        finally:
            conn.close()

    def confirm_replace(
        self,
        symbol: str,
        interval: str,
        removed_timestamps: Sequence[datetime],
        new_rows: pl.DataFrame,
        wait_seconds: float,
    ) -> bool:
        """Wait until reads of the range show a replace: no removed key and every new row. SYNCHRONOUS.

        Polls the symbol's unflagged rows between the lowest and highest key of ``removed_timestamps`` and
        ``new_rows`` until none of the removed keys is present and every new row is present with equal
        ``open``, ``high``, ``low``, ``close``, ``volume`` and ``provider``. Other rows of the range are not
        checked. A null and a NaN compare equal, as QuestDB stores a NaN as null; timestamps compare as UTC.
        Returns ``True`` as soon as the check passes, or ``False`` once ``wait_seconds`` have passed; it checks
        at least once. A failed read is logged and polled again; it never raises.
        """

        self._require_interval(interval)
        removed_keys = {_utc_naive(ts) for ts in removed_timestamps}
        new_by_key = {_utc_naive(row["timestamp"]): row for row in new_rows.iter_rows(named=True)}
        keys = removed_keys | set(new_by_key)
        if not keys:
            return True
        lower, upper = min(keys), max(keys)
        deadline = time.monotonic() + wait_seconds
        delay = _CONFIRM_FIRST_DELAY_S
        while True:
            try:
                stored = self._read_unflagged_rows(symbol, interval, lower, upper)
                if self._replace_is_visible(stored, removed_keys, new_by_key):
                    return True
            except Exception as exc:
                log.warning(
                    "questdb.confirm_read_failed",
                    symbol=symbol,
                    interval=interval,
                    error=str(exc),
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, _CONFIRM_MAX_DELAY_S)

    def _read_unflagged_rows(
        self, symbol: str, interval: str, lower: datetime, upper: datetime
    ) -> dict[datetime, tuple[Any, ...]]:
        """The symbol's unflagged rows between two naive-UTC keys, by timestamp, on a fresh connection."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"SELECT timestamp, open, high, low, close, volume, provider FROM ohlcv_{interval} "
                "WHERE symbol = %s AND removed = false AND timestamp BETWEEN %s AND %s",
                (symbol, lower, upper),
            )
            return {_utc_naive(row[0]): tuple(row[1:]) for row in cur.fetchall()}
        finally:
            conn.close()

    @staticmethod
    def _replace_is_visible(
        stored: dict[datetime, tuple[Any, ...]],
        removed_keys: set[datetime],
        new_by_key: dict[datetime, dict[str, Any]],
    ) -> bool:
        if any(key in stored for key in removed_keys):
            return False
        for key, row in new_by_key.items():
            held = stored.get(key)
            if held is None:
                return False
            values = ("open", "high", "low", "close", "volume")
            if not all(_same_value(held[i], row[name]) for i, name in enumerate(values)):
                return False
            if held[5] != row["provider"]:
                return False
        return True

    def _connect(self) -> Any:
        """Open a PG wire connection that gives up after a few seconds."""
        return psycopg2.connect(
            host=self.host,
            port=self.pg_port,
            dbname="qdb",
            user=self.pg_user,
            password=self.pg_password,
            connect_timeout=_PG_CONNECT_TIMEOUT_S,
        )

    def _stored_timestamps(self, symbol: str, interval: str, bounds: tuple[str, str]) -> list[datetime]:
        """Timestamps stored, unflagged, for the symbol between ``bounds``.

        Raises ``RuntimeError`` when QuestDB cannot be read, a missing table included, so that nothing is sent.
        """

        try:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    f"SELECT timestamp FROM ohlcv_{interval} "
                    "WHERE symbol = %s AND removed = false AND timestamp BETWEEN %s AND %s",
                    (symbol, bounds[0], bounds[1]),
                )
                return [_utc_naive(row[0]) for row in cur.fetchall()]
            finally:
                conn.close()
        except Exception as exc:
            log.error("questdb.stored_timestamps_unavailable", symbol=symbol, interval=interval, error=str(exc))
            raise RuntimeError(
                f"QuestDB stored timestamps for {symbol}/{interval} could not be read ({exc}); nothing was written. "
                f"If the table ohlcv_{interval} does not exist, restart the platform so startup creates it. "
                f"If it was created without the removed column, drop it and restart so startup recreates it."
            ) from exc

    def _count_range(self, symbol: str, interval: str, bounds: tuple[str, str]) -> int:
        """Count the symbol's stored, unflagged rows between ``bounds`` via PG wire."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                f"SELECT count() FROM ohlcv_{interval} "
                "WHERE symbol = %s AND removed = false AND timestamp BETWEEN %s AND %s",
                (symbol, bounds[0], bounds[1]),
            )
            return int(cur.fetchone()[0])
        finally:
            conn.close()

    def _verify_write(
        self,
        symbol: str,
        interval: str,
        bounds: tuple[str, str],
        sent: int,
        baseline: int,
    ) -> None:
        """Post-flush read-back verification via PG wire with retries.

        Stops once the range has grown by ``sent`` rows over ``baseline``, the count stored before the write.
        A smaller growth after the retries logs a mismatch warning.
        """
        base = baseline
        delays = [0.05, 0.10, 0.20, 0.40]
        actual: int | None = None
        for attempt, delay in enumerate(delays):
            time.sleep(delay)
            try:
                actual = self._count_range(symbol, interval, bounds)
                if actual - base >= sent:
                    return
            except Exception as exc:
                log.warning(
                    "questdb.write_verification_failed",
                    attempt=attempt + 1,
                    error=str(exc),
                )
                break

        if actual is not None and actual - base < sent:
            log.warning(
                "questdb.write_verification_mismatch",
                expected=sent,
                actual=actual - base,
                symbol=symbol,
                interval=interval,
            )

    def write_equity_curve(
        self,
        session_id: str,
        equity: float,
        timestamp: datetime | None = None,
    ) -> None:
        """Stream live equity point to QuestDB. SYNCHRONOUS — call via asyncio.to_thread()."""
        with Sender(Protocol.Tcp, host=self.host, port=self.ilp_port) as sender:
            sender.row(
                "equity_curve",
                symbols={"session_id": session_id},
                columns={"equity": equity},
                at=timestamp or datetime.utcnow(),
            )
            sender.flush()
