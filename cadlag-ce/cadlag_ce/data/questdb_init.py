# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""QuestDB table creation run at platform startup."""

from __future__ import annotations

from typing import Any

import psycopg2
import structlog

log = structlog.get_logger("data")

_INTERVALS_MONTHLY = ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1"]
_INTERVAL_ANNUAL = "MN1"
SUPPORTED_INTERVALS = frozenset([*_INTERVALS_MONTHLY, _INTERVAL_ANNUAL])

_OHLCV_DDL_TEMPLATE = """
CREATE TABLE IF NOT EXISTS ohlcv_{interval} (
    symbol      SYMBOL CAPACITY 256 CACHE,
    provider    SYMBOL CAPACITY 64 CACHE,
    data_type   SYMBOL CAPACITY 64 CACHE,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    volume      DOUBLE,
    removed     BOOLEAN,
    timestamp   TIMESTAMP
) TIMESTAMP(timestamp) {partition_clause} WAL
  DEDUP UPSERT KEYS(symbol, timestamp);
"""

_EQUITY_CURVE_DDL = """
CREATE TABLE IF NOT EXISTS equity_curve (
    session_id  SYMBOL CAPACITY 1024 CACHE,
    equity      DOUBLE,
    timestamp   TIMESTAMP
) TIMESTAMP(timestamp) PARTITION BY MONTH;
"""


_PG_CONNECT_TIMEOUT_S = 5

_DEDUP_STATE_QUERY = "SELECT table_name, dedup FROM tables() WHERE table_name LIKE 'ohlcv_%'"


def _warn_tables_without_dedup(cur: Any) -> None:
    """Warn for each existing OHLCV table that has no dedup key.

    Stored data is neither repaired nor rewritten. A table created without dedup (for example
    auto-created by ILP before this DDL ran) is not guarded against concurrent duplicate writes until it
    is rebuilt.
    """

    try:
        cur.execute(_DEDUP_STATE_QUERY)
        rows = cur.fetchall()
    except psycopg2.Error as exc:
        log.warning("questdb.dedup_check_failed", error=str(exc))
        return
    for table_name, dedup in rows:
        if str(table_name).startswith("ohlcv_") and not dedup:
            log.warning(
                "questdb.table_without_dedup",
                table=table_name,
                action=(
                    "The table has no guard against concurrent writes of one timestamp; a re-ingest is still "
                    "written once, as the writer skips stored timestamps. Rebuild the table "
                    "(export, DROP TABLE, restart so startup recreates it with DEDUP UPSERT KEYS, re-ingest)."
                ),
            )


def init_questdb_tables(config: dict[str, Any]) -> None:
    """Create QuestDB tables at platform startup.

    Creates all 9 OHLCV interval tables plus the equity_curve table. Each OHLCV table is a WAL table with a
    ``removed`` flag column.
    Idempotent — uses CREATE TABLE IF NOT EXISTS. An existing OHLCV table without a
    dedup key is reported by a warning and left unchanged. An existing table is not checked for the
    ``removed`` column: a table created without it must be dropped so that startup recreates it.

    Called from FastAPI lifespan startup.
    """
    host = config.get("host", "localhost")
    pg_port = config.get("pg_port", 8812)
    conn = psycopg2.connect(
        host=host,
        port=pg_port,
        dbname="qdb",
        user=config.get("pg_user", "admin"),
        password=config.get("pg_password", "quest"),
        connect_timeout=_PG_CONNECT_TIMEOUT_S,
    )
    try:
        cur = conn.cursor()

        for interval in _INTERVALS_MONTHLY:
            ddl = _OHLCV_DDL_TEMPLATE.format(interval=interval, partition_clause="PARTITION BY MONTH")
            cur.execute(ddl)
            log.info("questdb.table_created", table=f"ohlcv_{interval}")

        ddl_mn1 = _OHLCV_DDL_TEMPLATE.format(interval=_INTERVAL_ANNUAL, partition_clause="PARTITION BY YEAR")
        cur.execute(ddl_mn1)
        log.info("questdb.table_created", table=f"ohlcv_{_INTERVAL_ANNUAL}")

        cur.execute(_EQUITY_CURVE_DDL)
        log.info("questdb.table_created", table="equity_curve")

        conn.commit()
        _warn_tables_without_dedup(cur)
    finally:
        conn.close()
