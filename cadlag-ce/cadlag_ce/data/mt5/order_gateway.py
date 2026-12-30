# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""MT5 OrderGateway: write-side broker gateway implementation for MetaTrader 5."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.broker_types import BrokerOrderCheckResult, BrokerOrderResult
from cadlag_ce.core.exceptions import BrokerError
from cadlag_ce.core.order_comment import matches_client_order_id
from cadlag_ce.data.mt5.connection import MT5BrokerConnection, RequestPriority
from cadlag_ce.data.mt5.translator import MT5Translator, MT5VolumeRefusedError, MT5VolumeSpec

if TYPE_CHECKING:
    from cadlag_ce.core.broker_types import (
        BrokerAccountInfo,
        BrokerDeal,
        BrokerOrder,
        BrokerOrderRequest,
        BrokerPosition,
    )

# MT5's own code for a volume it will not accept (TRADE_RETCODE_INVALID_VOLUME).
_RETCODE_INVALID_VOLUME = 10014


# An order_send answer with one of these codes does not say whether the order exists: a processing error, a request
# cancelled by timeout, and no connection to the trade server.
_OUTCOME_UNKNOWN_RETCODES = frozenset({10011, 10012, 10031})

# A broker's clock runs under a day from UTC, and no deal or order lies a day ahead of now.
_HISTORY_QUERY_AHEAD = timedelta(days=1)


class MT5OrderGateway:
    """OrderGateway implementation for the MT5 broker via the mt5-bridge sidecar.

    Implements the OrderGateway Protocol. All order-side operations
    run at HIGH or MEDIUM priority through the shared MT5BrokerConnection.

    Quantities are in units everywhere outside this class. MT5 counts volume in lots, so each symbol's contract
    size, minimum volume and volume step are read once per connection and used to convert in both directions.
    """

    CAPABILITY_KEY: str = "order_gateway"

    def __init__(self, connection: MT5BrokerConnection, server_timezone: str = "UTC") -> None:
        self._conn = connection
        self._shutdown_resource = connection
        self._translator = MT5Translator(server_timezone)
        self._specs: dict[str, MT5VolumeSpec] = {}

    async def connect(self) -> None:
        """Establish connection to the MT5 bridge (shared with DataGateway)."""
        await self._conn.connect()

    async def disconnect(self) -> None:
        """Disconnect from the MT5 bridge."""
        self._specs.clear()
        await self._conn.disconnect()

    async def _spec_for(self, symbol: str) -> MT5VolumeSpec:
        """Return the volume spec of a symbol, reading it from the bridge on first use."""
        spec = self._specs.get(symbol)
        if spec is None:
            # High priority, so the read never waits behind a bar fetch while an order is pending.
            raw = await self._conn.request("symbol_info", priority=RequestPriority.HIGH, symbol=symbol)
            spec = MT5VolumeSpec.from_symbol_info(raw, symbol)
            self._specs[symbol] = spec
        return spec

    async def _spec_if_needed(self, raw: dict[str, Any], *volume_keys: str) -> MT5VolumeSpec | None:
        """Return the spec of the symbol of a raw record, or ``None`` when none of its volumes is set."""
        if not any(float(raw.get(key) or 0.0) for key in volume_keys):
            return None
        return await self._spec_for(str(raw.get("symbol", "")))

    async def submit_order(self, request: BrokerOrderRequest) -> BrokerOrderResult:
        """Submit an order to MT5 via order_send, as lots rounded down to the symbol's volume step.

        A quantity below the symbol's minimum volume is returned as a ``rejected`` result and nothing is sent.
        An answer that leaves open whether the order exists raises ``BrokerError``, whatever tickets it holds.
        """
        spec = await self._spec_for(request.symbol)
        try:
            mt5_request = MT5Translator.build_order_request(request, spec)
        except MT5VolumeRefusedError as exc:
            return BrokerOrderResult(
                client_order_id=request.client_order_id,
                broker_order_id="",
                status="rejected",
                filled_quantity=0.0,
                filled_price=0.0,
                broker_comment=str(exc),
            )
        raw = await self._conn.request("order_send", priority=RequestPriority.HIGH, request=mt5_request)
        retcode = int(raw.get("retcode", -1))
        if retcode in _OUTCOME_UNKNOWN_RETCODES:
            raise BrokerError(
                f"MT5 return code {retcode} ({raw.get('comment', '')}) leaves open whether the order was accepted"
            )
        result = MT5Translator.translate_order_result(raw, request, spec)
        return replace(result, accepted_quantity=spec.to_units(float(mt5_request["volume"])))

    async def check_order(self, request: BrokerOrderRequest) -> BrokerOrderCheckResult:
        """Run a pre-trade margin check via MT5 order_check.

        A quantity below the symbol's minimum volume gets MT5's invalid-volume code and nothing is sent.
        """
        spec = await self._spec_for(request.symbol)
        try:
            mt5_request = MT5Translator.build_order_request(request, spec)
        except MT5VolumeRefusedError as exc:
            return BrokerOrderCheckResult(
                retcode=_RETCODE_INVALID_VOLUME,
                margin_required=0.0,
                margin_free=0.0,
                balance_after=0.0,
                comment=str(exc),
            )
        raw = await self._conn.request("order_check", priority=RequestPriority.HIGH, request=mt5_request)
        return MT5Translator.translate_order_check_result(raw)

    async def cancel_order(self, broker_order_id: str) -> bool:
        """Cancel a pending order by broker order ID."""
        # MT5 cancel is an order_send with TRADE_ACTION_REMOVE (8)
        raw = await self._conn.request(
            "order_send",
            priority=RequestPriority.HIGH,
            request={"action": 8, "order": int(broker_order_id)},
        )
        retcode = int(raw.get("retcode", -1))
        return retcode == 10009

    async def get_open_orders(self) -> list[BrokerOrder]:
        """Get all currently open/pending orders from MT5, with quantities in units."""
        raws = await self._conn.request("orders_get", priority=RequestPriority.HIGH)
        return [
            self._translator.translate_order(raw, await self._spec_if_needed(raw, "volume_initial", "volume_current"))
            for raw in raws
        ]

    async def resolve_order(self, client_order_id: str, since: datetime) -> BrokerOrder | None:
        """Look up one order by its comment token in the open orders, then in the order history from ``since``.

        An order that closes between the two reads is in both and counts once, as the history has it, whatever
        comment the broker left there. Only the matching record is translated, so an unrelated order whose symbol
        cannot be read fails nothing. A matching record with no usable ticket raises ``BrokerError``.
        """
        open_orders = await self._conn.request("orders_get", priority=RequestPriority.HIGH)
        history = await self._conn.request(
            "history_orders_get",
            priority=RequestPriority.HIGH,
            start=self._translator.query_bound(since),
            end=self._translator.query_bound(datetime.now(UTC)) + _HISTORY_QUERY_AHEAD,
        )
        identities = {
            MT5Translator.order_ticket(raw): MT5Translator.order_identity(raw)
            for raw in (*open_orders, *history)
            if matches_client_order_id(MT5Translator.order_identity(raw), client_order_id)
        }
        if not identities:
            return None
        if "" in identities:
            raise BrokerError(
                f"MT5 holds an order under client order id {client_order_id!r} with no usable order ticket"
            )
        if len(identities) > 1:
            tickets = ", ".join(sorted(identities))
            raise BrokerError(
                f"MT5 holds {len(identities)} orders under client order id {client_order_id!r}: {tickets}"
            )
        [(ticket, identity)] = identities.items()
        raw = next(raw for raw in (*history, *open_orders) if MT5Translator.order_ticket(raw) == ticket)
        order = self._translator.translate_order(
            raw, await self._spec_if_needed(raw, "volume_initial", "volume_current")
        )
        return replace(order, client_order_id=identity)

    async def get_positions(self) -> list[BrokerPosition]:
        """Get all open positions from MT5, with quantities in units."""
        raws = await self._conn.request("positions_get", priority=RequestPriority.HIGH)
        return [MT5Translator.translate_position(raw, await self._spec_if_needed(raw, "volume")) for raw in raws]

    async def get_deals(
        self, from_date: datetime | None = None, broker_order_ids: set[str] | None = None
    ) -> list[BrokerDeal]:
        """Get executed deals in units, optionally filtered by start date and broker order IDs.

        The bounds are sent on the broker's clock, which MT5 reads them on, and the query ends a day after the
        current time there: a deal stamped later than the clock is believed to run is still returned.
        """

        now = datetime.now(UTC)
        start = from_date or datetime(now.year, 1, 1, tzinfo=UTC)
        raws = await self._conn.request(
            "history_deals_get",
            priority=RequestPriority.HIGH,
            start=self._translator.query_bound(start),
            end=self._translator.query_bound(now) + _HISTORY_QUERY_AHEAD,
        )
        return [
            self._translator.translate_deal(raw, await self._spec_if_needed(raw, "volume"))
            for raw in raws
            if broker_order_ids is None or str(raw.get("order", "")) in broker_order_ids
        ]

    async def get_account(self) -> BrokerAccountInfo:
        """Get current account summary from MT5."""
        raw = await self._conn.request("account_info", priority=RequestPriority.MEDIUM)
        return MT5Translator.translate_account(raw)
