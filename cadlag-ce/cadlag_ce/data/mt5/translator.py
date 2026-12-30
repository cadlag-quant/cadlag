# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""MT5 response translator: converts MT5 bridge response dicts to canonical domain types."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import structlog

from cadlag_ce.core.broker_types import (
    POSITION_MODEL_NETTING,
    PROFIT_MODEL_LINEAR,
    BrokerAccountInfo,
    BrokerBar,
    BrokerDeal,
    BrokerInstrument,
    BrokerOrder,
    BrokerOrderCheckResult,
    BrokerOrderRequest,
    BrokerOrderResult,
    BrokerPosition,
    BrokerPriceSnapshot,
    BrokerTerminalInfo,
    GatewayHealthStatus,
    InstrumentFilter,
    ServerClock,
)
from cadlag_ce.core.exceptions import BrokerError, BrokerNotSupportedError
from cadlag_ce.core.order_comment import order_comment_token

logger = structlog.get_logger(__name__)

# The number this gateway stamps on every order it sends to MT5 (the request's ``magic``).
MT5_MAGIC_NUMBER = 20260517

# Float noise of a lots-to-units product or quotient, removed before a floor or a comparison.
_RATIO_DECIMALS = 9
_LOT_DECIMALS = 8


class MT5VolumeRefusedError(ValueError):
    """An order quantity that MT5 would not accept as a volume, so nothing is sent."""


# The flags of a symbol's allowed order filling modes (SYMBOL_FILLING_MODE), and the filling modes of a request
# (ORDER_FILLING): fill-or-kill fills the whole volume at once or nothing, immediate-or-cancel fills what it can
# at once and cancels the rest.
_SYMBOL_FILLING_FOK = 1
_SYMBOL_FILLING_IOC = 2
_ORDER_FILLING_FOK = 0
_ORDER_FILLING_IOC = 1


@dataclass(frozen=True)
class MT5VolumeSpec:
    """How one MT5 symbol counts volume and which order filling modes it allows.

    Volume is in lots of ``contract_size`` units, in multiples of ``volume_step``. ``filling_mode`` holds the
    symbol's allowed filling modes as flags, and is 0 when it reports none.
    """

    contract_size: float
    volume_min: float
    volume_step: float
    filling_mode: int = 0

    @classmethod
    def from_symbol_info(cls, raw: dict[str, Any], symbol: str) -> MT5VolumeSpec:
        """Read the spec from a bridge ``symbol_info`` response; a missing or non-positive volume value raises.

        The filling mode is read leniently: a missing or unreadable value is 0 and never an error.
        """
        values: dict[str, float] = {}
        for key in ("trade_contract_size", "volume_min", "volume_step"):
            try:
                value = float(raw[key])
            except (KeyError, TypeError, ValueError):
                value = 0.0
            if not (math.isfinite(value) and value > 0.0):
                raise BrokerError(f"MT5 symbol_info for {symbol!r} has no usable {key}")
            values[key] = value
        try:
            filling_mode = int(raw.get("filling_mode") or 0)
        except (TypeError, ValueError):
            filling_mode = 0
        return cls(values["trade_contract_size"], values["volume_min"], values["volume_step"], filling_mode)

    def filling_type(self) -> int:
        """Return the filling mode to send with an order: fill-or-kill only for a symbol that allows nothing else.

        A symbol that allows immediate-or-cancel, or whose modes are not reported, gets immediate-or-cancel.
        """
        if self.filling_mode & _SYMBOL_FILLING_IOC:
            return _ORDER_FILLING_IOC
        if self.filling_mode & _SYMBOL_FILLING_FOK:
            return _ORDER_FILLING_FOK
        return _ORDER_FILLING_IOC

    def to_lots(self, units: float) -> float | None:
        """Return the volume for a quantity, floored to the step, or ``None`` when it is below the minimum."""
        if not (math.isfinite(units) and units > 0.0):
            return None
        steps = math.floor(round(units / self.contract_size / self.volume_step, _RATIO_DECIMALS))
        lots = round(steps * self.volume_step, _LOT_DECIMALS)
        if lots + 10**-_RATIO_DECIMALS < self.volume_min:
            return None
        return lots

    def to_units(self, lots: float) -> float:
        """Return the quantity of a volume."""
        return round(lots * self.contract_size, _RATIO_DECIMALS)


def _units(volume: Any, spec: MT5VolumeSpec | None) -> float:
    """Convert a raw MT5 volume to units; a zero volume needs no spec."""
    lots = float(volume or 0.0)
    if lots == 0.0:
        return 0.0
    if spec is None:
        raise BrokerError("an MT5 volume cannot be converted without its symbol's spec")
    return spec.to_units(lots)


def _build_identity_comment(request: BrokerOrderRequest) -> str:
    # The terminal rejects comments over ~28 characters, so the comment holds only the
    # bounded token; the magic number travels in the request's ``magic`` field.
    return order_comment_token(request.client_order_id) if request.client_order_id else ""


def _extract_client_order_id(raw: dict[str, Any]) -> str:
    explicit = raw.get("client_order_id")
    if explicit:
        return str(explicit)
    return str(raw.get("comment", ""))


# ---------------------------------------------------------------------------
# MT5 constant mappings
# ---------------------------------------------------------------------------

# Canonical timeframe str → MT5 TIMEFRAME integer
_TIMEFRAME_TO_MT5: dict[str, int] = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 16385,
    "H4": 16388,
    "D1": 16408,
    "W1": 32769,
    "MN1": 49153,
}

# MT5 TIMEFRAME integer → canonical timeframe str
_MT5_TO_TIMEFRAME: dict[int, str] = {v: k for k, v in _TIMEFRAME_TO_MT5.items()}

# MT5 position/deal type → canonical side
_MT5_POSITION_SIDE: dict[int, str] = {0: "buy", 1: "sell"}
_MT5_DEAL_SIDE: dict[int, str] = {0: "buy", 1: "sell"}

# MT5 order type → canonical side (even=buy, odd=sell for types 0-5)
_MT5_ORDER_SIDE: dict[int, str] = {
    0: "buy",
    1: "sell",
    2: "buy",
    3: "sell",
    4: "buy",
    5: "sell",
}

# MT5 order state (the terminal's ENUM_ORDER_STATE) → canonical status. 0 started, 1 placed and 7 to 9
# (a request to add, modify or cancel) are working orders; a state not listed is logged and read as pending.
_MT5_ORDER_STATE: dict[int, str] = {
    0: "pending",
    1: "pending",
    2: "cancelled",
    3: "partial",
    4: "filled",
    5: "rejected",
    6: "expired",
    7: "pending",
    8: "pending",
    9: "pending",
}


# MT5 account margin mode (ENUM_ACCOUNT_MARGIN_MODE) → position model. Retail netting (0) keeps one net position per
# symbol and retail hedging (2) several. The exchange mode (1) and any other value declare no model.
_POSITION_MODELS: dict[int, str] = {0: POSITION_MODEL_NETTING, 2: "hedging"}

# MT5 account trade mode (ENUM_ACCOUNT_TRADE_MODE) → kind of account. A contest account (1) holds no real money.
_ENVIRONMENTS: dict[int, Literal["demo", "real"]] = {0: "demo", 1: "demo", 2: "real"}

# MT5 symbol profit calculation mode (ENUM_SYMBOL_CALC_MODE) → profit model. Profit is price change times contract size
# times lots for forex (0), CFD (2), CFD index (3), CFD leverage (4), forex without leverage (5), exchange stocks (32)
# and exchange stocks MOEX (38). It is price change over tick size times tick value for futures (1) and exchange
# futures (33), a bond formula for exchange bonds (37) and exchange bonds MOEX (39), and none for service collateral
# (64). Any other value, such as the options modes, declares no model.
_PROFIT_MODELS: dict[int, str] = {
    **dict.fromkeys((0, 2, 3, 4, 5, 32, 38), PROFIT_MODEL_LINEAR),
    **dict.fromkeys((1, 33), "tick_value"),
    **dict.fromkeys((37, 39), "bond"),
    64: "collateral",
}


def _mode(value: Any) -> int | None:
    """Return a mode the bridge reports as an integer, or ``None`` when it reports none or anything else."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _position_model(margin_mode: Any) -> str | None:
    """Return the position model an MT5 account's margin mode declares, or ``None`` when it declares none."""
    mode = _mode(margin_mode)
    return None if mode is None else _POSITION_MODELS.get(mode)


def _environment(trade_mode: Any) -> Literal["demo", "real"] | None:
    """Return the kind of account an MT5 account's trade mode declares, or ``None`` when it declares none."""
    mode = _mode(trade_mode)
    return None if mode is None else _ENVIRONMENTS.get(mode)


def _profit_model(calc_mode: Any) -> str | None:
    """Return the profit model an MT5 symbol's calculation mode declares, or ``None`` when it declares none."""
    mode = _mode(calc_mode)
    return None if mode is None else _PROFIT_MODELS.get(mode)


# (canonical_side, canonical_order_type) → (mt5_action, mt5_order_type)
_ORDER_TYPE_TO_MT5: dict[tuple[str, str], tuple[int, int]] = {
    ("buy", "market"): (1, 0),
    ("sell", "market"): (1, 1),
    ("buy", "limit"): (5, 2),
    ("sell", "limit"): (5, 3),
    ("buy", "stop"): (5, 4),
    ("sell", "stop"): (5, 5),
    ("buy", "stop_limit"): (5, 4),
    ("sell", "stop_limit"): (5, 5),
}


# MT5 trade server return codes that accept an order_send request: placed, done, and done in part.
_ORDER_ACCEPTED_RETCODES = frozenset({10008, 10009, 10010})


def _accepted_order_outcome(
    raw: dict[str, Any], request: BrokerOrderRequest, spec: MT5VolumeSpec
) -> tuple[str, float, float]:
    """Read an accepted order_send response by what it holds: its status, filled volume (lots) and price."""
    if _ticket(raw.get("deal")):
        volume = float(raw.get("volume") or 0.0)
        sent = spec.to_lots(request.quantity)
        # The response volume is the deal's: less than the volume sent is a partial fill, never a full one.
        full = sent is None or volume + spec.volume_step / 2 >= sent
        return ("filled" if full else "partial"), volume, float(raw.get("price", 0.0))
    return "pending", 0.0, 0.0


def _ticket(value: Any) -> str:
    """Return an MT5 ticket as text, or an empty text for anything but a positive whole number or its plain digits.

    Nothing else is converted: ``int()`` reads 7.9, ``True`` and ``"1_2"`` as the tickets of other orders.
    """
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return ""
    return str(value)


def _parse_datetime(raw: datetime | str | int | float | None) -> datetime | None:
    """Parse a datetime value from a bridge JSON payload, or ``None`` when it holds none.

    Accepts a ``datetime``, an ISO 8601 string (e.g. ``"2024-03-01T00:00:00Z"``) and a Unix epoch integer or float.
    """
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, (int, float)):
        return datetime.fromtimestamp(raw, tz=UTC)
    if isinstance(raw, str):
        return datetime.fromisoformat(raw)
    return None


def _stamped_time(raw: datetime | str | int | float | None, clock: ServerClock) -> datetime:
    """Read a time the terminal stamped as UTC: its digits are wall time on the server clock.

    The bridge labels that wall time UTC, whether it sends an ISO string or an epoch, so the label is dropped.
    A missing time is the current UTC time.
    """
    parsed = _parse_datetime(raw)
    return datetime.now(UTC) if parsed is None else clock.utc_time(parsed)


def _bridge_time(raw: datetime | str | int | float | None) -> datetime:
    """Read a time the bridge stamps from its own UTC clock, as UTC; a missing time is the current UTC time."""
    parsed = _parse_datetime(raw)
    if parsed is None:
        return datetime.now(UTC)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _charge(raw: dict[str, Any], *fields: str) -> float:
    """Sum an MT5 deal's charge fields as a charge: positive when the broker charges; a missing value is 0."""
    # Subtracting from 0.0 keeps a deal without charges at 0.0, where a negation would give -0.0.
    return 0.0 - sum(float(raw.get(name) or 0.0) for name in fields)


class MT5Translator:
    """Translates MT5 bridge response dicts into canonical broker domain types.

    Timestamp-dependent methods are instance methods that apply the configured
    server clock (a zone name, or a zone name with a whole-hour offset).
    Non-timestamp methods remain as static methods.
    """

    def __init__(self, server_timezone: str = "UTC") -> None:
        self._clock = ServerClock.parse(server_timezone)

    @property
    def clock(self) -> ServerClock:
        """The server clock the terminal stamps its times on."""
        return self._clock

    def query_bound(self, utc: datetime) -> datetime:
        """A UTC instant as the bound of a range query: the server's wall time, labelled UTC as the bridge labels it."""
        return self._clock.wall_time(utc).replace(tzinfo=UTC)

    # ── Health / Terminal ──

    def translate_health(self, raw: dict[str, Any]) -> GatewayHealthStatus:
        """Translate a bridge /health response to GatewayHealthStatus."""
        return GatewayHealthStatus(
            connected=bool(raw.get("connected", False)),
            trade_allowed=bool(raw.get("trade_allowed", False)),
            last_check=_bridge_time(raw.get("timestamp")),
            latency_ms=raw.get("latency_ms"),
            last_error=raw.get("last_error"),
        )

    @staticmethod
    def translate_terminal(raw: dict[str, Any]) -> BrokerTerminalInfo:
        """Translate a bridge /terminal response to BrokerTerminalInfo."""
        return BrokerTerminalInfo(
            connected=bool(raw.get("connected", False)),
            trade_allowed=bool(raw.get("trade_allowed", False)),
            broker=str(raw.get("company", "MT5")),
            build=raw.get("build"),
            metadata={k: raw[k] for k in raw if k not in ("connected", "trade_allowed", "build")},
        )

    # ── Instruments ──

    @staticmethod
    def translate_instrument(raw: dict[str, Any]) -> BrokerInstrument:
        """Translate a bridge symbol_info response to BrokerInstrument."""
        name = str(raw.get("name", ""))
        currency_base = str(raw.get("currency_base", ""))
        currency_profit = str(raw.get("currency_profit", "USD"))
        # Heuristic: major currency bases suggest forex; default to cfd
        _forex_currencies = {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD"}
        asset_class = "forex" if currency_base in _forex_currencies else "cfd"
        return BrokerInstrument(
            instrument_id=name,
            symbol=name,
            asset_class=asset_class,
            venue="MT5",
            currency=currency_profit,
            status="active" if bool(raw.get("visible", True)) else "suspended",
            price_increment=float(raw.get("point", 0.00001)),
            lot_size=float(raw.get("trade_contract_size", 100000.0)),
            profit_model=_profit_model(raw.get("trade_calc_mode")),
            metadata={
                k: raw[k]
                for k in raw
                if k
                not in (
                    "name",
                    "currency_base",
                    "currency_profit",
                    "point",
                    "trade_contract_size",
                    "visible",
                )
            },
        )

    @staticmethod
    def translate_instruments(
        raws: list[dict[str, Any]],
        filter: InstrumentFilter | None = None,
    ) -> list[BrokerInstrument]:
        """Translate a list of symbol_info dicts, applying optional filter."""
        results = [MT5Translator.translate_instrument(r) for r in raws]
        if filter is None:
            return results
        if filter.symbols:
            results = [i for i in results if i.symbol in filter.symbols]
        if filter.asset_classes:
            results = [i for i in results if i.asset_class in filter.asset_classes]
        if filter.status:
            results = [i for i in results if i.status == filter.status]
        if filter.limit is not None:
            results = results[: filter.limit]
        return results

    # ── Prices ──

    def translate_price_snapshot(self, raw: dict[str, Any]) -> BrokerPriceSnapshot:
        """Translate a bridge tick response to BrokerPriceSnapshot."""
        symbol = str(raw.get("symbol", ""))
        bid = float(raw.get("bid", 0.0))
        ask = float(raw.get("ask", 0.0))
        last = float(raw.get("last", 0.0))
        mid = (bid + ask) / 2.0 if bid and ask else last
        raw_time = raw.get("time")
        ts = _stamped_time(raw_time, self._clock)
        return BrokerPriceSnapshot(
            instrument_id=symbol,
            symbol=symbol,
            timestamp=ts,
            bid=bid,
            ask=ask,
            last=last,
            mid=mid,
            volume=float(raw.get("volume", 0.0)),
            provider="mt5",
            raw_payload=raw,
        )

    # ── Bars ──

    def translate_bar(self, raw: dict[str, Any], symbol: str, timeframe: str) -> BrokerBar:
        """Translate a single BarData dict to BrokerBar."""
        raw_time = raw.get("time")
        ts = _stamped_time(raw_time, self._clock)
        return BrokerBar(
            instrument_id=symbol,
            symbol=symbol,
            timeframe=timeframe,
            open=float(raw.get("open", 0.0)),
            high=float(raw.get("high", 0.0)),
            low=float(raw.get("low", 0.0)),
            close=float(raw.get("close", 0.0)),
            volume=float(raw.get("tick_volume") or raw.get("real_volume", 0.0)),
            timestamp=ts,
            provider="mt5",
            raw_payload=raw,
        )

    def translate_bars(self, raws: list[dict[str, Any]], symbol: str, timeframe: str) -> list[BrokerBar]:
        """Translate a list of BarData dicts to BrokerBar list."""
        return [self.translate_bar(r, symbol, timeframe) for r in raws]

    # ── Orders / Checks ──

    @staticmethod
    def build_order_request(request: BrokerOrderRequest, spec: MT5VolumeSpec) -> dict[str, Any]:
        """Map a canonical BrokerOrderRequest to an MT5 TradeRequest dict, with its quantity as a volume in lots.

        Raises ``MT5VolumeRefusedError`` when the quantity floors below the symbol's minimum volume.
        """
        lots = spec.to_lots(request.quantity)
        if lots is None:
            raise MT5VolumeRefusedError(
                f"quantity {request.quantity:g} is below the minimum order size of {spec.to_units(spec.volume_min):g} "
                f"units ({spec.volume_min:g} lots) for {request.symbol}"
            )
        action, order_type = _ORDER_TYPE_TO_MT5.get((request.side, request.order_type), (1, 0))
        return {
            "action": action,
            "symbol": request.symbol,
            "volume": lots,
            "type": order_type,
            "price": request.price or 0.0,
            "sl": 0.0,
            "tp": 0.0,
            "deviation": 20,
            "magic": MT5_MAGIC_NUMBER,
            "comment": _build_identity_comment(request),
            "type_time": 0,
            "type_filling": spec.filling_type(),
        }

    @staticmethod
    def translate_order_result(
        raw: dict[str, Any], request: BrokerOrderRequest, spec: MT5VolumeSpec
    ) -> BrokerOrderResult:
        """Translate an MT5 order_send response to BrokerOrderResult, with the filled volume in units.

        MT5 answers 10009 both for a fill and for a pending order it has only placed, so the status comes from
        what the response holds, not from the return code alone. A deal is a fill: ``filled`` when its volume
        reaches the volume sent, ``partial`` when it does not. An accepted response with no deal is ``pending``
        with nothing filled. Only an order ticket is the broker order ID: an accepted response without one has an
        empty ID, and its order has to be looked up.
        """
        retcode = int(raw.get("retcode", -1))
        if retcode in _ORDER_ACCEPTED_RETCODES:
            status, volume, price = _accepted_order_outcome(raw, request, spec)
        else:
            status = "rejected" if retcode != 0 else "pending"
            volume, price = float(raw.get("volume") or 0.0), float(raw.get("price", 0.0))
        return BrokerOrderResult(
            client_order_id=request.client_order_id,
            # A deal has its own ticket, and deals are read by their order's, so it never stands in for the order's.
            broker_order_id=_ticket(raw.get("order")),
            status=status,
            filled_quantity=_units(volume, spec),
            filled_price=price,
            broker_comment=str(raw.get("comment", "")),
            raw_payload=raw,
        )

    @staticmethod
    def translate_order_check_result(raw: dict[str, Any]) -> BrokerOrderCheckResult:
        """Translate an MT5 order_check response to BrokerOrderCheckResult."""
        return BrokerOrderCheckResult(
            retcode=int(raw.get("retcode", -1)),
            margin_required=float(raw.get("margin", 0.0)),
            margin_free=float(raw.get("margin_free", 0.0)),
            balance_after=float(raw.get("balance", 0.0)),
            comment=str(raw.get("comment", "")),
        )

    # ── Orders ──

    @staticmethod
    def order_identity(raw: dict[str, Any]) -> str:
        """Return the client order ID, or its comment token, that a raw MT5 order carries; empty when it has none."""
        return _extract_client_order_id(raw)

    @staticmethod
    def order_ticket(raw: dict[str, Any]) -> str:
        """Return the ticket of a raw MT5 order, or an empty text when it has no usable one."""
        return _ticket(raw.get("ticket"))

    def translate_order(self, raw: dict[str, Any], spec: MT5VolumeSpec | None) -> BrokerOrder:
        """Translate an open or historical MT5 order dict to BrokerOrder, with its volumes in units.

        ``spec`` may be ``None`` only when the order carries no volume.
        """
        mt5_type = int(raw.get("type", 0))
        side = _MT5_ORDER_SIDE.get(mt5_type, "buy")
        mt5_state = int(raw.get("state", 0))
        status = _MT5_ORDER_STATE.get(mt5_state)
        if status is None:
            logger.warning("mt5_translator.unknown_order_state", state=mt5_state, ticket=str(raw.get("ticket", "")))
            status = "pending"
        raw_time = raw.get("time_setup")
        created_at = _stamped_time(raw_time, self._clock)
        return BrokerOrder(
            broker_order_id=_ticket(raw.get("ticket")),
            client_order_id=_extract_client_order_id(raw),
            symbol=str(raw.get("symbol", "")),
            side=side,
            order_type="limit" if mt5_type in (2, 3) else ("stop" if mt5_type in (4, 5) else "market"),
            quantity=_units(raw.get("volume_initial"), spec),
            filled_quantity=_units(raw.get("volume_initial"), spec) - _units(raw.get("volume_current"), spec),
            price=float(raw.get("price_open", 0.0)) if raw.get("price_open") else None,
            status=status,
            created_at=created_at,
            broker_comment=str(raw.get("comment", "")),
            raw_payload=raw,
        )

    # ── Positions ──

    @staticmethod
    def translate_position(raw: dict[str, Any], spec: MT5VolumeSpec | None) -> BrokerPosition:
        """Translate an MT5 position dict to BrokerPosition, with its volume in units.

        ``spec`` may be ``None`` only when the position carries no volume.
        """
        mt5_type = int(raw.get("type", 0))
        side = _MT5_POSITION_SIDE.get(mt5_type, "buy")
        return BrokerPosition(
            broker_order_id=str(raw.get("ticket", raw.get("identifier", ""))),
            symbol=str(raw.get("symbol", "")),
            side=side,
            quantity=_units(raw.get("volume"), spec),
            entry_price=float(raw.get("price_open", 0.0)),
            current_price=float(raw.get("price_current", 0.0)),
            unrealized_pnl=float(raw.get("profit", 0.0)),
            stop_loss=float(raw["sl"]) if raw.get("sl") else None,
            take_profit=float(raw["tp"]) if raw.get("tp") else None,
            broker_comment=str(raw.get("comment", "")),
            raw_payload=raw,
        )

    # ── Deals ──

    def translate_deal(self, raw: dict[str, Any], spec: MT5VolumeSpec | None) -> BrokerDeal:
        """Translate an MT5 deal dict to BrokerDeal, with its volume in units and its charges positive.

        MT5 reports a deal's ``commission``, ``fee`` and ``swap`` from the account's side, a charge as a negative
        number. The deal's commission is MT5's commission plus its fee, and its financing fee is MT5's swap, each
        with the sign turned round.
        ``spec`` may be ``None`` only when the deal carries no volume, as a balance entry does.
        """
        mt5_type = int(raw.get("type", 0))
        side = _MT5_DEAL_SIDE.get(mt5_type, "buy")
        raw_time = raw.get("time")
        executed_at = _stamped_time(raw_time, self._clock)
        return BrokerDeal(
            deal_id=str(raw.get("ticket", "")),
            broker_order_id=str(raw.get("order", "")),
            symbol=str(raw.get("symbol", "")),
            side=side,
            quantity=_units(raw.get("volume"), spec),
            price=float(raw.get("price", 0.0)),
            commission=_charge(raw, "commission", "fee"),
            financing_fee=_charge(raw, "swap"),
            profit=float(raw.get("profit", 0.0)),
            executed_at=executed_at,
            broker_comment=str(raw.get("comment", "")),
            raw_payload=raw,
        )

    # ── Account ──

    @staticmethod
    def translate_account(raw: dict[str, Any]) -> BrokerAccountInfo:
        """Translate an MT5 account_info response to BrokerAccountInfo."""
        return BrokerAccountInfo(
            account_id=str(raw.get("login", "")),
            broker=str(raw.get("company", str(raw.get("server", "MT5")))),
            balance=float(raw.get("balance", 0.0)),
            equity=float(raw.get("equity", 0.0)),
            margin_used=float(raw.get("margin", 0.0)),
            margin_free=float(raw.get("margin_free", 0.0)),
            margin_level=float(raw.get("margin_level", 0.0)),
            currency=str(raw.get("currency", "USD")),
            leverage=int(raw.get("leverage", 1)),
            trade_allowed=bool(raw.get("trade_allowed", False)),
            position_model=_position_model(raw.get("margin_mode")),
            environment=_environment(raw.get("trade_mode")),
        )

    @staticmethod
    def timeframe_to_mt5(timeframe: str) -> int:
        """Convert canonical timeframe string to MT5 TIMEFRAME integer; a timeframe MT5 has no value for is refused."""
        try:
            return _TIMEFRAME_TO_MT5[timeframe]
        except KeyError:
            raise BrokerNotSupportedError(f"timeframe {timeframe!r}", "mt5") from None

    @staticmethod
    def mt5_to_timeframe(mt5_tf: int) -> str:
        """Convert MT5 TIMEFRAME integer to canonical timeframe string."""
        return _MT5_TO_TIMEFRAME.get(mt5_tf, "M5")
