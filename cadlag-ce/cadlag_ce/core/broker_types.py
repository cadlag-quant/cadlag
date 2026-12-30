# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Vendor-neutral broker domain types for gateway communication."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo

from cadlag_ce.core.exceptions import BrokerError
from cadlag_ce.core.user_code import storable

if TYPE_CHECKING:
    from collections.abc import Callable

    from cadlag_ce.core.domain import DataSourceType
    from cadlag_ce.core.protocols import DataGateway

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class GatewayHealthStatus:
    """Health-check result returned by DataGateway.health_check()."""

    connected: bool
    trade_allowed: bool
    last_check: datetime
    latency_ms: float | None = None
    last_error: str | None = None


_SERVER_TIMEZONE_FORM = (
    "a zone name, or a zone name followed by a signed whole-hour offset such as 'America/New_York+7'"
)
_OFFSET_SUFFIX = re.compile(r"(?P<zone>.+?)(?P<sign>[+-])(?P<hours>\d{1,2})")
_MAX_OFFSET_HOURS = 23


def _zone_of(name: str) -> ZoneInfo | None:
    """The IANA zone a name denotes, or ``None`` when it denotes none."""
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        return None


@dataclass(frozen=True)
class ServerClock:
    """The clock a broker server stamps its times on: the wall time of an IANA zone plus a fixed shift.

    Daylight saving follows the zone, so a broker whose clock changes on the dates of one region at a fixed
    distance from it is the zone of that region plus the distance (``America/New_York+7`` is UTC+2 in winter
    and UTC+3 in summer on the United States dates).
    """

    timezone: str = "UTC"
    shift: timedelta = timedelta(0)

    @classmethod
    def parse(cls, text: str) -> ServerClock:
        """Read a ``server_timezone`` value: a zone name, or a zone name followed by a signed whole-hour offset.

        A whole IANA name is a zone first (``Etc/GMT-3`` is a zone). Otherwise the last sign and one or two digits,
        from 0 to 23 hours, are the offset. Raises ``ValueError`` for anything else.
        """
        if _zone_of(text) is not None:
            return cls(text)
        match = _OFFSET_SUFFIX.fullmatch(text)
        if match is None:
            raise ValueError(f"Invalid IANA timezone: {text!r}; server_timezone is {_SERVER_TIMEZONE_FORM}")
        zone = match["zone"]
        if _zone_of(zone) is None:
            raise ValueError(f"Invalid IANA timezone: {zone!r}; server_timezone is {_SERVER_TIMEZONE_FORM}")
        hours = int(match["hours"])
        if hours > _MAX_OFFSET_HOURS:
            raise ValueError(
                f"Invalid server_timezone offset in {text!r}: a signed whole-hour offset from -{_MAX_OFFSET_HOURS} "
                f"to +{_MAX_OFFSET_HOURS} is expected"
            )
        return cls(zone, timedelta(hours=-hours if match["sign"] == "-" else hours))

    @property
    def text(self) -> str:
        """The clock in the form ``parse`` reads: the zone name, then a signed whole-hour shift when there is one."""
        hours = int(self.shift.total_seconds() // 3600)
        return self.timezone if hours == 0 else f"{self.timezone}{hours:+d}"

    def offset_at(self, utc: datetime) -> timedelta:
        """The clock's offset from UTC at an instant (a naive one is read as UTC)."""
        instant = utc.replace(tzinfo=UTC) if utc.tzinfo is None else utc
        return (instant.astimezone(ZoneInfo(self.timezone)).utcoffset() or timedelta(0)) + self.shift

    def wall_time(self, utc: datetime) -> datetime:
        """A UTC instant as the naive wall time on this clock."""
        instant = utc.replace(tzinfo=UTC) if utc.tzinfo is None else utc.astimezone(UTC)
        return (instant + self.offset_at(instant)).replace(tzinfo=None)

    def utc_time(self, wall: datetime) -> datetime:
        """A wall time on this clock (any tzinfo ignored) as an aware UTC time.

        A wall time that occurs twice takes its first occurrence, and one that never occurs the zone's offset
        from before the clock change.
        """
        local = wall.replace(tzinfo=None) - self.shift
        return local.replace(tzinfo=ZoneInfo(self.timezone), fold=0).astimezone(UTC)


@dataclass(frozen=True)
class FeedFacts:
    """The facts a gateway declares about the bars it serves; every ingestion records them.

    ``bar_anchor`` is ``"server_clock"`` when daily and longer bars open at midnight on the gateway's
    ``server_clock`` and ``"utc"`` when they open at UTC midnight; ``volume_basis`` is ``"tick"``,
    ``"traded"`` or ``"synthetic"``; ``adjustment`` is ``"none"`` when prices are as the source gives them.
    """

    bar_anchor: str
    volume_basis: str
    adjustment: str


@dataclass
class GatewayCapabilities:
    """Declares which optional DataGateway features a broker supports.

    Source-type support is expressed through ``supported_source_types``
    (DataSourceType taxonomy). Transport-level booleans describe how data is
    delivered, not what. ``server_clock`` is the clock a broker cuts its daily,
    weekly and monthly bars on, for a gateway that declares one; ``feed`` is the facts it declares about its bars.
    """

    supports_historical_bars: bool = True
    supports_price_snapshot: bool = True
    supports_streaming_prices: bool = False
    supports_streaming_bars: bool = False
    supported_source_types: frozenset[DataSourceType] = field(default_factory=lambda: frozenset({"ohlcv"}))
    server_clock: ServerClock | None = None
    feed: FeedFacts | None = None


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class BrokerInstrument:
    """Normalised instrument descriptor returned by the broker."""

    instrument_id: str
    symbol: str
    asset_class: str  # "forex", "equity", "commodity", "crypto", "cfd"
    venue: str
    currency: str
    status: str  # "active", "suspended", "delisted"
    price_increment: float
    lot_size: float
    metadata: dict[str, Any] = field(default_factory=dict)
    # How the broker computes profit: "linear" (price change times units), "tick_value", "bond", "collateral", or
    # another value a gateway names. None: the gateway does not say.
    profit_model: str | None = None


@dataclass
class InstrumentFilter:
    """Query filter for DataGateway.get_instruments()."""

    symbols: list[str] | None = None
    asset_classes: list[str] | None = None
    venues: list[str] | None = None
    status: str | None = None
    limit: int | None = None


@dataclass
class BrokerPriceSnapshot:
    """Latest price snapshot for a single instrument."""

    instrument_id: str
    symbol: str
    timestamp: datetime
    bid: float
    ask: float
    last: float
    mid: float
    volume: float
    provider: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class BrokerBarQuery:
    """Query parameters for DataGateway.get_bars()."""

    instrument_id: str | None = None
    symbol: str | None = None
    timeframe: str = "M5"
    start: datetime | None = None
    end: datetime | None = None
    limit: int | None = None
    adjustment: str | None = None
    price_type: str | None = None


@dataclass
class BrokerBar:
    """A single OHLCV bar from a broker feed."""

    instrument_id: str
    symbol: str
    timeframe: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    timestamp: datetime
    close_time: datetime | None = None
    provider: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class DataSubscription:
    """Subscription request for streaming price or bar data."""

    subscription_type: str  # "prices", "bars"
    instruments: list[str]
    timeframe: str | None = None
    replay_from: datetime | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class BrokerTick:
    """A single tick event from a broker feed."""

    instrument_id: str
    symbol: str
    timestamp: datetime
    bid: float
    ask: float
    last: float
    volume: float
    flags: int = 0


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class BrokerOrderRequest:
    """Normalised order request sent to OrderGateway.submit_order()."""

    client_order_id: str  # Cadlag-assigned idempotency key
    symbol: str
    side: str  # "buy", "sell"
    order_type: str  # "market", "limit", "stop", "stop_limit"
    quantity: float
    price: float | None = None
    stop_price: float | None = None
    time_in_force: str = "gtc"
    broker_comment: str = ""
    execution_tag: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)



# The statuses a gateway reports, on an order and on the result of a submission. A gateway translates every raw
# broker status into one of these; a value outside the list is read as "pending" and logged.
BROKER_ORDER_STATUSES: frozenset[str] = frozenset({"pending", "partial", "filled", "cancelled", "expired", "rejected"})


@dataclass
class BrokerOrderResult:
    """Result returned by OrderGateway.submit_order()."""

    client_order_id: str
    broker_order_id: str
    status: str  # One of BROKER_ORDER_STATUSES
    filled_quantity: float
    filled_price: float
    commission: float = 0.0  # Same sign rule as BrokerDeal.commission
    broker_comment: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)
    accepted_quantity: float | None = None  # Units the gateway sent; None means the requested quantity


@dataclass
class BrokerOrderCheckResult:
    """Result of OrderGateway.check_order() pre-flight validation."""

    retcode: int  # 0 = OK
    margin_required: float
    margin_free: float
    balance_after: float
    comment: str = ""


@dataclass
class BrokerOrder:
    """An order as reported by the broker: an open one, or the one that ``OrderGateway.resolve_order()`` finds."""

    broker_order_id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    filled_quantity: float
    status: str  # One of BROKER_ORDER_STATUSES
    created_at: datetime
    price: float | None = None
    stop_price: float | None = None
    broker_comment: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class BrokerPosition:
    """An open position as reported by the broker."""

    broker_order_id: str
    symbol: str
    side: str
    quantity: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    stop_loss: float | None = None
    take_profit: float | None = None
    broker_comment: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class BrokerDeal:
    """A completed deal (trade execution) as reported by the broker."""

    deal_id: str
    broker_order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    commission: float  # Every charge except financing; positive when the broker charges, negative when it credits
    financing_fee: float = 0.0  # The broker's financing, in account currency; same sign rule as commission
    profit: float = 0.0
    executed_at: datetime = field(default_factory=datetime.utcnow)
    broker_comment: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class BrokerAccountInfo:
    """Account summary as reported by the broker."""

    account_id: str
    broker: str
    balance: float
    equity: float
    margin_used: float
    margin_free: float
    margin_level: float
    currency: str
    leverage: int
    trade_allowed: bool
    # How the account holds positions: "netting" (one net position per symbol), "hedging" (several per symbol), or
    # another value a gateway names. None: the gateway does not say.
    position_model: str | None = None
    # Kind of account: a broker's demo, practice or contest account; real money; Phantom. None: the gateway does not say.
    environment: Literal["demo", "real", "simulated"] | None = None


# The kinds of account a gateway can declare. Any other value, and none, counts as real money.

ACCOUNT_ENVIRONMENTS = ("demo", "real", "simulated")


@dataclass(frozen=True)
class AccountDeclaration:
    """The account a broker's configuration says the operator means to trade; ``None`` for a key it does not set."""

    environment: str | None = None
    account_id: str | None = None


def _account_field(account: Any, name: str) -> Any:
    return account.get(name) if isinstance(account, dict) else getattr(account, name, None)



def account_id_of(account: Any) -> str:
    """Return the ID of a broker account, exactly, which a live account check cannot do without.

    A missing ID raises ``RuntimeError``, and so does one that the database cannot hold exactly.
    """
    account_id = _account_field(account, "account_id")
    if account_id is None or str(account_id).strip() == "":
        raise RuntimeError("broker account identity is required for live account checks")
    exact = str(account_id)
    if storable(exact) != exact:
        raise RuntimeError(
            f"the broker account ID {exact!r} cannot be stored exactly, so the account counts as one that cannot be read"
        )
    return exact


def reported_kind(account: Any) -> str | None:
    """Return the kind of account the gateway declares, or ``None`` when it declares none or another word."""
    kind = _account_field(account, "environment")
    return kind if isinstance(kind, str) and kind in ACCOUNT_ENVIRONMENTS else None


def account_kind(account: Any) -> str:
    """Return the kind of account to act on: the declared one, or ``"real"`` when none of the known kinds is."""
    return reported_kind(account) or "real"


def account_kind_text(account: Any) -> str:
    """Return the kind of account as the gateway reported it, for a message."""
    kind = _account_field(account, "environment")
    if reported_kind(account) is not None:
        return repr(kind)
    return "none, counted as real" if kind is None else f"{kind!r}, counted as real"


def declaration_refusal(account: Any, declaration: AccountDeclaration) -> str | None:
    """Return how the account differs from the declared one, or ``None`` when every declared key matches.

    Each key that is set is compared alone, and the account ID exactly.
    """
    differences: list[str] = []
    if declaration.environment is not None and declaration.environment != account_kind(account):
        differences.append(
            f"account_environment is {declaration.environment!r} and the broker reports {account_kind_text(account)}"
        )
    if declaration.account_id is not None:
        account_id = _account_field(account, "account_id")
        if account_id is None or str(account_id) != declaration.account_id:
            seen = "none" if account_id is None else repr(str(account_id))
            differences.append(f"expected_account_id is {declaration.account_id!r} and the broker reports {seen}")
    if not differences:
        return None
    return f"the broker's account is not the one its configuration declares: {'; '.join(differences)}"


def undeclared_real_money(account: Any, declaration: AccountDeclaration) -> bool:
    """Return whether the account counts as real money and the configuration does not set both account keys."""
    declared = declaration.environment is not None and declaration.account_id is not None
    return account_kind(account) == "real" and not declared


# The only position model and profit model that a live deployment admits; any other value, and none, is refused.

POSITION_MODEL_NETTING = "netting"
PROFIT_MODEL_LINEAR = "linear"


def account_refusal(account: Any) -> str | None:
    """Return why a live deployment cannot trade the account, or ``None`` when its position model is netting."""
    model = getattr(account, "position_model", None)
    if model == POSITION_MODEL_NETTING:
        return None
    seen = "has no declared position model" if model is None else f"has position model {model!r}"
    return f"{seen}; a live deployment needs {POSITION_MODEL_NETTING!r} (one net position per symbol)"


def instrument_refusal(instrument: Any) -> str | None:
    """Return why a live deployment cannot trade the instrument, or ``None`` when its profit model is linear."""
    model = getattr(instrument, "profit_model", None)
    if model == PROFIT_MODEL_LINEAR:
        return None
    seen = "has no declared profit model" if model is None else f"has profit model {model!r}"
    return f"{seen}; a live deployment needs {PROFIT_MODEL_LINEAR!r} (price change times units)"


async def lists_symbol(gateway: DataGateway, symbol: str) -> bool | None:
    """Ask a broker's data gateway whether it lists ``symbol``.

    Returns ``True`` when the listing of the symbol holds an instrument of it and ``False`` when the call succeeds
    and holds none. Returns ``None`` when the broker cannot be asked: any ``BrokerError`` says only that the call
    failed, and a broker whose terminal is not running answers a plain one, so a failure is never read as "not
    listed".
    """
    try:
        instruments = await gateway.get_instruments(InstrumentFilter(symbols=[symbol]))
    except BrokerError:
        return None
    return any(instrument.symbol == symbol for instrument in instruments)


@dataclass
class BrokerTerminalInfo:
    """Terminal/connection info as reported by the broker."""

    connected: bool
    trade_allowed: bool
    broker: str
    build: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Registry support
# ---------------------------------------------------------------------------


@dataclass
class BrokerProviderInfo:
    """Metadata about a registered broker provider."""

    broker_type: str
    capabilities: GatewayCapabilities
    factory: Callable[..., Any]
