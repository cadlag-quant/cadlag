# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""
Cadlag CE — Shared Domain Types

Canonical domain type definitions. All types are part of cadlag-ce (BSL 1.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from uuid_utils.compat import uuid7

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np

    from cadlag_ce.core.protocols import ParameterTimeline
    from cadlag_ce.registry.dataset_registry import DatasetVersion
    from cadlag_ce.registry.feature_registry import FeatureSetVersion
    from cadlag_ce.registry.model_registry import ModelArtifact
    from cadlag_ce.registry.risk_policy import RiskProfile
    from cadlag_ce.registry.strategy_registry import StrategyVersion

__all__ = [
    "MISSING_DEPLOYMENT_MODE",
    "AddChainSchema",
    "BacktestResult",
    "CheckOrderResponse",
    "CreateDeploymentChainSchema",
    "CreateDeploymentSchema",
    "DataProvider",
    "DataSourceRequirement",
    "DataSourceType",
    "EquityCurvePoint",
    "ExecutionConfig",
    "FillRecord",
    "FillResult",
    "FillSimConfig",
    "FillSnapshot",
    "IntentDisposition",
    "IntentOutcome",
    "ModelConfigJson",
    "OHLCVBar",
    "OrderIntent",
    "OrderRecord",
    "PortfolioState",
    "PositionBucketKey",
    "PositionSnapshot",
    "PredictionOutput",
    "ResolvedBindings",
    "RiskDecision",
    "RuleSignal",
    "SchemaValidationResult",
    "Trade",
    "TradingStatistics",
    "VersionBindings",
    "WorkingOrderSnapshot",
    "deployment_mode",
    "interval_to_timeframe_minutes",
    "make_ml_tag",
    "parse_ml_tag",
    "stamp_execution_lineage",
    "timeframe_minutes_to_interval",
    "timeframes_to_intervals",
    "validate_tag",
]


_ML_TAG_PREFIX = "ml:"
_ML_TAG_DELIMITER = "+"
_RULE_TAG = "rule"


def _normalize_non_empty_text(value: str | UUID, *, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    return text


def _normalize_uuid_text(value: str | UUID, *, field_name: str) -> str:
    text = _normalize_non_empty_text(value, field_name=field_name)
    try:
        return str(UUID(text))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a UUID string") from exc


def validate_tag(tag: str) -> str:
    """Validate and normalize the canonical adapter-owned order tag."""
    normalized = _normalize_non_empty_text(tag, field_name="tag")
    if normalized == _RULE_TAG:
        return normalized

    if not normalized.startswith(_ML_TAG_PREFIX):
        raise ValueError("tag must be 'rule' or 'ml:{model_set_key}'")

    model_set_key = normalized.removeprefix(_ML_TAG_PREFIX)
    if not model_set_key:
        raise ValueError("ml tag must include one or more model identifiers")

    model_ids = [part.strip() for part in model_set_key.split(_ML_TAG_DELIMITER)]
    if any(not model_id for model_id in model_ids):
        raise ValueError("ml tag model_set_key must not contain empty model identifiers")

    deduped_sorted_ids = sorted(set(model_ids))
    if deduped_sorted_ids != model_ids:
        raise ValueError("ml tag model_set_key must be unique and lexicographically sorted")

    return normalized


def _normalize_model_set_ids(
    model_version_ids: str | UUID | list[str | UUID] | tuple[str | UUID, ...] | set[str | UUID],
) -> tuple[str, ...]:
    if isinstance(model_version_ids, str | UUID):
        raw_ids: list[str | UUID] = [model_version_ids]
    else:
        raw_ids = list(model_version_ids)

    if not raw_ids:
        raise ValueError("model_version_ids must not be empty")

    normalized_ids = {
        _normalize_non_empty_text(model_version_id, field_name="model_version_id") for model_version_id in raw_ids
    }
    return tuple(sorted(normalized_ids))


def make_ml_tag(
    model_version_ids: str | UUID | list[str | UUID] | tuple[str | UUID, ...] | set[str | UUID],
) -> str:
    """Return the canonical ML adapter tag for one or more model versions."""
    model_set_key = _ML_TAG_DELIMITER.join(_normalize_model_set_ids(model_version_ids))
    return f"{_ML_TAG_PREFIX}{model_set_key}"


def parse_ml_tag(tag: str) -> tuple[str, ...]:
    """Return the normalized model-version identifiers encoded in an ML tag."""
    normalized = validate_tag(tag)
    if normalized == _RULE_TAG:
        raise ValueError("rule tag does not encode model lineage")
    return tuple(normalized.removeprefix(_ML_TAG_PREFIX).split(_ML_TAG_DELIMITER))


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------



DataSourceType = Literal[
    "ohlcv",
    "tick",
    "quote",
    "order_book_l2",
    "news_sentiment",
    "options_surface",
]






DataProvider = Literal["mt5", "ibkr", "phantom", "csv", "api"]

_TIMEFRAME_INTERVAL_MAP: dict[int, str] = {
    1: "M1",
    5: "M5",
    15: "M15",
    30: "M30",
    60: "H1",
    240: "H4",
    1440: "D1",
    10080: "W1",
    43200: "MN1",
}


def timeframe_minutes_to_interval(minutes: int) -> str:
    """Convert registry timeframe minutes to a platform interval string."""
    try:
        return _TIMEFRAME_INTERVAL_MAP[minutes]
    except KeyError as exc:
        supported = ", ".join(str(value) for value in sorted(_TIMEFRAME_INTERVAL_MAP))
        raise ValueError(f"Unsupported timeframe '{minutes}' minutes. Supported minute values: {supported}.") from exc


def interval_to_timeframe_minutes(interval: str) -> int:
    """Convert a platform interval string to registry timeframe minutes."""
    inverse = {value: key for key, value in _TIMEFRAME_INTERVAL_MAP.items()}
    try:
        return inverse[interval]
    except KeyError as exc:
        supported = ", ".join(sorted(inverse))
        raise ValueError(f"Unsupported interval '{interval}'. Supported intervals: {supported}.") from exc


def timeframes_to_intervals(timeframes: list[int]) -> list[str]:
    """Convert registry timeframe minutes to platform interval strings."""
    return [timeframe_minutes_to_interval(minutes) for minutes in timeframes]


class DataSourceRequirement(BaseModel):
    """Declares a single data-source dependency for a strategy or model.

    Validation:
    - symbols must be non-empty.
    - timeframes is required when source_type == "ohlcv" and empty otherwise.
    - timeframes are integer minutes; execution/data adapters convert them to
      string intervals before calling DataService, QueryEngine, or BarSource APIs.
    """

    model_config = {"frozen": True}

    source_type: DataSourceType
    symbols: list[str]
    timeframes: list[int] = Field(default_factory=list, validate_default=True)

    @field_validator("symbols")
    @classmethod
    def _check_symbols(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("symbols must not be empty")
        return value

    @field_validator("timeframes")
    @classmethod
    def _check_timeframes(cls, value: list[int], info: ValidationInfo) -> list[int]:
        source = info.data.get("source_type")
        if source == "ohlcv" and not value:
            raise ValueError("timeframes required when source_type == 'ohlcv'")
        if source not in (None, "ohlcv") and value:
            raise ValueError(f"timeframes must be empty when source_type == {source!r}")
        return value


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class OHLCVBar(BaseModel):
    """An OHLCV bar for a single symbol and time interval.

    Frozen (immutable) after construction.
    """

    model_config = {"frozen": True}

    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval: str = "D1"

    @property
    def midpoint(self) -> float:
        """Mid-price: (high + low) / 2."""
        return (self.high + self.low) / 2.0


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class OrderRecord(BaseModel):
    """Execution audit DTO for one order row.

    ``orders`` is a live/paper operational table only; backtest/research/sweep
    audit detail is persisted as Parquet artifacts in the execution lakehouse.
    Order audit lineage is stored through ``strategy_version_id``,
    optional ``chain_id``, and the adapter-owned ``tag`` field.

    ``broker_metadata`` holds at most two keys: ``rejection``, why a live order
    was rejected, and ``magic_number``, only on a row that an earlier version
    saved. It is ``None`` for every backtest order.
    """

    order_id: UUID
    timestamp: datetime
    symbol: str
    direction: str
    quantity: float
    order_type: str
    limit_price: float | None = None
    status: str
    session_id: UUID | None = None
    strategy_version_id: UUID
    chain_id: str | None = None
    tag: str
    price: float | None = None
    stop_loss: float | None = None
    client_order_id: str | None = None
    broker_order_id: str | None = None
    broker_metadata: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class FillRecord(BaseModel):
    """Execution audit DTO for one live/paper operational fill row.

    PostgreSQL ``fills`` rows are session-scoped live/paper records through
    their ``orders.id`` FK. Backtest/research/sweep fill audit detail is
    persisted as execution lakehouse artifacts read through
    BacktestResultRepository.
    """

    fill_id: UUID
    order_id: UUID
    timestamp: datetime
    fill_price: float
    quantity: float
    commission: float
    slippage_bps: float
    financing_fee: float = 0.0  # The broker's financing on the deal; always 0 in backtests and paper
    broker_fill_id: str | None = None
    filled_at: datetime | None = None


class EquityCurvePoint(BaseModel):
    """Single point-in-time data point in the backtest equity curve."""

    timestamp: datetime
    equity: float
    cash: float
    position_value: float


class TradingStatistics(BaseModel):
    """Canonical container for backtest trading metrics.

    All fields are nullable so that non-finite values (e.g. profit factor
    when there are no losing trades) serialize as JSON ``null`` rather than
    ``NaN`` or ``Infinity``.  Top-level ``BacktestResult`` scalar fields are
    derived compatibility projections sourced from this container where
    available.

    Extended metrics (optional, nullable) are drawn from legacy trade-result
    analysis and may be omitted when not computed.
    """

    # Core metrics
    total_pnl: float | None = None
    sharpe_ratio: float | None = None
    max_drawdown: float | None = None
    profit_factor: float | None = None
    win_rate: float | None = None
    total_trades: int | None = None

    # Extended legacy metrics (all optional and nullable)
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    total_profit: float | None = None
    total_loss: float | None = None
    average_win: float | None = None
    average_loss: float | None = None
    max_win: float | None = None
    max_loss: float | None = None
    expectancy: float | None = None
    consecutive_wins: int | None = None
    consecutive_losses: int | None = None
    max_win_streak: int | None = None
    max_loss_streak: int | None = None
    average_trade_duration_seconds: float | None = None
    profit_per_day: float | None = None

    @model_validator(mode="after")
    def _reject_non_finite(self) -> TradingStatistics:
        for name in (
            "total_pnl",
            "sharpe_ratio",
            "max_drawdown",
            "profit_factor",
            "win_rate",
            "sortino_ratio",
            "calmar_ratio",
            "total_profit",
            "total_loss",
            "average_win",
            "average_loss",
            "max_win",
            "max_loss",
            "expectancy",
            "average_trade_duration_seconds",
            "profit_per_day",
        ):
            value = getattr(self, name)
            if value is not None and (math.isnan(value) or math.isinf(value)):
                raise ValueError(f"TradingStatistics.{name} must be finite or null, got {value}")
        return self


RUN_SETTINGS_SCHEMA_VERSION = 1



class RunSettings(BaseModel):
    """What a persisted run used, saved with its result.

    Only ``schema_version`` is required, so records written by an earlier
    release keep reading as fields are added. A change to a field's meaning
    bumps ``schema_version``. ``fill_sim_config`` and ``risk_profile_snapshot``
    state what the run resolved; ``fill_applied`` and ``risk_applied`` state
    whether it used them, which only the platform stack does.
    """

    schema_version: int
    parameters: dict[str, Any] | None = None
    parameter_source: Literal["strategy_version", "sweep_combo"] | None = None
    strategy_config: dict[str, Any] | None = None
    bar_source: Literal["dataset_file", "data_query"] | None = None
    fill_sim_config: dict[str, Any] | None = None
    fill_sim_source: Literal["request", "risk_profile", "platform_default"] | None = None
    fill_applied: bool | None = None
    use_fill_simulator: bool | None = None
    use_ml: bool | None = None
    risk_profile_snapshot: dict[str, Any] | None = None
    risk_applied: bool | None = None


class BacktestResult(BaseModel):
    """Complete result record for one backtest run.

    Platform-stack runs emit full platform audit rows. Simplified runs may emit
    lightweight synthetic audit DTOs, but they are not promotion-grade platform
    audit trails.
    """

    run_id: UUID | None = None
    mode: Literal["simulation", "research", "sweep", "backtrader"]
    promotion_grade: bool
    total_pnl: float
    sharpe_ratio: float
    max_drawdown: float
    profit_factor: float | None = None
    win_rate: float
    total_trades: int
    initial_cash: float
    symbol: str
    interval: str
    start_date: datetime
    end_date: datetime
    use_platform_portfolio: bool = False
    bindings: VersionBindings
    trading_statistics: TradingStatistics | None = None
    orders: list[OrderRecord] | None = None

    @model_validator(mode="after")
    def _reject_non_finite_scalars(self) -> BacktestResult:
        for name in ("total_pnl", "sharpe_ratio", "max_drawdown", "profit_factor", "win_rate"):
            value = getattr(self, name)
            if value is not None and (math.isnan(value) or math.isinf(value)):
                raise ValueError(f"BacktestResult.{name} must be finite or null, got {value}")
        return self

    fills: list[FillRecord] | None = None
    equity_curve: list[EquityCurvePoint] | None = None
    artifact_uri: str | None = None
    artifact_manifest: dict[str, Any] | None = None
    sweep_metadata: dict[str, Any] | None = None
    run_settings: RunSettings | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    duration_seconds: float = 0.0


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class OrderIntent(BaseModel):
    """An instruction to the execution engine to place an order.

    Frozen (immutable) after construction. Invariants:
    - quantity must be > 0
    - direction must be "BUY" or "SELL"
    - stop_loss, when set, must be a finite price > 0
    - no field other than those declared; an unlisted field is refused

    The symbol and timestamp must also match the bar the decision belongs to; execution checks that with
    ``require_intents_fit_bar()``, since the intent alone does not know its bar.
    """

    model_config = {"frozen": True, "extra": "forbid"}

    intent_id: UUID = Field(default_factory=uuid7)
    timestamp: datetime
    symbol: str
    direction: str  # "BUY" | "SELL"
    quantity: float
    order_type: str = "MARKET"
    limit_price: float | None = None
    reason: str = ""
    stop_loss: float | None = None
    strategy_version: str | None = None
    tag: str
    chain_id: str | None = None
    metadata: dict[str, Any] | None = None

    @field_validator("tag")
    @classmethod
    def _validate_tag(cls, value: str) -> str:
        return validate_tag(value)

    @model_validator(mode="after")
    def _validate_invariants(self) -> OrderIntent:
        if self.quantity <= 0:
            raise ValueError(f"quantity must be > 0, got {self.quantity}")
        if self.direction not in ("BUY", "SELL"):
            raise ValueError(f"direction must be 'BUY' or 'SELL', got '{self.direction}'")
        if not self.symbol:
            raise ValueError("symbol must not be empty")
        if self.order_type not in ("MARKET", "LIMIT"):
            raise ValueError(f"order_type must be MARKET|LIMIT, got '{self.order_type}'")
        if self.order_type == "LIMIT" and self.limit_price is None:
            raise ValueError(f"limit_price is required for order_type={self.order_type!r}")
        if not self.reason:
            raise ValueError("reason must not be empty (required for audit trail)")

        if self.stop_loss is not None and not (math.isfinite(self.stop_loss) and self.stop_loss > 0):
            raise ValueError(f"stop_loss must be a finite price > 0 when set, got {self.stop_loss}")
        return self


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)




def require_intents_fit_bar(intents: Iterable[OrderIntent], bar: OHLCVBar) -> list[OrderIntent]:
    """Return *intents* as a list, or raise ``ValueError`` when one does not belong to *bar*.

    A naive timestamp is read as UTC, the platform's time zone, on either side.
    """
    checked = list(intents)
    for intent in checked:
        if intent.symbol != bar.symbol:
            raise ValueError(
                f"OrderIntent symbol {intent.symbol!r} does not match the symbol of the bar it was decided on "
                f"({bar.symbol!r})"
            )
        if _as_utc(intent.timestamp) != _as_utc(bar.timestamp):
            raise ValueError(
                f"OrderIntent timestamp {intent.timestamp.isoformat()} does not equal the timestamp of the bar it was "
                f"decided on ({bar.timestamp.isoformat()})"
            )
    return checked


def stamp_execution_lineage(
    intent: OrderIntent,
    strategy_version: str,
    chain_id: str | None = None,
) -> OrderIntent:
    """Stamp execution-owned lineage fields onto an adapter-emitted order intent."""
    normalized_strategy_version = _normalize_uuid_text(
        strategy_version,
        field_name="strategy_version",
    )
    normalized_chain_id = None
    if chain_id is not None:
        normalized_chain_id = _normalize_non_empty_text(chain_id, field_name="chain_id")

    if intent.strategy_version is not None and intent.strategy_version != normalized_strategy_version:
        raise ValueError("OrderIntent.strategy_version is execution-owned and cannot be pre-stamped")
    if intent.chain_id is not None and intent.chain_id != normalized_chain_id:
        raise ValueError("OrderIntent.chain_id is execution-owned and cannot be pre-stamped")

    return intent.model_copy(
        update={
            "strategy_version": normalized_strategy_version,
            "chain_id": normalized_chain_id,
        }
    )


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class PositionBucketKey(BaseModel):
    """Structured bucket key for portfolio attribution and position lookup."""

    model_config = {"frozen": True}

    symbol: str
    strategy_version: str
    tag: str
    chain_id: str | None = None

    @field_validator("symbol", "strategy_version")
    @classmethod
    def _validate_required_text(cls, value: str, info: Any) -> str:
        return _normalize_non_empty_text(value, field_name=str(info.field_name))

    @field_validator("tag")
    @classmethod
    def _validate_bucket_tag(cls, value: str) -> str:
        return validate_tag(value)

    @field_validator("chain_id")
    @classmethod
    def _validate_optional_chain_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_non_empty_text(value, field_name="chain_id")


class PositionSnapshot(BaseModel):
    """Immutable snapshot of a single open position."""

    model_config = {"frozen": True}

    symbol: str
    quantity: float
    avg_entry_price: float
    unrealized_pnl: float
    realized_pnl: float
    strategy_version: str
    chain_id: str | None = None
    tag: str

    def bucket_key(self) -> PositionBucketKey:
        """Return the structured key used to partition this position."""
        return PositionBucketKey(
            symbol=self.symbol,
            strategy_version=self.strategy_version,
            chain_id=self.chain_id,
            tag=self.tag,
        )


class WorkingOrderSnapshot(BaseModel):
    """Immutable snapshot of a non-terminal working order."""

    model_config = {"frozen": True}

    order_id: str
    symbol: str
    direction: str
    quantity: float
    filled_quantity: float
    leaves_quantity: float
    order_type: str
    status: str
    submitted_at: datetime
    strategy_version: str
    chain_id: str | None = None
    limit_price: float | None = None
    tag: str


IntentDisposition = Literal[
    "FILLED",
    "NO_FILL",
    "SUBMITTED",
    "RISK_REJECTED",
    "RISK_REDUCED",
    "BROKER_REJECTED",
]


class IntentOutcome(BaseModel):
    """Disposition of a processed order intent."""

    model_config = {"frozen": True}

    intent_id: UUID
    symbol: str
    direction: str
    quantity: float
    disposition: IntentDisposition
    adjusted_quantity: float | None = None
    reason: str = ""
    fill_price: float | None = None
    order_id: str | None = None


class FillSnapshot(BaseModel):
    """Immutable snapshot of a recent fill event."""

    model_config = {"frozen": True}

    order_id: str
    symbol: str
    direction: str
    quantity: float
    fill_price: float
    commission: float
    occurred_at: datetime
    strategy_version: str
    chain_id: str | None = None
    slippage_bps: float | None = None
    tag: str


class PortfolioState(BaseModel):
    """Immutable snapshot of the full portfolio at a point in time."""

    model_config = {"frozen": True}

    cash: float
    equity: float
    positions: list[PositionSnapshot]
    timestamp: datetime
    working_orders: list[WorkingOrderSnapshot] = Field(default_factory=list)
    last_intents_outcome: list[IntentOutcome] = Field(default_factory=list)
    recent_fills: list[FillSnapshot] = Field(default_factory=list)

    def get_position(
        self,
        symbol_or_bucket_key: str | PositionBucketKey,
        tag: str | None = None,
        *,
        strategy_version: str | None = None,
        chain_id: str | None = None,
    ) -> PositionSnapshot | None:
        """Return the position matching a structured bucket key, or None."""
        if isinstance(symbol_or_bucket_key, PositionBucketKey):
            bucket_key = symbol_or_bucket_key
        else:
            if strategy_version is None or tag is None:
                raise ValueError("strategy_version and tag are required for position lookup")
            bucket_key = PositionBucketKey(
                symbol=symbol_or_bucket_key,
                strategy_version=strategy_version,
                chain_id=chain_id,
                tag=tag,
            )

        for pos in self.positions:
            if pos.bucket_key() == bucket_key:
                return pos
        return None

    @property
    def is_flat(self) -> bool:
        """True when there are no open positions."""
        return all(pos.quantity == 0 for pos in self.positions)

    def has_working_order(self, symbol: str, direction: str | None = None) -> bool:
        """Return True if a non-terminal working order exists for symbol/direction."""
        return any(
            order.symbol == symbol and (direction is None or order.direction == direction)
            for order in self.working_orders
        )

    def get_working_orders(self, symbol: str | None = None) -> list[WorkingOrderSnapshot]:
        """Return working orders, optionally filtered by symbol."""
        if symbol is None:
            return list(self.working_orders)
        return [order for order in self.working_orders if order.symbol == symbol]


@dataclass
class Trade:
    """Record of a completed (opened + closed) position."""

    trade_id: str
    symbol: str
    direction: str
    size: float
    entry_price: float
    exit_price: float
    pnl: float
    commission: float
    opened_at: datetime
    closed_at: datetime
    strategy_version: str
    tag: str
    chain_id: str | None = None
    financing_fee: float = 0.0  # Total financing of the trade; always 0 in backtests and paper


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class SchemaValidationResult:
    """Result of a model/feature schema compatibility check."""

    compatible: bool
    missing_features: list[str]
    extra_features: list[str]

    @property
    def summary(self) -> str:
        """Human-readable summary of the validation result."""
        if self.compatible:
            return "Schema compatible."
        parts = []
        if self.missing_features:
            parts.append(f"Missing: {self.missing_features}")
        if self.extra_features:
            parts.append(f"Extra: {self.extra_features}")
        return "Schema incompatible. " + "; ".join(parts)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class RiskDecision(StrEnum):
    """Outcome of an order risk evaluation."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REDUCED = "REDUCED"


@dataclass
class CheckOrderResponse:
    """Response from the RiskEngine for a single OrderIntent."""

    decision: RiskDecision
    original_quantity: float
    adjusted_quantity: float
    reason: str
    violated_rules: list[str]

    @property
    def is_approved(self) -> bool:
        """True if the decision allows the trade (APPROVED or REDUCED)."""
        return self.decision in (RiskDecision.APPROVED, RiskDecision.REDUCED)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


_FillCost = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class FillSimConfig(BaseModel):
    """Configuration for the fill simulator (spread, slippage, commission).

    The three costs are finite and at least 0, ``commission_per_lot`` is at most 1e9, ``lot_size`` is finite and at
    least 1e-8, and the spread and slippage together stay below 10000 basis points, the whole price of a sale.
    """

    model_config = ConfigDict(extra="forbid")

    spread_bps: _FillCost = 10.0
    slippage_bps: _FillCost = 5.0
    # A fill pays quantity / lot_size * commission_per_lot, so these two bounds cap it at 1e17 per unit traded.
    commission_per_lot: Annotated[_FillCost, Field(le=1e9)] = 7.0
    lot_size: Annotated[float, Field(ge=1e-8, allow_inf_nan=False)] = 100_000.0
    market_impact_model: str | None = None  # Pro only
    market_impact_params: dict[str, Any] | None = None  # Pro only

    @model_validator(mode="after")
    def _check_total_price_cost(self) -> Self:
        if self.spread_bps + self.slippage_bps >= 10_000:
            raise ValueError("spread_bps + slippage_bps must be below 10000")
        return self


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class FillResult:
    """Result of executing an order through the fill simulator or broker."""

    fill_price: float
    quantity: float
    direction: str
    commission: float
    spread_cost_bps: float
    slippage_cost_bps: float
    timestamp: datetime
    order_id: str | None = None
    financing_fee: float = 0.0  # The deal's financing in account currency; always 0 in backtests and paper


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class PredictionOutput:
    """Output from a ModelRuntime.predict() call.

    output_type determines which result fields are populated:
    - 'classification': predicted_class, probabilities, confidence
    - 'regression':     predicted_value, confidence
    - 'multi_output':   predicted_values, confidence

    Invariants:
    - model_version must be non-empty
    - 'classification' requires predicted_class and probabilities
    - 'regression' requires predicted_value
    - 'multi_output' requires predicted_values
    """

    output_type: Literal["classification", "regression", "multi_output"]
    predicted_class: int | None = None
    probabilities: dict[int, float] | None = None
    predicted_value: float | None = None
    predicted_values: list[float] | None = None
    raw_output: np.ndarray[Any, np.dtype[Any]] | dict[str, Any] | None = field(default=None)
    confidence: float = 1.0
    model_version: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.model_version:
            raise ValueError("model_version must not be empty")
        if self.output_type == "classification":
            if self.predicted_class is None:
                raise ValueError("classification output requires predicted_class")
            if self.probabilities is None:
                raise ValueError("classification output requires probabilities")
        elif self.output_type == "regression":
            if self.predicted_value is None:
                raise ValueError("regression output requires predicted_value")
        elif self.output_type == "multi_output":
            if self.predicted_values is None:
                raise ValueError("multi_output requires predicted_values")

    def with_execution_lineage(
        self,
        model_version_id: str | UUID,
        *,
        model_version: str | None = None,
        timestamp: datetime | None = None,
    ) -> PredictionOutput:
        """Return a copy stamped with execution-owned model lineage."""
        model_id = str(model_version_id)
        metadata = dict(self.metadata or {})
        metadata["model_version_id"] = model_id

        raw_output = self.raw_output
        if isinstance(raw_output, dict):
            raw_output = dict(raw_output)
            raw_output["model_version_id"] = model_id

        return replace(
            self,
            model_version=model_version or model_id,
            timestamp=timestamp or self.timestamp,
            metadata=metadata,
            raw_output=raw_output,
        )


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class RuleSignal:
    """Signal emitted by a RuleEngine evaluation."""

    direction: str  # "BUY" | "SELL" | "HOLD"
    strength: float  # [0.0, 1.0]
    rule_name: str
    metadata: dict[str, Any] | None = None


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class VersionBindings(BaseModel):
    """Record of the artifact versions bound to an execution.

    Holds the bound IDs plus, for a promotion-grade run, the whole-file
    SHA-256 hashes verified before dispatch and, for non-platform strategies,
    the defining module's source SHA-256 recorded by the backtest process.
    The hashes are null on every other run, so a non-null hash always means
    "verified at this run". Does not store resolved objects or
    parameter_timeline (those are runtime-derived).
    """

    strategy_version_id: UUID | None = None
    model_version_ids: list[UUID] = Field(default_factory=list)
    dataset_version_id: UUID | None = None
    feature_set_version_id: UUID | None = None
    val_dataset_version_id: UUID | None = None
    val_feature_set_version_id: UUID | None = None
    risk_profile_id: UUID | None = None

    dataset_hash: str | None = None
    feature_hash: str | None = None
    model_hashes: dict[str, str] | None = None
    strategy_source_hash: str | None = None

    def is_fully_bound(self) -> bool:
        """Return True when all 5 promotion-grade binding IDs are set."""
        return (
            self.strategy_version_id is not None
            and len(self.model_version_ids) > 0
            and self.dataset_version_id is not None
            and self.feature_set_version_id is not None
            and self.risk_profile_id is not None
        )

    def is_rule_bound(self) -> bool:
        """Return True when rule-based promotion bindings are set."""
        return (
            self.strategy_version_id is not None
            and self.feature_set_version_id is not None
            and self.risk_profile_id is not None
        )


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class ExecutionConfig(BaseModel):
    """Configuration for a single backtest or research execution run.

    Strategy selection is resolved by ExecutionRouter: exact strategy_version_id
    lookup first, strategy_name active-version lookup second, conflict if both
    selectors resolve to different strategy versions, and missing-selector error
    if neither selector is supplied.

    Sweep requests may omit parameter_search_space when the resolved strategy
    adapter provides a non-empty get_optimizable_params() fallback.
    """

    mode: Literal["simulation", "research", "sweep", "backtrader"] = "simulation"
    promotion_grade: bool = False
    use_ml: bool = True
    use_fill_simulator: bool = True
    use_platform_portfolio: bool = False
    strategy_version_id: UUID | None = None
    strategy_name: str | None = None
    model_version_ids: list[str] = Field(default_factory=list)
    model_version_id: UUID | None = None
    symbol: str = "EURUSD"
    interval: str = "D1"
    start_date: datetime | None = None
    end_date: datetime | None = None
    dataset_version_id: UUID | None = None
    feature_set_version_id: UUID | None = None
    initial_cash: float | None = None
    optimizer_class: str | None = None
    parameter_search_space: dict[str, Any] | None = None
    risk_profile_id: UUID | None = None
    fill_sim_config: FillSimConfig | None = None
    sweep_parent_run_id: UUID | None = None

    @model_validator(mode="after")
    def _validate_model_version_conflict(self) -> ExecutionConfig:
        if self.model_version_id is not None and len(self.model_version_ids) > 0:
            raise ValueError("Use either model_version_id (single) or model_version_ids (list), not both.")
        if not self.use_ml and (self.model_version_id is not None or len(self.model_version_ids) > 0):
            raise ValueError("use_ml=False rejects explicit model_version_id/model_version_ids selectors.")
        return self

    @model_validator(mode="after")
    def _validate_platform_stack_fill_simulator(self) -> ExecutionConfig:
        if self.use_platform_portfolio and not self.use_fill_simulator:
            raise ValueError("use_platform_portfolio=True requires use_fill_simulator=True")
        return self

    def has_strategy_selector(self) -> bool:
        """Return whether the request includes a strategy selector."""
        return self.strategy_version_id is not None or self.strategy_name is not None

    def strategy_selector_kind(self) -> str:
        """Return the selector path ExecutionRouter should use."""
        if self.strategy_version_id is not None:
            return "strategy_version_id"
        if self.strategy_name is not None:
            return "strategy_name"
        return "missing"


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class ResolvedBindings:
    """Execution-scoped enrichment of VersionBindings.

    Carries fully-resolved artifact objects needed by execution engines.
    Never persisted directly.
    """


    ids: VersionBindings
    strategy_version: StrategyVersion
    model_versions: list[ModelArtifact]
    risk_profile: RiskProfile
    fill_sim_config: FillSimConfig
    parameter_timeline: ParameterTimeline
    initial_cash: float
    dataset_version: DatasetVersion | None = None
    feature_set_version: FeatureSetVersion | None = None
    feature_config: dict[str, Any] | None = None
    feature_lookback: int = 0
    snapshot_bars: list[OHLCVBar] | None = None
    snapshot_features: dict[datetime, dict[str, Any]] | None = None
    risk_profile_snapshot: dict[str, Any] | None = None
    fill_sim_config_snapshot: dict[str, Any] | None = None
    run_settings: RunSettings | None = None


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class CreateDeploymentChainSchema(BaseModel):
    """Per-chain request item for atomic deployment creation.

    ``params_revision`` names the strategy version's parameter revision the chain trades.
    It is required when the current values differ from the validated run.
    """

    strategy_version_id: UUID
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    params_revision: int | None = Field(default=None, ge=0)


class CreateDeploymentSchema(BaseModel):
    """Request schema for creating a new live/paper deployment.

    ``mode`` is required: a request that omits it fails validation instead of
    starting live trading. ``params_revision`` belongs to the single-chain shorthand;
    with ``chains`` it is named per chain.
    """

    strategy_version_id: UUID | None = None
    mode: Literal["live", "paper"]
    broker: str | None = None
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    params_revision: int | None = Field(default=None, ge=0)
    fill_sim_config: FillSimConfig | None = None
    chains: list[CreateDeploymentChainSchema] | None = None

    @model_validator(mode="after")
    def _validate_creation_style(self) -> CreateDeploymentSchema:
        uses_single_chain_shorthand = self.strategy_version_id is not None
        uses_chain_list = self.chains is not None

        if uses_chain_list and not self.chains:
            raise ValueError("chains must not be empty when provided")
        if uses_single_chain_shorthand == uses_chain_list:
            raise ValueError("provide exactly one of strategy_version_id or chains")
        if uses_chain_list and self.initial_cash is not None:
            raise ValueError("initial_cash must be specified per chain when chains is provided")
        if uses_chain_list and self.params_revision is not None:
            raise ValueError("params_revision must be specified per chain when chains is provided")
        return self


MISSING_DEPLOYMENT_MODE = "deployment config names neither mode nor deployment_type"


def deployment_mode(source: Any) -> str:
    """Return the runtime mode that a deployment config or stored deployment row names.

    ``mode`` is read first, then a stored row's ``deployment_type``. When neither is
    present this raises ``ValueError``; a missing mode never selects live trading.
    """
    for key in ("mode", "deployment_type"):
        value = source.get(key) if isinstance(source, dict) else getattr(source, key, None)
        if value is not None:
            return str(value)
    raise ValueError(MISSING_DEPLOYMENT_MODE)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


class AddChainSchema(BaseModel):
    """Request schema for adding a chain to an existing deployment.

    ``params_revision`` names the parameter revision the chain trades. It is required
    when the strategy version's current values differ from the validated run.
    """

    strategy_version_id: UUID
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    params_revision: int | None = Field(default=None, ge=0)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------



def aware_datetime_or_none(value: object) -> datetime | None:
    """Return *value*, a date-time or its ISO text, when it carries a time zone; ``None`` for anything else."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    return value if isinstance(value, datetime) and value.utcoffset() is not None else None


class ModelConfigJson(BaseModel):
    """JSON-serialisable model configuration stored in the Registry."""

    model_name: str
    version_tag: str
    framework: str  # "tensorflow" | "pytorch"
    model_file: str
    model_class: str | None = None
    feature_list: list[str]
    window_size: int
    n_features: int
    input_dims: list[int]
    output_type: str
    output_dims: list[int]
    n_classes: int | None = None
    class_mapping: dict[int, str] | None = None
    output_range: tuple[float, float] | None = None
    feature_names: list[str] | None = None
    interval: str | None = Field(default=None, description="The bar interval the model was trained on.")
    training_feeds: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict,
        description=(
            "Dataset version ID to the provenance that version records: the feed facts of the ingestions behind it."
        ),
    )
    training_range_start: datetime | None = Field(
        default=None, description="First bar of the feature file the model was trained on; null when none is recorded."
    )
    training_range_end: datetime | None = Field(
        default=None, description="Last bar of the feature file the model was trained on; null when none is recorded."
    )
    trainer_val_start: datetime | None = Field(
        default=None, description="First bar of the slice of the training split passed to the trainer as val_data."
    )
    training_dataset_version_ids: list[str] = Field(default_factory=list)
    training_feature_set_version_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Lineage-only Feature Registry version IDs; execution resolves feature configuration and lookback "
            "from Feature Registry definitions."
        ),
    )
    label_columns: list[str] | None = None
    training_label_set_version_ids: list[str] = Field(
        default_factory=list,
        description="Lineage-only label set version IDs the model was trained and validated on.",
    )
    training_defaults_applied: dict[str, Any] | None = None
    extras: dict[str, Any] | None = None


    @field_validator("training_range_start", "training_range_end", "trainer_val_start", mode="before")
    @classmethod
    def _read_aware_time_or_none(cls, value: object) -> datetime | None:
        return aware_datetime_or_none(value)

    @model_validator(mode="after")
    def _validate_dims_consistency(self) -> ModelConfigJson:
        expected_input_dims = [self.window_size, self.n_features]
        if self.input_dims != expected_input_dims:
            raise ValueError(
                f"input_dims {self.input_dims} must equal [window_size, n_features] = {expected_input_dims}"
            )
        if self.n_features != len(self.feature_list):
            raise ValueError(f"n_features ({self.n_features}) must equal len(feature_list) ({len(self.feature_list)})")
        if self.output_type == "classification" and self.n_classes is None:
            raise ValueError("n_classes is required when output_type is 'classification'")
        if self.output_type == "classification":
            if not self.class_mapping:
                raise ValueError("class_mapping is required when output_type is 'classification'")
            if set(self.class_mapping) != set(range(self.n_classes or 0)):
                raise ValueError(
                    f"class_mapping keys {sorted(self.class_mapping)} must be exactly 0 … n_classes - 1 "
                    f"(n_classes = {self.n_classes})"
                )
        elif self.output_type == "regression":
            if self.output_dims != [1]:
                raise ValueError(f"output_dims {self.output_dims} must equal [1] when output_type is 'regression'")
        elif self.output_type == "multi_output" and (len(self.output_dims) != 1 or self.output_dims[0] < 2):
            raise ValueError(
                f"output_dims {self.output_dims} must be [M] with M >= 2 when output_type is 'multi_output'"
            )
        return self
