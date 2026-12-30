# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""
Cadlag CE — Behavioral Contract Protocols

Defines all runtime-checkable Protocol classes that form the behavioral
contracts for the Cadlag execution layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping, Sequence
    from datetime import datetime
    from uuid import UUID

    import numpy as np
    import polars as pl

    from cadlag_ce.core.broker_types import (
        BrokerAccountInfo,
        BrokerBar,
        BrokerBarQuery,
        BrokerDeal,
        BrokerInstrument,
        BrokerOrder,
        BrokerOrderCheckResult,
        BrokerOrderRequest,
        BrokerOrderResult,
        BrokerPosition,
        BrokerPriceSnapshot,
        DataSubscription,
        GatewayCapabilities,
        GatewayHealthStatus,
        InstrumentFilter,
    )
    from cadlag_ce.core.domain import (
        FillResult,
        OHLCVBar,
        OrderIntent,
        PortfolioState,
        PositionSnapshot,
        PredictionOutput,
        RuleSignal,
        SchemaValidationResult,
        Trade,
        VersionBindings,
    )

__all__ = [
    "AdapterContext",
    "ArtifactManifest",
    "BarSource",
    "CompositeRuntime",
    "DataGateway",
    "DatasetFamilies",
    "EnsembleStrategy",
    "ExperimentCallback",
    "InputShaper",
    "ModelRuntime",
    "OrderFSM",
    "OrderGateway",
    "ParameterTimeline",
    "PortfolioAccounting",
    "RuleEngine",
    "StrategyAdapter",
    "TrainerInterface",
    "TrainingResult",
    "VersionBinding",
]

# ---------------------------------------------------------------------------
# Helper types — defined before protocols that reference them
# ---------------------------------------------------------------------------


@dataclass
class TrainingResult:
    """Result returned by TrainerInterface.fit()."""

    epochs_completed: int
    final_train_loss: float
    final_val_loss: float
    best_epoch: int
    best_val_loss: float
    history: dict[str, list[float]]
    duration_seconds: float


@dataclass
class ArtifactManifest:
    """Returned by TrainerInterface.save() — describes the saved artifact.

    ``output_dims`` gives the output tensor shape: ``[3]`` for a 3-class
    classifier, ``[1]`` for a regressor, or ``[M]`` for multi-output where
    ``M`` is the number of label columns.
    """

    filename: str
    framework: str
    output_dims: list[int]
    feature_names: list[str]
    config_json: dict[str, Any]
    extra_files: list[str] | None = None


# ---------------------------------------------------------------------------
# ModelRuntime Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class ModelRuntime(Protocol):
    """Runtime contract for ML model execution.

    Each concrete runtime wraps a framework-specific model file and
    handles load/predict/unload.
    """

    CAPABILITY_KEY: str = "model_runtime"

    def load(self, model_version: Any, device: str = "cpu") -> None:
        """Load model artifact from disk into memory on the given device.

        Raises FileNotFoundError if artifact file is missing.
        Raises FrameworkMismatchError if framework tag mismatches.
        """
        ...

    def validate_schema(self, feature_schema: dict[str, Any]) -> SchemaValidationResult:
        """Check that the loaded model's input schema is compatible with feature_schema.

        Returns SchemaValidationResult; never raises on mismatch.
        """
        ...

    def predict(self, features: np.ndarray[Any, np.dtype[Any]] | Sequence[float]) -> PredictionOutput:
        """Run inference for a single sample.

        Input shape: (window_size, n_features) when window_size > 1,
        or (n_features,) / Sequence[float] when window_size == 1.
        The implementation adds the batch dimension internally.

        Raises ValueError on shape or output-type mismatch.
        """
        ...

    def predict_batch(self, features: np.ndarray[Any, np.dtype[Any]], batch_size: int = 32) -> list[PredictionOutput]:
        """Run inference over a batch of samples.

        Default implementation loops over predict(); concrete runtimes
        may override for efficiency.
        """
        return [self.predict(features[i]) for i in range(len(features))]

    @property
    def is_loaded(self) -> bool:
        """True after a successful load(), False before or after unload."""
        ...

    @property
    def input_signature(self) -> dict[str, Any]:
        """Describes expected input: shape, dtype, feature ordering."""
        ...

    @property
    def output_signature(self) -> dict[str, Any]:
        """Describes model output: output_type, dims, class mapping."""
        ...


# ---------------------------------------------------------------------------
# RuleEngine Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class RuleEngine(Protocol):
    """Contract for indicator/rule-based signal generation.

    Called by execution engine and optimizer loops only; StrategyAdapter
    implementations receive already-evaluated RuleSignal values.
    """

    CAPABILITY_KEY: str = "rule_engine"

    def load(self, config: dict[str, Any]) -> None:
        """Initialise the engine with the rule configuration dict."""
        ...

    def evaluate(self, features: Mapping[str, float], bar: OHLCVBar) -> RuleSignal:
        """Evaluate rules for the current bar and named feature values.

        Returns a RuleSignal with direction, strength, and rule_name.
        """
        ...


# ---------------------------------------------------------------------------
# InputShaper Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class InputShaper(Protocol):
    """Shapes raw feature data into numpy arrays for training/inference.

    Shape rules:
    - window_size > 1: X shape (n_samples, window_size, n_features)
    - window_size == 1: X shape (n_samples, n_features)

    Training runs in its own process, so a custom shaper reaches a framework trainer there only if its
    class defines the optional class method ``from_model_config(model_config)``, which returns a shaper
    that shapes as the instance the server holds does. The class must be importable by its module and
    name. A custom shaper without it fails such a training run, naming the class; the default shaper
    is never used in its place.
    """

    CAPABILITY_KEY: str = "input_shaper"

    def shape_training_data(
        self, df: pl.DataFrame, model_config: dict[str, Any]
    ) -> tuple[np.ndarray[Any, np.dtype[Any]], np.ndarray[Any, np.dtype[Any]]]:
        """Produce (X, y) arrays for training from a feature DataFrame."""
        ...

    def shape_inference_input(
        self, feature_buffer: list[dict[str, Any]], model_config: dict[str, Any]
    ) -> np.ndarray[Any, np.dtype[Any]]:
        """Shape a rolling feature buffer into a single inference input array."""
        ...

    def shape_batch(
        self, df: pl.DataFrame, model_config: dict[str, Any]
    ) -> tuple[np.ndarray[Any, np.dtype[Any]], list[datetime]]:
        """Produce (X, timestamps) arrays for batch inference or backtest replay."""
        ...


# ---------------------------------------------------------------------------
# Strategy Adapter
# ---------------------------------------------------------------------------



@dataclass
class AdapterContext:
    """Runtime context provided to StrategyAdapter.on_init().

    timeframes are platform string intervals supplied after registry
    integer-minute timeframes have been converted at the execution boundary.
    """

    symbol: str
    timeframes: list[str]
    parameter_timeline: ParameterTimeline
    initial_cash: float = 100_000.0
    session_id: str = ""
    strategy_config: dict[str, Any] = field(default_factory=dict)

    def get_params(self, timestamp: datetime) -> dict[str, Any]:
        """Resolve the active parameter set for the given timestamp."""
        return self.parameter_timeline.resolve(timestamp)



@runtime_checkable
class StrategyAdapter(Protocol):
    """Contract for translating model predictions / rule signals into OrderIntents."""

    CAPABILITY_KEY: str = "strategy_adapter"

    def on_init(self, context: AdapterContext) -> None:
        """Called once at session start to configure the adapter."""
        ...

    def on_prediction(
        self,
        prediction: PredictionOutput,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Translate a model prediction into zero or more OrderIntents.

        MUST NOT open new positions if confidence < threshold.
        MAY close existing positions regardless of confidence.
        """
        ...

    def on_rule_signal(
        self,
        signal: RuleSignal,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Translate an already-evaluated rule signal into zero or more OrderIntents."""
        ...

    def on_bar_without_prediction(
        self,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Called when a bar arrives but no prediction is available.

        MUST NOT open new positions. MAY close existing positions.
        """
        ...

    def get_optimizable_params(self) -> dict[str, list[Any]]:
        """Return adapter-declared sweep parameters when the request omits them."""
        ...


# ---------------------------------------------------------------------------
# Trainer Interface Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class TrainerInterface(Protocol):
    """Contract for ML model training pipelines."""

    CAPABILITY_KEY: str = "trainer_interface"

    def configure(self, config: dict[str, Any]) -> None:
        """Receive training config (epochs, batch_size, learning_rate, feature_columns,
        label_columns (always a list, in label schema order), label_schema,
        window_size, output_dims, device). Called once before training.

        ``checkpoint_dir`` is not a key the platform sets. It is a training hyperparameter: it is
        in ``config`` unchanged only when the training request's hyperparameters carry it.
        """
        ...

    def build_model(self) -> None:
        """Construct the model architecture (call after configure())."""
        ...

    def fit(
        self,
        train_data: pl.DataFrame,
        val_data: pl.DataFrame,
        callbacks: list[Any] | None = None,
    ) -> TrainingResult:
        """Train the model and return a TrainingResult summary."""
        ...

    def save(self, artifact_dir: str) -> ArtifactManifest:
        """Persist model weights and metadata; return an ArtifactManifest."""
        ...

    def load(self, artifact_dir: str) -> None:
        """Load model weights from a previously saved artifact directory."""
        ...


# ---------------------------------------------------------------------------
# Parameter Timeline Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class ParameterTimeline(Protocol):
    """Time-varying strategy parameter resolution.

    Resolves a strategy version's parameters, a plain mapping or a dated
    schedule, with bisect-left change-point resolution.
    """

    CAPABILITY_KEY: str = "parameter_timeline"

    def resolve(self, timestamp: datetime) -> dict[str, Any]:
        """Return the active parameter set for the given timestamp.

        Change points use inclusive-start semantics (bisect_left).
        Before all periods: use earliest params and log a WARNING.
        After last period: use last params (persists indefinitely).
        """
        ...

    def get_change_points(self) -> list[datetime]:
        """Return all timestamps at which the active parameter set changes."""
        ...

    @property
    def start_date(self) -> datetime | None:
        """Earliest timestamp for which parameters are defined. None if empty."""
        ...

    @property
    def end_date(self) -> datetime | None:
        """Latest timestamp for which parameters are defined. None if empty."""
        ...


# ---------------------------------------------------------------------------
# Order FSM Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class OrderFSM(Protocol):
    """State-transition enforcement interface for the Order Finite State Machine.

    Invariants:
    - Monotonic (no backward transitions)
    - Terminal states are final, except that a cancelled order becomes filled by a late fill
    - Every transition is audited
    """

    CAPABILITY_KEY: str = "order_fsm"

    def transition(
        self,
        current: str,
        target: str,
        order_id: str,
        audit_callback: Callable[[str, str, str], None] | None = None,
        *,
        late_fill: bool = False,
    ) -> str:
        """Apply a state transition and return the new state.

        Raises InvalidTransitionError if the transition is not in
        VALID_TRANSITIONS. CANCELLED moves to FILLED only with ``late_fill``.
        Invokes audit_callback(order_id, current, target) when provided.
        """
        ...

    def is_terminal(self, state: str) -> bool:
        """Return True if state is a terminal (FILLED, CANCELLED, REJECTED, EXPIRED)."""
        ...

    def validate_transition(self, current: str, target: str, *, late_fill: bool = False) -> bool:
        """Return True if ``transition()`` with the same arguments would succeed."""
        ...


# ---------------------------------------------------------------------------
# Portfolio Accounting Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class PortfolioAccounting(Protocol):
    """Accounting invariant enforcement interface for the PortfolioBook.

    Invariants:
    - cash = initial_cash - entry_costs + exit_proceeds - commissions - financing_fees
    - equity = cash + sum(unrealized_pnl)
    """

    CAPABILITY_KEY: str = "portfolio_accounting"

    def process_fill(
        self,
        fill: FillResult,
        order_intent: OrderIntent,
    ) -> None:
        """Apply a fill to the book (open or close position, update cash)."""
        ...

    def snapshot(self) -> PortfolioState:
        """Return an immutable PortfolioState snapshot of the current book."""
        ...

    @property
    def equity(self) -> float:
        """Current equity: cash + sum of unrealized PnL across all positions."""
        ...

    def close_position(
        self,
        symbol: str,
        fill: FillResult,
        order_intent: OrderIntent,
    ) -> Trade:
        """Close an open position and record it in trade_history.

        Returns the resulting Trade record.
        """
        ...

    @property
    def trade_history(self) -> list[Trade]:
        """Ordered list of completed (closed) Trade records."""
        ...


# ---------------------------------------------------------------------------
# Dataset Families Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class DatasetFamilies(Protocol):
    """Interface for dataset family versioning and temporal partitioning.

    Invariants:
    - Frozen dataset versions are immutable
    - Version date ranges are monotonically non-decreasing
    """

    CAPABILITY_KEY: str = "dataset_families"

    def is_frozen(self, dataset_version_id: UUID) -> bool:
        """Return True if the dataset version is frozen (immutable)."""
        ...

    def get_schema(self, dataset_version_id: UUID) -> dict[str, Any]:
        """Return the column schema dict for the given dataset version."""
        ...


# ---------------------------------------------------------------------------
# Version Binding Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class VersionBinding(Protocol):
    """Binding validation and schema-compatibility interface.

    Enforcement modes:
    - promotion_grade=False: optional bindings, schema mismatch → warning
    - promotion_grade=True for ML: all 5 IDs mandatory, schema mismatch → error
    - rule-based strict path: strategy + feature-set + risk IDs mandatory; no ML IDs
    """

    CAPABILITY_KEY: str = "version_binding"

    def validate_bindings(
        self,
        bindings: VersionBindings,
        promotion_grade: bool = False,
    ) -> None:
        """Validate that all required binding IDs are present.

        Raises BindingMismatchError in strict mode when IDs are missing.
        Logs a warning in research mode.
        """
        ...

    def validate_rule_bindings(self, bindings: VersionBindings) -> None:
        """Validate rule-based promotion bindings.

        Rule-based strategies have no ML model binding. Feature-set lineage
        supplies the resolved rule feature context, so strict promotion/live
        paths require strategy, feature-set, and risk-profile IDs.
        """
        ...

    def check_schema_compatibility(
        self,
        model_input_features: list[str],
        feature_set_columns: list[str],
    ) -> SchemaValidationResult:
        """Check that model input features are a subset of feature set columns.

        Returns SchemaValidationResult with compatible flag and missing/extra lists.
        """
        ...


# ---------------------------------------------------------------------------
# CompositeRuntime & EnsembleStrategy Protocols
# ---------------------------------------------------------------------------




@runtime_checkable
class CompositeRuntime(Protocol):
    """Multi-model runtime contract for ensemble inference."""

    CAPABILITY_KEY: str = "composite_runtime"

    def load_all(self, model_versions: dict[str, Any], device: str = "cpu") -> None:
        """Load all child model runtimes from the provided artifact map."""
        ...

    def predict(self, features: np.ndarray[Any, np.dtype[Any]]) -> PredictionOutput:
        """Run ensemble inference and return a combined PredictionOutput."""
        ...

    def update_weights(self, weights: dict[str, float]) -> None:
        """Update the ensemble weights for each child model key."""
        ...

    @property
    def is_loaded(self) -> bool:
        """True after a successful load_all()."""
        ...



@runtime_checkable
class EnsembleStrategy(Protocol):
    """Combination strategy for merging multiple PredictionOutput objects.

    All child predictions MUST share the same output_type.
    """

    CAPABILITY_KEY: str = "ensemble_strategy"

    def combine(
        self,
        predictions: dict[str, PredictionOutput],
        weights: dict[str, float],
    ) -> PredictionOutput:
        """Combine child predictions into a single PredictionOutput."""
        ...


# ---------------------------------------------------------------------------
# BarSource Protocol
# ---------------------------------------------------------------------------




@runtime_checkable
class BarSource(Protocol):
    """Async streaming contract for OHLCV bar data delivery."""

    CAPABILITY_KEY: str = "bar_source"

    def subscribe(self, symbol: str, interval: str) -> AsyncIterator[OHLCVBar]:
        """Subscribe to a real-time OHLCV bar stream for symbol/interval."""
        ...

    async def unsubscribe(self, symbol: str) -> None:
        """Cancel the subscription for the given symbol."""
        ...


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------



@runtime_checkable
class DataGateway(Protocol):
    """Broker-facing read-side contract for market data.

    Implementations wrap a specific broker's API and return vendor-neutral
    types from cadlag_ce.core.broker_types.
    """

    CAPABILITY_KEY: str = "data_gateway"

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def health_check(self) -> GatewayHealthStatus: ...

    async def get_instruments(
        self,
        filter: InstrumentFilter | None = None,
    ) -> list[BrokerInstrument]: ...

    async def get_instrument(self, instrument_id: str) -> BrokerInstrument: ...

    async def get_latest_prices(
        self,
        instruments: list[str],
    ) -> list[BrokerPriceSnapshot]: ...

    async def get_bars(self, query: BrokerBarQuery) -> list[BrokerBar]: ...

    async def stream_prices(
        self,
        subscription: DataSubscription,
    ) -> AsyncIterator[BrokerPriceSnapshot]: ...

    async def stream_bars(
        self,
        subscription: DataSubscription,
    ) -> AsyncIterator[BrokerBar]: ...

    def get_capabilities(self) -> GatewayCapabilities: ...


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------



@runtime_checkable
class OrderGateway(Protocol):
    """Broker-facing write-side contract for order execution.

    Implementations wrap a specific broker's order API and return
    vendor-neutral types from cadlag_ce.core.broker_types.
    """

    CAPABILITY_KEY: str = "order_gateway"

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...

    async def submit_order(
        self,
        request: BrokerOrderRequest,
    ) -> BrokerOrderResult: ...

    async def check_order(
        self,
        request: BrokerOrderRequest,
    ) -> BrokerOrderCheckResult: ...

    async def cancel_order(self, broker_order_id: str) -> bool: ...
    async def get_open_orders(self) -> list[BrokerOrder]: ...

    async def resolve_order(self, client_order_id: str, since: datetime) -> BrokerOrder | None:
        """Look up one order by its client order ID, whether open or closed.

        ``since`` is a UTC lower bound on the order history that is read. An order in a final status carries in
        ``filled_quantity`` all that the broker executed for it. Returns ``None`` when the broker has no such
        order. Raises ``BrokerError`` when the broker cannot be asked, or holds two orders under the one ID.
        """
        ...

    async def get_positions(self) -> list[BrokerPosition]: ...

    async def get_deals(
        self,
        from_date: datetime | None = None,
        broker_order_ids: set[str] | None = None,
    ) -> list[BrokerDeal]: ...

    async def get_account(self) -> BrokerAccountInfo: ...


# ---------------------------------------------------------------------------
# ExperimentCallback Protocol
# ---------------------------------------------------------------------------



@runtime_checkable
class ExperimentCallback(Protocol):
    """Synchronous callback contract for experiment lifecycle events.

    A callback in the server captures the running event loop in __init__ and
    schedules async work thread-safely. A trainer runs in its own process and
    gets a callback that reports each call to the server, which writes them to
    the experiment in order. Either way, terminal transitions are idempotent for
    the same terminal state and raise InvalidTransitionError synchronously for
    the opposite terminal state.
    """

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        """Called at the end of each training epoch with metric values.

        Dispatches to ExperimentTracker.log_metric() thread-safely.
        """
        ...

    def on_training_end(self, final_metrics: dict[str, float] | None = None) -> None:
        """Mark the experiment COMPLETED. Idempotent if already COMPLETED."""
        ...

    def on_training_failed(self, error_detail: str) -> None:
        """Mark the experiment FAILED. Idempotent if already FAILED."""
        ...
