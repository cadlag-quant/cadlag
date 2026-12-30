# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Phantom broker configuration: synthesis, session, account, and instrument settings."""

from __future__ import annotations

import re
from datetime import date, time
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from cadlag_ce.core.config import BrokerConfig


class PhantomSessionConfig:
    """Session calendar configuration for a single instrument.

    Controls which timestamps are valid bar timestamps based on
    trading session rules (always-on, FX 24x5, equities RTH).
    """

    # Deliberately kept as a plain Python class to avoid Pydantic overhead
    # at construction time — hundreds of instruments may be configured.
    # PhantomBrokerConfig uses Pydantic and does validation at the top level.

    def __init__(
        self,
        mode: Literal["always_on", "fx_24x5", "equities_rth"] = "always_on",
        timezone: str | None = None,
        rth_open: time = time(9, 30),
        rth_close: time = time(16, 0),
        holidays: list[date] | None = None,
    ) -> None:
        if timezone is not None:
            from zoneinfo import ZoneInfo

            try:
                ZoneInfo(timezone)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid IANA timezone in session config: {timezone!r}") from exc
        self.mode = mode
        self.timezone = timezone
        self.rth_open = rth_open
        self.rth_close = rth_close
        self.holidays: list[date] = holidays or []

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhantomSessionConfig:
        """Construct from a plain dict (e.g., from YAML deserialization)."""
        mode = data.get("mode", "always_on")
        timezone = data.get("timezone")
        holidays_raw = data.get("holidays", [])
        holidays: list[date] = [date.fromisoformat(str(h)) if not isinstance(h, date) else h for h in holidays_raw]
        rth_open_raw = data.get("rth_open", time(9, 30))
        rth_close_raw = data.get("rth_close", time(16, 0))
        rth_open = time.fromisoformat(str(rth_open_raw)) if isinstance(rth_open_raw, str) else rth_open_raw
        rth_close = time.fromisoformat(str(rth_close_raw)) if isinstance(rth_close_raw, str) else rth_close_raw
        return cls(
            mode=mode,
            timezone=timezone,
            rth_open=rth_open,
            rth_close=rth_close,
            holidays=holidays,
        )


class PhantomInstrumentConfig:
    """Per-instrument synthesis parameters and economics for Phantom.

    Carries all parameters needed for GBM + jump-diffusion synthesis
    (drift, volatility, jump parameters), session rules, and per-fill
    commission/margin economics.
    """

    def __init__(
        self,
        symbol: str,
        asset_class: str = "forex",
        start_price: float = 1.0,
        drift: float = 0.0,
        volatility: float = 0.1,
        jump_intensity: float = 0.0,
        jump_mean: float = 0.0,
        jump_std: float = 0.0,
        price_increment: float = 0.00001,
        lot_size: float = 100000.0,
        commission_rate: float = 0.0,
        commission_per_lot: float = 0.0,
        margin_rate: float = 1.0,
        session: PhantomSessionConfig | None = None,
    ) -> None:
        if commission_rate < 0.0 or commission_rate > 1.0:
            raise ValueError(f"commission_rate must be in [0.0, 1.0], got {commission_rate}")
        if commission_per_lot < 0.0:
            raise ValueError(f"commission_per_lot must be >= 0.0, got {commission_per_lot}")
        if margin_rate <= 0.0 or margin_rate > 1.0:
            raise ValueError(f"margin_rate must be in (0.0, 1.0], got {margin_rate}")

        self.symbol = symbol
        self.asset_class = asset_class
        self.start_price = start_price
        self.drift = drift
        self.volatility = volatility
        self.jump_intensity = jump_intensity
        self.jump_mean = jump_mean
        self.jump_std = jump_std
        self.price_increment = price_increment
        self.lot_size = lot_size
        self.commission_rate = commission_rate
        self.commission_per_lot = commission_per_lot
        self.margin_rate = margin_rate
        self.session: PhantomSessionConfig = session or PhantomSessionConfig()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhantomInstrumentConfig:
        """Construct from a plain dict (e.g., from YAML deserialization)."""
        session_raw = data.get("session", {})
        session = (
            PhantomSessionConfig.from_dict(session_raw) if isinstance(session_raw, dict) else PhantomSessionConfig()
        )
        return cls(
            symbol=data["symbol"],
            asset_class=data.get("asset_class", "forex"),
            start_price=float(data.get("start_price", 1.0)),
            drift=float(data.get("drift", 0.0)),
            volatility=float(data.get("volatility", 0.1)),
            jump_intensity=float(data.get("jump_intensity", 0.0)),
            jump_mean=float(data.get("jump_mean", 0.0)),
            jump_std=float(data.get("jump_std", 0.0)),
            price_increment=float(data.get("price_increment", 0.00001)),
            lot_size=float(data.get("lot_size", 100000.0)),
            commission_rate=float(data.get("commission_rate", 0.0)),
            commission_per_lot=float(data.get("commission_per_lot", 0.0)),
            margin_rate=float(data.get("margin_rate", 1.0)),
            session=session,
        )


class PhantomBrokerConfig(BrokerConfig):
    """Full configuration for the Phantom in-process synthetic broker.

    Controls replay behavior, account seeding, and per-instrument synthesis
    parameters. Used by PhantomDataGateway and PhantomOrderGateway.
    """

    # Phantom keeps the base field's default; only its description differs.
    server_timezone: str = Field(
        default="UTC",
        description=(
            "Startup checks the broker server clock format. Phantom does not read this key during replay. "
            "Its bars are in UTC, with trading hours from each instrument's `session`."
        ),
    )

    # --- Synthesis / replay ---
    seed: int = Field(
        default=42,
        description="Seed of the synthetic prices: the same seed and instrument settings give the same bars.",
    )
    timezone: str = Field(
        default="UTC",
        description=(
            "IANA time zone of an `equities_rth` instrument's trading hours when its `session` names none. "
            "`always_on` and `fx_24x5` sessions do not read it."
        ),
    )
    replay_mode: Literal["as_fast_as_possible", "accelerated", "realtime"] = Field(
        default="as_fast_as_possible",
        description=(
            "How fast a bar stream runs: `as_fast_as_possible` waits for no bar, `accelerated` waits a bar's length "
            "divided by `speedup`, and `realtime` a bar's full length. A request for past bars never waits."
        ),
    )
    speedup: float = Field(
        default=1.0,
        description=(
            "How many times faster than real time an `accelerated` bar stream runs; a value below 0.001 counts as "
            "0.001. Other replay modes do not read it."
        ),
    )

    # --- Test switches ---
    drop_submit_response: bool = Field(
        default=False,
        description=(
            "Test switch, off in normal use. When on, Phantom keeps each order it is sent and then reports a lost "
            "connection instead of answering."
        ),
    )

    # --- Account / fund settings ---
    account_id: str = Field(
        default="phantom-001", description="ID of the Phantom account, which a live session records when it starts."
    )
    initial_balance: float = Field(
        default=100_000.0,
        description=(
            "Balance, equity and free margin the account starts with at each server start, in `currency`; above 0."
        ),
    )
    currency: str = Field(
        default="USD",
        description="Three-letter uppercase currency code, such as `USD`, of the account and of every instrument.",
    )
    leverage: int = Field(
        default=1,
        description=(
            "Leverage the account reports, 1 or more. Phantom does not use it: the margin a position holds comes "
            "from its instrument's `margin_rate`."
        ),
    )

    # --- Instruments ---
    instruments: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Instruments the broker lists and makes bars for, one mapping each. An entry needs `symbol` and may set "
            "`asset_class`, `start_price`, `drift`, `volatility`, `jump_intensity`, `jump_mean`, `jump_std`, "
            "`price_increment`, `lot_size`, `commission_rate`, `commission_per_lot`, `margin_rate` and `session`, "
            "which takes `mode` (`always_on`, `fx_24x5` or `equities_rth`), `timezone`, `rth_open`, `rth_close` "
            "and `holidays`."
        ),
    )

    # Resolved instrument configs (populated after validation)
    _instrument_configs: list[PhantomInstrumentConfig] = []  # noqa: RUF012

    model_config = {"extra": "ignore"}  # noqa: RUF012

    @field_validator("timezone")
    @classmethod
    def _validate_phantom_timezone(cls, v: str) -> str:
        from zoneinfo import ZoneInfo

        try:
            ZoneInfo(v)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {v!r}") from exc
        return v

    @field_validator("initial_balance")
    @classmethod
    def _validate_initial_balance(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"initial_balance must be > 0, got {v}")
        return v

    @field_validator("leverage")
    @classmethod
    def _validate_leverage(cls, v: int) -> int:
        if v < 1:
            raise ValueError(f"leverage must be >= 1, got {v}")
        return v

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError(f"currency must be a 3-letter uppercase ISO code, got {v!r}")
        return v

    @model_validator(mode="after")
    def _build_instrument_configs(self) -> PhantomBrokerConfig:
        """Build typed PhantomInstrumentConfig objects from the raw dict list."""
        configs: list[PhantomInstrumentConfig] = []
        for raw in self.instruments:
            inst = PhantomInstrumentConfig.from_dict(raw)
            # Apply the parent timezone to sessions that don't override it
            if inst.session.timezone is None:
                inst.session.timezone = self.timezone
            configs.append(inst)
        object.__setattr__(self, "_instrument_configs", configs)
        return self

    def get_instrument_configs(self) -> list[PhantomInstrumentConfig]:
        """Return the resolved list of PhantomInstrumentConfig objects."""
        return list(self._instrument_configs)
