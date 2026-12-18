# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""GBM + jump-diffusion bar synthesizer for the Phantom broker."""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cadlag_ce.data.phantom.config import PhantomInstrumentConfig

# ---------------------------------------------------------------------------
# Annualisation constants
# ---------------------------------------------------------------------------

# Trading seconds per year — used to scale GBM Δt to an annualised basis.
# FX / crypto (always-on): 365 calendar days x 24 h x 3 600 s
_FX_SECONDS_PER_YEAR: float = 365 * 24 * 3_600

# Equities: 252 trading days x 6.5 h x 3 600 s
_EQUITY_SECONDS_PER_YEAR: float = 252 * 6.5 * 3_600

# Futures: same convention as equities (most futures products)
_FUTURE_SECONDS_PER_YEAR: float = 252 * 6.5 * 3_600

_SECONDS_PER_YEAR: dict[str, float] = {
    "forex": _FX_SECONDS_PER_YEAR,
    "crypto": _FX_SECONDS_PER_YEAR,
    "equity": _EQUITY_SECONDS_PER_YEAR,
    "future": _FUTURE_SECONDS_PER_YEAR,
    "cfd": _FX_SECONDS_PER_YEAR,
    "commodity": _FX_SECONDS_PER_YEAR,
}


def _annualised_dt(asset_class: str, interval_seconds: int) -> float:
    """Return the GBM time-step Δt in year-fractions for the given asset class."""
    secs = _SECONDS_PER_YEAR.get(asset_class, _FX_SECONDS_PER_YEAR)
    return interval_seconds / secs


def _make_rng(global_seed: int, symbol: str, bar_index: int) -> np.random.Generator:
    """Return a deterministic RNG keyed by (global_seed, symbol, bar_index).

    Bars are reproducible regardless of call order because the seed encodes
    all three identifying arguments.  Uses SHA-256 for cross-process stability
    (Python's built-in hash() is randomized per interpreter start).
    """

    digest = hashlib.sha256(symbol.encode()).digest()
    symbol_hash = int.from_bytes(digest[:4], "little")
    combined = (global_seed * 0x9E3779B9 + symbol_hash * 0x6C62272E + bar_index) & 0xFFFF_FFFF_FFFF_FFFF
    return np.random.default_rng(combined)


class GBMJumpDiffusionGenerator:
    """Synthesize OHLCV bars via GBM + Poisson jump-diffusion.

    Each bar is independent and deterministic: given the same configuration
    and bar_index, the same (open, high, low, close, volume) tuple is always
    produced.  This makes test assertions stable across runs.

    The GBM step::

        close_t = open_t * exp( (mu - sigma**2/2)*dt  +  sigma*sqrt(dt) * Z )

    With jump (Poisson rate lambda per year): if U < lambda*dt, multiply by exp(J)
    where J ~ N(jump_mean, jump_std**2).

    High / low are derived from a Brownian-bridge estimate over the bar's
    interior, bounded to contain both open and close.
    """

    def __init__(self, config: PhantomInstrumentConfig, seed: int) -> None:
        self._config = config
        self._seed = seed

    def generate_bar(
        self, prev_close: float, bar_index: int, interval_seconds: int
    ) -> tuple[float, float, float, float, float]:
        """Synthesize one OHLCV bar.

        Args:
            prev_close: Closing price of the previous bar (or start_price for bar 0).
            bar_index: Zero-based sequential bar index (used for deterministic RNG).
            interval_seconds: Bar duration in seconds (e.g. 60 for M1).

        Returns:
            (open, high, low, close, volume) — all positive; low ≤ open,close ≤ high.
        """
        cfg = self._config
        rng = _make_rng(self._seed, cfg.symbol, bar_index)

        dt = _annualised_dt(cfg.asset_class, interval_seconds)
        mu = cfg.drift
        sigma = cfg.volatility

        # --- Open = previous close ---
        open_price = prev_close

        # --- GBM close ---
        z = rng.standard_normal()
        gbm_return = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z
        close_price = open_price * math.exp(gbm_return)

        # --- Jump ---
        if cfg.jump_intensity > 0.0:
            u = rng.random()
            if u < cfg.jump_intensity * dt:
                j = cfg.jump_mean + cfg.jump_std * rng.standard_normal()
                close_price *= math.exp(j)

        # --- High / low via Brownian bridge ---
        # Use a simple model: extreme = midpoint ± abs(intra-bar diffusion) * expansion.
        # Two independent draws simulate the max and min excursions.
        expansion = sigma * math.sqrt(dt) * abs(rng.standard_normal()) * 0.6
        mid = (open_price + close_price) / 2.0
        upper = mid + abs(open_price - close_price) / 2.0 + abs(open_price) * expansion
        lower = mid - abs(open_price - close_price) / 2.0 - abs(open_price) * expansion

        high = max(open_price, close_price, upper)
        low = min(open_price, close_price, lower)

        # Guard against numerical noise producing low > high
        if low > high:
            low, high = high, low
        if low > min(open_price, close_price):
            low = min(open_price, close_price)
        if high < max(open_price, close_price):
            high = max(open_price, close_price)

        # --- Volume (lognormal) ---
        # Parameters tuned to give a realistic spread; not user-configurable.
        volume = rng.lognormal(mean=7.0, sigma=0.6)

        return open_price, high, low, close_price, volume
