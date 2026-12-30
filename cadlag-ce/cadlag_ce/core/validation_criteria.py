# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Names, groups and value ranges of the validation criteria."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

TRADING_CRITERIA: Final[tuple[str, ...]] = (
    "min_sharpe",
    "max_drawdown",
    "min_profit_factor",
    "min_total_trades",
    "min_win_rate",
    "min_total_return",
)
"""The criteria a TRADING report applies."""

CLASS_CRITERIA: Final[tuple[str, ...]] = (
    "min_accuracy",
    "min_f1",
    "min_precision",
    "min_recall",
    "beat_majority_class",
    "max_accuracy",
)
"""The criteria a PREDICTIVE report applies to a class label only."""

FLOAT_CRITERIA: Final[tuple[str, ...]] = (
    "min_r_squared",
    "max_mae",
    "max_rmse",
    "beat_naive_forecast",
    "max_r_squared",
)
"""The criteria a PREDICTIVE report applies to a float label only, to each output of a multi-output model."""

_EVERY_LABEL: Final[tuple[str, ...]] = ("max_overlap_bars",)

PREDICTIVE_CRITERIA: Final[Mapping[str, tuple[str, ...]]] = {
    "classification": CLASS_CRITERIA + _EVERY_LABEL,
    "regression": FLOAT_CRITERIA + _EVERY_LABEL,
    "multi_output": FLOAT_CRITERIA + _EVERY_LABEL,
}
"""The criteria a PREDICTIVE report applies, by the model's output type."""

PREDICTIVE_BLOCK: Final[tuple[str, ...]] = CLASS_CRITERIA + FLOAT_CRITERIA + _EVERY_LABEL
"""Every criterion of a PREDICTIVE report, whatever the output type."""

CRITERIA: Final[tuple[str, ...]] = TRADING_CRITERIA + PREDICTIVE_BLOCK
"""Every validation criterion."""

_SWITCHES: Final = frozenset({"beat_majority_class", "beat_naive_forecast"})


@dataclass(frozen=True)
class _NumberRange:
    rule: str
    low: float = -math.inf
    high: float = math.inf
    below_high: bool = False
    whole: bool = False


_ANY_NUMBER: Final = _NumberRange("must be a finite number")
_UNIT_INTERVAL: Final = _NumberRange("must be a number from 0 to 1", low=0, high=1)
_AT_LEAST_ZERO: Final = _NumberRange("must be a finite number of at least 0", low=0)
_AT_MOST_ONE: Final = _NumberRange("must be a finite number of at most 1", high=1)
_COUNT: Final = _NumberRange("must be an integer of at least 0", low=0, whole=True)

_RANGES: Final[Mapping[str, _NumberRange]] = {
    "min_sharpe": _ANY_NUMBER,
    "max_drawdown": _NumberRange("must be a number of at least 0 and below 1", low=0, high=1, below_high=True),
    "min_profit_factor": _AT_LEAST_ZERO,
    "min_total_trades": _COUNT,
    "min_win_rate": _UNIT_INTERVAL,
    "min_total_return": _ANY_NUMBER,
    "min_accuracy": _UNIT_INTERVAL,
    "min_f1": _UNIT_INTERVAL,
    "min_precision": _UNIT_INTERVAL,
    "min_recall": _UNIT_INTERVAL,
    "max_accuracy": _UNIT_INTERVAL,
    "min_r_squared": _AT_MOST_ONE,
    "max_mae": _AT_LEAST_ZERO,
    "max_rmse": _AT_LEAST_ZERO,
    "max_r_squared": _AT_MOST_ONE,
    "max_overlap_bars": _COUNT,
}


def criterion_problem(name: str, value: object) -> str | None:
    """Return why *value* is not valid for the criterion *name*, or ``None`` when it is.

    ``None`` is valid for every criterion: it switches the criterion off. No value is converted: text, a boolean
    for a number, a number for a switch and ``30.0`` for a count are refused.
    """
    if name not in CRITERIA:
        return "is not a validation criterion"
    if value is None:
        return None
    if name in _SWITCHES:
        return None if isinstance(value, bool) else f"must be true, false or null, got {value!r}"
    allowed = _RANGES[name]
    valid = (
        isinstance(value, int if allowed.whole else int | float)
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
        and allowed.low <= value <= allowed.high
        and not (allowed.below_high and value == allowed.high)
    )
    return None if valid else f"{allowed.rule}, or null, got {value!r}"


def is_valid_criterion(name: str, value: object) -> bool:
    """Return whether *value* is valid for the criterion *name*; ``None``, which switches it off, is."""
    return criterion_problem(name, value) is None


def criteria_problems(values: Mapping[str, object], allowed: Collection[str] = CRITERIA) -> list[tuple[str, str]]:
    """Return each key of *values* that cannot be used, with the reason, in the mapping's key order.

    A key outside *allowed* is refused, and so is ``extras``, which no validation provider reads.
    """
    problems: list[tuple[str, str]] = []
    for key, value in values.items():
        if key == "extras":
            problem: str | None = "is refused: no validation provider reads it"
        elif key not in allowed:
            problem = f"is not one of the criteria {', '.join(allowed)}"
        else:
            problem = criterion_problem(key, value)
        if problem is not None:
            problems.append((key, problem))
    return problems
