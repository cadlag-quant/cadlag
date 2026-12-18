# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Resolve a strategy version's static rule and adapter configuration."""

from __future__ import annotations

from typing import Any

from cadlag_ce.core.exceptions import InvalidBindingError

__all__ = ["adapter_strategy_config", "resolve_strategy_config"]

_METADATA_KEYS: tuple[str, ...] = ("rule_config", "strategy_config", "config_json")


def resolve_strategy_config(strategy_version: Any, feature_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the static config of a strategy version.

    The first source that holds a value wins: ``metadata.rule_config``,
    ``metadata.strategy_config``, ``metadata.config_json``, then
    ``feature_config.extras.rule_config``. The strategy's ``selected_params`` are
    trading parameters and never a source. An empty result means no config was
    declared; there is no default rule, so a rule-based strategy then fails at
    ``RuleEngine.load()``.

    Raises:
        InvalidBindingError: Metadata keys disagree, or one is not a mapping.
    """
    declared = _declared_in_metadata(getattr(strategy_version, "metadata", None))
    if declared:
        first_key, first_value = declared[0]
        for key, value in declared[1:]:
            if value != first_value:
                raise InvalidBindingError(f"strategy metadata keys {first_key!r} and {key!r} declare different configs")
        return dict(first_value)

    extras = (feature_config or {}).get("extras")
    nested = extras.get("rule_config") if isinstance(extras, dict) else None
    return dict(nested) if isinstance(nested, dict) else {}


def adapter_strategy_config(strategy_version: Any, feature_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the ``AdapterContext.strategy_config`` value for a strategy version."""
    return {
        **resolve_strategy_config(strategy_version, feature_config),
        "strategy_version_id": str(strategy_version.id),
    }


def _declared_in_metadata(metadata: object) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(metadata, dict):
        return []
    declared: list[tuple[str, dict[str, Any]]] = []
    for key in _METADATA_KEYS:
        value = metadata.get(key)
        if not value:
            continue
        if not isinstance(value, dict):
            raise InvalidBindingError(f"strategy metadata key {key!r} must be a mapping")
        declared.append((key, value))
    return declared
