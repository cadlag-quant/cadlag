# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Discovery of installed feature builders and group-key resolution."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from importlib import metadata
from typing import Any, Protocol

from cadlag_sdk.features.base import (
    BaseFeatureBuilder,
    FeatureBuilderConflictError,
    FeatureBuilderNotFoundError,
)

FEATURES_ENTRY_POINT_GROUP = "cadlag.features"


class _EntryPoint(Protocol):
    name: str
    value: str

    def load(self) -> Any: ...


class FeatureBuilderSet:
    """Installed feature builders, keyed by the group-key prefix each one handles."""

    def __init__(
        self,
        builders: Mapping[str, BaseFeatureBuilder],
        *,
        broken_providers: Mapping[str, str] | None = None,
    ) -> None:
        for prefix, builder in builders.items():
            if not isinstance(prefix, str) or not prefix:
                raise ValueError(f"feature builder prefix must be a non-empty string, got {prefix!r}")
            if not isinstance(builder, BaseFeatureBuilder):
                raise TypeError(f"feature builder for prefix {prefix!r} is not a BaseFeatureBuilder")
        self._builders = dict(builders)
        self._broken = dict(broken_providers or {})

    @classmethod
    def from_builders(
        cls,
        builders: Iterable[BaseFeatureBuilder],
        *,
        broken_providers: Mapping[str, str] | None = None,
    ) -> FeatureBuilderSet:
        """Key builders by their declared prefixes.

        Raises:
            FeatureBuilderConflictError: If two builders declare the same prefix.
        """
        by_prefix: dict[str, BaseFeatureBuilder] = {}
        for builder in builders:
            if not builder.prefixes:
                raise ValueError(f"feature builder {type(builder).__name__} declares no prefixes")
            for prefix in builder.prefixes:
                existing = by_prefix.get(prefix)
                if existing is not None and existing is not builder:
                    raise FeatureBuilderConflictError(
                        f"feature builders {type(existing).__name__} and {type(builder).__name__} "
                        f"both declare the prefix {prefix!r}"
                    )
                by_prefix[prefix] = builder
        return cls(by_prefix, broken_providers=broken_providers)

    @property
    def prefixes(self) -> list[str]:
        """Registered prefixes, sorted."""
        return sorted(self._builders)

    @property
    def broken_providers(self) -> dict[str, str]:
        """Providers that could not be loaded, mapped to the reason."""
        return dict(self._broken)

    def resolve(self, group_key: str) -> BaseFeatureBuilder:
        """Return the builder whose prefix is the longest one *group_key* starts with.

        Raises:
            FeatureBuilderNotFoundError: If no prefix matches. The message names
                the group and any provider that failed to load.
        """
        matches = [prefix for prefix in self._builders if group_key.startswith(prefix)]
        if matches:
            return self._builders[max(matches, key=len)]
        message = f"no feature builder registered for group {group_key!r}"
        if self._broken:
            failures = "; ".join(f"{name}: {reason}" for name, reason in sorted(self._broken.items()))
            message += f" (providers that failed to load: {failures})"
        raise FeatureBuilderNotFoundError(message)


def _builders_from_provider(provider: object) -> list[BaseFeatureBuilder]:
    if not callable(provider):
        raise TypeError(f"provider is a {type(provider).__name__}, not a callable returning feature builders")
    produced = provider()
    if isinstance(produced, BaseFeatureBuilder) or not isinstance(produced, Iterable):
        raise TypeError("provider must return an iterable of feature builders")
    builders = list(produced)
    for item in builders:
        if not isinstance(item, BaseFeatureBuilder):
            raise TypeError(f"provider returned a {type(item).__name__}, not a BaseFeatureBuilder")
    return builders


def discover_feature_builders(
    entry_points: Iterable[_EntryPoint] | None = None,
) -> FeatureBuilderSet:
    """Load every ``cadlag.features`` provider and key its builders by prefix.

    A provider that fails to import, or returns something other than builders,
    is skipped; it is named in the error raised for any group that no other
    builder handles.

    Args:
        entry_points: Entry points to load instead of the installed ones.

    Raises:
        FeatureBuilderConflictError: If two builders declare the same prefix.
    """
    if entry_points is None:
        entry_points = metadata.entry_points(group=FEATURES_ENTRY_POINT_GROUP)
    builders: list[BaseFeatureBuilder] = []
    broken: dict[str, str] = {}
    for entry_point in sorted(entry_points, key=lambda entry: entry.name):
        try:
            loaded: Callable[[], object] = entry_point.load()
            builders.extend(_builders_from_provider(loaded))
        except Exception as exc:
            broken[f"{entry_point.name} ({entry_point.value})"] = f"{type(exc).__name__}: {exc}"
    return FeatureBuilderSet.from_builders(builders, broken_providers=broken)


__all__ = [
    "FEATURES_ENTRY_POINT_GROUP",
    "FeatureBuilderSet",
    "discover_feature_builders",
]
