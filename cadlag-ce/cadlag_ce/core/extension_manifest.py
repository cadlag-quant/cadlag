# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Extension manifest dataclass for the Cadlag open-core extension system."""



from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


def _empty_provider_capabilities() -> Mapping[str, frozenset[str]]:
    return MappingProxyType({})


@dataclass(frozen=True)
class ExtensionManifest:
    """Metadata every extension package must expose.

    Platform extension packages (e.g., cadlag-pro) declare an
    ``ExtensionManifest`` via a ``cadlag.*`` entry point group.
    The ``ExtensionRegistry`` collects these at startup to build
    the capability map.
    """

    name: str
    version: str
    capabilities: list[str] = field(default_factory=list)
    sdk_version_constraint: str = ">=1.0,<2.0"
    ce_version_constraint: str = ">=0.0.0.dev0,<2.0"
    entry_point_group: str = ""
    provider_capabilities: Mapping[str, frozenset[str]] = field(default_factory=_empty_provider_capabilities)

    def __post_init__(self) -> None:
        provider_capabilities = {key: frozenset(value) for key, value in self.provider_capabilities.items()}
        object.__setattr__(self, "capabilities", list(self.capabilities))
        object.__setattr__(self, "provider_capabilities", MappingProxyType(provider_capabilities))
