# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Extension registry for the Cadlag open-core extension system."""



from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from typing import Any

import structlog
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from cadlag_ce.core.exceptions import LicenseEntitlementError, LicenseValidationError
from cadlag_ce.core.extension_manifest import ExtensionManifest
from cadlag_ce.core.license_guards import LicenseEntitlementGuard, UnavailableLicenseEntitlementGuard

logger = structlog.get_logger(__name__)

_EXTENSION_GROUPS: tuple[str, ...] = (
    "cadlag.execution",
    "cadlag.data",
    "cadlag.pipeline",
    "cadlag.models",
    "cadlag.strategies",
    "cadlag.order_adapters",
    "cadlag.promotion",
)

_SDK_PACKAGE_NAME = "cadlag-sdk"
_CE_PACKAGE_NAME = "cadlag-ce"
_PLATFORM_EXTENSION_DISTRIBUTIONS: frozenset[str] = frozenset({"cadlag-pro"})


@dataclass(frozen=True)
class CadlagEntryPoint:
    """Entry point plus the distribution that owns it, when known."""

    group: str
    name: str
    entry_point: Any
    distribution: str | None


def _get_package_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def _is_compatible(constraint: str, version: str) -> bool:
    try:
        spec = SpecifierSet(constraint)
        return spec.contains(Version(version), prereleases=True)
    except (InvalidSpecifier, Exception):
        return False


def _entry_point_distribution_name(entry_point: Any) -> str | None:
    dist = getattr(entry_point, "dist", None)
    metadata = getattr(dist, "metadata", None)
    if metadata is None:
        return None
    name = metadata.get("Name") if hasattr(metadata, "get") else None
    if not isinstance(name, str):
        return None
    return canonicalize_name(name)


def iter_cadlag_entry_points_with_distribution() -> tuple[CadlagEntryPoint, ...]:
    """Return Cadlag entry points with normalized distribution ownership."""

    entries: list[CadlagEntryPoint] = []
    for group in _EXTENSION_GROUPS:
        for entry_point in importlib.metadata.entry_points(group=group):
            entries.append(
                CadlagEntryPoint(
                    group=group,
                    name=entry_point.name,
                    entry_point=entry_point,
                    distribution=_entry_point_distribution_name(entry_point),
                ),
            )
    return tuple(entries)


class ExtensionRegistry:
    """Discovers and manages Cadlag platform extensions at startup."""

    def __init__(self) -> None:
        self._extensions: dict[tuple[str, str], Any] = {}
        self._manifests: list[ExtensionManifest] = []
        self._capabilities: set[str] = set()
        self._manifest_states: dict[str, str] = {}
        self._platform_manifests_by_distribution: dict[str, ExtensionManifest] = {}
        self._license_guard: LicenseEntitlementGuard | None = None

    def discover(self) -> None:
        """Scan all Cadlag entry point groups and load eligible providers."""

        sdk_version = _get_package_version(_SDK_PACKAGE_NAME)
        ce_version = _get_package_version(_CE_PACKAGE_NAME)
        entries = iter_cadlag_entry_points_with_distribution()
        preloaded_plain: dict[tuple[str, str], Any] = {}
        skipped_duplicate_keys: set[tuple[str, str]] = set()
        seen_keys: set[tuple[str, str]] = set()

        for entry in entries:
            key = (entry.group, entry.name)
            if key in seen_keys:
                skipped_duplicate_keys.add(key)
                logger.warning("extension_entry_point_duplicate", group=entry.group, name=entry.name)
                continue
            seen_keys.add(key)

            if not self._should_probe_manifest(entry):
                continue

            try:
                loaded = entry.entry_point.load()
                if (
                    entry.distribution in _PLATFORM_EXTENSION_DISTRIBUTIONS
                    and entry.name == "manifest"
                    and callable(loaded)
                ):
                    loaded = loaded()
            except (LicenseValidationError, LicenseEntitlementError):
                if entry.distribution is not None:
                    self._manifest_states[entry.distribution] = "license_failed"
                logger.warning("extension_manifest_license_failed", group=entry.group, name=entry.name, exc_info=True)
                continue
            except Exception:
                if entry.distribution in _PLATFORM_EXTENSION_DISTRIBUTIONS or entry.name == "manifest":
                    owner = entry.distribution or f"{entry.group}:{entry.name}"
                    self._manifest_states[owner] = "manifest_invalid"
                    logger.warning("extension_manifest_invalid", group=entry.group, name=entry.name, exc_info=True)
                else:
                    logger.warning("extension_load_failed", group=entry.group, name=entry.name, exc_info=True)
                continue

            if isinstance(loaded, ExtensionManifest):
                self._register_manifest_entry(entry, loaded, sdk_version=sdk_version, ce_version=ce_version)
            elif (
                entry.name == "manifest"
                and entry.distribution not in _PLATFORM_EXTENSION_DISTRIBUTIONS
                and callable(loaded)
            ):
                preloaded_plain[key] = loaded
            elif entry.distribution in _PLATFORM_EXTENSION_DISTRIBUTIONS or entry.name == "manifest":
                owner = entry.distribution or f"{entry.group}:{entry.name}"
                self._manifest_states[owner] = "manifest_invalid"
                logger.warning("extension_manifest_invalid", group=entry.group, name=entry.name)
            else:
                preloaded_plain[key] = loaded

        for entry in entries:
            key = (entry.group, entry.name)
            if key in skipped_duplicate_keys or key in self._extensions:
                continue

            if self._distribution_is_blocked(entry.distribution):
                continue

            if entry.name == "license_guard":
                self._load_license_guard(entry, preloaded_plain)
                continue

            manifest = self._platform_manifest_for(entry.distribution)
            if manifest is not None and not self._provider_allowed_by_manifest(entry, manifest):
                continue

            loaded = preloaded_plain.pop(key, None)
            if loaded is None:
                try:
                    loaded = entry.entry_point.load()
                except Exception:
                    logger.warning("extension_load_failed", group=entry.group, name=entry.name, exc_info=True)
                    continue

            if isinstance(loaded, ExtensionManifest):
                continue

            self._extensions[key] = loaded
            logger.info(
                "extension_provider_registered",
                group=entry.group,
                name=entry.name,
                provider_type=type(loaded).__name__,
            )

    def has(self, group: str, name: str) -> bool:
        """Return true if an entry point is registered under group/name."""

        return (group, name) in self._extensions

    def get(self, group: str, name: str, default: Any = None) -> Any:
        """Return the loaded entry point or default if absent."""

        return self._extensions.get((group, name), default)

    def has_capability(self, key: str) -> bool:
        """Return true if any loaded extension provides key."""

        return key in self._capabilities

    def get_license_guard(self) -> LicenseEntitlementGuard:
        """Return the discovered license guard or the CE unavailable fallback."""

        return self._license_guard or UnavailableLicenseEntitlementGuard()

    def manifest_states(self) -> dict[str, str]:
        """Return manifest discovery states keyed by distribution name."""

        return dict(self._manifest_states)

    def _should_probe_manifest(self, entry: CadlagEntryPoint) -> bool:
        if entry.distribution in _PLATFORM_EXTENSION_DISTRIBUTIONS:
            return entry.name == "manifest"
        return entry.name == "manifest" or entry.distribution is None

    def _register_manifest_entry(
        self,
        entry: CadlagEntryPoint,
        manifest: ExtensionManifest,
        *,
        sdk_version: str,
        ce_version: str,
    ) -> None:
        owner = entry.distribution or canonicalize_name(manifest.name)
        existing = self._platform_manifests_by_distribution.get(owner)
        if existing is not None:
            if existing is manifest:
                self._extensions[(entry.group, entry.name)] = manifest
            return

        if any(current.name == manifest.name and current is not manifest for current in self._manifests):
            logger.warning("extension_manifest_duplicate", extension=manifest.name)
            self._manifest_states[owner] = "manifest_invalid"
            return

        if not _is_compatible(manifest.sdk_version_constraint, sdk_version):
            logger.warning(
                "extension_manifest_sdk_incompatible",
                extension=manifest.name,
                constraint=manifest.sdk_version_constraint,
                sdk_version=sdk_version,
            )
            self._manifest_states[owner] = "sdk_incompatible"
            return

        if not _is_compatible(manifest.ce_version_constraint, ce_version):
            logger.warning(
                "extension_manifest_ce_incompatible",
                extension=manifest.name,
                constraint=manifest.ce_version_constraint,
                ce_version=ce_version,
            )
            self._manifest_states[owner] = "ce_incompatible"
            return

        self._extensions[(entry.group, entry.name)] = manifest
        self._manifests.append(manifest)
        self._capabilities.update(manifest.capabilities)
        self._manifest_states[owner] = "loaded"
        self._platform_manifests_by_distribution[owner] = manifest
        logger.info(
            "extension_loaded",
            extension=manifest.name,
            version=manifest.version,
            capabilities=manifest.capabilities,
        )

    def _distribution_is_blocked(self, distribution: str | None) -> bool:
        if distribution is None:
            return False
        state = self._manifest_states.get(distribution)
        return state is not None and state != "loaded"

    def _platform_manifest_for(self, distribution: str | None) -> ExtensionManifest | None:
        if distribution is None:
            return None
        return self._platform_manifests_by_distribution.get(distribution)

    def _provider_allowed_by_manifest(self, entry: CadlagEntryPoint, manifest: ExtensionManifest) -> bool:
        provider_key = f"{entry.group}:{entry.name}"
        required_capabilities = manifest.provider_capabilities.get(provider_key)
        if required_capabilities is None:
            logger.warning("extension_provider_not_declared", group=entry.group, name=entry.name)
            return False
        if not required_capabilities <= frozenset(manifest.capabilities):
            logger.warning(
                "extension_provider_capability_missing",
                group=entry.group,
                name=entry.name,
                required=sorted(required_capabilities),
            )
            return False
        return True

    def _load_license_guard(
        self,
        entry: CadlagEntryPoint,
        preloaded_plain: dict[tuple[str, str], Any],
    ) -> None:
        if entry.distribution is None or self._manifest_states.get(entry.distribution) != "loaded":
            return

        key = (entry.group, entry.name)
        loaded = preloaded_plain.pop(key, None)
        if loaded is None:
            try:
                loaded = entry.entry_point.load()
            except Exception:
                logger.warning("extension_license_guard_load_failed", group=entry.group, name=entry.name, exc_info=True)
                return

        guard = loaded() if isinstance(loaded, type) else loaded
        if isinstance(guard, LicenseEntitlementGuard):
            self._license_guard = guard
        else:
            logger.warning("extension_license_guard_invalid", group=entry.group, name=entry.name)


__all__ = [
    "CadlagEntryPoint",
    "ExtensionRegistry",
    "iter_cadlag_entry_points_with_distribution",
]
