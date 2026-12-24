# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Whole-file SHA-256 hashing and integrity checks for bound artifact files."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.exceptions import InvalidBindingError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from cadlag_ce.core.domain import VersionBindings

__all__ = [
    "CHUNK_SIZE",
    "RESET_HINT",
    "STRATEGY_SOURCE_REMEDY",
    "ArtifactHashes",
    "compare_recorded_hashes",
    "dataset_file",
    "feature_file",
    "hash_file",
    "is_sha256_hex",
    "model_file",
    "registered_hashes",
    "verify_artifact_files",
    "verify_strategy_source_hash",
]

CHUNK_SIZE = 1024 * 1024
DATASET_FILE_NAME = "data.parquet"
FEATURE_FILE_NAME = "features.parquet"
RESET_HINT = "Register a new version, or reset the database, which removes all data."
STRATEGY_SOURCE_REMEDY = "Restore the strategy file, or validate the edited code with a new promotion-grade backtest."
_HEX_DIGITS = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class ArtifactHashes:
    """Hashes of one bound artifact set: dataset, feature set, and models keyed by model version ID."""

    dataset_hash: str
    feature_hash: str
    model_hashes: dict[str, str] = field(default_factory=dict)


def hash_file(path: str | Path) -> str:
    """Return the SHA-256 of a file's bytes, read in fixed-size chunks.

    Any read error propagates, so a partial read never yields a digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_file(storage_uri: str | None) -> Path:
    """Return the file a dataset version's ``storage_uri`` names; a directory holds ``data.parquet``."""
    return _resolve(storage_uri, DATASET_FILE_NAME)


def feature_file(storage_uri: str | None) -> Path:
    """Return the file a feature-set version's ``storage_uri`` names; a directory holds ``features.parquet``."""
    return _resolve(storage_uri, FEATURE_FILE_NAME)


def model_file(model_path: str, file_name: str | None) -> Path:
    """Return a model's artifact file, ``model_path/model_file``."""
    if not file_name:
        raise FileNotFoundError(f"model under {model_path!r} names no model_file")
    return Path(model_path) / file_name


def _resolve(storage_uri: str | None, default_name: str) -> Path:
    if not storage_uri:
        raise FileNotFoundError("artifact has no storage_uri")
    path = Path(storage_uri)
    return path / default_name if path.is_dir() else path


def registered_hashes(dataset: Any, feature: Any, models: Sequence[Any]) -> ArtifactHashes:
    """Return the hashes the registry stored for a bound artifact set.

    Raises:
        InvalidBindingError: When any artifact has no stored hash.
    """
    return ArtifactHashes(
        dataset_hash=_stored("dataset version", dataset.id, dataset.content_hash),
        feature_hash=_stored("feature set version", feature.id, feature.content_hash),
        model_hashes={
            str(model.id): _stored("model", model.version_tag, getattr(model, "model_hash", None)) for model in models
        },
    )


def verify_artifact_files(dataset: Any, feature: Any, models: Sequence[Any]) -> ArtifactHashes:
    """Hash every bound file and compare it with its registered hash.

    Blocking: async callers run it through ``asyncio.to_thread``.

    Returns:
        The verified hashes, equal to the registered values.

    Raises:
        InvalidBindingError: When a stored hash is missing, or a file is missing,
            unreadable, or no longer matches its registered hash.
    """
    expected = registered_hashes(dataset, feature, models)
    _check_file("dataset version", dataset.id, expected.dataset_hash, lambda: dataset_file(dataset.storage_uri))
    _check_file("feature set version", feature.id, expected.feature_hash, lambda: feature_file(feature.storage_uri))
    for model in models:
        _check_file(
            "model",
            model.version_tag,
            expected.model_hashes[str(model.id)],
            _model_locator(model.model_path, model.model_file),
        )
    return expected


def _model_locator(model_path: str, file_name: str | None) -> Callable[[], Path]:
    return lambda: model_file(model_path, file_name)


def compare_recorded_hashes(recorded: VersionBindings, current: Mapping[str, Any]) -> str | None:
    """Return why a run's recorded hashes differ from the registry's current values, or ``None`` on a match.

    ``current`` holds ``dataset_hash``, ``feature_hash`` and ``model_hashes``
    (model version ID to hash); a ``None`` value means the registry stores no hash.
    """
    if recorded.dataset_hash is None or recorded.feature_hash is None or recorded.model_hashes is None:
        return "the run has no recorded artifact hashes. " + RESET_HINT
    if current.get("dataset_hash") is None:
        return "the bound dataset version has no stored hash. " + RESET_HINT
    if current.get("feature_hash") is None:
        return "the bound feature set version has no stored hash. " + RESET_HINT
    model_hashes = dict(current.get("model_hashes") or {})
    for model_id, value in model_hashes.items():
        if value is None:
            return f"bound model {model_id} has no stored hash. " + RESET_HINT
    if recorded.dataset_hash != current["dataset_hash"]:
        return "the dataset version's hash differs from the one the run recorded"
    if recorded.feature_hash != current["feature_hash"]:
        return "the feature set version's hash differs from the one the run recorded"
    if recorded.model_hashes != model_hashes:
        return "a bound model's hash differs from the one the run recorded"
    return None


def is_sha256_hex(value: object) -> bool:
    """Return whether *value* is a 64-character lowercase hexadecimal SHA-256 digest."""
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_DIGITS for ch in value)


def verify_strategy_source_hash(
    *,
    module_name: str,
    recorded_hash: str,
    run_id: object,
    current_hash: str | None,
    source_path: str | None,
) -> None:
    """Compare a strategy module's current source SHA-256 with the validated run's recorded digest.

    Raises:
        InvalidBindingError: When no readable ``.py`` source is available or the digest differs.
    """
    if current_hash is None:
        raise InvalidBindingError(
            f"validated run {run_id} cannot start: strategy module '{module_name}' has no readable .py source "
            f"to verify against recorded SHA-256 {recorded_hash}. {STRATEGY_SOURCE_REMEDY}"
        )
    if current_hash != recorded_hash:
        location = f" ({source_path})" if source_path else ""
        raise InvalidBindingError(
            f"validated run {run_id} cannot start: strategy module '{module_name}'{location} "
            f"has SHA-256 {current_hash}, which differs from the validated run's recorded SHA-256 {recorded_hash}. "
            f"{STRATEGY_SOURCE_REMEDY}"
        )


def _stored(label: str, identity: object, value: str | None) -> str:
    if not value:
        raise InvalidBindingError(f"{label} {identity} has no stored hash. {RESET_HINT}")
    return value


def _check_file(label: str, identity: object, expected: str, locate: Callable[[], Path]) -> None:
    try:
        path = locate()
        actual = hash_file(path)
    except OSError as exc:
        raise InvalidBindingError(f"{label} {identity} file cannot be read: {exc}") from exc
    if actual != expected:
        raise InvalidBindingError(f"{label} {identity} file {path} no longer matches its registered hash")
