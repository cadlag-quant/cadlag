# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""The manifest of one OHLCV directory: which month files are live, and how they are swapped."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, TypeVar

import structlog

from cadlag_ce.core.exceptions import InvalidRequestError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    import polars as pl

log = structlog.get_logger("data")

MANIFEST_NAME: Final = "_manifest.json"

_FILE_NAME = re.compile(r"^(\d{4}-\d{2})(?:\.(\d+))?\.parquet$")

T = TypeVar("T")


class OhlcvManifestError(RuntimeError):
    """An OHLCV directory is corrupt: it holds files but no manifest, or its manifest or a listed file cannot be used."""


def as_utc(value: datetime) -> datetime:
    """A datetime as UTC-aware; a naive one is read as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


@dataclass(frozen=True)
class PendingRange:
    """A replace range whose QuestDB rows may still differ from Parquet's."""

    replace_start: datetime
    replace_end: datetime
    ingestion_ref: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "replace_start", as_utc(self.replace_start))
        object.__setattr__(self, "replace_end", as_utc(self.replace_end))


@dataclass(frozen=True)
class OhlcvManifest:
    """The live files of a directory, the next file sequence number and the pending ranges."""

    files: tuple[str, ...]
    next_sequence: int
    pending_ranges: tuple[PendingRange, ...]


EMPTY_MANIFEST: Final = OhlcvManifest((), 1, ())


def check_symbol(symbol: str) -> None:
    """Refuse a symbol that is not safe as one path segment of the lakehouse.

    A symbol is the name of a directory, so it must not be empty, ``.`` or ``..``, and must not hold a path
    separator (``/`` or ``\\``) or a control character. A pair such as ``BTC/USDT`` is refused with them.
    Raises ``InvalidRequestError`` naming the symbol.
    """

    if symbol in ("", ".", "..") or any(char in "/\\" or ord(char) < 32 or ord(char) == 127 for char in symbol):
        raise InvalidRequestError(
            f"Invalid symbol {symbol!r}: a symbol is a path segment, so it must not be empty, '.' or '..', "
            "or hold '/', '\\' or a control character"
        )


def ohlcv_directory(root: Path, symbol: str, interval: str) -> Path:
    """The directory of one symbol and interval under a lakehouse root."""
    return root / "ohlcv" / f"symbol={symbol}" / f"interval={interval}"


def file_month(name: str) -> str:
    """The ``YYYY-MM`` month of a data file name."""
    match = _FILE_NAME.match(name)
    if match is None:
        raise OhlcvManifestError(f"not an OHLCV file name: {name!r}")
    return match.group(1)


def file_sequence(name: str) -> int:
    """The sequence number of a data file name; the canonical ``YYYY-MM.parquet`` counts as 0."""
    match = _FILE_NAME.match(name)
    if match is None:
        raise OhlcvManifestError(f"not an OHLCV file name: {name!r}")
    return int(match.group(2)) if match.group(2) else 0


def _read_order(name: str) -> tuple[str, int]:
    return file_month(name), file_sequence(name)


def month_files(manifest: OhlcvManifest, month: str) -> list[str]:
    """The listed files of one month, in read order."""
    return sorted((name for name in manifest.files if file_month(name) == month), key=_read_order)


def listed_paths(directory: Path, manifest: OhlcvManifest) -> list[Path]:
    """The paths of every listed file, in read order (by month, then sequence)."""
    return [directory / name for name in sorted(manifest.files, key=_read_order)]


def compactable_months(manifest: OhlcvManifest, month: str | None = None) -> dict[str, int]:
    """Each month with two or more listed files, with its file count."""
    counts: dict[str, int] = {}
    for name in manifest.files:
        counts[file_month(name)] = counts.get(file_month(name), 0) + 1
    return {m: n for m, n in sorted(counts.items()) if n >= 2 and (month is None or m == month)}


def new_file_name(manifest: OhlcvManifest, month: str) -> tuple[str, OhlcvManifest]:
    """The name for a new file of ``month``, and the manifest with its sequence number advanced.

    A month with no listed file gets ``YYYY-MM.parquet``; otherwise ``YYYY-MM.{next_sequence}.parquet``.
    The returned manifest does not list the file; the writer lists it when it swaps. A name the manifest
    already lists means ``next_sequence`` is damaged: writing that file would overwrite a live one, so it
    raises ``OhlcvManifestError``. Writers take their names before they write any file.
    """
    if not any(file_month(name) == month for name in manifest.files):
        return f"{month}.parquet", manifest
    name = f"{month}.{manifest.next_sequence}.parquet"
    if name in manifest.files:
        raise OhlcvManifestError(
            f"next_sequence {manifest.next_sequence} would reuse the listed file {name}; the manifest is damaged"
        )
    return name, replace(manifest, next_sequence=manifest.next_sequence + 1)


def with_files(manifest: OhlcvManifest, add: Iterable[str] = (), drop: Iterable[str] = ()) -> OhlcvManifest:
    """The manifest with ``drop`` unlisted and ``add`` listed; pending ranges are kept."""
    dropped = set(drop)
    files = {name for name in manifest.files if name not in dropped} | set(add)
    return replace(manifest, files=tuple(sorted(files, key=_read_order)))


def with_pending_range(manifest: OhlcvManifest, pending: PendingRange) -> OhlcvManifest:
    """The manifest with ``pending`` appended to its pending ranges."""
    return replace(manifest, pending_ranges=(*manifest.pending_ranges, pending))


def without_pending_range(manifest: OhlcvManifest, ingestion_ref: str) -> OhlcvManifest:
    """The manifest without the pending range of ``ingestion_ref``; unchanged when it has none."""
    return replace(
        manifest,
        pending_ranges=tuple(p for p in manifest.pending_ranges if p.ingestion_ref != ingestion_ref),
    )


def _to_json(manifest: OhlcvManifest) -> str:
    return json.dumps(
        {
            "files": list(manifest.files),
            "next_sequence": manifest.next_sequence,
            "pending_ranges": [
                {
                    "replace_start": as_utc(p.replace_start).isoformat(),
                    "replace_end": as_utc(p.replace_end).isoformat(),
                    "ingestion_ref": p.ingestion_ref,
                }
                for p in manifest.pending_ranges
            ],
        },
        indent=2,
    )


def _from_json(text: str) -> OhlcvManifest:
    raw: Any = json.loads(text)
    files = raw["files"]
    next_sequence = raw["next_sequence"]
    if (
        not isinstance(files, list)
        or not all(isinstance(name, str) and _FILE_NAME.match(name) for name in files)
        or len(set(files)) != len(files)
        or not isinstance(next_sequence, int)
        or isinstance(next_sequence, bool)
        or next_sequence < 1
    ):
        raise ValueError("malformed manifest")
    pending = tuple(
        PendingRange(
            datetime.fromisoformat(item["replace_start"]),
            datetime.fromisoformat(item["replace_end"]),
            str(item["ingestion_ref"]),
        )
        for item in raw["pending_ranges"]
    )
    return OhlcvManifest(tuple(sorted(files, key=_read_order)), next_sequence, pending)


def read_manifest(directory: Path) -> OhlcvManifest | None:
    """Read the manifest of an OHLCV directory.

    Returns ``None`` for a missing directory, or one with neither a Parquet file nor a manifest. A directory
    with Parquet files and no manifest, or a manifest that cannot be parsed, raises ``OhlcvManifestError``.
    """
    manifest_path = directory / MANIFEST_NAME
    try:
        raw = manifest_path.read_bytes()
    except FileNotFoundError:
        if directory.is_dir() and any(directory.glob("*.parquet")):
            raise OhlcvManifestError(
                f"{directory} holds OHLCV files but no {MANIFEST_NAME}; it is refused as corrupt"
            ) from None
        return None
    except OSError as exc:
        raise OhlcvManifestError(f"{manifest_path} cannot be read: {exc}") from exc
    try:
        # UnicodeDecodeError is a ValueError, so a manifest that is not UTF-8 is refused like any unparsable one.
        return _from_json(raw.decode("utf-8"))
    except (ValueError, KeyError, TypeError) as exc:
        raise OhlcvManifestError(f"{manifest_path} cannot be parsed: {exc}") from exc


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_manifest(directory: Path, manifest: OhlcvManifest) -> None:
    """Make ``manifest`` live: write it to a temp file, fsync, swap it in with one ``os.replace``, fsync.

    Everything before the swap raises on failure. A failure of the directory fsync after the swap is logged.
    """
    temp = directory / f"{MANIFEST_NAME}.tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        handle.write(_to_json(manifest))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, directory / MANIFEST_NAME)
    # The swap has happened, so the new manifest is live whatever this fsync does: a failure here is logged,
    # never raised, because a caller must not report a failed write for content that readers already see.
    try:
        _fsync_directory(directory)
    except OSError as exc:
        log.warning("ohlcv.fsync_failed", directory=str(directory), error=str(exc))


def ensure_manifest(directory: Path) -> OhlcvManifest:
    """The manifest of ``directory`` for a writer.

    A directory with no manifest and no OHLCV file gets an empty manifest before any data file is written,
    so a failed first write leaves a directory that reads as no bars and takes the next write.
    """
    manifest = read_manifest(directory)
    if manifest is not None:
        return manifest
    directory.mkdir(parents=True, exist_ok=True)
    write_manifest(directory, EMPTY_MANIFEST)
    return EMPTY_MANIFEST


def write_data_file(directory: Path, name: str, frame: pl.DataFrame) -> None:
    """Write a data file: zstd level 3 to a temp name, fsync, then ``os.replace`` onto ``name``."""
    temp = directory / f"{name}.tmp"
    with open(temp, "wb") as handle:
        frame.write_parquet(handle, compression="zstd", compression_level=3)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, directory / name)


def delete_unlisted(directory: Path, manifest: OhlcvManifest) -> None:
    """Delete every regular file the manifest does not list, except the manifest itself."""
    listed = set(manifest.files)
    for entry in directory.iterdir():
        if entry.name != MANIFEST_NAME and entry.name not in listed and entry.is_file():
            entry.unlink()


def delete_dropped(directory: Path, names: Iterable[str]) -> None:
    """Delete the files a swap dropped; a failure is logged and never raised, the next writer removes it."""
    for name in names:
        try:
            (directory / name).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("ohlcv.cleanup_failed", directory=str(directory), file=name, error=str(exc))


def read_listed(directory: Path, read: Callable[[list[Path]], T], empty: T) -> T:
    """Call ``read`` with the listed files of ``directory``; ``empty`` when none is listed.

    When ``read`` fails and a listed file no longer exists, a writer swapped the manifest meanwhile: the
    manifest is read again once and ``read`` is called again. A second failure, or a failure with no missing
    file, is raised.
    """
    manifest = read_manifest(directory)
    if manifest is None or not manifest.files:
        return empty
    paths = listed_paths(directory, manifest)
    try:
        return read(paths)
    except Exception:
        if all(path.exists() for path in paths):
            raise
    manifest = read_manifest(directory)
    if manifest is None or not manifest.files:
        return empty
    return read(listed_paths(directory, manifest))
