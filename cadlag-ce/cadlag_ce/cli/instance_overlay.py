# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""The user-package overlay of a persistent instance: workspace requirements installed under the image's pins."""




from __future__ import annotations

import configparser
import errno
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final
from urllib.parse import unquote, urlparse

from cadlag_ce.cli.instance import InstanceRefused

STAMP_NAME: Final = "cadlag-overlay.json"
CURRENT_NAME: Final = "current"
_GENERATION_PREFIX: Final = "gen-"
_CADLAG_PACKAGES: Final = ("cadlag-sdk", "cadlag-ce", "cadlag-starter")
_DECLARING_FILES: Final = ("pyproject.toml", "setup.py", "setup.cfg")
_FAILURE: Final = (
    "the workspace requirements could not be installed under the image's pinned versions; the previous overlay is kept"
)
# Pip's own patterns for a comment and for a ``${NAME}`` variable in a requirements file.
_COMMENT: Final = re.compile(r"(^|\s+)#.*$")
_VARIABLE: Final = re.compile(r"\$\{([A-Z0-9_]+)\}")
_INCLUDE: Final = re.compile(r"^(?:-(?P<short>[rc])\s*|--(?P<long>requirement|constraint)(?:=|\s+))(?P<value>.*)$")
_INCLUDE_TOKEN: Final = re.compile(r"^(?:-[rc]\S*|--(?:requirement|constraint)(?:=\S*)?)$")
_PLAIN_FILE_NAME: Final = re.compile(r"^[^\s\"'\\]+$")
_URL: Final = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


@dataclass(frozen=True)
class OverlayPaths:
    """The three places the overlay reads and writes."""

    requirements: Path
    constraints: Path
    overlay: Path


@dataclass
class _Scan:
    """What the requirements file and the files it includes hold, as far as they can be read plainly."""

    files: list[Path] = field(default_factory=list)
    variables: dict[str, str] = field(default_factory=dict)
    readable: bool = True


def _feed(digest: hashlib._Hash, label: str, content: bytes) -> None:
    digest.update(label.encode())
    digest.update(len(content).to_bytes(8, "big"))
    digest.update(content)


def image_identity(constraints: Path) -> str:
    """Return the digest of what the image fixes: its Python, its constraints and its Cadlag packages."""
    digest = hashlib.sha256()
    _feed(digest, "python", sys.version.encode())
    _feed(digest, "constraints", constraints.read_bytes())
    for name in _CADLAG_PACKAGES:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = "absent"
        _feed(digest, name, version.encode())
    return digest.hexdigest()


def _logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    pending = ""
    for raw in text.splitlines():
        if raw.rstrip().endswith("\\") and not raw.lstrip().startswith("#"):
            pending += raw.rstrip()[:-1] + " "
            continue
        line = _COMMENT.sub("", pending + raw).strip()
        pending = ""
        if line:
            lines.append(line)
    if pending.strip():
        lines.append(_COMMENT.sub("", pending).strip())
    return lines


def _expand(line: str, variables: dict[str, str]) -> str:
    """Expand the variables as pip does: a name that is unset or empty is left as written."""
    for name in _VARIABLE.findall(line):
        value = os.environ.get(name, "")
        variables[name] = value
        if value:
            line = line.replace("${" + name + "}", value)
    return line


def _scan(requirements: Path) -> _Scan:
    """Read the requirements file and, recursively, every file it includes with ``-r`` or ``-c``.

    A line is read after the expansion of its variables. An included file is found relative to the file that
    includes it. An include line that cannot be read plainly (a quoted or remote file name, an include after
    another option on its line), a missing included file, or a file that is not UTF-8 text leaves the scan
    unreadable. A file that cannot be read raises ``OSError``.
    """
    result = _Scan()
    seen: set[Path] = set()

    def visit(path: Path, *, top: bool) -> None:
        try:
            resolved = path.resolve()
        except RuntimeError as error:
            # A link that leads back to itself: report it as the file that cannot be read.
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path)) from error
        if resolved in seen:
            return
        seen.add(resolved)
        result.files.append(path)
        if not path.is_file():
            # A missing requirements file counts as empty; a missing included file cannot be read.
            result.readable = result.readable and top
            return
        try:
            text = path.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError:
            result.readable = False
            return
        for raw in _logical_lines(text):
            line = _expand(raw, result.variables)
            include = _INCLUDE.match(line)
            if include is not None:
                target = include.group("value").strip()
                if not _PLAIN_FILE_NAME.match(target) or _URL.match(target):
                    result.readable = False
                    continue
                visit(path.parent / target, top=False)
            elif line.startswith("-") and any(_INCLUDE_TOKEN.match(token) for token in line.split()[1:]):
                result.readable = False

    visit(requirements, top=True)
    return result


def _inputs_digest(paths: OverlayPaths, scan: _Scan) -> str:
    digest = hashlib.sha256()
    # Earlier stamps could record an empty source list even for a local VCS install.
    _feed(digest, "source-rules", b"2")
    _feed(digest, "image", image_identity(paths.constraints).encode())
    for path in scan.files:
        _feed(digest, "requirements", path.read_bytes() if path.is_file() else b"")
    for name in sorted(scan.variables):
        _feed(digest, f"variable:{name}", scan.variables[name].encode())
    return digest.hexdigest()


def overlay_inputs_digest(paths: OverlayPaths) -> str:
    """Return the digest of the files and settings that decide what the overlay holds.

    It covers the image identity, the requirements file, every file it includes with ``-r``, ``--requirement``,
    ``-c`` or ``--constraint`` (followed for includes of their own), and the values of the ``${NAME}`` variables
    those files use. The local folders and archives that pip installed from are recorded beside it in the
    stamp, not in this digest.
    """
    return _inputs_digest(paths, _scan(paths.requirements))


def _dynamic_dependencies(content: bytes) -> set[str]:
    table = tomllib.loads(content.decode("utf-8"))
    for key in ("tool", "setuptools", "dynamic"):
        table = table.get(key, {})
        if not isinstance(table, dict):
            raise ValueError("invalid setuptools table")
    extras = table.get("optional-dependencies", {})
    if not isinstance(extras, dict):
        raise ValueError("invalid optional dependencies")
    declarations = list(extras.values())
    if "dependencies" in table:
        declarations.append(table["dependencies"])
    files: set[str] = set()
    for declaration in declarations:
        if not isinstance(declaration, dict):
            raise ValueError("invalid dependency declaration")
        names = declaration.get("file")
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
            raise ValueError("invalid dependency file list")
        files.update(names)
    return files


def _setup_cfg_dependencies(content: bytes) -> set[str]:
    config = configparser.ConfigParser()
    config.read_string(content.decode("utf-8"))
    values = [config.get("options", "install_requires", fallback="")]
    if config.has_section("options.extras_require"):
        values.extend(config["options.extras_require"].values())
    return {name.strip() for value in values if value.startswith("file:") for name in value[5:].split(",")}


def _source_hash(kind: str, path: Path) -> str | None:
    """Hash a folder's declarations and dependency files or an archive's bytes, if readable."""
    digest = hashlib.sha256()
    try:
        if kind == "folder":
            if not path.is_dir():
                return None
            dependencies: set[str] = set()
            for name in _DECLARING_FILES:
                file = path / name
                if not file.is_file():
                    _feed(digest, name, b"\0absent")
                    continue
                content = file.read_bytes()
                _feed(digest, name, content)
                if name == "pyproject.toml":
                    dependencies.update(_dynamic_dependencies(content))
                elif name == "setup.cfg":
                    dependencies.update(_setup_cfg_dependencies(content))
            for name in sorted(dependencies):
                file = path / name
                if not file.is_file() or not file.resolve().is_relative_to(path.resolve()):
                    return None
                _feed(digest, name, file.read_bytes())
        else:
            if not path.is_file():
                return None
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
    except (OSError, ValueError, configparser.Error):
        return None
    return digest.hexdigest()


def _record_path(url_path: str, base: Path) -> Path:
    """Return the path a record's URL names.

    Pip stores a relative ``file:`` reference with its dots kept, as ``file:///./pkg``, after resolving it against
    its working directory, which is ``base``; such a path is resolved the same way.
    """
    path = unquote(url_path)
    if any(segment in (".", "..") for segment in path.split("/")):
        return Path(os.path.abspath(os.path.join(base, path.lstrip("/"))))
    return Path(path)


def _record_sources(generation: Path, base: Path) -> list[dict[str, str]] | None:
    """Read the local folders and archives pip installed from out of its install record in ``generation``.

    A missing or unreadable source record or a local VCS install makes the stamp unsuitable for reuse.
    """
    found: dict[tuple[str, str], str] = {}
    for record_file in generation.glob("lib*/python*/site-packages/*.dist-info/direct_url.json"):
        try:
            record = json.loads(record_file.read_text(encoding="utf-8"))
            url = urlparse(str(record["url"]))
        except (OSError, ValueError, KeyError):
            return None
        if url.scheme == "file" and "vcs_info" in record:
            # The installed commit does not tell us what the next checkout will contain.
            return None
        if url.scheme != "file" or url.netloc not in ("", "localhost"):
            continue
        path = _record_path(url.path, base)
        if "archive_info" in record:
            kind = "archive"
        elif "dir_info" in record:
            kind = "folder"
            if record.get("subdirectory"):
                path = path / str(record["subdirectory"])
        else:
            continue
        source_hash = _source_hash(kind, path)
        if source_hash is None:
            return None
        found[(kind, str(path))] = source_hash
    return [{"kind": kind, "path": path, "hash": source_hash} for (kind, path), source_hash in sorted(found.items())]


def _source_unchanged(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    kind, path, recorded = entry.get("kind"), entry.get("path"), entry.get("hash")
    if kind not in ("folder", "archive") or not isinstance(path, str) or not isinstance(recorded, str):
        return False
    return _source_hash(kind, Path(path)) == recorded


def _can_skip(current: Path, digest: str, scan: _Scan) -> bool:
    """Whether the installed overlay is current: nothing it was installed from has changed."""
    if not scan.readable or not current.is_dir():
        return False
    try:
        stamp = json.loads((current / STAMP_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(stamp, dict) or stamp.get("digest") != digest:
        return False
    sources = stamp.get("sources")
    # A stamp with no record of sources was written before sources were recorded; one that records none is valid.
    return isinstance(sources, list) and all(_source_unchanged(entry) for entry in sources)


def _install(paths: OverlayPaths, target: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONUSERBASE"] = str(target)
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--user",
        "--no-warn-script-location",
        "-r",
        str(paths.requirements),
        "-c",
        str(paths.constraints),
    ]
    result = subprocess.run(
        command,
        cwd=paths.requirements.parent,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        # pip's report names the package that conflicts with a pin.
        sys.stderr.write(result.stdout + result.stderr)
        sys.stderr.flush()
        raise InstanceRefused(_FAILURE)


def _switch(overlay: Path, generation: Path) -> None:
    """Point ``current`` at the new generation in one rename, then remove every other generation."""
    current = overlay / CURRENT_NAME
    if current.exists() and not current.is_symlink():
        raise InstanceRefused(f"the overlay entry {current} is not the link this command keeps")
    link = overlay / f".{CURRENT_NAME}-{os.getpid()}"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(generation.name)
    os.replace(link, current)
    for other in overlay.iterdir():
        if other.name.startswith(_GENERATION_PREFIX) and other != generation:
            shutil.rmtree(other, ignore_errors=True)


def _new_generation(overlay: Path, current: Path, digest: str) -> Path:
    """Name the directory of a new install, never the one that ``current`` points to.

    A changed local source leaves the digest as it was, so the name taken from the digest can be the live
    directory's; a failed install must not remove that.
    """
    live = os.readlink(current) if current.is_symlink() else None
    base = f"{_GENERATION_PREFIX}{digest[:16]}"
    return overlay / (base if live != base else f"{base}-next")


def _prepare(paths: OverlayPaths) -> Path:
    if not paths.constraints.is_file():
        raise InstanceRefused(f"the constraints file {paths.constraints} does not exist")
    overlay = paths.overlay
    overlay.mkdir(parents=True, exist_ok=True)
    current = overlay / CURRENT_NAME
    scan = _scan(paths.requirements)
    digest = _inputs_digest(paths, scan)
    if _can_skip(current, digest, scan):
        return current

    generation = _new_generation(overlay, current, digest)
    if generation.exists():
        shutil.rmtree(generation)
    generation.mkdir()
    try:
        # Pip reads the file whenever there is one, and decides what it holds; a missing file is an empty overlay.
        if paths.requirements.exists() or not scan.readable:
            _install(paths, generation)
        stamp: dict[str, object] = {"digest": digest}
        sources = _record_sources(generation, paths.requirements.parent)
        if sources is not None:
            stamp["sources"] = sources
        (generation / STAMP_NAME).write_text(json.dumps(stamp), encoding="utf-8")
        _switch(overlay, generation)
    except BaseException:
        # A generation that current does not point to is only a leftover.
        if not (current.is_symlink() and os.readlink(current) == generation.name):
            shutil.rmtree(generation, ignore_errors=True)
        raise
    return current


def prepare_overlay(paths: OverlayPaths) -> Path:
    """Install the workspace requirements into the overlay, unless nothing they depend on changed.

    Returns the ``current`` directory of the overlay, the user base that the server runs with. The packages
    install into a new directory, and ``current`` moves to it only when the install succeeded, so a failed
    install leaves the previous overlay as it was. A file or folder that cannot be read or written raises
    ``InstanceRefused`` naming it.
    """
    try:
        return _prepare(paths)
    except OSError as error:
        raise InstanceRefused(
            f"cannot prepare the overlay: {error.filename or paths.overlay}: {error.strerror or error}"
        ) from error
