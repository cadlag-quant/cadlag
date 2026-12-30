# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Auto-discovery watcher for model artifacts on the filesystem."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID

import structlog
from watchdog.events import FileClosedEvent, FileCreatedEvent, FileMovedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from cadlag_ce.registry.model_registry import RegisterModelRequest

if TYPE_CHECKING:
    from cadlag_ce.registry.model_registry import ModelRegistry

logger = structlog.get_logger(__name__)


class FrameworkDetectionError(Exception):
    """Raised when a model framework cannot be detected from directory contents."""


class BroadcastSink(Protocol):
    """Protocol for broadcasting model auto-registration events."""

    async def broadcast(self, event_type: str, data: dict[str, Any]) -> None: ...


class _NoOpBroadcastSink:
    async def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        pass


FRAMEWORK_EXTENSIONS: dict[str, str] = {
    ".h5": "tensorflow",
    ".pt": "pytorch",
    ".pth": "pytorch",
}


def detect_framework(model_dir: Path) -> str:
    """Detect model framework from files in the model directory.

    Scans for ``.h5`` (TensorFlow) and ``.pt``/``.pth`` (PyTorch) files.
    Raises FrameworkDetectionError if no recognized framework files are found.
    """
    model_dir = Path(model_dir) if isinstance(model_dir, str) else model_dir
    for entry in model_dir.iterdir():
        if entry.is_file() and entry.suffix in FRAMEWORK_EXTENSIONS:
            return FRAMEWORK_EXTENSIONS[entry.suffix]
    raise FrameworkDetectionError(
        f"Cannot detect framework for model directory '{model_dir}': no .h5, .pt, or .pth files found."
    )


def _is_training_run_directory(model_dir: Path) -> bool:
    """Return True when the directory is named by a canonical UUID.

    The training pipeline saves a run's artifacts to ``models/FAMILY/RUN_ID``, where the run id is a UUID,
    and registers the model itself. The config.json it holds carries the trainer's own tag, so only the
    directory name marks it. A model directory dropped by a user is named after its version tag.
    """
    try:
        return str(UUID(model_dir.name)) == model_dir.name
    except ValueError:
        return False


def _below_a_run_folder(parts: tuple[str, ...]) -> bool:
    return len(parts) >= 2 and _is_training_run_directory(Path(parts[1]))


# The most links one path may pass through, as the operating system allows.
_MAX_LINKS = 40


def _from_root(path: Path) -> Path:
    """Return *path* with a leading ``//``, which opens the same root as ``/``, written as ``/``."""
    if path.anchor == "//":
        return Path("/").joinpath(*path.parts[1:])
    return path


def _path_entries(path: Path) -> list[Path]:
    """Return each folder entry that opening *path* passes through, in order, as its real folder joined with its name.

    Each link met is followed and its own entries are listed too, so a path that reaches a folder only through a link
    stored in it names an entry in that folder. Every entry is written from the one filesystem root. A part that does
    not exist is taken as written. A path through more than 40 links raises ``OSError``; one no path can hold raises
    ``ValueError``.
    """
    full = _from_root(path if path.is_absolute() else Path.cwd() / path)
    pending = list(reversed(full.parts[1:]))
    current = Path(full.anchor)
    entries: list[Path] = []
    links = 0
    while pending:
        part = pending.pop()
        if part == "..":
            current = current.parent
            continue
        entry = current / part
        entries.append(entry)
        try:
            mode = os.lstat(entry).st_mode
        except (FileNotFoundError, NotADirectoryError):
            mode = 0
        if not stat.S_ISLNK(mode):
            current = entry
            continue
        links += 1
        if links > _MAX_LINKS:
            raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))
        target = Path(os.readlink(entry))
        if target.is_absolute():
            target = _from_root(target)
            current = Path(target.anchor)
        pending.extend(reversed(target.parts[1:] if target.is_absolute() else target.parts))
    return entries


def _in_training_run(directory: Path, models_root: Path | None, *, by_name: bool = True) -> bool:
    """Return True when *directory* is a training run folder ``FAMILY/RUN_ID`` of *models_root* or lies below one.

    The run folder holds what the trainer writes while it trains, checkpoints in folders of their own included,
    and none of it is a model to discover. The path is tested as written and by each folder entry it passes through,
    links followed, every path compared from the one filesystem root, so a path that reaches elsewhere through a link
    stored in a run folder lies in that run too; a path that cannot be resolved raises ``OSError``, ``RuntimeError``
    or, for a value no path can hold, ``ValueError``. With *by_name*, a folder named by a canonical UUID anywhere counts as a run folder too.
    """
    if by_name and _is_training_run_directory(directory):
        return True
    if models_root is None:
        return False
    written = _from_root(Path(os.path.abspath(directory)))
    root = _from_root(Path(os.path.abspath(models_root)))
    if written.is_relative_to(root) and _below_a_run_folder(written.relative_to(root).parts):
        return True
    resolved_root = models_root.resolve()
    return any(
        entry.is_relative_to(resolved_root) and _below_a_run_folder(entry.relative_to(resolved_root).parts)
        for entry in _path_entries(directory)
    )


class ModelFileHandler(FileSystemEventHandler):
    """Handles filesystem events for new config.json files.

    A config.json in a folder named by a canonical UUID is not discovered, nor, with *models_root*, one in or below
    a training run folder ``FAMILY/RUN_ID`` of that folder, wherever the event is watched from.
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        loop: asyncio.AbstractEventLoop,
        broadcast_sink: BroadcastSink | None = None,
        models_root: str | None = None,
    ) -> None:
        self.registry = model_registry
        self._loop = loop
        self._broadcast_sink: BroadcastSink = broadcast_sink or _NoOpBroadcastSink()
        self._models_root = Path(models_root) if models_root is not None else None

    def on_created(self, event: FileCreatedEvent) -> None:  # type: ignore[override]
        self._dispatch(event.src_path, is_directory=event.is_directory)

    def on_closed(self, event: FileClosedEvent) -> None:
        # A file read empty when it was created is read again once its writer closes it.
        self._dispatch(event.src_path, is_directory=event.is_directory)

    def on_moved(self, event: FileMovedEvent) -> None:  # type: ignore[override]
        # A config.json written under another name and renamed into place arrives as a move.
        self._dispatch(event.dest_path, is_directory=event.is_directory)

    def _dispatch(self, path: str | bytes, *, is_directory: bool) -> None:
        # An exception left here would end the observer's thread, and with it every later discovery.
        try:
            config_path = path if isinstance(path, str) else path.decode("utf-8")
            if is_directory:
                return

            if os.path.basename(config_path) != "config.json":
                return
            self._register_model(config_path)
        except Exception as exc:
            logger.error(
                "model_watcher.event_failed",
                path=os.fsdecode(path),
                error_type=type(exc).__name__,
                error=str(exc),
            )

    def _register_model(self, config_path: str) -> None:




        model_dir = Path(config_path).parent
        if self._skips(model_dir):
            return

        try:
            raw = Path(config_path).read_bytes()
        except OSError as exc:
            logger.warning("model_watcher.config_read_failed", path=config_path, error=str(exc))
            return

        try:
            config = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning(
                "model_watcher.config_parse_failed",
                path=config_path,
                error=str(exc),
            )
            return

        from cadlag_ce.core.domain import ModelConfigJson

        try:
            model_config = ModelConfigJson(**config)
        except Exception as exc:
            logger.warning(
                "model_watcher.invalid_model_config",
                path=config_path,
                error=str(exc),
            )
            return

        if model_config.model_file and self._skips(model_dir / model_config.model_file, weights=True):
            return

        try:
            framework = detect_framework(model_dir)
        except FrameworkDetectionError as exc:
            logger.warning(
                "model_watcher.framework_unknown",
                path=str(model_dir),
                error=str(exc),
            )
            return

        if framework != model_config.framework:
            logger.warning(
                "model_watcher.framework_mismatch",
                path=str(model_dir),
                detected=framework,
                configured=model_config.framework,
            )
            return

        version_tag = model_dir.name
        if model_config.version_tag != version_tag:
            logger.warning(
                "model_watcher.version_tag_mismatch",
                path=str(model_dir),
                directory_name=version_tag,
                config_version_tag=model_config.version_tag,
            )
            return

        req = RegisterModelRequest(
            version_tag=model_config.version_tag,
            framework=model_config.framework,
            model_path=str(model_dir),
            config_json=config,
        )

        async def _do_register() -> None:
            try:
                model = await self.registry.register_or_get(req)
                await self._broadcast_sink.broadcast(
                    "model.auto_registered",
                    {
                        "event": "model.auto_registered",
                        "model_id": str(model.id),
                        "version_tag": model.version_tag,
                        "framework": model.framework,
                        "status": model.status,
                    },
                )
                logger.info(
                    "model_watcher.auto_registered",
                    version_tag=model.version_tag,
                    model_id=str(model.id),
                    status=model.status,
                )
            except Exception as exc:
                logger.error(
                    "model_watcher.register_failed",
                    version_tag=req.version_tag,
                    error=str(exc),
                )

        asyncio.run_coroutine_threadsafe(_do_register(), self._loop)

    def _skips(self, path: Path, *, weights: bool = False) -> bool:
        """Return True, logging why, when *path*, a model folder or with *weights* its model file, is not discovered.

        A model file is tested by each folder entry it passes through, links followed, so a model folder outside a
        training run whose model file links into one, or through a link stored in one, is not discovered either.
        """
        try:
            in_run = _in_training_run(path, self._models_root, by_name=not weights)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("model_watcher.path_unresolved", path=str(path), error=str(exc))
            return True
        if in_run:
            logger.debug("model_watcher.pipeline_run_skipped", path=str(path))
        return in_run


# Seconds between the checks that the watcher's threads are still running.
_CHECK_SECONDS = 5.0


def _new_observer() -> tuple[Any, Any | None]:
    """Return a new observer, not started, and the inotify event reader only it uses, started, or ``None``.

    On Linux, watchdog's observers share one event reader thread by default, so a reader that has stopped would be
    used again by every new observer. An observer given a reader of its own can be replaced together with it.
    """
    if sys.platform.startswith("linux"):
        try:
            from watchdog.observers.api import BaseObserver
            from watchdog.observers.inotify import InotifyEmitter
            from watchdog.observers.inotify_c import InotifyFD
        except ImportError:
            return Observer(), None
        reader = InotifyFD()
        reader.start()
        return BaseObserver(InotifyEmitter, inotify_fd=reader), reader
    return Observer(), None


def _stop_observer(observer: Any, reader: Any | None) -> None:
    """Stop *observer* and then *reader*, waiting up to 5 s for each."""
    observer.stop()
    if observer.is_alive():
        observer.join(timeout=5)
    if reader is not None:
        reader.stop()
        if reader.is_alive():
            reader.join(timeout=5)


class ModelWatcher:
    """Filesystem watcher for auto-discovering trained models.

    *models_root* is the folder the training pipeline saves its runs in, *watch_path* when omitted; nothing in or
    below a run folder of it is discovered, whichever watch path an event arrives under.

    While it runs, a thread of its own checks every few seconds that the observer and the threads feeding it are
    still running. If one has stopped, it logs an error and starts a new observer; a model dropped while none was
    running is discovered at its next file event.
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        watch_path: str,
        broadcast_sink: BroadcastSink | None = None,
        extension_registry: Any | None = None,
        models_root: str | None = None,
    ) -> None:
        self.registry = model_registry
        self.watch_paths: list[str] = [watch_path]
        self.models_root = models_root if models_root is not None else watch_path
        self._observer: Any = None
        self._reader: Any = None
        self._handler: ModelFileHandler | None = None
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._checker: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._broadcast_sink: BroadcastSink = broadcast_sink or _NoOpBroadcastSink()

        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        if extension_registry is not None:
            pro_model_provider = extension_registry.get("cadlag.models", "tensorflow_models")
            if pro_model_provider is not None:
                try:
                    extra_dirs: list[str] = pro_model_provider.model_dirs()
                    self.watch_paths.extend(extra_dirs)
                except Exception:
                    logger.debug("model_watcher.pro_model_dirs_unavailable")

    def start(self) -> None:
        if self._loop is None:
            raise RuntimeError("ModelWatcher requires a running event loop. Call start() within an async context.")

        self._handler = ModelFileHandler(self.registry, self._loop, self._broadcast_sink, models_root=self.models_root)
        self._observer, self._reader = self._start_observer()
        self._checker = threading.Thread(target=self._check, name="cadlag-model-watcher-check", daemon=True)
        self._checker.start()
        logger.info("model_watcher.started", watch_paths=self.watch_paths)

    def stop(self) -> None:
        self._stopping.set()
        if self._checker is not None:
            self._checker.join(timeout=10)
        with self._lock:
            observer, reader = self._observer, self._reader
        if observer is not None:
            _stop_observer(observer, reader)
        logger.info("model_watcher.stopped")

    def _start_observer(self) -> tuple[Any, Any | None]:
        """Start a new observer on every watch path; stop what was made if it cannot start."""
        observer, reader = _new_observer()
        try:
            for path in self.watch_paths:
                observer.schedule(self._handler, path, recursive=True)
            observer.start()
        except BaseException:
            _stop_observer(observer, reader)
            raise
        return observer, reader

    def _stopped_thread(self) -> str | None:
        """Name the first of the watcher's threads that is no longer running, or return ``None``."""
        if not self._observer.is_alive():
            return "observer"
        if not all(emitter.is_alive() for emitter in list(self._observer.emitters)):
            return "emitter"
        if self._reader is not None and not self._reader.is_alive():
            return "event reader"
        return None

    def _check(self) -> None:
        """Replace the observer, until the watcher stops, whenever one of its threads has stopped."""
        failing = False
        while not self._stopping.wait(_CHECK_SECONDS):
            stopped = self._stopped_thread()
            if stopped is None:
                continue
            if not failing:
                logger.error("model_watcher.observer_stopped", thread=stopped, watch_paths=self.watch_paths)
            try:
                # The stopped observer discovers nothing; stopping it first releases its watches, which the new
                # observer needs again, so a retry never waits on watches that nothing frees.
                _stop_observer(self._observer, self._reader)
                observer, reader = self._start_observer()
            except Exception as exc:
                if not failing:
                    logger.error("model_watcher.restart_failed", error=str(exc))
                failing = True
                continue
            with self._lock:
                stopping = self._stopping.is_set()
                if not stopping:
                    self._observer, self._reader = observer, reader
            if stopping:
                _stop_observer(observer, reader)
                return
            failing = False
            logger.info("model_watcher.restarted", watch_paths=self.watch_paths)
