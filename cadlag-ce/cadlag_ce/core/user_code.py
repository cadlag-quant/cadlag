# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.





"""Run a function on user code in a short-lived child Python process, and record the source each module ran from."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import sysconfig
import threading
import time
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from types import ModuleType

_CHILD_COMMAND = "from cadlag_ce.core.user_code import _child_main; _child_main()"
_ORPHAN_POLL_SECONDS = 1.0
_READ_SLICE_SECONDS = 0.2
_PLATFORM_PACKAGES = frozenset({"cadlag_ce", "cadlag_sdk", "cadlag_pro"})
_UNSTORABLE_TEXT = re.compile(r"[\x00\ud800-\udfff]")
_STDLIB_DIRS = tuple({PurePath(sysconfig.get_paths()[key]) for key in ("stdlib", "platstdlib")})


class UserCodeError(Exception):
    """User code failed: it raised, its process stopped without a result, it ran out of time, or its caller killed it.

    Attributes:
        kind: ``"raised"`` when user code raised; ``"stopped"`` when its process ended without a reply, killed
            at server shutdown included; ``"timeout"`` when it ran out of time; ``"killed"`` when its caller killed
            the call with :meth:`ChildCall.kill`.
        error_type: The name of the exception class user code raised, for ``"raised"``.
        is_value_error: Whether that exception is a ``ValueError``.
        at_shutdown: Whether :func:`stop_children` ended the process of a ``"stopped"`` call; ``False`` for a
            process that ended by itself, even while the server was shutting down.
    """

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        error_type: str | None = None,
        is_value_error: bool = False,
        capability: str | None = None,
        docs_url: str | None = None,
        at_shutdown: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.error_type = error_type
        self.is_value_error = is_value_error
        self.capability = capability
        self.docs_url = docs_url
        self.at_shutdown = at_shutdown


class UserCodeStartError(RuntimeError):
    """The child process that runs user code could not be started.

    Attributes:
        shutting_down: Whether it was refused because the server is shutting down.
    """

    def __init__(self, message: str, *, shutting_down: bool = False) -> None:
        super().__init__(message)
        self.shutting_down = shutting_down


@dataclass(frozen=True)
class LoadedSource:
    """The exact bytes a module was compiled from, with their path and lowercase hex SHA-256."""

    path: str
    data: bytes
    sha256: str


_loaded_sources: dict[str, LoadedSource] = {}


def loaded_source(module_name: str) -> LoadedSource | None:
    """Return the source *module_name* was compiled from by the recording finder in this process, or ``None``."""
    return _loaded_sources.get(module_name)


class _RecordingLoader(importlib.machinery.SourceFileLoader):
    """Read a module's file once, record its bytes, and compile exactly those bytes, never a cached ``.pyc``."""

    def __init__(self, fullname: str, path: str, table: dict[str, LoadedSource]) -> None:
        super().__init__(fullname, path)
        self._table = table

    def get_code(self, fullname: str) -> Any:
        path = self.get_filename(fullname)
        data = self.get_data(path)
        code = self.source_to_code(data, path)
        self._table[fullname] = LoadedSource(path=path, data=data, sha256=hashlib.sha256(data).hexdigest())
        return code


class _RecordingFinder(importlib.abc.MetaPathFinder):
    """Ask the other finders for a module, and give a ``.py`` module the recording loader.

    Modules whose top-level package is in *skip*, and those *select* turns down, keep their own loader.
    The sources go to *table*. Other recording finders are not asked, so each keeps its own record.
    """

    def __init__(
        self,
        skip: frozenset[str],
        table: dict[str, LoadedSource],
        select: Callable[[str, str], bool] | None = None,
    ) -> None:
        self._skip = skip
        self._table = table
        self._select = select

    def find_spec(self, fullname: str, path: Sequence[str] | None, target: Any = None) -> Any:
        if fullname.partition(".")[0] in self._skip:
            return None
        for finder in list(sys.meta_path):
            if isinstance(finder, _RecordingFinder):
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is None:
                continue
            loader = spec.loader
            if type(loader) is importlib.machinery.SourceFileLoader and (
                self._select is None or self._select(fullname, loader.path)
            ):
                spec.loader = _RecordingLoader(loader.name, loader.path, self._table)
            return spec
        return None


def load_file_module(name: str, path: str) -> ModuleType:
    """Import the file *path* as the module *name*, compiled from the exact bytes read, never a cached file.

    The module is registered under *name* in ``sys.modules``, so the classes it defines can be pickled.
    """
    loader = _RecordingLoader(name, path, _loaded_sources)
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    if spec is None:
        raise ImportError(f"cannot import {path} as module {name!r}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class _FileModuleFinder(importlib.abc.MetaPathFinder):
    def __init__(self, name: str, path: str) -> None:
        self._name = name
        self._path = path

    def find_spec(self, fullname: str, path: Sequence[str] | None, target: Any = None) -> Any:
        if fullname != self._name:
            return None
        loader = _RecordingLoader(fullname, self._path, _loaded_sources)
        return importlib.util.spec_from_file_location(fullname, self._path, loader=loader)


@contextlib.contextmanager
def file_module_importable(name: str, path: str) -> Iterator[None]:
    """While the block runs, an import of the module *name* loads the file *path* as :func:`load_file_module` does."""
    finder = _FileModuleFinder(name, path)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def json_value(value: Any) -> Any:
    """Return *value* with array and scalar types of numerical libraries made plain JSON values, tuples as lists."""
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(item) for item in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    to_list = getattr(value, "tolist", None)
    if callable(to_list):
        return json_value(to_list())
    return value


def storable(value: Any) -> Any:
    """Return *value*, which user code reported, as the database can hold it.

    Each NUL character or unpaired surrogate in a text or an object key becomes U+FFFD, the replacement
    character, and a number that is not finite becomes ``None``.
    """
    if isinstance(value, str):
        return _UNSTORABLE_TEXT.sub("\ufffd", value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {storable(key): storable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [storable(item) for item in value]
    return value


def _install_finder(skip: Iterable[str]) -> _RecordingFinder:
    """Put a recording finder first; modules already imported, the standard library and *skip* are left alone."""
    loaded = {name.partition(".")[0] for name in sys.modules}
    finder = _RecordingFinder(frozenset(skip) | frozenset(sys.stdlib_module_names) | loaded, _loaded_sources)
    sys.meta_path.insert(0, finder)
    return finder


def is_platform_module(module_name: str) -> bool:
    """Return whether *module_name* belongs to the standard library or a Cadlag platform package."""
    top = module_name.partition(".")[0]
    return top in sys.stdlib_module_names or top in _PLATFORM_PACKAGES


def is_user_module(name: str, path: str | None) -> bool:
    """Whether the module *name*, loaded from *path*, is user code whose edits on disk the server must notice.

    That is a ``.py`` module outside the standard library and the Cadlag platform packages whose file is
    in no ``site-packages`` folder: a package installed in editable mode, or a file in a working folder.
    A package installed into ``site-packages`` is a copy, which changes only when it is installed again.
    """
    if not path or not path.endswith(".py"):
        return False
    top = name.partition(".")[0]
    if top == "__main__" or top in sys.stdlib_module_names or top in _PLATFORM_PACKAGES:
        return False
    file = PurePath(path)
    if any(file.is_relative_to(directory) for directory in _STDLIB_DIRS):
        return False
    return "site-packages" not in file.parts


@dataclass(frozen=True)
class StaleModule:
    """A user module the server holds that no longer matches its file.

    Attributes:
        module: The module's name.
        unreadable: Why its file cannot be read, or ``None`` when the file changed after the module was loaded.
    """

    module: str
    unreadable: str | None = None


@dataclass
class _ServerRecord:
    finder: _RecordingFinder
    sources: dict[str, LoadedSource]


_server_record: _ServerRecord | None = None


def start_server_record() -> None:
    """Record the source of every user module this process compiles from now on (see :func:`is_user_module`).

    Every other module keeps its own loader and its bytecode cache. A second call while a record is open
    does nothing.
    """
    global _server_record
    if _server_record is not None:
        return
    sources: dict[str, LoadedSource] = {}
    finder = _RecordingFinder(frozenset(sys.stdlib_module_names) | _PLATFORM_PACKAGES, sources, select=is_user_module)
    sys.meta_path.insert(0, finder)
    _server_record = _ServerRecord(finder=finder, sources=sources)


def server_loaded_source(module_name: str) -> LoadedSource | None:
    """Return the source *module_name* was compiled from by the server's record, or ``None``."""
    record = _server_record
    return None if record is None else record.sources.get(module_name)


def end_server_record() -> None:
    """Stop recording and forget the record; nothing is compared until :func:`start_server_record` again."""
    global _server_record
    record, _server_record = _server_record, None
    if record is not None and record.finder in sys.meta_path:
        sys.meta_path.remove(record.finder)


def stale_user_modules() -> list[StaleModule]:
    """Return every recorded user module this process holds that no longer matches its file, by module name.

    Each is compared by the SHA-256 of its file's bytes with the bytes it was compiled from, and a file that
    cannot be read is stale. A module whose import failed is not held, and is not compared. A user module
    held without a record, imported before the record started or loaded past it, such as code a library
    generates, is not compared. With no record open, nothing is compared and the list is empty.
    """
    record = _server_record
    if record is None:
        return []
    stale: list[StaleModule] = []
    for name, source in list(record.sources.items()):
        if sys.modules.get(name) is None:
            continue
        try:
            data = Path(source.path).read_bytes()
        except OSError as exc:
            stale.append(StaleModule(name, exc.strerror or str(exc)))
            continue
        if hashlib.sha256(data).hexdigest() != source.sha256:
            stale.append(StaleModule(name))
    return sorted(stale, key=lambda item: item.module)


def _entry(entry: str) -> Callable[[dict[str, Any]], Any]:
    module_name, _, function_name = entry.partition(":")
    return cast("Callable[[dict[str, Any]], Any]", getattr(importlib.import_module(module_name), function_name))


def _error_reply(exc: BaseException) -> dict[str, Any]:
    from cadlag_ce.core.exceptions import ProFeatureRequiredError

    details = (
        {"capability": exc.capability, "docs_url": exc.docs_url} if isinstance(exc, ProFeatureRequiredError) else {}
    )
    return {
        "error": {
            **details,
            "type": type(exc).__name__,
            "message": str(exc),
            "value_error": isinstance(exc, ValueError),
        }
    }


def _raised(error: Mapping[str, Any]) -> UserCodeError:
    return UserCodeError(
        str(error["message"]),
        kind="raised",
        error_type=str(error["type"]),
        is_value_error=bool(error["value_error"]),
        capability=error.get("capability"),
        docs_url=error.get("docs_url"),
    )


_children: set[subprocess.Popen[bytes]] = set()
# The children stop_children() found running, each until its call ends.
_killed_at_shutdown: set[subprocess.Popen[bytes]] = set()
_children_lock = threading.Lock()
_starts_open = True
_closures = 0
# The closures count when the starts were tied to this context, or -1 when they were closed then.
_bound_starts: contextvars.ContextVar[int] = contextvars.ContextVar("cadlag_user_code_bound_starts")


class ChildCall:
    """One running call of :func:`run_child`, given to its caller when the child has started.

    Attributes:
        started_at: The ``time.monotonic()`` value just before the child was started.
        ready_at: When the child said it was ready to import its entry, or ``None`` until then.
        killed: Whether the caller killed the call.
    """

    def __init__(self, child: subprocess.Popen[bytes] | None, started_at: float) -> None:
        self._child = child
        self.started_at = started_at
        self.ready_at: float | None = None
        self.killed = False

    def kill(self) -> None:
        """Kill the child's process group; the call then raises a ``"killed"`` :class:`UserCodeError`.

        A call whose reply was already read keeps that reply.
        """
        self.killed = True
        if self._child is not None:
            _kill_group(self._child)


def _kill_group(child: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        child.kill()


def bind_starts() -> None:
    """Tie the child starts of the current context to the starts open now.

    Every task and worker thread started from the context afterwards, ``asyncio.to_thread`` included, inherits
    the tie. Once :func:`starts_closed` has been entered, a context tied before is refused for good, after the
    block too; a context tied while the starts are closed is refused from the start. A context never tied is
    refused only while the block runs.
    """
    with _children_lock:
        _bound_starts.set(_closures if _starts_open else -1)


def _refused_here() -> bool:
    # Called with the lock held.
    bound = _bound_starts.get(None)
    return not _starts_open or (bound is not None and bound != _closures)


@contextlib.contextmanager
def starts_closed() -> Iterator[None]:
    """Refuse every new child while the block runs, as the server does while it shuts down.

    Entering never waits for a child that is starting: one that started while the block was entered is killed
    before it is given any work, and its call is refused. A context tied by :func:`bind_starts` before the block
    stays refused after it.
    """
    global _starts_open, _closures
    with _children_lock:
        _starts_open = False
        _closures += 1
    try:
        yield
    finally:
        with _children_lock:
            _starts_open = True


def _start(command: list[str]) -> subprocess.Popen[bytes]:
    refused = "cannot start a Python process to run user code: the server is shutting down"
    with _children_lock:
        if _refused_here():
            raise UserCodeStartError(refused, shutting_down=True)
        closures = _closures
    # The lock is not held while the process starts, so closing the starts never waits for a slow start.
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
    except OSError as exc:
        raise UserCodeStartError(f"cannot start a Python process to run user code: {exc}") from exc
    with _children_lock:
        enrolled = _starts_open and closures == _closures
        if enrolled:
            # Enrolled under the lock, so stop_children() never misses a child that started before the close.
            _children.add(child)
    if not enrolled:
        # The starts closed while this child was starting: it is killed before it reads any request.
        _kill_group(child)
        _close_pipes(child)
        child.wait()
        raise UserCodeStartError(refused, shutting_down=True)
    return child


def _close_pipes(child: subprocess.Popen[bytes]) -> None:
    for pipe in (child.stdin, child.stdout):
        if pipe is not None:
            with contextlib.suppress(OSError):
                pipe.close()


def _exchange(
    child: subprocess.Popen[bytes],
    call: ChildCall,
    request: bytes,
    deadline: float | None,
    on_event: Callable[[Any], None] | None,
    timeout: float | None,
) -> dict[str, Any] | None:
    """Write the request and read the child's messages in order until its reply, its exit or the deadline.

    Neither the write nor the read blocks past the deadline: a child that reads nothing, or sends nothing, is
    killed when it comes.
    """
    assert child.stdin is not None and child.stdout is not None
    source = child.stdout.fileno()
    sink = child.stdin.fileno()
    os.set_blocking(sink, False)
    unsent = memoryview(request)
    pending: list[bytes] = []
    exited = False
    with selectors.DefaultSelector() as selector:
        selector.register(source, selectors.EVENT_READ)
        selector.register(sink, selectors.EVENT_WRITE)
        writing = True
        while True:
            wait = _READ_SLICE_SECONDS if not exited else 0.0
            if deadline is not None and not exited:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    _kill_group(child)
                    raise UserCodeError(f"did not finish within {timeout:g} seconds", kind="timeout")
                wait = min(wait, remaining)
            ready = {key.fd for key, _mask in selector.select(wait)}
            if writing and (sink in ready or not unsent):
                try:
                    unsent = unsent[os.write(sink, unsent) :] if unsent else unsent
                except BlockingIOError:
                    pass
                except BrokenPipeError:
                    # The child has gone without reading it all; its exit is read below.
                    unsent = unsent[:0]
                if not unsent:
                    writing = False
                    selector.unregister(sink)
                    child.stdin.close()
            chunk = os.read(source, 65536) if source in ready else b""
            if chunk:
                # Only the new chunk is searched for line ends; a line is joined from its pieces once, when it ends.
                lines: list[bytes] = []
                start = 0
                while (end := chunk.find(b"\n", start)) != -1:
                    pending.append(chunk[start:end])
                    lines.append(b"".join(pending))
                    pending.clear()
                    start = end + 1
                if start < len(chunk):
                    pending.append(chunk[start:])
                for line in lines:
                    message = _parse(line)
                    if message is None:
                        return None
                    if "ready" in message:
                        call.ready_at = time.monotonic()
                    elif "event" in message:
                        if on_event is not None:
                            on_event(message["event"])
                    else:
                        return message
                continue
            if source in ready or exited:
                # End of the stream, or nothing more after the child exited: no complete reply came.
                return None
            if child.poll() is not None:
                # The child has exited: what it wrote is in the pipe now, so read that much and no more, even if a
                # process it started still holds the pipe open.
                exited = True


def _parse(line: bytes) -> dict[str, Any] | None:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def run_child(
    entry: str,
    payload: Mapping[str, Any],
    *,
    timeout: float | None,
    skip: Iterable[str] = (),
    on_event: Callable[[Any], None] | None = None,
    on_start: Callable[[ChildCall], None] | None = None,
) -> Any:
    """Call the function *entry* (``module:function``) with *payload* in a new child Python process.

    The child runs this interpreter with the inherited environment and this process's import path, and
    starts in its own process group. It imports the entry's module first, then puts the recording
    finder in place, so every module imported after that, other than the standard library and the
    top-level packages in *skip*, is compiled from the exact bytes it records. The payload and the
    result travel as JSON; anything user code prints goes to this process's standard error. When the
    call ends, any process the user code started in that group is killed, and a child whose parent has
    gone kills its group and exits.

    Each value the entry passes to :func:`emit` reaches *on_event*, in order, before the result.
    *on_start* receives the :class:`ChildCall` once the child has started, so the caller can kill it.
    A *timeout* of ``None`` sets no time limit.

    Raises:
        UserCodeError: If the function raised, if the child stopped without a result, if it did not
            finish within *timeout* seconds, in which case its process group is killed, or if its
            caller killed it before its reply was read (``kind`` ``"killed"``).
        UserCodeStartError: If the child process could not be started, the server's shutdown included.
    """
    request = json.dumps(
        {"entry": entry, "payload": dict(payload), "skip": sorted(skip), "sys_path": list(sys.path)}
    ).encode("utf-8")
    started_at = time.monotonic()
    # The child is given this process's ID at its start, so it can tell when this process has gone.
    child = _start([sys.executable, "-c", _CHILD_COMMAND, str(os.getpid())])
    call = ChildCall(child, started_at)
    try:
        if on_start is not None:
            on_start(call)
        deadline = None if timeout is None else started_at + timeout
        reply = _exchange(child, call, request, deadline, on_event, timeout)
    finally:
        with _children_lock:
            _children.discard(child)
        # Whatever the outcome, nothing the user code started outlives the call.
        _kill_group(child)
        _close_pipes(child)
        child.wait()
        at_shutdown = _stopped_at_shutdown(child)
        with _children_lock:
            _killed_at_shutdown.discard(child)
    if reply is None:
        if call.killed:
            raise UserCodeError("stopped by its caller", kind="killed")
        raise UserCodeError(
            f"stopped without a result (exit code {child.returncode})", kind="stopped", at_shutdown=at_shutdown
        )
    if reply.get("error") is not None:
        raise _raised(reply["error"])
    return reply.get("result")


_event_sink: Callable[[Any], None] | None = None


def emit(event: Any) -> None:
    """Send *event*, a JSON value, to the caller of the user code that is running, before its result.

    Raises:
        RuntimeError: If no call of :func:`run_child` or :func:`run_here` is running in this process.
    """
    if _event_sink is None:
        raise RuntimeError("emit() is called only by code that the user code runner started")
    _event_sink(json.loads(json.dumps(event)))


def run_here(
    entry: str,
    payload: Mapping[str, Any],
    *,
    timeout: float | None,
    skip: Iterable[str] = (),
    on_event: Callable[[Any], None] | None = None,
    on_start: Callable[[ChildCall], None] | None = None,
) -> Any:
    """Call *entry* in this process as :func:`run_child` would, with no isolation, no timeout and no kill.

    The payload, the events and the result pass through JSON, and every module the recording finder
    loaded is removed from ``sys.modules`` afterwards, so the next call imports it again. For tests.
    """
    global _event_sink
    del timeout
    request = json.loads(json.dumps(dict(payload)))
    function = _entry(entry)
    if on_start is not None:
        on_start(ChildCall(None, time.monotonic()))
    before = set(sys.modules)
    finder = _install_finder(skip)
    previous, _event_sink = _event_sink, (on_event if on_event is not None else lambda _event: None)
    try:
        try:
            value = function(request)
        except Exception as exc:
            raise _raised(_error_reply(exc)["error"]) from exc
        return json.loads(json.dumps(value))
    finally:
        _event_sink = previous
        sys.meta_path.remove(finder)
        for name in set(sys.modules) - before:
            if _loaded_sources.pop(name, None) is not None:
                sys.modules.pop(name, None)


run: Callable[..., Any] = run_child
"""The runner the platform calls; tests may set it to :func:`run_here`."""


def stop_children() -> int:
    """Kill the process group of every child that is still running, and return how many there were."""
    with _children_lock:
        children = list(_children)
        # A child that has already ended by itself was not stopped here.
        _killed_at_shutdown.update(child for child in children if child.poll() is None)
    for child in children:
        _kill_group(child)
    return len(children)


def _stopped_at_shutdown(child: subprocess.Popen[bytes]) -> bool:
    """Whether :func:`stop_children` ended *child*, which has exited, rather than the child itself."""
    # A child found running can still end by itself before the kill reaches it; its exit code tells.
    return child in _killed_at_shutdown and child.returncode == -signal.SIGKILL


def _exit_when_orphaned(parent: int) -> None:
    """Kill this process's group, this process included, once *parent* is no longer its parent."""
    while os.getppid() == parent:
        time.sleep(_ORPHAN_POLL_SECONDS)
    try:
        os.killpg(0, signal.SIGKILL)
    finally:
        os._exit(1)


def _merge_sys_path(parent_path: Sequence[str]) -> None:
    own = [entry for entry in sys.path if entry not in parent_path]
    sys.path[:] = [*parent_path, *own]


def _child_main() -> None:
    """Run one request read from standard input and write its messages, one JSON line each, to standard output."""
    global _event_sink
    reply_stream = os.fdopen(os.dup(1), "w", encoding="utf-8")
    # Anything the user code prints goes to standard error, so it never mixes with the messages.
    os.dup2(2, 1)
    write_lock = threading.Lock()

    def write(message: dict[str, Any]) -> None:
        line = json.dumps(message)
        with write_lock:
            reply_stream.write(line + "\n")
            reply_stream.flush()

    parent = int(sys.argv[1])
    if os.getppid() != parent:
        # The parent it was given has already gone: nothing is read, written or run.
        _exit_when_orphaned(parent)
    threading.Thread(target=_exit_when_orphaned, args=(parent,), daemon=True).start()
    try:
        request = json.loads(sys.stdin.buffer.read())
        _merge_sys_path(request["sys_path"])
        write({"ready": True})
        _event_sink = lambda event: write({"event": event})  # noqa: E731
        function = _entry(request["entry"])
        _install_finder(request["skip"])
        reply: dict[str, Any] = {"result": function(request["payload"])}
        text = json.dumps(reply)
    except BaseException as exc:  # user code may raise anything, SystemExit included
        text = json.dumps(_error_reply(exc))
    with write_lock:
        reply_stream.write(text + "\n")
        reply_stream.flush()
    sys.stdout.flush()
    sys.stderr.flush()
    # The reply is written; user threads and exit handlers do not hold the process.
    os._exit(0)
