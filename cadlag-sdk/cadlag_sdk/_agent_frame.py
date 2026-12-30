# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The frame every research command shares: its options, body, client, output document and exit code."""





from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import sys
import traceback
import uuid
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn

from pydantic import ValidationError
from pydantic_core import to_jsonable_python

from cadlag_sdk.client import CadlagClient, ClientConfig, exceptions
from cadlag_sdk.client._transport import call_read_timeout

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from cadlag_sdk.client.models import SDKModel

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNREACHABLE = 3

BASE_URL_VARIABLE = "CADLAG_BASE_URL"
MAX_READ_TIMEOUT_SECONDS = 3600


@dataclass(frozen=True)
class AgentCommand:
    """One research command: its words, help texts, arguments and the SDK call it makes.

    Attributes:
        words: The one or two words that name it after ``cadlag``.
        tool: The name of its MCP tool, or ``None`` when it has none.
        summary: Its line in the list of commands.
        description: The text its own ``--help`` shows.
        add_arguments: Adds its own arguments to its parser.
        call: Makes the call and returns the value that becomes ``data``.
        body: What its body is, such as ``POST /api/v1/data/ingest``, or ``None`` when it takes none.
        calls_platform: Whether it sends requests, and so takes a read timeout.
    """

    words: tuple[str, ...]
    tool: str | None
    summary: str
    description: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    call: Callable[[CadlagClient, argparse.Namespace], object]
    body: str | None = None
    calls_platform: bool = True

    def __post_init__(self) -> None:
        if len(self.words) not in (1, 2):
            raise ValueError(f"A command has one or two words, not {self.words!r}")

    @property
    def name(self) -> str:
        """The command's words joined by a space, as the output document names it."""
        return " ".join(self.words)


class UsageError(Exception):
    """Raised by a command before its first request when an argument cannot be used."""


class CommandFailure(Exception):  # noqa: N818
    """Base of the failures a command reports itself.

    ``detail`` is any value the output can hold. ``error_type`` is the type the output names, the class's own name
    unless it is given.
    """

    exit_code: ClassVar[int] = EXIT_FAILED

    def __init__(self, message: str, detail: object = None, error_type: str | None = None) -> None:
        super().__init__(message)
        self.detail = detail
        self.error_type = error_type or type(self).__name__


class CommandRefused(CommandFailure):
    """The command does not serve this call, and made no change."""


class RunNotCompleted(CommandFailure):
    """A run the command waited for failed or was cancelled."""


class WaitTimeout(CommandFailure):
    """A wait reached its limit while the run was still going."""

    exit_code = EXIT_UNREACHABLE


class CheckFailed(CommandFailure):
    """A check ran and found a problem; ``error_type`` is the name of the SDK's error."""


class CheckNotCompleted(CommandFailure):
    """A check ended without a result."""


def _check_read_timeout(seconds: float, given: object) -> float:
    if not 0 < seconds <= MAX_READ_TIMEOUT_SECONDS:  # Also refuses nan, which compares false.
        raise UsageError(f"{given!r} is not a number of seconds above 0 and at most {MAX_READ_TIMEOUT_SECONDS}")
    return seconds


def read_timeout_seconds(text: str) -> float:
    """Return the value of ``--read-timeout``, a number above 0 and at most 3600."""
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    try:
        return _check_read_timeout(seconds, text)
    except UsageError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def add_frame_options(
    parser: argparse.ArgumentParser, *, read_timeout: bool = True, body: str | None = None, json: bool = True
) -> None:
    """Add the options the commands share: the read timeout for one that sends requests, the file for one with a body.

    ``json`` is false for a command that only a person reads.
    """
    defaults = ClientConfig()
    parser.add_argument(
        "--url",
        metavar="URL",
        help=f"The platform's address (default: the {BASE_URL_VARIABLE} variable, else {defaults.base_url}).",
    )
    if json:
        parser.add_argument("--json", action="store_true", help="Write the result as one JSON object.")
    if read_timeout:
        parser.add_argument(
            "--read-timeout",
            metavar="SECONDS",
            type=read_timeout_seconds,
            help="How long each request waits for the platform's answer, above 0 and at most "
            f"{MAX_READ_TIMEOUT_SECONDS} seconds (default: {defaults.read_timeout:g}).",
        )
    if body is not None:
        parser.add_argument(
            "--file",
            metavar="PATH",
            help=f"The file that holds the body, one JSON object ({body}). Without it the body is read from standard input.",
        )


def resolve_base_url(url: str | None) -> str:
    """Return ``url`` when given, else ``CADLAG_BASE_URL`` when it holds a value, else the SDK's default.

    An address with a query or a fragment is a usage error: it would take in the path of every request, so the
    platform would answer the address's own path in place of the command's.
    So is one that does not start with ``http://`` or ``https://``, which no request can be sent to.
    """
    variable = os.environ.get(BASE_URL_VARIABLE)
    if url is not None:
        source, address = "--url", url
    elif variable:
        source, address = BASE_URL_VARIABLE, variable
    else:
        return ClientConfig().base_url
    # Looked for as characters: an empty query or fragment has the same effect and parses as none.
    if "?" in address or "#" in address:
        raise UsageError(f"{source} {address!r} is not a platform address: it holds a query or a fragment ('?' or '#')")
    check_text(source, address)
    # Compared as text: the scheme of "localhost:8000" parses as "localhost".
    if not address.lower().startswith(("http://", "https://")):
        raise UsageError(f"{source} {address!r} is not a platform address: it does not start with http:// or https://")
    return address


def make_client(args: argparse.Namespace) -> CadlagClient:
    """Return a client for the address and read timeout a command was given."""
    config = ClientConfig(base_url=resolve_base_url(args.url))
    read_timeout = getattr(args, "read_timeout", None)
    if read_timeout is not None:
        config = config.model_copy(update={"read_timeout": read_timeout})
    return CadlagClient(config=config)


def check_choice(name: str, value: object, offered: Sequence[str]) -> None:
    """Raise a usage error for an argument that is not one of the values its command offers."""
    if value not in offered:
        raise UsageError(f"{name} {value!r} is not one of {', '.join(offered)}")


def _refuse_constant(text: str) -> NoReturn:
    raise ValueError(f"{text} is not JSON")


def _finite_number(text: str) -> float:
    number = float(text)
    if math.isinf(number):
        raise ValueError(f"{text} is too large a number")
    return number


def read_body(path: str | None) -> dict[str, object]:
    """Read a command's body, one JSON object, from a file or from standard input; anything else is a usage error."""
    source = "standard input" if path is None else path
    try:
        if path is not None:
            raw = Path(path).read_bytes()
        elif sys.stdin is None:  # Python has none when the process starts with it closed.
            raise UsageError("there is no standard input to read the body from; name a file with --file")
        else:
            raw = sys.stdin.buffer.read()
        body = json.loads(raw, parse_constant=_refuse_constant, parse_float=_finite_number)
    except OSError as exc:
        raise UsageError(f"the body could not be read from {source}: {exc.strerror or exc}") from None
    except (ValueError, RecursionError) as exc:
        raise UsageError(f"the body in {source} is not valid JSON: {exc}") from None
    if not isinstance(body, dict):
        raise UsageError(f"the body in {source} is not a JSON object")
    return body


def check_text(name: str, value: object) -> None:
    """Raise a usage error for an argument that is not text a request can carry."""
    if isinstance(value, str):
        with contextlib.suppress(UnicodeEncodeError):  # Raised for a byte of the command line that is not UTF-8.
            value.encode()
            return
    raise UsageError(f"{name} {value!r} is not text that can be sent")


def body_of(args: argparse.Namespace) -> dict[str, object]:
    """Return a command's body, and refuse one that holds a key only a chained training run sets."""
    body = getattr(args, "body", None)
    if not isinstance(body, dict) or not all(isinstance(key, str) for key in body):
        raise UsageError("the body is not a JSON object")
    for key in body:
        if key.startswith("chained_"):
            raise CommandRefused(
                f"The body holds {key!r}. These commands never send it: "
                "a training run with chain_validation sets it itself."
            )
    return body


def encode_body(body: dict[str, object]) -> bytes:
    """Return a final body as the JSON its request carries; one that cannot be sent is a usage error.

    A command calls it before its first request, and ``send_body()`` sends these bytes.
    """
    try:
        return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError) as exc:  # A lone surrogate is a ValueError.
        raise UsageError(f"the body cannot be sent as JSON: {exc}") from None


@dataclass(frozen=True)
class BodyRoute:
    """The route a command sends its body to.

    Attributes:
        client: The name of the client attribute whose module the route belongs to.
        method: The HTTP method.
        path: The path; ``{id}`` stands for the record the command names.
        model: The response model, or ``None`` for a route that answers with no content.
        warn: Raises the warnings a response carries, or ``None`` when it carries none.
    """

    client: str
    method: str
    path: str
    model: type[SDKModel] | None
    warn: Callable[[Any], object] | None = None


def send_body(
    client: CadlagClient,
    route: BodyRoute,
    body: bytes | None,
    record: str | None = None,
    asked: Mapping[str, object] | None = None,
) -> object:
    """Send an encoded body as it is to a route, and return the response model, or ``None`` when there is no content.

    ``body`` is ``None`` for a request without one. ``record`` is the checked ID that completes the path. ``asked`` is
    what the answer must hold, as ``holds()`` takes it.
    """

    module = getattr(client, route.client)
    path = route.path.format(id=record)
    request: dict[str, Any] = {}
    if body is not None:
        request = {"content": body, "headers": {"Content-Type": "application/json"}}
    if route.model is None:
        module._empty(route.method, path, **request)
        return None
    answer: object = module._model(route.method, path, route.model, **request)
    if asked is not None and not holds(answer, asked):
        raise wrong_answer(changed=True)
    if route.warn is not None:
        route.warn(answer)
    return answer













class UnreadableAnswer(Exception):  # noqa: N818
    """An answer that cannot be decoded, or is not the kind of JSON its route gives; it quotes none of the answer."""


# What reading an answer raises, and nothing else does: a model is fitted to answers only.
UNREADABLE = (UnreadableAnswer, ValidationError)


class _Answer:
    """An HTTP answer whose body decodes once, and fails as ``UnreadableAnswer``."""

    def __init__(self, response: Any) -> None:
        self._response = response

    @cached_property
    def _body(self) -> object:
        try:
            body: object = self._response.json()
        except (ValueError, RecursionError):
            raise UnreadableAnswer("The answer is not JSON that can be read.") from None
        return body

    def json(self) -> object:
        return self._body


class _AnswerTransport:
    """Passes requests to a client's transport, and marks a failure to decode an answer as one."""

    def __init__(self, transport: Any) -> None:
        self._transport = transport

    def request(self, method: str, path: str, **kwargs: Any) -> _Answer:
        try:
            return _Answer(self._transport.request(method, path, **kwargs))
        except RecursionError:  # The version check decodes the first health answer inside the request.
            raise UnreadableAnswer("The answer is not JSON that can be read.") from None


def reading(client: CadlagClient) -> CadlagClient:
    """Return a view of a client, on its own connection, that marks each answer it cannot decode.

    A local error, such as an address that cannot be encoded, keeps its own type.
    """
    view = copy.copy(client)
    # The client makes its modules from the transport when they are first used, so the view starts with none.
    view.__dict__ = {"_config": client._config, "_transport": _AnswerTransport(client._transport)}
    return view


def _same(held: object, asked: object, *, is_id: bool) -> bool:
    if held == asked and isinstance(held, bool) == isinstance(asked, bool):
        return True
    if not is_id or not isinstance(held, str) or not isinstance(asked, str):
        return False
    try:
        return uuid.UUID(held) == uuid.UUID(asked)
    except ValueError:
        return False


def holds(record: object, asked: Mapping[str, object], *, nullable: bool = False) -> bool:
    """Return whether a record of an answer holds every value a command asked for.

    A key names a field, or a dotted path into one. A field named ``id`` or ``..._id`` is compared as an ID, whose case
    does not matter, and any other as it is. With ``nullable`` a field that is null passes.
    """
    for path, value in asked.items():
        is_id = path.rpartition(".")[2] == "id" or path.endswith("_id")
        held = record
        for name in path.split("."):
            held = held.get(name) if isinstance(held, dict) else getattr(held, name, None)
        if not (nullable and held is None) and not _same(held, value, is_id=is_id):
            return False
    return True


def wrong_answer(*, changed: bool = False) -> exceptions.CadlagError:
    """Return the error for an answer that does not hold what was asked for; it quotes none of the answer.

    ``changed`` says that the request was a change, which may have been made.
    """
    after = " The change may have been made: read the record before repeating the command." if changed else ""
    return exceptions.CadlagError(
        f"The platform answered with a record that is not what was asked for, so it is not shown.{after}"
    )


def _unreadable_answer() -> exceptions.CadlagError:
    return exceptions.CadlagError(
        "The platform answered, but its answer could not be read. If the command makes a change, it may have been made."
    )


def to_data(value: object) -> object:
    """Return an SDK value as JSON data, with the API's field names and every field the platform sent.

    A value the model library cannot turn into JSON, one nested a few hundred levels deep or a number that is infinite
    or not a number, raises ``CadlagError``.
    """
    try:
        data: object = to_jsonable_python(value, by_alias=True)
        json.dumps(data, allow_nan=False)
    except (ValueError, RecursionError):
        raise _unreadable_answer() from None
    return data


def _detail_data(detail: object) -> object:
    """Return an error's detail as JSON data, whole wherever JSON can hold it.

    A number JSON has no form for becomes its name as text, such as ``"Infinity"``.
    """
    with contextlib.suppress(exceptions.CadlagError):
        return to_data(detail)
    try:
        body: object = json.loads(json.dumps(detail), parse_constant=str)
        _indented(body)  # The plain-text form reaches the interpreter's limit first.
    except (TypeError, ValueError, RecursionError):
        return "The body of the error could not be written as JSON."
    return body


def _error(exc: Exception, status_code: int | None = None, detail: object = None) -> dict[str, object]:
    return {
        "type": exc.error_type if isinstance(exc, CommandFailure) else type(exc).__name__,
        "status_code": status_code,
        "message": str(exc),
        "detail": _detail_data(detail),
    }


def failure_of(exc: Exception) -> tuple[dict[str, object], int]:
    """Return an error as the output holds it, and its exit code; one nobody expects also prints its traceback."""
    if isinstance(exc, CommandFailure):
        return _error(exc, detail=exc.detail), exc.exit_code
    if isinstance(exc, exceptions.CadlagError):
        unreachable = isinstance(exc, (exceptions.ConnectionError, exceptions.TimeoutError))
        return _error(exc, exc.status_code, exc.response), EXIT_UNREACHABLE if unreachable else EXIT_FAILED
    if isinstance(exc, UNREADABLE):
        return _error(_unreadable_answer()), EXIT_FAILED
    traceback.print_exception(exc)
    return _error(exc), EXIT_FAILED


def execute(command: AgentCommand, args: argparse.Namespace, client: CadlagClient) -> tuple[dict[str, object], int]:
    """Run a command on ``client`` and return its output document and exit code.

    ``args.read_timeout``, when set, applies to this call's requests only. Warnings go into the document, and
    anything the call prints goes to standard error. ``UsageError`` is the one error that passes through.
    """
    read_timeout = getattr(args, "read_timeout", None)
    if read_timeout is not None:
        _check_read_timeout(read_timeout, read_timeout)
    outcome: dict[str, object]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            # A log line can reach standard output as well as a print, so both are redirected.
            with contextlib.redirect_stdout(sys.stderr), call_read_timeout(read_timeout):
                outcome = {"data": to_data(command.call(reading(client), args))}
            code = EXIT_OK
        except UsageError:
            raise
        except Exception as exc:
            error, code = failure_of(exc)
            outcome = {"error": error}
    raised = [{"type": item.category.__name__, "message": str(item.message)} for item in caught]
    return {"ok": code == EXIT_OK, "command": command.name, **outcome, "warnings": raised}, code


def _printable(line: str) -> str:
    # A control character, one that turns the writing direction and a lone surrogate become their JSON escape.
    return "".join(item if item.isprintable() else json.dumps(item)[1:-1] for item in line)


def _indented(value: object) -> str:
    """Return a value as indented JSON that a terminal shows as it is."""
    return "\n".join(_printable(line) for line in json.dumps(value, indent=2, ensure_ascii=False).split("\n"))


def writable(text: str) -> str:
    """Return a text of the platform as a terminal can safely show it.

    A character that is not printable becomes its escape, and a second line is indented, so that the text can neither
    act on the terminal nor pass for a line of the command's own.
    """
    return "\n  ".join(_printable(line) for line in text.split("\n"))


def render_error(error: dict[str, object]) -> str:
    """Return an error as plain text: its type, status and message, then its whole detail."""
    status = "" if error["status_code"] is None else f" (HTTP {error['status_code']})"
    headline = writable(f"error: {error['type']}{status}: {error['message']}")
    return headline if error["detail"] is None else f"{headline}\n{_indented(error['detail'])}"


def render_text(document: dict[str, object]) -> str:
    """Return an output document as plain text: the data or the error, then one line per warning."""
    lines: list[str] = []
    error = document.get("error")
    if isinstance(error, dict):
        lines.append(render_error(error))
    else:
        lines.append(_indented(document["data"]))
    raised = document["warnings"]
    if isinstance(raised, list):
        lines += [writable(f"warning: {item['type']}: {item['message']}") for item in raised]
    return "\n".join(lines)


def run_command(command: AgentCommand, parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run a command from the command line, write its output and return its exit code."""
    try:
        if command.body is not None:
            args.body = read_body(args.file)
        with make_client(args) as client:
            document, code = execute(command, args, client)
    except UsageError as exc:
        parser.error(str(exc))
    print(json.dumps(document) if args.json else render_text(document))
    return code
