# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The command with which a person confirms a live session's parameter revision."""




from __future__ import annotations

import argparse
import contextlib
import functools
import json
import sys
import warnings
from typing import TYPE_CHECKING, TypeVar, cast

from cadlag_sdk._agent_actions import RESUME_ROUTE, revision_number
from cadlag_sdk._agent_frame import (
    EXIT_FAILED,
    EXIT_OK,
    CommandRefused,
    UsageError,
    add_frame_options,
    encode_body,
    failure_of,
    holds,
    make_client,
    reading,
    render_error,
    send_body,
    writable,
    wrong_answer,
)
from cadlag_sdk._agent_reads import listing, record_id
from cadlag_sdk.client.modules.live import _warn_session

if TYPE_CHECKING:
    from collections.abc import Callable

    from cadlag_sdk.client import CadlagClient
    from cadlag_sdk.client.models import LiveSessionResponse

_ADOPTION = "deployment_parameter_adoption"
_T = TypeVar("_T")

_DESCRIPTION = """\
Resume a live session on a parameter revision, after showing what changes.

The command shows, key by key, the values the session trades and the values of
the revision, and asks you to type the revision number. Any other answer changes
nothing. On a match it pauses a RUNNING session and resumes it on the revision.

It runs only on a terminal, for a live session that is RUNNING or PAUSED, and for
the strategy version's current revision. If the pause fails, it does not resume;
if either step fails, it reads the session and shows its status."""


def _call(make: Callable[[], _T]) -> _T:
    """Make a platform call; a log line it prints goes to standard error, never between the values shown."""
    with contextlib.redirect_stdout(sys.stderr):
        return make()


def _read_session(client: CadlagClient, session_id: str) -> LiveSessionResponse:
    session = _call(lambda: client.live.get_session(session_id))
    if not holds(session, {"id": session_id}):
        raise wrong_answer()
    return session


def _adopted(client: CadlagClient, session_id: str) -> tuple[object, dict[str, object]]:
    """Return the revision and the values a live session trades, from its last adoption event."""


    asked = {"entity_type": "live_session", "entity_id": session_id, "action": _ADOPTION}
    events = _call(lambda: listing(client.audit).query(**asked, limit=1))
    if not all(holds(event, asked) for event in events):
        raise wrong_answer()
    record = events[0].new_value if events else None
    values = record.get("parameters") if record is not None else None
    if record is None or not isinstance(values, dict):
        raise CommandRefused(f"Session {session_id} has no recorded parameter values to show.")
    return record.get("params_revision"), values


def _shown(values: dict[str, object], key: str) -> str:
    # Escapes keep each value on its line, and show a character that a terminal would hide.
    return json.dumps(values[key], sort_keys=True) if key in values else "(none)"


def _print_values(session: dict[str, object], revision: dict[str, object]) -> None:
    for key in sorted(session.keys() | revision.keys()):
        before, after = _shown(session, key), _shown(revision, key)
        print(f"  {json.dumps(key)}: {before} -> {after}  ({'same' if before == after else 'CHANGES'})")
    if not session and not revision:
        print("  (neither holds any value)")


def _typed_line() -> str:
    """Return the line the person types; an interrupt, the end of input or bytes that are no text are an empty one."""
    try:
        return sys.stdin.readline().strip()
    except (KeyboardInterrupt, UnicodeDecodeError):
        print()
        return ""


def _print_state(client: CadlagClient, session_id: str) -> None:
    """Read the session once, and print the status the read shows; an answer that is not this live session shows none."""
    try:
        session = _read_session(client, session_id)
        status = session.status if session.mode == "live" else None
    except Exception:
        status = None
    if status is None:
        print("The session's state is unknown: it could not be read. Read it before you try again.")
    else:
        print(writable(f"The session is {status}."))


def _write(client: CadlagClient, session_id: str, action: str, make: Callable[[], None]) -> int:
    """Make one change to the session, once; when it fails, print why and the state a read shows."""
    try:
        _call(make)
    except KeyboardInterrupt:
        print(f"\nInterrupted: the {action} may have reached the platform.")
        code = EXIT_FAILED
    except Exception as exc:
        error, code = failure_of(exc)
        print(render_error(error))
    else:
        return EXIT_OK
    _print_state(client, session_id)
    return code


def _confirm(client: CadlagClient, session_id: str, revision: int) -> int:
    session = _read_session(client, session_id)
    if session.mode != "live":
        raise CommandRefused(
            f"Session {session_id} is not a live session. For a paper session use: "
            "cadlag session pause, cadlag session resume --revision"
        )
    if session.status not in ("RUNNING", "PAUSED"):
        raise CommandRefused(f"Session {session_id} is {session.status}, and only a RUNNING or PAUSED one can resume.")
    session_revision, session_values = _adopted(client, session_id)
    try:
        version_id = record_id(session.strategy_version_id)
    except UsageError:
        raise CommandRefused(f"Session {session_id} names no valid strategy version.") from None
    version = _call(lambda: client.strategies.get(version_id))
    if not holds(version, {"id": version_id}):
        raise wrong_answer()
    if version.params_revision != revision:
        raise CommandRefused(
            f"Revision {revision} is not the current one of strategy version {version_id}, "
            f"which is {version.params_revision}. A session can move to the current revision only."
        )

    print(f"Live session {session_id} is {session.status} on parameter revision {json.dumps(session_revision)}.")
    print(f"Its values, and those of revision {revision} of strategy version {version_id}:")
    _print_values(session_values, version.selected_params or {})
    print("Type the revision number to apply it to this session, or anything else to cancel: ", end="", flush=True)
    if _typed_line() != str(revision):
        print("Nothing changed.")
        return EXIT_FAILED

    resumed: list[str] = []

    def pause() -> None:
        paused = client.live.pause(session_id)
        if not holds(paused, {"id": session_id, "mode": "live", "status": "PAUSED"}):
            raise wrong_answer(changed=True)

    def resume() -> None:
        asked = {"id": session_id, "mode": "live", "params_revision": revision}
        answer = send_body(client, RESUME_ROUTE, encode_body({"params_revision": revision}), session_id, asked)
        session_now = _warn_session(cast("LiveSessionResponse", answer))
        resumed.append(session_now.status)

    if session.status == "RUNNING":
        code = _write(client, session_id, "pause", pause)
        if code != EXIT_OK:
            print("It was not resumed.")
            return code
        print("The session is paused.")
    code = _write(client, session_id, "resume", resume)
    if code == EXIT_OK:
        print(writable(f"The session is {resumed[0]} on parameter revision {revision}."))
    return code


def confirm_params(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Show a live session's values beside a revision's, ask, and move the session to the revision."""
    try:
        session_id, revision = record_id(args.session), revision_number(args.revision)
        client = make_client(args)
    except UsageError as exc:
        parser.error(str(exc))
    if not all(stream is not None and stream.isatty() for stream in (sys.stdin, sys.stdout)):
        print("error: this command shows values and asks a person: run it on a terminal.", file=sys.stderr)
        return EXIT_FAILED
    with client, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            code = _confirm(reading(client), session_id, revision)
        except Exception as exc:
            error, code = failure_of(exc)
            print(render_error(error))
    for item in caught:
        print(writable(f"warning: {item.category.__name__}: {item.message}"))
    return code


def add_live_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the ``live`` group and its one command to the root parser."""
    summary = "Commands a person runs on a live session."
    group = subparsers.add_parser("live", help=summary, description=summary)
    commands = group.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)
    parser = commands.add_parser(
        "confirm-params",
        help="Resume a live session on a parameter revision, after showing what changes.",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--session", metavar="ID", required=True, help="The live session's ID.")
    parser.add_argument(
        "--revision", metavar="N", required=True, help="The parameter revision: the strategy version's current one."
    )
    add_frame_options(parser, json=False)
    parser.set_defaults(_cadlag_handler=functools.partial(confirm_params, parser))
