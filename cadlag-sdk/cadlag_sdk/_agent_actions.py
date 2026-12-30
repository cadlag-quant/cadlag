# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Commands that act on paper deployments and paper sessions, and that move a strategy version between statuses."""





from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any, NamedTuple

from cadlag_sdk._agent_frame import (
    UNREADABLE,
    AgentCommand,
    BodyRoute,
    CommandRefused,
    UsageError,
    body_of,
    check_choice,
    check_text,
    encode_body,
    holds,
    send_body,
    to_data,
    wrong_answer,
)
from cadlag_sdk._agent_reads import read_paper_deployment, read_paper_session, record_id
from cadlag_sdk.client.exceptions import CadlagError
from cadlag_sdk.client.models import DeploymentResponse, LiveSessionResponse
from cadlag_sdk.client.modules.deployments import _warn as _warn_deployment
from cadlag_sdk.client.modules.live import _warn_session

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

    from cadlag_sdk.client import CadlagClient

# ── argument values ─────────────────────────────────────────────────────────

_CHAIN_NAME = re.compile(r"[A-Za-z0-9_-]+")
_WHOLE_NUMBER = re.compile(r"[0-9]+")


def chain_name(text: str) -> str:
    """Return the name of a deployment's chain; anything but letters, digits, ``_`` and ``-`` is a usage error."""
    if _CHAIN_NAME.fullmatch(text) is None:
        raise UsageError(f"{text!r} is not a chain name (letters, digits, '_' and '-')")
    return text


def revision_number(value: object) -> int:
    """Return a parameter revision, a whole number of 0 or more, given as text or as a number."""
    number: object
    try:
        shown = repr(value)
        number = int(value) if isinstance(value, str) and _WHOLE_NUMBER.fullmatch(value) is not None else value
    except ValueError:  # Python neither reads nor writes a number of thousands of digits.
        shown, number = "a number of this length", None
    if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
        return number
    raise UsageError(f"{shown} is not a parameter revision (a whole number of 0 or more)")


def _unconfirmed(name: str, record: str | None) -> CadlagError:
    shown = f"a paper {name}" if record is None else f"paper {name} {record}"
    return CadlagError(
        f"The platform's answer to the action does not show {shown}. "
        f"The action may have taken effect: read the {name} before repeating it."
    )


def _paper_answer(
    name: str,
    record: str | None,
    act: Callable[[], Any],
    warn: Callable[[Any], object] | None = None,
    revision: int | None = None,
) -> object:
    """Make an action once and return its answer as data, raising the warnings the answer carries.

    An answer that is not the paper record acted on raises ``CadlagError``, which quotes none of the answer and says
    that the action may have taken effect. ``record`` is ``None`` for an action that makes a new one, and ``revision``
    the parameter revision a resume moves the session to, if it names one.
    """
    asked: dict[str, object] = {"mode": "paper"}
    if record is not None:
        asked["id"] = record
    if revision is not None:
        asked["params_revision"] = revision
    try:
        answer = act()
    except UNREADABLE:
        raise _unconfirmed(name, record) from None
    if not holds(answer, asked):
        raise _unconfirmed(name, record)
    try:
        data = to_data(answer)
    except CadlagError:
        raise _unconfirmed(name, record) from None
    if warn is not None:
        warn(answer)
    return data


def _add_deployment_id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("id", metavar="ID", help="The paper deployment's ID.")


def _add_session_id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("id", metavar="ID", help="The paper session's ID.")


# ── cadlag deploy ───────────────────────────────────────────────────────────

# The routes hold no warning function: _paper_answer() raises the warnings once it has checked the answer.
DEPLOY_ROUTE = BodyRoute("deployments", "POST", "/api/v1/deployments/", DeploymentResponse)
ADD_CHAIN_ROUTE = BodyRoute("deployments", "POST", "/api/v1/deployments/{id}/chains", DeploymentResponse)


def _no_arguments(_parser: argparse.ArgumentParser) -> None:
    return


def _deploy_paper(client: CadlagClient, args: argparse.Namespace) -> object:
    body = body_of(args)
    if "mode" in body:
        raise CommandRefused("The body holds a 'mode' key. This command sets the mode to paper itself: leave it out.")
    paper = encode_body({**body, "mode": "paper"})
    return _paper_answer("deployment", None, lambda: send_body(client, DEPLOY_ROUTE, paper), _warn_deployment)


DEPLOY_PAPER = AgentCommand(
    words=("deploy", "paper"),
    tool="paper_deploy",
    summary="Start a paper deployment.",
    description="""\
Start a paper deployment and show it.

The command sets the body's "mode" to paper itself, and refuses a body that
holds that key.""",
    add_arguments=_no_arguments,
    call=_deploy_paper,
    body="POST /api/v1/deployments/, without its mode",
)


def _deploy_stop(client: CadlagClient, args: argparse.Namespace) -> object:
    deployment = record_id(args.id)
    read_paper_deployment(client, deployment)
    return _paper_answer("deployment", deployment, lambda: client.deployments.stop(deployment))


DEPLOY_STOP = AgentCommand(
    words=("deploy", "stop"),
    tool="paper_stop",
    summary="Stop a paper deployment.",
    description="""\
Stop a paper deployment, closing out its sessions first.

The ID of a live deployment is refused. The platform can wait up to 10 seconds
for each session: pass a longer --read-timeout for a deployment of several
chains. After a timeout, read the deployment again before repeating the stop.""",
    add_arguments=_add_deployment_id,
    call=_deploy_stop,
)


def _deploy_add_chain(client: CadlagClient, args: argparse.Namespace) -> object:
    deployment = record_id(args.id)
    body = encode_body(body_of(args))
    read_paper_deployment(client, deployment)
    return _paper_answer(
        "deployment", deployment, lambda: send_body(client, ADD_CHAIN_ROUTE, body, deployment), _warn_deployment
    )


DEPLOY_ADD_CHAIN = AgentCommand(
    words=("deploy", "add-chain"),
    tool="paper_add_chain",
    summary="Add a chain to a paper deployment.",
    description="""\
Add a chain to a paper deployment and show the deployment.

The ID of a live deployment is refused.""",
    add_arguments=_add_deployment_id,
    call=_deploy_add_chain,
    body="POST /api/v1/deployments/{id}/chains",
)


def _deploy_remove_chain(client: CadlagClient, args: argparse.Namespace) -> object:
    deployment, chain = record_id(args.id), chain_name(args.chain)
    read_paper_deployment(client, deployment)
    return _paper_answer("deployment", deployment, lambda: client.deployments.remove_chain(deployment, chain))


def _add_remove_chain_arguments(parser: argparse.ArgumentParser) -> None:
    _add_deployment_id(parser)
    parser.add_argument("chain", metavar="CHAIN", help="The chain's ID, as the deployment shows it.")


DEPLOY_REMOVE_CHAIN = AgentCommand(
    words=("deploy", "remove-chain"),
    tool="paper_remove_chain",
    summary="Remove a chain from a paper deployment.",
    description="""\
Remove a chain from a paper deployment, closing out its session first.

The ID of a live deployment is refused. Repeating a removal that completed
changes nothing.""",
    add_arguments=_add_remove_chain_arguments,
    call=_deploy_remove_chain,
)

# ── cadlag session ──────────────────────────────────────────────────────────


def _session_pause(client: CadlagClient, args: argparse.Namespace) -> object:
    session = record_id(args.id)
    read_paper_session(client, session)
    return _paper_answer("session", session, lambda: client.live.pause(session))


SESSION_PAUSE = AgentCommand(
    words=("session", "pause"),
    tool="paper_pause",
    summary="Pause a paper session.",
    description="""\
Pause a paper session and show it.

The ID of a live session is refused.""",
    add_arguments=_add_session_id,
    call=_session_pause,
)


RESUME_ROUTE = BodyRoute("live", "POST", "/api/v1/live/sessions/{id}/resume", LiveSessionResponse)


def _session_resume(client: CadlagClient, args: argparse.Namespace) -> object:
    session = record_id(args.id)
    # Without a revision the request has no body, and the session keeps its own.
    revision = None if args.revision is None else revision_number(args.revision)
    body = None if revision is None else encode_body({"params_revision": revision})
    read_paper_session(client, session)
    return _paper_answer(
        "session", session, lambda: send_body(client, RESUME_ROUTE, body, session), _warn_session, revision
    )


def _add_resume_arguments(parser: argparse.ArgumentParser) -> None:
    _add_session_id(parser)
    parser.add_argument(
        "--revision",
        metavar="N",
        help="Move the session to this parameter revision, the strategy version's current one.",
    )


SESSION_RESUME = AgentCommand(
    words=("session", "resume"),
    tool="paper_resume",
    summary="Resume a paused paper session.",
    description="""\
Resume a paused paper session and show it.

Without --revision the session keeps its own parameter revision and values. The
ID of a live session is refused.""",
    add_arguments=_add_resume_arguments,
    call=_session_resume,
)

# ── cadlag strategy status ──────────────────────────────────────────────────


STRATEGY_STATUSES = ("REGISTERED", "TESTING", "VALIDATED", "PAPER_TRADING", "LIVE", "RETIRED")
ENDED_SESSION_STATUSES = ("STOPPED", "ERROR")

_SESSION_PAGE = 100
_SDK_CALL = "A person can make this change through the SDK: client.strategies.update_status(...)."


def _sessions_unreadable(version_id: str) -> CommandRefused:
    return CommandRefused(
        f"The live sessions could not be read, so the status of strategy version {version_id} was not changed."
    )


class _LiveSession(NamedTuple):
    id: str
    version_id: str
    status: str


def _live_session(row: object) -> _LiveSession | None:
    """Return one listed session, or ``None`` when the row does not hold all of it or is not a live session."""
    if not isinstance(row, dict) or not holds(row, {"mode": "live"}):
        return None
    session, version, status = row.get("id"), row.get("strategy_version_id"), row.get("status")
    if not isinstance(session, str) or not isinstance(version, str) or not isinstance(status, str):
        return None
    try:
        return _LiveSession(session, str(uuid.UUID(version)), status)
    except ValueError:
        return None


def live_session_is_active(client: CadlagClient, version_id: str) -> bool:
    """Return whether a strategy version has a live session that has not ended.

    ``version_id`` is a checked record ID. A list the command cannot read is a refusal that quotes none of it.
    """

    offset = 0
    seen: set[str] = set()
    while True:
        params = {"mode": "live", "limit": _SESSION_PAGE, "offset": offset}
        try:
            rows = client.live._json("GET", "/api/v1/live/sessions", params=params)
        except UNREADABLE:
            raise _sessions_unreadable(version_id) from None
        if not isinstance(rows, list) or len(rows) > _SESSION_PAGE:
            raise _sessions_unreadable(version_id)
        sessions = [session for row in rows if (session := _live_session(row)) is not None]
        if len(sessions) < len(rows):
            raise _sessions_unreadable(version_id)
        # A status this command does not know counts as active.
        if any(item.version_id == version_id and item.status not in ENDED_SESSION_STATUSES for item in sessions):
            return True
        if len(rows) < _SESSION_PAGE:
            return False
        # Sessions that start while the pages are read move rows on, but never a whole page of them back.
        found = {item.id for item in sessions}
        if found <= seen:
            raise _sessions_unreadable(version_id)
        seen |= found
        offset += _SESSION_PAGE


def _current_status(client: CadlagClient, version_id: str) -> str:
    """Return a strategy version's status; an answer that does not hold the version is a refusal that quotes none of it."""
    try:
        version = client.strategies.get(version_id)
    except UNREADABLE:
        version = None
    if version is None or not holds(version, {"id": version_id}):
        raise CommandRefused(f"Strategy version {version_id} could not be read, so its status was not changed.")
    return version.status


def _strategy_status(client: CadlagClient, args: argparse.Namespace) -> object:
    version_id = record_id(args.id)
    check_choice("STATUS", args.status, STRATEGY_STATUSES)
    run = None if args.run is None else record_id(args.run)
    check_text("--reason", args.reason)
    if args.status in ("LIVE", "RETIRED"):
        raise CommandRefused(f"This command does not set the status {args.status}. {_SDK_CALL}")
    current = _current_status(client, version_id)
    if current == "LIVE" or current not in STRATEGY_STATUSES:
        raise CommandRefused(
            f"Strategy version {version_id} has the status {current}, "
            f"and this command does not change the status of such a version. {_SDK_CALL}"
        )
    if live_session_is_active(client, version_id):
        raise CommandRefused(
            f"Strategy version {version_id} has a live session that is not {' or '.join(ENDED_SESSION_STATUSES)}, "
            "and this command does not change the status of such a version."
        )
    moved = client.strategies.update_status(version_id, args.status, args.reason, validated_bindings_id=run)
    asked = {"id": version_id, "status": args.status, **({} if run is None else {"validated_bindings_id": run})}
    if not holds(moved, asked):
        raise wrong_answer(changed=True)
    return moved


def _add_strategy_status_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("id", metavar="ID", help="The strategy version's ID.")
    parser.add_argument(
        "status", metavar="STATUS", choices=STRATEGY_STATUSES, help="The status to move to, in capitals."
    )
    parser.add_argument(
        "--run",
        metavar="RUN",
        help="The promotion-grade backtest run that a move to VALIDATED or a re-baseline rests on.",
    )
    parser.add_argument("--reason", metavar="TEXT", default="", help="Why the status changes, kept with the change.")


STRATEGY_STATUS = AgentCommand(
    words=("strategy", "status"),
    tool="set_strategy_status",
    summary="Move a strategy version between statuses.",
    description="""\
Move a strategy version to another status and show the version.

STATUS is REGISTERED, TESTING, VALIDATED or PAPER_TRADING. Naming the status the
version already has, with --run, re-baselines it on that run. The platform
checks each move and answers one it does not allow with an error.

The command refuses a move to LIVE or RETIRED, any change of a LIVE version, and
any change of a version that has a live session that is not STOPPED or ERROR. A
person makes those changes through the SDK.""",
    add_arguments=_add_strategy_status_arguments,
    call=_strategy_status,
)
