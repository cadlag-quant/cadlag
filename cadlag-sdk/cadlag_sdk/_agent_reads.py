# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Research commands that read the platform."""



from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from cadlag_sdk._agent_frame import (
    UNREADABLE,
    AgentCommand,
    CommandRefused,
    UnreadableAnswer,
    UsageError,
    check_text,
    holds,
    wrong_answer,
)
from cadlag_sdk.client.models import PipelineRunResponse
from cadlag_sdk.client.modules.pipeline import _warn_run

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Sequence

    from cadlag_sdk.client import CadlagClient
    from cadlag_sdk.client.models import DeploymentResponse, LiveSessionResponse

# ── cadlag health ───────────────────────────────────────────────────────────


def _no_arguments(_parser: argparse.ArgumentParser) -> None:
    return


def _health(client: CadlagClient, _args: argparse.Namespace) -> object:
    return client.health()


HEALTH = AgentCommand(
    words=("health",),
    tool="health",
    summary="Show the platform's status and version.",
    description="""\
Show the platform's status and version.

Exit code 0 means the platform answered: read "status" (healthy or degraded)
and "dependencies" in the answer.
Exit code 1 means it answered with an HTTP error, as it does (503) while it
cannot reach its database.""",
    add_arguments=_no_arguments,
    call=_health,
)

# ── argument values ─────────────────────────────────────────────────────────


DEPLOYMENT_STATUSES = ("STARTING", "RUNNING", "STOPPING", "STOPPED", "ERROR")
SESSION_STATUSES = ("STARTING", "RUNNING", "PAUSED", "STOPPING", "STOPPED", "ERROR")

_CONFIG_KEY = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")


def record_id(text: str) -> str:
    """Return a record ID in its canonical form; anything but a UUID is a usage error.

    The SDK builds request paths from IDs, so an unchecked one could name another route.
    """
    try:
        return str(uuid.UUID(text))
    except ValueError:
        raise UsageError(f"{text!r} is not a record ID (a UUID)") from None


def check_kind(kind: str, offered: Sequence[str]) -> None:
    """Raise a usage error for a kind a command does not offer.

    The argument parser refuses it first on the command line; a caller that builds its own arguments has no parser.
    """
    if kind not in offered:
        raise UsageError(f"{kind!r} is not a kind this command offers; choose from {', '.join(offered)}")


def config_key(text: str) -> str:
    """Return a dotted configuration key; anything else is a usage error."""
    if _CONFIG_KEY.fullmatch(text) is None:
        raise UsageError(f"{text!r} is not a dotted configuration key")
    return text


def _record_ids(text: str) -> str:
    return ",".join(record_id(item) for item in text.split(","))


def _count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise UsageError(f"{text!r} is not a whole number of 0 or more")
    return value


def _flag(text: str) -> bool:
    if text not in ("true", "false"):
        raise UsageError(f"{text!r} is not true or false")
    return text == "true"


def _one_of(values: tuple[str, ...]) -> Callable[[str], str]:
    def check(text: str) -> str:
        if text not in values:
            raise UsageError(f"{text!r} is not one of {', '.join(values)}")
        return text

    return check


# ── lists ───────────────────────────────────────────────────────────────────

_Module = TypeVar("_Module")


class _ListTransport:
    """Passes requests on, and takes only a JSON list as an answer, of no more rows than the request asks for."""

    def __init__(self, transport: Any) -> None:
        self._transport = transport

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._transport.request(method, path, **kwargs)
        rows = response.json()
        limit = kwargs.get("params", {}).get("limit")
        if not isinstance(rows, list) or (limit is not None and len(rows) > limit):
            raise UnreadableAnswer("The answer is not the list that was asked for.")
        return response


def listing(module: _Module) -> _Module:
    """Return a copy of a client's module for its list methods, which read an empty object as an empty list."""
    copy: Any = type(module)
    listing: _Module = copy(_ListTransport(module._transport))  # type: ignore[attr-defined]
    return listing


_PAGE_KEYS = ("limit", "offset")


def _asked_of_rows(filters: dict[str, object], held_as: dict[str, str]) -> dict[str, object]:
    """Return what each row of a list must hold: the filters that name a value, by where a row holds them."""
    return {
        held_as.get(key, key): value
        for key, value in filters.items()
        if key not in _PAGE_KEYS and (key, value) != ("active_only", False)
    }


# ── paper deployments and sessions ──────────────────────────────────────────


def _paper_only(name: str, record: str, reason: str) -> CommandRefused:
    return CommandRefused(f"{name} {record} {reason}. This command serves paper deployments and sessions only.")


def read_paper_deployment(client: CadlagClient, deployment_id: str) -> DeploymentResponse:
    """Read a deployment, and refuse it unless it is a paper deployment.

    ``deployment_id`` is a checked record ID. The refusal names it and holds nothing else of the record.
    """
    try:
        deployment = client.deployments.get(deployment_id)
    except UNREADABLE:
        raise _paper_only("Deployment", deployment_id, "could not be read as a paper deployment") from None
    if not holds(deployment, {"id": deployment_id}):
        raise _paper_only("Deployment", deployment_id, "could not be read: the answer does not hold its ID")
    if deployment.mode != "paper":
        raise _paper_only("Deployment", deployment_id, "is not a paper deployment")
    return deployment


def read_paper_session(client: CadlagClient, session_id: str) -> LiveSessionResponse:
    """Read a session, and refuse it unless it is a paper session.

    ``session_id`` is a checked record ID. The refusal names it and holds nothing else of the record.
    """
    try:
        session = client.live.get_session(session_id)
    except UNREADABLE:
        raise _paper_only("Session", session_id, "could not be read as a paper session") from None
    if not holds(session, {"id": session_id}):
        raise _paper_only("Session", session_id, "could not be read: the answer does not hold its ID")
    if session.mode != "paper":
        raise _paper_only("Session", session_id, "is not a paper session")
    return session


def _of_paper_session(read: Callable[[CadlagClient, str], object]) -> Callable[[CadlagClient, str], object]:
    def read_after_lookup(client: CadlagClient, session_id: str) -> object:
        read_paper_session(client, session_id)
        try:
            answer = read(client, session_id)
        except UNREADABLE:
            raise _paper_only("Session", session_id, "could not be read as a paper session") from None
        for row in answer if isinstance(answer, list) else [answer]:
            # Positions and fills name no session, and an order's can be null.
            if not holds(row, {"session_id": session_id}, nullable=True):
                raise _paper_only("Session", session_id, "could not be read: the answer holds another session's rows")
        return answer

    return read_after_lookup


def _paper_list(
    name: str, read: Callable[..., Sequence[DeploymentResponse | LiveSessionResponse]]
) -> Callable[..., object]:
    """Return a list read that asks for paper rows, and refuses an answer with any other; the refusal quotes no row."""

    def read_checked(client: CadlagClient, **filters: object) -> object:
        filters = {**filters, "mode": "paper"}
        try:
            rows = read(client, **filters)
        except UNREADABLE:
            rows = None
        if rows is None or not all(holds(row, _asked_of_rows(filters, {})) for row in rows):
            raise _paper_only("The list of", name, f"could not be read as paper {name} only")
        return rows

    return read_checked


# ── cadlag get ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GetKind:
    """One kind of record ``cadlag get`` reads.

    Attributes:
        token: The kind's name on the command line.
        id_name: What its ``ID`` names, as the help says it.
        read_one: Reads the record of a checked ``ID``, or ``None`` when the kind takes no ``ID``.
        read_list: Reads the list with the filters as keyword arguments, or ``None`` when an ``ID`` is required.
        filters: Each ``--filter`` key of the list and the check that turns its text into a value.
        required_filters: The keys the list cannot do without.
        check_id: Checks an ``ID`` and returns the form ``read_one`` takes.
        id_field: Where the record holds its ``ID``, or ``None`` when it holds none or ``read_one`` compares it.
        id_nullable: Whether that field can be null.
        defaults: Filters a list is asked with when the command gives none.
        held_as: Where a listed row holds a filter's value, for a key that is not the field's name.
        warn: Raises the warnings a record carries, once its ``ID`` is compared, for a kind that carries any.
    """

    token: str
    id_name: str = ""
    read_one: Callable[[CadlagClient, str], object] | None = None
    read_list: Callable[..., object] | None = None
    filters: dict[str, Callable[[str], object]] = field(default_factory=dict)
    required_filters: tuple[str, ...] = ()
    check_id: Callable[[str], str] = record_id
    id_field: str | None = "id"
    id_nullable: bool = False
    defaults: dict[str, object] = field(default_factory=dict)
    held_as: dict[str, str] = field(default_factory=dict)
    warn: Callable[[Any], object] | None = None

    def read_record(self, client: CadlagClient, record: str) -> object:
        """Read the record of a checked ``ID``; an answer that holds another is an error."""
        if self.read_one is None:
            raise UsageError(f"{self.token} takes no ID")
        answer = self.read_one(client, record)
        if self.id_field is not None and not holds(answer, {self.id_field: record}, nullable=self.id_nullable):
            raise wrong_answer()
        if self.warn is not None:
            self.warn(answer)
        return answer

    def read_records(self, client: CadlagClient, given: dict[str, object]) -> object:
        """Read the list with checked filters; an answer with a row they leave out is an error."""
        if self.read_list is None:
            raise UsageError(f"{self.token} needs an ID ({self.id_name})")
        filters = {**self.defaults, **given}
        answer = self.read_list(client, **filters)
        asked = _asked_of_rows(filters, self.held_as)
        if asked and not (isinstance(answer, list) and all(holds(row, asked) for row in answer)):
            raise wrong_answer()
        return answer


_PAGE: dict[str, Callable[[str], object]] = {"limit": _count, "offset": _count}


def read_run(client: CadlagClient, record: str) -> PipelineRunResponse:
    """Read a pipeline run, and leave its warnings to the caller, which compares the run's ID first."""
    return client.pipeline._model("GET", f"/api/v1/pipeline/runs/{record}", PipelineRunResponse)


def _compared(client: CadlagClient, records: str) -> object:
    asked = records.split(",")
    answer = client.backtest.compare(asked)
    try:
        runs = [record_id(run) for run in answer.run_ids]
        scored = {record_id(run) for run in answer.metrics}
        best = asked[0] if answer.best_run_id is None else record_id(answer.best_run_id)
    except UsageError:  # One of them is no ID.
        raise wrong_answer() from None
    if runs != asked or scored != set(asked) or best not in asked:
        raise wrong_answer()
    return answer


_KINDS = (
    GetKind(
        "strategy",
        "strategy version ID",
        lambda client, record: client.strategies.get(record),
        lambda client, **filters: listing(client.strategies).list(**filters),
        {"status": str, "symbol": str, **_PAGE},
    ),
    GetKind(
        "strategy-bindings",
        "strategy version ID",
        lambda client, record: client.strategies.get_bindings(record),
        id_field="strategy_version_id",
        id_nullable=True,
    ),
    GetKind(
        "model",
        "model ID",
        lambda client, record: client.models.get(record),
        lambda client, **filters: listing(client.models).list(**filters),
        {"status": str, "framework": str, **_PAGE},
    ),
    GetKind("model-config", "model ID", lambda client, record: client.models.get_config(record), id_field="model_id"),
    GetKind(
        "dataset",
        "dataset ID",
        lambda client, record: client.datasets.get(record),
        lambda client, **filters: listing(client.datasets).list(**filters),
        {"symbol": str, "data_type": str, **_PAGE},
    ),
    GetKind(
        "dataset-version",
        "dataset version ID",
        lambda client, record: client.datasets.resolve_version(record),
        lambda client, **filters: listing(client.datasets).list_versions(**filters),
        {"dataset_id": record_id, "status": str},
        required_filters=("dataset_id",),
    ),
    GetKind(
        "feature-set",
        "feature set ID",
        lambda client, record: client.feature_sets.get(record),
        lambda client, **filters: listing(client.feature_sets).list(**filters),
        _PAGE,
    ),
    GetKind(
        "feature-set-version",
        "feature-set version ID",
        lambda client, record: client.feature_sets.resolve_version(record),
        lambda client, **filters: listing(client.feature_sets).list_versions(**filters),
        {"definition_id": record_id, "status": str},
    ),
    GetKind(
        "label-set",
        "label set ID",
        lambda client, record: client.label_sets.get(record),
        lambda client, **filters: listing(client.label_sets).list(**filters),
        _PAGE,
    ),
    GetKind(
        "label-set-version",
        "label-set version ID",
        lambda client, record: client.label_sets.get_version(record),
        lambda client, **filters: listing(client.label_sets).list_versions(**filters),
        {"definition_id": record_id, "feature_set_version_id": record_id, "status": str, **_PAGE},
    ),
    GetKind(
        "validation-report",
        "report ID",
        lambda client, record: client.validation.get_report(record),
        lambda client, **filters: listing(client.validation).list_reports(**filters),
        {"report_type": str, "strategy_version_id": record_id, "model_version_id": record_id, "limit": _count},
    ),
    GetKind(
        "promotion-status",
        "strategy version ID",
        lambda client, record: client.validation.get_promotion_eligibility(record),
        id_field=None,
    ),
    GetKind(
        "backtest-result",
        "backtest run ID",
        lambda client, record: client.backtest.get_result(record),
        lambda client, **filters: listing(client.backtest).list_results(**filters),
        {"strategy_version_id": record_id, **_PAGE},
        id_field="run_id",
        held_as={"strategy_version_id": "bindings.strategy_version_id"},
    ),
    GetKind(
        "backtest-sweep",
        "the sweep's parent run ID",
        lambda client, record: client.backtest.get_sweep_results(record),
        lambda client, **filters: listing(client.backtest).list_sweeps(**filters),
        {"strategy_version_id": record_id, **_PAGE},
        id_field="parent_run_id",
    ),
    GetKind(
        "backtest-comparison",
        "backtest run IDs joined by commas",
        _compared,
        check_id=_record_ids,
        id_field=None,
    ),
    GetKind(
        "pipeline-run",
        "pipeline run ID",
        read_run,
        lambda client, **filters: listing(client.pipeline).list_runs(**filters),
        {"status": str, "pipeline_type": str, **_PAGE},
        warn=_warn_run,
    ),
    GetKind(
        "experiment",
        "experiment ID",
        lambda client, record: client.experiments.get(record),
        lambda client, **filters: listing(client.experiments).list(**filters),
        {"status": str, "model_version": str, **_PAGE},
    ),
    GetKind(
        "risk-profile",
        "risk profile ID",
        lambda client, record: client.risk.get_profile(record),
        lambda client, **filters: listing(client.risk).list_profiles(**filters),
        {"active_only": _flag},
        defaults={"active_only": True},
        held_as={"active_only": "is_active"},
    ),
    GetKind(
        "config",
        "dotted configuration key",
        lambda client, key: client.config.get_value(key),
        lambda client: client.config.get_config(),
        check_id=config_key,
        id_field="key_path",
    ),
    GetKind("catalog", read_list=lambda client: client.data.get_catalog()),
    GetKind(
        "deployment",
        "paper deployment ID",
        read_paper_deployment,
        _paper_list("deployments", lambda client, **filters: listing(client.deployments).list(**filters)),
        {"status": _one_of(DEPLOYMENT_STATUSES), **_PAGE},
    ),
    GetKind(
        "session",
        "paper session ID",
        read_paper_session,
        _paper_list("sessions", lambda client, **filters: listing(client.live).list_sessions(**filters)),
        {"deployment_id": record_id, "status": _one_of(SESSION_STATUSES), **_PAGE},
    ),
    GetKind(
        "session-positions",
        "paper session ID",
        _of_paper_session(lambda client, record: listing(client.live).get_positions(record)),
        id_field=None,
    ),
    GetKind(
        "session-orders",
        "paper session ID",
        _of_paper_session(lambda client, record: listing(client.live).get_orders(record)),
        id_field=None,
    ),
    GetKind(
        "session-fills",
        "paper session ID",
        _of_paper_session(lambda client, record: listing(client.live).get_fills(record)),
        id_field=None,
    ),
    GetKind(
        "session-metrics",
        "paper session ID",
        _of_paper_session(lambda client, record: client.live.get_metrics(record)),
        id_field=None,
    ),
)

GET_KINDS: dict[str, GetKind] = {kind.token: kind for kind in _KINDS}


def parse_filters(kind: GetKind, raw: Sequence[str]) -> dict[str, object]:
    """Return the ``--filter KEY=VALUE`` texts as the list's arguments; one it cannot use is a usage error."""
    filters: dict[str, object] = {}
    for text in raw:
        key, separator, value = text.partition("=")
        if not separator:
            raise UsageError(f"--filter {text!r} is not KEY=VALUE")
        if key not in kind.filters:
            offered = ", ".join(kind.filters) or "none"
            raise UsageError(f"{kind.token} has no filter {key!r}; its filters: {offered}")
        if key in filters:
            raise UsageError(f"--filter {key} is given more than once")
        check_text(f"--filter {key}", value)
        try:
            filters[key] = kind.filters[key](value)
        except UsageError as exc:
            raise UsageError(f"--filter {key}: {exc}") from None
    for key in kind.required_filters:
        if key not in filters:
            raise UsageError(f"a {kind.token} list needs --filter {key}=VALUE")
    return filters


def get_call(client: CadlagClient, args: argparse.Namespace) -> object:
    """Read one record of a kind, or its list when no ``ID`` is given."""
    check_kind(args.kind, tuple(GET_KINDS))
    kind = GET_KINDS[args.kind]
    if args.id is None:
        return kind.read_records(client, parse_filters(kind, args.filter))
    if kind.read_one is None:
        raise UsageError(f"{kind.token} takes no ID")
    if args.filter:
        raise UsageError("--filter goes with a list, not with an ID")
    return kind.read_record(client, kind.check_id(args.id))


def _add_get_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "kind", metavar="KIND", choices=tuple(GET_KINDS), help="The kind of record, from the list above."
    )
    parser.add_argument("id", metavar="ID", nargs="?", help="The record to read; without it, the kind's list.")
    parser.add_argument(
        "--filter",
        metavar="KEY=VALUE",
        action="append",
        default=[],
        help="Narrow a list by one of its filters; repeat it for more than one.",
    )


def _kind_help(kind: GetKind) -> str:
    lines = [f"  {kind.token}"]
    if kind.read_one is not None:
        lines.append(f"      ID: {kind.id_name}{' (required)' if kind.read_list is None else ''}")
    if kind.read_list is not None:
        names = [f"{key} (required)" if key in kind.required_filters else key for key in kind.filters]
        lines.append(f"      list filters: {', '.join(names) or 'none'}")
    return "\n".join(lines)


GET = AgentCommand(
    words=("get",),
    tool="get",
    summary="Read one record, or a list of records.",
    description=f"""\
Read one record by its ID, or a kind's list when no ID is given.

The deployment and session kinds show paper deployments and sessions only:
their lists hold no others, and the ID of a live one is refused.

Kinds, with what ID names and the --filter keys of the list:

{chr(10).join(_kind_help(kind) for kind in _KINDS)}""",
    add_arguments=_add_get_arguments,
    call=get_call,
)
