# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Research commands that add records and data, start and cancel runs, run backtests and stage parameters."""





from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cadlag_sdk._agent_frame import (
    UNREADABLE,
    AgentCommand,
    BodyRoute,
    CommandRefused,
    RunNotCompleted,
    UsageError,
    WaitTimeout,
    body_of,
    check_choice,
    encode_body,
    holds,
    send_body,
    wrong_answer,
)
from cadlag_sdk._agent_reads import check_kind, read_run, record_id
from cadlag_sdk.client._transport import call_read_timeout
from cadlag_sdk.client.exceptions import CadlagError
from cadlag_sdk.client.models import (
    BacktestResultResponse,
    DatasetResponse,
    DatasetVersionResponse,
    ExperimentResponse,
    FeatureSetResponse,
    FeatureSetVersionResponse,
    IngestResultResponse,
    ModelArtifactResponse,
    PipelineRunResponse,
    RiskProfileResponse,
    StrategyVersionResponse,
)
from cadlag_sdk.client.modules.data import _warn_ingest
from cadlag_sdk.client.modules.pipeline import _warn_run
from cadlag_sdk.client.modules.strategies import _warn as _warn_strategy

if TYPE_CHECKING:
    from collections.abc import Callable

    from cadlag_sdk.client import CadlagClient

# ── cadlag register ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RegisterKind:
    """One kind of record ``cadlag register`` adds.

    Attributes:
        token: The kind's name on the command line.
        route: The route its body goes to.
        parent: What its ``ID`` names, or an empty text when the kind takes no ``ID``.
        parent_field: Where the new record holds that ``ID``, or an empty text when the answer has none.
    """

    token: str
    route: BodyRoute
    parent: str = ""
    parent_field: str = ""


_REGISTER_KINDS = (
    RegisterKind(
        "dataset",
        BodyRoute("datasets", "POST", "/api/v1/datasets/", DatasetResponse),
    ),
    RegisterKind(
        "dataset-version",
        BodyRoute("datasets", "POST", "/api/v1/datasets/{id}/freeze", DatasetVersionResponse),
        "the dataset to freeze",
        "dataset_id",
    ),
    RegisterKind(
        "feature-set",
        BodyRoute("feature_sets", "POST", "/api/v1/feature-sets/", FeatureSetResponse),
    ),
    RegisterKind(
        "feature-set-version",
        BodyRoute("feature_sets", "POST", "/api/v1/feature-sets/{id}/versions", FeatureSetVersionResponse),
        "the feature set",
        "definition_id",
    ),
    RegisterKind(
        "model",
        BodyRoute("models", "POST", "/api/v1/models/", ModelArtifactResponse),
    ),
    RegisterKind(
        "strategy",
        BodyRoute("strategies", "POST", "/api/v1/strategies/", StrategyVersionResponse),
    ),
    RegisterKind(
        "risk-profile",
        BodyRoute("risk", "POST", "/api/v1/risk/profiles", RiskProfileResponse),
    ),
    RegisterKind(
        "experiment",
        BodyRoute("experiments", "POST", "/api/v1/experiments", ExperimentResponse),
    ),
    RegisterKind(
        "experiment-metric",
        BodyRoute("experiments", "POST", "/api/v1/experiments/{id}/metrics", None),
        "the experiment",
    ),
)

REGISTER_KINDS: dict[str, RegisterKind] = {kind.token: kind for kind in _REGISTER_KINDS}


def _register(client: CadlagClient, args: argparse.Namespace) -> object:
    check_kind(args.kind, tuple(REGISTER_KINDS))
    kind = REGISTER_KINDS[args.kind]
    if args.id is None:
        if kind.parent:
            raise UsageError(f"{kind.token} needs an ID ({kind.parent})")
        parent = None
    elif kind.parent:
        parent = record_id(args.id)
    else:
        raise UsageError(f"{kind.token} takes no ID")
    asked = {kind.parent_field: parent} if kind.parent_field else None
    return send_body(client, kind.route, encode_body(body_of(args)), parent, asked)


def _add_register_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "kind", metavar="KIND", choices=tuple(REGISTER_KINDS), help="The kind of record, from the list above."
    )
    parser.add_argument("id", metavar="ID", nargs="?", help="The parent record, for the kinds that name one.")


def _register_kind_help(kind: RegisterKind) -> str:
    lines = [f"  {kind.token}", f"      body: {kind.route.method} {kind.route.path}"]
    if kind.parent:
        lines.append(f"      ID: {kind.parent} (required)")
    return "\n".join(lines)


REGISTER = AgentCommand(
    words=("register",),
    tool="register",
    summary="Add a record: a dataset, feature set, model, strategy version and more.",
    description=f"""\
Add one record.

The body is one JSON object, sent as it is to the kind's route. The platform
answers a wrong or missing key with an error that names it. The ID of a parent
record is an argument, not a key of the body.

Kinds, with the route that takes the body and what ID names:

{chr(10).join(_register_kind_help(kind) for kind in _REGISTER_KINDS)}""",
    add_arguments=_add_register_arguments,
    call=_register,
    body="the body of the kind's register route",
)

# ── cadlag data ingest ──────────────────────────────────────────────────────


INGEST_ROUTE = BodyRoute("data", "POST", "/api/v1/data/ingest", IngestResultResponse, _warn_ingest)


def _no_arguments(_parser: argparse.ArgumentParser) -> None:
    return


def _data_ingest(client: CadlagClient, args: argparse.Namespace) -> object:
    body = body_of(args)
    encoded = encode_body(body)
    if "on_existing" in body and body["on_existing"] != "keep":
        raise CommandRefused(
            f"The body sets on_existing to {json.dumps(body['on_existing'])}. "
            'This command keeps stored bars: leave on_existing out, or set it to "keep".'
        )
    return send_body(client, INGEST_ROUTE, encoded)


DATA_INGEST = AgentCommand(
    words=("data", "ingest"),
    tool="ingest",
    summary="Ingest bars, keeping the stored ones.",
    description="""\
Ingest bars of one symbol and interval.

A stored bar is kept as it is, and only times not yet stored are added. A body
that sets on_existing to anything but "keep" is refused.

An ingest answers when its work is done, and can first wait for another one of
the same bars, by default for up to 300 seconds. Pass a longer --read-timeout
when it may take more than the default. After a timeout or an HTTP 500, bars may
have been stored; the same ingest is safe to repeat.""",
    add_arguments=_no_arguments,
    call=_data_ingest,
    body="POST /api/v1/data/ingest",
)

# ── cadlag train, validate, predictions and runs cancel ─────────────────────

WAIT_INTERVAL_SECONDS = 5
DEFAULT_WAIT_TIMEOUT_SECONDS = 3600
RUN_ENDS = ("COMPLETED", "FAILED", "CANCELLED")

TRAINING_ROUTE = BodyRoute("pipeline", "POST", "/api/v1/pipeline/training", PipelineRunResponse, _warn_run)
VALIDATION_ROUTE = BodyRoute("pipeline", "POST", "/api/v1/pipeline/validation", PipelineRunResponse, _warn_run)
PREDICTIONS_ROUTE = BodyRoute(
    "pipeline", "POST", "/api/v1/pipeline/predictions/materialize", PipelineRunResponse, _warn_run
)
CANCEL_ROUTE = BodyRoute("pipeline", "POST", "/api/v1/pipeline/runs/{id}/cancel", PipelineRunResponse, _warn_run)


def _check_wait_timeout(seconds: object, given: object) -> float:
    if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and 0 < seconds < math.inf:
        return seconds
    raise UsageError(f"{given!r} is not a number of seconds above 0")


def wait_timeout_seconds(text: str) -> float:
    """Return the value of ``--wait-timeout``, a number above 0."""
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    try:
        return _check_wait_timeout(seconds, text)
    except UsageError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _wait_bound(args: argparse.Namespace) -> float | None:
    """Return how many seconds a command waits for its run, or ``None`` when it does not wait."""
    given = getattr(args, "wait_timeout", None)
    if not getattr(args, "wait", False):
        if given is not None:
            raise UsageError("--wait-timeout goes with --wait")
        return None
    return DEFAULT_WAIT_TIMEOUT_SECONDS if given is None else _check_wait_timeout(given, given)


def run_id_of(run: PipelineRunResponse) -> str:
    """Return the ID of a run just started in its canonical form, so that it can be read."""
    # The ID becomes part of a path, so an answer's own text is never used as it is.
    try:
        return record_id(run.id)
    except UsageError:
        raise CadlagError(
            "The run was started, but the platform's answer names no valid run ID, so the command cannot wait for it. "
            "Find the run with: cadlag get pipeline-run"
        ) from None


def _warn_of_new(run: PipelineRunResponse, given: Counter[str]) -> None:
    """Raise the run's warnings that ``given`` does not count yet, and count them."""
    left = Counter(given)
    for message in run.warnings:
        if left[message]:
            left[message] -= 1
        else:
            given[message] += 1
            warnings.warn(message, UserWarning, stacklevel=2)


def wait_for_run(
    client: CadlagClient, run: PipelineRunResponse, wait_timeout: float, read_timeout: float
) -> PipelineRunResponse:
    """Read a run every 5 seconds until it ends, for at most ``wait_timeout`` seconds, and return it completed.

    ``run`` is the answer of its start, whose warnings have been given. A run that ends in another way raises
    ``RunNotCompleted``. At the bound ``WaitTimeout`` holds the run as last answered in time; the run keeps going.
    """
    deadline = time.monotonic() + wait_timeout
    run_id = run_id_of(run)
    given = Counter(run.warnings)

    def time_left() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise WaitTimeout(
                f"Run {run_id} had not ended after {wait_timeout:g} seconds. It keeps going; "
                f"read it with: cadlag get pipeline-run {run_id}",
                run,
            )
        return left

    while run.status not in RUN_ENDS:
        time.sleep(min(WAIT_INTERVAL_SECONDS, time_left()))
        left = time_left()
        try:
            # Each try waits at most the time left; the client's retries follow their own schedule.
            with call_read_timeout(min(read_timeout, left)):
                answer = read_run(client, run_id)
        except (CadlagError, *UNREADABLE):
            time_left()  # An error that comes after the bound is not used.
            raise
        time_left()  # Nor is an answer.
        if not holds(answer, {"id": run_id}):
            raise wrong_answer()
        run = answer
        _warn_of_new(run, given)
    if run.status != "COMPLETED":
        raise RunNotCompleted(f"Run {run_id} ended {run.status}.", run)
    return run


def _starter(route: BodyRoute) -> Callable[[CadlagClient, argparse.Namespace], object]:
    """Return the call of a command that starts a run at a route, and waits for it when asked to."""

    def start(client: CadlagClient, args: argparse.Namespace) -> object:
        body = encode_body(body_of(args))
        bound = _wait_bound(args)
        run = send_body(client, route, body)
        if bound is None or not isinstance(run, PipelineRunResponse):
            return run
        given = getattr(args, "read_timeout", None)
        return wait_for_run(client, run, bound, client._config.read_timeout if given is None else given)

    return start


def _add_wait_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wait",
        action="store_true",
        help=f"Read the run every {WAIT_INTERVAL_SECONDS} seconds until it ends. "
        "Exit code 1 means it failed or was cancelled.",
    )
    parser.add_argument(
        "--wait-timeout",
        metavar="SECONDS",
        type=wait_timeout_seconds,
        help="With --wait, how long to wait before leaving the run going, with exit code 3 "
        f"(default: {DEFAULT_WAIT_TIMEOUT_SECONDS}).",
    )


TRAIN = AgentCommand(
    words=("train",),
    tool="train",
    summary="Start a training run.",
    description="""\
Start a training run and show it.

The run is shown as it starts; "cadlag get pipeline-run" reads it later. With
"chain_validation" true in the body, the run validates its model when training
ends. A body with a key starting "chained_" is refused.""",
    add_arguments=_add_wait_arguments,
    call=_starter(TRAINING_ROUTE),
    body="POST /api/v1/pipeline/training",
)

VALIDATE = AgentCommand(
    words=("validate",),
    tool="validate",
    summary="Start a validation run.",
    description="""\
Start a validation run and show it.

The run is shown as it starts; "cadlag get pipeline-run" reads it later. It
writes the TRADING report only: the PREDICTIVE evidence of a model comes from a
training run with "chain_validation". A body with a key starting "chained_" is
refused.""",
    add_arguments=_add_wait_arguments,
    call=_starter(VALIDATION_ROUTE),
    body="POST /api/v1/pipeline/validation",
)

PREDICTIONS = AgentCommand(
    words=("predictions",),
    tool="materialize_predictions",
    summary="Start a run that computes and stores a model's predictions.",
    description="""\
Start a run that computes and stores a model's predictions, and show it.

The run is shown as it starts; "cadlag get pipeline-run" reads it later. The
body can leave out "feature_set_version_id": the run then picks a version that
fits, or builds one.""",
    add_arguments=_add_wait_arguments,
    call=_starter(PREDICTIONS_ROUTE),
    body="POST /api/v1/pipeline/predictions/materialize",
)


def _runs_cancel(client: CadlagClient, args: argparse.Namespace) -> object:
    run = record_id(args.id)
    return send_body(client, CANCEL_ROUTE, None, run, {"id": run})


def _add_run_id(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("id", metavar="ID", help="The pipeline run's ID.")


RUNS_CANCEL = AgentCommand(
    words=("runs", "cancel"),
    tool="cancel_run",
    summary="Ask the platform to cancel a pipeline run.",
    description="""\
Ask the platform to cancel a pipeline run.

The answer is the run as it is when the request is read, which can be before it
ends: read its end with "cadlag get pipeline-run". A feature build that a
predictions run has started finishes first.""",
    add_arguments=_add_run_id,
    call=_runs_cancel,
)

# ── cadlag backtest ─────────────────────────────────────────────────────────

BACKTEST_ROUTE = BodyRoute("backtest", "POST", "/api/v1/backtest/run", BacktestResultResponse)
BACKTEST_MODES = ("research", "simulation")


def _backtest(client: CadlagClient, args: argparse.Namespace) -> object:
    check_choice("MODE", args.mode, BACKTEST_MODES)
    body = {**body_of(args), "mode": args.mode}
    if args.promotion_grade:
        body["promotion_grade"] = True
    return send_body(client, BACKTEST_ROUTE, encode_body(body))


def _add_backtest_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "mode", metavar="MODE", choices=BACKTEST_MODES, help="The backtest's mode: research or simulation."
    )
    parser.add_argument("--promotion-grade", action="store_true", help="Ask for a promotion-grade run.")


BACKTEST = AgentCommand(
    words=("backtest",),
    tool="backtest",
    summary="Run a research or promotion-grade backtest.",
    description="""\
Run one backtest and show its result.

MODE sets the body's "mode", and --promotion-grade sets "promotion_grade" to
true; each replaces the same key of the body.

A backtest answers when it is done. Pass a longer --read-timeout when it may
take more than the default. After a timeout the run may still finish; read it
with "cadlag get backtest-result".""",
    add_arguments=_add_backtest_arguments,
    call=_backtest,
    body="POST /api/v1/backtest/run",
)

# ── cadlag params stage ─────────────────────────────────────────────────────

PARAMS_ROUTE = BodyRoute("strategies", "PUT", "/api/v1/strategies/{id}/params", StrategyVersionResponse, _warn_strategy)


def _params_stage(client: CadlagClient, args: argparse.Namespace) -> object:
    strategy = record_id(args.strategy)
    return send_body(client, PARAMS_ROUTE, encode_body(body_of(args)), strategy, {"id": strategy})


def _add_params_stage_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("strategy", metavar="STRATEGY", help="The strategy version's ID.")


PARAMS_STAGE = AgentCommand(
    words=("params", "stage"),
    tool="stage_params",
    summary="Write a strategy version's next parameter revision.",
    description="""\
Write the next parameter revision of a strategy version.

The body is {"selected_params": <object or null>}: the parameter values
themselves, not the path of a file. A running session keeps the values it
started with until it is resumed on a named revision.""",
    add_arguments=_add_params_stage_arguments,
    call=_params_stage,
    body="PUT /api/v1/strategies/{id}/params",
)
