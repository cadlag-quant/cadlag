# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the research commands: their output, exit codes, options, bodies, reads and refusals."""



from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import inspect
import io
import json
import os
import signal
import subprocess
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, get_args, get_origin

import httpx
import pandas as pd
import pytest
from pydantic import BaseModel

import cadlag_sdk
from cadlag_sdk import (
    _agent_actions,
    _agent_commands,
    _agent_conform,
    _agent_conform_child,
    _agent_research,
    cli,
)
from cadlag_sdk._agent_frame import (
    AgentCommand,
    BodyRoute,
    CheckFailed,
    CheckNotCompleted,
    CommandFailure,
    CommandRefused,
    RunNotCompleted,
    UsageError,
    WaitTimeout,
    execute,
    run_command,
)
from cadlag_sdk._agent_lineage import LINEAGE_INSPECT
from cadlag_sdk._agent_reads import GET
from cadlag_sdk.client import CadlagClient, _transport
from cadlag_sdk.client.models import (
    AuditEventResponse,
    BacktestComparisonResponse,
    BacktestResultResponse,
    CatalogResponse,
    ConfigResponse,
    ConfigValueResponse,
    DatasetResponse,
    DatasetVersionResponse,
    DeploymentChainResponse,
    DeploymentResponse,
    ExperimentResponse,
    FeatureSetResponse,
    FeatureSetVersionResponse,
    FillResponse,
    IngestResultResponse,
    LabelSetResponse,
    LabelSetVersionResponse,
    LiveMetricsResponse,
    LiveSessionResponse,
    ModelArtifactResponse,
    ModelConfigResponse,
    OrderResponse,
    PipelineRunResponse,
    PositionResponse,
    PromotionEligibilityResponse,
    RiskProfileResponse,
    StrategyVersionResponse,
    SweepHistoryResponse,
    SweepResultResponse,
    ValidationReportResponse,
    VersionBindingsResponse,
)
from cadlag_sdk.features import BaseFeatureBuilder, FeatureSettingDef, check_builder_conformance
from cadlag_sdk.labels import BaseLabelBuilder, LabelColumn, LabelSchema, LabelSpec, check_label_builder_conformance
from cadlag_sdk.labels.base import _PATH_RE

_HEALTH = "/api/v1/health"
_HEALTHY = {"status": "healthy", "version": "1.2.0"}


class _Platform:
    """A stub platform: answers by method and path, and keeps every request it receives.

    A reply is a JSON body, a whole ``httpx.Response``, an httpx error class to raise or a function of the request
    that returns the body, the response or the error.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: dict[tuple[str, str], object] = {("GET", _HEALTH): _HEALTHY}

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.get((request.method, request.url.path), httpx.Response(404, json={"detail": "no record"}))
        if isinstance(reply, type) and issubclass(reply, httpx.TransportError):
            raise reply("stub failure", request=request)
        if callable(reply):
            reply = reply(request)
        if isinstance(reply, httpx.TransportError):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    @property
    def calls(self) -> list[tuple[str, str]]:
        return [(request.method, request.url.path) for request in self.requests]

    @property
    def read_timeouts(self) -> list[float]:
        return [request.extensions["timeout"]["read"] for request in self.requests]


def _not_json(text: str) -> object:
    raise ValueError(f"{text} is not JSON")


@dataclass(frozen=True)
class _Result:
    code: object
    out: str
    err: str

    @property
    def document(self) -> dict[str, Any]:
        """The one JSON object standard output holds; anything beside it fails the parse."""
        parsed = json.loads(self.out, parse_constant=_not_json)
        assert isinstance(parsed, dict)
        return parsed


Run = Callable[..., _Result]
_POPEN = subprocess.Popen


def _refuse_child(*_argv: object, **_settings: object) -> object:
    pytest.fail("a child process was started")


@pytest.fixture(autouse=True)
def platform(monkeypatch: pytest.MonkeyPatch) -> _Platform:
    """Route every HTTP client to a stub platform, with no retry delay, provider command or version check."""
    stub = _Platform()
    http_client = httpx.Client

    def build(**settings: Any) -> httpx.Client:
        return http_client(transport=httpx.MockTransport(stub.answer), **settings)

    monkeypatch.setattr(httpx, "Client", build)
    monkeypatch.setattr(_transport, "time", SimpleNamespace(sleep=lambda _seconds: None))
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **_group: [])
    monkeypatch.setattr(cadlag_sdk, "__version__", "1.2.0.dev0")
    monkeypatch.setattr(subprocess, "Popen", _refuse_child)
    monkeypatch.delenv("CADLAG_BASE_URL", raising=False)
    return stub


@pytest.fixture
def final_sdk_version(platform: _Platform, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the SDK a final version, so a client's first request also reads the platform's version."""
    monkeypatch.setattr(cadlag_sdk, "__version__", "1.2.0")


@pytest.fixture
def run(capsys: pytest.CaptureFixture[str]) -> Run:
    """Run ``cadlag`` with the given arguments and return its exit code and both output streams."""

    def call(*argv: str) -> _Result:
        with pytest.raises(SystemExit) as stopped:
            cli.main(argv)
        captured = capsys.readouterr()
        return _Result(stopped.value.code, captured.out, captured.err)

    return call


def _stub_command(
    call: Callable[[CadlagClient, argparse.Namespace], object], words: tuple[str, ...] = ("stub",)
) -> AgentCommand:
    return AgentCommand(
        words=words,
        tool=None,
        summary="A stub.",
        description="A stub.",
        add_arguments=lambda _parser: None,
        call=call,
    )


def _raising(error: Exception) -> AgentCommand:
    def call(_client: CadlagClient, _args: argparse.Namespace) -> object:
        raise error

    return _stub_command(call)


def _frame_args(**changes: object) -> argparse.Namespace:
    return argparse.Namespace(**{"url": None, "json": True, "read_timeout": None, **changes})


# ── one document, warnings and logs ─────────────────────────────────────────


def test_json_output_is_one_document_on_standard_output(run: Run) -> None:
    result = run("health", "--json")

    assert result.code == 0
    assert result.document == {"ok": True, "command": "health", "data": _HEALTHY, "warnings": []}
    assert result.err == ""


def test_version_warning_goes_into_warnings_not_standard_error(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cadlag_sdk, "__version__", "1.2.0")
    platform.replies["GET", _HEALTH] = {"status": "healthy", "version": "1.3.0"}

    result = run("health", "--json")

    assert result.code == 0
    (warning,) = result.document["warnings"]
    assert warning["type"] == "ServerVersionWarning"
    assert "Cadlag server 1.3.0 and cadlag-sdk 1.2.0" in warning["message"]
    assert result.err == ""


def test_output_a_call_prints_goes_to_standard_error(capsys: pytest.CaptureFixture[str]) -> None:
    def call(_client: CadlagClient, _args: argparse.Namespace) -> object:
        print("a stray line")
        _transport.logger.warning("a stray event")
        return {"done": True}

    code = run_command(_stub_command(call), argparse.ArgumentParser(), _frame_args())

    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out) == {"ok": True, "command": "stub", "data": {"done": True}, "warnings": []}
    assert "a stray line" in captured.err
    assert "a stray event" in captured.err


def test_plain_text_prints_the_same_content(run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cadlag_sdk, "__version__", "1.2.0")
    healthy = {"status": "healthy", "version": "1.3.0"}
    platform.replies["GET", _HEALTH] = healthy
    success = run("health")
    body = {"status": "unhealthy"}
    platform.replies["GET", _HEALTH] = httpx.Response(503, json=body)
    failure = run("health")

    data, _, warning = success.out.partition("\nwarning: ServerVersionWarning: ")
    assert success.code == 0
    assert json.loads(data) == healthy
    assert warning.startswith("Cadlag server 1.3.0") and warning.count("\n") == 1
    headline, _, detail = failure.out.partition("\n")
    assert failure.code == 1
    assert headline == "error: CadlagError (HTTP 503): Unexpected HTTP 503"
    assert json.loads(detail) == body


# ── failures and exit codes ─────────────────────────────────────────────────

_PRO_BODY = {
    "error": "Pro feature required",
    "capability": "composite_strategy",
    "docs_url": "https://docs.example/pro",
}


@pytest.mark.parametrize(
    ("status", "body", "error_type"),
    [
        (402, _PRO_BODY, "ProFeatureRequiredError"),
        (404, {"detail": "no such record"}, "NotFoundError"),
        (503, {"status": "unhealthy"}, "CadlagError"),
    ],
)
def test_platform_http_error_exits_1_with_its_status_and_body(
    run: Run, platform: _Platform, status: int, body: dict[str, str], error_type: str
) -> None:
    platform.replies["GET", _HEALTH] = httpx.Response(status, json=body)

    result = run("health", "--json")

    assert result.code == 1
    document = result.document
    assert document.keys() == {"ok", "command", "error", "warnings"}
    assert document["ok"] is False and document["command"] == "health"
    assert document["error"].keys() == {"type", "status_code", "message", "detail"}
    assert document["error"]["type"] == error_type
    assert document["error"]["status_code"] == status
    assert document["error"]["detail"] == body


@pytest.mark.parametrize(
    ("failure", "error_type", "event"),
    [
        (httpx.ConnectError, "ConnectionError", "request_network_error"),
        (httpx.ReadTimeout, "TimeoutError", "request_timeout"),
    ],
)
def test_unreachable_platform_or_transport_timeout_exits_3(
    run: Run, platform: _Platform, failure: type[httpx.TransportError], error_type: str, event: str
) -> None:
    platform.replies["GET", _HEALTH] = failure

    result = run("health", "--json")

    assert result.code == 3
    assert result.document["error"] == {
        "type": error_type,
        "status_code": None,
        "message": "stub failure",
        "detail": None,
    }
    assert result.err.count(event) == 4  # The first try and the three retries.


@pytest.mark.parametrize(
    "arguments",
    [*(("--read-timeout", value) for value in ("0", "-1", "3601", "nan", "inf", "abc")), ("--no-such-option",)],
    ids=" ".join,
)
def test_usage_error_exits_2_with_nothing_on_standard_output(
    run: Run, platform: _Platform, arguments: tuple[str, ...]
) -> None:
    result = run("health", "--json", *arguments)

    assert result.code == 2
    assert result.out == ""
    assert "usage: cadlag" in result.err
    assert platform.calls == []


@pytest.mark.parametrize(
    ("error_class", "code"),
    [(CommandRefused, 1), (RunNotCompleted, 1), (WaitTimeout, 3), (CheckNotCompleted, 1), (CheckFailed, 1)],
)
def test_command_failures_take_their_type_and_exit_code(error_class: type[CommandFailure], code: int) -> None:
    detail = {"status": "RUNNING"}

    with CadlagClient() as client:
        document, exit_code = execute(_raising(error_class("why", detail)), _frame_args(), client)

    assert exit_code == code
    assert document == {
        "ok": False,
        "command": "stub",
        "error": {"type": error_class.__name__, "status_code": None, "message": "why", "detail": detail},
        "warnings": [],
    }


def test_an_unexpected_error_still_writes_one_document(capsys: pytest.CaptureFixture[str]) -> None:
    code = run_command(_raising(ValueError("odd answer")), argparse.ArgumentParser(), _frame_args())

    captured = capsys.readouterr()
    assert code == 1
    assert json.loads(captured.out)["error"] == {
        "type": "ValueError",
        "status_code": None,
        "message": "odd answer",
        "detail": None,
    }
    assert "Traceback" in captured.err and "ValueError: odd answer" in captured.err


@pytest.mark.parametrize("error", [ValueError("odd value"), RecursionError("odd depth"), RuntimeError("odd state")])
def test_a_local_error_after_an_answer_does_not_blame_the_platform(
    platform: _Platform, capsys: pytest.CaptureFixture[str], error: Exception
) -> None:
    def call(client: CadlagClient, _args: argparse.Namespace) -> object:
        client.health()
        raise error

    code = run_command(_stub_command(call), argparse.ArgumentParser(), _frame_args())

    captured = capsys.readouterr()
    assert code == 1
    assert (json.loads(captured.out)["error"]["type"], json.loads(captured.out)["error"]["message"]) == (
        type(error).__name__,
        str(error),
    )
    assert "Traceback" in captured.err


@pytest.mark.parametrize("variable", [False, True], ids=["option", "variable"])
@pytest.mark.parametrize("line", ["health", "data ingest"])
@pytest.mark.usefixtures("final_sdk_version")
def test_an_address_that_cannot_be_sent_is_a_usage_error(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, line: str, variable: bool
) -> None:
    address = "http://platform.test:8000/a\udcff"
    _type_body(monkeypatch, {})
    if variable:
        monkeypatch.setenv("CADLAG_BASE_URL", address)

    message = _refused_as_usage(run, platform, *line.split(), *(() if variable else ("--url", address)))

    assert "is not text that can be sent" in message and "platform answered" not in message


def test_a_request_that_fails_to_encode_keeps_its_own_error(
    platform: _Platform, capsys: pytest.CaptureFixture[str]
) -> None:
    command = _stub_command(lambda client, _args: client.health())

    with CadlagClient(base_url="http://platform.test/a\udcff") as client:
        document, code = execute(command, _frame_args(), client)

    error = document["error"]
    assert isinstance(error, dict)
    assert (code, error["type"], platform.calls) == (1, "UnicodeEncodeError", [])
    assert "platform answered" not in str(error["message"]) and "Traceback" in capsys.readouterr().err


# ── commands of two words ───────────────────────────────────────────────────


def test_commands_of_two_words_share_the_parser_of_their_first_word(run: Run, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = tuple(_stub_command(lambda _client, _args: None, ("stub", word)) for word in ("one", "two"))
    monkeypatch.setattr(_agent_commands, "AGENT_COMMANDS", commands)
    monkeypatch.setitem(_agent_commands._GROUP_SUMMARIES, "stub", "Stubs.")

    for word in ("one", "two"):
        result = run("stub", word, "--json")
        assert result.code == 0
        assert result.document == {"ok": True, "command": f"stub {word}", "data": None, "warnings": []}
    alone = run("stub")
    assert alone.code == 2
    assert alone.out == ""


def test_a_command_of_three_words_is_refused() -> None:
    with pytest.raises(ValueError, match="one or two words"):
        _stub_command(lambda _client, _args: None, ("one", "two", "three"))


# ── address and read timeout ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("arguments", "variable", "expected"),
    [
        (("--url", "http://option.test:1/"), "http://variable.test:2", "http://option.test:1"),
        ((), "http://variable.test:2", "http://variable.test:2"),
        ((), None, "http://localhost:8000"),
        ((), "", "http://localhost:8000"),
    ],
    ids=["option", "variable", "default", "empty variable"],
)
def test_address_is_url_then_environment_then_default(
    run: Run,
    platform: _Platform,
    monkeypatch: pytest.MonkeyPatch,
    arguments: tuple[str, ...],
    variable: str | None,
    expected: str,
) -> None:
    if variable is not None:
        monkeypatch.setenv("CADLAG_BASE_URL", variable)

    assert run("health", *arguments).code == 0

    assert [str(request.url) for request in platform.requests] == [f"{expected}{_HEALTH}"]


@pytest.mark.parametrize(("arguments", "expected"), [(("--read-timeout", "120"), 120.0), ((), 30.0)])
def test_read_timeout_sets_the_read_timeout_of_each_request(
    run: Run, platform: _Platform, arguments: tuple[str, ...], expected: float
) -> None:
    assert run("health", *arguments).code == 0

    assert platform.read_timeouts == [expected]


def test_execute_applies_a_read_timeout_to_its_own_call_only(platform: _Platform) -> None:
    command = _stub_command(lambda client, _args: client.health())

    with CadlagClient() as client:
        for read_timeout in (120.0, None):
            execute(command, _frame_args(read_timeout=read_timeout), client)

    assert platform.read_timeouts == [120.0, 30.0]


@pytest.mark.parametrize("read_timeout", [0, -1.0, 3601, float("nan")])
def test_execute_refuses_a_read_timeout_the_option_would_refuse(platform: _Platform, read_timeout: float) -> None:
    command = _stub_command(lambda client, _args: client.health())

    with CadlagClient() as client, pytest.raises(UsageError):
        execute(command, _frame_args(read_timeout=read_timeout), client)

    assert platform.calls == []


# ── cadlag get: paper only ──────────────────────────────────────────────────

_ID = "0190a000-0000-7000-8000-000000000001"
_OTHER_ID = "0190a000-0000-7000-8000-000000000002"
_THIRD_ID = "0190a000-0000-7000-8000-000000000003"
_SESSION = f"/api/v1/live/sessions/{_ID}"
_DEPLOYMENT = f"/api/v1/deployments/{_ID}"
_SESSION_READS = ("positions", "orders", "fills", "metrics")
_LIVE_VALUE = "only-the-live-record-holds-this"


def _value(annotation: Any) -> object:
    origin = get_origin(annotation)
    if origin is Literal:
        return get_args(annotation)[0]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _sample(annotation)
    plain: dict[object, object] = {str: "text", int: 1, float: 1.5, bool: True, list: [], dict: {}}
    return plain.get(origin or annotation, "any")


def _sample(model: type[BaseModel], **values: object) -> dict[str, Any]:
    """Return an answer that holds the fields an SDK model requires, and the given ones."""
    required = {name: field for name, field in model.model_fields.items() if field.is_required()}
    return {**{field.alias or name: _value(field.annotation) for name, field in required.items()}, **values}


_HELD: dict[type[BaseModel], dict[str, object]] = {
    VersionBindingsResponse: {"strategy_version_id": _ID},
    ModelConfigResponse: {"model_id": _ID},
    BacktestResultResponse: {"run_id": _ID, "mode": "research"},
    SweepResultResponse: {"parent_run_id": _ID},
    ConfigValueResponse: {"key_path": "execution.max_retries"},
    DatasetVersionResponse: {"id": _ID, "dataset_id": _ID},
    FeatureSetVersionResponse: {"id": _ID, "definition_id": _ID},
    DeploymentResponse: {"id": _ID, "mode": "paper"},
    LiveSessionResponse: {"id": _ID, "mode": "paper"},
    LiveMetricsResponse: {"session_id": _ID},
    OrderResponse: {"session_id": _ID},
}


def _record(model: type[BaseModel], **values: object) -> dict[str, Any]:
    """Return a sample that holds the ID, parent and mode the tests ask for."""
    return _sample(model, **{**_HELD.get(model, {"id": _ID} if "id" in model.model_fields else {}), **values})


def _as_data(model: type[BaseModel], answer: object) -> object:
    if isinstance(answer, list):
        return [_as_data(model, item) for item in answer]
    return model.model_validate(answer).model_dump(mode="json", by_alias=True)


@pytest.mark.parametrize(
    ("kind", "path"), [("deployment", "/api/v1/deployments/"), ("session", "/api/v1/live/sessions")]
)
def test_deployment_and_session_lists_ask_for_paper_mode(run: Run, platform: _Platform, kind: str, path: str) -> None:
    platform.replies["GET", path] = []

    result = run("get", kind, "--json")

    assert result.code == 0
    assert result.document["data"] == []
    assert [dict(request.url.params) for request in platform.requests] == [
        {"mode": "paper", "limit": "100", "offset": "0"}
    ]


@pytest.mark.parametrize("mode", ["live", "LIVE", None], ids=["live", "upper case", "unreadable record"])
@pytest.mark.parametrize(
    ("kind", "path"),
    [("deployment", _DEPLOYMENT), ("session", _SESSION), *((f"session-{read}", _SESSION) for read in _SESSION_READS)],
)
def test_a_live_deployment_or_session_id_is_refused_after_its_one_read(
    run: Run, platform: _Platform, kind: str, path: str, mode: str | None
) -> None:
    model = DeploymentResponse if kind == "deployment" else LiveSessionResponse
    record = {"id": _ID, "broker": _LIVE_VALUE, "status_reason": _LIVE_VALUE, "warnings": [_LIVE_VALUE]}
    # A record the SDK model cannot read says nothing reliable about its mode.
    platform.replies["GET", path] = {**record, "mode": "live"} if mode is None else _sample(model, **record, mode=mode)

    result = run("get", kind, _ID, "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CommandRefused", None, None)
    assert _ID in error["message"] and "paper" in error["message"]
    assert result.document["warnings"] == []
    assert _LIVE_VALUE not in result.out + result.err
    assert platform.calls == [("GET", path)]


def test_a_paper_session_reads_its_orders_after_the_lookup(run: Run, platform: _Platform) -> None:
    order = _sample(OrderResponse, broker_metadata={"ticket": 7})
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, id=_ID, mode="paper")
    platform.replies["GET", f"{_SESSION}/orders"] = [order]

    result = run("get", "session-orders", _ID, "--json")

    assert result.code == 0
    assert platform.calls == [("GET", _SESSION), ("GET", f"{_SESSION}/orders")]
    assert result.document["data"][0]["broker_metadata"] == {"ticket": 7}


def test_a_refusal_makes_no_request_beyond_its_read_and_the_version_check(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cadlag_sdk, "__version__", "1.2.0")
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, mode="live")

    assert run("get", "session-orders", _ID).code == 1

    assert platform.calls == [("GET", _HEALTH), ("GET", _SESSION)]


# ── cadlag get: arguments checked before any request ────────────────────────


def _refused_as_usage(run: Run, platform: _Platform, *arguments: str) -> str:
    """Run a command that must be a usage error, and return its message."""
    result = run(*arguments, "--json")
    assert result.code == 2
    assert result.out == ""
    assert platform.calls == []
    return result.err


@pytest.mark.parametrize("variable", [False, True], ids=["option", "variable"])
@pytest.mark.parametrize("ending", ["?x=", "?", "#x", "#"])
def test_an_address_with_a_query_or_a_fragment_is_a_usage_error(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, ending: str, variable: bool
) -> None:
    # A query in the address would take in the command's own path, so the platform would answer the address's.
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, mode="live")
    address = f"http://platform.test:8000{_SESSION}{ending}"
    if variable:
        monkeypatch.setenv("CADLAG_BASE_URL", address)

    message = _refused_as_usage(run, platform, "health", *(() if variable else ("--url", address)))

    assert f"cadlag health: error: {'CADLAG_BASE_URL' if variable else '--url'} " in message


@pytest.mark.parametrize(
    ("command", "kind", "record"),
    [
        (GET, "audit", None),
        (LINEAGE_INSPECT, "session", _ID),
        (LINEAGE_INSPECT, "deployment", _ID),
        (LINEAGE_INSPECT, "dataset-version", _ID),
        (LINEAGE_INSPECT, "strategy", None),
    ],
    ids=["get audit", "lineage session", "lineage deployment", "lineage dataset-version", "lineage without ID"],
)
def test_execute_refuses_a_kind_or_id_the_parser_would_refuse(
    platform: _Platform, command: AgentCommand, kind: str, record: str | None
) -> None:
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, id=_ID, mode="paper")
    platform.replies["GET", _DEPLOYMENT] = _sample(DeploymentResponse, id=_ID, mode="paper")

    with CadlagClient() as client, pytest.raises(UsageError):
        execute(command, _frame_args(kind=kind, id=record, filter=[]), client)

    assert platform.calls == []


def test_get_offers_no_audit_kind(run: Run, platform: _Platform) -> None:
    assert "invalid choice: 'audit'" in _refused_as_usage(run, platform, "get", "audit")


@pytest.mark.parametrize(
    "arguments",
    [
        ("promotion-status",),
        ("session-orders",),
        ("catalog", _ID),
        ("strategy", "momentum_v1"),
        ("strategy", ""),
        ("strategy", f"../live/sessions/{_ID}"),
        ("session", f"{_ID}/orders"),
        ("config", "live/sessions"),
        ("config", ".."),
        ("config", "execution?x=1"),
        ("config", ""),
        ("backtest-comparison", ""),
        ("backtest-comparison", f"{_ID},"),
        ("backtest-comparison", f"{_ID},../results"),
    ],
    ids=" ".join,
)
def test_get_id_rules_are_usage_errors(run: Run, platform: _Platform, arguments: tuple[str, ...]) -> None:
    assert "cadlag get: error: " in _refused_as_usage(run, platform, "get", *arguments)


@pytest.mark.parametrize(
    ("kind", "path", "status"),
    [
        ("deployment", "/api/v1/deployments/", "RUNNING"),
        ("session", "/api/v1/live/sessions", "PAUSED"),
        ("deployment", None, "PAUSED"),
        ("session", None, "RUNING"),
        ("session", None, "running"),
    ],
)
def test_get_checks_the_status_filter_of_deployments_and_sessions(
    run: Run, platform: _Platform, kind: str, path: str | None, status: str
) -> None:
    arguments = ("get", kind, "--filter", f"status={status}")
    if path is None:
        assert "STARTING, RUNNING" in _refused_as_usage(run, platform, *arguments)
        return
    platform.replies["GET", path] = []

    assert run(*arguments).code == 0

    assert [request.url.params["status"] for request in platform.requests] == [status]


@pytest.mark.parametrize(
    ("kind", "filters"),
    [
        ("strategy", ("status",)),
        ("strategy", ("colour=red",)),
        ("strategy", ("status=LIVE", "status=RETIRED")),
        ("deployment", ("mode=live",)),
        ("session", ("mode=live",)),
        ("session", ("deployment_id=../x",)),
        ("strategy", ("limit=ten",)),
        ("strategy", ("offset=-1",)),
        ("risk-profile", ("active_only=yes",)),
        ("dataset-version", ()),
        ("dataset-version", ("status=FROZEN",)),
        ("config", ("limit=1",)),
        (f"strategy {_ID}", ("limit=1",)),
    ],
    ids=str,
)
def test_get_refuses_a_bad_filter_before_any_request(
    run: Run, platform: _Platform, kind: str, filters: tuple[str, ...]
) -> None:
    options = [word for text in filters for word in ("--filter", text)]

    assert "cadlag get: error: " in _refused_as_usage(run, platform, "get", *kind.split(), *options)


@pytest.mark.parametrize(
    ("kind", "path", "filters"),
    [
        ("strategy", "/api/v1/strategies/", {"symbol": "a=b", "limit": "5", "offset": "0"}),
        ("risk-profile", "/api/v1/risk/profiles", {"active_only": "false"}),
        (
            "label-set-version",
            "/api/v1/label-sets/versions/",
            {
                "definition_id": _ID,
                "feature_set_version_id": _OTHER_ID,
                "status": "MATERIALIZED",
                "limit": "3",
                "offset": "6",
            },
        ),
    ],
)
def test_get_filters_reach_the_list_as_query_values(
    run: Run, platform: _Platform, kind: str, path: str, filters: dict[str, str]
) -> None:
    platform.replies["GET", path] = []
    options = [word for key, value in filters.items() for word in ("--filter", f"{key}={value}")]

    assert run("get", kind, *options).code == 0

    assert [dict(request.url.params) for request in platform.requests] == [filters]


# ── cadlag get: each kind's read ────────────────────────────────────────────

_PAGE_50 = {"limit": "50", "offset": "0"}
_PAGE_100 = {"limit": "100", "offset": "0"}
_NO_ARTIFACTS = {"include_artifacts": "false"}
_ONE = [
    ("strategy", f"strategies/{_ID}", StrategyVersionResponse),
    ("strategy-bindings", f"strategies/{_ID}/bindings", VersionBindingsResponse),
    ("model", f"models/{_ID}", ModelArtifactResponse),
    ("model-config", f"models/{_ID}/config", ModelConfigResponse),
    ("dataset", f"datasets/{_ID}", DatasetResponse),
    ("dataset-version", f"datasets/versions/{_ID}", DatasetVersionResponse),
    ("feature-set", f"feature-sets/{_ID}", FeatureSetResponse),
    ("feature-set-version", f"feature-sets/versions/{_ID}", FeatureSetVersionResponse),
    ("label-set", f"label-sets/{_ID}", LabelSetResponse),
    ("label-set-version", f"label-sets/versions/{_ID}", LabelSetVersionResponse),
    ("validation-report", f"validation/reports/{_ID}", ValidationReportResponse),
    ("promotion-status", f"validation/promotion/{_ID}", PromotionEligibilityResponse),
    ("backtest-result", f"backtest/results/{_ID}", BacktestResultResponse),
    ("pipeline-run", f"pipeline/runs/{_ID}", PipelineRunResponse),
    ("experiment", f"experiments/{_ID}", ExperimentResponse),
    ("risk-profile", f"risk/profiles/{_ID}", RiskProfileResponse),
    ("deployment", f"deployments/{_ID}", DeploymentResponse),
    ("session", f"live/sessions/{_ID}", LiveSessionResponse),
    ("session-metrics", f"live/sessions/{_ID}/metrics", LiveMetricsResponse),
]
_LISTS: list[tuple[str, str, type[BaseModel], dict[str, str]]] = [
    ("strategy", "strategies/", StrategyVersionResponse, _PAGE_50),
    ("model", "models/", ModelArtifactResponse, _PAGE_50),
    ("dataset", "datasets/", DatasetResponse, _PAGE_50),
    (f"dataset-version --filter dataset_id={_ID}", f"datasets/{_ID}/versions", DatasetVersionResponse, {}),
    ("feature-set", "feature-sets/", FeatureSetResponse, _PAGE_50),
    ("feature-set-version", "feature-sets/versions/", FeatureSetVersionResponse, {}),
    ("label-set", "label-sets/", LabelSetResponse, _PAGE_50),
    ("label-set-version", "label-sets/versions/", LabelSetVersionResponse, _PAGE_50),
    ("validation-report", "validation/reports", ValidationReportResponse, {"limit": "50"}),
    ("backtest-result", "backtest/results", BacktestResultResponse, _PAGE_100),
    ("backtest-sweep", "backtest/sweeps", SweepHistoryResponse, _PAGE_100),
    ("pipeline-run", "pipeline/runs", PipelineRunResponse, _PAGE_100),
    ("experiment", "experiments", ExperimentResponse, _PAGE_50),
    ("risk-profile", "risk/profiles", RiskProfileResponse, {"active_only": "true"}),
    ("deployment", "deployments/", DeploymentResponse, {"mode": "paper", **_PAGE_100}),
    ("session", "live/sessions", LiveSessionResponse, {"mode": "paper", **_PAGE_100}),
    (f"session-positions {_ID}", f"live/sessions/{_ID}/positions", PositionResponse, {}),
    (f"session-orders {_ID}", f"live/sessions/{_ID}/orders", OrderResponse, {}),
    (f"session-fills {_ID}", f"live/sessions/{_ID}/fills", FillResponse, {}),
]


@pytest.mark.parametrize(
    ("arguments", "path", "model", "query", "is_list"),
    [
        *((f"{kind} {_ID}", path, model, {}, False) for kind, path, model in _ONE),
        (f"backtest-sweep {_ID}", f"backtest/sweeps/{_ID}/results", SweepResultResponse, _NO_ARTIFACTS, False),
        ("config execution.max_retries", "config/execution.max_retries", ConfigValueResponse, {}, False),
        ("config", "config", ConfigResponse, {}, False),
        ("catalog", "data/catalog", CatalogResponse, {}, False),
        *((*row, True) for row in _LISTS),
    ],
    ids=lambda value: value.replace(_ID, "ID") if isinstance(value, str) else "",
)
def test_get_reads_each_kind_through_its_sdk_method(
    run: Run,
    platform: _Platform,
    arguments: str,
    path: str,
    model: type[BaseModel],
    query: dict[str, str],
    is_list: bool,
) -> None:
    sample = _record(model)
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, id=_ID, mode="paper")
    platform.replies["GET", f"/api/v1/{path}"] = [sample] if is_list else sample

    result = run("get", *arguments.split(), "--json")

    assert result.code == 0, result.err
    request = platform.requests[-1]
    assert (request.method, request.url.path) == ("GET", f"/api/v1/{path}")
    assert dict(request.url.params) == query
    assert result.document["data"] == _as_data(model, [sample] if is_list else sample)


def test_get_compares_the_backtest_runs_its_id_joins(run: Run, platform: _Platform) -> None:
    platform.replies["POST", "/api/v1/backtest/compare"] = _sample(
        BacktestComparisonResponse, run_ids=[_ID, _OTHER_ID], metrics={_ID: {}, _OTHER_ID: {}}
    )

    result = run("get", "backtest-comparison", f"{_ID.upper()},{_OTHER_ID}", "--json")

    assert result.code == 0
    (request,) = platform.requests
    assert (request.method, request.url.path) == ("POST", "/api/v1/backtest/compare")
    assert json.loads(request.content) == {"run_ids": [_ID, _OTHER_ID]}
    assert result.document["data"]["run_ids"] == [_ID, _OTHER_ID]


def test_get_pipeline_run_warnings_go_into_warnings(run: Run, platform: _Platform) -> None:
    platform.replies["GET", f"/api/v1/pipeline/runs/{_ID}"] = _record(PipelineRunResponse, warnings=["first", "second"])

    result = run("get", "pipeline-run", _ID, "--json")

    assert result.document["warnings"] == [
        {"type": "UserWarning", "message": "first"},
        {"type": "UserWarning", "message": "second"},
    ]
    assert result.err == ""


@pytest.mark.parametrize(
    ("kind", "path", "answer", "key"),
    [
        ("session", _SESSION, _sample(LiveSessionResponse, id=_ID, mode="paper"), "status_reason"),
        ("pipeline-run", f"/api/v1/pipeline/runs/{_ID}", _record(PipelineRunResponse), "dataset_version_id"),
    ],
)
def test_get_data_keeps_fields_the_sdk_model_does_not_name(
    run: Run, platform: _Platform, kind: str, path: str, answer: dict[str, Any], key: str
) -> None:
    platform.replies["GET", path] = {**answer, key: "kept"}

    assert run("get", kind, _ID, "--json").document["data"][key] == "kept"


# ── cadlag lineage inspect ──────────────────────────────────────────────────

_NAMES = (
    *("strategy", "other-strategy", "run", "model", "dataset", "val-dataset", "features", "val-features"),
    *("labels", "val-labels", "risk", "trading-report", "evidence", "training", "chained", "session"),
)
_IDS = {name: f"0190a000-0000-7000-8000-{number:012d}" for number, name in enumerate(_NAMES, start=10)}
_REPORTS = "/api/v1/validation/reports"


def _put(platform: _Platform, path: str, model: type[BaseModel], **values: object) -> dict[str, Any]:
    answer = _sample(model, **values)
    platform.replies["GET", f"/api/v1/{path}"] = answer
    return answer


def _put_reports(platform: _Platform, *reports: dict[str, Any]) -> None:
    """Answer the report list as the platform does: by strategy version, or by model and report type."""

    def listed(request: httpx.Request) -> object:
        wanted = {key: value for key, value in request.url.params.items() if key != "limit"}
        return [report for report in reports if all(report.get(key) == value for key, value in wanted.items())]

    platform.replies["GET", _REPORTS] = listed
    for report in reports:
        platform.replies["GET", f"{_REPORTS}/{report['id']}"] = report


@pytest.fixture
def records(platform: _Platform) -> dict[str, dict[str, Any]]:
    """Give the platform one strategy version, its validated run, and every record they rest on."""
    ids = _IDS
    evidence = _sample(
        ValidationReportResponse,
        id=ids["evidence"],
        report_type="PREDICTIVE",
        strategy_version_id=ids["other-strategy"],
        model_version_id=ids["model"],
        dataset_version_id=ids["dataset"],
        feature_set_version_id=ids["features"],
        label_set_version_id=ids["labels"],
    )
    trading = _sample(
        ValidationReportResponse,
        id=ids["trading-report"],
        report_type="TRADING",
        strategy_version_id=ids["strategy"],
        backtest_run_id=ids["run"],
        dataset_version_id=ids["dataset"],
        feature_set_version_id=ids["features"],
        session_id=ids["session"],
    )
    _put_reports(platform, evidence, trading)
    _put(platform, f"validation/promotion/{ids['strategy']}", PromotionEligibilityResponse)
    _put(platform, f"risk/profiles/{ids['risk']}", RiskProfileResponse, id=ids["risk"])
    for name in ("dataset", "val-dataset"):
        _put(platform, f"datasets/versions/{ids[name]}", DatasetVersionResponse, id=ids[name])
    for name, features, dataset in (("labels", "features", "dataset"), ("val-labels", "val-features", "val-dataset")):
        _put(
            platform,
            f"feature-sets/versions/{ids[features]}",
            FeatureSetVersionResponse,
            id=ids[features],
            dataset_version_id=ids[dataset],
        )
        _put(
            platform,
            f"label-sets/versions/{ids[name]}",
            LabelSetVersionResponse,
            id=ids[name],
            feature_set_version_id=ids[features],
        )
    return {
        "evidence": evidence,
        "strategy": _put(
            platform,
            f"strategies/{ids['strategy']}",
            StrategyVersionResponse,
            id=ids["strategy"],
            validated_bindings_id=ids["run"],
            risk_profile_id=ids["risk"],
        ),
        "run": _put(
            platform,
            f"backtest/results/{ids['run']}",
            BacktestResultResponse,
            run_id=ids["run"],
            bindings={
                "strategy_version_id": ids["strategy"],
                "model_version_ids": [ids["model"]],
                "dataset_version_id": ids["dataset"],
                "feature_set_version_id": ids["features"],
                "val_dataset_version_id": ids["val-dataset"],
                "val_feature_set_version_id": ids["val-features"],
                "risk_profile_id": ids["risk"],
            },
        ),
        "model": _put(
            platform,
            f"models/{ids['model']}",
            ModelArtifactResponse,
            id=ids["model"],
            config_json={
                "training_dataset_version_ids": [ids["dataset"]],
                "training_feature_set_version_ids": [ids["features"]],
                "training_label_set_version_ids": [ids["labels"]],
            },
        ),
        "training": _put(
            platform,
            f"pipeline/runs/{ids['training']}",
            PipelineRunResponse,
            id=ids["training"],
            result={
                "output": {
                    "model_version_id": ids["model"],
                    "dataset_version_id": ids["dataset"],
                    "feature_set_version_id": ids["features"],
                    "val_feature_set_version_id": ids["val-features"],
                    "label_set_version_id": ids["labels"],
                    "val_label_set_version_id": ids["val-labels"],
                    "chained_validation_run_id": ids["chained"],
                }
            },
        ),
        "chained": _put(platform, f"pipeline/runs/{ids['chained']}", PipelineRunResponse, id=ids["chained"]),
    }


def _outline(node: dict[str, Any], depth: int = 0) -> list[str]:
    """Return a lineage tree as indented lines: the link, the kind and the record's name, ``*`` on a repeat."""
    assert node.keys() == {"kind", "id", "via", "repeat", "record", "children"}
    assert (node["record"] is None) is node["repeat"]
    assert not (node["repeat"] and node["children"])
    name = next(name for name, identifier in _IDS.items() if identifier == node["id"])
    line = f"{'  ' * depth}{node['via']}: {node['kind']} {name}{' *' if node['repeat'] else ''}"
    return [line, *(child for item in node["children"] for child in _outline(item, depth + 1))]


def _lines(text: str) -> list[str]:
    return textwrap.dedent(text).strip("\n").splitlines()


_MODEL_TREE = """
model model
  config_json.training_dataset_version_ids: dataset-version dataset
  config_json.training_feature_set_version_ids: feature-set-version features
    dataset_version_id: dataset-version dataset *
  config_json.training_label_set_version_ids: label-set-version labels
    feature_set_version_id: feature-set-version features *
  predictive_reports: validation-report evidence
    model_version_id: model model *
    dataset_version_id: dataset-version dataset *
    feature_set_version_id: feature-set-version features *
    label_set_version_id: label-set-version labels *
"""
_RUN_REST = """
bindings.dataset_version_id: dataset-version dataset *
bindings.val_dataset_version_id: dataset-version val-dataset
bindings.feature_set_version_id: feature-set-version features *
bindings.val_feature_set_version_id: feature-set-version val-features
  dataset_version_id: dataset-version val-dataset *
"""


def _nested(via: str, tree: str, depth: int) -> list[str]:
    """Return a tree's lines under a link; with no link the lines are placed as they are."""
    first, *rest = _lines(tree)
    head = f"{via}: {first}" if via else first
    return [f"{'  ' * depth}{line}" for line in (head, *rest)]


_TREES: dict[tuple[str, str], list[str]] = {
    ("model", "model"): _nested("None", _MODEL_TREE, 0),
    ("strategy", "strategy"): [
        "None: strategy strategy",
        "  validated_bindings_id: backtest-result run",
        "    bindings.strategy_version_id: strategy strategy *",
        *_nested("bindings.model_version_ids", _MODEL_TREE, 2),
        *_nested("", _RUN_REST, 2),
        "    bindings.risk_profile_id: risk-profile risk",
        "  risk_profile_id: risk-profile risk *",
        "  validation_reports: validation-report trading-report",
        "    strategy_version_id: strategy strategy *",
        "    backtest_run_id: backtest-result run *",
        "    dataset_version_id: dataset-version dataset *",
        "    feature_set_version_id: feature-set-version features *",
        "  promotion_status: promotion-status strategy",
    ],
    ("backtest-result", "run"): [
        "None: backtest-result run",
        "  bindings.strategy_version_id: strategy strategy",
        "    validated_bindings_id: backtest-result run *",
        "    risk_profile_id: risk-profile risk",
        "    validation_reports: validation-report trading-report",
        "      strategy_version_id: strategy strategy *",
        "      backtest_run_id: backtest-result run *",
        "      dataset_version_id: dataset-version dataset",
        "      feature_set_version_id: feature-set-version features",
        "        dataset_version_id: dataset-version dataset *",
        "    promotion_status: promotion-status strategy",
        "  bindings.model_version_ids: model model",
        "    config_json.training_dataset_version_ids: dataset-version dataset *",
        "    config_json.training_feature_set_version_ids: feature-set-version features *",
        "    config_json.training_label_set_version_ids: label-set-version labels",
        "      feature_set_version_id: feature-set-version features *",
        "    predictive_reports: validation-report evidence",
        "      model_version_id: model model *",
        "      dataset_version_id: dataset-version dataset *",
        "      feature_set_version_id: feature-set-version features *",
        "      label_set_version_id: label-set-version labels *",
        *_nested("", _RUN_REST, 1),
        "  bindings.risk_profile_id: risk-profile risk *",
    ],
    ("validation-report", "trading-report"): [
        "None: validation-report trading-report",
        "  strategy_version_id: strategy strategy",
        "    validated_bindings_id: backtest-result run",
        "      bindings.strategy_version_id: strategy strategy *",
        *_nested("bindings.model_version_ids", _MODEL_TREE, 3),
        *_nested("", _RUN_REST, 3),
        "      bindings.risk_profile_id: risk-profile risk",
        "    risk_profile_id: risk-profile risk *",
        "    validation_reports: validation-report trading-report *",
        "    promotion_status: promotion-status strategy",
        "  backtest_run_id: backtest-result run *",
        "  dataset_version_id: dataset-version dataset *",
        "  feature_set_version_id: feature-set-version features *",
    ],
    ("pipeline-run", "training"): [
        "None: pipeline-run training",
        *_nested("result.output.model_version_id", _MODEL_TREE, 1),
        "  result.output.dataset_version_id: dataset-version dataset *",
        "  result.output.feature_set_version_id: feature-set-version features *",
        "  result.output.val_feature_set_version_id: feature-set-version val-features",
        "    dataset_version_id: dataset-version val-dataset",
        "  result.output.label_set_version_id: label-set-version labels *",
        "  result.output.val_label_set_version_id: label-set-version val-labels",
        "    feature_set_version_id: feature-set-version val-features *",
        "  result.output.chained_validation_run_id: pipeline-run chained",
    ],
}


def _inspect(run: Run, kind: str, name: str) -> dict[str, Any]:
    result = run("lineage", "inspect", kind, _IDS[name], "--json")
    assert result.code == 0, result.out
    assert result.document["command"] == "lineage inspect"
    tree = result.document["data"]
    assert isinstance(tree, dict)
    return tree


@pytest.mark.usefixtures("records")
@pytest.mark.parametrize(("kind", "name"), list(_TREES))
def test_lineage_follows_the_ids_each_start_kind_holds(run: Run, platform: _Platform, kind: str, name: str) -> None:
    assert _outline(_inspect(run, kind, name)) == _TREES[kind, name]
    # No record is read twice, and no live state or other strategy's record is read at all.
    assert len(platform.calls) == len({str(request.url) for request in platform.requests})
    paths = [path for _method, path in platform.calls]
    assert not [path for path in paths if "/live" in path or "/deployments" in path or _IDS["other-strategy"] in path]


@pytest.mark.usefixtures("records")
@pytest.mark.parametrize(
    ("kind", "start", "name", "path"),
    [
        ("model", "model", "dataset", f"/api/v1/datasets/versions/{_IDS['dataset']}"),
        ("strategy", "strategy", "strategy", f"/api/v1/strategies/{_IDS['strategy']}"),
    ],
    ids=["two paths", "cycle"],
)
def test_lineage_shows_a_record_reached_twice_once(
    run: Run, platform: _Platform, kind: str, start: str, name: str, path: str
) -> None:
    lines = [line.strip() for line in _outline(_inspect(run, kind, start))]

    record = "dataset-version dataset" if name == "dataset" else "strategy strategy"
    assert len([line for line in lines if line.endswith(f": {record}")]) == 1
    assert [line for line in lines if line.endswith(f": {record} *")]
    assert platform.calls.count(("GET", path)) == 1


@pytest.mark.usefixtures("records")
def test_lineage_never_reads_a_deployment_or_session(run: Run, platform: _Platform) -> None:
    tree = _inspect(run, "validation-report", "trading-report")

    assert tree["record"]["session_id"] == _IDS["session"]
    assert not [path for _method, path in platform.calls if "/live" in path or "/deployments" in path]


def test_lineage_does_not_follow_a_link_that_is_not_a_record_id(
    run: Run, platform: _Platform, records: dict[str, dict[str, Any]]
) -> None:
    records["model"]["config_json"] = {
        "training_dataset_version_ids": [f"../live/sessions/{_IDS['session']}", None, 7, _IDS["dataset"]],
        "training_feature_set_version_ids": "unknown",
        "training_label_set_version_ids": {"id": _IDS["labels"]},
    }
    platform.replies["GET", _REPORTS] = []

    tree = _inspect(run, "model", "model")

    assert [child["id"] for child in tree["children"]] == [_IDS["dataset"]]
    assert [path for _method, path in platform.calls] == [
        f"/api/v1/models/{_IDS['model']}",
        f"/api/v1/datasets/versions/{_IDS['dataset']}",
        _REPORTS,
    ]


@pytest.mark.parametrize("filed_under", [None, "other-strategy"])
def test_lineage_lists_a_models_predictive_reports(
    run: Run, platform: _Platform, records: dict[str, dict[str, Any]], filed_under: str | None
) -> None:
    records["evidence"]["strategy_version_id"] = filed_under and _IDS[filed_under]

    tree = _inspect(run, "model", "model")

    (report,) = [child for child in tree["children"] if child["via"] == "predictive_reports"]
    assert report["record"]["strategy_version_id"] == (filed_under and _IDS[filed_under])
    linked = {child["via"]: child["id"] for child in report["children"]}
    assert linked == {
        "model_version_id": _IDS["model"],
        "dataset_version_id": _IDS["dataset"],
        "feature_set_version_id": _IDS["features"],
        "label_set_version_id": _IDS["labels"],
    }
    assert not [path for _method, path in platform.calls if "/strategies/" in path]
    (listed,) = [request for request in platform.requests if request.url.path == _REPORTS]
    assert dict(listed.url.params) == {"model_version_id": _IDS["model"], "report_type": "PREDICTIVE", "limit": "1000"}


def test_lineage_does_not_read_a_listed_report_again(
    run: Run, platform: _Platform, records: dict[str, dict[str, Any]]
) -> None:
    # Filed under the strategy itself, so both the strategy's list and the model's hold it.
    records["evidence"]["strategy_version_id"] = _IDS["strategy"]

    lines = [line.strip() for line in _outline(_inspect(run, "strategy", "strategy"))]

    assert lines.count("predictive_reports: validation-report evidence") == 1
    assert lines.count("validation_reports: validation-report evidence *") == 1
    assert not [path for _method, path in platform.calls if path.startswith(f"{_REPORTS}/")]


def test_lineage_follows_a_run_field_the_sdk_model_does_not_name(run: Run, records: dict[str, dict[str, Any]]) -> None:
    records["chained"]["feature_set_version_id"] = _IDS["features"]

    assert _outline(_inspect(run, "pipeline-run", "chained")) == [
        "None: pipeline-run chained",
        "  feature_set_version_id: feature-set-version features",
        "    dataset_version_id: dataset-version dataset",
    ]


@pytest.mark.usefixtures("records")
def test_lineage_reads_a_strategy_reports_and_promotion_status(run: Run, platform: _Platform) -> None:
    tree = _inspect(run, "strategy", "strategy")

    reports, status = tree["children"][-2:]
    assert (reports["via"], reports["record"]["report_type"]) == ("validation_reports", "TRADING")
    assert (status["via"], status["kind"], status["record"]["eligible"]) == (
        "promotion_status",
        "promotion-status",
        True,
    )
    queries = [dict(request.url.params) for request in platform.requests if request.url.path == _REPORTS]
    assert {"strategy_version_id": _IDS["strategy"], "limit": "1000"} in queries


@pytest.mark.usefixtures("records")
def test_lineage_ends_on_a_failed_read(run: Run, platform: _Platform) -> None:
    del platform.replies["GET", f"/api/v1/risk/profiles/{_IDS['risk']}"]

    result = run("lineage", "inspect", "strategy", _IDS["strategy"], "--json")

    assert result.code == 1
    assert "data" not in result.document
    assert (result.document["error"]["type"], result.document["error"]["status_code"]) == ("NotFoundError", 404)


@pytest.mark.parametrize(
    "arguments",
    [("dataset-version", _ID), ("deployment", _ID), ("strategy", "momentum_v1"), ("strategy",)],
    ids=" ".join,
)
def test_lineage_start_kind_and_id_are_checked(run: Run, platform: _Platform, arguments: tuple[str, ...]) -> None:
    message = _refused_as_usage(run, platform, "lineage", "inspect", *arguments)

    assert "cadlag lineage inspect: error: " in message


# ── commands that send a body ───────────────────────────────────────────────

_INGEST = "/api/v1/data/ingest"
_BACKTEST = "/api/v1/backtest/run"
_PARAMS = f"/api/v1/strategies/{_ID}/params"
_CHILD_KINDS = ("dataset-version", "feature-set-version", "experiment-metric")

# Each command that sends a body, with its request and its response model.
_SENT: list[tuple[str, str, str, type[BaseModel] | None]] = [
    ("register dataset", "POST", "/api/v1/datasets/", DatasetResponse),
    (f"register dataset-version {_ID}", "POST", f"/api/v1/datasets/{_ID}/freeze", DatasetVersionResponse),
    ("register feature-set", "POST", "/api/v1/feature-sets/", FeatureSetResponse),
    (
        f"register feature-set-version {_ID}",
        "POST",
        f"/api/v1/feature-sets/{_ID}/versions",
        FeatureSetVersionResponse,
    ),
    ("register model", "POST", "/api/v1/models/", ModelArtifactResponse),
    ("register strategy", "POST", "/api/v1/strategies/", StrategyVersionResponse),
    ("register risk-profile", "POST", "/api/v1/risk/profiles", RiskProfileResponse),
    ("register experiment", "POST", "/api/v1/experiments", ExperimentResponse),
    (f"register experiment-metric {_ID}", "POST", f"/api/v1/experiments/{_ID}/metrics", None),
    ("data ingest", "POST", _INGEST, IngestResultResponse),
    ("backtest research", "POST", _BACKTEST, BacktestResultResponse),
    (f"params stage {_ID}", "PUT", _PARAMS, StrategyVersionResponse),
    ("deploy paper", "POST", "/api/v1/deployments/", DeploymentResponse),
    ("train", "POST", "/api/v1/pipeline/training", PipelineRunResponse),
    ("validate", "POST", "/api/v1/pipeline/validation", PipelineRunResponse),
    ("predictions", "POST", "/api/v1/pipeline/predictions/materialize", PipelineRunResponse),
]
# What a command sets in its body.
_SET_BY_COMMAND = {"backtest research": {"mode": "research"}, "deploy paper": {"mode": "paper"}}

# The arguments that complete each command that takes a body, by the command's name.
_BODY_COMMAND_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "register": ("dataset",),
    "data ingest": (),
    "backtest": ("simulation",),
    "params stage": (_ID,),
    "deploy paper": (),
    "deploy add-chain": (_ID,),
    "train": (),
    "validate": (),
    "predictions": (),
    "conform feature": ("--builder", "pkg.mod:Name", "--group-key", "t_x", "--data", "bars.csv"),
    "conform label": ("--data", "bars.csv"),
}
_BODY_COMMANDS = [command for command in _agent_commands.AGENT_COMMANDS if command.body is not None]


class _Terminal(io.TextIOWrapper):
    def isatty(self) -> bool:
        return True


def _type_body(
    monkeypatch: pytest.MonkeyPatch, body: object, stream: type[io.TextIOWrapper] = io.TextIOWrapper
) -> None:
    """Put a body on standard input: a text as it is, anything else as JSON."""
    text = body if isinstance(body, str) else json.dumps(body)
    monkeypatch.setattr(sys, "stdin", stream(io.BytesIO(text.encode())))


@pytest.fixture
def run_body(run: Run, monkeypatch: pytest.MonkeyPatch) -> Run:
    """Run ``cadlag`` with a body on standard input: the first argument is the body, the rest the command line."""

    def call(body: object, *argv: str) -> _Result:
        _type_body(monkeypatch, body)
        return run(*argv)

    return call


def _namespace(*argv: str, **changes: object) -> argparse.Namespace:
    """Return the arguments a command line parses to, with the given ones set, as the MCP server builds its own."""
    args = cli.build_parser().parse_args(argv)
    for name, value in changes.items():
        setattr(args, name, value)
    return args


def _executed(command: AgentCommand, args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    with CadlagClient() as client:
        return execute(command, args, client)


def _answer_of(model: type[BaseModel] | None) -> object:
    return httpx.Response(204) if model is None else _record(model)


def _sent(request: httpx.Request) -> object:
    return json.loads(request.content)


def _body_routes() -> list[BodyRoute]:
    routes = [kind.route for kind in _agent_research.REGISTER_KINDS.values()]
    values = [*vars(_agent_research).values(), *vars(_agent_actions).values()]
    return routes + [value for value in values if isinstance(value, BodyRoute)]


@pytest.mark.parametrize(("line", "method", "path", "model"), _SENT, ids=[row[0].replace(_ID, "ID") for row in _SENT])
def test_a_body_reaches_its_route_unchanged(
    run_body: Run, platform: _Platform, line: str, method: str, path: str, model: type[BaseModel] | None
) -> None:
    # dataset_id is also an argument of the SDK's freeze().
    body = {"no_such_field": 1, "dataset_id": "text", "empty": None, "nested": {"values": [1.5, None, {"é": True}]}}
    platform.replies[method, path] = _answer_of(model)

    result = run_body(body, *line.split(), "--json")

    assert result.code == 0, result.err
    assert platform.calls == [(method, path)]
    assert _sent(platform.requests[0]) == {**body, **_SET_BY_COMMAND.get(line, {})}
    assert result.document["data"] == (None if model is None else _as_data(model, _answer_of(model)))


@pytest.mark.parametrize(
    ("line", "path", "body"),
    [
        ("register dataset", "/api/v1/datasets/", {"nam": "gold"}),
        ("data ingest", _INGEST, {"source": "file", "read_timeout": 400}),
    ],
    ids=["register", "ingest"],
)
def test_a_wrong_or_missing_body_key_returns_the_platform_422(
    run_body: Run, platform: _Platform, line: str, path: str, body: dict[str, object]
) -> None:
    envelope = {"error": "ValidationError", "detail": "extra fields not permitted", "status_code": 422}
    platform.replies["POST", path] = httpx.Response(422, json=envelope)

    result = run_body(body, *line.split(), "--json")

    assert result.code == 1
    assert result.document["error"] == {
        "type": "ValidationError",
        "status_code": 422,
        "message": "extra fields not permitted",
        "detail": envelope,
    }
    assert _sent(platform.requests[0]) == body


@pytest.mark.parametrize(
    ("line", "method", "path"),
    [("register strategy", "POST", "/api/v1/strategies/"), (f"params stage {_ID}", "PUT", _PARAMS)],
    ids=["register strategy", "params stage"],
)
def test_a_body_never_reads_a_parameter_file_path(
    run_body: Run,
    platform: _Platform,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    line: str,
    method: str,
    path: str,
) -> None:
    (tmp_path / "params.json").write_text('{"fast": 5}', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    platform.replies[method, path] = _record(StrategyVersionResponse)

    assert run_body({"selected_params": "params.json"}, *line.split()).code == 0

    assert [_sent(request) for request in platform.requests] == [{"selected_params": "params.json"}]


@pytest.mark.parametrize("kind", _CHILD_KINDS)
def test_register_sends_a_child_kinds_parent_id_as_its_id(run_body: Run, platform: _Platform, kind: str) -> None:
    run_body({}, "register", kind, _ID.upper())

    ((_, path),) = platform.calls
    assert f"/{_ID}/" in path


@pytest.mark.parametrize(
    ("kind", "record", "reason"),
    [
        *((kind, None, "needs an ID") for kind in _CHILD_KINDS),
        ("dataset", _ID, "takes no ID"),
        ("strategy", _ID, "takes no ID"),
        ("dataset-version", "gold", "is not a record ID"),
        ("experiment-metric", "", "is not a record ID"),
        ("feature-set-version", f"../live/sessions/{_ID}", "is not a record ID"),
    ],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_register_id_rules_are_usage_errors(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, kind: str, record: str | None, reason: str
) -> None:
    _type_body(monkeypatch, {})

    message = _refused_as_usage(run, platform, "register", kind, *([] if record is None else [record]))

    assert "cadlag register: error: " in message and reason in message
    with pytest.raises(UsageError, match=reason):
        _executed(_agent_research.REGISTER, _frame_args(kind=kind, id=record, body={}))
    assert platform.calls == []


def test_an_experiment_metric_gives_data_null(run_body: Run, platform: _Platform) -> None:
    platform.replies["POST", f"/api/v1/experiments/{_ID}/metrics"] = httpx.Response(204)

    result = run_body({"epoch": 1}, "register", "experiment-metric", _ID, "--json")

    assert result.code == 0
    assert result.document == {"ok": True, "command": "register", "data": None, "warnings": []}


@pytest.mark.parametrize("params", [{"fast": 5, "slow": 20}, None], ids=["values", "null"])
def test_params_stage_sends_its_body_once_and_stages_null(
    run_body: Run, platform: _Platform, params: dict[str, int] | None
) -> None:
    platform.replies["PUT", _PARAMS] = _record(StrategyVersionResponse, params_revision=4)

    result = run_body({"selected_params": params}, "params", "stage", _ID.upper(), "--json")

    assert result.code == 0
    assert result.document["data"]["params_revision"] == 4
    assert [_sent(request) for request in platform.requests] == [{"selected_params": params}]


def test_a_500_after_an_ingest_exits_1_with_its_status_and_body(run_body: Run, platform: _Platform) -> None:
    body = {"error": "InternalError", "detail": "bars stored, record not written"}
    platform.replies["POST", _INGEST] = httpx.Response(500, json=body)

    result = run_body({"symbol": "XAUUSD"}, "data", "ingest", "--json")

    assert result.code == 1
    assert (result.document["error"]["status_code"], result.document["error"]["detail"]) == (500, body)
    assert platform.calls == [("POST", _INGEST)]


@pytest.mark.parametrize(
    "key", ["chained_predictive_metrics", "chained_label_set_version_id", "chained_experiment_id", "chained_other"]
)
@pytest.mark.parametrize("command", _BODY_COMMANDS, ids=lambda command: command.name)
@pytest.mark.usefixtures("final_sdk_version")
def test_every_body_command_refuses_a_chained_key_before_any_request(
    run_body: Run, platform: _Platform, command: AgentCommand, key: str
) -> None:
    line = (*command.words, *_BODY_COMMAND_ARGUMENTS[command.name])
    body = {"name": "gold", key: None}

    result = run_body(body, *line, "--json")
    document, code = _executed(command, _namespace(*line, body=body))

    assert (result.code, code) == (1, 1)
    assert result.document == document
    error = document["error"]
    assert (error["type"], error["status_code"]) == ("CommandRefused", None)
    assert repr(key) in error["message"]
    assert "These commands never send it" in error["message"]
    assert "a training run with chain_validation sets it itself" in error["message"]
    assert platform.calls == []


@pytest.mark.parametrize("value", ["replace", "KEEP", None, 1])
@pytest.mark.usefixtures("final_sdk_version")
def test_data_ingest_refuses_on_existing_other_than_keep(run_body: Run, platform: _Platform, value: object) -> None:
    body = {"symbol": "XAUUSD", "on_existing": value}

    result = run_body(body, "data", "ingest", "--json")
    document, code = _executed(_agent_research.DATA_INGEST, _namespace("data", "ingest", body=body))

    assert (result.code, code) == (1, 1)
    assert result.document == document
    assert document["error"]["type"] == "CommandRefused"
    assert f"on_existing to {json.dumps(value)}" in document["error"]["message"]
    assert "keeps stored bars" in document["error"]["message"]
    assert platform.calls == []


@pytest.mark.usefixtures("final_sdk_version")
def test_data_ingest_checks_that_on_existing_can_be_sent_before_it_quotes_it(platform: _Platform) -> None:
    body = {"on_existing": _deep_body(_DEEPER_THAN_JSON_GOES)}

    with pytest.raises(UsageError, match="the body cannot be sent as JSON"):
        _executed(_agent_research.DATA_INGEST, _namespace("data", "ingest", body=body))

    assert platform.calls == []


@pytest.mark.parametrize("body", [{"symbol": "XAUUSD"}, {"symbol": "XAUUSD", "on_existing": "keep"}])
def test_data_ingest_sends_a_body_that_keeps_stored_bars(
    run_body: Run, platform: _Platform, body: dict[str, str]
) -> None:
    platform.replies["POST", _INGEST] = _sample(IngestResultResponse)

    assert run_body(body, "data", "ingest").code == 0

    assert _sent(platform.requests[0]) == body


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        *((text, "is not a JSON object") for text in ("[]", "null", '"text"')),
        *((text, "is not valid JSON") for text in ("{", "", '{"x": NaN}', '{"x": -Infinity}', '{"x": 1e999}')),
        ("[" * 100_000, "is not valid JSON"),
    ],
    ids=["list", "null", "text", "cut off", "empty", "NaN", "-Infinity", "1e999", "too deep"],
)
@pytest.mark.parametrize("from_file", [True, False], ids=["file", "standard input"])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_body_that_is_not_a_json_object_is_a_usage_error(
    run: Run,
    platform: _Platform,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    text: str,
    reason: str,
    from_file: bool,
) -> None:
    (tmp_path / "body.json").write_text(text, encoding="utf-8")
    _type_body(monkeypatch, "{}" if from_file else text)
    options = ("--file", str(tmp_path / "body.json")) if from_file else ()

    message = _refused_as_usage(run, platform, "register", "dataset", *options)

    assert "cadlag register: error: the body in " in message and reason in message


@pytest.mark.parametrize("text", [b'{"name": "\xed\xa0\x80"}', b'{"\\ud800": 1}'], ids=["text", "key"])
@pytest.mark.parametrize("from_file", [True, False], ids=["file", "standard input"])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_body_with_text_that_cannot_be_sent_is_a_usage_error(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: bytes, from_file: bool
) -> None:
    (tmp_path / "body.json").write_bytes(text)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"{}" if from_file else text)))
    options = ("--file", str(tmp_path / "body.json")) if from_file else ()

    message = _refused_as_usage(run, platform, "register", "dataset", *options)

    assert "the body cannot be sent as JSON" in message
    with pytest.raises(UsageError, match="cannot be sent as JSON"):
        _executed(_agent_research.REGISTER, _namespace("register", "dataset", body=json.loads(text)))
    assert platform.calls == []


@pytest.mark.parametrize("command", _BODY_COMMANDS, ids=lambda command: command.name)
@pytest.mark.usefixtures("final_sdk_version")
def test_every_body_command_checks_that_its_body_can_be_sent_before_any_request(
    platform: _Platform, command: AgentCommand
) -> None:
    args = _namespace(*command.words, *_BODY_COMMAND_ARGUMENTS[command.name], body={"name": "\ud800"})

    with pytest.raises(UsageError, match="the body cannot be sent as JSON"):
        _executed(command, args)

    assert platform.calls == []


def test_a_body_with_a_unicode_pair_is_sent(run_body: Run, platform: _Platform) -> None:
    platform.replies["POST", "/api/v1/datasets/"] = _sample(DatasetResponse)

    assert run_body('{"name": "\\ud83d\\ude00"}', "register", "dataset").code == 0

    (request,) = platform.requests
    assert _sent(request) == {"name": "\U0001f600"}
    assert request.headers["content-type"] == "application/json"


def _deep_body(depth: int) -> dict[str, object]:
    value: object = 0
    for _ in range(depth):
        value = [value]
    return {"schema_json": value}


# The json module of every Python the SDK supports refuses nesting this deep. Python 3.11 stops near the interpreter's
# recursion limit, 3.12 at its own limit of about 10,000 levels.
_DEEPER_THAN_JSON_GOES = 1 << 17


def _first_refused_depth(refused: Callable[[int], bool]) -> int:
    """Return the smallest nesting depth that ``refused`` refuses, one level past the deepest one it accepts."""
    accepted, rejected = 1, _DEEPER_THAN_JSON_GOES
    assert not refused(accepted) and refused(rejected)
    while rejected - accepted > 1:
        middle = (accepted + rejected) // 2
        if refused(middle):
            rejected = middle
        else:
            accepted = middle
    return rejected


def _depths_to_try(refused: Callable[[int], bool]) -> list[int]:
    """Return the depths just below the interpreter's limit and around the first depth the json module refuses.

    The two are close together on Python 3.11 and far apart on 3.12; at each a body must be sent whole or refused.
    """
    room = sys.getrecursionlimit() - len(inspect.stack(0))
    edge = _first_refused_depth(refused)
    return sorted({*range(room - 45, room, 2), *range(edge - 20, edge + 20)})


@pytest.mark.parametrize(
    ("line", "sent"),
    [
        ("register dataset", [("POST", "/api/v1/datasets/")]),
        (f"deploy add-chain {_ID}", [("GET", _DEPLOYMENT), ("POST", f"{_DEPLOYMENT}/chains")]),
    ],
    ids=["register", "deploy add-chain"],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_a_body_nested_too_deeply_is_never_half_sent(
    platform: _Platform, line: str, sent: list[tuple[str, str]]
) -> None:
    # Around the interpreter's limit and the json module's own, a body is either sent whole or a usage error with no
    # request at all.
    platform.replies["GET", _DEPLOYMENT] = _sample(DeploymentResponse, id=_ID, mode="paper")
    platform.replies[sent[-1]] = _answer_of(DatasetResponse if line == "register dataset" else DeploymentResponse)
    words = line.split()
    command = next(row for row in _BODY_COMMANDS if row.words == tuple(words[: len(row.words)]))

    def refused(depth: int) -> bool:
        platform.requests.clear()
        try:
            _, code = _executed(command, _namespace(*words, body=_deep_body(depth)))
        except UsageError as exc:
            assert "cannot be sent as JSON" in str(exc)
            assert platform.calls == []
            return True
        assert (code, platform.calls) == (0, [("GET", _HEALTH), *sent])
        return False

    outcomes = {refused(depth) for depth in _depths_to_try(refused)}
    assert outcomes == {True, False}


@pytest.mark.parametrize("from_file", [True, False], ids=["file", "standard input"])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_body_nested_too_deeply_is_a_usage_error_on_the_command_line(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, from_file: bool
) -> None:
    platform.replies["POST", "/api/v1/datasets/"] = _sample(DatasetResponse)
    options = ("--file", str(tmp_path / "body.json")) if from_file else ()

    def refused(depth: int) -> bool:
        text = '{"schema_json": ' + "[" * depth + "0" + "]" * depth + "}"
        platform.requests.clear()
        (tmp_path / "body.json").write_text(text, encoding="utf-8")
        _type_body(monkeypatch, "{}" if from_file else text)
        result = run("register", "dataset", "--json", *options)
        assert (result.code, result.out, platform.calls) == (2, "", []) or result.code == 0
        return result.code == 2

    outcomes = {refused(depth) for depth in _depths_to_try(refused)}
    assert outcomes == {True, False}


@pytest.mark.usefixtures("final_sdk_version")
def test_a_body_file_that_cannot_be_read_is_a_usage_error(run: Run, platform: _Platform, tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.json")

    assert missing in _refused_as_usage(run, platform, "register", "dataset", "--file", missing)


@pytest.mark.parametrize("body", [None, [], "{}", {1: "one"}], ids=str)
@pytest.mark.usefixtures("final_sdk_version")
def test_execute_refuses_a_body_that_is_not_an_object(platform: _Platform, body: object) -> None:
    with pytest.raises(UsageError, match="the body is not a JSON object"):
        _executed(_agent_research.REGISTER, _namespace("register", "dataset", body=body))

    assert platform.calls == []


@pytest.mark.usefixtures("final_sdk_version")
def test_no_command_files_a_validation_report(run: Run, platform: _Platform) -> None:
    assert [route.path for route in _body_routes() if "validation/reports" in route.path] == []
    assert "invalid choice" in _refused_as_usage(run, platform, "register", "validation-report")
    with pytest.raises(UsageError, match="is not a kind this command offers"):
        _executed(_agent_research.REGISTER, _frame_args(kind="validation-report", id=None, body={}))
    assert platform.calls == []


# The SDK method of each body route, called with the fewest arguments it takes.
_SDK_CALLS: dict[str, Callable[[CadlagClient], object]] = {
    "POST /api/v1/datasets/": lambda client: client.datasets.register(),
    "POST /api/v1/datasets/{id}/freeze": lambda client: client.datasets.freeze(_ID),
    "POST /api/v1/feature-sets/": lambda client: client.feature_sets.register(),
    "POST /api/v1/feature-sets/{id}/versions": lambda client: client.feature_sets.create_version(_ID),
    "POST /api/v1/models/": lambda client: client.models.register(),
    "POST /api/v1/strategies/": lambda client: client.strategies.register(),
    "POST /api/v1/risk/profiles": lambda client: client.risk.create_profile(),
    "POST /api/v1/experiments": lambda client: client.experiments.create(),
    "POST /api/v1/experiments/{id}/metrics": lambda client: client.experiments.log_metric(_ID, 1, "loss", 0.5),
    "POST /api/v1/data/ingest": lambda client: client.data.ingest(
        source="file",
        source_id="bars",
        symbol="XAUUSD",
        interval="1h",
        start_date="2026-01-01",
        end_date="2026-01-31",
        dataset_name="gold",
    ),
    "POST /api/v1/backtest/run": lambda client: client.backtest.run(),
    "PUT /api/v1/strategies/{id}/params": lambda client: client.strategies.update_params(_ID, None),
    "POST /api/v1/deployments/": lambda client: client.deployments.create(),
    "POST /api/v1/deployments/{id}/chains": lambda client: client.deployments.add_chain(_ID),
    "POST /api/v1/live/sessions/{id}/resume": lambda client: client.live.resume(_ID),
    "POST /api/v1/pipeline/training": lambda client: client.pipeline.start_training(),
    "POST /api/v1/pipeline/validation": lambda client: client.pipeline.start_validation(),
    "POST /api/v1/pipeline/predictions/materialize": lambda client: client.pipeline.materialize_predictions(),
    "POST /api/v1/pipeline/runs/{id}/cancel": lambda client: client.pipeline.cancel_run(_ID),
}


@pytest.mark.parametrize("route", _body_routes(), ids=lambda route: f"{route.method} {route.path}")
def test_each_body_route_is_the_route_of_its_sdk_method(platform: _Platform, route: BodyRoute) -> None:
    path = route.path.format(id=_ID)
    platform.replies[route.method, path] = _answer_of(route.model)

    with CadlagClient() as client:
        answer = _SDK_CALLS[f"{route.method} {route.path}"](client)

    assert platform.calls == [(route.method, path)]
    assert type(answer) is (type(None) if route.model is None else route.model)


_WARNED_DEPLOYMENT = _sample(
    DeploymentResponse,
    id=_ID,
    mode="paper",
    chains=[_sample(DeploymentChainResponse, chain_id="chain-1", warnings=["the values differ"])],
)


@pytest.mark.parametrize(
    ("line", "method", "path", "answer", "message"),
    [
        (
            "data ingest",
            "POST",
            _INGEST,
            _sample(IngestResultResponse, value_conflicts=2, value_conflict_examples=["2026-01-02T00:00:00Z"]),
            "2 offered bar(s) matched a stored timestamp",
        ),
        (
            f"params stage {_ID}",
            "PUT",
            _PARAMS,
            _record(StrategyVersionResponse, warnings=["the version is not validated on these values"]),
            "the version is not validated on these values",
        ),
        ("deploy paper", "POST", "/api/v1/deployments/", _WARNED_DEPLOYMENT, "chain chain-1: the values differ"),
        (
            f"deploy add-chain {_ID}",
            "POST",
            f"{_DEPLOYMENT}/chains",
            _WARNED_DEPLOYMENT,
            "chain chain-1: the values differ",
        ),
    ],
    ids=["ingest", "params stage", "deploy paper", "deploy add-chain"],
)
def test_body_commands_raise_their_sdk_methods_response_warnings(
    run_body: Run, platform: _Platform, line: str, method: str, path: str, answer: object, message: str
) -> None:
    platform.replies["GET", _DEPLOYMENT] = _sample(DeploymentResponse, id=_ID, mode="paper")
    platform.replies[method, path] = answer

    result = run_body({}, *line.split(), "--json")

    assert result.code == 0
    (warning,) = result.document["warnings"]
    assert warning["type"] == "UserWarning" and warning["message"].startswith(message)
    assert result.err == ""


def test_read_timeout_reaches_an_ingest_request(run_body: Run, platform: _Platform) -> None:
    platform.replies["POST", _INGEST] = _sample(IngestResultResponse)

    assert run_body({}, "data", "ingest", "--read-timeout", "400").code == 0

    assert platform.read_timeouts == [400.0]


@pytest.mark.parametrize(
    ("line", "body", "sent"),
    [
        ("research", {"mode": "sweep"}, {"mode": "research"}),
        ("simulation", {"promotion_grade": False}, {"mode": "simulation", "promotion_grade": False}),
        ("simulation --promotion-grade", {"promotion_grade": False}, {"mode": "simulation", "promotion_grade": True}),
    ],
)
def test_backtest_sets_mode_and_promotion_grade_from_its_arguments(
    run_body: Run, platform: _Platform, line: str, body: dict[str, object], sent: dict[str, object]
) -> None:
    platform.replies["POST", _BACKTEST] = _record(BacktestResultResponse)

    result = run_body(body, "backtest", *line.split(), "--json")

    assert (result.code, result.document["command"]) == (0, "backtest")
    assert _sent(platform.requests[0]) == sent


@pytest.mark.usefixtures("final_sdk_version")
def test_backtest_offers_no_sweep(run: Run, platform: _Platform) -> None:
    assert "invalid choice: 'sweep'" in _refused_as_usage(run, platform, "backtest", "sweep")
    with pytest.raises(UsageError, match="MODE 'sweep' is not one of research, simulation"):
        _executed(_agent_research.BACKTEST, _frame_args(mode="sweep", promotion_grade=False, body={}))
    assert platform.calls == []


@pytest.mark.parametrize("source", ["file", "pipe", "terminal"])
def test_a_body_is_read_from_a_file_or_standard_input(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: str
) -> None:
    platform.replies["POST", "/api/v1/datasets/"] = _sample(DatasetResponse)
    body = {"name": "or métal"}
    options: tuple[str, ...] = ()
    if source == "file":
        (tmp_path / "body.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        options = ("--file", str(tmp_path / "body.json"))
        _type_body(monkeypatch, "not read")
    else:
        _type_body(monkeypatch, body, _Terminal if source == "terminal" else io.TextIOWrapper)

    assert run("register", "dataset", *options).code == 0

    assert _sent(platform.requests[0]) == body


@pytest.mark.usefixtures("final_sdk_version")
def test_a_body_command_at_a_final_version_reads_health_first(run_body: Run, platform: _Platform) -> None:
    platform.replies["POST", "/api/v1/datasets/"] = _sample(DatasetResponse)

    assert run_body({}, "register", "dataset").code == 0

    assert platform.calls == [("GET", _HEALTH), ("POST", "/api/v1/datasets/")]


# ── paper actions ───────────────────────────────────────────────────────────

# Each action on a given record: its command line, the record it reads first, and the request it then makes.
_PAPER_ACTIONS = [
    (f"deploy stop {_ID}", _DEPLOYMENT, "POST", f"{_DEPLOYMENT}/stop"),
    (f"deploy add-chain {_ID}", _DEPLOYMENT, "POST", f"{_DEPLOYMENT}/chains"),
    (f"deploy remove-chain {_ID} chain-2", _DEPLOYMENT, "DELETE", f"{_DEPLOYMENT}/chains/chain-2"),
    (f"session pause {_ID}", _SESSION, "POST", f"{_SESSION}/pause"),
    (f"session resume {_ID}", _SESSION, "POST", f"{_SESSION}/resume"),
    (f"session resume {_ID} --revision 3", _SESSION, "POST", f"{_SESSION}/resume"),
]
_COMMANDS = {command.name: command for command in _agent_commands.AGENT_COMMANDS}


def _without(row: dict[str, Any], key: str) -> dict[str, Any]:
    return {name: value for name, value in row.items() if name != key}


def _record_model(path: str) -> type[BaseModel]:
    return DeploymentResponse if path == _DEPLOYMENT else LiveSessionResponse


@pytest.mark.parametrize("mode", ["live", "LIVE", None], ids=["live", "LIVE", "unreadable"])
@pytest.mark.parametrize(("line", "read"), [row[:2] for row in _PAPER_ACTIONS], ids=lambda value: value.split(_ID)[0])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_live_deployment_or_session_is_refused_before_any_action(
    run_body: Run, platform: _Platform, line: str, read: str, mode: str | None
) -> None:
    record = {"id": _ID, "broker": _LIVE_VALUE, "metadata": {"x": _LIVE_VALUE}, "warnings": [_LIVE_VALUE]}
    # A record the SDK model cannot read says nothing reliable about its mode.
    whole = {**record, "mode": "live"} if mode is None else _sample(_record_model(read), **record, mode=mode)
    platform.replies["GET", read] = whole
    words = line.split()

    result = run_body({}, *words, "--json")
    document, code = _executed(_COMMANDS[" ".join(words[:2])], _namespace(*words, body={}))

    assert (result.code, code) == (1, 1)
    assert result.document == document
    error = document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CommandRefused", None, None)
    assert _ID in error["message"] and "serves paper deployments and sessions only" in error["message"]
    assert _LIVE_VALUE not in result.out + result.err
    assert platform.calls == [("GET", _HEALTH), ("GET", read)] * 2


@pytest.mark.parametrize("answered", [_OTHER_ID, _LIVE_VALUE, None], ids=["another record", "not an ID", "no ID"])
@pytest.mark.parametrize(("line", "read"), [row[:2] for row in _PAPER_ACTIONS], ids=lambda value: value.split(_ID)[0])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_paper_action_is_refused_when_the_read_answers_another_record(
    run_body: Run, platform: _Platform, line: str, read: str, answered: str | None
) -> None:
    answer = _sample(_record_model(read), mode="paper", broker=_LIVE_VALUE)
    platform.replies["GET", read] = _without(answer, "id") if answered is None else {**answer, "id": answered}
    words = line.split()

    result = run_body({}, *words, "--json")
    document, code = _executed(_COMMANDS[" ".join(words[:2])], _namespace(*words, body={}))

    assert (result.code, code) == (1, 1)
    assert result.document == document
    error = document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CommandRefused", None, None)
    assert _ID in error["message"] and "could not be read" in error["message"]
    assert _OTHER_ID not in error["message"]
    assert _LIVE_VALUE not in result.out + result.err
    assert platform.calls == [("GET", _HEALTH), ("GET", read)] * 2


@pytest.mark.parametrize(
    ("kind", "read"), [("deployment", _DEPLOYMENT), ("session", _SESSION), ("session-orders", _SESSION)]
)
@pytest.mark.usefixtures("final_sdk_version")
def test_get_refuses_a_paper_record_that_is_not_the_one_asked_for(
    run: Run, platform: _Platform, kind: str, read: str
) -> None:
    platform.replies["GET", read] = _sample(_record_model(read), id=_OTHER_ID, mode="paper", broker=_LIVE_VALUE)

    result = run("get", kind, _ID, "--json")

    assert result.code == 1
    assert result.document["error"]["type"] == "CommandRefused"
    assert "could not be read" in result.document["error"]["message"]
    assert _LIVE_VALUE not in result.out + result.err
    assert platform.calls == [("GET", _HEALTH), ("GET", read)]


@pytest.mark.parametrize("mode", ["paper", "live", None])
@pytest.mark.usefixtures("final_sdk_version")
def test_deploy_paper_sets_paper_mode_and_refuses_a_mode_key(
    run_body: Run, platform: _Platform, mode: str | None
) -> None:
    result = run_body({"mode": mode}, "deploy", "paper", "--json")
    document, code = _executed(_agent_actions.DEPLOY_PAPER, _namespace("deploy", "paper", body={"mode": mode}))

    assert (result.code, code) == (1, 1)
    assert result.document == document
    assert document["error"]["type"] == "CommandRefused"
    assert "'mode'" in document["error"]["message"] and "sets the mode to paper itself" in document["error"]["message"]
    assert platform.calls == []

    platform.replies["POST", "/api/v1/deployments/"] = _record(DeploymentResponse)
    assert run_body({"strategy_version_id": _OTHER_ID}, "deploy", "paper").code == 0
    assert _sent(platform.requests[-1]) == {"strategy_version_id": _OTHER_ID, "mode": "paper"}


@pytest.mark.parametrize(
    ("line", "read", "method", "action"), _PAPER_ACTIONS, ids=[row[0].replace(_ID, "ID") for row in _PAPER_ACTIONS]
)
@pytest.mark.usefixtures("final_sdk_version")
def test_paper_actions_run_after_the_paper_read(
    run_body: Run, platform: _Platform, line: str, read: str, method: str, action: str
) -> None:
    model = _record_model(read)
    # The platform may write an ID in upper case.
    platform.replies["GET", read] = _sample(model, id=_ID.upper(), mode="paper")
    platform.replies[method, action] = _sample(model, id=_ID, mode="paper", status="STOPPED", params_revision=3)
    body = {"strategy_version_id": _OTHER_ID}

    result = run_body(body, *line.replace(_ID, _ID.upper()).split(), "--json")

    assert result.code == 0, result.err
    assert result.document["data"]["status"] == "STOPPED"
    assert platform.calls == [("GET", _HEALTH), ("GET", read), (method, action)]
    sent = platform.requests[-1].content
    if "add-chain" in line:
        assert json.loads(sent) == body
    elif "--revision" in line:
        assert json.loads(sent) == {"params_revision": 3}
    else:
        assert sent == b""


@pytest.mark.parametrize("chain", ["..", "a/b", "x?y", "x#y", "", "chain-2\n"])
@pytest.mark.usefixtures("final_sdk_version")
def test_remove_chain_checks_the_chain_name(run: Run, platform: _Platform, chain: str) -> None:
    message = _refused_as_usage(run, platform, "deploy", "remove-chain", _ID, chain)

    assert "cadlag deploy remove-chain: error: " in message and "is not a chain name" in message


@pytest.mark.parametrize("line", ["deploy stop", "deploy add-chain", "session pause", "session resume"])
@pytest.mark.usefixtures("final_sdk_version")
def test_paper_actions_check_their_record_id(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    _type_body(monkeypatch, {})

    assert "is not a record ID" in _refused_as_usage(run, platform, *line.split(), f"{_ID}/../{_OTHER_ID}")


@pytest.mark.parametrize("revision", ["-1", "abc", "1.0", "", "1_0"])
@pytest.mark.usefixtures("final_sdk_version")
def test_resume_revision_must_be_a_whole_number(run: Run, platform: _Platform, revision: str) -> None:
    message = _refused_as_usage(run, platform, "session", "resume", _ID, f"--revision={revision}")

    assert "cadlag session resume: error: " in message and "is not a parameter revision" in message


@pytest.mark.parametrize(
    "revision",
    [True, -1, 1.0, "9" * 5000, 10**5000],
    ids=["true", "negative", "float", "text too long to read", "number too long to send"],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_execute_refuses_a_resume_revision_that_is_not_a_whole_number(platform: _Platform, revision: object) -> None:
    with pytest.raises(UsageError, match="is not a parameter revision"):
        _executed(_agent_actions.SESSION_RESUME, _namespace("session", "resume", _ID, revision=revision))

    assert platform.calls == []


@pytest.mark.parametrize(
    ("text", "number"),
    [("0", 0), ("0000000000000000003", 3), ("1000000000000000000", 10**18)],
    ids=["zero", "leading zeros", "19 digits"],
)
def test_a_resume_sends_one_revision_for_equal_text_and_number(
    run: Run, platform: _Platform, text: str, number: int
) -> None:
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, id=_ID, mode="paper")
    platform.replies["POST", f"{_SESSION}/resume"] = _record(LiveSessionResponse, params_revision=number)

    result = run("session", "resume", _ID, "--revision", text)
    codes = [
        _executed(_agent_actions.SESSION_RESUME, _namespace("session", "resume", _ID, revision=revision))[1]
        for revision in (text, number)
    ]

    assert [result.code, *codes] == [0, 0, 0]
    assert platform.calls == [("GET", _SESSION), ("POST", f"{_SESSION}/resume")] * 3
    assert [_sent(request) for request in platform.requests[1::2]] == [{"params_revision": number}] * 3


def test_paper_resume_warnings_go_into_warnings(run: Run, platform: _Platform) -> None:
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, id=_ID, mode="paper")
    platform.replies["POST", f"{_SESSION}/resume"] = _sample(
        LiveSessionResponse, id=_ID, mode="paper", warnings=["the session moved to another validated run"]
    )

    result = run("session", "resume", _ID, "--json")

    assert result.code == 0
    assert result.document["warnings"] == [
        {"type": "UserWarning", "message": "the session moved to another validated run"}
    ]


@pytest.mark.parametrize(
    ("line", "read", "method", "action"), [_PAPER_ACTIONS[0], _PAPER_ACTIONS[2]], ids=["stop", "remove-chain"]
)
def test_deploy_stop_and_remove_chain_take_the_read_timeout(
    run: Run, platform: _Platform, line: str, read: str, method: str, action: str
) -> None:
    platform.replies["GET", read] = _sample(DeploymentResponse, id=_ID, mode="paper")
    platform.replies[method, action] = _sample(DeploymentResponse, id=_ID, mode="paper")

    assert run(*line.split(), "--read-timeout", "60").code == 0

    assert platform.read_timeouts == [60.0, 60.0]


# ── strategy status ─────────────────────────────────────────────────────────

_STRATEGY = f"/api/v1/strategies/{_ID}"
_STATUS = f"{_STRATEGY}/status"
_SESSIONS = "/api/v1/live/sessions"
_READS = [("GET", _HEALTH), ("GET", _STRATEGY)]


def _live_row(status: str, strategy: str = _OTHER_ID) -> dict[str, Any]:
    return _sample(
        LiveSessionResponse, id=_LIVE_VALUE, mode="live", status=status, strategy_version_id=strategy, chain_id="c"
    )


def _answer_of_a_move(request: httpx.Request) -> object:
    sent = json.loads(request.content)
    return _record(
        StrategyVersionResponse,
        status=sent["status"],
        validated_bindings_id=sent.get("validated_bindings_id", _OTHER_ID).upper(),
    )


def _serve_strategy(platform: _Platform, status: str, *pages: object) -> None:
    """Answer the version's read, its status change, and its live sessions page by page, 100 to a page."""

    def sessions(request: httpx.Request) -> object:
        return pages[int(request.url.params["offset"]) // 100]

    platform.replies["GET", _STRATEGY] = _sample(StrategyVersionResponse, id=_ID, status=status)
    platform.replies["GET", _SESSIONS] = sessions
    platform.replies["PATCH", _STATUS] = _answer_of_a_move


def _status_both_ways(run: Run, *arguments: str) -> tuple[_Result, dict[str, Any]]:
    """Run ``strategy status`` from the command line and through ``execute()``; both must give one document."""
    result = run("strategy", "status", *arguments, "--json")
    document, code = _executed(_agent_actions.STRATEGY_STATUS, _namespace("strategy", "status", *arguments))
    assert (result.code, result.document) == (code, document)
    return result, document


@pytest.mark.parametrize(
    ("current", "target", "reads"),
    [
        ("VALIDATED", "LIVE", []),
        ("LIVE", "LIVE", []),
        ("VALIDATED", "RETIRED", []),
        ("LIVE", "PAPER_TRADING", _READS),
        ("LIVE", "VALIDATED", _READS),
        ("live", "VALIDATED", _READS),
        ("SUSPENDED", "VALIDATED", _READS),
    ],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_refuses_live_and_retired_moves_before_any_write(
    run: Run, platform: _Platform, current: str, target: str, reads: list[tuple[str, str]]
) -> None:
    _serve_strategy(platform, current, [])

    result, document = _status_both_ways(run, _ID, target, "--run", _OTHER_ID)

    assert result.code == 1
    error = document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CommandRefused", None, None)
    assert "client.strategies.update_status(" in error["message"] and "command does not" in error["message"]
    assert (current if reads else target) in error["message"]
    assert platform.calls == reads * 2


@pytest.mark.parametrize("answered", [_OTHER_ID, "gold", None], ids=["another version", "not an ID", "no ID"])
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_is_refused_when_the_read_answers_another_version(
    run: Run, platform: _Platform, answered: str | None
) -> None:
    _serve_strategy(platform, "VALIDATED", [])
    answer = _sample(StrategyVersionResponse, status="VALIDATED", symbol=_LIVE_VALUE)
    platform.replies["GET", _STRATEGY] = _without(answer, "id") if answered is None else {**answer, "id": answered}

    result, document = _status_both_ways(run, _ID, "PAPER_TRADING")

    assert result.code == 1
    error = document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CommandRefused", None, None)
    assert _ID in error["message"] and "could not be read" in error["message"]
    assert _OTHER_ID not in error["message"] and _LIVE_VALUE not in result.out + result.err
    assert platform.calls == _READS * 2


@pytest.mark.parametrize("status", ["STARTING", "RUNNING", "PAUSED", "STOPPING", "SUSPENDED", "stopped"])
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_refuses_a_version_with_an_active_live_session(
    run: Run, platform: _Platform, status: str
) -> None:
    first = [_live_row("STOPPED", _ID), *(_live_row("RUNNING") for _ in range(99))]
    _serve_strategy(platform, "PAPER_TRADING", first, [_live_row("RUNNING"), _live_row(status, _ID.upper())])

    result, document = _status_both_ways(run, _ID, "VALIDATED", "--run", _OTHER_ID)

    assert result.code == 1
    assert document["error"]["type"] == "CommandRefused"
    assert document["error"]["message"].startswith(
        f"Strategy version {_ID} has a live session that is not STOPPED or ERROR"
    )
    assert document["error"]["detail"] is None
    assert _LIVE_VALUE not in result.out + result.err
    assert platform.calls == [*_READS, ("GET", _SESSIONS), ("GET", _SESSIONS)] * 2
    assert [dict(request.url.params) for request in platform.requests[2:4]] == [
        {"mode": "live", "limit": "100", "offset": offset} for offset in ("0", "100")
    ]


@pytest.mark.parametrize(
    ("current", "target", "options", "sent"),
    [
        (
            "PAPER_TRADING",
            "VALIDATED",
            ("--run", _OTHER_ID.upper(), "--reason", "back to research"),
            {"status": "VALIDATED", "reason": "back to research", "validated_bindings_id": _OTHER_ID},
        ),
        (
            "VALIDATED",
            "VALIDATED",
            ("--run", _OTHER_ID),
            {"status": "VALIDATED", "reason": "", "validated_bindings_id": _OTHER_ID},
        ),
        ("VALIDATED", "PAPER_TRADING", (), {"status": "PAPER_TRADING", "reason": ""}),
    ],
    ids=["back to validated", "re-baseline", "to paper"],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_offers_moves_when_live_sessions_are_stopped_or_error(
    run: Run, platform: _Platform, current: str, target: str, options: tuple[str, ...], sent: dict[str, str]
) -> None:
    ended = [_live_row("STOPPED", _ID), _live_row("ERROR", _ID)] * 50
    _serve_strategy(platform, current, ended, [_live_row("RUNNING"), _live_row("ERROR", _ID)])
    platform.replies["GET", _STRATEGY] = _sample(StrategyVersionResponse, id=_ID.upper(), status=current)

    result = run("strategy", "status", _ID.upper(), target, *options, "--json")

    assert result.code == 0, result.err
    assert result.document["data"]["status"] == target
    assert platform.calls == [*_READS, ("GET", _SESSIONS), ("GET", _SESSIONS), ("PATCH", _STATUS)]
    assert _sent(platform.requests[-1]) == sent


_FULL_PAGE = [_live_row("RUNNING")] * 100
# A page asked for with mode=live that holds a row of another mode says nothing reliable about the live sessions.
_NOT_LIVE_PAGES = [
    [{**_live_row("STOPPED", _ID), "mode": "paper"}],
    [{**_live_row("STOPPED", _ID), "mode": "LIVE"}],
    [_without(_live_row("STOPPED", _ID), "mode")],
]
_TOO_DEEP = "[" * 1500 + f'"{_LIVE_VALUE}"' + "]" * 1500


@pytest.mark.parametrize(
    ("pages", "error_type", "tries"),
    [
        ((httpx.Response(500, json={"detail": "no database"}),), "CadlagError", 1),
        ((httpx.ConnectError("no route"),), "ConnectionError", 4),
        ((_FULL_PAGE, httpx.Response(500, json={"detail": "no database"})), "CadlagError", 2),
        (({},), "CommandRefused", 1),
        ((None,), "CommandRefused", 1),
        ((httpx.Response(200, text=_LIVE_VALUE),), "CommandRefused", 1),
        ((httpx.Response(200, text=_TOO_DEEP),), "CommandRefused", 1),
        (([_LIVE_VALUE],), "CommandRefused", 1),
        (([_without(_live_row("STOPPED"), "strategy_version_id")],), "CommandRefused", 1),
        (([_live_row("STOPPED", _LIVE_VALUE)],), "CommandRefused", 1),
        (([{**_live_row("STOPPED"), "strategy_version_id": None}],), "CommandRefused", 1),
        (([{**_live_row("STOPPED"), "status": None}],), "CommandRefused", 1),
        ((_FULL_PAGE, [_without(_live_row("STOPPED"), "status")]), "CommandRefused", 2),
        *(((page,), "CommandRefused", 1) for page in _NOT_LIVE_PAGES),
        *(((_FULL_PAGE, page), "CommandRefused", 2) for page in _NOT_LIVE_PAGES),
        (([_live_row("STOPPED")] * 101,), "CommandRefused", 1),
        ((_FULL_PAGE, _FULL_PAGE), "CommandRefused", 2),
    ],
    ids=[
        *(
            "500",
            "connection failure",
            "500 on page 2",
            "object",
            "null",
            "not JSON",
            "too deep",
            "text row",
            "no version",
        ),
        *("version not a UUID", "null version", "null status", "no status on page 2"),
        *(f"{name}{page}" for page in ("", " on page 2") for name in ("paper row", "unknown mode", "no mode")),
        *("more rows than asked for", "the same page again"),
    ],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_writes_nothing_when_the_session_read_fails(
    run: Run, platform: _Platform, pages: tuple[object, ...], error_type: str, tries: int
) -> None:
    # The transport tries a read again after a connection failure, three times.
    _serve_strategy(platform, "PAPER_TRADING", *pages)

    result, document = _status_both_ways(run, _ID, "VALIDATED", "--run", _OTHER_ID)

    assert result.code == (3 if error_type == "ConnectionError" else 1)
    error = document["error"]
    assert error["type"] == error_type
    if error_type == "CommandRefused":
        assert error["detail"] is None
        assert "live sessions could not be read" in error["message"] and _ID in error["message"]
    if error_type == "CadlagError":
        assert (error["status_code"], error["detail"]) == (500, {"detail": "no database"})
    assert _LIVE_VALUE not in result.out + result.err
    assert platform.calls == [*_READS, *[("GET", _SESSIONS)] * tries] * 2


@pytest.mark.parametrize(
    ("status", "backtest_run", "reason"),
    [
        *((status, None, "STATUS") for status in ("live", "Live", "ACTIVE", "")),
        *(("VALIDATED", record, "is not a record ID") for record in ("run-7", "")),
    ],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_checks_its_status_and_run(
    run: Run, platform: _Platform, status: str, backtest_run: str | None, reason: str
) -> None:
    options = () if backtest_run is None else (f"--run={backtest_run}",)

    message = _refused_as_usage(run, platform, "strategy", "status", _ID, status, *options)

    assert "cadlag strategy status: error: " in message and reason in message
    args = _namespace("strategy", "status", _ID, "VALIDATED", status=status, run=backtest_run)
    with pytest.raises(UsageError, match=reason):
        _executed(_agent_actions.STRATEGY_STATUS, args)
    assert platform.calls == []


@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_refuses_a_reason_that_cannot_be_sent(run: Run, platform: _Platform) -> None:
    # A byte of the command line that is not UTF-8 reaches Python as a lone surrogate.
    message = _refused_as_usage(run, platform, "strategy", "status", _ID, "PAPER_TRADING", "--reason", "ok\udcff")

    assert "cadlag strategy status: error: --reason" in message
    args = _namespace("strategy", "status", _ID, "PAPER_TRADING", reason="ok\udcff")
    with pytest.raises(UsageError, match="--reason"):
        _executed(_agent_actions.STRATEGY_STATUS, args)
    assert platform.calls == []


# ── answers that are not what was asked for ─────────────────────────────────

_UNREADABLE_ANSWERS = {"not JSON": _LIVE_VALUE.encode(), "too deep": _TOO_DEEP.encode(), "not UTF-8": b'{"id": "\xff"}'}


def _wrong_answer(case: str, model: type[BaseModel]) -> object:
    """Return an action's answer that is not the paper record it acted on, with a value that must not be shown."""
    if case in _UNREADABLE_ANSWERS:
        return httpx.Response(200, content=_UNREADABLE_ANSWERS[case])
    chains = [_sample(DeploymentChainResponse, warnings=[_LIVE_VALUE])]
    held = {"broker": _LIVE_VALUE, "warnings": [_LIVE_VALUE], "chains": chains, "metadata": {"x": _LIVE_VALUE}}
    record = _OTHER_ID if case.startswith("another") else _ID
    answer = _sample(model, **held, id=record, mode="live" if "live" in case else "paper")
    return _without(answer, "mode") if case == "no mode" else answer


_WRONG_ANSWERS = ("live", "another record", "another live record", "no mode", *_UNREADABLE_ANSWERS)
_DEPLOY_PAPER = ("deploy paper", "", "POST", "/api/v1/deployments/")


@pytest.mark.parametrize(
    ("line", "read", "method", "action", "case"),
    [
        *((*row, case) for row in _PAPER_ACTIONS for case in _WRONG_ANSWERS),
        # A new deployment has no ID to compare.
        *((*_DEPLOY_PAPER, case) for case in _WRONG_ANSWERS if case != "another record"),
    ],
    ids=lambda value: value.replace(_ID, "ID"),
)
@pytest.mark.usefixtures("final_sdk_version")
def test_an_action_never_shows_an_answer_that_is_not_its_paper_record(
    run_body: Run, platform: _Platform, line: str, read: str, method: str, action: str, case: str
) -> None:
    model = _record_model(read or _DEPLOYMENT)
    # A server of another release gives a warning that has nothing to do with the record.
    platform.replies["GET", _HEALTH] = {"status": "healthy", "version": "1.3.0"}
    if read:
        platform.replies["GET", read] = _sample(model, id=_ID, mode="paper")
    platform.replies[method, action] = _wrong_answer(case, model)
    words = line.split()

    result = run_body({}, *words, "--json")
    document, code = _executed(_COMMANDS[" ".join(words[:2])], _namespace(*words, body={}))

    assert (result.code, code) == (1, 1)
    assert result.document == document
    error = document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CadlagError", None, None)
    assert "may have taken effect" in error["message"]
    assert not read or _ID in error["message"]
    assert [warning["type"] for warning in document["warnings"]] == ["ServerVersionWarning"]
    assert _OTHER_ID not in result.out + result.err
    assert _LIVE_VALUE not in result.out + result.err and "Traceback" not in result.err
    reads = [("GET", _HEALTH), *([("GET", read)] if read else [])]
    assert platform.calls == [*reads, (method, action)] * 2


@pytest.mark.parametrize("case", _UNREADABLE_ANSWERS)
@pytest.mark.parametrize(
    ("line", "read"),
    [
        ("deploy stop", _DEPLOYMENT),
        ("session pause", _SESSION),
        ("strategy status", _STRATEGY),
        ("get deployment", _DEPLOYMENT),
        ("get session-orders", _SESSION),
    ],
    ids=lambda value: value if " " in value else "",
)
@pytest.mark.usefixtures("final_sdk_version")
def test_a_lookup_that_cannot_be_decoded_is_a_refusal(
    run: Run, platform: _Platform, line: str, read: str, case: str
) -> None:
    platform.replies["GET", read] = httpx.Response(200, content=_UNREADABLE_ANSWERS[case])

    result = run(*line.split(), _ID, *(["VALIDATED"] if line == "strategy status" else []), "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["detail"]) == ("CommandRefused", None)
    assert _ID in error["message"] and "could not be read" in error["message"]
    assert _LIVE_VALUE not in result.out + result.err and "Traceback" not in result.err
    assert platform.calls == [("GET", _HEALTH), ("GET", read)]


@pytest.mark.parametrize("wrong", ["live row", "unreadable row", *_UNREADABLE_ANSWERS])
@pytest.mark.parametrize(
    ("kind", "path", "model"),
    [("deployment", "/api/v1/deployments/", DeploymentResponse), ("session", _SESSIONS, LiveSessionResponse)],
    ids=["deployment", "session"],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_a_paper_list_never_shows_a_row_that_is_not_paper(
    run: Run, platform: _Platform, kind: str, path: str, model: type[BaseModel], wrong: str
) -> None:
    paper = _sample(model, id=_ID, mode="paper")
    row = {**paper, "mode": "live", "broker": _LIVE_VALUE}
    rows = [paper, _without(row, "status") if wrong == "unreadable row" else row]
    raw = _UNREADABLE_ANSWERS.get(wrong)
    platform.replies["GET", path] = rows if raw is None else httpx.Response(200, content=raw)

    result = run("get", kind, "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["detail"]) == ("CommandRefused", None)
    assert f"The list of {kind}s could not be read as paper {kind}s only" in error["message"]
    assert _LIVE_VALUE not in result.out + result.err and "Traceback" not in result.err
    assert platform.calls == [("GET", _HEALTH), ("GET", path)]


@pytest.mark.parametrize("wrong", ["another session", *_UNREADABLE_ANSWERS])
@pytest.mark.parametrize(("part", "model"), [("orders", OrderResponse), ("metrics", LiveMetricsResponse)])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_session_read_never_shows_a_row_of_another_session(
    run: Run, platform: _Platform, part: str, model: type[BaseModel], wrong: str
) -> None:
    row = _sample(model, session_id=_OTHER_ID, tag=_LIVE_VALUE)
    raw = _UNREADABLE_ANSWERS.get(wrong)
    answer = [row] if part == "orders" else row
    platform.replies["GET", _SESSION] = _sample(LiveSessionResponse, id=_ID, mode="paper")
    platform.replies["GET", f"{_SESSION}/{part}"] = answer if raw is None else httpx.Response(200, content=raw)

    result = run("get", f"session-{part}", _ID, "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["detail"]) == ("CommandRefused", None)
    assert _ID in error["message"] and "could not be read" in error["message"]
    assert _LIVE_VALUE not in result.out + result.err and "Traceback" not in result.err
    assert platform.calls == [("GET", _HEALTH), ("GET", _SESSION), ("GET", f"{_SESSION}/{part}")]


@pytest.mark.parametrize(
    "extra",
    [
        _LIVE_VALUE.encode(),
        _TOO_DEEP.encode(),
        b'"\xff"',
        b"[" * 400 + b"]" * 400,
        b'{"\\ud800": 1}',
        b'1, "id": null',
        b"9" * 4301,
    ],
    ids=[
        *("not JSON", "too deep", "not UTF-8", "too deep to write", "key that cannot be written", "wrong shape"),
        "number too long",
    ],
)
@pytest.mark.parametrize("line", ["get strategy", "register strategy"])
def test_an_answer_that_cannot_be_read_is_one_error_with_no_traceback(
    run_body: Run, platform: _Platform, line: str, extra: bytes
) -> None:
    record = json.dumps(_record(StrategyVersionResponse)).encode()
    answer = httpx.Response(200, content=record[:-1] + b', "extra": ' + extra + b"}")
    platform.replies["GET", _STRATEGY] = platform.replies["POST", "/api/v1/strategies/"] = answer

    result = run_body({}, *line.split(), *([_ID] if line == "get strategy" else []), "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CadlagError", None, None)
    assert "answer could not be read" in error["message"]
    assert "Traceback" not in result.err
    assert len(platform.calls) == 1


def test_plain_text_escapes_a_character_the_output_cannot_hold(run: Run, platform: _Platform) -> None:
    platform.replies["GET", _HEALTH] = httpx.Response(200, content=b'{"status": "\\ud800", "version": "1.2.0"}')

    result = run("health")

    assert result.code == 0
    assert "\\ud800" in result.out


@pytest.mark.parametrize("number", ["1e999", "NaN"])
def test_a_number_json_has_no_form_for_never_reaches_the_output(run: Run, platform: _Platform, number: str) -> None:
    record = json.dumps(_record(StrategyVersionResponse)).encode()
    platform.replies["GET", _STRATEGY] = httpx.Response(200, content=record[:-1] + f', "extra": {number}}}'.encode())
    platform.replies["GET", _HEALTH] = httpx.Response(200, content=f'{{"version": "1.2.0", "x": {number}}}'.encode())

    shown = run("get", "strategy", _ID, "--json")
    refused = run("health", "--json")

    # In a record it is null, as the API writes one.
    assert (shown.code, shown.document["data"]["extra"]) == (0, None)
    assert (refused.code, refused.document["error"]["type"]) == (1, "CadlagError")
    assert "answer could not be read" in refused.document["error"]["message"]


def _error_body(extra: str) -> bytes:
    return f'{{"detail": "bars stored", "extra": {extra}}}'.encode()


@pytest.mark.parametrize(
    ("extra", "shown"),
    [
        ("[" * 400 + "7" + "]" * 400, "[" * 400 + "7" + "]" * 400),
        ("[1e999, -1e999, NaN]", '["Infinity", "-Infinity", "NaN"]'),
    ],
    ids=["deep", "numbers JSON has no form for"],
)
@pytest.mark.parametrize("line", ["data ingest", "get session"])
def test_an_http_error_keeps_its_status_and_whole_body(
    run_body: Run, platform: _Platform, line: str, extra: str, shown: str
) -> None:
    answer = httpx.Response(500, content=_error_body(extra))
    platform.replies["POST", _INGEST] = platform.replies["GET", _SESSIONS] = answer

    result = run_body({"symbol": "XAUUSD"}, *line.split(), "--json")
    plain = run_body({"symbol": "XAUUSD"}, *line.split())

    assert (result.code, plain.code) == (1, 1)
    error = result.document["error"]
    assert (error["type"], error["status_code"]) == ("CadlagError", 500)
    assert error["detail"] == json.loads(_error_body(shown))
    headline, _, detail = plain.out.partition("\n")
    assert headline == "error: CadlagError (HTTP 500): Unexpected HTTP 500"
    assert json.loads(detail) == error["detail"]
    assert "Traceback" not in result.err + plain.err


# ── filters that cannot be sent ─────────────────────────────────────────────


@pytest.mark.parametrize(("kind", "key"), [("strategy", "symbol"), ("strategy", "status"), ("dataset", "data_type")])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_filter_that_cannot_be_sent_is_a_usage_error(run: Run, platform: _Platform, kind: str, key: str) -> None:
    text = f"{key}=XAU\udcff"

    message = _refused_as_usage(run, platform, "get", kind, "--filter", text)

    assert f"cadlag get: error: --filter {key}" in message and "is not text that can be sent" in message
    with pytest.raises(UsageError, match="is not text that can be sent"):
        _executed(GET, _namespace("get", kind, filter=[text]))
    assert platform.calls == []


# ── answers that do not hold what was asked for ─────────────────────────────

_PAPER_MODELS = (DeploymentResponse, LiveSessionResponse)
_COMPARE = "/api/v1/backtest/compare"
_COMPARISON = {
    "run_ids": [_ID, _OTHER_ID],
    "metrics": {_ID: {"sharpe_ratio": 1.5}, _OTHER_ID.upper(): {"sharpe_ratio": 1.0}},
    "best_run_id": _ID,
}
_NOT_ASKED_FOR = "with a record that is not what was asked for"


def _assert_not_shown(result: _Result, error_type: str, message: str) -> None:
    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == (error_type, None, None)
    assert message in error["message"]
    assert result.document["warnings"] == []
    assert _LIVE_VALUE not in result.out + result.err and _OTHER_ID not in result.out + result.err
    assert "Traceback" not in result.err


@pytest.mark.parametrize(
    ("line", "method", "path", "answer"),
    [
        (f"params stage {_ID}", "PUT", _PARAMS, _record(StrategyVersionResponse, id=_OTHER_ID, warnings=[_LIVE_VALUE])),
        (
            f"register dataset-version {_ID}",
            "POST",
            f"/api/v1/datasets/{_ID}/freeze",
            _record(DatasetVersionResponse, dataset_id=_OTHER_ID),
        ),
        (
            f"register feature-set-version {_ID}",
            "POST",
            f"/api/v1/feature-sets/{_ID}/versions",
            _record(FeatureSetVersionResponse, definition_id=_OTHER_ID),
        ),
    ],
    ids=["params stage", "dataset-version", "feature-set-version"],
)
def test_a_command_with_a_body_never_shows_an_answer_to_something_else(
    run_body: Run, platform: _Platform, line: str, method: str, path: str, answer: dict[str, Any]
) -> None:
    platform.replies[method, path] = answer

    result = run_body({}, *line.split(), "--json")

    _assert_not_shown(result, "CadlagError", _NOT_ASKED_FOR)
    assert "may have been made" in result.document["error"]["message"]
    assert platform.calls == [(method, path)]


@pytest.mark.parametrize(
    "held", [{"id": _OTHER_ID}, {"status": "TESTING"}, {"id": "gold"}], ids=["ID", "status", "not an ID"]
)
@pytest.mark.usefixtures("final_sdk_version")
def test_strategy_status_never_shows_an_answer_to_another_move(
    run: Run, platform: _Platform, held: dict[str, str]
) -> None:
    _serve_strategy(platform, "PAPER_TRADING", [])
    platform.replies["PATCH", _STATUS] = _record(
        StrategyVersionResponse, **{"status": "VALIDATED", "symbol": _LIVE_VALUE, **held}
    )

    result, _ = _status_both_ways(run, _ID, "VALIDATED")

    _assert_not_shown(result, "CadlagError", _NOT_ASKED_FOR)
    assert "may have been made" in result.document["error"]["message"]
    assert platform.calls == [*_READS, ("GET", _SESSIONS), ("PATCH", _STATUS)] * 2


@pytest.mark.parametrize("held", [_ID, None], ids=["another run", "no run"])
@pytest.mark.usefixtures("final_sdk_version")
def test_a_rebaseline_never_shows_an_answer_on_another_run(run: Run, platform: _Platform, held: str | None) -> None:
    _serve_strategy(platform, "VALIDATED", [])
    platform.replies["PATCH", _STATUS] = _record(
        StrategyVersionResponse, status="VALIDATED", validated_bindings_id=held, symbol=_LIVE_VALUE
    )

    result, _ = _status_both_ways(run, _ID, "VALIDATED", "--run", _OTHER_ID)

    _assert_not_shown(result, "CadlagError", _NOT_ASKED_FOR)
    assert "may have been made" in result.document["error"]["message"]
    assert platform.calls == [*_READS, ("GET", _SESSIONS), ("PATCH", _STATUS)] * 2


_LARGE = 9007199254740993  # The platform keeps amounts as floating-point numbers, which cannot hold this one.
_DATES = {"start_date": "2024-01-01", "end_date": "2024-01-02"}


def _one_chain(**held: object) -> dict[str, Any]:
    chain = _as_data(DeploymentChainResponse, _sample(DeploymentChainResponse, **held))
    return _record(DeploymentResponse, chains=[chain])


@pytest.mark.parametrize(
    ("line", "body", "path", "answer"),
    [
        (
            f"register dataset-version {_ID}",
            {**_DATES, "version_tag": ""},
            f"/api/v1/datasets/{_ID}/freeze",
            _record(DatasetVersionResponse, id=_OTHER_ID, version_tag="snap-c7c9f0b0"),
        ),
        (
            f"register feature-set-version {_ID}",
            {"dataset_version_id": _THIRD_ID, "version_tag": ""},
            f"/api/v1/feature-sets/{_ID}/versions",
            _record(FeatureSetVersionResponse, id=_OTHER_ID, version_tag="feat-a5c36752"),
        ),
        (
            "register strategy",
            {"initial_cash": _LARGE},
            "/api/v1/strategies/",
            _record(StrategyVersionResponse, id=_OTHER_ID, initial_cash=float(_LARGE)),
        ),
        (
            "backtest simulation",
            {"initial_cash": _LARGE, "mode": "simulation"},
            _BACKTEST,
            _record(BacktestResultResponse, run_id=_OTHER_ID, mode="simulation", initial_cash=float(_LARGE)),
        ),
        (
            "deploy paper",
            {"strategy_version_id": _ID, "initial_cash": _LARGE, "mode": "paper"},
            "/api/v1/deployments/",
            _one_chain(strategy_version_id=_ID, initial_cash=float(_LARGE)),
        ),
        (
            f"deploy add-chain {_ID}",
            {"strategy_version_id": _ID, "initial_cash": _LARGE},
            f"{_DEPLOYMENT}/chains",
            _one_chain(strategy_version_id=_ID, initial_cash=float(_LARGE)),
        ),
    ],
    ids=["dataset tag", "feature-set tag", "strategy cash", "backtest cash", "deployment cash", "chain cash"],
)
def test_a_value_the_platform_fills_or_converts_is_shown_as_a_success(
    run_body: Run, platform: _Platform, line: str, body: dict[str, object], path: str, answer: dict[str, Any]
) -> None:
    platform.replies["GET", _DEPLOYMENT] = _record(DeploymentResponse)
    platform.replies["POST", path] = answer
    words = line.split()
    given = {key: value for key, value in body.items() if key != "mode"}
    command = next(row for row in _BODY_COMMANDS if row.words == tuple(words[: len(row.words)]))

    result = run_body(given, *words, "--json")
    (sent,) = (request for request in platform.requests if request.method == "POST")
    document, code = _executed(command, _namespace(*words, body=given))

    assert (result.code, code) == (0, 0), result.out
    assert result.document == document
    assert {**document["data"], **answer} == document["data"]
    assert _sent(sent) == body
    assert platform.calls.count(("POST", path)) == 2  # One write from each entry point.


@pytest.mark.parametrize(
    ("line", "body", "path", "answer"),
    [
        ("register model", {"version_tag": "v7"}, "/api/v1/models/", _record(ModelArtifactResponse, version_tag="v8")),
        ("data ingest", {"symbol": "XAUUSD"}, _INGEST, _sample(IngestResultResponse, symbol="EURUSD")),
        (
            "backtest simulation --promotion-grade",
            {},
            _BACKTEST,
            _record(BacktestResultResponse, mode="research", promotion_grade=False),
        ),
        ("deploy paper", {"broker": "mt5"}, "/api/v1/deployments/", _record(DeploymentResponse, broker="oanda")),
        (f"deploy remove-chain {_ID} chain-2", {}, f"{_DEPLOYMENT}/chains/chain-2", _one_chain(chain_id="chain-2")),
    ],
    ids=["model", "ingest", "backtest", "deploy paper", "remove-chain"],
)
def test_other_details_are_shown_as_the_platform_returns_them(
    run_body: Run, platform: _Platform, line: str, body: dict[str, object], path: str, answer: dict[str, Any]
) -> None:
    # A written limit: only what guards a write, and which record is shown, is compared.
    platform.replies["GET", _DEPLOYMENT] = _record(DeploymentResponse)
    platform.replies["POST", path] = platform.replies["DELETE", path] = answer

    result = run_body(body, *line.split(), "--json")

    assert result.code == 0, result.out
    data = result.document["data"]
    assert {**data, **answer} == data


@pytest.mark.parametrize("revision", [2, None])
def test_a_resume_never_shows_a_session_on_another_revision(
    run: Run, platform: _Platform, revision: int | None
) -> None:
    platform.replies["GET", _SESSION] = _record(LiveSessionResponse)
    platform.replies["POST", f"{_SESSION}/resume"] = _record(
        LiveSessionResponse, params_revision=revision, warnings=[_LIVE_VALUE]
    )

    result = run("session", "resume", _ID, "--revision", "3", "--json")

    _assert_not_shown(result, "CadlagError", "may have taken effect")
    assert platform.calls == [("GET", _SESSION), ("POST", f"{_SESSION}/resume")]


_IDENTIFIED = [
    row for row in _ONE if row[2] not in (PromotionEligibilityResponse, DeploymentResponse, LiveSessionResponse)
]


@pytest.mark.parametrize("held", [_OTHER_ID, _LIVE_VALUE])
@pytest.mark.parametrize(
    ("kind", "record", "path", "model"),
    [
        *((kind, _ID, path, model) for kind, path, model in _IDENTIFIED if model is not LiveMetricsResponse),
        ("backtest-sweep", _ID, f"backtest/sweeps/{_ID}/results", SweepResultResponse),
        ("config", "execution.max_retries", "config/execution.max_retries", ConfigValueResponse),
    ],
    ids=lambda value: value if isinstance(value, str) and "/" not in value and value != _ID else "",
)
def test_get_never_shows_a_record_other_than_the_one_asked_for(
    run: Run, platform: _Platform, kind: str, record: str, path: str, model: type[BaseModel], held: str
) -> None:
    field = "id" if "id" in _record(model) else next(iter(_HELD[model]))
    platform.replies["GET", f"/api/v1/{path}"] = _record(model, **{field: held})

    _assert_not_shown(run("get", kind, record, "--json"), "CadlagError", _NOT_ASKED_FOR)


@pytest.mark.parametrize("line", ["get pipeline-run", "lineage inspect pipeline-run"])
def test_another_runs_warnings_are_never_shown(run: Run, platform: _Platform, line: str) -> None:
    platform.replies["GET", f"/api/v1/pipeline/runs/{_ID}"] = _record(
        PipelineRunResponse, id=_OTHER_ID, warnings=[_LIVE_VALUE]
    )

    _assert_not_shown(run(*line.split(), _ID, "--json"), "CadlagError", _NOT_ASKED_FOR)


_SCORE = {"sharpe_ratio": 1.5}


@pytest.mark.parametrize(
    "held",
    [
        {"run_ids": [_ID]},
        {"run_ids": [_ID, _ID]},
        {"run_ids": [_OTHER_ID, _ID]},
        {"run_ids": [_ID, _OTHER_ID, _ID]},
        {"metrics": {_THIRD_ID: _SCORE}, "best_run_id": _THIRD_ID},
        {"metrics": {_ID: _SCORE}},
        {"metrics": {_ID: _SCORE, _OTHER_ID: _SCORE, _THIRD_ID: _SCORE}},
        {"metrics": {_ID: _SCORE, "gold": _SCORE}},
        {"best_run_id": _THIRD_ID},
    ],
    ids=[
        *("one run", "one run twice", "another order", "a run more", "another run's result", "no metrics of a run"),
        *("metrics of another run", "metrics of no run", "another run as best"),
    ],
)
def test_get_never_shows_a_comparison_of_other_runs(run: Run, platform: _Platform, held: dict[str, object]) -> None:
    platform.replies["POST", _COMPARE] = {**_COMPARISON, **held}

    result = run("get", "backtest-comparison", f"{_ID},{_OTHER_ID}", "--json")

    assert (result.code, result.document["error"]["type"]) == (1, "CadlagError")
    assert _NOT_ASKED_FOR in result.document["error"]["message"] and _THIRD_ID not in result.out


@pytest.mark.parametrize("best", [None, _OTHER_ID.upper()])
def test_get_shows_a_comparison_of_the_runs_named(run: Run, platform: _Platform, best: str | None) -> None:
    platform.replies["POST", _COMPARE] = {**_COMPARISON, "best_run_id": best}

    assert run("get", "backtest-comparison", f"{_ID},{_OTHER_ID}").code == 0


def test_a_text_filter_is_compared_as_text(run: Run, platform: _Platform) -> None:
    # A model's version is text, also when it looks like an ID.
    platform.replies["GET", "/api/v1/experiments"] = [_record(ExperimentResponse, model_version=_ID.upper())]

    results = [run("get", "experiment", "--filter", f"model_version={text}", "--json") for text in (_ID, _ID.upper())]

    _assert_not_shown(results[0], "CadlagError", _NOT_ASKED_FOR)
    assert results[1].code == 0


@pytest.mark.parametrize("limit", [None, 0, 1])
@pytest.mark.parametrize(
    ("arguments", "path", "model"),
    [row[:3] for row in _LISTS if "limit" in row[3]],
    ids=[row[0] for row in _LISTS if "limit" in row[3]],
)
def test_get_never_shows_more_rows_than_it_asked_for(
    run: Run, platform: _Platform, arguments: str, path: str, model: type[BaseModel], limit: int | None
) -> None:
    (default,) = (int(row[3]["limit"]) for row in _LISTS if row[1] == path)
    asked = default if limit is None else limit
    options = () if limit is None else ("--filter", f"limit={limit}")
    platform.replies["GET", f"/api/v1/{path}"] = [_record(model)] * asked
    full = run("get", *arguments.split(), *options)
    platform.replies["GET", f"/api/v1/{path}"] = [_record(model)] * (asked + 1)
    over = run("get", *arguments.split(), *options, "--json")

    assert full.code == 0, full.out
    assert over.code == 1
    assert over.document["error"]["type"] == ("CommandRefused" if model in _PAPER_MODELS else "CadlagError")
    assert "could not be read" in over.document["error"]["message"]


def test_get_shows_bindings_that_name_no_strategy_version(run: Run, platform: _Platform) -> None:
    # The field can be null.
    platform.replies["GET", f"{_STRATEGY}/bindings"] = _record(VersionBindingsResponse, strategy_version_id=None)

    assert run("get", "strategy-bindings", _ID).code == 0


_FILTERED: list[tuple[str, str, type[BaseModel], str, str]] = [
    ("strategy", "strategies/", StrategyVersionResponse, "status", "VALIDATED"),
    ("strategy", "strategies/", StrategyVersionResponse, "symbol", "XAUUSD"),
    ("model", "models/", ModelArtifactResponse, "status", "VALIDATED"),
    ("model", "models/", ModelArtifactResponse, "framework", "pytorch"),
    ("dataset", "datasets/", DatasetResponse, "symbol", "XAUUSD"),
    ("dataset", "datasets/", DatasetResponse, "data_type", "ohlcv"),
    ("dataset-version", f"datasets/{_ID}/versions", DatasetVersionResponse, "dataset_id", _ID),
    ("dataset-version", f"datasets/{_ID}/versions", DatasetVersionResponse, "status", "FROZEN"),
    ("feature-set-version", "feature-sets/versions/", FeatureSetVersionResponse, "definition_id", _ID),
    ("feature-set-version", "feature-sets/versions/", FeatureSetVersionResponse, "status", "MATERIALIZED"),
    ("label-set-version", "label-sets/versions/", LabelSetVersionResponse, "definition_id", _ID),
    ("label-set-version", "label-sets/versions/", LabelSetVersionResponse, "feature_set_version_id", _ID),
    ("label-set-version", "label-sets/versions/", LabelSetVersionResponse, "status", "MATERIALIZED"),
    ("validation-report", "validation/reports", ValidationReportResponse, "report_type", "TRADING"),
    ("validation-report", "validation/reports", ValidationReportResponse, "strategy_version_id", _ID),
    ("validation-report", "validation/reports", ValidationReportResponse, "model_version_id", _ID),
    ("backtest-result", "backtest/results", BacktestResultResponse, "strategy_version_id", _ID),
    ("backtest-sweep", "backtest/sweeps", SweepHistoryResponse, "strategy_version_id", _ID),
    ("pipeline-run", "pipeline/runs", PipelineRunResponse, "status", "COMPLETED"),
    ("pipeline-run", "pipeline/runs", PipelineRunResponse, "pipeline_type", "training"),
    ("experiment", "experiments", ExperimentResponse, "status", "RUNNING"),
    ("experiment", "experiments", ExperimentResponse, "model_version", "v7"),
    ("deployment", "deployments/", DeploymentResponse, "status", "RUNNING"),
    ("session", "live/sessions", LiveSessionResponse, "status", "RUNNING"),
    ("session", "live/sessions", LiveSessionResponse, "deployment_id", _ID),
]


@pytest.mark.parametrize(
    ("kind", "path", "model", "key", "value"), _FILTERED, ids=[f"{row[0]} {row[3]}" for row in _FILTERED]
)
def test_get_never_shows_a_row_its_filter_leaves_out(
    run: Run, platform: _Platform, kind: str, path: str, model: type[BaseModel], key: str, value: str
) -> None:
    def row(held: str) -> dict[str, Any]:
        return _record(model, **({"bindings": {key: held}} if model is BacktestResultResponse else {key: held}))

    options = [
        "--filter",
        f"{key}={value}",
        *(["--filter", f"dataset_id={_ID}"] if key == "status" and kind == "dataset-version" else []),
    ]
    platform.replies["GET", f"/api/v1/{path}"] = [row(value.upper() if value == _ID else value)]
    shown = run("get", kind, *options)
    platform.replies["GET", f"/api/v1/{path}"] = [row(value), row(_OTHER_ID if value == _ID else _LIVE_VALUE)]
    result = run("get", kind, *options, "--json")

    assert shown.code == 0, shown.out
    paper = kind in ("deployment", "session")
    _assert_not_shown(
        result, "CommandRefused" if paper else "CadlagError", "could not be read" if paper else _NOT_ASKED_FOR
    )


@pytest.mark.parametrize(
    ("options", "code"), [((), 1), (("--filter", "active_only=true"), 1), (("--filter", "active_only=false"), 0)]
)
def test_get_shows_an_inactive_risk_profile_only_when_asked(
    run: Run, platform: _Platform, options: tuple[str, ...], code: int
) -> None:
    platform.replies["GET", "/api/v1/risk/profiles"] = [_record(RiskProfileResponse, is_active=False)]

    assert run("get", "risk-profile", *options).code == code


@pytest.mark.parametrize("content", [b"{}", b"null", b'"text"', b"7"], ids=["object", "null", "text", "number"])
@pytest.mark.parametrize(("arguments", "path"), [row[:2] for row in _LISTS], ids=[row[0].split()[0] for row in _LISTS])
def test_get_never_shows_a_list_answer_that_is_not_a_list(
    run: Run, platform: _Platform, arguments: str, path: str, content: bytes
) -> None:
    platform.replies["GET", _SESSION] = _record(LiveSessionResponse)
    platform.replies["GET", f"/api/v1/{path}"] = httpx.Response(200, content=content)

    result = run("get", *arguments.split(), "--json")

    assert result.code == 1
    error = result.document["error"]
    assert error["type"] == ("CommandRefused" if "session" in arguments or arguments == "deployment" else "CadlagError")
    assert "could not be read" in error["message"] and "Traceback" not in result.err


@pytest.mark.usefixtures("records")
@pytest.mark.parametrize("wrong", ["record", "listed report", "report list"])
def test_lineage_never_shows_a_record_that_is_not_the_one_asked_for(
    run: Run, platform: _Platform, records: dict[str, dict[str, Any]], wrong: str
) -> None:
    if wrong == "record":
        records["run"]["run_id"] = _IDS["training"]
    else:
        report = {**records["evidence"], "metadata": {"x": _LIVE_VALUE}}
        platform.replies["GET", _REPORTS] = [report] if wrong == "listed report" else {}

    result = run("lineage", "inspect", "strategy", _IDS["strategy"], "--json")

    assert (result.code, result.document["error"]["type"]) == (1, "CadlagError")
    expected = "could not be read" if wrong == "report list" else _NOT_ASKED_FOR
    assert expected in result.document["error"]["message"]
    assert _LIVE_VALUE not in result.out + result.err


# ── runs: start, wait and cancel ────────────────────────────────────────────

_TRAINING = "/api/v1/pipeline/training"
_RUN = f"/api/v1/pipeline/runs/{_ID}"
_RUN_COMMANDS = {
    "train": _TRAINING,
    "validate": "/api/v1/pipeline/validation",
    "predictions": "/api/v1/pipeline/predictions/materialize",
}


class _Clock:
    """A clock that only ``sleep()`` and the stub platform move."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(_agent_research, "time", fake)
    return fake


def _pipeline_run(status: str, **values: object) -> dict[str, Any]:
    return _record(PipelineRunResponse, status=status, **values)


def _serve_run(platform: _Platform, clock: _Clock, start: object, *reads: object) -> None:
    """Answer the start of a run, then each read of it in turn; ``(seconds, reply)`` answers after a delay."""
    left = list(reads)

    def read(_request: httpx.Request) -> object:
        reply = left.pop(0)
        if isinstance(reply, tuple):
            delay, reply = reply
            clock.now += delay
        return reply

    for path in _RUN_COMMANDS.values():
        platform.replies["POST", path] = start
    platform.replies["GET", _RUN] = read


@pytest.mark.parametrize(
    ("end", "code", "error_type"),
    [("COMPLETED", 0, None), ("FAILED", 1, "RunNotCompleted"), ("CANCELLED", 1, "RunNotCompleted")],
)
@pytest.mark.parametrize("line", _RUN_COMMANDS)
@pytest.mark.usefixtures("final_sdk_version")
def test_wait_reads_the_run_every_5_seconds_until_it_ends(
    run_body: Run, platform: _Platform, clock: _Clock, line: str, end: str, code: int, error_type: str | None
) -> None:
    ended = _pipeline_run(end, error="why it ended", id=_ID.upper())
    _serve_run(platform, clock, _pipeline_run("PENDING"), _pipeline_run("RUNNING"), _pipeline_run("RUNNING"), ended)

    result = run_body({}, line, "--wait", "--json")

    assert result.code == code
    shown = _as_data(PipelineRunResponse, ended)
    if error_type is None:
        assert result.document["data"] == shown
    else:
        error = result.document["error"]
        assert (error["type"], error["status_code"], error["detail"]) == (error_type, None, shown)
        assert _ID in error["message"] and end in error["message"]
    assert clock.sleeps == [5, 5, 5]
    assert platform.calls == [("GET", _HEALTH), ("POST", _RUN_COMMANDS[line]), *[("GET", _RUN)] * 3]


def test_a_run_that_has_ended_at_its_start_is_not_read(run_body: Run, platform: _Platform, clock: _Clock) -> None:
    _serve_run(platform, clock, _pipeline_run("COMPLETED"))

    assert run_body({}, "predictions", "--wait").code == 0

    assert (clock.sleeps, len(platform.calls)) == ([], 1)


@pytest.mark.parametrize(
    ("bound", "sleeps", "timeouts", "stage"),
    [
        ("12", [5, 5, 2], [30.0, 7.0, 2.0], "second read"),
        ("10", [5, 5], [30.0, 5.0], "first read"),
        ("3", [3], [30.0], "start"),
    ],
)
def test_wait_stops_at_its_bound_with_the_run_still_going(
    run_body: Run,
    platform: _Platform,
    clock: _Clock,
    bound: str,
    sleeps: list[int],
    timeouts: list[float],
    stage: str,
) -> None:
    reads = [_pipeline_run("RUNNING", current_stage=name) for name in ("first read", "second read")]
    _serve_run(platform, clock, _pipeline_run("PENDING", current_stage="start"), *reads)

    result = run_body({}, "train", "--wait", "--wait-timeout", bound, "--json")

    assert result.code == 3
    error = result.document["error"]
    assert (error["type"], error["status_code"], error["detail"]["current_stage"]) == ("WaitTimeout", None, stage)
    assert _ID in error["message"] and f"{bound} seconds" in error["message"]
    assert clock.sleeps == sleeps
    # No read starts at the bound, each waits at most the time left, and no cancel is sent.
    assert platform.read_timeouts == timeouts
    assert platform.calls == [("POST", _TRAINING), *[("GET", _RUN)] * (len(timeouts) - 1)]


@pytest.mark.parametrize(
    "late",
    [
        [(3, _pipeline_run("COMPLETED", current_stage="late"))],
        [(2, _pipeline_run("COMPLETED", current_stage="late"))],
        [(2, httpx.ReadTimeout("slow")), (1, _pipeline_run("COMPLETED", current_stage="late"))],
        [(3, httpx.Response(500, json={"detail": "late"}))],
        [(3, httpx.Response(200, text="late"))],
        [(3, _pipeline_run("COMPLETED", id=_OTHER_ID))],
    ],
    ids=["answer", "answer at the bound", "retry", "HTTP error", "unreadable", "another run"],
)
def test_a_read_that_answers_after_the_bound_is_not_used(
    run_body: Run, platform: _Platform, clock: _Clock, late: list[object]
) -> None:
    _serve_run(platform, clock, _pipeline_run("PENDING"), _pipeline_run("RUNNING", current_stage="in time"), *late)

    result = run_body({}, "train", "--wait", "--wait-timeout", "12", "--json")

    assert result.code == 3
    error = result.document["error"]
    assert (error["type"], error["detail"]["status"]) == ("WaitTimeout", "RUNNING")
    assert error["detail"]["current_stage"] == "in time"
    assert platform.read_timeouts[2:] == [2.0] * len(late)


@pytest.mark.parametrize(
    ("answer", "code", "error"),
    [
        (httpx.Response(500, json={"detail": "no database"}), 1, ("CadlagError", 500, {"detail": "no database"})),
        (httpx.Response(200, text="<html>"), 1, ("CadlagError", None, None)),
        (httpx.ConnectError("gone"), 3, ("ConnectionError", None, None)),
    ],
    ids=["500", "unreadable", "unreachable"],
)
def test_a_read_that_fails_in_time_ends_the_wait_with_its_error(
    run_body: Run, platform: _Platform, clock: _Clock, answer: object, code: int, error: tuple[object, ...]
) -> None:
    _serve_run(platform, clock, _pipeline_run("PENDING"), _pipeline_run("RUNNING"), *[answer] * 4)

    result = run_body({}, "train", "--wait", "--json")

    assert result.code == code
    document = result.document["error"]
    assert (document["type"], document["status_code"], document["detail"]) == error
    assert clock.sleeps == [5, 5]


def test_wait_keeps_its_reads_and_bound_under_a_read_timeout(run_body: Run, platform: _Platform, clock: _Clock) -> None:
    going = _pipeline_run("RUNNING")
    _serve_run(platform, clock, going, going, (3580, going), going)

    result = run_body({}, "train", "--wait", "--read-timeout", "2", "--json")

    # The bound is 3600 seconds: reads at 5 and 10, one that answers at 3590, one at 3595, and none at 3600.
    assert (result.code, result.document["error"]["type"]) == (3, "WaitTimeout")
    assert platform.read_timeouts == [2.0] * 4
    assert clock.sleeps == [5] * 4


def test_run_warnings_are_given_once_from_the_first_read_that_shows_them(
    run_body: Run, platform: _Platform, clock: _Clock
) -> None:
    _serve_run(
        platform,
        clock,
        _pipeline_run("PENDING", warnings=["a default"]),
        _pipeline_run("RUNNING", warnings=["a default", "a gap"]),
        _pipeline_run("RUNNING", warnings=["a default", "a gap", "a gap", "a leak"]),
        httpx.Response(500, json={"detail": "no database"}),
    )

    result = run_body({}, "train", "--wait", "--json")

    assert result.code == 1
    assert [warning["message"] for warning in result.document["warnings"]] == ["a default", "a gap", "a gap", "a leak"]
    assert {warning["type"] for warning in result.document["warnings"]} == {"UserWarning"}


@pytest.mark.parametrize("held", [f"../live/sessions/{_OTHER_ID}", "", "run-7"])
def test_a_run_id_that_is_not_a_uuid_is_never_read(
    run_body: Run, platform: _Platform, clock: _Clock, held: str
) -> None:
    _serve_run(platform, clock, _pipeline_run("PENDING", id=held, error=_LIVE_VALUE))

    result = run_body({}, "train", "--wait", "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("CadlagError", None, None)
    assert "names no valid run ID" in error["message"] and "was started" in error["message"]
    assert _LIVE_VALUE not in result.out
    assert (platform.calls, clock.sleeps) == ([("POST", _TRAINING)], [])


def test_a_read_that_answers_another_run_ends_the_wait(run_body: Run, platform: _Platform, clock: _Clock) -> None:
    other = _pipeline_run("COMPLETED", id=_OTHER_ID, error=_LIVE_VALUE, warnings=[_LIVE_VALUE])
    _serve_run(platform, clock, _pipeline_run("PENDING"), other)

    _assert_not_shown(run_body({}, "train", "--wait", "--json"), "CadlagError", _NOT_ASKED_FOR)

    assert platform.calls == [("POST", _TRAINING), ("GET", _RUN)]


@pytest.mark.parametrize("line", _RUN_COMMANDS)
def test_a_run_command_without_wait_returns_at_once(
    run_body: Run, platform: _Platform, clock: _Clock, line: str
) -> None:
    started = _pipeline_run("PENDING", warnings=["a default"])
    _serve_run(platform, clock, started)

    result = run_body({}, line, "--json")
    # The MCP server's arguments hold no wait at all.
    document, code = _executed(_COMMANDS[line], argparse.Namespace(body={}, read_timeout=None))

    assert (result.code, code) == (0, 0)
    assert result.document == document
    assert document["data"] == _as_data(PipelineRunResponse, started)
    assert document["warnings"] == [{"type": "UserWarning", "message": "a default"}]
    assert platform.calls == [("POST", _RUN_COMMANDS[line])] * 2
    assert clock.sleeps == []


def test_chain_validation_is_sent_and_a_chained_key_refused(run_body: Run, platform: _Platform) -> None:
    platform.replies["POST", _TRAINING] = _pipeline_run("PENDING")

    refused = run_body({"chain_validation": True, "chained_experiment_id": _ID}, "train", "--wait", "--json")
    assert (refused.code, refused.document["error"]["type"], platform.calls) == (1, "CommandRefused", [])

    assert run_body({"chain_validation": True}, "train").code == 0
    assert _sent(platform.requests[0]) == {"chain_validation": True}


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "abc", ""])
@pytest.mark.usefixtures("final_sdk_version", "clock")
def test_wait_timeout_must_be_a_number_of_seconds_above_0(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    _type_body(monkeypatch, {})

    message = _refused_as_usage(run, platform, "train", "--wait", f"--wait-timeout={value}")

    assert "cadlag train: error: argument --wait-timeout: " in message
    assert "is not a number of seconds above 0" in message


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"wait": False, "wait_timeout": 3600.0}, "--wait-timeout goes with --wait"),
        *(
            ({"wait": True, "wait_timeout": bound}, "above 0")
            for bound in (0, -1.0, float("nan"), float("inf"), "5", True)
        ),
    ],
    ids=["no wait", "zero", "negative", "nan", "inf", "text", "true"],
)
@pytest.mark.usefixtures("final_sdk_version", "clock")
def test_execute_checks_the_wait_options(platform: _Platform, changes: dict[str, object], reason: str) -> None:
    with pytest.raises(UsageError, match=reason):
        _executed(_agent_research.TRAIN, _namespace("train", body={}, **changes))

    assert platform.calls == []


@pytest.mark.usefixtures("final_sdk_version")
def test_wait_timeout_without_wait_is_a_usage_error(
    run: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An explicit 3600 is told from the default.
    _type_body(monkeypatch, {})

    message = _refused_as_usage(run, platform, "validate", "--wait-timeout", "3600")

    assert "cadlag validate: error: --wait-timeout goes with --wait" in message


@pytest.mark.parametrize("body", [{}, {"feature_set_version_id": _OTHER_ID}])
def test_predictions_send_a_body_with_or_without_a_feature_set_version(
    run_body: Run, platform: _Platform, body: dict[str, str]
) -> None:
    platform.replies["POST", _RUN_COMMANDS["predictions"]] = _pipeline_run("PENDING")

    assert run_body(body, "predictions").code == 0

    assert _sent(platform.requests[0]) == body


@pytest.mark.usefixtures("final_sdk_version")
def test_runs_cancel_returns_the_run_as_the_route_answers(run: Run, platform: _Platform) -> None:
    answer = _pipeline_run("RUNNING", warnings=["a gap"], id=_ID.upper())
    platform.replies["POST", f"{_RUN}/cancel"] = answer

    result = run("runs", "cancel", _ID.upper(), "--json")

    assert result.code == 0
    assert result.document["command"] == "runs cancel"
    assert result.document["data"] == _as_data(PipelineRunResponse, answer)
    assert result.document["warnings"] == [{"type": "UserWarning", "message": "a gap"}]
    assert platform.calls == [("GET", _HEALTH), ("POST", f"{_RUN}/cancel")]
    assert platform.requests[1].content == b""


def test_runs_cancel_never_shows_another_run(run: Run, platform: _Platform) -> None:
    platform.replies["POST", f"{_RUN}/cancel"] = _pipeline_run("CANCELLED", id=_OTHER_ID, warnings=[_LIVE_VALUE])

    result = run("runs", "cancel", _ID, "--json")

    _assert_not_shown(result, "CadlagError", _NOT_ASKED_FOR)
    assert "may have been made" in result.document["error"]["message"]


@pytest.mark.usefixtures("final_sdk_version")
def test_runs_cancel_checks_its_id(run: Run, platform: _Platform) -> None:
    assert "is not a record ID" in _refused_as_usage(run, platform, "runs", "cancel", f"../runs/{_ID}")
    with pytest.raises(UsageError, match="is not a record ID"):
        _executed(_agent_research.RUNS_CANCEL, _namespace("runs", "cancel", "run-7"))
    assert platform.calls == []


# ── cadlag conform ──────────────────────────────────────────────────────────

_GROUP = {"settings": [{"name": ["f"]}]}
_LABEL = {
    "name": "next-change",
    "builder": "cadlag_sdk.labels.builtin:ForwardChange",
    "params": {"source": "close", "bars_ahead": 1, "name": "label"},
}
_HOURS = [f"2024-01-0{day} {hour:02d}:00:00" for day in (1, 2) for hour in range(20)]


class _Change(BaseFeatureBuilder):
    """Reads the bar before; prints once per build."""

    prefixes = ("t_",)

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        print("building")
        print("a remark", file=sys.stderr)
        return pd.DataFrame({"f": self.values(data)}, index=data.index)

    def values(self, data: pd.DataFrame) -> pd.Series:
        return data["close"].diff()


class _AheadOfTime(_Change):
    def values(self, data: pd.DataFrame) -> pd.Series:
        return data["close"] - data["close"].mean()


class _Broken(_Change):
    def values(self, data: pd.DataFrame) -> pd.Series:
        raise RuntimeError("odd bar")


class _Ending(_Change):
    def values(self, data: pd.DataFrame) -> pd.Series:
        raise SystemExit(7)


class _NeedsArguments(_Change):
    def __init__(self, window: int) -> None:
        self.window = window


class _AheadLabel(BaseLabelBuilder):
    """Declares one bar ahead, and reads the whole input."""

    version = "1"

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        return LabelSchema(columns=[LabelColumn(name="label", type="float")], horizon=1, sampling="every_bar")

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        values = data["close"] - data["close"].mean()
        values.iloc[-1] = float("nan")
        return pd.DataFrame({"label": values}, index=data.index)


def _bars(times: Sequence[object] = _HOURS, **columns: object) -> pd.DataFrame:
    rows = len(times)
    close = [100.0 + (row * 7) % 5 for row in range(rows)]
    bars = {"open": close, "high": close, "low": close, "close": close, "volume": [1.0] * rows}
    return pd.DataFrame({"timestamp": list(times), **bars, **columns})


def _write(frame: pd.DataFrame, path: Path) -> str:
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path)
    return str(path)


class _InProcessChild:
    """Runs the child's ``main()`` in this process, and keeps how it was started and waited for."""

    started: ClassVar[list[_InProcessChild]] = []

    def __init__(self, argv: list[str], **settings: object) -> None:
        self.argv, self.settings = argv, settings
        self.waits: list[float] = []
        self.pid, self.returncode = 4321, 0
        self.started.append(self)

    def __enter__(self) -> _InProcessChild:
        return self

    def __exit__(self, *_: object) -> None:
        return

    def communicate(self, timeout: float) -> tuple[bytes, bytes]:
        self.waits.append(timeout)
        assert self.argv[:3] == [sys.executable, "-m", "cadlag_sdk._agent_conform_child"]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                self.returncode = _agent_conform_child.main(self.argv[3:])
            except SystemExit as exc:
                assert isinstance(exc.code, int)
                self.returncode = exc.code
        return out.getvalue().encode(), err.getvalue().encode()


@pytest.fixture
def child(monkeypatch: pytest.MonkeyPatch) -> list[_InProcessChild]:
    """Run each check's child in this process, and return the children started."""
    monkeypatch.setattr(_InProcessChild, "started", [])
    monkeypatch.setattr(subprocess, "Popen", _InProcessChild)
    return _InProcessChild.started


def _feature_line(data: str, *options: str, builder: str = "_Change") -> tuple[str, ...]:
    path = builder if ":" in builder else f"{__name__}:{builder}"
    return ("conform", "feature", "--builder", path, "--group-key", "t_x", "--data", data, *options)


def _label_line(data: str, *options: str) -> tuple[str, ...]:
    return ("conform", "label", "--data", data, *options)


def _own_label(builder: str) -> dict[str, object]:
    return {"name": "own", "builder": f"{__name__}:{builder}", "params": {}}


_REAL_BUILDER = """
import time
from cadlag_sdk.features import BaseFeatureBuilder

class Change(BaseFeatureBuilder):
    prefixes = ("t_",)
    def build(self, data, group_key, settings):
        print("building")
        return data[["close"]].diff().rename(columns={"close": "f"})

class Slow(Change):
    def build(self, data, group_key, settings):
        time.sleep(60)
"""


@pytest.fixture
def user_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A working directory that holds the user's own builder module, with real child processes allowed."""
    (tmp_path / "my_builders.py").write_text(_REAL_BUILDER, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", _POPEN)
    return tmp_path


def test_conform_feature_runs_in_a_child_and_returns_its_cut_points(
    run_body: Run, platform: _Platform, user_folder: Path
) -> None:
    _write(_bars(), user_folder / "bars.csv")

    result = run_body(_GROUP, *_feature_line("bars.csv", builder="my_builders:Change"), "--json")

    assert result.code == 0, result.out
    data = result.document["data"]
    points = data["cut_points"]
    assert (data["check"], points[0], points[-1], len(points)) == ("feature", 1, 40, 24)
    assert data["stdout"] == "building\n" * 25  # The whole input, then each cut point.
    assert platform.calls == []


def test_a_child_past_its_limit_is_stopped(run_body: Run, user_folder: Path) -> None:
    _write(_bars(), user_folder / "bars.csv")

    result = run_body(_GROUP, *_feature_line("bars.csv", "--timeout", "0.25", builder="my_builders:Slow"), "--json")

    assert result.code == 1
    error = result.document["error"]
    assert error["type"] == "CheckNotCompleted" and "0.25 seconds" in error["message"]
    assert error["detail"].keys() == {"stdout", "stderr"}


class _HeldStreams(_InProcessChild):
    """A child past its limit, whose streams a process outside its group still holds open."""

    def communicate(self, timeout: float) -> tuple[bytes, bytes]:
        self.waits.append(timeout)
        output, errors = (b"early", None) if len(self.waits) == 1 else (b"early and late \xff", b"a remark")
        raise subprocess.TimeoutExpired(self.argv, timeout, output=output, stderr=errors)


class _Interrupted(_InProcessChild):
    def communicate(self, timeout: float) -> tuple[bytes, bytes]:
        raise KeyboardInterrupt


@pytest.fixture
def killed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Record each process group that is signalled, and signal none."""
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda group, sent: calls.append((group, sent)))
    return calls


def test_the_limit_kills_the_childs_process_group(
    run_body: Run,
    child: list[_InProcessChild],
    killed: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(subprocess, "Popen", _HeldStreams)

    result = run_body(_GROUP, *_feature_line("bars.csv", "--timeout", "12"), "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["status_code"]) == ("CheckNotCompleted", None)
    assert "12 seconds" in error["message"]
    assert error["detail"] == {"stdout": "early and late \ufffd", "stderr": "a remark"}
    (started,) = child
    assert started.settings == {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "start_new_session": True,
    }
    assert started.waits == [12.0, 5]
    assert killed == [(4321, signal.SIGKILL)]


def test_an_interrupted_check_leaves_no_child_and_no_files(
    child: list[_InProcessChild], killed: list[tuple[int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "Popen", _Interrupted)

    with pytest.raises(KeyboardInterrupt):
        _executed(_agent_conform.CONFORM_FEATURE, _namespace(*_feature_line("bars.csv"), body=_GROUP))

    assert killed == [(4321, signal.SIGKILL)]
    assert not Path(child[0].argv[3]).parent.exists()


@pytest.mark.parametrize("suffix", [".csv", ".parquet", ".CSV"])
@pytest.mark.parametrize("check", ["feature", "label"])
def test_conform_passes_its_body_and_frame_to_the_check(
    run_body: Run,
    child: list[_InProcessChild],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    check: str,
    suffix: str,
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def record(*args: Any, **settings: Any) -> list[int]:
        calls.append((args, settings))
        return [0, 3]

    name = "check_builder_conformance" if check == "feature" else "check_label_builder_conformance"
    monkeypatch.setattr(_agent_conform_child, name, record)
    path = tmp_path / f"bars{suffix}"
    bars = _bars(spread=[2.0] * 40)
    data = str(path)
    bars.to_csv(path, index=False) if suffix.lower() == ".csv" else bars.to_parquet(path)

    line = _feature_line(data) if check == "feature" else _label_line(data)
    result = run_body(_GROUP if check == "feature" else _LABEL, *line, "--json")

    assert result.code == 0, result.out
    ((args, settings),) = calls
    if check == "feature":
        _, frame, key, body = args
        assert (key, body, settings["tolerance"]) == ("t_x", _GROUP, 1e-9)
    else:
        frame, spec, rows = args
        assert (spec.model_dump(), rows) == (_LABEL, 5)
        assert result.document["data"]["checked_positions"] == [0, 3]
    assert (frame.index.name, str(frame.index.tz), len(frame)) == ("timestamp", "UTC", 40)
    assert list(frame.columns) == ["open", "high", "low", "close", "volume", "spread"]
    # The request and result files are gone.
    assert not Path(child[0].argv[3]).parent.exists()


@pytest.mark.parametrize(("options", "limit"), [((), 300), (("--timeout", "120"), 120.0)])
def test_conform_time_limit_is_300_seconds_unless_given(
    run_body: Run, child: list[_InProcessChild], tmp_path: Path, options: tuple[str, ...], limit: float
) -> None:
    data = _write(_bars(), tmp_path / "bars.csv")

    assert run_body(_LABEL, *_label_line(data, *options)).code == 0

    assert [started.waits for started in child] == [[limit]]


@pytest.mark.usefixtures("child", "final_sdk_version")
def test_a_passing_feature_check_returns_the_points_it_checked(
    run_body: Run, platform: _Platform, tmp_path: Path
) -> None:
    data = _write(_bars(), tmp_path / "bars.csv")

    given = run_body(_GROUP, *_feature_line(data, "--cut-points", "9,3,3"), "--json")
    default = run_body(_GROUP, *_feature_line(data), "--json")

    assert (given.code, default.code) == (0, 0), given.out + default.out
    assert given.document["command"] == "conform feature"
    assert given.document["data"] == {
        "check": "feature",
        "cut_points": [3, 9],
        "stdout": "building\n" * 3,
        "stderr": "a remark\n" * 3,
    }
    assert len(default.document["data"]["cut_points"]) == 24
    assert platform.calls == []


@pytest.mark.usefixtures("child", "final_sdk_version")
def test_a_passing_label_check_returns_its_positions(run_body: Run, platform: _Platform, tmp_path: Path) -> None:
    # The provenance columns are the SDK's to drop.
    data = _write(_bars(provider=["mt5"] * 40, data_type=["ohlcv"] * 40), tmp_path / "bars.parquet")

    result = run_body(_LABEL, *_label_line(data, "--check-rows", "3"), "--json")

    assert result.code == 0, result.out
    assert result.document["data"] == {"check": "label", "checked_positions": [0, 19, 38], "stdout": "", "stderr": ""}
    assert platform.calls == []


@pytest.mark.parametrize(
    ("body", "bars", "options", "error_type", "message"),
    [
        (None, _bars(), {"builder": "_AheadOfTime"}, "FeatureConformanceError", "features ['f'] at 2024-01-01"),
        (_LABEL, _bars(_HOURS[:1]), {}, "LabelBuildError", "hold no sample row"),
        (_LABEL, _bars([*_HOURS[:4], _HOURS[3]]), {}, "LabelBuildError", "repeats timestamp 2024-01-01 03:00:00"),
        (_LABEL, _bars([*_HOURS[:4], _HOURS[1]]), {}, "LabelBuildError", "timestamp"),
        (_LABEL, _bars([*_HOURS[:4], None]), {}, "LabelBuildError", "holds NaT at row 4"),
        (_own_label("_AheadLabel"), _bars(), {}, "LabelConformanceError", "label column 'label' at 2024-01-01"),
    ],
    ids=["look-ahead feature", "no sample", "repeated time", "decreasing time", "missing time", "look-ahead label"],
)
@pytest.mark.usefixtures("child", "final_sdk_version")
def test_conform_failures_return_the_sdk_error_type_and_message(
    run_body: Run,
    platform: _Platform,
    tmp_path: Path,
    body: dict[str, object] | None,
    bars: pd.DataFrame,
    options: dict[str, str],
    error_type: str,
    message: str,
) -> None:
    data = _write(bars, tmp_path / "bars.csv")
    line = _label_line(data) if body is not None else _feature_line(data, **options)

    result = run_body(body or _GROUP, *line, "--json")

    assert result.code == 1, result.out
    error = result.document["error"]
    assert (error["type"], error["status_code"]) == (error_type, None)
    assert message in error["message"]
    # The SDK's message, unchanged: the check itself raises it on the same input.
    frame = _agent_conform_child.read_input(data, "label" if body is not None else "feature")
    with pytest.raises(ValueError) as raised, contextlib.redirect_stdout(io.StringIO()):
        if body is None:
            builder = _agent_conform_child.load_feature_builder(f"{__name__}:_AheadOfTime")
            check_builder_conformance(builder, frame, "t_x", _GROUP)
        else:
            spec = LabelSpec.model_validate(body)
            check_label_builder_conformance(frame, spec, 5)
    assert (type(raised.value).__name__, str(raised.value)) == (error_type, error["message"])
    assert error["detail"].keys() == {"stdout", "stderr"}
    assert ("building" in error["detail"]["stdout"]) == (body is None)
    assert platform.calls == []


_NO_VOLUME = _bars().drop(columns="volume")


@pytest.mark.parametrize(
    ("bars", "builder", "options", "message"),
    [
        (_bars(), "_Broken", (), "RuntimeError: odd bar"),
        (_bars(), "_Change", ("--cut-points=0,5",), "cut point 0 is outside 1..40"),
        (_bars(), "_Change", ("--cut-points=-1",), "cut point -1 is outside 1..40"),
        (_bars(), "_Change", ("--cut-points", "41"), "cut point 41 is outside 1..40"),
        (None, "_Change", (), "bars.csv could not be read: FileNotFoundError"),
        (_bars().rename(columns={"timestamp": "time"}), "_Change", (), "has no timestamp column"),
        (_bars(["noon", *_HOURS[1:]]), "_Change", (), "could not be read"),
        (_bars(list(range(1704067200, 1704067240))), "_Change", (), "holds numbers, not times"),
        (_NO_VOLUME, "_Change", (), "has no column volume"),
        (_bars([]), "_Change", (), "holds no row"),
        (_bars([*_HOURS[:4], _HOURS[3]]), "_Change", (), "repeats the time 2024-01-01 03:00:00"),
        (_bars([*_HOURS[:4], _HOURS[1][:-1] + "1"]), "_Change", (), "do not increase"),
        (_bars([*_HOURS[:4], None]), "_Change", (), "has no time"),
        (_bars(), "no_such_module:Name", (), "no_such_module:Name could not be imported: ModuleNotFoundError"),
        (_bars(), "_Missing", (), "does not name a BaseFeatureBuilder subclass"),
        (_bars(), "_AheadLabel", (), "does not name a BaseFeatureBuilder subclass"),
        (_bars(), "_NeedsArguments", (), "could not be created with no arguments: TypeError"),
        (_bars(), "_Ending", (), "ended without a result (exit code 7)"),
    ],
    ids=[
        *("builder's own error", "cut point 0", "negative cut point", "cut point past the end", "no file"),
        *("no timestamp", "not a time", "numbers for times", "no volume", "no row", "repeated time"),
        *("decreasing time", "missing time", "no module", "no class", "not a feature builder", "arguments", "exit"),
    ],
)
@pytest.mark.usefixtures("child", "final_sdk_version")
def test_other_check_errors_are_check_not_completed(
    run_body: Run,
    platform: _Platform,
    tmp_path: Path,
    bars: pd.DataFrame | None,
    builder: str,
    options: tuple[str, ...],
    message: str,
) -> None:
    path = tmp_path / "bars.csv"
    data = str(path) if bars is None else _write(bars, path)

    result = run_body(_GROUP, *_feature_line(data, *options, builder=builder), "--json")

    assert result.code == 1, result.out
    error = result.document["error"]
    assert (error["type"], error["status_code"]) == ("CheckNotCompleted", None)
    assert message in error["message"]
    assert error["detail"].keys() == {"stdout", "stderr"}
    assert platform.calls == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({**_LABEL, "builder": "no_such_module:Name"}, "does not import"),
        ({**_LABEL, "builder": f"{__name__}:_Change"}, "does not name a BaseLabelBuilder subclass"),
        ({"name": "x"}, "ValidationError"),
    ],
    ids=["no module", "not a label builder", "not a label spec"],
)
@pytest.mark.usefixtures("child")
def test_a_label_builder_that_cannot_be_used_is_check_not_completed(
    run_body: Run, tmp_path: Path, body: dict[str, object], message: str
) -> None:
    data = _write(_bars(), tmp_path / "bars.csv")

    result = run_body(body, *_label_line(data), "--json")

    assert (result.code, result.document["error"]["type"]) == (1, "CheckNotCompleted")
    assert message in result.document["error"]["message"]


_FEATURE_NAMESPACE = {
    "builder": "pkg.mod:Name",
    "group_key": "t_x",
    "data": "bars.csv",
    "cut_points": None,
    "tolerance": 1e-9,
    "timeout": 300,
}


@pytest.mark.parametrize(
    ("check", "option", "text", "values"),
    [
        *(("feature", "timeout", text, (value,)) for text, value in (("0", 0), ("3601", 3601), ("nan", float("nan")))),
        ("label", "check_rows", "1", (1, True, 2.0, None)),
        ("label", "check_rows", "abc", ("abc",)),
        ("feature", "cut_points", "1,x", ("1,x", [1, "x"], [1.5], [True])),
        ("feature", "cut_points", ",", ([], 3)),
        ("feature", "tolerance", "-1", (-1, True)),
        ("feature", "tolerance", "nan", (float("nan"), float("inf"), None)),
        ("feature", "data", "bars.txt", ("bars.txt", None, "")),
        ("feature", "builder", "module.Class", ("module.Class", "a:b:c", "../x:Name", None)),
        ("feature", "group_key", "", ("", None)),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
@pytest.mark.usefixtures("final_sdk_version")
def test_conform_options_are_usage_errors(
    run: Run,
    platform: _Platform,
    monkeypatch: pytest.MonkeyPatch,
    check: str,
    option: str,
    text: str,
    values: tuple[object, ...],
) -> None:
    _type_body(monkeypatch, {})
    line = list(_feature_line("bars.csv") if check == "feature" else _label_line("bars.csv"))
    name = f"--{option.replace('_', '-')}"

    message = _refused_as_usage(run, platform, *line, f"{name}={text}")

    assert f"cadlag conform {check}: error: argument {name}: " in message
    command = _agent_conform.CONFORM_FEATURE if check == "feature" else _agent_conform.CONFORM_LABEL
    for value in values:
        given = {**_FEATURE_NAMESPACE, "check_rows": 5, option: value}
        with pytest.raises(UsageError):
            _executed(command, argparse.Namespace(body={}, **given))
    assert platform.calls == []


@pytest.mark.parametrize("line", [_feature_line("bars.csv"), _label_line("bars.csv")], ids=["feature", "label"])
def test_conform_takes_no_read_timeout(run: Run, platform: _Platform, line: tuple[str, ...]) -> None:
    assert "unrecognized arguments: --read-timeout 5" in _refused_as_usage(run, platform, *line, "--read-timeout", "5")
    assert "--read-timeout" not in run(*line[:2], "--help").out


def test_conform_takes_the_import_path_form_of_a_label_spec() -> None:
    assert _agent_conform._IMPORT_PATH == _PATH_RE


@pytest.mark.parametrize(
    ("bars", "suffix", "first"),
    [
        (_bars(), ".csv", "2024-01-01T00:00:00+00:00"),
        (_bars([f"{hour}+10:00" for hour in _HOURS]), ".csv", "2023-12-31T14:00:00+00:00"),
        (_bars(pd.to_datetime(_HOURS, utc=True)), ".parquet", "2024-01-01T00:00:00+00:00"),
        (_bars(pd.to_datetime(_HOURS)), ".parquet", "2024-01-01T00:00:00+00:00"),
        (
            _bars(pd.to_datetime(_HOURS).tz_localize("Etc/GMT-10")).set_index("timestamp"),
            ".parquet",
            "2023-12-31T14:00:00+00:00",
        ),
        (
            _bars(pd.to_datetime(_HOURS)).set_index("timestamp").rename_axis("time"),
            ".parquet",
            "2024-01-01T00:00:00+00:00",
        ),
    ],
    ids=[
        "CSV",
        "CSV with an offset",
        "Parquet UTC",
        "Parquet",
        "Parquet index with an offset",
        "Parquet index, other name",
    ],
)
@pytest.mark.parametrize("check", ["feature", "label"])
def test_conform_reads_the_timestamp_column_as_utc(
    tmp_path: Path, bars: pd.DataFrame, suffix: str, first: str, check: str
) -> None:
    frame = _agent_conform_child.read_input(_write(bars, tmp_path / f"bars{suffix}"), check)

    assert isinstance(frame.index, pd.DatetimeIndex)
    assert (frame.index.name, str(frame.index.tz), frame.index[0].isoformat()) == ("timestamp", "UTC", first)
    assert list(frame.columns) == ["open", "high", "low", "close", "volume"]


@pytest.mark.usefixtures("final_sdk_version")
def test_conform_on_a_host_without_process_groups_runs_no_child(
    run_body: Run, platform: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "killpg")

    result = run_body(_LABEL, *_label_line("bars.csv"), "--json")

    assert result.code == 1
    error = result.document["error"]
    assert (error["type"], error["detail"]) == ("CheckNotCompleted", {"stdout": "", "stderr": ""})
    assert "Linux and macOS" in error["message"]
    assert platform.calls == []


# ── cadlag live confirm-params ──────────────────────────────────────────────

_AUDIT = "/api/v1/audit"
_VERSION = f"/api/v1/strategies/{_OTHER_ID}"
_PAUSE = ("POST", f"{_SESSION}/pause")
_RESUME = ("POST", f"{_SESSION}/resume")
_PERSON_READS = [("GET", _HEALTH), ("GET", _SESSION), ("GET", _AUDIT), ("GET", _VERSION)]
_CONFIRM = ("live", "confirm-params", "--session", _ID, "--revision", "5")
_QUESTION = "Type the revision number"
_SESSION_VALUES = {"fast": 5, "slow": 20, "gone": True, "mode": {"b": 1, "a": 2}}
_REVISION_VALUES = {"fast": 8, "slow": 20, "new": [1.5, None], "mode": {"a": 2, "b": 1}}
_ENVELOPE = {"error": "ConflictError", "detail": "the broker holds another account", "status_code": 409}


def _live(status: str, **values: object) -> dict[str, Any]:
    return _record(
        LiveSessionResponse, **{"mode": "live", "status": status, "strategy_version_id": _OTHER_ID, **values}
    )


def _adoption(**values: object) -> dict[str, Any]:
    record = {"params_revision": 3, "parameters": _SESSION_VALUES, "validated_bindings_id": _THIRD_ID}
    event = {"entity_type": "live_session", "entity_id": _ID, "action": "deployment_parameter_adoption"}
    return _sample(AuditEventResponse, **{**event, "new_value": record, **values})


def _in_turn(*replies: object) -> Callable[[httpx.Request], object]:
    left = list(replies)
    return lambda _request: left.pop(0)


@pytest.fixture
def live_session(platform: _Platform, final_sdk_version: None) -> _Platform:
    """Serve a RUNNING live session on revision 3, and its version on revision 5."""
    platform.replies["GET", _SESSION] = _live("RUNNING")
    platform.replies["GET", _AUDIT] = [_adoption()]
    platform.replies["GET", _VERSION] = _record(
        StrategyVersionResponse, id=_OTHER_ID, params_revision=5, selected_params=_REVISION_VALUES
    )
    platform.replies[_PAUSE] = _live("PAUSED")
    platform.replies[_RESUME] = _live("RUNNING", params_revision=5)
    return platform


@pytest.fixture
def person(run: Run, monkeypatch: pytest.MonkeyPatch) -> Run:
    """Run ``cadlag`` on a terminal, with a person who types the first argument."""

    def call(typed: str, *argv: str) -> _Result:
        _type_body(monkeypatch, typed, _Terminal)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        return run(*argv)

    return call


def test_a_running_session_is_paused_then_resumed_on_the_revision(person: Run, live_session: _Platform) -> None:
    result = person(" 5 \n", *_CONFIRM)

    assert result.code == 0, result.out + result.err
    assert live_session.calls == [*_PERSON_READS, _PAUSE, _RESUME]
    assert live_session.requests[4].content == b""
    assert _sent(live_session.requests[5]) == {"params_revision": 5}
    before, _, after = result.out.partition(_QUESTION)
    assert "paused" not in before
    assert after.index("The session is paused.") < after.index("The session is RUNNING on parameter revision 5.")


def test_a_paused_session_is_resumed_without_a_pause(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _SESSION] = _live("PAUSED", id=_ID.upper())

    result = person("5\n", *_CONFIRM)

    assert result.code == 0, result.out
    assert live_session.calls == [*_PERSON_READS, _RESUME]
    assert "The session is paused." not in result.out


@pytest.mark.parametrize(
    ("typed", "stdin", "stdout"), [("5\n", False, True), ("5\n", True, False)], ids=["input", "output"]
)
def test_confirm_params_needs_a_terminal_for_input_and_output(
    run: Run, live_session: _Platform, monkeypatch: pytest.MonkeyPatch, typed: str, stdin: bool, stdout: bool
) -> None:
    _type_body(monkeypatch, typed, _Terminal if stdin else io.TextIOWrapper)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout)

    result = run(*_CONFIRM)

    assert (result.code, result.out, live_session.calls) == (1, "", [])
    assert result.err.startswith("error: ") and "terminal" in result.err


def test_confirm_params_with_a_closed_standard_input_is_refused(
    run: Run, live_session: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdin", None)

    assert (run(*_CONFIRM).code, live_session.calls) == (1, [])


@pytest.mark.parametrize(
    ("path", "answer", "reads", "reason"),
    [
        (_SESSION, _live("RUNNING", mode="paper"), 2, "is not a live session"),
        *(
            (_SESSION, _live(status), 2, f"is {status}, and only a RUNNING or PAUSED")
            for status in ("STARTING", "STOPPING", "STOPPED", "ERROR", "SUSPENDED")
        ),
        (_SESSION, _live("RUNNING", id=_THIRD_ID), 2, _NOT_ASKED_FOR),
        (_AUDIT, [], 3, "has no recorded parameter values"),
        (_AUDIT, [_adoption(new_value={"params_revision": 3})], 3, "has no recorded parameter values"),
        (_AUDIT, [_adoption(new_value=None)], 3, "has no recorded parameter values"),
        (_AUDIT, {}, 3, "could not be read"),
        (_AUDIT, [_adoption(entity_id=_THIRD_ID)], 3, _NOT_ASKED_FOR),
        (_AUDIT, [_adoption(action="deployment_start")], 3, _NOT_ASKED_FOR),
        (_VERSION, _record(StrategyVersionResponse, id=_OTHER_ID, params_revision=6), 4, "which is 6"),
        (_VERSION, _record(StrategyVersionResponse, id=_THIRD_ID, params_revision=5), 4, _NOT_ASKED_FOR),
    ],
    ids=[
        *("paper", "STARTING", "STOPPING", "STOPPED", "ERROR", "unknown status", "another session", "no event"),
        *("event without values", "event without a record", "no event list", "another session's event"),
        *("another event", "not the current revision", "another version"),
    ],
)
def test_confirm_params_refuses_before_the_question(
    person: Run, live_session: _Platform, path: str, answer: object, reads: int, reason: str
) -> None:
    live_session.replies["GET", path] = answer

    result = person("5\n", *_CONFIRM)

    assert result.code == 1
    assert result.out.startswith("error: ") and reason in result.out
    assert _QUESTION not in result.out
    assert live_session.calls == _PERSON_READS[:reads]


def test_a_session_that_names_no_version_is_refused(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _SESSION] = _live("RUNNING", strategy_version_id="../live/sessions")

    result = person("5\n", *_CONFIRM)

    assert result.code == 1 and "names no valid strategy version" in result.out
    assert live_session.calls == _PERSON_READS[:3]


@pytest.mark.parametrize(
    ("answer", "code", "headline"),
    [
        (httpx.Response(500, json=_ENVELOPE), 1, "error: CadlagError (HTTP 500)"),
        (httpx.ConnectError, 3, "error: ConnectionError"),
    ],
)
def test_confirm_params_ends_on_a_failed_read(
    person: Run, live_session: _Platform, answer: object, code: int, headline: str
) -> None:
    live_session.replies["GET", _AUDIT] = answer

    result = person("5\n", *_CONFIRM)

    assert result.code == code
    assert result.out.startswith(headline) and _QUESTION not in result.out
    assert "POST" not in {method for method, _ in live_session.calls}


def test_confirm_params_shows_the_recorded_and_the_revision_values_key_by_key(
    person: Run, live_session: _Platform
) -> None:
    result = person("no\n", *_CONFIRM)

    shown = result.out.partition(_QUESTION)[0].splitlines()
    assert f"Live session {_ID} is RUNNING on parameter revision 3." in shown
    assert [line.strip() for line in shown if line.startswith("  ")] == [
        '"fast": 5 -> 8  (CHANGES)',
        '"gone": true -> (none)  (CHANGES)',
        '"mode": {"a": 2, "b": 1} -> {"a": 2, "b": 1}  (same)',
        '"new": (none) -> [1.5, null]  (CHANGES)',
        '"slow": 20 -> 20  (same)',
    ]
    assert dict(live_session.requests[2].url.params) == {
        "entity_type": "live_session",
        "entity_id": _ID,
        "action": "deployment_parameter_adoption",
        "limit": "1",
    }


def test_shown_values_cannot_hide_or_move_text_on_the_terminal(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _VERSION] = _record(
        StrategyVersionResponse,
        id=_OTHER_ID,
        params_revision=5,
        selected_params={"fast\n  x": "\x1b[2J\u202e\x9b", "on": True, "one": 1},
    )
    live_session.replies["GET", _AUDIT] = [_adoption(new_value={"parameters": {"on": 1, "one": 1}})]

    result = person("\n", *_CONFIRM)

    assert not {"\x1b", "\u202e", "\x9b"} & set(result.out)
    lines = [line.strip() for line in result.out.splitlines() if line.startswith("  ")]
    assert lines == [
        '"fast\\n  x": (none) -> "\\u001b[2J\\u202e\\u009b"  (CHANGES)',
        '"on": 1 -> true  (CHANGES)',
        '"one": 1 -> 1  (same)',
    ]


def test_a_revision_with_no_values_is_shown(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _VERSION] = _record(StrategyVersionResponse, id=_OTHER_ID, params_revision=5)
    live_session.replies["GET", _AUDIT] = [_adoption(new_value={"params_revision": 4, "parameters": {}})]

    result = person("5\n", *_CONFIRM)

    assert result.code == 0 and "(neither holds any value)" in result.out


@pytest.mark.parametrize("typed", ["6\n", "\n", "", "05\n", "5 5\n", "yes\n"])
def test_a_mistyped_revision_changes_nothing(person: Run, live_session: _Platform, typed: str) -> None:
    result = person(typed, *_CONFIRM)

    assert result.code == 1
    assert result.out.endswith("Nothing changed.\n")
    assert live_session.calls == _PERSON_READS


def test_an_interrupted_question_changes_nothing(
    run: Run, live_session: _Platform, monkeypatch: pytest.MonkeyPatch
) -> None:
    def leave() -> str:
        raise KeyboardInterrupt

    _type_body(monkeypatch, "5\n", _Terminal)
    monkeypatch.setattr(sys.stdin, "readline", leave)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    result = run(*_CONFIRM)

    assert (result.code, live_session.calls) == (1, _PERSON_READS)
    assert "Nothing changed." in result.out


def _interrupt(_request: httpx.Request) -> object:
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("answer", "code", "headline"),
    [
        (httpx.ReadTimeout, 3, "error: TimeoutError: "),
        (httpx.Response(500, json=_ENVELOPE), 1, "error: CadlagError (HTTP 500): "),
        (_live("PAUSED", id=_THIRD_ID), 1, "error: CadlagError: "),
        (_live("RUNNING"), 1, "error: CadlagError: "),
        (httpx.Response(200, text="<html>"), 1, "error: CadlagError: "),
        (_interrupt, 1, "Interrupted: the pause may have reached the platform."),
    ],
    ids=["lost answer", "500", "another session", "not paused", "unreadable", "interrupt"],
)
@pytest.mark.parametrize(
    ("after", "state"),
    [
        (_live("RUNNING"), "The session is RUNNING."),
        (_live("PAUSED"), "The session is PAUSED."),
        (httpx.Response(500, json=_ENVELOPE), "The session's state is unknown"),
        (_live("PAUSED", id=_THIRD_ID), "The session's state is unknown"),
        (_live("PAUSED", mode="paper"), "The session's state is unknown"),
        (_live("PAUSED\x1b[2J\n"), "The session is PAUSED\\u001b[2J"),
        (httpx.Response(200, content=json.dumps(_live("PAUSED\ud800"))), "The session is PAUSED\\ud800."),
    ],
    ids=[
        *("RUNNING", "PAUSED", "unknown", "another session read", "paper session read", "control characters"),
        "lone surrogate",
    ],
)
def test_a_failed_pause_never_resumes(
    person: Run, live_session: _Platform, answer: object, code: int, headline: str, after: object, state: str
) -> None:
    live_session.replies["GET", _SESSION] = _in_turn(_live("RUNNING"), after)
    live_session.replies[_PAUSE] = answer

    result = person("5\n", *_CONFIRM)

    assert result.code == code
    assert live_session.calls == [*_PERSON_READS, _PAUSE, ("GET", _SESSION)]
    told = result.out.partition("to cancel: ")[2]
    assert headline in told
    assert told.index(headline) < told.index(state)
    assert told.endswith("It was not resumed.\n")
    assert "The session is paused." not in told


@pytest.mark.parametrize(
    ("answer", "after", "code", "told"),
    [
        (
            httpx.Response(409, json=_ENVELOPE),
            _live("PAUSED"),
            1,
            ("error: ConflictError (HTTP 409): the broker holds another account", '"status_code": 409', "is PAUSED."),
        ),
        (
            httpx.Response(500, json={"detail": "after the start"}),
            _live("RUNNING"),
            1,
            ("error: CadlagError (HTTP 500)", "after the start", "is RUNNING."),
        ),
        (
            httpx.Response(409, json={"detail": "only a paused session can be resumed"}),
            _live("RUNNING"),
            1,
            ("error: ConflictError (HTTP 409): only a paused session can be resumed", "is RUNNING."),
        ),
        (httpx.ReadTimeout, _live("RUNNING"), 3, ("error: TimeoutError: ", "is RUNNING.")),
        (
            httpx.Response(500, text="proxy: upstream reset by peer"),
            httpx.ConnectError,
            1,
            ("error: CadlagError (HTTP 500)", '"proxy: upstream reset by peer"', "state is unknown"),
        ),
        (
            _live("RUNNING", params_revision=4, warnings=[_LIVE_VALUE]),
            _live("RUNNING"),
            1,
            ("error: CadlagError: ", "may have been made", "is RUNNING."),
        ),
        (_interrupt, _live("RUNNING"), 1, ("Interrupted: the resume may have reached the platform.", "is RUNNING.")),
    ],
    ids=[
        *("refused", "500 after the start", "already running", "lost answer", "plain text", "another revision"),
        "interrupt",
    ],
)
def test_a_failed_resume_reports_the_status_read_after_it(
    person: Run, live_session: _Platform, answer: object, after: object, code: int, told: tuple[str, ...]
) -> None:
    live_session.replies["GET", _SESSION] = lambda _request: (
        _live("RUNNING") if _RESUME not in live_session.calls else after
    )
    if after is httpx.ConnectError:
        live_session.replies["GET", _SESSION] = _in_turn(_live("RUNNING"), *[httpx.ConnectError("gone")] * 4)
    live_session.replies[_RESUME] = answer

    result = person("5\n", *_CONFIRM)

    assert result.code == code
    text = result.out.partition("The session is paused.")[2]
    places = [text.index(part) for part in told]
    assert places == sorted(places)
    assert "on parameter revision 5" not in text and _LIVE_VALUE not in text
    # One resume, never repeated, and no second pause.
    writes = [call for call in live_session.calls if call[0] == "POST"]
    assert writes == [_PAUSE, _RESUME]
    assert set(live_session.calls[6:]) == {("GET", _SESSION)}


def test_confirm_params_has_no_json_option_and_no_tool(run: Run, platform: _Platform) -> None:
    result = run(*_CONFIRM, "--json")

    assert (result.code, result.out, platform.calls) == (2, "", [])
    assert "unrecognized arguments: --json" in result.err
    assert all(command.words[0] != "live" for command in _agent_commands.AGENT_COMMANDS)
    assert all(command.tool for command in _agent_commands.AGENT_COMMANDS)
    assert len(_agent_commands.AGENT_COMMANDS) == 20
    text = run("live", "confirm-params", "--help").out
    assert "safeguard" not in text and "agent" not in text.lower()


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        (("--session", "gold", "--revision", "5"), "is not a record ID"),
        (("--session", f"../sessions/{_ID}", "--revision", "5"), "is not a record ID"),
        (("--session", _ID, "--revision", "-1"), "is not a parameter revision"),
        (("--session", _ID), "--revision"),
        (("--revision", "5"), "--session"),
        (("--session", _ID, "--revision", "5", "--url", "http://platform.test/?x="), "holds a query or a fragment"),
        (("--session", _ID, "--revision", "5", "--read-timeout", "0"), "--read-timeout"),
    ],
)
@pytest.mark.usefixtures("live_session")
def test_confirm_params_checks_its_arguments(
    person: Run, platform: _Platform, arguments: tuple[str, ...], reason: str
) -> None:
    result = person("5\n", "live", "confirm-params", *arguments)

    assert (result.code, result.out, platform.calls) == (2, "", [])
    assert "cadlag live confirm-params: error: " in result.err and reason in result.err


def test_confirm_params_prints_the_warnings_after_the_outcome(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _HEALTH] = {"status": "healthy", "version": "1.3.0"}
    live_session.replies[_RESUME] = _live("RUNNING", params_revision=5, warnings=["moved to another validated run"])

    result = person("5\n", *_CONFIRM, "--read-timeout", "60")

    assert result.code == 0
    lines = result.out.splitlines()
    assert lines[-3] == "The session is RUNNING on parameter revision 5."
    assert lines[-2].startswith("warning: ServerVersionWarning: Cadlag server 1.3.0")
    assert lines[-1] == "warning: UserWarning: moved to another validated run"
    assert live_session.read_timeouts == [60.0] * 6


def test_a_log_line_of_a_platform_call_stays_out_of_the_display(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _AUDIT] = _in_turn(httpx.ReadTimeout("slow"), [_adoption()])

    result = person("no\n", *_CONFIRM)

    assert "request_timeout" in result.err and "request_timeout" not in result.out


# ── what a terminal shows of the platform's text ────────────────────────────

# It clears the screen, turns the writing direction, and writes a line that looks like the command's own.
_FORGED = "odd\x1b[2J\x9b1A\x7f\u202e\u2028\nThe session is PAUSED."
_SAFE = "odd\\u001b[2J\\u009b1A\\u007f\\u202e\\u2028\n  The session is PAUSED."


def _assert_safe(text: str) -> None:
    assert [character for character in text if character != "\n" and not character.isprintable()] == []
    assert "The session is PAUSED." not in text.splitlines()


@pytest.mark.parametrize("line", ["get strategy", "strategy status", "live confirm-params"])
def test_an_error_of_the_platform_cannot_act_on_the_terminal(person: Run, live_session: _Platform, line: str) -> None:
    body = {"detail": _FORGED, "nested": {"key\x9b": "\u202e"}}
    live_session.replies["GET", _STRATEGY] = live_session.replies["GET", _SESSION] = httpx.Response(409, json=body)
    rest = {"get strategy": (_ID,), "strategy status": (_ID, "VALIDATED"), "live confirm-params": _CONFIRM[2:]}[line]

    result = person("5\n", *line.split(), *rest)

    assert result.code == 1
    _assert_safe(result.out)
    headline = f"error: ConflictError (HTTP 409): {_SAFE}\n"
    assert result.out.startswith(headline)
    assert json.loads(result.out.removeprefix(headline)) == body


def test_a_warning_of_the_platform_cannot_act_on_the_terminal(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", f"/api/v1/pipeline/runs/{_ID}"] = _record(PipelineRunResponse, warnings=[_FORGED])
    live_session.replies[_RESUME] = _live("RUNNING", params_revision=5, warnings=[_FORGED])

    shown = person("", "get", "pipeline-run", _ID)
    live_session.replies["GET", _SESSION] = _live("PAUSED")
    resumed = person("5\n", *_CONFIRM)

    assert (shown.code, resumed.code) == (0, 0)
    for text in (shown.out, resumed.out):
        _assert_safe(text)
        assert text.endswith(f"warning: UserWarning: {_SAFE}\n")


def test_data_shown_as_text_cannot_act_on_the_terminal(run: Run, platform: _Platform) -> None:
    record = _record(StrategyVersionResponse, symbol=_FORGED, strategy_name="or métal 金")
    platform.replies["GET", _STRATEGY] = record

    result = run("get", "strategy", _ID)

    _assert_safe(result.out)
    assert "or métal 金" in result.out
    assert json.loads(result.out) == _as_data(StrategyVersionResponse, record)


@pytest.mark.parametrize(
    ("status", "shown"),
    [("RUNNING\x1b[2J", "RUNNING\\u001b[2J"), ("RUNNING\ud800", "RUNNING\\ud800")],
    ids=["control characters", "lone surrogate"],
)
def test_a_resumed_sessions_status_is_shown_safely(
    person: Run, live_session: _Platform, status: str, shown: str
) -> None:
    answer = json.dumps(_live(status, params_revision=5))
    live_session.replies[_RESUME] = httpx.Response(200, content=answer)

    result = person("5\n", *_CONFIRM)

    assert result.code == 0, result.out + result.err
    _assert_safe(result.out.replace("The session is paused.", ""))
    assert result.out.endswith(f"The session is {shown} on parameter revision 5.\n")


def test_a_refused_status_is_shown_safely(person: Run, live_session: _Platform) -> None:
    live_session.replies["GET", _SESSION] = _live(_FORGED)

    result = person("5\n", *_CONFIRM)

    assert result.code == 1
    _assert_safe(result.out)
    assert _SAFE in result.out
