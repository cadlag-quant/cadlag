# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the MCP server's tools: their inputs, texts, argument errors and results."""





from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.metadata
import json
import os
import re
import socket
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from types import SimpleNamespace
from typing import Any, Literal

import anyio
import httpx
import pytest

import cadlag_sdk
from cadlag_sdk import _agent_conform, _agent_tools, cli
from cadlag_sdk._agent_commands import AGENT_COMMANDS
from cadlag_sdk._agent_frame import AgentCommand, make_client
from cadlag_sdk._agent_reads import GET_KINDS
from cadlag_sdk._agent_tools import (
    COMMAND_LINE_ONLY,
    INSTRUCTIONS,
    TOOL_DESCRIPTIONS,
    call_tool,
    input_schema,
    tool_arguments,
    tool_namespace,
)
from cadlag_sdk.client import CadlagClient, _transport

pytest.importorskip("mcp")

# The server module and the library are there only with the extra.
from mcp import types
from mcp.client.client import Client
from mcp.shared.exceptions import MCPError
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.message import SessionMessage

from cadlag_sdk import _agent_mcp

_POPEN = subprocess.Popen  # The platform fixture replaces it.

_ID = "0190a000-0000-7000-8000-000000000001"
_OTHER_ID = "0190a000-0000-7000-8000-000000000002"
_HEALTH = "/api/v1/health"
_RUNS = "/api/v1/pipeline/runs"
_TRAINING = "/api/v1/pipeline/training"
_SESSION = f"/api/v1/live/sessions/{_ID}"
_HEALTHY = {"status": "healthy", "version": "1.2.0"}
_RUN = {"id": _ID, "pipeline_type": "training", "status": "PENDING", "created_by": "sdk"}
_LIVE_SESSION = {
    "id": _ID,
    "deployment_id": _OTHER_ID,
    "chain_id": "main",
    "mode": "live",
    "status": "RUNNING",
    "strategy_version_id": _OTHER_ID,
    "metadata": {},
}
_STRATEGY = {
    "id": _ID,
    "strategy_name": "s",
    "version_tag": "1",
    "model_versions": [],
    "status": "REGISTERED",
    "symbol": "EURUSD",
    "timeframes": [60],
    "data_source_requirements": [],
    "adapter_class": "a:B",
    "initial_cash": 1.0,
}


class _Platform:
    """A stub platform: answers by method and path, and keeps every request.

    A reply is a JSON body, a whole ``httpx.Response`` or a function of the request that returns either.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: dict[tuple[str, str], object] = {("GET", _HEALTH): _HEALTHY}

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.get((request.method, request.url.path), httpx.Response(404, json={"detail": "no record"}))
        if callable(reply):
            reply = reply(request)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    @property
    def calls(self) -> list[tuple[str, str]]:
        return [(request.method, request.url.path) for request in self.requests]

    @property
    def read_timeouts(self) -> list[float]:
        return [request.extensions["timeout"]["read"] for request in self.requests]


def _refuse_child(*_argv: object, **_settings: object) -> object:
    pytest.fail("a child process was started")


@pytest.fixture(autouse=True)
def platform(monkeypatch: pytest.MonkeyPatch) -> _Platform:
    """Route every HTTP client to a stub platform, with no retry delay, provider command, child or version check."""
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
def client(platform: _Platform) -> Iterator[CadlagClient]:
    """The one client a server keeps."""
    with make_client(argparse.Namespace(url=None)) as built:
        yield built


def _command(tool: str) -> AgentCommand:
    (command,) = (command for command in AGENT_COMMANDS if command.tool == tool)
    return command


def _error_of(result: tuple[dict[str, object], bool]) -> dict[str, Any]:
    document, is_error = result
    assert (document["ok"], is_error) == (False, True)
    error = document["error"]
    assert isinstance(error, dict)
    return error


def _properties(tool: str) -> dict[str, Any]:
    properties = input_schema(_command(tool))["properties"]
    assert isinstance(properties, dict)
    return properties


# ── the tools and their inputs ──────────────────────────────────────────────

_TOOLS = (
    *("health", "get", "lineage", "register", "ingest", "conform_feature", "conform_label", "train", "validate"),
    *("materialize_predictions", "cancel_run", "backtest", "stage_params", "set_strategy_status"),
    *("paper_deploy", "paper_stop", "paper_add_chain", "paper_remove_chain", "paper_pause", "paper_resume"),
)


def test_each_command_of_the_table_is_one_tool() -> None:
    assert tuple(command.tool for command in AGENT_COMMANDS) == _TOOLS
    assert not {"live confirm-params", "mcp"} & {command.name for command in AGENT_COMMANDS}


def _parser_destinations(command: AgentCommand) -> set[str]:
    """Return what the command line itself reads for a command, from the parser ``cadlag`` builds."""
    parser = cli.build_parser()
    for word in command.words:
        (group,) = (action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
        parser = group.choices[word]
    return {action.dest for action in parser._actions}


@pytest.mark.parametrize("tool", _TOOLS)
def test_tool_inputs_are_the_command_arguments_and_one_body(tool: str) -> None:
    command = _command(tool)
    renamed = {"read_timeout": "read_timeout_seconds", "timeout": "timeout_seconds"}
    own = _parser_destinations(command) - {"help", "url", "json", "file", "wait", "wait_timeout"}
    schema = input_schema(command)

    names = set(_properties(tool))
    assert names - {"body"} == {renamed.get(name, name) for name in own}
    assert ("body" in names) is (command.body is not None)
    assert ("read_timeout_seconds" in names) is (not tool.startswith("conform_"))
    assert (schema["type"], schema["additionalProperties"]) == ("object", False)
    if command.body is not None:
        required = schema["required"]
        assert isinstance(required, list) and "body" in required


_TEXT = {"type": "string"}
_WHOLE = {"type": "integer"}
_NUMBER = {"type": "number"}


@pytest.mark.parametrize(
    ("tool", "name", "required", "expected"),
    [
        ("get", "kind", True, {**_TEXT, "enum": list(GET_KINDS)}),
        ("get", "id", False, _TEXT),
        ("get", "filter", False, {"type": "array", "items": _TEXT}),
        ("get", "read_timeout_seconds", False, _NUMBER),
        ("register", "body", True, {"type": "object"}),
        ("backtest", "mode", True, {**_TEXT, "enum": ["research", "simulation"]}),
        ("backtest", "promotion_grade", False, {"type": "boolean", "default": False}),
        (
            "set_strategy_status",
            "status",
            True,
            {**_TEXT, "enum": ["REGISTERED", "TESTING", "VALIDATED", "PAPER_TRADING", "LIVE", "RETIRED"]},
        ),
        ("set_strategy_status", "reason", False, _TEXT),
        ("paper_resume", "revision", False, _WHOLE),
        ("conform_feature", "group_key", True, _TEXT),
        ("conform_feature", "cut_points", False, {"type": "array", "items": _WHOLE}),
        ("conform_feature", "tolerance", False, {**_NUMBER, "default": 1e-9}),
        ("conform_feature", "timeout_seconds", False, {**_NUMBER, "default": 300}),
        ("conform_label", "check_rows", False, {**_WHOLE, "default": 5}),
    ],
)
def test_tool_input_types_defaults_and_choices(
    tool: str, name: str, required: bool, expected: dict[str, object]
) -> None:
    given = dict(_properties(tool)[name])

    assert given.pop("description")
    assert given == expected
    names = input_schema(_command(tool))["required"]
    assert isinstance(names, list) and (name in names) is required


def test_an_argument_without_a_json_type_fails_the_tool() -> None:
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--brand-new")

    command = dataclasses.replace(_command("health"), add_arguments=add_arguments)

    with pytest.raises(LookupError, match="brand_new"):
        tool_arguments(command)


# ── the texts ───────────────────────────────────────────────────────────────


def test_each_tool_has_its_own_description() -> None:
    assert tuple(TOOL_DESCRIPTIONS) == _TOOLS
    assert not set(TOOL_DESCRIPTIONS.values()) & {command.description for command in AGENT_COMMANDS}


def test_tool_texts_name_no_command_line_option() -> None:
    texts = [INSTRUCTIONS, *TOOL_DESCRIPTIONS.values()]
    texts += [argument.description for command in AGENT_COMMANDS for argument in tool_arguments(command)]

    # An option, an unfilled argparse default, or an exit code, which a tool does not have.
    assert [text for text in texts if not text or re.search(r"--\w|%\(|exit code", text, re.IGNORECASE)] == []


# ── argument errors ─────────────────────────────────────────────────────────


def _feature_check(**changes: object) -> dict[str, object]:
    return {"builder": "package.module:Builder", "group_key": "g", "data": "bars.csv", "body": {}, **changes}


@pytest.mark.parametrize(
    ("tool", "arguments", "named"),
    [
        ("train", {"body": {}, "wait": True}, "wait"),
        ("health", {"json": True}, "json"),
        ("health", {"url": "http://elsewhere.test"}, "url"),
        ("train", {}, "body"),
        ("train", {"body": None}, "body"),
        ("train", {"body": []}, "body"),
        ("paper_pause", {}, "id"),
        ("paper_pause", {"id": 123}, "id"),
        ("health", {"read_timeout_seconds": "120"}, "read_timeout_seconds"),
        ("health", {"read_timeout_seconds": True}, "read_timeout_seconds"),
        ("health", {"read_timeout_seconds": 0}, "0"),
        ("health", {"read_timeout_seconds": 3601}, "3600"),
        ("get", {"kind": "dataset", "filter": [1]}, "filter"),
        ("get", {"kind": "dataset", "filter": "symbol=EURUSD"}, "filter"),
        ("get", {"kind": "audit"}, "audit"),
        ("backtest", {"mode": "research", "body": {}, "promotion_grade": "false"}, "promotion_grade"),
        ("conform_label", {"data": "frame.csv", "body": {}, "check_rows": 1}, "1"),
        ("conform_label", {"data": "frame.csv", "body": {}, "check_rows": 5.5}, "check_rows"),
        ("conform_feature", _feature_check(timeout_seconds=3601), "3600"),
        ("conform_feature", _feature_check(cut_points=["1"]), "cut_points"),
        ("conform_feature", _feature_check(cut_points=[10, 2.5]), "cut_points"),
        ("paper_resume", {"id": _ID, "revision": 3.5}, "revision"),
        ("paper_resume", {"id": _ID, "revision": float("nan")}, "revision"),
        ("paper_resume", {"id": _ID, "revision": float("inf")}, "revision"),
        ("paper_resume", {"id": _ID, "revision": True}, "revision"),
    ],
)
@pytest.mark.usefixtures("final_sdk_version")
def test_a_wrong_argument_is_a_usage_error_document_and_sends_nothing(
    client: CadlagClient, platform: _Platform, tool: str, arguments: dict[str, object], named: str
) -> None:
    result = call_tool(client, tool, arguments)

    error = _error_of(result)
    assert named in error.pop("message")
    assert error == {"type": "UsageError", "status_code": None, "detail": None}
    assert (result[0]["command"], result[0]["warnings"]) == (_command(tool).name, [])
    assert platform.calls == []


@pytest.mark.parametrize(
    ("value", "named"),
    [
        (3.0, "a whole number"),
        (3, "a whole number"),
        (3.5, "a number with a fraction"),
        (float("nan"), "a number that is not finite"),
        (float("-inf"), "a number that is not finite"),
        (False, "true or false"),
        ([], "a list"),
        ({}, "a JSON object"),
    ],
    ids=repr,
)
def test_a_wrong_type_message_names_what_was_given(
    client: CadlagClient, platform: _Platform, value: object, named: str
) -> None:
    alone = _error_of(call_tool(client, "paper_pause", {"id": value}))
    listed = _error_of(call_tool(client, "get", {"kind": "dataset", "filter": [value]}))

    assert alone["message"] == f"the argument 'id' takes text, not {named}"
    assert listed["message"] == f"the argument 'filter' takes a list of texts, not a list that holds {named}"
    assert platform.calls == []


def test_a_tool_that_does_not_exist_is_a_lookup_error(client: CadlagClient) -> None:
    with pytest.raises(LookupError, match="confirm_params"):
        call_tool(client, "confirm_params", {})


Checked = list[tuple[dict[str, object], float]]


@pytest.fixture
def checked(monkeypatch: pytest.MonkeyPatch) -> Checked:
    """Keep each conformance check's request and time limit instead of running it."""
    seen: Checked = []

    def run_check(request: dict[str, object], limit: float) -> dict[str, object]:
        seen.append((request, limit))
        return {}

    monkeypatch.setattr(_agent_conform, "run_check", run_check)
    return seen


@pytest.mark.parametrize("arguments", [{"id": None}, {"filter": None}], ids=["id", "filter"])
def test_a_null_id_or_filter_reads_the_whole_list(
    client: CadlagClient, platform: _Platform, arguments: dict[str, object]
) -> None:
    platform.replies["GET", _RUNS] = []

    document, is_error = call_tool(client, "get", {"kind": "pipeline-run", **arguments})

    assert (document["data"], is_error) == ([], False)
    (request,) = platform.requests
    assert dict(request.url.params) == {"limit": "100", "offset": "0"}


def test_a_null_reason_sends_the_empty_reason(client: CadlagClient, platform: _Platform) -> None:
    path = f"/api/v1/strategies/{_ID}"
    platform.replies["GET", path] = _STRATEGY
    platform.replies["GET", "/api/v1/live/sessions"] = []
    platform.replies["PATCH", f"{path}/status"] = {**_STRATEGY, "status": "TESTING"}

    _, is_error = call_tool(client, "set_strategy_status", {"id": _ID, "status": "TESTING", "reason": None})

    assert not is_error
    assert json.loads(platform.requests[-1].content) == {"status": "TESTING", "reason": ""}


def test_a_null_number_keeps_the_default(client: CadlagClient, checked: Checked) -> None:
    arguments: dict[str, object] = {"data": "frame.csv", "body": {}, "check_rows": None, "timeout_seconds": None}

    _, is_error = call_tool(client, "conform_label", arguments)

    assert not is_error
    ((request, seconds),) = checked
    assert (request["check_rows"], seconds) == (5, 300)


def test_a_whole_number_may_be_written_with_a_zero_fraction() -> None:
    revision = tool_namespace(_command("paper_resume"), {"id": _ID, "revision": 3.0}).revision
    points = tool_namespace(_command("conform_feature"), _feature_check(cut_points=[10.0, 20])).cut_points

    assert (revision, points) == (3, [10, 20])
    assert [type(value) for value in (revision, *points)] == [int, int, int]


def test_a_tool_leaves_the_command_line_options_at_their_defaults() -> None:
    given = vars(tool_namespace(_command("train"), {"body": {"a": 1}}))

    assert given == {
        "url": None,
        "json": False,
        "file": None,
        "wait": False,
        "wait_timeout": None,
        "read_timeout": None,
        "body": {"a": 1},
    }
    assert given.keys() - {"read_timeout", "body"} == COMMAND_LINE_ONLY - {"help"}


@pytest.mark.usefixtures("final_sdk_version")
def test_a_usage_error_leaves_the_version_check_to_the_next_call(client: CadlagClient, platform: _Platform) -> None:
    platform.replies["GET", _HEALTH] = {"status": "healthy", "version": "1.3.0"}
    platform.replies["GET", _RUNS] = []

    refused, _ = call_tool(client, "get", {"kind": "audit"})
    read, _ = call_tool(client, "get", {"kind": "pipeline-run"})

    assert refused["warnings"] == []
    raised = read["warnings"]
    assert isinstance(raised, list)
    assert [warning["type"] for warning in raised] == ["ServerVersionWarning"]


# ── results ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("tool", "arguments", "line", "reads"),
    [
        ("health", {}, ["health"], [("GET", _HEALTH)]),
        ("paper_pause", {"id": _ID}, ["session", "pause", _ID], [("GET", _SESSION)]),
    ],
)
def test_a_tool_document_is_the_command_document(
    client: CadlagClient,
    platform: _Platform,
    capsys: pytest.CaptureFixture[str],
    tool: str,
    arguments: Mapping[str, object],
    line: list[str],
    reads: list[tuple[str, str]],
) -> None:
    platform.replies["GET", _SESSION] = _LIVE_SESSION

    document, is_error = call_tool(client, tool, arguments)
    with pytest.raises(SystemExit) as stopped:
        cli.main([*line, "--json"])

    assert document == json.loads(capsys.readouterr().out)
    assert is_error is bool(stopped.value.code) is (tool == "paper_pause")
    assert platform.calls == reads * 2
    if is_error:
        assert _error_of((document, is_error))["type"] == "CommandRefused"


@pytest.mark.usefixtures("final_sdk_version")
def test_read_timeout_seconds_applies_to_that_call_only(client: CadlagClient, platform: _Platform) -> None:
    platform.replies["GET", _RUNS] = []

    call_tool(client, "get", {"kind": "pipeline-run", "read_timeout_seconds": 120})
    call_tool(client, "get", {"kind": "pipeline-run"})

    assert platform.calls == [("GET", _HEALTH), ("GET", _RUNS), ("GET", _RUNS)]
    assert platform.read_timeouts == [120, 120, 30]


def test_a_run_tool_returns_the_started_run(client: CadlagClient, platform: _Platform) -> None:
    platform.replies["POST", _TRAINING] = httpx.Response(202, json=_RUN)

    document, is_error = call_tool(client, "train", {"body": {"chain_validation": True}})

    data = document["data"]
    assert not is_error and isinstance(data, dict)
    assert (data["id"], data["status"]) == (_ID, "PENDING")
    assert platform.calls == [("POST", _TRAINING)]
    assert json.loads(platform.requests[0].content) == {"chain_validation": True}


def test_a_body_with_a_chained_key_is_refused_before_any_request(client: CadlagClient, platform: _Platform) -> None:
    error = _error_of(call_tool(client, "train", {"body": {"chained_predictive_metrics": {}}}))

    assert error["type"] == "CommandRefused" and "chained_predictive_metrics" in error["message"]
    assert platform.calls == []


def _raise(*_arguments: object) -> object:
    raise RuntimeError("odd state")


def _fail_in_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = tuple(
        dataclasses.replace(command, call=_raise) if command.tool == "health" else command for command in AGENT_COMMANDS
    )
    monkeypatch.setattr(_agent_tools, "AGENT_COMMANDS", commands)


def _fail_around_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_agent_tools, "execute", _raise)


@pytest.mark.parametrize("fail", [_fail_in_the_call, _fail_around_the_call])
def test_an_unexpected_error_is_a_failure_document(
    client: CadlagClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail: Callable[[pytest.MonkeyPatch], None],
) -> None:
    fail(monkeypatch)

    result = call_tool(client, "health", {})

    assert result[0]["command"] == "health"
    assert _error_of(result) == {
        "type": "RuntimeError",
        "status_code": None,
        "message": "odd state",
        "detail": None,
    }
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" in captured.err and "odd state" in captured.err


# ── the server, through the library's own client ────────────────────────────


def _connect(client: CadlagClient, mode: Literal["legacy", "auto"] = "legacy") -> Client:
    """Return an MCP client of a server in this process; ``legacy`` opens with the handshake, over JSON-RPC."""
    return Client(_agent_mcp.build_server(client), mode=mode)


def _document_of(result: types.CallToolResult) -> dict[str, Any]:
    """Return the document a tool result holds, as its only content."""
    (item,) = result.content
    assert isinstance(item, types.TextContent)
    assert result.structured_content is None
    document = json.loads(item.text)
    assert isinstance(document, dict)
    assert result.is_error is not document["ok"]
    return document


async def test_server_name_version_and_instructions(client: CadlagClient) -> None:
    async with _connect(client) as agent:
        assert agent.server_info is not None
        assert (agent.server_info.name, agent.server_info.version) == ("cadlag", "1.2.0.dev0")
        assert agent.instructions == INSTRUCTIONS


async def test_the_tool_list_is_the_command_table(client: CadlagClient) -> None:
    async with _connect(client) as agent:
        listed = await agent.list_tools()

    assert [(tool.name, tool.description, tool.input_schema) for tool in listed.tools] == [
        (command.tool, TOOL_DESCRIPTIONS[str(command.tool)], input_schema(command)) for command in AGENT_COMMANDS
    ]


@pytest.mark.parametrize("mode", ["legacy", "auto"])
async def test_a_result_is_one_text_item_holding_the_document(
    client: CadlagClient, mode: Literal["legacy", "auto"]
) -> None:
    async with _connect(client, mode) as agent:
        result = await agent.call_tool("health")

    assert _document_of(result) == {"ok": True, "command": "health", "data": _HEALTHY, "warnings": []}


@pytest.mark.parametrize(
    ("tool", "arguments", "calls"),
    [
        ("set_strategy_status", {"id": _ID, "status": "LIVE"}, []),
        ("paper_pause", {"id": _ID}, [("GET", _HEALTH), ("GET", _SESSION)]),
    ],
)
@pytest.mark.usefixtures("final_sdk_version")
async def test_a_refusal_is_an_error_result_holding_error(
    client: CadlagClient,
    platform: _Platform,
    tool: str,
    arguments: dict[str, Any],
    calls: list[tuple[str, str]],
) -> None:
    platform.replies["GET", _SESSION] = _LIVE_SESSION

    async with _connect(client) as agent:
        document = _document_of(await agent.call_tool(tool, arguments))

    assert document["error"]["type"] == "CommandRefused"
    assert platform.calls == calls


async def test_a_platform_error_is_an_error_result_with_its_status(client: CadlagClient) -> None:
    async with _connect(client) as agent:
        document = _document_of(await agent.call_tool("get", {"kind": "pipeline-run", "id": _ID}))

    error = document["error"]
    assert (error["type"], error["status_code"], error["detail"]) == ("NotFoundError", 404, {"detail": "no record"})


@pytest.mark.parametrize("seconds", ["120", 0])
async def test_an_argument_error_is_an_error_result_not_a_protocol_error(
    client: CadlagClient, platform: _Platform, seconds: object
) -> None:
    async with _connect(client) as agent:
        document = _document_of(await agent.call_tool("health", {"read_timeout_seconds": seconds}))

    assert document["error"]["type"] == "UsageError"
    assert platform.calls == []


async def test_an_unknown_tool_is_a_protocol_error(client: CadlagClient) -> None:
    async with _connect(client) as agent:
        with pytest.raises(MCPError, match="confirm_params") as raised:
            await agent.call_tool("confirm_params")

    assert raised.value.code == types.INVALID_PARAMS


@pytest.mark.usefixtures("final_sdk_version")
async def test_read_timeout_seconds_reaches_only_its_call(client: CadlagClient, platform: _Platform) -> None:
    platform.replies["GET", _RUNS] = []

    async with _connect(client) as agent:
        await agent.call_tool("get", {"kind": "pipeline-run", "read_timeout_seconds": 120})
        await agent.call_tool("get", {"kind": "pipeline-run"})

    assert platform.calls == [("GET", _HEALTH), ("GET", _RUNS), ("GET", _RUNS)]
    assert platform.read_timeouts == [120, 120, 30]


@pytest.mark.usefixtures("final_sdk_version")
async def test_the_version_warning_comes_once_in_the_first_result_that_meets_it(
    client: CadlagClient, platform: _Platform
) -> None:
    platform.replies["GET", _HEALTH] = {"status": "healthy", "version": "1.3.0"}
    calls: list[tuple[str, dict[str, Any]]] = [("conform_label", {}), ("health", {}), ("health", {})]

    async with _connect(client) as agent:
        documents = [_document_of(await agent.call_tool(tool, arguments)) for tool, arguments in calls]

    raised = [[warning["type"] for warning in document["warnings"]] for document in documents]
    assert raised == [[], ["ServerVersionWarning"], []]


# ── one call at a time ──────────────────────────────────────────────────────

# How long a test waits for something that must happen; only a failure waits that long.
_BOUND_SECONDS = 5

_HELLO: dict[str, object] = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "1"},
}


class _Wire:
    """The messages of a server in this process, sent and read one by one, so that none is missed."""

    def __init__(self, reader: Any, writer: Any) -> None:
        self._reader = reader
        self._writer = writer

    async def send(self, method: str, params: dict[str, object], request_id: int | None = None) -> None:
        message: dict[str, object] = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            message["id"] = request_id
        await self._writer.send(SessionMessage(types.jsonrpc_message_adapter.validate_python(message)))

    async def call(self, request_id: int, run: str) -> None:
        await self.send("tools/call", {"name": "get", "arguments": {"kind": "pipeline-run", "id": run}}, request_id)

    async def cancel(self, request_id: int) -> None:
        await self.send("notifications/cancelled", {"requestId": request_id})

    async def receive(self) -> tuple[object, dict[str, Any]]:
        """Return the ID and the result of the server's next message."""
        with anyio.fail_after(_BOUND_SECONDS):
            message = (await self._reader.receive()).message
        assert isinstance(message, types.JSONRPCResponse)
        return message.id, message.result

    async def caught_up(self) -> None:
        """Return once the server has read every message sent so far, and a call that could start has started."""
        await self.send("ping", {}, 99)
        assert (await self.receive())[0] == 99
        await anyio.sleep(0.05)


@contextlib.asynccontextmanager
async def _wire(client: CadlagClient) -> AsyncIterator[_Wire]:
    server = _agent_mcp.build_server(client)
    async with create_client_server_memory_streams() as (near, far), anyio.create_task_group() as group:
        group.start_soon(server.run, *far, server.create_initialization_options())
        wire = _Wire(*near)
        await wire.send("initialize", _HELLO, 0)
        assert (await wire.receive())[0] == 0
        await wire.send("notifications/initialized", {})
        yield wire
        await near[1].aclose()


class _StalledRun:
    """Answers the reads of two runs, each with a warning of its own, and stalls the first one's answer."""

    def __init__(self, platform: _Platform) -> None:
        self.log: list[str] = []
        self._asked, self._release = threading.Event(), threading.Event()
        for name, run, answer in (("first", _ID, self._stall), ("second", _OTHER_ID, self._log("second"))):
            platform.replies["GET", f"{_RUNS}/{run}"] = self._answering({**_RUN, "id": run, "warnings": [name]}, answer)

    def _log(self, name: str) -> Callable[[], None]:
        return lambda: self.log.append(f"{name} asked")

    def _answering(self, run: dict[str, object], act: Callable[[], None]) -> Callable[[httpx.Request], object]:
        def answer(_request: httpx.Request) -> object:
            act()
            return run

        return answer

    def _stall(self) -> None:
        self.log.append("first asked")
        self._asked.set()
        assert self._release.wait(_BOUND_SECONDS)
        self.log.append("first answered")

    async def asked(self) -> None:
        assert await anyio.to_thread.run_sync(self._asked.wait, _BOUND_SECONDS)

    def release(self) -> None:
        self._release.set()


def _raised_in(result: dict[str, Any]) -> list[str]:
    return [warning["message"] for warning in json.loads(result["content"][0]["text"])["warnings"]]


@pytest.fixture
def stalled(platform: _Platform) -> Iterator[_StalledRun]:
    run = _StalledRun(platform)
    yield run
    run.release()


async def test_calls_run_one_at_a_time(client: CadlagClient, stalled: _StalledRun) -> None:
    async with _wire(client) as wire:
        await wire.call(1, _ID)
        await stalled.asked()
        await wire.call(2, _OTHER_ID)
        await wire.caught_up()
        waiting = list(stalled.log)
        stalled.release()
        answers = [await wire.receive(), await wire.receive()]

    assert waiting == ["first asked"]
    assert stalled.log == ["first asked", "first answered", "second asked"]
    assert [(request_id, _raised_in(result)) for request_id, result in answers] == [(1, ["first"]), (2, ["second"])]


async def test_a_cancelled_waiting_call_never_runs(client: CadlagClient, stalled: _StalledRun) -> None:
    async with _wire(client) as wire:
        await wire.call(1, _ID)
        await stalled.asked()
        await wire.call(2, _OTHER_ID)
        await wire.cancel(2)
        await wire.caught_up()
        stalled.release()
        first, _ = await wire.receive()
        await wire.caught_up()

    assert first == 1
    assert stalled.log == ["first asked", "first answered"]


async def test_a_cancelled_running_call_finishes_before_the_next_call_starts(
    client: CadlagClient, stalled: _StalledRun
) -> None:
    async with _wire(client) as wire:
        await wire.call(1, _ID)
        await stalled.asked()
        await wire.cancel(1)
        await wire.call(2, _OTHER_ID)
        await wire.caught_up()
        waiting = list(stalled.log)
        stalled.release()
        # The next message is the second call's: none is sent for the first.
        second, result = await wire.receive()
        await wire.caught_up()

    assert waiting == ["first asked"]
    assert stalled.log == ["first asked", "first answered", "second asked"]
    assert (second, _raised_in(result)) == (2, ["second"])


async def test_a_running_call_ends_before_the_server_does(client: CadlagClient, stalled: _StalledRun) -> None:
    async with _wire(client) as wire:
        await wire.call(1, _ID)
        await stalled.asked()
        threading.Timer(0.05, stalled.release).start()  # After the client has closed its side, just below.

    assert stalled.log == ["first asked", "first answered"]


# ── standard output ─────────────────────────────────────────────────────────


def test_protocol_output_keeps_standard_output_for_the_protocol(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # pytest's own sys.stdout does not write to descriptor 1, as a process's does.
    with open(1, "w", encoding="utf-8", closefd=False) as standard_output:
        monkeypatch.setattr(sys, "stdout", standard_output)
        print("before")
        with _agent_mcp.protocol_output() as protocol:
            os.write(1, b"a raw write\n")
            protocol.write(b"a message\n")
            print("a print")
        print("after")

    captured = capfd.readouterr()
    assert captured.out == "before\na message\nafter\n"
    assert captured.err == "a raw write\na print\n"


def test_protocol_output_gives_standard_output_back_when_the_client_is_gone(
    capfd: pytest.CaptureFixture[str],
) -> None:
    kept = os.dup(1)
    reader, writer = os.pipe()
    os.dup2(writer, 1)
    os.close(writer)
    try:
        with _agent_mcp.protocol_output() as protocol:
            protocol.write(b"a message nobody reads")
            os.close(reader)
        with pytest.raises(BrokenPipeError):  # Descriptor 1 is the client's pipe again.
            os.write(1, b"x")
    finally:
        os.dup2(kept, 1)
        os.close(kept)

    assert capfd.readouterr().out == ""


_CHILD = """
import importlib.metadata
import sys
from types import SimpleNamespace
from cadlag_sdk import cli
from cadlag_sdk.client import _transport
importlib.metadata.entry_points = lambda **_group: []
_transport.time = SimpleNamespace(sleep=lambda _seconds: None)
cli.main(["mcp", "--url", sys.argv[1]])
"""


def test_cadlag_mcp_writes_only_protocol_messages_to_standard_output() -> None:
    sent: list[dict[str, object]] = [
        {"id": 1, "method": "initialize", "params": _HELLO},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "health", "arguments": {}}},
    ]
    with socket.socket() as closed_port:
        closed_port.bind(("127.0.0.1", 0))  # Bound and not listening, so a connection is refused.
        address = f"http://127.0.0.1:{closed_port.getsockname()[1]}"
        child = _POPEN(
            [sys.executable, "-c", _CHILD, address],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        watchdog = threading.Timer(_BOUND_SECONDS, child.kill)
        watchdog.start()
        with child:
            assert child.stdin is not None and child.stdout is not None and child.stderr is not None
            for message in sent:
                child.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            child.stdin.flush()
            lines: list[str] = []
            for line in child.stdout:
                lines.append(line)
                if json.loads(line).get("id") == 3:
                    break
            child.stdin.close()
            lines += child.stdout
            logged = child.stderr.read()
            code = child.wait()
        watchdog.cancel()

    messages = [json.loads(line) for line in lines]
    assert code == 0, logged
    assert [(message["jsonrpc"], message["id"]) for message in messages] == [("2.0", 1), ("2.0", 2), ("2.0", 3)]
    result = messages[2]["result"]
    assert result["isError"] is True
    assert json.loads(result["content"][0]["text"])["error"]["type"] == "ConnectionError"
    assert "request_network_error" in logged
