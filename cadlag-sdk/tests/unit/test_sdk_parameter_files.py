# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the parameter-file forms of ``selected_params`` in the SDK clients."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from cadlag_sdk.client._transport import AsyncTransport, SyncTransport
from cadlag_sdk.client.exceptions import ValidationError
from cadlag_sdk.client.modules import (
    AsyncPipelineClient,
    AsyncStrategiesClient,
    PipelineClient,
    StrategiesClient,
)

CallRecord = tuple[str, str, dict[str, Any]]


class _RecordingSyncTransport(SyncTransport):
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[CallRecord] = []

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self.calls.append((method, path, kwargs))
        return httpx.Response(200, json=self.payload)


class _RecordingAsyncTransport(AsyncTransport):
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[CallRecord] = []

    async def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self.calls.append((method, path, kwargs))
        return httpx.Response(200, json=self.payload)


class _PathLike:
    """A path object that is not a ``pathlib.Path``."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return str(self._path)


_STRATEGY_PAYLOAD: dict[str, object] = {
    "id": "strategy-1",
    "strategy_name": "momentum",
    "version_tag": "v1",
    "model_versions": ["model-1"],
    "status": "DRAFT",
    "symbol": "EURUSD",
    "timeframes": [60],
    "data_source_requirements": [],
    "adapter_class": "MomentumStrategy",
    "initial_cash": 10000.0,
}
_PIPELINE_PAYLOAD: dict[str, object] = {
    "id": "22222222-2222-2222-2222-222222222222",
    "pipeline_type": "training",
    "status": "RUNNING",
    "created_by": "sdk-test",
}

_REGISTER = "strategies.register"
_UPDATE_PARAMS = "strategies.update_params"
_START_TRAINING = "pipeline.start_training"
_START_VALIDATION = "pipeline.start_validation"
_ALL_METHODS = [_REGISTER, _UPDATE_PARAMS, _START_TRAINING, _START_VALIDATION]
_PAYLOADS = {
    _REGISTER: _STRATEGY_PAYLOAD,
    _UPDATE_PARAMS: _STRATEGY_PAYLOAD,
    _START_TRAINING: _PIPELINE_PAYLOAD,
    _START_VALIDATION: _PIPELINE_PAYLOAD,
}

# every case runs over the four methods, sync and async
_CASES = [(method, is_async) for method in _ALL_METHODS for is_async in (False, True)]
_CASE_IDS = [f"{method}-{'async' if is_async else 'sync'}" for method, is_async in _CASES]
_PAYLOAD_CASES = [case for case in _CASES if case[0] != _UPDATE_PARAMS]
_PAYLOAD_CASE_IDS = [f"{method}-{'async' if is_async else 'sync'}" for method, is_async in _PAYLOAD_CASES]


def _call(method: str, client: Any, selected: object) -> Any:
    if method == _REGISTER:
        return client.register(strategy_name="momentum", selected_params=selected)
    if method == _UPDATE_PARAMS:
        return client.update_params("strategy-1", selected)
    if method == _START_TRAINING:
        return client.start_training(model_name="model-a", selected_params=selected)
    return client.start_validation(model_version_id="model-1", selected_params=selected)


def _client(method: str, is_async: bool) -> tuple[Any, _RecordingSyncTransport | _RecordingAsyncTransport]:
    """Return a client of the method's module over a recording transport, and that transport."""
    strategies = method.startswith("strategies.")
    if is_async:
        async_transport = _RecordingAsyncTransport(_PAYLOADS[method])
        return (AsyncStrategiesClient if strategies else AsyncPipelineClient)(async_transport), async_transport
    sync_transport = _RecordingSyncTransport(_PAYLOADS[method])
    return (StrategiesClient if strategies else PipelineClient)(sync_transport), sync_transport


async def _send(method: str, is_async: bool, selected: object) -> list[CallRecord]:
    """Call the method with ``selected`` and return the requests the transport recorded."""
    client, transport = _client(method, is_async)
    result = _call(method, client, selected)
    if is_async:
        await result
    return transport.calls


async def _send_refused(method: str, is_async: bool, selected: object) -> tuple[ValidationError, int]:
    """Call the method, expect ``ValidationError``, and return it with the number of requests sent."""
    client, transport = _client(method, is_async)
    with pytest.raises(ValidationError) as info:
        result = _call(method, client, selected)
        if is_async:
            await result
    return info.value, len(transport.calls)


def _sent_json(calls: list[CallRecord]) -> dict[str, Any]:
    assert len(calls) == 1
    body = calls[0][2]["json"]
    assert isinstance(body, dict)
    return body


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


PARAMS = {"lookback": 20, "threshold": 0.5}


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_mapping_is_sent_as_values(method: str, is_async: bool) -> None:
    sent = _sent_json(await _send(method, is_async, PARAMS))["selected_params"]

    assert sent == PARAMS
    assert type(sent) is dict


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_read_only_mapping_is_sent_as_a_plain_object(method: str, is_async: bool) -> None:
    sent = _sent_json(await _send(method, is_async, types.MappingProxyType(PARAMS)))["selected_params"]

    assert sent == PARAMS
    assert type(sent) is dict
    json.dumps(sent)


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_none_is_sent_as_null(method: str, is_async: bool) -> None:
    body = _sent_json(await _send(method, is_async, None))

    assert "selected_params" in body
    assert body["selected_params"] is None


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_str_path_is_read_and_its_object_sent(method: str, is_async: bool, tmp_path: Path) -> None:
    path = _write(tmp_path / "params.json", json.dumps(PARAMS))

    assert _sent_json(await _send(method, is_async, str(path)))["selected_params"] == PARAMS


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
@pytest.mark.parametrize("make_path", [lambda path: path, _PathLike], ids=["pathlib", "custom-pathlike"])
async def test_a_pathlike_path_is_read_and_its_object_sent(
    method: str, is_async: bool, make_path: Any, tmp_path: Path
) -> None:
    path = _write(tmp_path / "params.json", json.dumps(PARAMS))

    assert _sent_json(await _send(method, is_async, make_path(path)))["selected_params"] == PARAMS


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_relative_path_is_read_from_the_working_directory(
    method: str, is_async: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path / "params.json", json.dumps(PARAMS))
    monkeypatch.chdir(tmp_path)

    assert _sent_json(await _send(method, is_async, "params.json"))["selected_params"] == PARAMS


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_dated_schedule_file_is_sent_as_written(method: str, is_async: bool, tmp_path: Path) -> None:
    # the SDK does not normalize keys: the platform reads them
    schedule = {
        "2026-01-05": {"lookback": 20},
        "2026-01-12T00:00:00+10:00": {"lookback": 25},
        "default": {"lookback": 10},
    }
    path = _write(tmp_path / "schedule.json", json.dumps(schedule))

    sent = _sent_json(await _send(method, is_async, path))["selected_params"]

    assert sent == schedule
    assert list(sent) == list(schedule)


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_the_platform_never_receives_a_path(method: str, is_async: bool, tmp_path: Path) -> None:
    path = _write(tmp_path / "params.json", json.dumps(PARAMS))

    for selected in (str(path), path, _PathLike(path)):
        body = _sent_json(await _send(method, is_async, selected))

        assert isinstance(body["selected_params"], dict)
        assert not isinstance(body["selected_params"], str)
        assert str(path) not in json.dumps(body)


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_missing_file_raises_validation_error_naming_the_path_before_any_request(
    method: str, is_async: bool, tmp_path: Path
) -> None:
    path = tmp_path / "missing.json"

    error, requests = await _send_refused(method, is_async, str(path))

    assert requests == 0
    assert str(error) == f"selected_params file {path} cannot be read: {error.__cause__}"
    assert error.status_code is None
    assert error.response is None


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_directory_raises_validation_error_before_any_request(
    method: str, is_async: bool, tmp_path: Path
) -> None:
    error, requests = await _send_refused(method, is_async, tmp_path)

    assert requests == 0
    assert str(error).startswith(f"selected_params file {tmp_path} cannot be read: ")
    assert isinstance(error.__cause__, OSError)


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_file_that_is_not_utf8_raises_validation_error_before_any_request(
    method: str, is_async: bool, tmp_path: Path
) -> None:
    path = tmp_path / "params.json"
    path.write_bytes(b"\xff\xfe{}")

    error, requests = await _send_refused(method, is_async, path)

    assert requests == 0
    assert str(error).startswith(f"selected_params file {path} cannot be read: ")
    assert isinstance(error.__cause__, UnicodeDecodeError)
    assert error.status_code is None
    assert error.response is None


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_invalid_json_raises_validation_error_naming_the_path_and_the_cause(
    method: str, is_async: bool, tmp_path: Path
) -> None:
    path = _write(tmp_path / "params.json", '{"lookback": ')

    error, requests = await _send_refused(method, is_async, str(path))

    assert requests == 0
    assert isinstance(error.__cause__, json.JSONDecodeError)
    assert str(error) == f"selected_params file {path} is not valid JSON: {error.__cause__}"
    assert error.status_code is None
    assert error.response is None


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("[1, 2]", "array"),
        ('"lookback"', "string"),
        ("3", "number"),
        ("1.5", "number"),
        ("true", "boolean"),
        ("null", "null"),
    ],
)
async def test_a_top_level_that_is_not_an_object_raises_validation_error(
    method: str, is_async: bool, text: str, kind: str, tmp_path: Path
) -> None:
    path = _write(tmp_path / "params.json", text)

    error, requests = await _send_refused(method, is_async, path)

    assert requests == 0
    assert str(error) == f"selected_params file {path} holds a JSON {kind}, not an object"
    assert error.status_code is None
    assert error.response is None
    # there is no original error to chain
    assert error.__cause__ is None


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_read_or_parse_error_is_chained_from_the_original_error(
    method: str, is_async: bool, tmp_path: Path
) -> None:
    missing, _ = await _send_refused(method, is_async, tmp_path / "missing.json")
    invalid, _ = await _send_refused(method, is_async, _write(tmp_path / "invalid.json", "{"))
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\x80")
    undecodable, _ = await _send_refused(method, is_async, binary)

    assert isinstance(missing.__cause__, FileNotFoundError)
    assert isinstance(invalid.__cause__, json.JSONDecodeError)
    assert isinstance(undecodable.__cause__, UnicodeDecodeError)
    for error in (missing, invalid, undecodable):
        assert error.__suppress_context__ is True


@pytest.mark.parametrize(("method", "is_async"), _PAYLOAD_CASES, ids=_PAYLOAD_CASE_IDS)
async def test_a_payload_without_selected_params_is_sent_unchanged(method: str, is_async: bool) -> None:
    extra: dict[str, Any] = {"label": {"name": "next", "builder": "forward_return", "params": {}}, "epochs": 3}
    client, transport = _client(method, is_async)
    result = getattr(client, method.split(".")[1])(**extra)
    if is_async:
        await result
    calls = transport.calls

    body = _sent_json(calls)
    assert body == extra
    assert "selected_params" not in body


@pytest.mark.parametrize(("method", "is_async"), _CASES, ids=_CASE_IDS)
async def test_a_value_of_another_type_is_sent_as_given(method: str, is_async: bool) -> None:
    # a list reaches the transport unchanged; the platform refuses it with 422
    value = [1, 2]

    sent = _sent_json(await _send(method, is_async, value))["selected_params"]

    assert sent is value
