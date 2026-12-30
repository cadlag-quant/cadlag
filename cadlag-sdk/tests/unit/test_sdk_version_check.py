# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the check of the server's version on a client's first request."""

from __future__ import annotations

import asyncio
import functools
import inspect
import sys
import threading
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from structlog.testing import capture_logs

import cadlag_sdk
import cadlag_sdk.client
from cadlag_sdk.client import AsyncCadlagClient, CadlagClient, ClientConfig, ServerVersionWarning
from cadlag_sdk.client._transport import call_read_timeout
from cadlag_sdk.client.exceptions import CadlagError

_BASE_URL = "http://cadlag.test"
_HEALTH = "/api/v1/health"
_STRATEGIES = "/api/v1/strategies/"
# The longest a test waits for a read or a thread that is to come; it never runs out in a passing test.
# A watch for what must not happen waits only _WATCH_SECONDS.
_WAIT_SECONDS = 5.0
_WATCH_SECONDS = 0.05
_MISSING = "no version field"

_both_facades = pytest.mark.parametrize("facade", ["sync", "async"])


@pytest.fixture(autouse=True)
def _final_sdk_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the SDK a final version, since an installed development version skips the check."""
    monkeypatch.setattr(cadlag_sdk, "__version__", "1.2.0")


@contextmanager
def _recorded() -> Iterator[list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


class _Server:
    """A mock server: each path answers its queued replies in order, then its usual one, and every request is kept."""

    def __init__(
        self, version: object = "1.2.0", *, health: Sequence[object] = (), strategies: Sequence[object] = ()
    ) -> None:
        self.paths: list[str] = []
        self._queued = {_HEALTH: list(health), _STRATEGIES: list(strategies)}
        healthy = {"status": "healthy"} if version is _MISSING else {"status": "healthy", "version": version}
        self._usual: dict[str, object] = {_HEALTH: healthy, _STRATEGIES: []}

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        reply = self._queued[path].pop(0) if self._queued[path] else httpx.Response(200, json=self._usual[path])
        if isinstance(reply, httpx.Response):
            return reply
        assert isinstance(reply, str)
        raise httpx.ConnectError(reply, request=request)


def _client(facade: str, handler: Any, **settings: Any) -> CadlagClient | AsyncCadlagClient:
    """Return a client of the given kind whose real transport reaches *handler* instead of a network."""
    config = ClientConfig(base_url=_BASE_URL, backoff_factor=0.0, **settings)
    if facade == "sync":
        client = CadlagClient(config=config)
        client._transport._client = httpx.Client(base_url=_BASE_URL, transport=httpx.MockTransport(handler))
        return client
    async_client = AsyncCadlagClient(config=config)
    async_client._transport._client = httpx.AsyncClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler))
    return async_client


async def _call(value: Any) -> Any:
    """Return the result of a client method of either kind."""
    return await value if inspect.isawaitable(value) else value


# ── what is compared ────────────────────────────────────────────────────────


@_both_facades
async def test_a_different_minor_version_warns_once_and_the_call_goes_on(facade: str) -> None:
    server = _Server("1.3.0")
    client = _client(facade, server.answer)

    with _recorded() as caught:
        first = await _call(client.strategies.list())
        await _call(client.strategies.list())

    assert first == []
    assert [warning.category for warning in caught] == [ServerVersionWarning]
    assert server.paths == [_HEALTH, _STRATEGIES, _STRATEGIES]


async def test_a_different_major_version_warns() -> None:
    with _recorded() as caught:
        await _call(_client("sync", _Server("2.2.0").answer).strategies.list())

    assert [warning.category for warning in caught] == [ServerVersionWarning]


@pytest.mark.parametrize("version", ["1.2.3", "1.2.0rc1", "1.2.0.post1"])
async def test_the_same_release_line_does_not_warn(version: str) -> None:
    server = _Server(version)

    with _recorded() as caught:
        await _call(_client("sync", server.answer).strategies.list())

    assert caught == []
    assert server.paths == [_HEALTH, _STRATEGIES]


async def test_a_prerelease_is_compared_by_its_major_and_minor_parts() -> None:
    with _recorded() as caught:
        await _call(_client("sync", _Server("1.3.0rc1").answer).strategies.list())

    assert [warning.category for warning in caught] == [ServerVersionWarning]


@_both_facades
@pytest.mark.parametrize(
    ("server_version", "sdk_version", "reads"),
    [
        ("1.3.0.dev0", "1.2.0", [_HEALTH]),
        ("0+unknown", "1.2.0", [_HEALTH]),
        ("1.3.0+local", "1.2.0", [_HEALTH]),
        ("latest", "1.2.0", [_HEALTH]),
        (_MISSING, "1.2.0", [_HEALTH]),
        (1.3, "1.2.0", [_HEALTH]),
        ("1.3.0", "1.2.0.dev0", []),
        ("1.3.0", "0+unknown", []),
        ("1.3.0", "1.2.0+local", []),
        ("1.3.0", "latest", []),
    ],
)
async def test_a_development_local_or_unparseable_version_skips_the_check(
    monkeypatch: pytest.MonkeyPatch, facade: str, server_version: object, sdk_version: str, reads: list[str]
) -> None:
    monkeypatch.setattr(cadlag_sdk, "__version__", sdk_version)
    server = _Server(server_version)

    with _recorded() as caught:
        await _call(_client(facade, server.answer).strategies.list())

    assert caught == []
    assert server.paths == [*reads, _STRATEGIES]


@pytest.fixture
def digit_limit() -> Iterator[int]:
    """Python's default limit on the digits it converts to an integer, whatever this process was started with."""
    started_with = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(sys.int_info.default_max_str_digits)
    try:
        yield sys.int_info.default_max_str_digits
    finally:
        sys.set_int_max_str_digits(started_with)


@_both_facades
@pytest.mark.parametrize("first_call", ["module request", "health"])
@pytest.mark.parametrize("source", ["server", "sdk"])
async def test_a_version_number_too_long_to_convert_skips_the_check(
    monkeypatch: pytest.MonkeyPatch, digit_limit: int, facade: str, first_call: str, source: str
) -> None:
    too_long = "9" * (digit_limit + 1)
    server = _Server(f"1.{too_long}.0" if source == "server" else "1.3.0")
    if source == "sdk":
        monkeypatch.setattr(cadlag_sdk, "__version__", f"{too_long}.2.0")
    client = _client(facade, server.answer)

    with _recorded() as caught:
        result = await _call(client.health() if first_call == "health" else client.strategies.list())

    assert caught == []
    if first_call == "health":
        assert result["status"] == "healthy"
        assert server.paths == [_HEALTH]
    else:
        assert result == []
        assert server.paths == ([_HEALTH, _STRATEGIES] if source == "server" else [_STRATEGIES])


# ── how the version is read ─────────────────────────────────────────────────


@_both_facades
async def test_health_as_the_first_request_reads_its_version_with_no_second_read(facade: str) -> None:
    server = _Server("1.3.0")
    client = _client(facade, server.answer)

    with _recorded() as caught:
        health = await _call(client.health())
        await _call(client.strategies.list())

    assert health == {"status": "healthy", "version": "1.3.0"}
    assert [warning.category for warning in caught] == [ServerVersionWarning]
    assert server.paths == [_HEALTH, _STRATEGIES]


@_both_facades
async def test_health_as_the_first_request_keeps_its_retries(facade: str) -> None:
    server = _Server("1.3.0", health=["connection refused"])

    with _recorded() as caught:
        health = await _call(_client(facade, server.answer).health())

    assert health["version"] == "1.3.0"
    assert [warning.category for warning in caught] == [ServerVersionWarning]
    assert server.paths == [_HEALTH, _HEALTH]


@_both_facades
async def test_a_failed_first_health_raises_its_error_gives_no_warning_and_ends_the_check(facade: str) -> None:
    server = _Server("1.3.0", health=[httpx.Response(503, json={"status": "unhealthy", "version": "1.3.0"})])
    client = _client(facade, server.answer)

    with _recorded() as caught:
        with pytest.raises(CadlagError) as raised:
            await _call(client.health())
        await _call(client.strategies.list())

    assert raised.value.status_code == 503
    assert caught == []
    assert server.paths == [_HEALTH, _STRATEGIES]


@_both_facades
async def test_a_method_that_raises_no_warning_of_its_own_warns_on_the_first_request(facade: str) -> None:
    server = _Server("1.3.0")

    with _recorded() as caught:
        await _call(_client(facade, server.answer).strategies.list())

    assert server.paths == [_HEALTH, _STRATEGIES]
    assert [warning.category for warning in caught] == [ServerVersionWarning]


@_both_facades
@pytest.mark.parametrize(
    "reply",
    ["connection refused", httpx.Response(503, json={"version": "1.3.0"}), httpx.Response(200, text="<html>")],
    ids=["connect error", "503", "not JSON"],
)
async def test_a_failed_private_read_gives_no_warning_and_leaves_the_call_unchanged(facade: str, reply: object) -> None:
    server = _Server("1.3.0", health=[reply], strategies=["connection refused"])
    client = _client(facade, server.answer)

    with _recorded() as caught, capture_logs() as logs:
        first = await _call(client.strategies.list())

    assert first == []
    assert caught == []
    assert server.paths == [_HEALTH, _STRATEGIES, _STRATEGIES]
    # The one logged event is the caller's own retried request.
    assert [event["path"] for event in logs] == [_STRATEGIES]


@_both_facades
@pytest.mark.parametrize(
    ("block", "own", "expected"),
    [(7.0, None, [7.0, 7.0]), (None, None, [30.0, 30.0]), (None, 99.0, [30.0, 99.0]), (7.0, 99.0, [7.0, 99.0])],
    ids=["block", "client", "request", "block and request"],
)
async def test_the_private_read_waits_the_call_read_timeout(
    monkeypatch: pytest.MonkeyPatch, facade: str, block: float | None, own: float | None, expected: list[float]
) -> None:
    server = _Server("1.2.0")
    waited: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        waited.append(request.extensions["timeout"]["read"])
        return server.answer(request)

    # The client builds its own HTTP client here, which carries the configured read timeout.
    name = "Client" if facade == "sync" else "AsyncClient"
    monkeypatch.setattr(httpx, name, functools.partial(getattr(httpx, name), transport=httpx.MockTransport(handler)))
    client = CadlagClient(base_url=_BASE_URL) if facade == "sync" else AsyncCadlagClient(base_url=_BASE_URL)
    with call_read_timeout(block):
        await _call(client._transport.request("GET", _STRATEGIES, read_timeout=own))

    assert server.paths == [_HEALTH, _STRATEGIES]
    assert waited == expected


# ── once per client ─────────────────────────────────────────────────────────


@_both_facades
@pytest.mark.parametrize("health", [[], ["connection refused"]], ids=["read", "failed read"])
async def test_the_check_runs_once_per_client(facade: str, health: list[object]) -> None:
    server = _Server("1.2.0", health=health)
    client = _client(facade, server.answer)

    for _ in range(3):
        await _call(client.strategies.list())
    await _call(_client(facade, server.answer).strategies.list())

    assert server.paths == [_HEALTH, *[_STRATEGIES] * 3, _HEALTH, _STRATEGIES]


def _overlap_in_threads(server: _Server) -> tuple[list[object], bool]:
    reading, second_sent = threading.Event(), threading.Event()
    overlapped: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == _HEALTH:
            reading.set()
            overlapped.append(second_sent.wait(_WAIT_SECONDS))
        else:
            second_sent.set()
        return server.answer(request)

    client = _client("sync", handler)
    results: list[object] = []
    first = threading.Thread(target=lambda: results.append(client.strategies.list()))
    first.start()
    assert reading.wait(_WAIT_SECONDS)
    results.append(client.strategies.list())
    first.join(timeout=_WAIT_SECONDS)
    assert not first.is_alive()
    return results, overlapped == [True]


async def _overlap_in_tasks(server: _Server) -> tuple[list[object], bool]:
    reading, second_sent = asyncio.Event(), asyncio.Event()
    overlapped: list[bool] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == _HEALTH:
            reading.set()
            await asyncio.wait_for(second_sent.wait(), _WAIT_SECONDS)
            overlapped.append(True)
        else:
            second_sent.set()
        return server.answer(request)

    client = _client("async", handler)
    first = asyncio.ensure_future(_call(client.strategies.list()))
    await asyncio.wait_for(reading.wait(), _WAIT_SECONDS)
    second = await _call(client.strategies.list())
    return [await first, second], overlapped == [True]


@_both_facades
async def test_overlapping_first_requests_make_one_read_and_both_complete(facade: str) -> None:
    server = _Server("1.3.0")

    with _recorded() as caught:
        results, overlapped = _overlap_in_threads(server) if facade == "sync" else await _overlap_in_tasks(server)

    # The first read stayed open until the second request had reached the server.
    assert overlapped
    assert results == [[], []]
    assert sorted(server.paths) == [_HEALTH, _STRATEGIES, _STRATEGIES]
    assert [warning.category for warning in caught] == [ServerVersionWarning]


def test_overlapping_first_requests_of_a_new_client_share_one_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _Server("1.2.0")
    building, second_building = threading.Event(), threading.Event()
    built: list[httpx.Client] = []
    http_client = httpx.Client

    def build(**settings: Any) -> httpx.Client:
        if building.is_set():
            second_building.set()
        building.set()
        # Stay here long enough for the other request to look for the HTTP client too.
        second_building.wait(_WATCH_SECONDS)
        built.append(http_client(transport=httpx.MockTransport(server.answer), **settings))
        return built[-1]

    monkeypatch.setattr(httpx, "Client", build)
    client = CadlagClient(base_url=_BASE_URL)
    results: list[object] = []
    first = threading.Thread(target=lambda: results.append(client.strategies.list()))
    first.start()
    assert building.wait(_WAIT_SECONDS)
    results.append(client.strategies.list())
    first.join(timeout=_WAIT_SECONDS)
    client.close()

    assert not first.is_alive()
    assert results == [[], []]
    assert sorted(server.paths) == [_HEALTH, _STRATEGIES, _STRATEGIES]
    assert [http.is_closed for http in built] == [True]


# ── the warning and the switch ──────────────────────────────────────────────


@_both_facades
async def test_a_filter_that_turns_the_warning_into_an_error_does_not_stop_the_call(facade: str) -> None:
    server = _Server("1.3.0")
    client = _client(facade, server.answer)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ServerVersionWarning)
        result = await _call(client.strategies.list())
        health = await _call(_client(facade, server.answer).health())

    assert result == []
    assert health["version"] == "1.3.0"


@_both_facades
async def test_check_server_version_off_makes_no_read_and_gives_no_warning(facade: str) -> None:
    server = _Server("1.3.0")
    client = _client(facade, server.answer, check_server_version=False)

    with _recorded() as caught:
        await _call(client.strategies.list())
        await _call(client.health())

    assert caught == []
    assert server.paths == [_STRATEGIES, _HEALTH]


async def test_the_warning_names_both_versions_and_the_install_line() -> None:
    with _recorded() as caught:
        await _call(_client("sync", _Server("1.3.4").answer).strategies.list())

    assert [str(warning.message) for warning in caught] == [
        "Cadlag server 1.3.4 and cadlag-sdk 1.2.0 are different releases; to use the SDK of the server's release, "
        'run: pip install "cadlag-sdk==1.3.*"'
    ]


def test_server_version_warning_is_a_user_warning_exported_by_the_client_package_and_not_a_cadlag_error() -> None:
    assert "ServerVersionWarning" in cadlag_sdk.client.__all__
    assert issubclass(ServerVersionWarning, UserWarning)
    assert not issubclass(ServerVersionWarning, CadlagError)
