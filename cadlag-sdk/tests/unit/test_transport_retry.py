# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the SDK transport retry method rule."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

from cadlag_sdk.client import _transport
from cadlag_sdk.client._transport import AsyncTransport, SyncTransport, call_read_timeout
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.exceptions import CadlagError, ConnectionError, TimeoutError

_BASE_URL = "http://cadlag.test"

FailureFactory = Callable[[httpx.Request], Exception]


def _config(max_retries: int = 3) -> ClientConfig:
    # These tests count requests, so the version check's own read is off.
    return ClientConfig(base_url=_BASE_URL, max_retries=max_retries, backoff_factor=0.0, check_server_version=False)


def _handler(failures: list[FailureFactory], calls: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    """Fail with each queued failure in turn, then answer 201."""

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if failures:
            raise failures.pop(0)(request)
        return httpx.Response(201, json={"id": "created"})

    return handle


def _sync_transport(failures: list[FailureFactory], calls: list[httpx.Request], max_retries: int = 3) -> SyncTransport:
    transport = SyncTransport(_config(max_retries))
    transport._client = httpx.Client(base_url=_BASE_URL, transport=httpx.MockTransport(_handler(failures, calls)))
    return transport


def _async_transport(
    failures: list[FailureFactory], calls: list[httpx.Request], max_retries: int = 3
) -> AsyncTransport:
    transport = AsyncTransport(_config(max_retries))
    transport._client = httpx.AsyncClient(base_url=_BASE_URL, transport=httpx.MockTransport(_handler(failures, calls)))
    return transport


def _connect_error(request: httpx.Request) -> Exception:
    return httpx.ConnectError("connection refused", request=request)


def _connect_timeout(request: httpx.Request) -> Exception:
    return httpx.ConnectTimeout("connect timed out", request=request)


def _pool_timeout(request: httpx.Request) -> Exception:
    return httpx.PoolTimeout("pool exhausted", request=request)


def _read_timeout(request: httpx.Request) -> Exception:
    return httpx.ReadTimeout("read timed out", request=request)


def _write_timeout(request: httpx.Request) -> Exception:
    return httpx.WriteTimeout("write timed out", request=request)


def _read_error(request: httpx.Request) -> Exception:
    return httpx.ReadError("connection reset", request=request)


def _remote_protocol_error(request: httpx.Request) -> Exception:
    return httpx.RemoteProtocolError("server disconnected without a response", request=request)


# ---------------------------------------------------------------------------
# Not sent: retried for every method
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failure", [_connect_error, _connect_timeout, _pool_timeout])
@pytest.mark.parametrize("method", ["POST", "PATCH"])
def test_post_retried_on_connect_error(method: str, failure: FailureFactory) -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([failure, failure], calls)

    response = transport.request(method, "/api/v1/deployments/", json={"name": "paper"})

    assert response.status_code == 201
    assert len(calls) == 3


@pytest.mark.parametrize("failure", [_connect_error, _connect_timeout])
async def test_async_post_retried_on_connect_error(failure: FailureFactory) -> None:
    calls: list[httpx.Request] = []
    transport = _async_transport([failure], calls)

    response = await transport.request("POST", "/api/v1/deployments/", json={"name": "paper"})

    assert response.status_code == 201
    assert len(calls) == 2


def test_post_connect_error_raises_after_retries_exhausted() -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([_connect_error] * 3, calls, max_retries=2)

    with pytest.raises(ConnectionError):
        transport.request("POST", "/api/v1/deployments/")

    assert len(calls) == 3


# ---------------------------------------------------------------------------
# Possibly sent: never retried for POST or PATCH
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["POST", "PATCH", "post"])
def test_post_not_retried_after_read_timeout(method: str) -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([_read_timeout], calls)

    with pytest.raises(TimeoutError):
        transport.request(method, "/api/v1/deployments/", json={"name": "paper"})

    assert len(calls) == 1


@pytest.mark.parametrize("method", ["POST", "PATCH"])
def test_post_not_retried_after_write_timeout(method: str) -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([_write_timeout], calls)

    with pytest.raises(TimeoutError):
        transport.request(method, "/api/v1/deployments/", json={"name": "paper"})

    assert len(calls) == 1


@pytest.mark.parametrize("failure", [_read_error, _remote_protocol_error])
def test_post_not_retried_after_possibly_sent_network_error(failure: FailureFactory) -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([failure], calls)

    with pytest.raises(ConnectionError):
        transport.request("POST", "/api/v1/deployments/")

    assert len(calls) == 1


@pytest.mark.parametrize(
    ("failure", "expected"),
    [(_read_timeout, TimeoutError), (_write_timeout, TimeoutError), (_read_error, ConnectionError)],
)
async def test_async_post_not_retried_after_possibly_sent_failure(
    failure: FailureFactory, expected: type[CadlagError]
) -> None:
    calls: list[httpx.Request] = []
    transport = _async_transport([failure], calls)

    with pytest.raises(expected):
        await transport.request("POST", "/api/v1/deployments/")

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Idempotent methods keep the retry policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["GET", "HEAD", "OPTIONS", "PUT", "DELETE"])
def test_get_retried_after_read_timeout(method: str) -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([_read_timeout, _remote_protocol_error], calls)

    response = transport.request(method, "/api/v1/strategies/")

    assert response.status_code == 201
    assert len(calls) == 3


async def test_async_get_retried_after_read_timeout() -> None:
    calls: list[httpx.Request] = []
    transport = _async_transport([_read_timeout, _read_error], calls)

    response = await transport.request("GET", "/api/v1/strategies/")

    assert response.status_code == 201
    assert len(calls) == 3


def test_get_read_timeout_raises_after_retries_exhausted() -> None:
    calls: list[httpx.Request] = []
    transport = _sync_transport([_read_timeout] * 4, calls)

    with pytest.raises(TimeoutError):
        transport.request("GET", "/api/v1/strategies/")

    assert len(calls) == 4


def test_http_error_response_is_not_retried() -> None:
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, json={"error": "unavailable"})

    transport = SyncTransport(_config())
    transport._client = httpx.Client(base_url=_BASE_URL, transport=httpx.MockTransport(handle))

    with pytest.raises(CadlagError):
        transport.request("GET", "/api/v1/strategies/")

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# The read timeout of one call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("facade", ["sync", "async"])
async def test_call_read_timeout_applies_inside_its_block_only_and_a_request_value_wins(facade: str) -> None:
    calls: list[httpx.Request] = []
    sync_transport, async_transport = _sync_transport([], calls), _async_transport([], calls)

    async def send(read_timeout: float | None = None) -> None:
        if facade == "sync":
            sync_transport.request("GET", "/api/v1/strategies/", read_timeout=read_timeout)
        else:
            await async_transport.request("GET", "/api/v1/strategies/", read_timeout=read_timeout)

    configured = httpx.Timeout(7.0)
    sync_transport._get_client().timeout = configured
    (await async_transport._get_client()).timeout = configured
    with call_read_timeout(120.0):
        await send()
        await send(read_timeout=45.0)
    with call_read_timeout(None):
        await send()
    await send()

    assert [request.extensions["timeout"]["read"] for request in calls] == [120.0, 45.0, 7.0, 7.0]


# ---------------------------------------------------------------------------
# Real loopback sockets: the transports against a local HTTP server
# ---------------------------------------------------------------------------

_SERVER_WAIT_SECONDS = 5.0
# The read timeout of an attempt the server withholds on purpose; every reply that is to come gets the server's 5 s.
_SOCKET_READ_TIMEOUT = 0.5


class _LoopbackServer:
    """Threaded HTTP server on 127.0.0.1 that records every request it reads.

    Each ``(method, path)`` takes its queued actions in order, then answers
    201: ``"withhold"`` reads the request and never responds, ``"disconnect"``
    reads it and closes the connection without a response.
    """

    def __init__(self, port: int = 0) -> None:
        self.effects: list[tuple[str, str]] = []
        self.release = threading.Event()
        self._actions: dict[tuple[str, str], list[str]] = {}
        self._lock = threading.Lock()
        # The socket is bound only in start(), so the port refuses connections until then.
        self._httpd = ThreadingHTTPServer(("127.0.0.1", port), self._handler_class(), bind_and_activate=False)
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host!s}:{port}"

    def plan(self, method: str, path: str, *actions: str) -> None:
        self._actions[(method, path)] = list(actions)

    def count(self, method: str, path: str) -> int:
        with self._lock:
            return self.effects.count((method, path))

    def start(self) -> None:
        self._httpd.server_bind()
        self._httpd.server_activate()
        self._thread.start()

    def stop(self) -> None:
        self.release.set()
        if self._thread.is_alive():
            self._httpd.shutdown()
            self._thread.join(timeout=_SERVER_WAIT_SECONDS)
        self._httpd.server_close()

    def _record(self, method: str, path: str) -> str:
        with self._lock:
            self.effects.append((method, path))
            queue = self._actions.get((method, path), [])
            return queue.pop(0) if queue else "respond"

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                action = server._record(self.command, self.path)
                if action == "withhold":
                    server.release.wait(_SERVER_WAIT_SECONDS)
                    self.close_connection = True
                    return
                if action == "disconnect":
                    self.close_connection = True
                    return
                body = b'{"id": "created"}'
                self.send_response(201)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            # BaseHTTPRequestHandler dispatches to these exact method names.
            do_GET = do_POST = do_PATCH = do_PUT = do_DELETE = _handle  # noqa: N815

        return Handler


@contextmanager
def _loopback_server(port: int = 0, *, start: bool = True) -> Iterator[_LoopbackServer]:
    server = _LoopbackServer(port)
    if start:
        server.start()
    try:
        yield server
    finally:
        server.stop()


def _socket_config(
    base_url: str, backoff_factor: float = 0.0, read_timeout: float = _SERVER_WAIT_SECONDS
) -> ClientConfig:
    return ClientConfig(
        base_url=base_url,
        max_retries=2,
        backoff_factor=backoff_factor,
        connect_timeout=_SERVER_WAIT_SECONDS,
        read_timeout=read_timeout,
        write_timeout=_SERVER_WAIT_SECONDS,
        check_server_version=False,
    )


def _sync_request(
    base_url: str, method: str, path: str, backoff_factor: float = 0.0, read_timeout: float = _SERVER_WAIT_SECONDS
) -> httpx.Response:
    transport = SyncTransport(_socket_config(base_url, backoff_factor, read_timeout))
    try:
        return transport.request(method, path, json={"name": "paper"})
    finally:
        transport.close()


async def _async_request(
    base_url: str, method: str, path: str, backoff_factor: float = 0.0, read_timeout: float = _SERVER_WAIT_SECONDS
) -> httpx.Response:
    transport = AsyncTransport(_socket_config(base_url, backoff_factor, read_timeout))
    try:
        return await transport.request(method, path, json={"name": "paper"})
    finally:
        await transport.aclose()


def _read_timeout_of(action: str) -> float:
    """Return the read timeout for an attempt: short only where the server withholds its reply on purpose."""
    return _SOCKET_READ_TIMEOUT if action == "withhold" else _SERVER_WAIT_SECONDS


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


_POSSIBLY_SENT = [("withhold", TimeoutError), ("disconnect", ConnectionError)]


@pytest.mark.parametrize(("action", "expected"), _POSSIBLY_SENT)
@pytest.mark.parametrize("method", ["POST", "PATCH"])
def test_socket_post_sent_once_after_possibly_sent_failure(
    method: str, action: str, expected: type[CadlagError]
) -> None:
    path = "/api/v1/deployments/"
    with _loopback_server() as server:
        server.plan(method, path, action)

        with pytest.raises(expected):
            _sync_request(server.base_url, method, path, read_timeout=_read_timeout_of(action))

        assert server.count(method, path) == 1


@pytest.mark.parametrize(("action", "expected"), _POSSIBLY_SENT)
@pytest.mark.parametrize("method", ["POST", "PATCH"])
async def test_async_socket_post_sent_once_after_possibly_sent_failure(
    method: str, action: str, expected: type[CadlagError]
) -> None:
    path = "/api/v1/deployments/"
    with _loopback_server() as server:
        server.plan(method, path, action)

        with pytest.raises(expected):
            await _async_request(server.base_url, method, path, read_timeout=_read_timeout_of(action))

        assert server.count(method, path) == 1


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
def test_socket_idempotent_request_retried_to_success(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = "/api/v1/strategies/"
    with _loopback_server() as server:
        server.plan(method, path, "withhold", "disconnect")
        transport = SyncTransport(_socket_config(server.base_url, 0.01, _SOCKET_READ_TIMEOUT))

        def give_the_replies_to_come_their_time(delay: float) -> None:
            # The withheld first attempt has timed out; the attempts after it wait as long as the server may take.
            cast("httpx.Client", transport._client).timeout = httpx.Timeout(_SERVER_WAIT_SECONDS)

        monkeypatch.setattr(_transport, "time", SimpleNamespace(sleep=give_the_replies_to_come_their_time))
        try:
            response = transport.request(method, path, json={"name": "paper"})
        finally:
            transport.close()

        assert response.status_code == 201
        assert server.count(method, path) == 3


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
async def test_async_socket_idempotent_request_retried_to_success(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = "/api/v1/strategies/"
    with _loopback_server() as server:
        server.plan(method, path, "withhold", "disconnect")
        transport = AsyncTransport(_socket_config(server.base_url, 0.01, _SOCKET_READ_TIMEOUT))

        async def give_the_replies_to_come_their_time(delay: float) -> None:
            # The withheld first attempt has timed out; the attempts after it wait as long as the server may take.
            cast("httpx.AsyncClient", transport._client).timeout = httpx.Timeout(_SERVER_WAIT_SECONDS)

        monkeypatch.setattr(_transport, "asyncio", SimpleNamespace(sleep=give_the_replies_to_come_their_time))
        try:
            response = await transport.request(method, path, json={"name": "paper"})
        finally:
            await transport.aclose()

        assert response.status_code == 201
        assert server.count(method, path) == 3


def test_socket_post_retried_after_connection_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _unused_loopback_port()
    path = "/api/v1/deployments/"
    with _loopback_server(port, start=False) as server:
        delays: list[float] = []

        def start_server_during_backoff(delay: float) -> None:
            assert server.effects == []
            delays.append(delay)
            server.start()

        monkeypatch.setattr(_transport, "time", SimpleNamespace(sleep=start_server_during_backoff))

        response = _sync_request(server.base_url, "POST", path, backoff_factor=0.01)

        assert response.status_code == 201
        assert delays == [0.01]
        assert server.count("POST", path) == 1


async def test_async_socket_post_retried_after_connection_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _unused_loopback_port()
    path = "/api/v1/deployments/"
    with _loopback_server(port, start=False) as server:
        delays: list[float] = []

        async def start_server_during_backoff(delay: float) -> None:
            assert server.effects == []
            delays.append(delay)
            server.start()

        monkeypatch.setattr(_transport, "asyncio", SimpleNamespace(sleep=start_server_during_backoff))

        response = await _async_request(server.base_url, "POST", path, backoff_factor=0.01)

        assert response.status_code == 201
        assert delays == [0.01]
        assert server.count("POST", path) == 1
