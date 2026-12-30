# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""HTTP transport layers with shared retry and error mapping.

Provides sync and async transports that share timeout construction,
platform HTTP status-code → SDK exception mapping semantics and the check of
the server's version on a client's first request.
"""



from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
import warnings
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx
import structlog

if TYPE_CHECKING:
    from collections.abc import Iterator

    from cadlag_sdk.client.config import ClientConfig

from cadlag_sdk.client.exceptions import (
    CadlagError,
    ChainLimitExceededError,
    ConflictError,
    ConnectionError,
    NotFoundError,
    ProFeatureRequiredError,
    ServerVersionWarning,
    TimeoutError,
    ValidationError,
)

logger = structlog.get_logger(__name__)

HEALTH_PATH = "/api/v1/health"

# A final version, a pre-release or a post-release, as a built package states it.
_PUBLIC_VERSION = re.compile(r"([0-9]+)\.([0-9]+)(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?(?:\.post[0-9]+)?")

# Methods whose repetition has no additional effect on the server.
_IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})

# Failures raised before any request data left the client.
_NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

# Transport failures the retry loop handles; HTTP responses are never retried.
_TRANSPORT_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)




_CALL_READ_TIMEOUT: ContextVar[float | None] = ContextVar("cadlag_call_read_timeout", default=None)


@contextlib.contextmanager
def call_read_timeout(seconds: float | None) -> Iterator[None]:
    """Give the requests made inside the block a read timeout; ``None`` leaves the client's own.

    A request that passes its own ``read_timeout`` keeps it.
    """
    token = _CALL_READ_TIMEOUT.set(seconds)
    try:
        yield
    finally:
        _CALL_READ_TIMEOUT.reset(token)


def _build_timeout(config: ClientConfig, read_timeout: float | None = None) -> httpx.Timeout:
    return httpx.Timeout(
        connect=config.connect_timeout,
        read=config.read_timeout if read_timeout is None else read_timeout,
        write=config.write_timeout,
        pool=config.connect_timeout,
    )


def _is_retryable(method: str, exc: httpx.TransportError) -> bool:
    """Return whether a failed request may be sent again.

    Idempotent methods are retried after any transport failure. POST and
    PATCH are retried only when the request never reached the server, so a
    create operation is not repeated after a read or write failure.
    """
    return method.upper() in _IDEMPOTENT_METHODS or isinstance(exc, _NOT_SENT_ERRORS)


def _log_transport_error(exc: httpx.TransportError, attempt: int, method: str, path: str) -> None:
    event = "request_timeout" if isinstance(exc, httpx.TimeoutException) else "request_network_error"
    logger.warning(event, attempt=attempt, method=method, path=path, error=type(exc).__name__)


def _sdk_transport_error(exc: httpx.TransportError | None) -> CadlagError:
    if isinstance(exc, httpx.TimeoutException):
        return TimeoutError(str(exc))
    return ConnectionError(str(exc))


def _sdk_version() -> str:
    import cadlag_sdk  # The package imports this module, so it is read when it is needed.

    return cadlag_sdk.__version__


def _release_line(version: object) -> tuple[int, int] | None:
    """Return the major and minor parts of *version*.

    A development release, a version with a local part and anything else that names no release give ``None``.
    """
    match = _PUBLIC_VERSION.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        return None
    try:
        return int(match[1]), int(match[2])
    except ValueError:  # Python refuses to convert a number of thousands of digits.
        return None


def _version_message(server: str, sdk: str, line: tuple[int, int]) -> str:
    major, minor = line
    return (
        f"Cadlag server {server} and cadlag-sdk {sdk} are different releases; to use the SDK of the server's "
        f'release, run: pip install "cadlag-sdk=={major}.{minor}.*"'
    )


def _is_health_read(method: str, path: str) -> bool:
    return method.upper() == "GET" and path == HEALTH_PATH


def _answered_version(response: httpx.Response) -> object:
    """Return the ``version`` of a health answer, or ``None`` when the answer has none to read."""
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("version") if response.is_success and isinstance(body, dict) else None


class _BaseTransport:
    """Shared transport behavior for sync and async SDK clients.

    Args:
        config: :class:`~cadlag_sdk.client.config.ClientConfig` instance.
    """

    def __init__(self, config: ClientConfig) -> None:
        self._config = config
        self._check_pending = config.check_server_version
        self._check_lock = threading.Lock()

    def _apply_read_timeout(self, read_timeout: float | None, kwargs: dict[str, Any]) -> None:
        """Set a request's timeout from its own value, else its block's; with neither the client's applies."""
        seconds = _CALL_READ_TIMEOUT.get() if read_timeout is None else read_timeout
        if seconds is not None:
            kwargs["timeout"] = _build_timeout(self._config, seconds)

    def _check_timeout(self) -> dict[str, Any]:
        """Return the timeout of the version check's own read: its block's value, as every request of a call has."""
        kwargs: dict[str, Any] = {}
        self._apply_read_timeout(None, kwargs)
        return kwargs

    def _claim_check(self) -> bool:
        """Return whether this request makes the version check, which the client's first request takes for good.

        The lock is released before any network wait, so a request that overlaps the first one neither waits
        for its read nor makes another. An SDK version that names no release leaves nothing to compare.
        """
        with self._check_lock:
            claimed, self._check_pending = self._check_pending, False
        return claimed and _release_line(_sdk_version()) is not None

    def _compare(self, server_version: object) -> None:
        """Warn when the server and the SDK are different releases; the caller's request goes on either way."""
        sdk_version = _sdk_version()
        line = _release_line(server_version)
        if line is None or line == _release_line(sdk_version):
            return
        message = _version_message(str(server_version), sdk_version, line)
        # A warnings filter may turn the warning into an exception.
        with contextlib.suppress(ServerVersionWarning):
            warnings.warn(message, ServerVersionWarning, stacklevel=3)

    def _map_error(self, response: httpx.Response) -> httpx.Response:
        """Raise a typed exception for error status codes."""
        if response.is_success:
            return response

        body: Any = None
        try:
            body = response.json()
        except Exception:
            body = response.text

        status = response.status_code
        if status == 402:
            capability = body.get("capability", "unknown") if isinstance(body, dict) else "unknown"
            docs_url_value = body.get("docs_url", body.get("docs", "")) if isinstance(body, dict) else ""
            docs_url = docs_url_value if isinstance(docs_url_value, str) else ""
            message = body.get("error", "Pro feature required") if isinstance(body, dict) else str(body)
            raise ProFeatureRequiredError(
                message,
                status_code=status,
                response=body,
                capability=capability,
                docs_url=docs_url,
            )
        if status == 404:
            raise NotFoundError("Resource not found", status_code=status, response=body)
        if status == 409:
            detail = body.get("detail") if isinstance(body, dict) else None
            raise ConflictError(detail if isinstance(detail, str) else "Conflict", status_code=status, response=body)
        if status == 422:
            if (
                isinstance(body, dict)
                and body.get("error") == "chain limit exceeded"
                and isinstance(body.get("max_chains"), int)
                and isinstance(body.get("requested"), int)
            ):
                raise ChainLimitExceededError(
                    body.get("detail", "Chain limit exceeded"),
                    status_code=status,
                    response=body,
                    max_chains=body["max_chains"],
                    requested=body["requested"],
                )
            detail = body.get("detail") if isinstance(body, dict) else None
            raise ValidationError(
                detail if isinstance(detail, str) else "Validation error", status_code=status, response=body
            )

        raise CadlagError(f"Unexpected HTTP {status}", status_code=status, response=body)


class SyncTransport(_BaseTransport):
    """Sync HTTP transport with retry + status-code → exception mapping."""

    def __init__(self, config: ClientConfig) -> None:
        super().__init__(config)
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()

    def _get_client(self) -> httpx.Client:
        # Threads that make their first requests together share one HTTP client; no request is sent under the lock.
        with self._client_lock:
            if self._client is None or getattr(self._client, "is_closed", False):
                self._client = httpx.Client(
                    base_url=self._config.base_url,
                    timeout=_build_timeout(self._config),
                )
            return self._client

    def request(
        self,
        method: str,
        path: str,
        *,
        read_timeout: float | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Send a synchronous HTTP request with retry and backoff.

        POST and PATCH are retried only when the request was not sent. ``read_timeout``, when
        given, replaces the configured read timeout for this request only. The client's first request
        also checks the server's version, unless ``check_server_version`` is off.
        """
        if not self._claim_check():
            return self._send(method, path, read_timeout, kwargs)
        if _is_health_read(method, path):
            response = self._send(method, path, read_timeout, kwargs)
            self._compare(_answered_version(response))
            return response
        self._compare(self._read_server_version())
        return self._send(method, path, read_timeout, kwargs)

    def _read_server_version(self) -> object:
        """Read the server's version once, with no retry and no log; ``None`` when the read fails."""
        try:
            return _answered_version(self._get_client().request("GET", HEALTH_PATH, **self._check_timeout()))
        except Exception:
            return None

    def _send(self, method: str, path: str, read_timeout: float | None, kwargs: dict[str, Any]) -> httpx.Response:
        client = self._get_client()
        last_exc: httpx.TransportError | None = None
        self._apply_read_timeout(read_timeout, kwargs)

        for attempt in range(self._config.max_retries + 1):
            if attempt > 0:
                delay = self._config.backoff_factor * (2 ** (attempt - 1))
                time.sleep(delay)

            try:
                response = client.request(method, path, **kwargs)
                return self._map_error(response)
            except _TRANSPORT_ERRORS as exc:
                last_exc = exc
                _log_transport_error(exc, attempt, method, path)
                if not _is_retryable(method, exc):
                    break

        raise _sdk_transport_error(last_exc) from last_exc

    def close(self) -> None:
        """Close the underlying synchronous client."""
        if self._client and not getattr(self._client, "is_closed", False):
            self._client.close()


class AsyncTransport(_BaseTransport):
    """Async HTTP transport with retry + status-code → exception mapping."""

    def __init__(self, config: ClientConfig) -> None:
        super().__init__(config)
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._config.base_url,
                timeout=_build_timeout(self._config),
            )
        return self._client

    async def request(
        self,
        method: str,
        path: str,
        *,
        read_timeout: float | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        """Send an HTTP request with retry and backoff.

        POST and PATCH are retried only when the request was not sent. The client's first request also
        checks the server's version, unless ``check_server_version`` is off.

        Args:
            method: HTTP verb (``"GET"``, ``"POST"``, etc.).
            path: URL path relative to ``base_url``.
            read_timeout: Read timeout in seconds for this request only; the configured
                ``read_timeout`` applies when it is ``None``.
            **kwargs: Forwarded to :meth:`httpx.AsyncClient.request`.

        Returns:
            The :class:`httpx.Response` on success.

        Raises:
            ConnectionError: Network-level failure.
            TimeoutError: Request exceeded configured timeout.
            Various :class:`CadlagError` subclasses on HTTP error statuses.
        """
        if not self._claim_check():
            return await self._send(method, path, read_timeout, kwargs)
        if _is_health_read(method, path):
            response = await self._send(method, path, read_timeout, kwargs)
            self._compare(_answered_version(response))
            return response
        self._compare(await self._read_server_version())
        return await self._send(method, path, read_timeout, kwargs)

    async def _read_server_version(self) -> object:
        """Read the server's version once, with no retry and no log; ``None`` when the read fails."""
        try:
            client = await self._get_client()
            return _answered_version(await client.request("GET", HEALTH_PATH, **self._check_timeout()))
        except Exception:
            return None

    async def _send(self, method: str, path: str, read_timeout: float | None, kwargs: dict[str, Any]) -> httpx.Response:
        client = await self._get_client()
        last_exc: httpx.TransportError | None = None
        self._apply_read_timeout(read_timeout, kwargs)

        for attempt in range(self._config.max_retries + 1):
            if attempt > 0:
                delay = self._config.backoff_factor * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

            try:
                response = await client.request(method, path, **kwargs)
                return self._map_error(response)
            except _TRANSPORT_ERRORS as exc:
                last_exc = exc
                _log_transport_error(exc, attempt, method, path)
                if not _is_retryable(method, exc):
                    break

        # Retries exhausted, or a possibly-sent POST/PATCH failure
        raise _sdk_transport_error(last_exc) from last_exc

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient``."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()


# Backward-compatible alias for the original async transport symbol.
Transport = AsyncTransport
