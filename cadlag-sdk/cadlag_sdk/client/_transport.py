# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""HTTP transport layers with shared retry and error mapping.

Provides sync and async transports that share timeout construction and
platform HTTP status-code → SDK exception mapping semantics.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

import httpx
import structlog

if TYPE_CHECKING:
    from cadlag_sdk.client.config import ClientConfig

from cadlag_sdk.client.exceptions import (
    CadlagError,
    ChainLimitExceededError,
    ConflictError,
    ConnectionError,
    NotFoundError,
    ProFeatureRequiredError,
    TimeoutError,
    ValidationError,
)

logger = structlog.get_logger(__name__)

# Methods whose repetition has no additional effect on the server.
_IDEMPOTENT_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})

# Failures raised before any request data left the client.
_NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

# Transport failures the retry loop handles; HTTP responses are never retried.
_TRANSPORT_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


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


class _BaseTransport:
    """Shared transport behavior for sync and async SDK clients.

    Args:
        config: :class:`~cadlag_sdk.client.config.ClientConfig` instance.
    """

    def __init__(self, config: ClientConfig) -> None:
        self._config = config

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

    def _get_client(self) -> httpx.Client:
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
        given, replaces the configured read timeout for this request only.
        """
        client = self._get_client()
        last_exc: httpx.TransportError | None = None
        if read_timeout is not None:
            kwargs["timeout"] = _build_timeout(self._config, read_timeout)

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

        POST and PATCH are retried only when the request was not sent.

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
        client = await self._get_client()
        last_exc: httpx.TransportError | None = None
        if read_timeout is not None:
            kwargs["timeout"] = _build_timeout(self._config, read_timeout)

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
