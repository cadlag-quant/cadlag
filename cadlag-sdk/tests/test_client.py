# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for Group 3: SDK client stub + exceptions."""

from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError as PydanticValidationError

from cadlag_sdk.client._transport import AsyncTransport, SyncTransport, Transport
from cadlag_sdk.client.client import AsyncCadlagClient, CadlagClient
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.exceptions import (
    BacktestFailedError,
    CadlagError,
    ChainLimitExceededError,
    ConflictError,
    ConnectionError,
    NotFoundError,
    PipelineFailedError,
    ProFeatureRequiredError,
    TimeoutError,
    ValidationError,
)

# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


def test_all_errors_inherit_cadlag_error() -> None:
    for cls in [
        ConnectionError,
        TimeoutError,
        ValidationError,
        NotFoundError,
        BacktestFailedError,
        ChainLimitExceededError,
        PipelineFailedError,
        ProFeatureRequiredError,
    ]:
        assert issubclass(cls, CadlagError)


def test_cadlag_error_stores_status_code() -> None:
    err = CadlagError("boom", status_code=500, response={"detail": "oops"})
    assert err.status_code == 500
    assert err.response == {"detail": "oops"}


def test_pro_feature_required_error() -> None:
    err = ProFeatureRequiredError(
        "Pro only",
        status_code=402,
        capability="live_multi_chain",
        docs_url="https://cadlag-quant.com",
    )
    assert err.status_code == 402
    assert err.capability == "live_multi_chain"
    assert err.docs_url == "https://cadlag-quant.com"
    assert isinstance(err, CadlagError)


# ---------------------------------------------------------------------------
# ClientConfig
# ---------------------------------------------------------------------------


def test_client_config_defaults() -> None:
    cfg = ClientConfig()
    assert cfg.base_url == "http://localhost:8000"
    assert cfg.max_retries == 3
    assert cfg.backoff_factor == 0.5


def test_client_config_strips_trailing_slash() -> None:
    cfg = ClientConfig(base_url="http://localhost:8000/")
    assert cfg.base_url == "http://localhost:8000"


def test_client_config_custom() -> None:
    cfg = ClientConfig(base_url="http://example.com", max_retries=5)
    assert cfg.max_retries == 5


def test_client_config_invalid_max_retries() -> None:
    with pytest.raises(PydanticValidationError):
        ClientConfig(max_retries=-1)


# ---------------------------------------------------------------------------
# Transport — error mapping (no real network required)
# ---------------------------------------------------------------------------


def _make_response(status_code: int, body: dict[str, object] | None = None) -> httpx.Response:
    import json

    content = json.dumps(body or {}).encode()
    return httpx.Response(status_code, content=content, headers={"content-type": "application/json"})


def test_transport_map_error_success_passthrough() -> None:
    cfg = ClientConfig()
    transport = SyncTransport(cfg)
    resp = _make_response(200, {"status": "ok"})
    assert transport._map_error(resp) is resp


def test_transport_map_error_402_raises_pro_feature() -> None:
    cfg = ClientConfig()
    transport = SyncTransport(cfg)
    resp = _make_response(
        402,
        {
            "error": "Pro required",
            "capability": "live_multi_chain",
            "docs_url": "https://cadlag-quant.com",
        },
    )
    with pytest.raises(ProFeatureRequiredError) as exc_info:
        transport._map_error(resp)
    assert exc_info.value.capability == "live_multi_chain"
    assert exc_info.value.docs_url == "https://cadlag-quant.com"


def test_transport_map_error_404_raises_not_found() -> None:
    cfg = ClientConfig()
    transport = SyncTransport(cfg)
    resp = _make_response(404, {})
    with pytest.raises(NotFoundError):
        transport._map_error(resp)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            {"error": "Conflict", "detail": "Label set 'ret_1' already exists; differing fields: params."},
            "Label set 'ret_1' already exists; differing fields: params.",
        ),
        ({"error": "Conflict", "detail": ["not", "a", "string"]}, "Conflict"),
        ({"error": "Conflict"}, "Conflict"),
        ({}, "Conflict"),
    ],
)
def test_transport_map_error_409_raises_conflict(body: dict[str, object], message: str) -> None:
    cfg = ClientConfig()
    transport = SyncTransport(cfg)
    resp = _make_response(409, body)
    with pytest.raises(ConflictError) as exc_info:
        transport._map_error(resp)
    assert str(exc_info.value) == message
    assert exc_info.value.status_code == 409
    assert exc_info.value.response == body


def test_transport_map_error_409_with_a_text_body_raises_conflict() -> None:
    transport = AsyncTransport(ClientConfig())
    resp = httpx.Response(409, content=b"conflict", headers={"content-type": "text/plain"})
    with pytest.raises(ConflictError) as exc_info:
        transport._map_error(resp)
    assert str(exc_info.value) == "Conflict"
    assert exc_info.value.response == "conflict"


def test_conflict_error_is_a_cadlag_error() -> None:
    err = ConflictError("duplicate", status_code=409, response={"detail": "duplicate"})
    assert isinstance(err, CadlagError)
    assert not isinstance(err, (ValidationError, NotFoundError))
    assert err.status_code == 409
    with pytest.raises(CadlagError):
        raise err


def test_transport_map_error_422_raises_validation() -> None:
    cfg = ClientConfig()
    transport = SyncTransport(cfg)
    resp = _make_response(422, {"detail": "field required"})
    with pytest.raises(ValidationError):
        transport._map_error(resp)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            {"detail": "strategy version 1 trades values that differ from validated run 2; send revision 3."},
            "strategy version 1 trades values that differ from validated run 2; send revision 3.",
        ),
        ({"detail": [{"loc": ["body", "mode"], "msg": "field required", "type": "missing"}]}, "Validation error"),
        ({"error": "Unprocessable"}, "Validation error"),
        ({}, "Validation error"),
    ],
)
def test_transport_map_error_422_message_is_the_string_detail(body: dict[str, object], message: str) -> None:
    transport = SyncTransport(ClientConfig())
    resp = _make_response(422, body)
    with pytest.raises(ValidationError) as exc_info:
        transport._map_error(resp)
    assert str(exc_info.value) == message
    assert exc_info.value.status_code == 422
    assert exc_info.value.response == body


def test_transport_map_error_422_with_a_text_body_raises_validation_error() -> None:
    transport = AsyncTransport(ClientConfig())
    resp = httpx.Response(422, content=b"unprocessable", headers={"content-type": "text/plain"})
    with pytest.raises(ValidationError) as exc_info:
        transport._map_error(resp)
    assert str(exc_info.value) == "Validation error"
    assert exc_info.value.response == "unprocessable"


def test_transport_map_error_500_raises_cadlag_error() -> None:
    cfg = ClientConfig()
    transport = SyncTransport(cfg)
    resp = _make_response(500, {})
    with pytest.raises(CadlagError) as exc_info:
        transport._map_error(resp)
    assert exc_info.value.status_code == 500


def test_transport_alias_points_to_async_transport() -> None:
    assert Transport is AsyncTransport


# ---------------------------------------------------------------------------
# CadlagClient — construction and health (mocked)
# ---------------------------------------------------------------------------


def test_sync_client_health_success() -> None:
    """Mock the sync transport to simulate a healthy platform response."""
    import json
    from unittest.mock import Mock, patch

    mock_resp = httpx.Response(
        200,
        content=json.dumps({"status": "healthy", "version": "1.0.0"}).encode(),
        headers={"content-type": "application/json"},
    )
    with patch.object(SyncTransport, "request", new=Mock(return_value=mock_resp)):
        client = CadlagClient(base_url="http://localhost:8000")
        result = client.health()
        assert result["status"] == "healthy"
        assert result["version"] == "1.0.0"


def test_sync_client_context_manager() -> None:
    from unittest.mock import Mock, patch

    with patch.object(SyncTransport, "close", new=Mock()) as mock_close:
        with CadlagClient() as client:
            assert isinstance(client, CadlagClient)
        mock_close.assert_called_once()


@pytest.mark.asyncio
async def test_async_client_health_success() -> None:
    """Mock the async transport to simulate a healthy platform response."""
    import json
    from unittest.mock import AsyncMock, patch

    mock_resp = httpx.Response(
        200,
        content=json.dumps({"status": "healthy", "version": "1.0.0"}).encode(),
        headers={"content-type": "application/json"},
    )
    with patch.object(AsyncTransport, "request", new_callable=AsyncMock, return_value=mock_resp):
        client = AsyncCadlagClient(base_url="http://localhost:8000")
        result = await client.health()
        assert result["status"] == "healthy"
        assert result["version"] == "1.0.0"


@pytest.mark.asyncio
async def test_async_client_context_manager() -> None:
    from unittest.mock import AsyncMock, patch

    with patch.object(AsyncTransport, "aclose", new_callable=AsyncMock) as mock_close:
        async with AsyncCadlagClient() as client:
            assert isinstance(client, AsyncCadlagClient)
        mock_close.assert_called_once()
