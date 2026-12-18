# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for SDK chain-limit error mapping."""

from __future__ import annotations

import json

import httpx
import pytest

from cadlag_sdk.client._transport import SyncTransport
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.exceptions import ChainLimitExceededError, ValidationError


def _response(body: dict[str, object]) -> httpx.Response:
    return httpx.Response(
        422,
        content=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )


def test_structured_chain_limit_422_maps_to_chain_limit_error() -> None:
    transport = SyncTransport(ClientConfig())

    with pytest.raises(ChainLimitExceededError) as exc_info:
        transport._map_error(
            _response(
                {
                    "error": "chain limit exceeded",
                    "detail": "too many chains",
                    "max_chains": 2,
                    "requested": 3,
                },
            ),
        )

    assert exc_info.value.max_chains == 2
    assert exc_info.value.requested == 3


def test_other_422_maps_to_validation_error() -> None:
    transport = SyncTransport(ClientConfig())

    with pytest.raises(ValidationError):
        transport._map_error(_response({"detail": "field required"}))


def test_chain_limit_error_exports_max_chains_and_requested() -> None:
    error = ChainLimitExceededError("too many chains", max_chains=2, requested=3)

    assert error.max_chains == 2
    assert error.requested == 3
