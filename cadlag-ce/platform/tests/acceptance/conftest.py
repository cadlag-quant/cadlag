# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Fixtures for SDK-driven acceptance tests against a running platform."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from cadlag_sdk import CadlagClient
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.exceptions import CadlagError, TimeoutError
from cadlag_sdk.client.exceptions import ConnectionError as SDKConnectionError

ACCEPTANCE_BASE_URL_ENV = "CADLAG_ACCEPTANCE_BASE_URL"
_DEFAULT_READ_TIMEOUT_SECONDS = 120.0


@pytest.fixture(scope="session")
def acceptance_base_url() -> str:
    """Return the configured platform URL for acceptance tests."""
    return os.environ.get(ACCEPTANCE_BASE_URL_ENV, "").rstrip("/")


@pytest.fixture(scope="session")
def acceptance_client_config(acceptance_base_url: str) -> ClientConfig:
    """Build an SDK client config for long-running acceptance calls."""
    if not acceptance_base_url:
        pytest.skip(f"Set {ACCEPTANCE_BASE_URL_ENV} to run acceptance tests against a platform API")
    return ClientConfig(
        base_url=acceptance_base_url,
        max_retries=0,
        read_timeout=_DEFAULT_READ_TIMEOUT_SECONDS,
    )


@pytest.fixture
def acceptance_client(acceptance_client_config: ClientConfig) -> Iterator[CadlagClient]:
    """Yield a sync SDK client for acceptance scenarios."""
    with CadlagClient(config=acceptance_client_config) as client:
        yield client


@pytest.fixture
def require_acceptance_api(acceptance_client: CadlagClient) -> Callable[[], dict[str, Any]]:
    """Return a callable that skips when the configured platform is unavailable."""

    def _require() -> dict[str, Any]:
        try:
            return acceptance_client.health()
        except (SDKConnectionError, TimeoutError) as exc:
            pytest.skip(f"Acceptance platform is not reachable: {exc}")
        except CadlagError as exc:
            pytest.skip(f"Acceptance platform health check failed: {exc}")

    return _require


@pytest.fixture(scope="session")
def starter_asset_names() -> dict[str, tuple[str, ...]]:
    """Return the public Starter asset names used by acceptance scenarios."""
    from cadlag_starter.models import list_models
    from cadlag_starter.strategies import list_strategies

    return {
        "feature_recipes": ("sma_rsi",),
        "model_frameworks": ("tensorflow", "pytorch"),
        "models": tuple(sorted(model["name"] for model in list_models())),
        "strategies": tuple(sorted(strategy["name"] for strategy in list_strategies())),
        "trainers": ("tensorflow_basic", "pytorch_basic"),
    }
