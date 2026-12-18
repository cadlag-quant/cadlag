# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Collection smoke tests for the acceptance package."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.acceptance


def test_acceptance_package_collects() -> None:
    """The acceptance package should always collect at least one marked test."""
    assert True
