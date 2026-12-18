# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Config route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class ConfigResponse(SDKModel):
    config: dict[str, Any]


class ConfigValueResponse(SDKModel):
    key_path: str
    value: Any


__all__ = ["ConfigResponse", "ConfigValueResponse"]
