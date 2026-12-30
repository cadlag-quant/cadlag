# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Client configuration model."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ClientConfig(BaseModel):
    """Configuration for :class:`~cadlag_sdk.client.client.CadlagClient`.

    All fields have defaults suitable for a local development setup. With ``check_server_version``
    on, a client compares the server's version with the SDK's on its first request and gives one
    :class:`~cadlag_sdk.client.exceptions.ServerVersionWarning` when they are different releases.
    """

    base_url: str = "http://localhost:8000"
    max_retries: int = Field(default=3, ge=0)
    backoff_factor: float = Field(default=0.5, ge=0.0)
    connect_timeout: float = Field(default=5.0, gt=0.0)
    read_timeout: float = Field(default=30.0, gt=0.0)
    write_timeout: float = Field(default=10.0, gt=0.0)
    check_server_version: bool = True

    @field_validator("base_url")
    @classmethod
    def strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")
