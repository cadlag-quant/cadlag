# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.

"""Label set route SDK client."""

from __future__ import annotations

import builtins
from typing import Any, TypeAlias

from cadlag_sdk.client.models.label_sets import (
    LabelSetResponse,
    LabelSetSourceResponse,
    LabelSetVersionResponse,
    LabelVerifyResponse,
)
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/label-sets"
LabelSetResponses: TypeAlias = builtins.list[LabelSetResponse]
LabelSetVersionResponses: TypeAlias = builtins.list[LabelSetVersionResponse]


def _verify_kwargs(read_timeout: float | None) -> dict[str, Any]:
    return {} if read_timeout is None else {"read_timeout": read_timeout}


class LabelSetsClient(_SyncModuleClient):
    """Read label sets, move label set versions to ``STALE`` or ``ARCHIVED``, and verify stored labels."""

    def list(self, limit: int = 50, offset: int = 0) -> LabelSetResponses:
        """List label set definitions, newest first."""
        return self._model_list("GET", f"{_BASE}/", LabelSetResponse, params={"limit": limit, "offset": offset})

    def get(self, definition_id: str) -> LabelSetResponse:
        """Return one label set definition."""
        return self._model("GET", f"{_BASE}/{definition_id}", LabelSetResponse)

    def get_source(self, definition_id: str) -> LabelSetSourceResponse:
        """Return the builder import path and version of a definition, with its stored source text.

        A builder shipped with the platform has no stored source: ``source_sha256`` and
        ``source_text`` are ``None``.
        """
        return self._model("GET", f"{_BASE}/{definition_id}/source", LabelSetSourceResponse)

    def list_versions(
        self,
        definition_id: str | None = None,
        feature_set_version_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> LabelSetVersionResponses:
        """List label set versions, newest first; archived versions only when ``status`` is ``"ARCHIVED"``."""
        return self._model_list(
            "GET",
            f"{_BASE}/versions/",
            LabelSetVersionResponse,
            params=_params(
                definition_id=definition_id,
                feature_set_version_id=feature_set_version_id,
                status=status,
                limit=limit,
                offset=offset,
            ),
        )

    def get_version(self, version_id: str) -> LabelSetVersionResponse:
        """Return one label set version."""
        return self._model("GET", f"{_BASE}/versions/{version_id}", LabelSetVersionResponse)

    def update_status(self, version_id: str, status: str, reason: str = "") -> LabelSetVersionResponse:
        """Mark a materialized version ``"STALE"``, or archive one that is materialized, stale or failed.

        Raises ``ConflictError`` for any other target, and when a model that is not retired
        still lists the version.
        """
        return self._model(
            "PATCH",
            f"{_BASE}/versions/{version_id}/status",
            LabelSetVersionResponse,
            json={"status": status, "reason": reason},
        )

    def verify(self, version_id: str, read_timeout: float | None = None) -> LabelVerifyResponse:
        """Recompute a stored label version with the installed builder and compare it with the stored file.

        The recomputation can take long, so ``read_timeout`` (seconds) replaces the configured read
        timeout for this call. The call changes no status and writes one audit event. It is a POST,
        so a timeout after the request may have been sent is not retried and raises ``TimeoutError``;
        repeating the call is safe. A version with no stored label file, and a replay that fails,
        raise ``ConflictError``.
        """
        return self._model(
            "POST",
            f"{_BASE}/versions/{version_id}/verify",
            LabelVerifyResponse,
            **_verify_kwargs(read_timeout),
        )


class AsyncLabelSetsClient(_AsyncModuleClient):
    """Read label sets, move label set versions to ``STALE`` or ``ARCHIVED``, and verify stored labels."""

    async def list(self, limit: int = 50, offset: int = 0) -> LabelSetResponses:
        """List label set definitions, newest first."""
        return await self._model_list("GET", f"{_BASE}/", LabelSetResponse, params={"limit": limit, "offset": offset})

    async def get(self, definition_id: str) -> LabelSetResponse:
        """Return one label set definition."""
        return await self._model("GET", f"{_BASE}/{definition_id}", LabelSetResponse)

    async def get_source(self, definition_id: str) -> LabelSetSourceResponse:
        """Return the builder import path and version of a definition, with its stored source text.

        A builder shipped with the platform has no stored source: ``source_sha256`` and
        ``source_text`` are ``None``.
        """
        return await self._model("GET", f"{_BASE}/{definition_id}/source", LabelSetSourceResponse)

    async def list_versions(
        self,
        definition_id: str | None = None,
        feature_set_version_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> LabelSetVersionResponses:
        """List label set versions, newest first; archived versions only when ``status`` is ``"ARCHIVED"``."""
        return await self._model_list(
            "GET",
            f"{_BASE}/versions/",
            LabelSetVersionResponse,
            params=_params(
                definition_id=definition_id,
                feature_set_version_id=feature_set_version_id,
                status=status,
                limit=limit,
                offset=offset,
            ),
        )

    async def get_version(self, version_id: str) -> LabelSetVersionResponse:
        """Return one label set version."""
        return await self._model("GET", f"{_BASE}/versions/{version_id}", LabelSetVersionResponse)

    async def update_status(self, version_id: str, status: str, reason: str = "") -> LabelSetVersionResponse:
        """Mark a materialized version ``"STALE"``, or archive one that is materialized, stale or failed.

        Raises ``ConflictError`` for any other target, and when a model that is not retired
        still lists the version.
        """
        return await self._model(
            "PATCH",
            f"{_BASE}/versions/{version_id}/status",
            LabelSetVersionResponse,
            json={"status": status, "reason": reason},
        )

    async def verify(self, version_id: str, read_timeout: float | None = None) -> LabelVerifyResponse:
        """Recompute a stored label version with the installed builder and compare it with the stored file.

        The recomputation can take long, so ``read_timeout`` (seconds) replaces the configured read
        timeout for this call. The call changes no status and writes one audit event. It is a POST,
        so a timeout after the request may have been sent is not retried and raises ``TimeoutError``;
        repeating the call is safe. A version with no stored label file, and a replay that fails,
        raise ``ConflictError``.
        """
        return await self._model(
            "POST",
            f"{_BASE}/versions/{version_id}/verify",
            LabelVerifyResponse,
            **_verify_kwargs(read_timeout),
        )


__all__ = ["AsyncLabelSetsClient", "LabelSetsClient"]
