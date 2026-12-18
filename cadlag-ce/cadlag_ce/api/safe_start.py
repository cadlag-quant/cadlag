# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Refusal of deployment and session writes while the server runs in safe start."""

from __future__ import annotations

from fastapi import Request  # noqa: TC002 - FastAPI resolves the annotation at runtime

from cadlag_ce.core.exceptions import InvalidStateError

SAFE_START_REFUSAL = (
    "The server runs in safe start, which refuses deployment and session writes. "
    "Restart it without safe start to change a deployment or a session."
)


def refuse_in_safe_start(request: Request) -> None:
    """Refuse the request with a conflict when the server runs in safe start.

    A route takes this as a dependency, so the refusal comes before the handler
    and before every check of the request except the decoding of its JSON body.
    """
    if request.app.state.settings.server.safe_start:
        raise InvalidStateError(SAFE_START_REFUSAL)
