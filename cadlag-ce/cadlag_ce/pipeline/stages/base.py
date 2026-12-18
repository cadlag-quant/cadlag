# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Shared stage callable protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    from cadlag_ce.pipeline.types import StageResult

ContextT = TypeVar("ContextT", contravariant=True)


class PipelineStage(Protocol[ContextT]):
    """Callable contract for pipeline stage functions."""

    async def __call__(self, context: ContextT) -> StageResult: ...
