# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Bounded, deterministic broker order-comment token for client-order identity."""

from __future__ import annotations

import base64
import hashlib

__all__ = ["ORDER_COMMENT_MAX_LENGTH", "ORDER_COMMENT_PREFIX", "matches_client_order_id", "order_comment_token"]

# Longest order comment the MT5 terminal accepts (31 characters or more are rejected).
ORDER_COMMENT_MAX_LENGTH = 28
ORDER_COMMENT_PREFIX = "c:"
_DIGEST_BYTES = 10  # 80 bits -> 16 base32 characters without padding


def order_comment_token(client_order_id: str) -> str:
    """Return a short deterministic one-way token of ``client_order_id`` (18 characters)."""
    digest = hashlib.blake2b(client_order_id.encode("utf-8"), digest_size=_DIGEST_BYTES).digest()
    return ORDER_COMMENT_PREFIX + base64.b32encode(digest).decode("ascii").lower()


def matches_client_order_id(candidate: str | None, client_order_id: str) -> bool:
    """Return True when ``candidate`` is ``client_order_id`` or its comment token."""
    if not candidate:
        return False
    return candidate == client_order_id or candidate == order_comment_token(client_order_id)
