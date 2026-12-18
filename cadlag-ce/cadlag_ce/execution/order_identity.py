# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Deterministic client-order identity helpers for live and paper execution."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

__all__ = [
    "CADLAG_MAGIC_NUMBER",
    "ClientOrderIdentity",
    "build_client_order_id",
    "extract_magic_number",
    "parse_client_order_id",
]


CADLAG_MAGIC_NUMBER = 20260517


@dataclass(frozen=True)
class ClientOrderIdentity:
    """Parsed Cadlag client-order identity components."""

    session_id: UUID
    chain_id: str
    sequence: int
    magic_number: int


def build_client_order_id(session_id: UUID | str, chain_id: str, sequence: int) -> str:
    """Build the deterministic client-order idempotency key."""
    normalized_session_id = UUID(str(session_id))
    normalized_chain_id = chain_id.strip()
    if not normalized_chain_id or ":" in normalized_chain_id:
        raise ValueError("chain_id must be non-empty and must not contain ':'")
    if sequence <= 0:
        raise ValueError("sequence must be positive")
    return f"{normalized_session_id}:{normalized_chain_id}:{sequence}:{CADLAG_MAGIC_NUMBER}"


def parse_client_order_id(client_order_id: str) -> ClientOrderIdentity | None:
    """Parse a Cadlag client-order id, returning None for malformed values."""
    parts = client_order_id.split(":")
    if len(parts) != 4:
        return None

    session_raw, chain_id, sequence_raw, magic_raw = parts
    if not chain_id:
        return None

    try:
        session_id = UUID(session_raw)
        sequence = int(sequence_raw)
        magic_number = int(magic_raw)
    except ValueError:
        return None

    if sequence <= 0 or magic_number != CADLAG_MAGIC_NUMBER:
        return None

    return ClientOrderIdentity(
        session_id=session_id,
        chain_id=chain_id,
        sequence=sequence,
        magic_number=magic_number,
    )


def extract_magic_number(client_order_id: str | None) -> int | None:
    """Return the magic-number suffix from a client-order id when parseable."""
    if not client_order_id:
        return None
    parts = client_order_id.split(":")
    if not parts:
        return None
    try:
        return int(parts[-1])
    except ValueError:
        return None
