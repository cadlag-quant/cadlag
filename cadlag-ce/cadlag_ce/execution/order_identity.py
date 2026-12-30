# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Deterministic client-order identity helpers for live and paper execution."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

__all__ = ["ClientOrderIdentity", "build_client_order_id", "parse_client_order_id"]

# An ID built before v1.2.0 ends with this fourth part; it is read and never written.
_OLD_FORM_ENDING = "20260517"


@dataclass(frozen=True)
class ClientOrderIdentity:
    """Parsed Cadlag client-order identity components."""

    session_id: UUID
    chain_id: str
    sequence: int


def build_client_order_id(session_id: UUID | str, chain_id: str, sequence: int) -> str:
    """Build the deterministic client-order idempotency key, ``{session_id}:{chain_id}:{sequence}``."""
    normalized_session_id = UUID(str(session_id))
    normalized_chain_id = chain_id.strip()
    if not normalized_chain_id or ":" in normalized_chain_id:
        raise ValueError("chain_id must be non-empty and must not contain ':'")
    if sequence <= 0:
        raise ValueError("sequence must be positive")
    return f"{normalized_session_id}:{normalized_chain_id}:{sequence}"


def parse_client_order_id(client_order_id: str) -> ClientOrderIdentity | None:
    """Parse a Cadlag client-order id, returning None for malformed values.

    An id that an earlier version built, with ``:20260517`` at the end, reads as the same identity without it.
    """
    parts = client_order_id.split(":")
    if len(parts) == 4 and parts[3] == _OLD_FORM_ENDING:
        del parts[3]
    if len(parts) != 3:
        return None

    session_raw, chain_id, sequence_raw = parts
    try:
        identity = ClientOrderIdentity(session_id=UUID(session_raw), chain_id=chain_id, sequence=int(sequence_raw))
        built = build_client_order_id(identity.session_id, identity.chain_id, identity.sequence)
    except ValueError:
        return None

    # UUID() and int() read more than the builder writes ("1_0" is 10), so only the text it writes is an identity.
    return identity if built == ":".join(parts) else None
