# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Failure diagnostics: the stored reason of a failed version and of a stopped or paused live run.

Revision ID: 121
Revises: 120
Create Date: 2026-12-28
"""

# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "121"
down_revision: str | None = "120"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLES = ("feature_set_versions", "label_set_versions", "live_deployments", "live_sessions")


def upgrade() -> None:
    """Add a nullable ``status_reason`` to the four tables.

    Every saved row keeps a null reason, because the cause of an old failure is not known.
    """

    for table in _TABLES:
        op.execute(f"ALTER TABLE {table} ADD COLUMN status_reason TEXT")


def downgrade() -> None:
    """Drop the four columns, and with them every stored reason."""
    for table in reversed(_TABLES):
        op.execute(f"ALTER TABLE {table} DROP COLUMN status_reason")
