# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Order durability: order metadata, the UNRESOLVED order status and the financing of a fill.

Revision ID: 120
Revises: 110
Create Date: 2026-12-27
"""

# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "120"
down_revision: str | None = "110"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Replace orders.magic_number by orders.broker_metadata, admit UNRESOLVED and add fills.financing_fee.

    A magic number that is set is kept as ``{"magic_number": <value>}``. No value of a saved fill changes.
    """

    op.execute("ALTER TABLE orders ADD COLUMN broker_metadata JSONB")
    op.execute(
        "UPDATE orders SET broker_metadata = jsonb_build_object('magic_number', magic_number) "
        "WHERE magic_number IS NOT NULL"
    )
    op.execute("ALTER TABLE orders DROP COLUMN magic_number")
    op.execute("ALTER TABLE orders DROP CONSTRAINT orders_status_check")
    op.execute(
        "ALTER TABLE orders ADD CONSTRAINT orders_status_check CHECK (status IN "
        "('PENDING','SUBMITTED','PARTIALLY_FILLED','FILLED','CANCELLED','REJECTED','EXPIRED','UNRESOLVED'))"
    )
    op.execute("ALTER TABLE fills ADD COLUMN financing_fee DOUBLE PRECISION DEFAULT 0")


def downgrade() -> None:
    """Restore the columns and the status check of revision 110.

    It drops every financing fee and every ``broker_metadata`` key but ``magic_number``, and it fails, changing
    nothing, while an order is UNRESOLVED.
    """
    op.execute("ALTER TABLE fills DROP COLUMN financing_fee")
    op.execute("ALTER TABLE orders DROP CONSTRAINT orders_status_check")
    op.execute(
        "ALTER TABLE orders ADD CONSTRAINT orders_status_check CHECK (status IN "
        "('PENDING','SUBMITTED','PARTIALLY_FILLED','FILLED','CANCELLED','REJECTED','EXPIRED'))"
    )
    op.execute("ALTER TABLE orders ADD COLUMN magic_number BIGINT")
    op.execute(
        "UPDATE orders SET magic_number = (broker_metadata->>'magic_number')::bigint "
        "WHERE broker_metadata ? 'magic_number'"
    )
    op.execute("ALTER TABLE orders DROP COLUMN broker_metadata")
