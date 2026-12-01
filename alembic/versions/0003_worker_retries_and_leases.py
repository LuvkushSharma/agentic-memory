"""Add retry scheduling and expiring worker leases to operations."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_worker_leases"
down_revision: Union[str, None] = "0002_api_keys"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "operations",
        sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "operations",
        sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False),
    )
    op.add_column(
        "operations", sa.Column("next_attempt_at", sa.DateTime(timezone=True))
    )
    op.add_column(
        "operations", sa.Column("lease_expires_at", sa.DateTime(timezone=True))
    )
    op.create_index(
        "ix_operations_status_next_attempt",
        "operations",
        ["status", "next_attempt_at", "created_at"],
    )
    # Old running rows have no lease metadata, so make them claimable immediately.
    op.execute(sa.text("UPDATE operations SET status = 'pending' WHERE status = 'running'"))


def downgrade() -> None:
    op.drop_index("ix_operations_status_next_attempt", table_name="operations")
    op.drop_column("operations", "lease_expires_at")
    op.drop_column("operations", "next_attempt_at")
    op.drop_column("operations", "max_attempts")
    op.drop_column("operations", "attempt_count")
