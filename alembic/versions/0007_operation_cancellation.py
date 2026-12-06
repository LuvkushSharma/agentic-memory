"""Allow pending extraction operations to be cancelled."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0007_operation_cancellation"
down_revision: Union[str, None] = "0006_episode_idempotency"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("operations") as batch_op:
        batch_op.drop_constraint("ck_operations_status", type_="check")
        batch_op.create_check_constraint(
            "ck_operations_status",
            "status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')",
        )


def downgrade() -> None:
    with op.batch_alter_table("operations") as batch_op:
        batch_op.drop_constraint("ck_operations_status", type_="check")
        batch_op.create_check_constraint(
            "ck_operations_status",
            "status IN ('pending', 'running', 'succeeded', 'failed')",
        )
