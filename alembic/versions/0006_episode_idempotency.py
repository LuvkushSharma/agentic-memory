"""Make episode submissions safely repeatable per tenant."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006_episode_idempotency"
down_revision: Union[str, None] = "0005_tenant_model_profiles"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("episodes", sa.Column("idempotency_key", sa.String(length=128), nullable=True))
    op.add_column("episodes", sa.Column("request_hash", sa.String(length=64), nullable=True))
    op.create_index(
        "uq_episodes_tenant_idempotency",
        "episodes",
        ["tenant_id", "idempotency_key"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_episodes_tenant_idempotency", table_name="episodes")
    op.drop_column("episodes", "request_hash")
    op.drop_column("episodes", "idempotency_key")
