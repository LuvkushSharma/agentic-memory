"""Store per-tenant extraction model selection and secret reference."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005_tenant_model_profiles"
down_revision: Union[str, None] = "0004_semantic_embeddings"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "tenant_llm_profiles",
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("credential_env_name", sa.String(length=128), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "provider IN ('google', 'openrouter')",
            name="ck_tenant_llm_profiles_provider",
        ),
        sa.PrimaryKeyConstraint("tenant_id"),
    )


def downgrade() -> None:
    op.drop_table("tenant_llm_profiles")
