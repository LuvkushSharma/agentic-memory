"""Move hosted semantic vectors out of pgvector and into Pinecone."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0008_pinecone_vectors"
down_revision: Union[str, None] = "0007_operation_cancellation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Old vectors are deliberately discarded. Memory text remains in the SQL
    # store and can be re-embedded with `agentic-memory backfill-embeddings`.
    op.drop_table("memory_embeddings")
    op.create_table(
        "memory_embeddings",
        sa.Column("memory_id", sa.String(length=36), nullable=False),
        sa.Column("tenant_id", sa.String(length=128), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("dimensions = 768", name="ck_memory_embeddings_dimensions"),
        sa.ForeignKeyConstraint(["memory_id"], ["memories.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("memory_id"),
    )
    op.create_index("ix_memory_embeddings_tenant", "memory_embeddings", ["tenant_id"])


def downgrade() -> None:
    op.drop_index("ix_memory_embeddings_tenant", table_name="memory_embeddings")
    op.drop_table("memory_embeddings")
    # Restoring the old pgvector schema would require the vector extension;
    # intentionally leave the old schema out of downgrade to avoid silent data loss.
