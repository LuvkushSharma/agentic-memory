"""Allow Pinecone integrated embedding identity in memory rows."""

from typing import Sequence, Union

from alembic import op

revision: str = "0009_pinecone_integrated_embedding"
down_revision: Union[str, None] = "0008_pinecone_vectors"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("memory_embeddings") as batch_op:
        batch_op.drop_constraint("ck_memory_embeddings_dimensions", type_="check")
        batch_op.create_check_constraint(
            "ck_memory_embeddings_dimensions", "dimensions IN (768, 1024)"
        )


def downgrade() -> None:
    with op.batch_alter_table("memory_embeddings") as batch_op:
        batch_op.drop_constraint("ck_memory_embeddings_dimensions", type_="check")
        batch_op.create_check_constraint(
            "ck_memory_embeddings_dimensions", "dimensions = 768"
        )
