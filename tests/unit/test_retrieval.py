from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from agentic_memory.models import MemoryEmbedding


def test_postgresql_semantic_order_uses_cosine_distance_operator() -> None:
    vector = [0.0] * 768
    statement = select(MemoryEmbedding).order_by(
        MemoryEmbedding.embedding.cosine_distance(vector).asc()
    ).limit(10)

    sql = str(statement.compile(dialect=postgresql.dialect()))

    assert " <=> " in sql
    assert " LIMIT " in sql
