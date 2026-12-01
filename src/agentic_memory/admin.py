"""Administrative commands for provisioning and revoking tenant API keys."""

import argparse
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from agentic_memory.api.auth import provision_api_key
from agentic_memory.database import SessionFactory
from agentic_memory.memory.embeddings import (
    EmbeddingProvider,
    close_embedding_provider,
    get_embedding_provider,
)
from agentic_memory.models import APIKey, Memory, MemoryEmbedding


def backfill_embeddings(
    *, provider: EmbeddingProvider, batch_size: int = 100
) -> int:
    """Create missing vectors or replace vectors from an older model in batches."""
    if not 1 <= batch_size <= 500:
        raise ValueError("batch_size must be between 1 and 500")
    updated_count = 0
    while True:
        with SessionFactory() as session:
            rows = session.execute(
                select(Memory.id, Memory.content)
                .outerjoin(MemoryEmbedding, MemoryEmbedding.memory_id == Memory.id)
                .where(
                    MemoryEmbedding.memory_id.is_(None)
                    | (MemoryEmbedding.model != provider.model)
                    | (MemoryEmbedding.dimensions != provider.dimensions)
                )
                .order_by(Memory.created_at, Memory.id)
                .limit(batch_size)
            ).all()
        if not rows:
            return updated_count

        vectors = provider.embed_documents([content for _memory_id, content in rows])
        if len(vectors) != len(rows):
            raise RuntimeError("Embedding provider returned an unexpected result count")
        updated_in_batch = 0
        with SessionFactory.begin() as session:
            for (memory_id, _content), vector in zip(rows, vectors, strict=True):
                memory = session.get(Memory, memory_id)
                if memory is None:
                    continue
                embedding = session.get(MemoryEmbedding, memory_id)
                if embedding is None:
                    embedding = MemoryEmbedding(
                        memory_id=memory_id,
                        tenant_id=memory.tenant_id,
                        model=provider.model,
                        dimensions=provider.dimensions,
                        embedding=vector,
                    )
                    session.add(embedding)
                else:
                    embedding.model = provider.model
                    embedding.dimensions = provider.dimensions
                    embedding.embedding = vector
                updated_in_batch += 1
        updated_count += updated_in_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create-api-key", help="create a tenant API key")
    create.add_argument("--tenant-id", required=True)
    create.add_argument("--name", required=True)
    create.add_argument("--expires-in-days", type=int)

    revoke = commands.add_parser("revoke-api-key", help="revoke a key by its prefix")
    revoke.add_argument("--prefix", required=True)

    backfill = commands.add_parser(
        "backfill-embeddings", help="generate or refresh memory search vectors"
    )
    backfill.add_argument("--batch-size", type=int, default=100)

    args = parser.parse_args()
    if args.command == "create-api-key":
        if args.expires_in_days is not None and args.expires_in_days < 1:
            parser.error("--expires-in-days must be at least 1")
        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=args.expires_in_days)
            if args.expires_in_days is not None
            else None
        )
        with SessionFactory() as session:
            record, key = provision_api_key(
                session,
                tenant_id=args.tenant_id,
                name=args.name,
                expires_at=expires_at,
            )
        print("API key created. Copy it now; the full value is not stored.")
        print(f"Tenant: {record.tenant_id}")
        print(f"Name: {record.name}")
        print(f"Prefix: {record.key_prefix}")
        print(f"Bearer key: {key}")
        return 0

    if args.command == "backfill-embeddings":
        if not 1 <= args.batch_size <= 500:
            parser.error("--batch-size must be between 1 and 500")
        try:
            provider = get_embedding_provider()
            count = backfill_embeddings(provider=provider, batch_size=args.batch_size)
        finally:
            close_embedding_provider()
        print(f"Created or refreshed {count} memory embeddings.")
        return 0

    with SessionFactory.begin() as session:
        record = session.scalar(
            select(APIKey).where(
                APIKey.key_prefix == args.prefix,
                APIKey.revoked_at.is_(None),
            )
        )
        if record is None:
            print("No active API key found for that prefix.")
            return 1
        record.revoked_at = datetime.now(timezone.utc)
        print(f"Revoked key {record.key_prefix} for tenant {record.tenant_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
