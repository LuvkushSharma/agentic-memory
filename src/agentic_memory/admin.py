"""Administrative commands for provisioning and revoking tenant API keys."""

import argparse
import re
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from agentic_memory.api.auth import provision_api_key
from agentic_memory.database import SessionFactory
from agentic_memory.memory.embeddings import (
    EmbeddingProvider,
    close_embedding_provider,
    get_embedding_provider,
)
from agentic_memory.models import APIKey, Episode, Memory, MemoryEmbedding, TenantLLMProfile
from agentic_memory.memory.vector_store import (
    delete_vectors,
    get_vector_store_provider,
    metadata_for_memory,
    upsert_vectors,
)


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
        pinecone = get_vector_store_provider() == "pinecone"
        if pinecone:
            with SessionFactory() as session:
                memories = {memory.id: memory for memory in session.scalars(
                    select(Memory).where(Memory.id.in_([memory_id for memory_id, _ in rows]))
                )}
            grouped: dict[str, list[tuple[Memory, list[float]]]] = {}
            for (memory_id, _content), vector in zip(rows, vectors, strict=True):
                memory = memories.get(memory_id)
                if memory is not None:
                    grouped.setdefault(memory.tenant_id, []).append((memory, vector))
            for tenant_id, items in grouped.items():
                upsert_vectors(
                    tenant_id=tenant_id,
                    records=[
                        {"id": memory.id, "metadata": metadata_for_memory(memory, provider.model)}
                        for memory, _vector in items
                    ],
                    vectors=[vector for _memory, vector in items],
                )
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
                        embedding=None if pinecone else vector,
                    )
                    session.add(embedding)
                else:
                    embedding.model = provider.model
                    embedding.dimensions = provider.dimensions
                    embedding.embedding = None if pinecone else vector
                updated_in_batch += 1
        updated_count += updated_in_batch


def purge_expired_episodes(
    *, batch_size: int = 500, session_factory: sessionmaker[Session] = SessionFactory
) -> int:
    """Permanently remove expired episodes and memories derived from them."""
    if not 1 <= batch_size <= 5_000:
        raise ValueError("batch_size must be between 1 and 5000")
    removed = 0
    while True:
        with session_factory() as session:
            episode_ids = list(
                session.scalars(
                    select(Episode.id)
                    .where(
                        Episode.expires_at.is_not(None),
                        Episode.expires_at <= datetime.now(timezone.utc),
                    )
                    .order_by(Episode.expires_at, Episode.id)
                    .limit(batch_size)
                )
            )
        if not episode_ids:
            return removed
        with session_factory() as session:
            memories = session.execute(
                select(Memory.id, Memory.tenant_id).where(Memory.episode_id.in_(episode_ids))
            ).all()
        by_tenant: dict[str, list[str]] = {}
        for memory_id, tenant_id in memories:
            by_tenant.setdefault(tenant_id, []).append(memory_id)
        for tenant_id, memory_ids in by_tenant.items():
            delete_vectors(tenant_id=tenant_id, memory_ids=memory_ids)
        with session_factory.begin() as session:
            session.execute(delete(Memory).where(Memory.episode_id.in_(episode_ids)))
            result = session.execute(delete(Episode).where(Episode.id.in_(episode_ids)))
            removed += max(result.rowcount or 0, 0)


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

    purge = commands.add_parser(
        "purge-expired-episodes",
        help="permanently delete expired episodes and their derived memories",
    )
    purge.add_argument("--batch-size", type=int, default=500)

    set_profile = commands.add_parser(
        "set-llm-profile", help="set a tenant's extraction provider and model"
    )
    set_profile.add_argument("--tenant-id", required=True)
    set_profile.add_argument("--provider", choices=["google", "openrouter"], required=True)
    set_profile.add_argument("--model", required=True)
    set_profile.add_argument(
        "--credential-env-name",
        required=True,
        help="Name of an operator-provisioned environment secret; the value is never stored",
    )

    delete_profile = commands.add_parser(
        "delete-llm-profile", help="remove a tenant's extraction profile"
    )
    delete_profile.add_argument("--tenant-id", required=True)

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

    if args.command == "purge-expired-episodes":
        if not 1 <= args.batch_size <= 5_000:
            parser.error("--batch-size must be between 1 and 5000")
        count = purge_expired_episodes(batch_size=args.batch_size)
        print(f"Deleted {count} expired episodes and their derived memories.")
        return 0

    if args.command == "set-llm-profile":
        expected_prefix = (
            "TENANT_GEMINI_" if args.provider == "google" else "TENANT_OPENROUTER_"
        )
        if not args.credential_env_name.startswith(expected_prefix):
            parser.error(
                f"--credential-env-name must start with {expected_prefix}"
            )
        if re.fullmatch(r"[A-Z][A-Z0-9_]{0,127}", args.credential_env_name) is None:
            parser.error("--credential-env-name must be a valid uppercase environment name")
        if not args.model.strip():
            parser.error("--model cannot be blank")
        with SessionFactory.begin() as session:
            record = session.get(TenantLLMProfile, args.tenant_id)
            if record is None:
                record = TenantLLMProfile(
                    tenant_id=args.tenant_id,
                    provider=args.provider,
                    model=args.model.strip(),
                    credential_env_name=args.credential_env_name,
                )
                session.add(record)
            else:
                record.provider = args.provider
                record.model = args.model.strip()
                record.credential_env_name = args.credential_env_name
        print(
            f"Updated extraction profile for tenant {args.tenant_id}: "
            f"{args.provider}/{args.model.strip()} using secret reference "
            f"{args.credential_env_name}. No credential value was stored."
        )
        return 0

    if args.command == "delete-llm-profile":
        with SessionFactory.begin() as session:
            record = session.get(TenantLLMProfile, args.tenant_id)
            if record is None:
                print(f"No extraction profile found for tenant {args.tenant_id}.")
                return 1
            session.delete(record)
        print(f"Removed extraction profile for tenant {args.tenant_id}.")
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
