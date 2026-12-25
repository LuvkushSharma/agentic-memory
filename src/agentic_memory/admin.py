"""Administrative commands for provisioning and revoking tenant API keys."""

import argparse
import os
import re
from datetime import datetime, timedelta, timezone

from agentic_memory.api.auth import provision_api_key
from agentic_memory.database import SessionFactory
from agentic_memory.persistence import PersistenceRepository, SQLAlchemyRepository, get_repository
from agentic_memory.memory.embeddings import (
    EmbeddingProvider,
    close_embedding_provider,
    get_embedding_provider,
)
from agentic_memory.models import APIKey, Episode, Memory, MemoryEmbedding, Operation, TenantLLMProfile
from agentic_memory.memory.vector_store import (
    delete_vectors,
    get_embedding_identity,
    get_vector_store_provider,
    metadata_for_memory,
    upsert_documents,
)


def backfill_embeddings(
    *, provider: EmbeddingProvider | None = None, batch_size: int = 100,
    repository: PersistenceRepository | None = None,
) -> int:
    """Create missing vectors or replace vectors from an older model in batches."""
    if not 1 <= batch_size <= 500:
        raise ValueError("batch_size must be between 1 and 500")
    repository = repository or (SQLAlchemyRepository(SessionFactory) if os.getenv("PERSISTENCE_PROVIDER", "sqlalchemy").strip().casefold() != "mongodb" else get_repository())
    memories = repository.find_many(Memory, sort=("created_at", 1))
    pinecone = get_vector_store_provider() == "pinecone"
    if not pinecone and provider is None:
        raise ValueError("An embedding provider is required for local vector storage")
    model, dimensions = get_embedding_identity() if pinecone else (provider.model, provider.dimensions)
    embedding_by_id = {row.memory_id: row for row in repository.find_many(MemoryEmbedding)}
    stale = [row for row in memories if (embedding_by_id.get(row.id) is None or embedding_by_id[row.id].model != model or embedding_by_id[row.id].dimensions != dimensions)]
    updated_count = 0
    for start in range(0, len(stale), batch_size):
        rows = stale[start:start + batch_size]
        if pinecone:
            vectors = [None] * len(rows)
        else:
            assert provider is not None
            vectors = provider.embed_documents([row.content for row in rows])
        if len(vectors) != len(rows):
            raise RuntimeError("Embedding provider returned an unexpected result count")
        if pinecone:
            grouped: dict[str, list[Memory]] = {}
            for memory in rows:
                grouped.setdefault(memory.tenant_id, []).append(memory)
            for tenant_id, items in grouped.items():
                upsert_documents(
                    tenant_id=tenant_id,
                    records=[
                        {"id": memory.id, "content": memory.content, "metadata": metadata_for_memory(memory, model)}
                        for memory in items
                    ],
                )
        for memory, vector in zip(rows, vectors, strict=True):
            embedding = embedding_by_id.get(memory.id)
            if embedding is None:
                embedding = MemoryEmbedding(memory_id=memory.id, tenant_id=memory.tenant_id, model=model, dimensions=dimensions, embedding=vector)
                repository.insert_many([embedding])
            else:
                repository.update_one(MemoryEmbedding, {"memory_id": memory.id}, {"model": model, "dimensions": dimensions, "embedding": vector})
            updated_count += 1
    return updated_count


def purge_expired_episodes(
    *, batch_size: int = 500, repository: PersistenceRepository | None = None,
    session_factory=None,
) -> int:
    """Permanently remove expired episodes and memories derived from them."""
    if not 1 <= batch_size <= 5_000:
        raise ValueError("batch_size must be between 1 and 5000")
    repository = repository or (SQLAlchemyRepository(session_factory or SessionFactory) if session_factory is not None or os.getenv("PERSISTENCE_PROVIDER", "sqlalchemy").strip().casefold() != "mongodb" else get_repository())
    expired = repository.find_many(Episode, {"expires_at": {"$exists": True, "$lte": datetime.now(timezone.utc)}}, sort=("expires_at", 1))
    removed = 0
    for start in range(0, len(expired), batch_size):
        episodes = expired[start:start + batch_size]
        episode_ids = [episode.id for episode in episodes]
        memories = repository.find_many(Memory, {"episode_id": {"$in": episode_ids}})
        by_tenant: dict[str, list[str]] = {}
        for memory in memories:
            by_tenant.setdefault(memory.tenant_id, []).append(memory.id)
        for tenant_id, memory_ids in by_tenant.items():
            delete_vectors(tenant_id=tenant_id, memory_ids=memory_ids)
        if episode_ids:
            repository.delete_many(MemoryEmbedding, {"memory_id": {"$in": [memory.id for memory in memories]}})
            repository.delete_many(Memory, {"episode_id": {"$in": episode_ids}})
            repository.delete_many(Operation, {"episode_id": {"$in": episode_ids}})
            repository.delete_many(Episode, {"id": {"$in": episode_ids}})
            removed += len(episode_ids)
    return removed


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
        record, key = provision_api_key(
                get_repository(),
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
        provider = None
        try:
            provider = None if get_vector_store_provider() == "pinecone" else get_embedding_provider()
            count = backfill_embeddings(provider=provider, batch_size=args.batch_size)
        finally:
            if provider is not None:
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
        repository = get_repository()
        record = repository.get(TenantLLMProfile, args.tenant_id)
        if record is None:
                record = TenantLLMProfile(
                    tenant_id=args.tenant_id,
                    provider=args.provider,
                    model=args.model.strip(),
                    credential_env_name=args.credential_env_name,
                )
                repository.insert_many([record])
        else:
                repository.update_one(TenantLLMProfile, {"tenant_id": args.tenant_id}, {"provider": args.provider, "model": args.model.strip(), "credential_env_name": args.credential_env_name})
        print(
            f"Updated extraction profile for tenant {args.tenant_id}: "
            f"{args.provider}/{args.model.strip()} using secret reference "
            f"{args.credential_env_name}. No credential value was stored."
        )
        return 0

    if args.command == "delete-llm-profile":
        repository = get_repository()
        if repository.get(TenantLLMProfile, args.tenant_id) is None:
                print(f"No extraction profile found for tenant {args.tenant_id}.")
                return 1
        repository.delete_one(TenantLLMProfile, {"tenant_id": args.tenant_id})
        print(f"Removed extraction profile for tenant {args.tenant_id}.")
        return 0

    repository = get_repository()
    record = repository.find_one(APIKey, {"key_prefix": args.prefix, "revoked_at": None})
    if record is None:
            print("No active API key found for that prefix.")
            return 1
    repository.update_one(APIKey, {"key_prefix": args.prefix, "revoked_at": None}, {"revoked_at": datetime.now(timezone.utc)})
    print(f"Revoked key {record.key_prefix} for tenant {record.tenant_id}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
