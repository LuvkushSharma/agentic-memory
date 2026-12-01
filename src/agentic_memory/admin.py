"""Administrative commands for provisioning and revoking tenant API keys."""

import argparse
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from agentic_memory.api.auth import provision_api_key
from agentic_memory.database import SessionFactory
from agentic_memory.models import APIKey


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create-api-key", help="create a tenant API key")
    create.add_argument("--tenant-id", required=True)
    create.add_argument("--name", required=True)
    create.add_argument("--expires-in-days", type=int)

    revoke = commands.add_parser("revoke-api-key", help="revoke a key by its prefix")
    revoke.add_argument("--prefix", required=True)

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
