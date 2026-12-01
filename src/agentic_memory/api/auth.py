"""Bearer-key authentication and tenant identity for API requests."""

import hashlib
import hmac
from datetime import datetime, timezone
from secrets import token_urlsafe
from uuid import uuid4

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentic_memory.database import get_db_session
from agentic_memory.models import APIKey

_bearer = HTTPBearer(auto_error=False)
_KEY_PREFIX_LENGTH = 24


def hash_api_key(key: str) -> str:
    """Hash a random, high-entropy API key for storage."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def create_api_key_value() -> str:
    """Create a URL-safe bearer key with 256 bits of random entropy."""
    return f"am_live_{token_urlsafe(32)}"


def api_key_prefix(key: str) -> str:
    return key[:_KEY_PREFIX_LENGTH]


def authenticated_tenant(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    session: Session = Depends(get_db_session),
) -> str:
    """Return tenant identity from a valid key; never trust request-body tenant IDs."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="A valid bearer API key is required",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.casefold() != "bearer":
        raise unauthorized

    provided_key = credentials.credentials
    key_record = session.scalar(
        select(APIKey).where(APIKey.key_prefix == api_key_prefix(provided_key))
    )
    if key_record is None or not hmac.compare_digest(
        key_record.key_hash, hash_api_key(provided_key)
    ):
        raise unauthorized

    now = datetime.now(timezone.utc)
    if key_record.revoked_at is not None:
        raise unauthorized
    if key_record.expires_at is not None:
        expires_at = key_record.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= now:
            raise unauthorized
    return key_record.tenant_id


def provision_api_key(
    session: Session,
    *,
    tenant_id: str,
    name: str,
    expires_at: datetime | None = None,
) -> tuple[APIKey, str]:
    """Persist only key metadata and a one-way digest; return the secret once."""
    key = create_api_key_value()
    record = APIKey(
        id=str(uuid4()),
        tenant_id=tenant_id,
        name=name,
        key_prefix=api_key_prefix(key),
        key_hash=hash_api_key(key),
        expires_at=expires_at,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record, key
