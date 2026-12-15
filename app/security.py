import hashlib
import secrets
from fastapi import HTTPException, status

from app.config import Settings


def generate_virtual_key() -> tuple[str, str, str]:
    """Generate a new virtual API key.

    Returns:
        (raw_key, key_prefix, key_hash)
    """
    raw_key = f"gw_{secrets.token_urlsafe(24)}"
    key_prefix = raw_key[:10]
    key_hash = hash_key(raw_key)
    return raw_key, key_prefix, key_hash


def hash_key(raw_key: str) -> str:
    """Return SHA-256 hex digest of a virtual API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def extract_bearer_token(authorization: str | None) -> str:
    """Extract token from 'Authorization: Bearer <token>' header."""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header. Expected 'Bearer <virtual_key>'.",
        )
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <virtual_key>'.",
        )
    return parts[1].strip()


def verify_admin_secret(x_admin_secret: str | None, settings: Settings) -> None:
    """Constant-time check for the server's admin secret."""
    if not x_admin_secret or not secrets.compare_digest(
        x_admin_secret.encode("utf-8"),
        settings.admin_secret.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Secret header.",
        )
