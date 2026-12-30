"""Create and hash API keys. Only the hash is ever stored."""

import hashlib
import secrets

KEY_PREFIX = "ciq_"


def generate_api_key() -> str:
    """Return a new random key. It is shown to the user once and never stored."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    """Return the SHA-256 hash of a key, as 64 hex characters."""
    return hashlib.sha256(key.encode()).hexdigest()
