"""API key authentication middleware."""

import secrets
from typing import Annotated, Optional

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import APIKeyHeader

from .config import get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request,
    api_key: Annotated[Optional[str], Depends(api_key_header)] = None,
) -> str:
    """
    Verify the API key from the X-API-Key header.
    
    Args:
        request: The FastAPI request object
        api_key: The API key from the header
        
    Returns:
        The validated API key
        
    Raises:
        HTTPException: If the API key is missing or invalid
    """
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    settings = get_settings()
    valid_keys = settings.get_api_keys()

    # Use constant-time comparison to prevent timing attacks
    is_valid = any(secrets.compare_digest(api_key, key) for key in valid_keys)

    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Store the API key in request state for logging/auditing
    request.state.api_key = api_key[:8] + "..." if len(api_key) > 8 else api_key

    return api_key


# Dependency for protected routes
APIKeyDep = Annotated[str, Depends(verify_api_key)]


class APIKeyManager:
    """
    Simple API key manager for admin operations.
    
    Note: In production, you would want to store keys in a database
    with proper hashing and metadata (created_at, expires_at, etc.)
    """

    def __init__(self):
        self._runtime_keys: set[str] = set()

    def generate_key(self, prefix: str = "sk") -> str:
        """Generate a new API key."""
        key = f"{prefix}-{secrets.token_urlsafe(32)}"
        self._runtime_keys.add(key)
        return key

    def revoke_key(self, key: str) -> bool:
        """Revoke a runtime-generated API key."""
        if key in self._runtime_keys:
            self._runtime_keys.discard(key)
            return True
        return False

    def is_valid(self, key: str) -> bool:
        """Check if a key is valid (either from env or runtime)."""
        settings = get_settings()
        env_keys = settings.get_api_keys()
        return key in env_keys or key in self._runtime_keys

    def list_keys(self) -> dict:
        """List key information (masked for security)."""
        settings = get_settings()
        env_keys = settings.get_api_keys()

        def mask_key(k: str) -> str:
            return k[:8] + "..." + k[-4:] if len(k) > 12 else k[:4] + "..."

        return {
            "env_keys": [mask_key(k) for k in env_keys],
            "runtime_keys_count": len(self._runtime_keys),
        }


# Global API key manager instance
api_key_manager = APIKeyManager()
