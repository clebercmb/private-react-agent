"""Tests for authentication module."""

import pytest
from fastapi import HTTPException
from unittest.mock import MagicMock, patch

from app.auth import verify_api_key, api_key_manager


class TestVerifyApiKey:
    """Tests for API key verification."""

    @pytest.mark.asyncio
    async def test_valid_api_key(self, api_key):
        """Test that valid API key passes verification."""
        request = MagicMock()
        request.state = MagicMock()

        result = await verify_api_key(request, api_key)
        assert result == api_key

    @pytest.mark.asyncio
    async def test_invalid_api_key(self, invalid_api_key):
        """Test that invalid API key raises 401."""
        request = MagicMock()
        request.state = MagicMock()

        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key(request, invalid_api_key)

        assert exc_info.value.status_code == 401
        assert "Invalid API key" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_missing_api_key(self):
        """Test that missing API key raises 401."""
        request = MagicMock()
        request.state = MagicMock()

        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key(request, None)

        assert exc_info.value.status_code == 401
        assert "Missing API key" in exc_info.value.detail


class TestApiKeyManager:
    """Tests for API key manager."""

    def test_generate_key(self):
        """Test API key generation."""
        key = api_key_manager.generate_key("test")
        assert key.startswith("test-")
        assert len(key) > 10

    def test_revoke_runtime_key(self):
        """Test revoking a runtime-generated key."""
        key = api_key_manager.generate_key("test")
        assert api_key_manager.revoke_key(key) is True
        assert api_key_manager.revoke_key(key) is False  # Already revoked

    def test_revoke_env_key(self, api_key):
        """Test that env keys cannot be revoked via API."""
        assert api_key_manager.revoke_key(api_key) is False

    def test_list_keys(self):
        """Test listing keys."""
        keys_info = api_key_manager.list_keys()
        assert "env_keys" in keys_info
        assert "runtime_keys_count" in keys_info
        assert isinstance(keys_info["env_keys"], list)
