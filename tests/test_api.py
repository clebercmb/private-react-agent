"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch


# We need to mock the agent before importing the app
@pytest.fixture
def mock_agent():
    """Create a mock agent."""
    agent = AsyncMock()
    agent.chat.return_value = {
        "content": "Test response",
        "tool_calls": [],
        "iterations": 1,
        "total_tokens": 100,
    }
    agent.get_builtin_tools.return_value = []
    agent.list_sessions.return_value = []
    agent.check_llm_health.return_value = "healthy"
    return agent


@pytest.fixture
def client(mock_agent):
    """Create test client with mocked agent."""
    with patch("app.app._agent", mock_agent):
        from app.app import app
        with TestClient(app) as client:
            yield client


class TestHealthEndpoints:
    """Tests for health endpoints."""

    def test_liveness(self, client):
        """Test liveness endpoint."""
        response = client.get("/v1/health/liveness")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_readiness(self, client, mock_agent):
        """Test readiness endpoint."""
        response = client.get("/v1/health/readiness")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data


class TestChatEndpoints:
    """Tests for chat endpoints."""

    def test_chat_requires_auth(self, client):
        """Test that chat endpoint requires authentication."""
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
        assert response.status_code == 401

    def test_chat_with_valid_key(self, client, api_key, mock_agent):
        """Test chat with valid API key."""
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
            headers={"X-API-Key": api_key},
        )
        # May be 503 if agent not initialized in test, but auth should pass
        assert response.status_code in [200, 503]

    def test_chat_with_invalid_key(self, client, invalid_api_key):
        """Test chat with invalid API key."""
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
            headers={"X-API-Key": invalid_api_key},
        )
        assert response.status_code == 401


class TestToolEndpoints:
    """Tests for tool endpoints."""

    def test_list_tools_requires_auth(self, client):
        """Test that list tools requires authentication."""
        response = client.get("/v1/tools")
        assert response.status_code == 401

    def test_list_tools_with_valid_key(self, client, api_key):
        """Test list tools with valid API key."""
        response = client.get(
            "/v1/tools",
            headers={"X-API-Key": api_key},
        )
        # May be 503 if agent not initialized, but auth should pass
        assert response.status_code in [200, 503]


class TestSessionEndpoints:
    """Tests for session endpoints."""

    def test_list_sessions_requires_auth(self, client):
        """Test that list sessions requires authentication."""
        response = client.get("/v1/sessions")
        assert response.status_code == 401

    def test_list_sessions_with_valid_key(self, client, api_key):
        """Test list sessions with valid API key."""
        response = client.get(
            "/v1/sessions",
            headers={"X-API-Key": api_key},
        )
        assert response.status_code in [200, 503]


class TestStatusEndpoints:
    """Tests for status endpoints."""

    def test_status_requires_auth(self, client):
        """Test that status requires authentication."""
        response = client.get("/v1/status")
        assert response.status_code == 401

    def test_circuit_breakers_requires_auth(self, client):
        """Test that circuit breakers endpoint requires authentication."""
        response = client.get("/v1/circuit-breakers")
        assert response.status_code == 401


class TestAdminEndpoints:
    """Tests for admin endpoints."""

    def test_create_api_key_requires_auth(self, client):
        """Test that create API key requires authentication."""
        response = client.post("/v1/admin/api-keys")
        assert response.status_code == 401

    def test_create_api_key_with_valid_key(self, client, api_key):
        """Test creating API key with valid authentication."""
        response = client.post(
            "/v1/admin/api-keys",
            headers={"X-API-Key": api_key},
        )
        assert response.status_code == 200
        data = response.json()
        assert "api_key" in data
