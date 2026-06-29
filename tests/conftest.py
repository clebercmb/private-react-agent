"""Pytest configuration and fixtures."""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

# Set test environment variables before importing app modules
os.environ["API_KEYS"] = "test-key-123,test-key-456"
os.environ["LLM_GATEWAY_URL"] = "http://localhost:4000"
os.environ["LLM_MODEL"] = "gpt-4o"
os.environ["OTEL_ENABLED"] = "false"


@pytest.fixture
def api_key():
    """Return a valid test API key."""
    return "test-key-123"


@pytest.fixture
def invalid_api_key():
    """Return an invalid API key."""
    return "invalid-key"


@pytest.fixture
def mock_settings():
    """Create mock settings."""
    from app.config import Settings
    
    settings = Settings(
        api_keys="test-key-123,test-key-456",
        llm_gateway_url="http://localhost:4000",
        llm_model="gpt-4o",
        otel_enabled=False,
    )
    return settings


@pytest.fixture
def mock_llm_response():
    """Create a mock LLM response."""
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "The answer is 42.",
                },
                "finish_reason": "stop",
            }
        ],
        "model": "gpt-4o",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


@pytest.fixture
def mock_llm_tool_response():
    """Create a mock LLM response with tool calls."""
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "calculator",
                                "arguments": '{"expression": "2 + 2"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "model": "gpt-4o",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
    }


@pytest.fixture
def mock_httpx_client():
    """Create a mock httpx client."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"status": "ok"}
    mock_response.raise_for_status = MagicMock()
    mock_client.request.return_value = mock_response
    mock_client.post.return_value = mock_response
    mock_client.get.return_value = mock_response
    return mock_client
