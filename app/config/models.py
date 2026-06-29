"""Configuration models for the ReAct agent."""

from typing import Optional
from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Agent configuration."""

    name: str = Field(default="Private ReAct Agent", description="Agent name")
    system_prompt: str = Field(
        default="You are a helpful AI assistant with access to various tools. "
        "Use the tools when needed to help answer questions and complete tasks. "
        "Always explain your reasoning and the results of tool usage.",
        description="System prompt for the agent",
    )
    max_iterations: int = Field(
        default=10, ge=1, le=50, description="Maximum ReAct iterations"
    )
    max_execution_time: int = Field(
        default=300, ge=10, le=3600, description="Maximum execution time in seconds"
    )


class LLMConfig(BaseModel):
    """LLM gateway configuration."""

    gateway_url: str = Field(
        default="http://localhost:4000", description="LiteLLM gateway URL"
    )
    api_key: Optional[str] = Field(default=None, description="LiteLLM API key")
    model: str = Field(default="gpt-4o", description="Default model to use")
    timeout: int = Field(default=60, ge=5, le=300, description="Request timeout")
    max_retries: int = Field(default=3, ge=0, le=10, description="Max retry attempts")
    temperature: float = Field(
        default=0.7, ge=0.0, le=2.0, description="Model temperature"
    )
    max_tokens: Optional[int] = Field(
        default=4096, ge=1, description="Maximum tokens in response"
    )


class MCPServerConfig(BaseModel):
    """MCP server configuration."""

    name: str = Field(description="Server name")
    required_tools: list[str] = Field(
        default_factory=list, description="Required tools from this server"
    )


class MCPConfig(BaseModel):
    """MCP gateway configuration."""

    enabled: bool = Field(default=False, description="Enable MCP integration")
    base_url: str = Field(
        default="http://localhost:3000", description="MCP gateway base URL"
    )
    api_key: Optional[str] = Field(default=None, description="MCP API key")
    required_servers: list[MCPServerConfig] = Field(
        default_factory=list, description="Required MCP servers"
    )
    tool_cache_ttl: int = Field(
        default=300, ge=0, description="Tool cache TTL in seconds"
    )
    timeout: int = Field(default=30, ge=5, le=120, description="Request timeout")


class ToolConfig(BaseModel):
    """Individual tool configuration."""

    enabled: bool = Field(default=True, description="Enable this tool")
    timeout: int = Field(default=30, ge=1, le=300, description="Tool execution timeout")


class ToolsConfig(BaseModel):
    """Built-in tools configuration."""

    calculator: ToolConfig = Field(default_factory=ToolConfig)
    python_executor: ToolConfig = Field(
        default_factory=lambda: ToolConfig(timeout=30)
    )
    web_search: ToolConfig = Field(default_factory=ToolConfig)
    file_operation: ToolConfig = Field(default_factory=ToolConfig)
    database: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))
    http_request: ToolConfig = Field(default_factory=ToolConfig)
    email: ToolConfig = Field(default_factory=lambda: ToolConfig(enabled=False))

    # File operation restrictions
    allowed_paths: list[str] = Field(
        default_factory=lambda: ["/tmp", "/data"],
        description="Allowed paths for file operations",
    )

    # Web search configuration
    web_search_api_url: Optional[str] = Field(
        default=None, description="Web search API URL"
    )
    web_search_api_key: Optional[str] = Field(
        default=None, description="Web search API key"
    )


class ObservabilityConfig(BaseModel):
    """Observability configuration."""

    enabled: bool = Field(default=True, description="Enable observability")
    otlp_endpoint: str = Field(
        default="http://localhost:4318", description="OTLP exporter endpoint"
    )
    service_name: str = Field(
        default="private-react-agent", description="Service name for tracing"
    )
    log_level: str = Field(default="INFO", description="Log level")
    log_format: str = Field(
        default="json", description="Log format (json or console)"
    )
    sample_rate: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Trace sample rate"
    )


class CircuitBreakerConfig(BaseModel):
    """Circuit breaker configuration."""

    failure_threshold: int = Field(
        default=5, ge=1, description="Failures before opening circuit"
    )
    recovery_timeout: int = Field(
        default=30, ge=5, description="Seconds before attempting recovery"
    )
    expected_exception: Optional[str] = Field(
        default=None, description="Expected exception type"
    )


class ResilienceConfig(BaseModel):
    """Resilience configuration."""

    llm_circuit_breaker: CircuitBreakerConfig = Field(
        default_factory=CircuitBreakerConfig
    )
    mcp_circuit_breaker: CircuitBreakerConfig = Field(
        default_factory=CircuitBreakerConfig
    )
    retry_multiplier: float = Field(
        default=1.0, ge=0.1, le=10.0, description="Retry backoff multiplier"
    )
    retry_max_wait: int = Field(
        default=60, ge=1, le=300, description="Maximum retry wait time"
    )


class SessionConfig(BaseModel):
    """Session management configuration."""

    ttl: int = Field(default=3600, ge=60, description="Session TTL in seconds")
    max_sessions: int = Field(
        default=1000, ge=1, description="Maximum concurrent sessions"
    )
    storage_type: str = Field(
        default="memory", description="Storage type (memory or redis)"
    )
    redis_url: Optional[str] = Field(
        default=None, description="Redis URL for session storage"
    )
