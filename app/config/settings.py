"""Application settings using Pydantic Settings."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import json5
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .models import (
    AgentConfig,
    LLMConfig,
    MCPConfig,
    ObservabilityConfig,
    ResilienceConfig,
    SessionConfig,
    ToolsConfig,
)


def interpolate_env_vars(value: Any) -> Any:
    """Recursively interpolate environment variables in config values."""
    if isinstance(value, str):
        pattern = r"\$\{([^}]+)\}"
        matches = re.findall(pattern, value)
        for match in matches:
            env_value = os.environ.get(match, "")
            value = value.replace(f"${{{match}}}", env_value)
        return value
    elif isinstance(value, dict):
        return {k: interpolate_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [interpolate_env_vars(item) for item in value]
    return value


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # API Authentication
    api_keys: str = Field(
        default="dev-key-123",
        description="Comma-separated list of valid API keys",
    )

    # Server configuration
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8080, description="Server port")
    workers: int = Field(default=1, description="Number of workers")
    debug: bool = Field(default=False, description="Debug mode")

    # Configuration file path
    config_file: Optional[str] = Field(
        default=None, description="Path to JSON5 config file"
    )

    # LLM Gateway settings (can be overridden by config file)
    llm_gateway_url: str = Field(
        default="http://localhost:4000", description="LiteLLM gateway URL"
    )
    llm_gateway_api_key: Optional[str] = Field(
        default=None, description="LiteLLM API key"
    )
    llm_model: str = Field(default="gpt-4o", description="Default LLM model")

    # MCP settings (can be overridden by config file)
    mcp_enabled: bool = Field(default=False, description="Enable MCP integration")
    mcp_gateway_url: str = Field(
        default="http://localhost:3000", description="MCP gateway URL"
    )
    mcp_api_key: Optional[str] = Field(default=None, description="MCP API key")

    # Session settings
    session_ttl: int = Field(default=3600, description="Session TTL in seconds")
    redis_url: Optional[str] = Field(default=None, description="Redis URL")

    # Observability settings
    otel_enabled: bool = Field(default=True, description="Enable OpenTelemetry")
    otel_exporter_otlp_endpoint: str = Field(
        default="http://localhost:4318", description="OTLP endpoint"
    )
    otel_service_name: str = Field(
        default="private-react-agent", description="Service name"
    )
    log_level: str = Field(default="INFO", description="Log level")
    log_format: str = Field(default="json", description="Log format")

    # Loaded configuration sections
    _agent_config: Optional[AgentConfig] = None
    _llm_config: Optional[LLMConfig] = None
    _mcp_config: Optional[MCPConfig] = None
    _tools_config: Optional[ToolsConfig] = None
    _observability_config: Optional[ObservabilityConfig] = None
    _resilience_config: Optional[ResilienceConfig] = None
    _session_config: Optional[SessionConfig] = None

    @field_validator("api_keys")
    @classmethod
    def validate_api_keys(cls, v: str) -> str:
        """Validate that at least one API key is provided."""
        keys = [k.strip() for k in v.split(",") if k.strip()]
        if not keys:
            raise ValueError("At least one API key must be provided")
        return v

    def get_api_keys(self) -> list[str]:
        """Get list of valid API keys."""
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    def _load_config_file(self) -> dict[str, Any]:
        """Load and parse JSON5 config file with env var interpolation."""
        if not self.config_file:
            return {}

        config_path = Path(self.config_file)
        if not config_path.exists():
            return {}

        with open(config_path, "r") as f:
            config = json5.load(f)

        return interpolate_env_vars(config)

    @property
    def agent(self) -> AgentConfig:
        """Get agent configuration."""
        if self._agent_config is None:
            config = self._load_config_file()
            agent_data = config.get("agent", {})
            self._agent_config = AgentConfig(**agent_data)
        return self._agent_config

    @property
    def llm(self) -> LLMConfig:
        """Get LLM configuration."""
        if self._llm_config is None:
            config = self._load_config_file()
            llm_data = config.get("llm", {})
            # Apply env var defaults
            llm_data.setdefault("gateway_url", self.llm_gateway_url)
            llm_data.setdefault("api_key", self.llm_gateway_api_key)
            llm_data.setdefault("model", self.llm_model)
            self._llm_config = LLMConfig(**llm_data)
        return self._llm_config

    @property
    def mcp(self) -> MCPConfig:
        """Get MCP configuration."""
        if self._mcp_config is None:
            config = self._load_config_file()
            mcp_data = config.get("mcp", {})
            # Apply env var defaults
            mcp_data.setdefault("enabled", self.mcp_enabled)
            mcp_data.setdefault("base_url", self.mcp_gateway_url)
            mcp_data.setdefault("api_key", self.mcp_api_key)
            self._mcp_config = MCPConfig(**mcp_data)
        return self._mcp_config

    @property
    def tools(self) -> ToolsConfig:
        """Get tools configuration."""
        if self._tools_config is None:
            config = self._load_config_file()
            tools_data = config.get("tools", {})
            self._tools_config = ToolsConfig(**tools_data)
        return self._tools_config

    @property
    def observability(self) -> ObservabilityConfig:
        """Get observability configuration."""
        if self._observability_config is None:
            config = self._load_config_file()
            obs_data = config.get("observability", {})
            # Apply env var defaults
            obs_data.setdefault("enabled", self.otel_enabled)
            obs_data.setdefault("otlp_endpoint", self.otel_exporter_otlp_endpoint)
            obs_data.setdefault("service_name", self.otel_service_name)
            obs_data.setdefault("log_level", self.log_level)
            obs_data.setdefault("log_format", self.log_format)
            self._observability_config = ObservabilityConfig(**obs_data)
        return self._observability_config

    @property
    def resilience(self) -> ResilienceConfig:
        """Get resilience configuration."""
        if self._resilience_config is None:
            config = self._load_config_file()
            res_data = config.get("resilience", {})
            self._resilience_config = ResilienceConfig(**res_data)
        return self._resilience_config

    @property
    def session(self) -> SessionConfig:
        """Get session configuration."""
        if self._session_config is None:
            config = self._load_config_file()
            session_data = config.get("session", {})
            # Apply env var defaults
            session_data.setdefault("ttl", self.session_ttl)
            session_data.setdefault("redis_url", self.redis_url)
            if self.redis_url:
                session_data.setdefault("storage_type", "redis")
            self._session_config = SessionConfig(**session_data)
        return self._session_config


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
