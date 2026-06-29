"""MCP Gateway client for tool discovery and execution."""

import asyncio
import time
from typing import Any, Optional

import httpx
import structlog
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field, create_model

from .config import Settings
from .resilience import mcp_circuit_breaker

logger = structlog.get_logger()


class MCPGatewayError(Exception):
    """Base exception for MCP gateway errors."""

    pass


class MCPConnectionError(MCPGatewayError):
    """Connection error to MCP gateway."""

    pass


class MCPToolExecutionError(MCPGatewayError):
    """Tool execution error from MCP."""

    pass


class MCPGateway:
    """
    MCP Gateway client for discovering and executing MCP tools.
    
    Features:
    - Tool discovery with caching
    - Tool filtering by server/name
    - Circuit breaker protection
    - Graceful degradation if MCP unavailable
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.config = settings.mcp
        self._client: Optional[httpx.AsyncClient] = None
        self._tools_cache: list[dict] = []
        self._cache_timestamp: float = 0
        self._langchain_tools: list[BaseTool] = []

    async def initialize(self) -> None:
        """Initialize the MCP gateway client."""
        if not self.config.enabled:
            logger.info("MCP gateway disabled")
            return

        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["X-API-Key"] = self.config.api_key

        self._client = httpx.AsyncClient(
            base_url=self.config.base_url,
            headers=headers,
            timeout=httpx.Timeout(self.config.timeout),
        )

        # Initial tool discovery
        try:
            await self.refresh_tools()
            logger.info(
                "MCP gateway initialized",
                base_url=self.config.base_url,
                tools_count=len(self._tools_cache),
            )
        except Exception as e:
            logger.warning(
                "MCP gateway initialization failed, will retry later",
                error=str(e),
            )

    async def cleanup(self) -> None:
        """Cleanup resources."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    @mcp_circuit_breaker
    async def _request(
        self,
        method: str,
        path: str,
        json: Optional[dict] = None,
    ) -> dict:
        """Make a request to the MCP gateway with circuit breaker."""
        if not self._client:
            raise MCPConnectionError("MCP client not initialized")

        try:
            response = await self._client.request(method, path, json=json)
            response.raise_for_status()
            return response.json()
        except httpx.ConnectError as e:
            raise MCPConnectionError(f"Failed to connect to MCP gateway: {e}")
        except httpx.TimeoutException as e:
            raise MCPConnectionError(f"MCP gateway request timed out: {e}")
        except httpx.HTTPStatusError as e:
            raise MCPGatewayError(f"MCP gateway HTTP error: {e}")

    async def list_tools(self, force_refresh: bool = False) -> list[dict]:
        """
        List available MCP tools.
        
        Args:
            force_refresh: Force refresh the cache
            
        Returns:
            List of tool definitions
        """
        if not self.config.enabled:
            return []

        # Check cache
        cache_age = time.time() - self._cache_timestamp
        if not force_refresh and cache_age < self.config.tool_cache_ttl:
            return self._tools_cache

        await self.refresh_tools()
        return self._tools_cache

    async def refresh_tools(self) -> None:
        """Refresh the tools cache from MCP gateway."""
        if not self.config.enabled:
            return

        try:
            # Get list of servers
            servers_response = await self._request("GET", "/servers")
            servers = servers_response.get("servers", [])

            all_tools = []

            for server in servers:
                server_name = server.get("name", "unknown")

                # Check if this server is required
                required_server = next(
                    (s for s in self.config.required_servers if s.name == server_name),
                    None,
                )

                # Get tools for this server
                try:
                    tools_response = await self._request(
                        "GET", f"/servers/{server_name}/tools"
                    )
                    server_tools = tools_response.get("tools", [])

                    for tool in server_tools:
                        tool["_server"] = server_name

                        # Filter by required tools if specified
                        if required_server and required_server.required_tools:
                            if tool["name"] in required_server.required_tools:
                                all_tools.append(tool)
                        else:
                            all_tools.append(tool)

                except Exception as e:
                    logger.warning(
                        "Failed to get tools from server",
                        server=server_name,
                        error=str(e),
                    )

            self._tools_cache = all_tools
            self._cache_timestamp = time.time()
            self._langchain_tools = self._create_langchain_tools(all_tools)

            logger.info(
                "MCP tools refreshed",
                tools_count=len(all_tools),
                servers_count=len(servers),
            )

        except Exception as e:
            logger.error("Failed to refresh MCP tools", error=str(e))
            raise

    def _create_langchain_tools(self, mcp_tools: list[dict]) -> list[BaseTool]:
        """Convert MCP tool definitions to LangChain tools."""
        langchain_tools = []

        for tool_def in mcp_tools:
            tool_name = tool_def.get("name", "unknown")
            description = tool_def.get("description", "No description")
            input_schema = tool_def.get("inputSchema", {})
            server_name = tool_def.get("_server", "unknown")

            # Create dynamic input model from JSON schema
            input_model = self._create_input_model(tool_name, input_schema)

            # Create the tool execution function
            async def execute_tool(
                _tool_name: str = tool_name,
                _server: str = server_name,
                **kwargs,
            ) -> str:
                return await self.execute_tool(_server, _tool_name, kwargs)

            # Create StructuredTool
            tool = StructuredTool.from_function(
                func=lambda **kwargs: asyncio.get_event_loop().run_until_complete(
                    execute_tool(**kwargs)
                ),
                coroutine=execute_tool,
                name=f"mcp_{server_name}_{tool_name}",
                description=f"[MCP:{server_name}] {description}",
                args_schema=input_model,
            )

            langchain_tools.append(tool)

        return langchain_tools

    def _create_input_model(self, tool_name: str, schema: dict) -> type[BaseModel]:
        """Create a Pydantic model from JSON schema."""
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        fields = {}
        for prop_name, prop_def in properties.items():
            prop_type = prop_def.get("type", "string")
            description = prop_def.get("description", "")

            # Map JSON schema types to Python types
            type_map = {
                "string": str,
                "integer": int,
                "number": float,
                "boolean": bool,
                "array": list,
                "object": dict,
            }
            python_type = type_map.get(prop_type, str)

            # Set default based on required
            if prop_name in required:
                fields[prop_name] = (python_type, Field(description=description))
            else:
                fields[prop_name] = (
                    Optional[python_type],
                    Field(default=None, description=description),
                )

        # Create dynamic model
        model_name = f"{tool_name.title().replace('_', '')}Input"
        return create_model(model_name, **fields)

    async def execute_tool(
        self,
        server: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        """
        Execute an MCP tool.
        
        Args:
            server: Server name
            tool_name: Tool name
            arguments: Tool arguments
            
        Returns:
            Tool execution result as string
        """
        if not self.config.enabled:
            return "MCP gateway is disabled"

        logger.debug(
            "Executing MCP tool",
            server=server,
            tool=tool_name,
            arguments=arguments,
        )

        try:
            response = await self._request(
                "POST",
                f"/servers/{server}/tools/{tool_name}",
                json={"arguments": arguments},
            )

            result = response.get("result", {})

            # Handle different result types
            if isinstance(result, dict):
                content = result.get("content", [])
                if content:
                    # Extract text content
                    texts = [
                        c.get("text", str(c))
                        for c in content
                        if isinstance(c, dict)
                    ]
                    return "\n".join(texts) if texts else str(result)
                return str(result)
            return str(result)

        except MCPGatewayError as e:
            logger.error(
                "MCP tool execution failed",
                server=server,
                tool=tool_name,
                error=str(e),
            )
            return f"Error executing tool: {e}"

    def get_langchain_tools(self) -> list[BaseTool]:
        """Get MCP tools as LangChain tools."""
        return self._langchain_tools

    async def check_health(self) -> str:
        """Check MCP gateway health."""
        if not self.config.enabled:
            return "disabled"

        try:
            response = await self._request("GET", "/health")
            status = response.get("status", "unknown")
            return status
        except Exception as e:
            return f"error: {str(e)}"

    async def get_server_info(self, server_name: str) -> Optional[dict]:
        """Get information about a specific MCP server."""
        if not self.config.enabled:
            return None

        try:
            response = await self._request("GET", f"/servers/{server_name}")
            return response
        except Exception as e:
            logger.warning(
                "Failed to get server info",
                server=server_name,
                error=str(e),
            )
            return None
