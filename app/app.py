"""FastAPI application for the ReAct agent."""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncGenerator, Optional

import structlog
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from .auth import APIKeyDep, api_key_manager
from .config import get_settings

logger = structlog.get_logger()


# Request/Response Models
class Message(BaseModel):
    """Chat message."""

    role: str = Field(description="Message role (user, assistant, system)")
    content: str = Field(description="Message content")


class ChatRequest(BaseModel):
    """Chat request payload."""

    messages: list[Message] = Field(description="Conversation messages")
    session_id: Optional[str] = Field(default=None, description="Session ID")
    model: Optional[str] = Field(default=None, description="Model override")
    stream: bool = Field(default=False, description="Enable streaming")
    max_iterations: Optional[int] = Field(
        default=None, description="Max agent iterations"
    )


class ToolCall(BaseModel):
    """Tool call information."""

    name: str
    arguments: dict[str, Any]
    result: Optional[Any] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None


class ChatResponse(BaseModel):
    """Chat response payload."""

    session_id: str
    message: Message
    tool_calls: list[ToolCall] = Field(default_factory=list)
    iterations: int = 0
    total_tokens: Optional[int] = None
    duration_ms: float


class ToolInfo(BaseModel):
    """Tool information."""

    name: str
    description: str
    source: str = Field(description="Tool source (builtin or mcp)")
    parameters: dict[str, Any] = Field(default_factory=dict)


class SessionInfo(BaseModel):
    """Session information."""

    session_id: str
    created_at: datetime
    last_activity: datetime
    message_count: int


class CircuitBreakerStatus(BaseModel):
    """Circuit breaker status."""

    name: str
    state: str
    failure_count: int
    last_failure: Optional[datetime] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    timestamp: datetime
    version: str
    details: dict[str, Any] = Field(default_factory=dict)


class StatusResponse(BaseModel):
    """Agent status response."""

    status: str
    uptime_seconds: float
    active_sessions: int
    total_requests: int
    llm_gateway: str
    mcp_enabled: bool
    tools_count: int


# Global state
_start_time: float = 0
_request_count: int = 0
_agent = None
_mcp_gateway = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global _start_time, _agent, _mcp_gateway

    settings = get_settings()
    _start_time = time.time()

    logger.info(
        "Starting Private ReAct Agent",
        version="1.0.0",
        llm_gateway=settings.llm.gateway_url,
        mcp_enabled=settings.mcp.enabled,
    )

    # Initialize observability
    if settings.observability.enabled:
        try:
            from .observability import setup_tracing
            setup_tracing(settings)
            logger.info("OpenTelemetry tracing initialized")
        except Exception as e:
            logger.warning("Failed to initialize tracing", error=str(e))

    # Initialize agent
    try:
        from .agent import ReactAgent
        _agent = ReactAgent(settings)
        await _agent.initialize()
        logger.info("ReAct agent initialized")
    except Exception as e:
        logger.error("Failed to initialize agent", error=str(e))
        raise

    # Initialize MCP gateway if enabled
    if settings.mcp.enabled:
        try:
            from .mcp_gateway import MCPGateway
            _mcp_gateway = MCPGateway(settings)
            await _mcp_gateway.initialize()
            logger.info("MCP gateway initialized")
        except Exception as e:
            logger.warning("Failed to initialize MCP gateway", error=str(e))

    yield

    # Cleanup
    logger.info("Shutting down Private ReAct Agent")
    if _agent:
        await _agent.cleanup()
    if _mcp_gateway:
        await _mcp_gateway.cleanup()


# Create FastAPI app
app = FastAPI(
    title="Private ReAct Agent",
    description="Production-ready ReAct agent with LiteLLM gateway integration",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request tracking middleware
@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Track request count and add correlation ID."""
    global _request_count
    _request_count += 1

    # Add correlation ID
    correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    request.state.correlation_id = correlation_id

    # Add timing
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000

    response.headers["X-Correlation-ID"] = correlation_id
    response.headers["X-Response-Time-Ms"] = str(round(duration_ms, 2))

    return response


# Health Endpoints (no auth required)
@app.get("/v1/health/liveness", response_model=HealthResponse, tags=["Health"])
async def liveness():
    """Liveness probe - checks if the process is running."""
    return HealthResponse(
        status="ok",
        timestamp=datetime.utcnow(),
        version="1.0.0",
    )


@app.get("/v1/health/readiness", response_model=HealthResponse, tags=["Health"])
async def readiness():
    """Readiness probe - checks if the agent is ready to serve requests."""
    details = {}
    status = "ok"

    # Check agent
    if _agent is None:
        status = "not_ready"
        details["agent"] = "not_initialized"
    else:
        details["agent"] = "ready"

    # Check LLM gateway
    try:
        if _agent:
            llm_status = await _agent.check_llm_health()
            details["llm_gateway"] = llm_status
            if llm_status != "healthy":
                status = "degraded"
    except Exception as e:
        details["llm_gateway"] = f"error: {str(e)}"
        status = "degraded"

    # Check MCP gateway if enabled
    settings = get_settings()
    if settings.mcp.enabled and _mcp_gateway:
        try:
            mcp_status = await _mcp_gateway.check_health()
            details["mcp_gateway"] = mcp_status
        except Exception as e:
            details["mcp_gateway"] = f"error: {str(e)}"

    return HealthResponse(
        status=status,
        timestamp=datetime.utcnow(),
        version="1.0.0",
        details=details,
    )


# Chat Endpoints
@app.post("/v1/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest, api_key: APIKeyDep):
    """
    Synchronous chat endpoint.
    
    Sends a message to the agent and waits for the complete response.
    """
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized",
        )

    start_time = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = await _agent.chat(
            messages=[m.model_dump() for m in request.messages],
            session_id=session_id,
            model=request.model,
            max_iterations=request.max_iterations,
        )

        duration_ms = (time.time() - start_time) * 1000

        return ChatResponse(
            session_id=session_id,
            message=Message(role="assistant", content=result["content"]),
            tool_calls=[ToolCall(**tc) for tc in result.get("tool_calls", [])],
            iterations=result.get("iterations", 0),
            total_tokens=result.get("total_tokens"),
            duration_ms=duration_ms,
        )

    except Exception as e:
        logger.error("Chat error", error=str(e), session_id=session_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat failed: {str(e)}",
        )


@app.post("/v1/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest, api_key: APIKeyDep):
    """
    Streaming chat endpoint using Server-Sent Events.
    
    Streams the agent's response as it's generated.
    """
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized",
        )

    session_id = request.session_id or str(uuid.uuid4())

    async def event_generator() -> AsyncGenerator[dict, None]:
        try:
            async for event in _agent.chat_stream(
                messages=[m.model_dump() for m in request.messages],
                session_id=session_id,
                model=request.model,
                max_iterations=request.max_iterations,
            ):
                yield {
                    "event": event["type"],
                    "data": event["data"],
                }
        except Exception as e:
            logger.error("Stream error", error=str(e), session_id=session_id)
            yield {
                "event": "error",
                "data": {"error": str(e)},
            }

    return EventSourceResponse(event_generator())


# Tool Endpoints
@app.get("/v1/tools", response_model=list[ToolInfo], tags=["Tools"])
async def list_tools(api_key: APIKeyDep):
    """List all available tools (built-in and MCP)."""
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized",
        )

    tools = []

    # Get built-in tools
    for tool in _agent.get_builtin_tools():
        tools.append(
            ToolInfo(
                name=tool.name,
                description=tool.description,
                source="builtin",
                parameters=tool.args_schema.model_json_schema() if tool.args_schema else {},
            )
        )

    # Get MCP tools if available
    if _mcp_gateway:
        try:
            mcp_tools = await _mcp_gateway.list_tools()
            for tool in mcp_tools:
                tools.append(
                    ToolInfo(
                        name=tool["name"],
                        description=tool.get("description", ""),
                        source="mcp",
                        parameters=tool.get("inputSchema", {}),
                    )
                )
        except Exception as e:
            logger.warning("Failed to list MCP tools", error=str(e))

    return tools


@app.post("/v1/tools/refresh", tags=["Tools"])
async def refresh_tools(api_key: APIKeyDep):
    """Refresh MCP tools cache."""
    if _mcp_gateway is None:
        return {"status": "mcp_disabled", "message": "MCP gateway is not enabled"}

    try:
        await _mcp_gateway.refresh_tools()
        return {"status": "ok", "message": "Tools cache refreshed"}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to refresh tools: {str(e)}",
        )


# Session Endpoints
@app.get("/v1/sessions", response_model=list[SessionInfo], tags=["Sessions"])
async def list_sessions(api_key: APIKeyDep):
    """List all active sessions."""
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized",
        )

    sessions = _agent.list_sessions()
    return [SessionInfo(**s) for s in sessions]


@app.get("/v1/sessions/{session_id}", response_model=SessionInfo, tags=["Sessions"])
async def get_session(session_id: str, api_key: APIKeyDep):
    """Get session details."""
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized",
        )

    session = _agent.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found",
        )

    return SessionInfo(**session)


@app.delete("/v1/sessions/{session_id}", tags=["Sessions"])
async def delete_session(session_id: str, api_key: APIKeyDep):
    """Delete a session."""
    if _agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialized",
        )

    deleted = _agent.delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found",
        )

    return {"status": "ok", "message": f"Session {session_id} deleted"}


# Status Endpoints
@app.get("/v1/status", response_model=StatusResponse, tags=["Status"])
async def get_status(api_key: APIKeyDep):
    """Get agent status."""
    settings = get_settings()

    tools_count = 0
    if _agent:
        tools_count = len(_agent.get_builtin_tools())
    if _mcp_gateway:
        try:
            mcp_tools = await _mcp_gateway.list_tools()
            tools_count += len(mcp_tools)
        except:
            pass

    return StatusResponse(
        status="running" if _agent else "not_ready",
        uptime_seconds=time.time() - _start_time,
        active_sessions=len(_agent.list_sessions()) if _agent else 0,
        total_requests=_request_count,
        llm_gateway=settings.llm.gateway_url,
        mcp_enabled=settings.mcp.enabled,
        tools_count=tools_count,
    )


@app.get(
    "/v1/circuit-breakers",
    response_model=list[CircuitBreakerStatus],
    tags=["Status"],
)
async def get_circuit_breakers(api_key: APIKeyDep):
    """Get circuit breaker status."""
    from .resilience import get_circuit_breaker_status

    return [CircuitBreakerStatus(**cb) for cb in get_circuit_breaker_status()]


# Admin Endpoints (optional)
@app.post("/v1/admin/api-keys", tags=["Admin"])
async def create_api_key(api_key: APIKeyDep, prefix: str = "sk"):
    """Generate a new API key (runtime only)."""
    new_key = api_key_manager.generate_key(prefix)
    return {
        "api_key": new_key,
        "message": "Store this key securely. It cannot be retrieved again.",
    }


@app.delete("/v1/admin/api-keys/{key}", tags=["Admin"])
async def revoke_api_key(key: str, api_key: APIKeyDep):
    """Revoke a runtime-generated API key."""
    revoked = api_key_manager.revoke_key(key)
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Key not found or is an environment key (cannot be revoked via API)",
        )
    return {"status": "ok", "message": "API key revoked"}


@app.get("/v1/admin/api-keys", tags=["Admin"])
async def list_api_keys(api_key: APIKeyDep):
    """List API key information (masked)."""
    return api_key_manager.list_keys()


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(
        "Unhandled exception",
        error=str(exc),
        path=request.url.path,
        correlation_id=getattr(request.state, "correlation_id", None),
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )
