"""ReAct agent implementation using LangGraph."""

import asyncio
import time
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator, Optional, Sequence

import structlog
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field
from typing_extensions import Annotated, TypedDict

from .config import Settings
from .llm_gateway import LiteLLMGateway
from .observability import create_span
from .tools import create_tools

logger = structlog.get_logger()


class AgentState(TypedDict):
    """State for the ReAct agent graph."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    iteration: int
    tool_calls: list[dict]


class SessionInfo(BaseModel):
    """Session information."""

    session_id: str
    created_at: datetime
    last_activity: datetime
    message_count: int


class ReactAgent:
    """
    ReAct agent using LangGraph for structured reasoning and tool use.
    
    Features:
    - LangGraph-based ReAct loop
    - Configurable system prompt
    - Max iterations and timeout limits
    - Tool binding and execution
    - Session management with memory
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm: Optional[LiteLLMGateway] = None
        self.tools: list = []
        self.graph = None
        self.memory = MemorySaver()
        self._sessions: dict[str, SessionInfo] = {}

    async def initialize(self) -> None:
        """Initialize the agent with LLM and tools."""
        # Initialize LLM gateway
        self.llm = LiteLLMGateway(self.settings)

        # Create built-in tools
        self.tools = create_tools(self.settings)

        # Build the agent graph
        self._build_graph()

        logger.info(
            "Agent initialized",
            model=self.settings.llm.model,
            tools_count=len(self.tools),
        )

    def _build_graph(self) -> None:
        """Build the LangGraph ReAct agent graph."""
        # Bind tools to LLM
        llm_with_tools = self.llm.bind_tools(self.tools)

        # Create tool node
        tool_node = ToolNode(self.tools)

        # Define the agent node
        async def agent_node(state: AgentState) -> dict:
            """Process messages and decide on action."""
            messages = list(state["messages"])

            # Add system prompt if not present
            if not messages or not isinstance(messages[0], SystemMessage):
                system_msg = SystemMessage(content=self.settings.agent.system_prompt)
                messages = [system_msg] + messages

            # Call LLM
            with create_span("llm_call", {"model": self.settings.llm.model}):
                response = await llm_with_tools.ainvoke(messages)

            return {
                "messages": [response],
                "iteration": state.get("iteration", 0) + 1,
            }

        # Define routing function
        def should_continue(state: AgentState) -> str:
            """Determine if agent should continue or end."""
            messages = state["messages"]
            last_message = messages[-1]
            iteration = state.get("iteration", 0)

            # Check iteration limit
            if iteration >= self.settings.agent.max_iterations:
                logger.warning(
                    "Max iterations reached",
                    iteration=iteration,
                    max=self.settings.agent.max_iterations,
                )
                return END

            # If no tool calls, we're done
            if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
                return END

            return "tools"

        # Build the graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", tool_node)

        # Set entry point
        workflow.set_entry_point("agent")

        # Add edges
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                END: END,
            },
        )
        workflow.add_edge("tools", "agent")

        # Compile with memory checkpointer
        self.graph = workflow.compile(checkpointer=self.memory)

    async def chat(
        self,
        messages: list[dict],
        session_id: str,
        model: Optional[str] = None,
        max_iterations: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Process a chat request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            session_id: Session ID for conversation continuity
            model: Optional model override
            max_iterations: Optional max iterations override
            
        Returns:
            Dict with response content, tool calls, and metadata
        """
        start_time = time.time()

        # Update session
        self._update_session(session_id, len(messages))

        # Convert messages to LangChain format
        lc_messages = self._convert_messages(messages)

        # Create config for this run
        config = {
            "configurable": {
                "thread_id": session_id,
            }
        }

        # Track tool calls
        tool_calls = []

        with create_span(
            "agent_chat",
            {
                "session_id": session_id,
                "message_count": len(messages),
            },
        ):
            try:
                # Run the graph
                result = await self.graph.ainvoke(
                    {"messages": lc_messages, "iteration": 0, "tool_calls": []},
                    config,
                )

                # Extract final response
                final_messages = result["messages"]
                final_response = None

                for msg in reversed(final_messages):
                    if isinstance(msg, AIMessage):
                        final_response = msg
                        break

                # Collect tool calls from the conversation
                for msg in final_messages:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_calls.append({
                                "name": tc["name"],
                                "arguments": tc["args"],
                            })
                    elif isinstance(msg, ToolMessage):
                        # Find matching tool call and add result
                        for tc in tool_calls:
                            if tc.get("name") == msg.name:
                                tc["result"] = msg.content
                                break

                duration_ms = (time.time() - start_time) * 1000

                return {
                    "content": final_response.content if final_response else "",
                    "tool_calls": tool_calls,
                    "iterations": result.get("iteration", 0),
                    "total_tokens": self._extract_token_usage(final_response),
                    "duration_ms": duration_ms,
                }

            except asyncio.TimeoutError:
                logger.error("Agent timeout", session_id=session_id)
                raise
            except Exception as e:
                logger.error("Agent error", error=str(e), session_id=session_id)
                raise

    async def chat_stream(
        self,
        messages: list[dict],
        session_id: str,
        model: Optional[str] = None,
        max_iterations: Optional[int] = None,
    ) -> AsyncGenerator[dict, None]:
        """
        Stream a chat response.
        
        Yields events for:
        - thinking: Agent is processing
        - tool_call: Tool is being called
        - tool_result: Tool returned a result
        - content: Response content chunk
        - done: Stream complete
        """
        # Update session
        self._update_session(session_id, len(messages))

        # Convert messages
        lc_messages = self._convert_messages(messages)

        config = {
            "configurable": {
                "thread_id": session_id,
            }
        }

        yield {"type": "thinking", "data": {"message": "Processing request..."}}

        try:
            async for event in self.graph.astream_events(
                {"messages": lc_messages, "iteration": 0, "tool_calls": []},
                config,
                version="v2",
            ):
                kind = event["event"]

                if kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if hasattr(chunk, "content") and chunk.content:
                        yield {
                            "type": "content",
                            "data": {"content": chunk.content},
                        }

                elif kind == "on_tool_start":
                    yield {
                        "type": "tool_call",
                        "data": {
                            "name": event["name"],
                            "input": event["data"].get("input", {}),
                        },
                    }

                elif kind == "on_tool_end":
                    yield {
                        "type": "tool_result",
                        "data": {
                            "name": event["name"],
                            "output": str(event["data"].get("output", "")),
                        },
                    }

            yield {"type": "done", "data": {"session_id": session_id}}

        except Exception as e:
            logger.error("Stream error", error=str(e), session_id=session_id)
            yield {"type": "error", "data": {"error": str(e)}}

    def _convert_messages(self, messages: list[dict]) -> list[BaseMessage]:
        """Convert dict messages to LangChain format."""
        result = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                result.append(SystemMessage(content=content))
            elif role == "user":
                result.append(HumanMessage(content=content))
            elif role == "assistant":
                result.append(AIMessage(content=content))
            else:
                result.append(HumanMessage(content=content))

        return result

    def _extract_token_usage(self, message: Optional[AIMessage]) -> Optional[int]:
        """Extract token usage from response metadata."""
        if not message or not hasattr(message, "response_metadata"):
            return None

        usage = message.response_metadata.get("usage", {})
        return usage.get("total_tokens")

    def _update_session(self, session_id: str, message_count: int) -> None:
        """Update or create session info."""
        now = datetime.utcnow()

        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.last_activity = now
            session.message_count += message_count
        else:
            self._sessions[session_id] = SessionInfo(
                session_id=session_id,
                created_at=now,
                last_activity=now,
                message_count=message_count,
            )

        # Clean up old sessions
        self._cleanup_sessions()

    def _cleanup_sessions(self) -> None:
        """Remove expired sessions."""
        now = datetime.utcnow()
        ttl = self.settings.session.ttl
        max_sessions = self.settings.session.max_sessions

        # Remove expired sessions
        expired = [
            sid
            for sid, session in self._sessions.items()
            if (now - session.last_activity).total_seconds() > ttl
        ]
        for sid in expired:
            del self._sessions[sid]

        # If still over limit, remove oldest
        if len(self._sessions) > max_sessions:
            sorted_sessions = sorted(
                self._sessions.items(),
                key=lambda x: x[1].last_activity,
            )
            for sid, _ in sorted_sessions[: len(self._sessions) - max_sessions]:
                del self._sessions[sid]

    def get_builtin_tools(self) -> list:
        """Get list of built-in tools."""
        return self.tools

    def add_tools(self, tools: list) -> None:
        """Add additional tools (e.g., from MCP)."""
        self.tools.extend(tools)
        # Rebuild graph with new tools
        self._build_graph()
        logger.info(f"Added {len(tools)} tools, total: {len(self.tools)}")

    def list_sessions(self) -> list[dict]:
        """List all active sessions."""
        return [
            {
                "session_id": s.session_id,
                "created_at": s.created_at,
                "last_activity": s.last_activity,
                "message_count": s.message_count,
            }
            for s in self._sessions.values()
        ]

    def get_session(self, session_id: str) -> Optional[dict]:
        """Get session details."""
        session = self._sessions.get(session_id)
        if session:
            return {
                "session_id": session.session_id,
                "created_at": session.created_at,
                "last_activity": session.last_activity,
                "message_count": session.message_count,
            }
        return None

    def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    async def check_llm_health(self) -> str:
        """Check LLM gateway health."""
        if self.llm:
            return await self.llm.check_health()
        return "not_initialized"

    async def cleanup(self) -> None:
        """Cleanup resources."""
        if self.llm:
            await self.llm.close()
        self._sessions.clear()
        logger.info("Agent cleanup complete")
