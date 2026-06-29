"""LiteLLM Gateway client with circuit breaker and retry logic."""

import json
from typing import Any, AsyncIterator, Iterator, List, Optional, Union

import httpx
import structlog
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import Settings
from .resilience import llm_circuit_breaker

logger = structlog.get_logger()


class LLMGatewayError(Exception):
    """Base exception for LLM gateway errors."""

    pass


class LLMGatewayConnectionError(LLMGatewayError):
    """Connection error to LLM gateway."""

    pass


class LLMGatewayTimeoutError(LLMGatewayError):
    """Timeout error from LLM gateway."""

    pass


class LLMGatewayRateLimitError(LLMGatewayError):
    """Rate limit error from LLM gateway."""

    pass


class LiteLLMGateway(BaseChatModel):
    """
    LangChain-compatible chat model that connects to a LiteLLM gateway.
    
    Features:
    - Circuit breaker protection
    - Retry with exponential backoff
    - Streaming support
    - Tool/function calling support
    """

    gateway_url: str = Field(description="LiteLLM gateway URL")
    api_key: Optional[str] = Field(default=None, description="API key for gateway")
    model_name: str = Field(default="gpt-4o", description="Model to use")
    timeout: int = Field(default=60, description="Request timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum retry attempts")
    temperature: float = Field(default=0.7, description="Model temperature")
    max_tokens: Optional[int] = Field(default=4096, description="Max tokens")

    _client: Optional[httpx.AsyncClient] = None

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, settings: Optional[Settings] = None, **kwargs):
        """Initialize the LiteLLM gateway client."""
        if settings:
            kwargs.setdefault("gateway_url", settings.llm.gateway_url)
            kwargs.setdefault("api_key", settings.llm.api_key)
            kwargs.setdefault("model_name", settings.llm.model)
            kwargs.setdefault("timeout", settings.llm.timeout)
            kwargs.setdefault("max_retries", settings.llm.max_retries)
            kwargs.setdefault("temperature", settings.llm.temperature)
            kwargs.setdefault("max_tokens", settings.llm.max_tokens)

        super().__init__(**kwargs)

    @property
    def _llm_type(self) -> str:
        return "litellm-gateway"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "gateway_url": self.gateway_url,
            "model_name": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            self._client = httpx.AsyncClient(
                base_url=self.gateway_url,
                headers=headers,
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

    async def close(self):
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _convert_messages(self, messages: List[BaseMessage]) -> List[dict]:
        """Convert LangChain messages to OpenAI format."""
        result = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                result.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                message_dict = {"role": "assistant", "content": msg.content}
                if msg.tool_calls:
                    message_dict["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["args"]),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                result.append(message_dict)
            elif isinstance(msg, ToolMessage):
                result.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                })
            else:
                result.append({"role": "user", "content": str(msg.content)})
        return result

    def _parse_response(self, response_data: dict) -> AIMessage:
        """Parse the API response into an AIMessage."""
        choice = response_data["choices"][0]
        message = choice["message"]

        content = message.get("content", "") or ""
        tool_calls = []

        if "tool_calls" in message and message["tool_calls"]:
            for tc in message["tool_calls"]:
                tool_calls.append({
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "args": json.loads(tc["function"]["arguments"]),
                })

        return AIMessage(
            content=content,
            tool_calls=tool_calls,
            response_metadata={
                "model": response_data.get("model"),
                "usage": response_data.get("usage"),
                "finish_reason": choice.get("finish_reason"),
            },
        )

    @llm_circuit_breaker
    async def _acall_api(
        self,
        messages: List[dict],
        tools: Optional[List[dict]] = None,
        stream: bool = False,
        **kwargs,
    ) -> Union[dict, AsyncIterator[dict]]:
        """Make the actual API call with circuit breaker protection."""
        client = await self._get_client()

        payload = {
            "model": kwargs.get("model", self.model_name),
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": stream,
        }

        if self.max_tokens:
            payload["max_tokens"] = kwargs.get("max_tokens", self.max_tokens)

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = kwargs.get("tool_choice", "auto")

        logger.debug(
            "LLM API request",
            model=payload["model"],
            message_count=len(messages),
            has_tools=bool(tools),
            stream=stream,
        )

        try:
            if stream:
                return self._stream_response(client, payload)
            else:
                response = await client.post("/v1/chat/completions", json=payload)
                response.raise_for_status()
                return response.json()

        except httpx.ConnectError as e:
            logger.error("LLM gateway connection error", error=str(e))
            raise LLMGatewayConnectionError(f"Failed to connect to LLM gateway: {e}")
        except httpx.TimeoutException as e:
            logger.error("LLM gateway timeout", error=str(e))
            raise LLMGatewayTimeoutError(f"LLM gateway request timed out: {e}")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                logger.warning("LLM gateway rate limit", error=str(e))
                raise LLMGatewayRateLimitError(f"Rate limited: {e}")
            logger.error("LLM gateway HTTP error", status=e.response.status_code)
            raise LLMGatewayError(f"HTTP error: {e}")

    async def _stream_response(
        self, client: httpx.AsyncClient, payload: dict
    ) -> AsyncIterator[dict]:
        """Stream the response from the API."""
        async with client.stream(
            "POST", "/v1/chat/completions", json=payload
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        continue

    @retry(
        retry=retry_if_exception_type(
            (LLMGatewayConnectionError, LLMGatewayTimeoutError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def _agenerate_with_retry(
        self,
        messages: List[BaseMessage],
        tools: Optional[List[dict]] = None,
        **kwargs,
    ) -> ChatResult:
        """Generate with retry logic."""
        converted_messages = self._convert_messages(messages)
        response_data = await self._acall_api(
            converted_messages, tools=tools, stream=False, **kwargs
        )
        ai_message = self._parse_response(response_data)

        return ChatResult(
            generations=[ChatGeneration(message=ai_message)],
            llm_output={
                "model": response_data.get("model"),
                "usage": response_data.get("usage"),
            },
        )

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> ChatResult:
        """Synchronous generation (not recommended, use async)."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
        )

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> ChatResult:
        """Asynchronous generation."""
        tools = kwargs.pop("tools", None)
        return await self._agenerate_with_retry(messages, tools=tools, **kwargs)

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Asynchronous streaming generation."""
        converted_messages = self._convert_messages(messages)
        tools = kwargs.pop("tools", None)

        async for chunk_data in await self._acall_api(
            converted_messages, tools=tools, stream=True, **kwargs
        ):
            if "choices" in chunk_data and chunk_data["choices"]:
                delta = chunk_data["choices"][0].get("delta", {})
                content = delta.get("content", "")

                if content:
                    chunk = ChatGenerationChunk(
                        message=AIMessageChunk(content=content)
                    )
                    yield chunk

    def bind_tools(self, tools: List[Any], **kwargs) -> "LiteLLMGateway":
        """Bind tools to the model for function calling."""
        tool_defs = []
        for tool in tools:
            if hasattr(tool, "name") and hasattr(tool, "description"):
                tool_def = {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": (
                            tool.args_schema.model_json_schema()
                            if hasattr(tool, "args_schema") and tool.args_schema
                            else {"type": "object", "properties": {}}
                        ),
                    },
                }
                tool_defs.append(tool_def)

        # Return a new instance with tools bound
        return self.__class__(
            gateway_url=self.gateway_url,
            api_key=self.api_key,
            model_name=self.model_name,
            timeout=self.timeout,
            max_retries=self.max_retries,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            _bound_tools=tool_defs,
            **kwargs,
        )

    async def check_health(self) -> str:
        """Check the health of the LLM gateway."""
        try:
            client = await self._get_client()
            response = await client.get("/health")
            if response.status_code == 200:
                return "healthy"
            return f"unhealthy: {response.status_code}"
        except Exception as e:
            return f"error: {str(e)}"
