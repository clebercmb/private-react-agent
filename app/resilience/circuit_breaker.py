"""Circuit breaker implementation for resilience."""

import asyncio
from datetime import datetime
from enum import Enum
from functools import wraps
from typing import Any, Callable, Optional

import structlog

logger = structlog.get_logger()


class CircuitState(Enum):
    """Circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """
    Async-compatible circuit breaker implementation.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Circuit is tripped, requests fail fast
    - HALF_OPEN: Testing if service has recovered
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: int = 30,
        expected_exceptions: tuple = (Exception,),
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exceptions = expected_exceptions

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: Optional[datetime] = None
        self._last_success_time: Optional[datetime] = None
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        """Get current circuit state."""
        return self._state

    @property
    def failure_count(self) -> int:
        """Get current failure count."""
        return self._failure_count

    @property
    def last_failure(self) -> Optional[datetime]:
        """Get last failure time."""
        return self._last_failure_time

    async def _check_state(self) -> CircuitState:
        """Check and potentially update circuit state."""
        async with self._lock:
            if self._state == CircuitState.OPEN:
                if self._last_failure_time:
                    elapsed = (
                        datetime.utcnow() - self._last_failure_time
                    ).total_seconds()
                    if elapsed >= self.recovery_timeout:
                        logger.info(
                            "Circuit breaker entering half-open state",
                            name=self.name,
                            elapsed_seconds=elapsed,
                        )
                        self._state = CircuitState.HALF_OPEN
            return self._state

    async def _record_success(self):
        """Record a successful call."""
        async with self._lock:
            self._failure_count = 0
            self._last_success_time = datetime.utcnow()
            if self._state == CircuitState.HALF_OPEN:
                logger.info("Circuit breaker closed after recovery", name=self.name)
                self._state = CircuitState.CLOSED

    async def _record_failure(self, error: Exception):
        """Record a failed call."""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = datetime.utcnow()

            if self._state == CircuitState.HALF_OPEN:
                logger.warning(
                    "Circuit breaker reopened after failed recovery",
                    name=self.name,
                    error=str(error),
                )
                self._state = CircuitState.OPEN
            elif self._failure_count >= self.failure_threshold:
                logger.warning(
                    "Circuit breaker opened",
                    name=self.name,
                    failure_count=self._failure_count,
                    error=str(error),
                )
                self._state = CircuitState.OPEN

    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute a function with circuit breaker protection."""
        state = await self._check_state()

        if state == CircuitState.OPEN:
            raise CircuitBreakerOpenError(
                f"Circuit breaker '{self.name}' is open. "
                f"Recovery in {self.recovery_timeout}s."
            )

        try:
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            await self._record_success()
            return result
        except self.expected_exceptions as e:
            await self._record_failure(e)
            raise

    def reset(self):
        """Reset the circuit breaker to closed state."""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time = None
        logger.info("Circuit breaker reset", name=self.name)

    def get_status(self) -> dict:
        """Get circuit breaker status."""
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "last_failure": self._last_failure_time,
        }


class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open."""

    pass


# Global circuit breaker instances
_llm_circuit_breaker = CircuitBreaker(
    name="llm_gateway",
    failure_threshold=5,
    recovery_timeout=30,
)

_mcp_circuit_breaker = CircuitBreaker(
    name="mcp_gateway",
    failure_threshold=3,
    recovery_timeout=60,
)


def llm_circuit_breaker(func: Callable) -> Callable:
    """Decorator for LLM gateway circuit breaker."""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        return await _llm_circuit_breaker.call(func, *args, **kwargs)

    return wrapper


def mcp_circuit_breaker(func: Callable) -> Callable:
    """Decorator for MCP gateway circuit breaker."""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        return await _mcp_circuit_breaker.call(func, *args, **kwargs)

    return wrapper


def get_circuit_breaker_status() -> list[dict]:
    """Get status of all circuit breakers."""
    return [
        _llm_circuit_breaker.get_status(),
        _mcp_circuit_breaker.get_status(),
    ]


def reset_circuit_breakers():
    """Reset all circuit breakers."""
    _llm_circuit_breaker.reset()
    _mcp_circuit_breaker.reset()
