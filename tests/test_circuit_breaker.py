"""Tests for circuit breaker."""

import pytest
import asyncio
from datetime import datetime

from app.resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    CircuitBreakerOpenError,
)


class TestCircuitBreaker:
    """Tests for circuit breaker."""

    def setup_method(self):
        """Set up test fixtures."""
        self.cb = CircuitBreaker(
            name="test",
            failure_threshold=3,
            recovery_timeout=1,
        )

    @pytest.mark.asyncio
    async def test_initial_state_closed(self):
        """Test that initial state is closed."""
        assert self.cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_successful_call(self):
        """Test successful call passes through."""
        async def success():
            return "success"

        result = await self.cb.call(success)
        assert result == "success"
        assert self.cb.state == CircuitState.CLOSED
        assert self.cb.failure_count == 0

    @pytest.mark.asyncio
    async def test_failure_increments_count(self):
        """Test that failures increment the count."""
        async def fail():
            raise Exception("test error")

        with pytest.raises(Exception):
            await self.cb.call(fail)

        assert self.cb.failure_count == 1
        assert self.cb.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_circuit_opens_after_threshold(self):
        """Test that circuit opens after failure threshold."""
        async def fail():
            raise Exception("test error")

        for _ in range(3):
            with pytest.raises(Exception):
                await self.cb.call(fail)

        assert self.cb.state == CircuitState.OPEN
        assert self.cb.failure_count == 3

    @pytest.mark.asyncio
    async def test_open_circuit_rejects_calls(self):
        """Test that open circuit rejects calls."""
        async def fail():
            raise Exception("test error")

        # Trip the circuit
        for _ in range(3):
            with pytest.raises(Exception):
                await self.cb.call(fail)

        # Next call should be rejected
        async def success():
            return "success"

        with pytest.raises(CircuitBreakerOpenError):
            await self.cb.call(success)

    @pytest.mark.asyncio
    async def test_circuit_enters_half_open(self):
        """Test that circuit enters half-open after recovery timeout."""
        async def fail():
            raise Exception("test error")

        # Trip the circuit
        for _ in range(3):
            with pytest.raises(Exception):
                await self.cb.call(fail)

        assert self.cb.state == CircuitState.OPEN

        # Wait for recovery timeout
        await asyncio.sleep(1.1)

        # Check state (should transition to half-open)
        state = await self.cb._check_state()
        assert state == CircuitState.HALF_OPEN

    @pytest.mark.asyncio
    async def test_successful_call_closes_half_open(self):
        """Test that successful call in half-open closes circuit."""
        async def fail():
            raise Exception("test error")

        async def success():
            return "success"

        # Trip the circuit
        for _ in range(3):
            with pytest.raises(Exception):
                await self.cb.call(fail)

        # Wait for recovery
        await asyncio.sleep(1.1)

        # Successful call should close circuit
        result = await self.cb.call(success)
        assert result == "success"
        assert self.cb.state == CircuitState.CLOSED

    def test_reset(self):
        """Test circuit breaker reset."""
        self.cb._state = CircuitState.OPEN
        self.cb._failure_count = 5

        self.cb.reset()

        assert self.cb.state == CircuitState.CLOSED
        assert self.cb.failure_count == 0

    def test_get_status(self):
        """Test getting circuit breaker status."""
        status = self.cb.get_status()

        assert status["name"] == "test"
        assert status["state"] == "closed"
        assert status["failure_count"] == 0
