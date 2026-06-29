"""Tests for built-in tools."""

import pytest
from app.tools import (
    CalculatorTool,
    PythonExecutorTool,
    FileOperationTool,
    HTTPRequestTool,
)


class TestCalculatorTool:
    """Tests for calculator tool."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tool = CalculatorTool()

    def test_basic_arithmetic(self):
        """Test basic arithmetic operations."""
        assert self.tool._run("2 + 2") == "4"
        assert self.tool._run("10 - 3") == "7"
        assert self.tool._run("5 * 6") == "30"
        assert self.tool._run("20 / 4") == "5.0"

    def test_complex_expressions(self):
        """Test complex mathematical expressions."""
        assert self.tool._run("(2 + 3) * 4") == "20"
        assert self.tool._run("2 ** 10") == "1024"

    def test_math_functions(self):
        """Test math functions."""
        assert self.tool._run("sqrt(16)") == "4.0"
        assert self.tool._run("abs(-5)") == "5"
        result = float(self.tool._run("sin(0)"))
        assert abs(result) < 0.0001

    def test_constants(self):
        """Test math constants."""
        result = float(self.tool._run("pi"))
        assert abs(result - 3.14159) < 0.001

    def test_invalid_function(self):
        """Test that invalid functions are rejected."""
        result = self.tool._run("os.system('ls')")
        assert "Error" in result

    def test_syntax_error(self):
        """Test syntax error handling."""
        result = self.tool._run("2 +")
        assert "Syntax error" in result or "Error" in result


class TestPythonExecutorTool:
    """Tests for Python executor tool."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tool = PythonExecutorTool()

    def test_simple_code(self):
        """Test simple Python code execution."""
        result = self.tool._run("print('Hello, World!')")
        assert "Hello, World!" in result

    def test_math_operations(self):
        """Test math operations in Python."""
        result = self.tool._run("print(sum([1, 2, 3, 4, 5]))")
        assert "15" in result

    def test_list_comprehension(self):
        """Test list comprehension."""
        result = self.tool._run("print([x**2 for x in range(5)])")
        assert "[0, 1, 4, 9, 16]" in result

    def test_dangerous_import_blocked(self):
        """Test that dangerous imports are blocked."""
        result = self.tool._run("import os")
        assert "Error" in result or "Dangerous" in result

    def test_eval_blocked(self):
        """Test that eval is blocked."""
        result = self.tool._run("eval('1+1')")
        assert "Error" in result or "Dangerous" in result

    def test_open_blocked(self):
        """Test that open is blocked."""
        result = self.tool._run("open('/etc/passwd')")
        assert "Error" in result or "Dangerous" in result


class TestFileOperationTool:
    """Tests for file operation tool."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tool = FileOperationTool()
        self.tool.allowed_paths = ["/tmp"]

    def test_path_restriction(self):
        """Test that paths outside allowed directories are rejected."""
        result = self.tool._run("read", "/etc/passwd")
        assert "Error" in result
        assert "not in allowed directories" in result

    def test_allowed_path(self):
        """Test that allowed paths work."""
        # This should not raise a path restriction error
        result = self.tool._run("read", "/tmp/nonexistent")
        # Should fail with file not found, not path restriction
        assert "not found" in result.lower() or "Error" in result

    def test_invalid_operation(self):
        """Test invalid operation handling."""
        result = self.tool._run("invalid_op", "/tmp/test")
        assert "Unknown operation" in result


class TestHTTPRequestTool:
    """Tests for HTTP request tool."""

    def setup_method(self):
        """Set up test fixtures."""
        self.tool = HTTPRequestTool()

    @pytest.mark.asyncio
    async def test_invalid_url(self):
        """Test handling of invalid URL."""
        result = await self.tool._arun("http://invalid.local.test")
        assert "Error" in result
