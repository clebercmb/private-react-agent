"""Built-in tools for the ReAct agent."""

import ast
import asyncio
import io
import math
import os
import re
import sys
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Any, Optional, Type

import aiofiles
import httpx
import structlog
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from .config import Settings, ToolsConfig

logger = structlog.get_logger()


# Tool Input Schemas
class CalculatorInput(BaseModel):
    """Input for calculator tool."""

    expression: str = Field(description="Mathematical expression to evaluate")


class PythonExecutorInput(BaseModel):
    """Input for Python executor tool."""

    code: str = Field(description="Python code to execute")


class WebSearchInput(BaseModel):
    """Input for web search tool."""

    query: str = Field(description="Search query")
    num_results: int = Field(default=5, description="Number of results to return")


class FileOperationInput(BaseModel):
    """Input for file operation tool."""

    operation: str = Field(description="Operation: read, write, list, delete")
    path: str = Field(description="File or directory path")
    content: Optional[str] = Field(default=None, description="Content for write operation")


class DatabaseInput(BaseModel):
    """Input for database tool."""

    query: str = Field(description="SQL query to execute")
    database: str = Field(default="default", description="Database name")


class HTTPRequestInput(BaseModel):
    """Input for HTTP request tool."""

    method: str = Field(default="GET", description="HTTP method")
    url: str = Field(description="URL to request")
    headers: Optional[dict[str, str]] = Field(default=None, description="Request headers")
    body: Optional[str] = Field(default=None, description="Request body")
    timeout: int = Field(default=30, description="Request timeout in seconds")


class EmailInput(BaseModel):
    """Input for email tool."""

    to: str = Field(description="Recipient email address")
    subject: str = Field(description="Email subject")
    body: str = Field(description="Email body")
    html: bool = Field(default=False, description="Send as HTML")


# Tool Implementations
class CalculatorTool(BaseTool):
    """Safe mathematical expression calculator."""

    name: str = "calculator"
    description: str = (
        "Evaluate mathematical expressions safely. "
        "Supports basic arithmetic, trigonometry, and common math functions. "
        "Example: '2 + 2', 'sin(3.14159)', 'sqrt(16)'"
    )
    args_schema: Type[BaseModel] = CalculatorInput

    # Safe math functions
    _safe_functions: dict = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "floor": math.floor,
        "ceil": math.ceil,
        "pi": math.pi,
        "e": math.e,
    }

    def _run(self, expression: str) -> str:
        """Evaluate a mathematical expression."""
        try:
            # Parse the expression to AST
            tree = ast.parse(expression, mode="eval")

            # Validate the AST contains only safe operations
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        if node.func.id not in self._safe_functions:
                            return f"Error: Function '{node.func.id}' is not allowed"
                    else:
                        return "Error: Only simple function calls are allowed"
                elif isinstance(node, ast.Name):
                    if node.id not in self._safe_functions:
                        return f"Error: Variable '{node.id}' is not allowed"

            # Evaluate safely
            result = eval(
                compile(tree, "<expression>", "eval"),
                {"__builtins__": {}},
                self._safe_functions,
            )
            return str(result)

        except SyntaxError as e:
            return f"Syntax error: {e}"
        except Exception as e:
            return f"Error: {e}"


class PythonExecutorTool(BaseTool):
    """Sandboxed Python code executor."""

    name: str = "python_executor"
    description: str = (
        "Execute Python code in a sandboxed environment. "
        "Use for data processing, calculations, or simple scripts. "
        "Has access to standard library modules: math, json, re, datetime, collections."
    )
    args_schema: Type[BaseModel] = PythonExecutorInput
    timeout: int = 30

    # Allowed modules
    _allowed_modules: set = {
        "math",
        "json",
        "re",
        "datetime",
        "collections",
        "itertools",
        "functools",
        "operator",
        "string",
        "random",
        "statistics",
    }

    def _run(self, code: str) -> str:
        """Execute Python code with restrictions."""
        # Check for dangerous patterns
        dangerous_patterns = [
            r"\bimport\s+os\b",
            r"\bimport\s+sys\b",
            r"\bimport\s+subprocess\b",
            r"\bimport\s+shutil\b",
            r"\b__import__\b",
            r"\beval\b",
            r"\bexec\b",
            r"\bopen\s*\(",
            r"\bfile\s*\(",
            r"\bcompile\b",
            r"\bglobals\b",
            r"\blocals\b",
            r"\bgetattr\b",
            r"\bsetattr\b",
            r"\bdelattr\b",
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, code):
                return f"Error: Dangerous pattern detected: {pattern}"

        # Create restricted globals
        restricted_globals = {
            "__builtins__": {
                "print": print,
                "len": len,
                "range": range,
                "enumerate": enumerate,
                "zip": zip,
                "map": map,
                "filter": filter,
                "sorted": sorted,
                "reversed": reversed,
                "list": list,
                "dict": dict,
                "set": set,
                "tuple": tuple,
                "str": str,
                "int": int,
                "float": float,
                "bool": bool,
                "abs": abs,
                "min": min,
                "max": max,
                "sum": sum,
                "round": round,
                "isinstance": isinstance,
                "type": type,
                "True": True,
                "False": False,
                "None": None,
            }
        }

        # Import allowed modules
        import importlib

        for module_name in self._allowed_modules:
            try:
                restricted_globals[module_name] = importlib.import_module(module_name)
            except ImportError:
                pass

        # Capture output
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                exec(code, restricted_globals)

            output = stdout_capture.getvalue()
            errors = stderr_capture.getvalue()

            result = ""
            if output:
                result += f"Output:\n{output}"
            if errors:
                result += f"\nErrors:\n{errors}"
            if not result:
                result = "Code executed successfully (no output)"

            return result

        except Exception as e:
            return f"Execution error: {type(e).__name__}: {e}"


class WebSearchTool(BaseTool):
    """Web search tool using configurable API."""

    name: str = "web_search"
    description: str = (
        "Search the web for information. "
        "Returns relevant search results with titles, URLs, and snippets."
    )
    args_schema: Type[BaseModel] = WebSearchInput
    api_url: Optional[str] = None
    api_key: Optional[str] = None

    def _run(self, query: str, num_results: int = 5) -> str:
        """Perform a web search."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self._arun(query, num_results)
        )

    async def _arun(self, query: str, num_results: int = 5) -> str:
        """Perform an async web search."""
        if not self.api_url:
            return "Web search is not configured. Set WEB_SEARCH_API_URL."

        try:
            async with httpx.AsyncClient() as client:
                headers = {}
                if self.api_key:
                    headers["Authorization"] = f"Bearer {self.api_key}"

                response = await client.get(
                    self.api_url,
                    params={"q": query, "num": num_results},
                    headers=headers,
                    timeout=30,
                )
                response.raise_for_status()
                data = response.json()

                results = []
                for item in data.get("results", [])[:num_results]:
                    results.append(
                        f"- {item.get('title', 'No title')}\n"
                        f"  URL: {item.get('url', 'No URL')}\n"
                        f"  {item.get('snippet', 'No description')}"
                    )

                if results:
                    return "\n\n".join(results)
                return "No results found"

        except Exception as e:
            return f"Search error: {e}"


class FileOperationTool(BaseTool):
    """File operation tool with path restrictions."""

    name: str = "file_operation"
    description: str = (
        "Perform file operations: read, write, list, delete. "
        "Operations are restricted to allowed paths for security."
    )
    args_schema: Type[BaseModel] = FileOperationInput
    allowed_paths: list[str] = ["/tmp", "/data"]

    def _is_path_allowed(self, path: str) -> bool:
        """Check if path is within allowed directories."""
        abs_path = os.path.abspath(path)
        return any(
            abs_path.startswith(os.path.abspath(allowed))
            for allowed in self.allowed_paths
        )

    def _run(
        self, operation: str, path: str, content: Optional[str] = None
    ) -> str:
        """Perform file operation."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self._arun(operation, path, content)
        )

    async def _arun(
        self, operation: str, path: str, content: Optional[str] = None
    ) -> str:
        """Perform async file operation."""
        if not self._is_path_allowed(path):
            return f"Error: Path '{path}' is not in allowed directories: {self.allowed_paths}"

        try:
            if operation == "read":
                async with aiofiles.open(path, "r") as f:
                    return await f.read()

            elif operation == "write":
                if content is None:
                    return "Error: Content required for write operation"
                os.makedirs(os.path.dirname(path), exist_ok=True)
                async with aiofiles.open(path, "w") as f:
                    await f.write(content)
                return f"Successfully wrote to {path}"

            elif operation == "list":
                if os.path.isdir(path):
                    items = os.listdir(path)
                    return "\n".join(items) if items else "Directory is empty"
                return f"Error: {path} is not a directory"

            elif operation == "delete":
                if os.path.isfile(path):
                    os.remove(path)
                    return f"Successfully deleted {path}"
                return f"Error: {path} is not a file"

            else:
                return f"Error: Unknown operation '{operation}'. Use: read, write, list, delete"

        except FileNotFoundError:
            return f"Error: File not found: {path}"
        except PermissionError:
            return f"Error: Permission denied: {path}"
        except Exception as e:
            return f"Error: {e}"


class DatabaseTool(BaseTool):
    """Database query tool for PostgreSQL/MySQL."""

    name: str = "database"
    description: str = (
        "Execute SQL queries against configured databases. "
        "Supports SELECT queries for data retrieval."
    )
    args_schema: Type[BaseModel] = DatabaseInput
    connection_strings: dict[str, str] = {}

    def _run(self, query: str, database: str = "default") -> str:
        """Execute database query."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self._arun(query, database)
        )

    async def _arun(self, query: str, database: str = "default") -> str:
        """Execute async database query."""
        # Only allow SELECT queries for safety
        query_upper = query.strip().upper()
        if not query_upper.startswith("SELECT"):
            return "Error: Only SELECT queries are allowed for safety"

        conn_string = self.connection_strings.get(database)
        if not conn_string:
            return f"Error: Database '{database}' not configured"

        try:
            if conn_string.startswith("postgresql"):
                import asyncpg

                conn = await asyncpg.connect(conn_string)
                try:
                    rows = await conn.fetch(query)
                    if not rows:
                        return "No results"
                    # Format results
                    headers = list(rows[0].keys())
                    result = [" | ".join(headers)]
                    result.append("-" * len(result[0]))
                    for row in rows[:100]:  # Limit results
                        result.append(" | ".join(str(v) for v in row.values()))
                    return "\n".join(result)
                finally:
                    await conn.close()

            elif conn_string.startswith("mysql"):
                import aiomysql

                # Parse connection string
                # mysql://user:pass@host:port/db
                parts = conn_string.replace("mysql://", "").split("@")
                user_pass = parts[0].split(":")
                host_port_db = parts[1].split("/")
                host_port = host_port_db[0].split(":")

                conn = await aiomysql.connect(
                    host=host_port[0],
                    port=int(host_port[1]) if len(host_port) > 1 else 3306,
                    user=user_pass[0],
                    password=user_pass[1] if len(user_pass) > 1 else "",
                    db=host_port_db[1] if len(host_port_db) > 1 else "",
                )
                try:
                    async with conn.cursor() as cur:
                        await cur.execute(query)
                        rows = await cur.fetchall()
                        if not rows:
                            return "No results"
                        return "\n".join(str(row) for row in rows[:100])
                finally:
                    conn.close()

            else:
                return f"Error: Unsupported database type"

        except Exception as e:
            return f"Database error: {e}"


class HTTPRequestTool(BaseTool):
    """HTTP request tool for API calls."""

    name: str = "http_request"
    description: str = (
        "Make HTTP requests to APIs. "
        "Supports GET, POST, PUT, DELETE methods."
    )
    args_schema: Type[BaseModel] = HTTPRequestInput

    def _run(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict[str, str]] = None,
        body: Optional[str] = None,
        timeout: int = 30,
    ) -> str:
        """Make HTTP request."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self._arun(url, method, headers, body, timeout)
        )

    async def _arun(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[dict[str, str]] = None,
        body: Optional[str] = None,
        timeout: int = 30,
    ) -> str:
        """Make async HTTP request."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.request(
                    method=method.upper(),
                    url=url,
                    headers=headers,
                    content=body,
                    timeout=timeout,
                )

                result = f"Status: {response.status_code}\n"
                result += f"Headers: {dict(response.headers)}\n"

                # Try to parse as JSON, otherwise return text
                try:
                    import json

                    data = response.json()
                    result += f"Body:\n{json.dumps(data, indent=2)}"
                except:
                    text = response.text[:5000]  # Limit response size
                    result += f"Body:\n{text}"

                return result

        except httpx.TimeoutException:
            return f"Error: Request timed out after {timeout}s"
        except Exception as e:
            return f"Error: {e}"


class EmailTool(BaseTool):
    """Email sending tool via SMTP."""

    name: str = "email"
    description: str = (
        "Send emails via SMTP. "
        "Requires SMTP configuration to be set up."
    )
    args_schema: Type[BaseModel] = EmailInput
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_user: Optional[str] = None
    smtp_password: Optional[str] = None
    from_address: Optional[str] = None

    def _run(
        self, to: str, subject: str, body: str, html: bool = False
    ) -> str:
        """Send email."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(
            self._arun(to, subject, body, html)
        )

    async def _arun(
        self, to: str, subject: str, body: str, html: bool = False
    ) -> str:
        """Send async email."""
        if not all([self.smtp_host, self.smtp_user, self.smtp_password]):
            return "Error: SMTP not configured"

        try:
            import aiosmtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.from_address or self.smtp_user
            msg["To"] = to

            content_type = "html" if html else "plain"
            msg.attach(MIMEText(body, content_type))

            await aiosmtplib.send(
                msg,
                hostname=self.smtp_host,
                port=self.smtp_port,
                username=self.smtp_user,
                password=self.smtp_password,
                start_tls=True,
            )

            return f"Email sent successfully to {to}"

        except Exception as e:
            return f"Email error: {e}"


def create_tools(settings: Settings) -> list[BaseTool]:
    """Create and configure all enabled tools."""
    tools = []
    config = settings.tools

    if config.calculator.enabled:
        tools.append(CalculatorTool())

    if config.python_executor.enabled:
        tool = PythonExecutorTool()
        tool.timeout = config.python_executor.timeout
        tools.append(tool)

    if config.web_search.enabled:
        tool = WebSearchTool()
        tool.api_url = config.web_search_api_url
        tool.api_key = config.web_search_api_key
        tools.append(tool)

    if config.file_operation.enabled:
        tool = FileOperationTool()
        tool.allowed_paths = config.allowed_paths
        tools.append(tool)

    if config.database.enabled:
        tool = DatabaseTool()
        # Connection strings would be loaded from config
        tools.append(tool)

    if config.http_request.enabled:
        tools.append(HTTPRequestTool())

    if config.email.enabled:
        tool = EmailTool()
        # SMTP config would be loaded from settings
        tools.append(tool)

    logger.info(f"Created {len(tools)} tools", tools=[t.name for t in tools])
    return tools
