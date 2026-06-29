# Private ReAct Agent

A production-ready ReAct (Reasoning and Acting) agent system with LiteLLM gateway integration, MCP support, and comprehensive deployment options.

## Features

- **ReAct Agent**: LangGraph-based agent with structured reasoning and tool use
- **Multi-Provider LLM Support**: OpenAI, Anthropic, Together AI via LiteLLM gateway
- **Built-in Tools**: Calculator, Python executor, file operations, HTTP requests, and more
- **MCP Integration**: Connect to Model Context Protocol servers for extended capabilities
- **API Key Authentication**: Simple, secure API key-based access control
- **Observability**: OpenTelemetry tracing, structured logging, and metrics
- **Resilience**: Circuit breakers, retry logic, and graceful degradation
- **Session Management**: Conversation continuity with configurable storage
- **Production Ready**: Docker Compose and Kubernetes/Helm deployments

## Quick Start

### Prerequisites

- Python 3.12+
- Docker and Docker Compose (for containerized deployment)
- At least one LLM provider API key (OpenAI, Anthropic, or Together AI)

### Local Development

1. **Clone and setup**:
   ```bash
   cd private-react-agent
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Run the agent**:
   ```bash
   uvicorn app.app:app --host 0.0.0.0 --port 8080 --reload
   ```

4. **Test the API**:
   ```bash
   curl -X POST http://localhost:8080/v1/chat \
     -H "X-API-Key: your-api-key" \
     -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "What is 25 * 4?"}]}'
   ```

### Docker Compose Deployment

1. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

2. **Start all services**:
   ```bash
   cd docker
   docker-compose up -d
   ```

3. **View logs**:
   ```bash
   docker-compose logs -f react-agent
   ```

4. **Access services**:
   - Agent API: http://localhost:8080
   - LiteLLM Gateway: http://localhost:4000
   - Jaeger UI: http://localhost:16686

### Kubernetes Deployment

1. **Install with Helm**:
   ```bash
   # Development
   helm install react-agent ./k8s/helm -f ./k8s/helm/values-dev.yaml -n dev --create-namespace

   # Production
   helm install react-agent ./k8s/helm -f ./k8s/helm/values.yaml -n prod --create-namespace
   ```

2. **Port forward for testing**:
   ```bash
   kubectl port-forward svc/react-agent 8080:8080 -n dev
   ```

## API Reference

### Authentication

All protected endpoints require the `X-API-Key` header:
```bash
curl -H "X-API-Key: your-api-key" http://localhost:8080/v1/status
```

### Endpoints

#### Health (No Auth Required)
- `GET /v1/health/liveness` - Process health check
- `GET /v1/health/readiness` - Agent readiness check

#### Chat
- `POST /v1/chat` - Synchronous chat
- `POST /v1/chat/stream` - Streaming chat (SSE)

#### Tools
- `GET /v1/tools` - List available tools
- `POST /v1/tools/refresh` - Refresh MCP tools cache

#### Sessions
- `GET /v1/sessions` - List active sessions
- `GET /v1/sessions/{id}` - Get session details
- `DELETE /v1/sessions/{id}` - Delete session

#### Status
- `GET /v1/status` - Agent status
- `GET /v1/circuit-breakers` - Circuit breaker status

#### Admin
- `POST /v1/admin/api-keys` - Generate new API key
- `DELETE /v1/admin/api-keys/{key}` - Revoke API key
- `GET /v1/admin/api-keys` - List API keys (masked)

### Chat Request Example

```bash
curl -X POST http://localhost:8080/v1/chat \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Calculate the square root of 144 and then multiply by 3"}
    ],
    "session_id": "my-session-123"
  }'
```

### Streaming Example

```bash
curl -X POST http://localhost:8080/v1/chat/stream \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "messages": [{"role": "user", "content": "Write a short poem"}]
  }'
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_KEYS` | Comma-separated API keys | `dev-key-123` |
| `LLM_GATEWAY_URL` | LiteLLM gateway URL | `http://localhost:4000` |
| `LLM_GATEWAY_API_KEY` | LiteLLM API key | - |
| `LLM_MODEL` | Default model | `gpt-4o` |
| `MCP_ENABLED` | Enable MCP integration | `false` |
| `MCP_GATEWAY_URL` | MCP gateway URL | `http://localhost:3000` |
| `SESSION_TTL` | Session TTL (seconds) | `3600` |
| `REDIS_URL` | Redis URL for sessions | - |
| `OTEL_ENABLED` | Enable tracing | `true` |
| `LOG_LEVEL` | Log level | `INFO` |

### JSON5 Configuration

For advanced configuration, create a `config.json5` file. See `config.json5.example` for all options.

## Built-in Tools

| Tool | Description |
|------|-------------|
| `calculator` | Safe mathematical expression evaluation |
| `python_executor` | Sandboxed Python code execution |
| `web_search` | Web search (requires API configuration) |
| `file_operation` | File read/write/list with path restrictions |
| `database` | PostgreSQL/MySQL query execution |
| `http_request` | HTTP requests to external APIs |
| `email` | SMTP email sending |

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Application                      │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────────────┐ │
│  │  Auth   │  │  Chat   │  │  Tools  │  │    Sessions     │ │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────────┬────────┘ │
└───────┼────────────┼────────────┼────────────────┼──────────┘
        │            │            │                │
        ▼            ▼            ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│                      ReAct Agent (LangGraph)                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   Reason    │◄─│   Action    │◄─│   Tool Execution    │  │
│  └──────┬──────┘  └──────┬──────┘  └──────────┬──────────┘  │
└─────────┼────────────────┼─────────────────────┼────────────┘
          │                │                     │
          ▼                ▼                     ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────────┐
│  LiteLLM Gateway│ │  Built-in Tools │ │    MCP Gateway      │
│  (Multi-Provider)│ │  (Calculator,   │ │  (External Tools)   │
│                 │ │   Python, etc.) │ │                     │
└─────────────────┘ └─────────────────┘ └─────────────────────┘
```

## Development

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=app --cov-report=html

# Run specific test file
pytest tests/test_tools.py -v
```

### Code Quality

```bash
# Format code
black app/ tests/

# Lint
ruff check app/ tests/

# Type check
mypy app/
```

## Security Considerations

1. **API Keys**: Store in environment variables or K8s secrets, rotate regularly
2. **Tool Restrictions**: File operations limited to allowed paths, Python executor sandboxed
3. **Network**: Use TLS for external traffic, network policies in K8s
4. **Input Validation**: All inputs validated via Pydantic models

## Monitoring

### Metrics

- Request rate and latency (p50, p95, p99)
- Error rates by endpoint
- Tool execution counts and durations
- Circuit breaker state changes
- Session count and memory usage

### Tracing

Distributed tracing via OpenTelemetry with Jaeger:
- Agent reasoning steps
- Tool executions
- LLM API calls
- MCP tool calls

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request
