# LangGraph Agent Template

A production-ready LangGraph ReAct agent template designed to run within the platform ecosystem. It ships with platform contracts (registry, tracing, metrics), a FastAPI service layer, and Docker packaging — ready for teams to clone, customise, and deploy.

## Assumptions

- **AWS Bedrock** is the LLM provider, accessed through a platform gateway (set via `GATEWAY_URL`).
- **Langfuse** is the observability backend; traces are exported over OTLP/HTTP.
- **AWS Parameter Store** and **Secrets Manager** are available in deployed environments (gracefully degraded when absent).
- All agent instances register with a central **platform registry** for discovery and health monitoring.
- The agent runs behind an API gateway that terminates TLS; the agent itself serves plain HTTP on port 8080.
- IAM role-based authentication is used for all AWS access — credentials are never hardcoded.

## Quickstart

### 1. Clone and configure

```bash
git clone <repo-url> my-agent && cd my-agent
cp .env.example .env
```

Edit `.env` and fill in all values. Then edit `manifest.yaml` and set your team name, email, cost centre, and environment.

### 2. Run with Docker Compose

```bash
docker compose up --build
```

This starts four services:

| Service | Description | Port |
|---------|-------------|------|
| `agent` | Your LangGraph agent | 8080 |
| `langfuse` | Trace viewer UI | 3000 |
| `postgres` | Langfuse persistence | 5432 |
| `mock-registry` | Accepts register/heartbeat/deregister calls | 1080 |

### 3. Test it

```bash
curl -X POST http://localhost:8080/invoke \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello, what can you do?"}'
```

## Project Structure

```
langgraph-agent/
├── agent/              # LangGraph graph, nodes, state, tools
│   ├── graph.py        # Graph definition and compilation
│   ├── nodes.py        # call_model and call_tools node implementations
│   ├── state.py        # AgentState TypedDict
│   └── tools.py        # Tool functions available to the agent
├── platform/           # Platform contracts (do not modify without coordination)
│   ├── config.py       # Configuration loading with priority chain
│   ├── registry.py     # Agent registration, heartbeat, deregistration
│   ├── tracing.py      # OpenTelemetry + LangGraph callback handler
│   ├── secrets.py      # AWS Secrets Manager resolution
│   └── middleware.py   # Request ID and CORS middleware
├── api/                # FastAPI application
│   ├── server.py       # App with lifespan, middleware, router mounting
│   └── endpoints/      # One file per endpoint
├── tests/              # Pytest test suite
├── manifest.yaml       # Agent identity and capability declaration
├── pyproject.toml      # Poetry dependency specification
├── Dockerfile          # Multi-stage production build
└── docker-compose.yml  # Local development stack
```

## Adding New Tools

1. Open `agent/tools.py`.
2. Write a function decorated with `@tool` from `langchain_core.tools`:

```python
@tool
def my_new_tool(param: str) -> str:
    """Description that the LLM sees when deciding to use this tool."""
    return do_something(param)
```

3. Add it to the `TOOLS` list at the bottom of the file.

The graph automatically picks up all tools in the `TOOLS` list — no other changes needed.

## Adding New Graph Nodes

1. Add a node function in `agent/nodes.py`:

```python
def my_node(state: AgentState, config: RunnableConfig) -> dict:
    # Process state, return partial update
    return {"messages": [...]}
```

2. Register the node and its edges in `agent/graph.py`:

```python
graph.add_node("my_node", my_node)
graph.add_edge("my_node", "call_model")  # or wherever it should route
```

## Declaring Capabilities

Capabilities in `manifest.yaml` tell the platform what this agent can do. Add a new entry under `capabilities`:

```yaml
capabilities:
  - slug: "summarise-document"
    description: "Summarise a document given its text content."
    input_schema:
      type: object
      properties:
        document_text:
          type: string
      required: [document_text]
    output_schema:
      type: object
      properties:
        summary:
          type: string
```

The `/capabilities` endpoint automatically reflects changes to this file.

## Running Tests

```bash
# Install dev dependencies
poetry install --with dev

# Run the full suite
poetry run pytest -v

# With coverage
poetry run pytest --cov=agent --cov=platform --cov=api -v
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness probe — returns status, uptime, version, agent name |
| `GET` | `/ready` | Deep readiness check — verifies registry, secrets, and model endpoint are reachable. Returns 200 or 503 |
| `GET` | `/metrics` | Prometheus text-format metrics: LLM calls/tokens/latency, tool calls, active threads, uptime |
| `GET` | `/details` | Full manifest + runtime info (Python version, orchestrator version, active threads, model status) |
| `GET` | `/capabilities` | JSON array of capability descriptors with slug, description, and schemas |
| `GET` | `/config` | Current resolved configuration with all secret values redacted to `***` |
| `GET` | `/threads` | List of active conversation threads with thread_id, timestamps, and message count |
| `GET` | `/traces` | Last N traces from the in-memory buffer (default 20, configurable via `?limit=`) |
| `POST` | `/invoke` | Run a user message through the agent. Accepts `input`, optional `thread_id`, optional `metadata` |
| `POST` | `/shutdown` | Graceful shutdown: stops new requests, waits for in-flight work, flushes traces, deregisters |

## Platform Contracts

The `platform/` package implements contracts that the platform relies on. Every file includes comments explaining **why** the code exists.

### Files teams must not modify

| File | Purpose |
|------|---------|
| `platform/registry.py` | Registration, heartbeat, and deregistration lifecycle |
| `platform/tracing.py` | OpenTelemetry span emission and trace buffering |
| `platform/middleware.py` | X-Request-ID injection |
| `platform/config.py` | Configuration priority chain (Parameter Store → env → .env) |
| `platform/secrets.py` | `sm://` secret reference resolution |

Modifying these files can break platform-wide observability, cost attribution, and service discovery. Coordinate with the platform team before making changes.

### How contracts work

1. **Config** — `platform/config.py` loads settings in strict priority order: AWS Parameter Store overrides environment variables which override `.env` defaults. This ensures deployed environments always use infrastructure-managed values.

2. **Registry** — On startup the agent posts its full manifest to the registry. A background task sends a heartbeat every 30 seconds. On SIGTERM/SIGINT the agent deregisters. If the registry is unreachable at any point, the agent logs a warning and continues.

3. **Tracing** — Every LLM call, tool call, and chain step produces an OpenTelemetry span with mandatory attributes (`agent.name`, `agent.version`, `tenant.team`, `environment`, `thread_id`). Spans are exported to Langfuse via OTLP/HTTP.

4. **Secrets** — Any config value prefixed with `sm://` is resolved from AWS Secrets Manager at startup. If resolution fails the placeholder remains and a warning is logged.

## Environment Promotion (dev → uat → prod)

1. **Set `ENVIRONMENT`** in your deployment configuration (e.g. ECS task definition, Kubernetes manifest) to `uat` or `prod`.

2. **Populate Parameter Store** at `/{env}/{agent_name}/` with environment-specific values. These automatically override `.env` defaults.

3. **Store secrets** in AWS Secrets Manager and reference them in Parameter Store as `sm://secret-name`.

4. **Update `manifest.yaml`** — set `environment` to the target tier. The registry uses this to route traffic to the correct pool of agents.

5. **Deploy** using your CI/CD pipeline. The agent will automatically register with the registry in the target environment, begin sending heartbeats, and start exporting traces to the environment's Langfuse instance.

The same Docker image works across all environments — behaviour differences are driven entirely by configuration.