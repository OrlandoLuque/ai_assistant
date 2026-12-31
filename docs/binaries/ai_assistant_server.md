# `ai_assistant_server` — HTTP API server

| Field | Value |
|---|---|
| Group | Server |
| Binary path | `src/bin/ai_assistant_server.rs` |
| `required-features` | `full` |

## Purpose

HTTP server that puts the library behind a REST API: chat, sessions, configuration, metrics and hardware. It speaks the basic chat format of OpenAI on `/v1/chat/completions`. It has no MCP endpoint: for MCP, use `ai_mcp_server` (stdio) or the `/mcp` route of `ai_assistant_standalone`. It asks for no key until you give it one with `--api-key`.

## Build

```bash
cargo build --release --bin ai_assistant_server --features full
```

## Usage

```bash
ai_assistant_server
ai_assistant_server --port 8090 --api-key mysecret
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness probe |
| GET | `/models` | List available models |
| POST | `/chat` | Send a message (JSON body) |
| POST | `/chat/stream` | SSE streaming responses |
| POST | `/v1/chat/completions` | Chat in the format of OpenAI |
| GET | `/config` | View current server config |
| GET | `/metrics` | Prometheus metrics |
| GET | `/openapi.json` | OpenAPI 3.0 spec |

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/API_REFERENCE.md`](../API_REFERENCE.md)
- [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md)
