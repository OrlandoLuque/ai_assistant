# API Reference — ai_assistant HTTP Server

> Version: v30 (2026-09-05)
>
> Base URL: `http://localhost:8090` (default)
>
> All endpoints are available with and without the `/api/v1/` prefix.
> Both `/health` and `/api/v1/health` route to the same handler.
>
> **One exception**: the three [Ollama-compatible endpoints](#ollama-compatible-endpoints)
> are served *only* at their literal paths (`/api/tags`, `/api/chat`, `/api/generate`),
> with no `/api/v1/` alias. That is deliberate — the tools those routes exist for look
> for the exact path Ollama uses, so a prefixed alias would be of no use to them.

---

## Table of Contents

- [Authentication](#authentication)
- [Common Headers](#common-headers)
- [Error Format](#error-format)
- [Endpoints](#endpoints)
  - [GET /health](#get-health)
  - [GET /models](#get-models)
  - [POST /chat](#post-chat)
  - [POST /chat/stream](#post-chatstream)
  - [GET /config](#get-config)
  - [POST /config](#post-config)
  - [GET /metrics](#get-metrics)
  - [GET /hardware](#get-hardware)
  - [GET /benchmarks](#get-benchmarks)
  - [POST /recommend-model](#post-recommend-model)
  - [GET /sessions](#get-sessions)
  - [GET /sessions/{id}](#get-sessionsid)
  - [DELETE /sessions/{id}](#delete-sessionsid)
  - [GET /ws](#get-ws)
  - [GET /openapi.json](#get-openapijson)
- [OpenAI-Compatible Endpoints](#openai-compatible-endpoints)
  - [POST /v1/chat/completions](#post-v1chatcompletions)
  - [GET /v1/models](#get-v1models)
- [Ollama-Compatible Endpoints](#ollama-compatible-endpoints)
  - [GET /api/tags](#get-apitags)
  - [POST /api/chat](#post-apichat)
  - [POST /api/generate](#post-apigenerate)
- [Conversations and Models](#conversations-and-models)
- [Enrichment Pipeline](#enrichment-pipeline)

---

## Authentication

When `auth.enabled = true`, all requests (except exempt paths) must include one of:

| Method | Header | Example |
|--------|--------|---------|
| Bearer Token | `Authorization: Bearer <token>` | `Authorization: Bearer my-secret` |
| API Key | `X-API-Key: <key>` | `X-API-Key: abc123` |

**Exempt paths** (default): `/health`

**Failure response**: `401 Unauthorized`

```json
{
  "error": "Authentication required"
}
```

---

## Common Headers

### Request Headers

| Header | Description | Required |
|--------|-----------|---------|
| `Content-Type` | Must be `application/json` for POST requests | Yes (POST) |
| `Authorization` | Bearer token authentication | When auth enabled |
| `X-API-Key` | API key authentication | When auth enabled |
| `X-Request-Id` | Correlation ID (reused if provided, generated otherwise) | No |
| `Accept-Encoding` | Set to `gzip` to receive compressed responses | No |

### Response Headers

| Header | Description |
|--------|-----------|
| `Content-Type` | `application/json` for most endpoints |
| `X-Request-Id` | 32-character hex correlation ID |
| `Access-Control-Allow-Origin` | CORS origin (configurable) |
| `Access-Control-Allow-Methods` | CORS methods |
| `Access-Control-Allow-Headers` | CORS headers |
| `Content-Encoding` | `gzip` when response is compressed |
| `Retry-After` | Seconds to wait (on 429 responses) |

---

## Error Format

All errors return a structured JSON body:

```json
{
  "error_code": "INVALID_JSON",
  "message": "Failed to parse request body",
  "details": "expected ',' or '}' at line 3 column 1",
  "retry_after_secs": null
}
```

### Error Codes

| Code | HTTP Status | Description |
|------|------------|-----------|
| `INVALID_JSON` | 400 | Malformed JSON in request body |
| `AUTH_FAILED` | 401 | Missing or invalid authentication |
| `RATE_LIMITED` | 429 | Too many requests; check `Retry-After` header |
| `VALIDATION_ERROR` | 422 | Request validation failed (message too long, etc.) |
| `MODEL_ERROR` | 500 | LLM provider returned an error |
| `INTERNAL_ERROR` | 500 | Unexpected server error |
| `NOT_FOUND` | 404 | Unknown endpoint |

### Internal Error Taxonomy (`error_taxonomy::ErrorCode`)

The HTTP `error_code` above is the wire-level taxonomy. Internally, every Rust error
type that crosses a public boundary implements the `ErrorCode` trait and exposes:

- A stable, fine-grained code (e.g. `PROVIDER_RATE_LIMITED`, `ANTHROPIC_API`,
  `RESILIENT_ALL_PROVIDERS_FAILED`)
- Structured fields as `(&'static str, String)` pairs (e.g. `("status_code", "429")`,
  `("provider", "anthropic")`, `("retry_after_ms", "2000")`)
- An optional category for coarse aggregation

Localized human-readable templates live in `errors/en.json` and `errors/es.json`
(83 codes each at V116) with `{field}` placeholders substituted at format time.
The `StructuredError::from_err` adapter collapses any `ErrorCode` implementor into a
serializable `{ code, fields, category? }` shape suitable for JSON logs and OTel
span attributes (`error.code`, `error.fields.*`).

As of V116, 16 types implement the trait: the `AiError` umbrella + 8 sub-types
(`ConfigError`, `ProviderError`, `RagError`, `NetworkError`, `ValidationError`,
`ResourceLimitError`, `IoError`, `SerializationError`), the RAG / embeddings
subsystem types (`RagPipelineError`, `EmbeddingError`, `KpkgError`), and the
provider-call adapters (`AnthropicAdapterError`, `OpenAIAdapterError`, `HfError`,
`ResilientError`). The migration is additive — the inherent `code()` method on
`AiError` still returns the coarse string (`"PROVIDER"`, `"CONFIG"`, …) for API
compatibility; reach for the fine-grained taxonomy via
`<AiError as ErrorCode>::code(&err)` or `StructuredError::from_err(&err)`.

---

## Endpoints

### GET /health

Health check endpoint. Exempt from authentication by default.

**Response**: `200 OK`

```json
{
  "status": "ok",
  "version": "0.1.0",
  "model": "llama2",
  "provider": "Ollama",
  "uptime_secs": 3600,
  "active_sessions": 5,
  "conversation_messages": 42,
  "engines": [
    { "name": "Ollama", "in_use": 1, "max_at_once": 1, "up": true, "served": 12, "failed": 0 }
  ],
  "waiting": 2
}
```

| Field | Type | Description |
|-------|------|-----------|
| `status` | string | Always `"ok"` when server is running |
| `version` | string | Crate version from Cargo.toml |
| `model` | string | Currently selected LLM model |
| `provider` | string | Active LLM provider name |
| `uptime_secs` | integer | Server uptime in seconds |
| `active_sessions` | integer | Number of stored sessions |
| `conversation_messages` | integer | Messages in current conversation |
| `engines` | array | Who answers: places taken and in all, whether requests go to it, and how many it has answered and failed |
| `waiting` | integer | Requests waiting for a place |

---

### GET /models

List available LLM models and current configuration.

**Response**: `200 OK`

```json
[
  {
    "id": "llama2",
    "provider": "Ollama",
    "selected": true
  },
  {
    "id": "gpt-4",
    "provider": "OpenAI",
    "selected": false
  }
]
```

---

### POST /chat

Send a message to the AI assistant (non-streaming).

**Request Body**:

```json
{
  "message": "Hello, how are you?",
  "system_prompt": "You are a helpful assistant.",
  "knowledge_context": "Optional RAG context to include."
}
```

| Field | Type | Required | Description |
|-------|------|---------|-----------|
| `message` | string | Yes | The user message (max: `max_message_length` chars) |
| `system_prompt` | string | No | System prompt override |
| `knowledge_context` | string | No | Additional context for RAG |

**Response**: `200 OK`

```json
{
  "content": "Hello! I'm doing well. How can I help you today?",
  "model": "llama2"
}
```

**Errors**:
- `422` — Message exceeds `max_message_length`
- `500` — LLM provider error

---

### POST /chat/stream

Send a message with Server-Sent Events streaming response.

**Request Body**: Same as `POST /chat`

**Response**: `200 OK` with `Content-Type: text/event-stream`

```
data: {"token":"Hello"}

data: {"token":" how"}

data: {"token":" are"}

data: {"token":" you?"}

data: [DONE]

```

Each SSE event contains a JSON object with a `token` field. The stream ends with
`data: [DONE]` sentinel.

**Headers**:
- `Content-Type: text/event-stream`
- `Cache-Control: no-cache`
- `Connection: keep-alive`

---

### GET /config

Retrieve the current assistant configuration.

**Response**: `200 OK`

```json
{
  "provider": "ollama",
  "model": "llama2",
  "temperature": 0.7,
  "max_history": 20
}
```

---

### POST /config

Update the assistant configuration.

**Request Body**:

```json
{
  "model": "llama3",
  "temperature": 0.5
}
```

Supported fields:
- `model` (string) — Switch the active model
- `temperature` (float) — Adjust generation temperature
- `provider` (string) — Switch the active provider

**Response**: `200 OK`

```json
{
  "status": "updated"
}
```

---

### GET /metrics

Prometheus-format metrics endpoint.

**Response**: `200 OK` with `Content-Type: text/plain`

```
# HELP ai_server_requests_total Total number of HTTP requests.
# TYPE ai_server_requests_total counter
ai_server_requests_total 1234
# HELP ai_server_requests_by_status HTTP requests by status class.
# TYPE ai_server_requests_by_status counter
ai_server_requests_by_status{status="2xx"} 1100
ai_server_requests_by_status{status="4xx"} 120
ai_server_requests_by_status{status="5xx"} 14
# HELP ai_server_request_duration_seconds_total Total time spent processing requests.
# TYPE ai_server_request_duration_seconds_total counter
ai_server_request_duration_seconds_total 45.123456
```

---

### GET /hardware

CPU, RAM and GPU as detected on the host. Probed once and cached, so repeated calls are
cheap and report the same thing.

**Response**: `200 OK`

```json
{ "cpu_cores": 16, "ram_gb": 32, "gpus": [ { "name": "NVIDIA RTX 4080 SUPER", "vram_gb": 16 } ] }
```

---

### GET /benchmarks

The benchmark catalogue this build knows about.

**Response**: `200 OK`

```json
{ "total": 7, "benchmarks": [ { "id": "truthfulqa", "name": "TruthfulQA" } ] }
```

---

### POST /recommend-model

Rank models against this machine's hardware and a set of constraints.

**Only present when the crate is built with the `model-recommender` feature.** Without it
the route answers `404`, like any unknown path — worth knowing before you build a client
around it.

**Request**: both fields optional.

```json
{ "request": { "task": "coding", "max_vram_gb": 16 }, "registry": { "models": [], "families": [] } }
```

`registry` is a models.dev registry, sent whole. `registry_path` was accepted before
0.2.640 and is now an error: a client could use it to ask which files the server has.

**Response**: `200 OK` with the ranked recommendations, or `404` if the feature is absent.

---

### GET /openapi.json

The OpenAPI 3.0 specification for this server, generated at runtime — so it describes the
build you are actually talking to.

**Response**: `200 OK` with `Content-Type: application/json`

Since V302 a CI gate compares this document against the server's routing table in both
directions, so it cannot drift from what is really served. It had: ten endpoints were
missing until V301.

---

### GET /ws

WebSocket endpoint for bidirectional chat streaming. Send an HTTP request with the usual
upgrade headers; the server switches protocols before the normal routing runs.

**Response**: `101 Switching Protocols`, or `400` if the upgrade headers are absent.

---

### GET /sessions

List all stored sessions.

**Response**: `200 OK`

```json
{
  "sessions": ["default", "session-abc", "session-xyz"],
  "count": 3
}
```

---

### GET /sessions/{id}

Get details of a specific session.

**Response**: `200 OK`

```json
{
  "session_id": "session-abc",
  "message_count": 15
}
```

**Errors**:
- `404` — Session not found

---

### DELETE /sessions/{id}

Delete a specific session.

**Response**: `200 OK`

```json
{
  "deleted": "session-abc"
}
```

**Errors**:
- `404` — Session not found

---

---

## OpenAI-Compatible Endpoints

These endpoints follow the OpenAI API format, enabling drop-in compatibility with tools like Open WebUI, LangChain, LiteLLM, Cursor, etc.

### POST /v1/chat/completions

OpenAI-compatible chat completion. Supports both streaming and non-streaming.

**Request Body**:

```json
{
  "model": "llama3",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Rust?"}
  ],
  "temperature": 0.7,
  "max_tokens": 1024,
  "stop": ["END"],
  "stream": false
}
```

| Field | Type | Required | Description |
|-------|------|---------|-----------|
| `model` | string | No | Model name (uses server default if omitted) |
| `messages` | array | Yes | Array of `{role, content}` message objects |
| `temperature` | float | No | Generation temperature (0.0-2.0) |
| `max_tokens` | integer | No | Maximum tokens to generate |
| `top_p` | float | No | Nucleus sampling (0.0-1.0) |
| `stop` | string or array | No | Where to stop writing |
| `seed` | integer | No | Asks for the same random choices each time. It does not promise the same answer: that depends on the server |
| `top_k`, `repeat_penalty` | number | No | Not of OpenAI; for the models that take them |
| `stream` | boolean | No | Enable SSE streaming (default: false) |

**Response (non-streaming)**: `200 OK`

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1709654400,
  "model": "llama3",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "Rust is..."},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 150,
    "total_tokens": 175
  }
}
```

**Response (streaming)**: `200 OK` with `Content-Type: text/event-stream`

```
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Rust"},"finish_reason":null}]}

data: [DONE]
```

**Errors**:
- `400` — Input blocked by guardrails (when `block_on_input_violation` is true)
- `429` — Cost budget exceeded
- `500` — LLM provider error

**Error format**:

```json
{
  "error": {
    "message": "Input blocked by guardrails: injection attempt detected",
    "type": "invalid_request_error",
    "code": 400
  }
}
```

---

### GET /v1/models

List available models in OpenAI format.

**Response**: `200 OK`

```json
{
  "object": "list",
  "data": [
    {
      "id": "llama3",
      "object": "model",
      "created": 1709654400,
      "owned_by": "ollama"
    },
    {
      "id": "gpt-4",
      "object": "model",
      "created": 1709654400,
      "owned_by": "openai"
    }
  ]
}
```

---

## Ollama-Compatible Endpoints

These three endpoints speak **Ollama's** wire dialect, so a tool that believes it is
talking to a local Ollama daemon can be pointed at this server instead and work without
knowing anything about it. Many tools hardcode `localhost:11434` and these exact paths.

> **Served at the literal path only.** Unlike every other endpoint, these have **no**
> `/api/v1/` alias, because the tools they exist for look for the exact Ollama path.

> **The answer is not incremental.** All three respond with a **single NDJSON line
> carrying `done: true`**. That is exactly right for `stream: false` (one JSON object),
> and it is a valid one-element stream for the `stream: true` that Ollama defaults to —
> but the whole answer arrives at once. A client that paints tokens as they land will
> work, and will paint them all in one frame.

> **`model` is accepted and ignored.** The server answers with the model it is configured
> with, and reports that model in the response. It does not switch models per request.

### GET /api/tags

List the available models in Ollama's format.

**Response**: `200 OK`

```json
{
  "models": [
    {
      "name": "llama3:latest",
      "model": "llama3:latest",
      "modified_at": "2026-09-05T12:00:00Z",
      "size": 4661211808,
      "digest": "",
      "details": {
        "family": "llama",
        "parameter_size": "8B",
        "quantization_level": "Q4_K_M"
      }
    }
  ]
}
```

`size` is an **integer byte count**, as Ollama specifies. The library's internal
`ModelInfo::size` is a display string (`"7.0 GB"`); it is converted here, and when the
string cannot be parsed the field is **omitted** rather than guessed. Emitting `0` would
have told the client the model is empty — a confident, wrong answer where silence is the
correct one.

`modified_at` follows the same rule: it is an RFC3339 instant, and it is **omitted** when
unknown rather than sent as `""`, which does not parse as one. (Until V308 it did send the
empty string — the same mistake as `size: 0`, made in the field next to the one where it
was avoided.)

**When there are no models at all, `models` is `[]`.** It does not contain a placeholder.
Until V308 this endpoint — and `GET /v1/models` — fell back to the configured model
without checking that one was configured, so both could return a single entry whose name
was the empty string. A client would list a model called nothing, select it, and fail
somewhere unrelated.

---

### POST /api/chat

**Request Body**:

```json
{
  "model": "llama3",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Rust?"}
  ],
  "stream": false
}
```

| Field | Type | Required | Description |
|-------|------|---------|-----------|
| `model` | string | No | Accepted and ignored (see the note above) |
| `messages` | array | Yes | `{role, content}` objects; at least one `user` turn is required |
| `stream` | boolean | No | Accepted; the response shape is the same either way |

**Response**: `200 OK`, `Content-Type: application/x-ndjson`

```json
{"model":"llama3","created_at":"2026-09-05T12:00:00Z","message":{"role":"assistant","content":"Rust is..."},"done":true,"done_reason":"stop"}
```

**Errors**:
- `400` — Body could not be parsed, or `messages` contains no `user` turn
- `422` — A message exceeds the server's configured maximum length
- `503` — Every engine is busy and too many wait, or it waited too long
- `504` — The model said nothing for five minutes

---

### POST /api/generate

Single-prompt completion. Same response shape and same caveats as `/api/chat`, with the
text in `response` rather than `message.content`.

**Request Body**:

```json
{
  "model": "llama3",
  "prompt": "What is Rust?",
  "system": "You are a helpful assistant.",
  "stream": false
}
```

| Field | Type | Required | Description |
|-------|------|---------|-----------|
| `model` | string | No | Accepted and ignored |
| `prompt` | string | Yes | The prompt |
| `system` | string | No | System prompt |
| `stream` | boolean | No | Accepted; the response shape is the same either way |

**Response**: `200 OK`, `Content-Type: application/x-ndjson`

```json
{"model":"llama3","created_at":"2026-09-05T12:00:00Z","response":"Rust is...","done":true,"done_reason":"stop"}
```

**Errors**:
- `400` — Body could not be parsed, or `prompt` is missing
- `422` — The prompt exceeds the server's configured maximum length
- `503` — Every engine is busy and too many wait, or it waited too long
- `504` — The model said nothing for five minutes

**Pointing an existing tool at this server**:

```bash
# The tool believes this is Ollama.
export OLLAMA_HOST=http://localhost:8090
curl http://localhost:8090/api/tags
curl -X POST http://localhost:8090/api/generate   -d '{"model":"llama3","prompt":"What is Rust?","stream":false}'
```

---

## Conversations and Models

The OpenAI-compatible and Ollama routes keep nothing between requests: the conversation is the one in `messages`, and `model`, `temperature`, `max_tokens`, `top_p`, `top_k`, `repeat_penalty`, `seed` and `stop` (in Ollama's, inside `options`, with `num_predict` for the limit) hold for that request. Without `model` it is the one selected in the server; a name that the backend does not have is the backend's error.

`/chat`, `/chat/stream` and `/ws` are one conversation, the one of the server's assistant, shared by all who write in it. They are for one user.

---

## Enrichment Pipeline

When enrichment is enabled via `ServerConfig.enrichment`, both OpenAI-compatible endpoints apply a full processing pipeline (the guardrails and the budget hold in `/chat`, `/chat/stream`, `/ws` and the Ollama endpoints too):

The input guards look at everything the client sends for the model to read except the system text, which is taken as the program's own instructions: if your clients write it, do not let it through. A conversation with a message that they refuse is refused while the message is in it.

### Pipeline Flow

```
Request → Cost Pre-check → Input Guardrails → RAG Context → LLM Generation → Output Guardrails → Response
```

### Configuration

The enrichment config has 52 configurable fields across 7 sub-configs. See the [GUIDE section 142](GUIDE.md#142-enrichment-config--full-pipeline-configuration) for full documentation.

**Quick reference** — top-level fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enable_rag` | bool | false | Enable RAG context retrieval |
| `enable_guardrails` | bool | false | Enable the guardrail pipeline on input **and** output |
| `enable_memory` | bool | false | Not done yet: the server does not start with it on |
| `block_on_input_violation` | bool | true | Return 400 on guardrail violations |
| `redact_output_pii` | bool | true | Mask PII in responses |
| `block_on_output_violation` | bool | true | Withhold a response the output guards blocked, returning `finish_reason: "content_filter"`. Streaming routes stop the stream. |
| `output_violation_message` | String | `[Response withheld by content policy]` | What to serve in place of a withheld response |
| `guardrail_threshold` | f32 | 0.8 | Guardrail confidence threshold |

**Sub-configs**: `guardrails` (18 fields), `rag` (8), `context` (5), `compaction` (6), `model_selection` (5), `cost` (5), `thinking` (7).

---

## CORS

The server handles CORS preflight (`OPTIONS`) requests automatically based on `CorsConfig`. They need no key: a browser asks before it sends it.

```bash
# Preflight request
curl -X OPTIONS \
  -H "Origin: https://app.example.com" \
  -H "Access-Control-Request-Method: POST" \
  http://localhost:8090/chat

# Response headers:
# Access-Control-Allow-Origin: *
# Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS
# Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key
# Access-Control-Max-Age: 86400
```

---

## API Versioning

All endpoints are available under both root (`/`) and versioned (`/api/v1/`) paths:

| Root Path | Versioned Path |
|-----------|---------------|
| `GET /health` | `GET /api/v1/health` |
| `GET /models` | `GET /api/v1/models` |
| `POST /chat` | `POST /api/v1/chat` |
| `POST /chat/stream` | `POST /api/v1/chat/stream` |
| `GET /config` | `GET /api/v1/config` |
| `POST /config` | `POST /api/v1/config` |
| `GET /metrics` | `GET /api/v1/metrics` |
| `GET /sessions` | `GET /api/v1/sessions` |
| `GET /sessions/{id}` | `GET /api/v1/sessions/{id}` |
| `DELETE /sessions/{id}` | `DELETE /api/v1/sessions/{id}` |
| `POST /v1/chat/completions` | `POST /api/v1/chat/completions` |
| `GET /v1/models` | `GET /api/v1/models` |

The version is in the path: no response header says it.

---

## Rate Limiting

Set `requests_per_minute` in the configuration file, or a `ServerRateLimiter` from a program. The server then tracks requests per time window.
Exceeding the limit returns:

**Response**: `429 Too Many Requests`

```json
{
  "error_code": "RATE_LIMITED",
  "message": "Rate limit exceeded",
  "retry_after_secs": 30
}
```

The `Retry-After` header indicates how many seconds to wait before retrying.

---

## Usage Examples

### curl

```bash
# Health check
curl http://localhost:8090/health

# Send a chat message
curl -X POST http://localhost:8090/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is Rust?"}'

# Streaming chat
curl -X POST http://localhost:8090/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain async/await"}'

# With authentication
curl -X POST http://localhost:8090/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer my-token" \
  -d '{"message": "Hello"}'

# List sessions
curl http://localhost:8090/sessions

# Delete a session
curl -X DELETE http://localhost:8090/sessions/old-session

# Get metrics
curl http://localhost:8090/metrics
```

### Python

```python
import requests

BASE = "http://localhost:8090/api/v1"
HEADERS = {"Authorization": "Bearer my-token"}

# Chat
resp = requests.post(f"{BASE}/chat",
    json={"message": "Hello!"},
    headers=HEADERS)
print(resp.json()["content"])

# Streaming
resp = requests.post(f"{BASE}/chat/stream",
    json={"message": "Tell me a story"},
    headers=HEADERS,
    stream=True)
for line in resp.iter_lines():
    if line:
        print(line.decode())
```

### JavaScript (fetch)

```javascript
// Chat
const resp = await fetch('http://localhost:8090/api/v1/chat', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
    'Authorization': 'Bearer my-token'
  },
  body: JSON.stringify({ message: 'Hello!' })
});
const data = await resp.json();
console.log(data.content);

// SSE Streaming
const eventSource = new EventSource('http://localhost:8090/chat/stream');
eventSource.onmessage = (event) => {
  if (event.data === '[DONE]') {
    eventSource.close();
    return;
  }
  const { token } = JSON.parse(event.data);
  process.stdout.write(token);
};
```

---

## GET /ws

**WebSocket chat endpoint** (RFC 6455). Send JSON messages, receive streaming responses.

### Upgrade Request

```
GET /ws HTTP/1.1
Upgrade: websocket
Connection: Upgrade
Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==
Sec-WebSocket-Version: 13
```

### Message Format (client → server)

```json
{
  "message": "Hello, assistant!",
  "system_prompt": "You are a helpful assistant"
}
```

### Response Frames (server → client)

```json
{"type": "chunk", "data": "Hello! "}
{"type": "chunk", "data": "How "}
{"type": "chunk", "data": "can "}
{"type": "chunk", "data": "I "}
{"type": "chunk", "data": "help?"}
{"type": "done"}
```

On the axum server the chunks are sent as the model writes them, and `done` says the `model`. On the standard one they are sent when the whole answer is ready; for the text as the model writes it use `POST /chat/stream`. If the model fails there is one frame, `{"type": "error", "message": "..."}`, and no `done`.

### JavaScript Example

```javascript
const ws = new WebSocket('ws://localhost:8090/ws');
ws.onopen = () => {
  ws.send(JSON.stringify({ message: 'Hello!' }));
};
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.type === 'done') return;
  process.stdout.write(msg.data);
};
```

Also available at `/api/v1/ws`.

---

## GET /openapi.json

Returns the OpenAPI 3.0.0 specification for all server endpoints.

```bash
curl http://localhost:8090/api/v1/openapi.json | jq .info
```

```json
{
  "title": "AI Assistant API",
  "version": "1.0.0",
  "description": "Embedded HTTP server for the ai_assistant crate"
}
```

Also available at `/openapi.json`.

---

## Axum Server Endpoints (server-axum feature)

It has the endpoints of the standard server except `/hardware`, `/benchmarks`, `/recommend-model` and the Ollama-compatible ones, and it does not send `X-Request-Id` nor `X-API-Version`: the name of a request is its trace (below). It adds virtual models, verification, research and the ones that follow.

### Swagger UI

```
GET /swagger-ui
```

Interactive API documentation (requires `server-openapi` feature).

### Request Traces (distributed-network feature)

```
GET /v1/logs/traces
GET /v1/logs/traces/{trace_id}?format=json&min_level=info
```

Every answer has an `x-trace-id` header: the one the request brought, if it is an identifier (letters, digits, `-`, `_` and `.`, up to 128), or a new one. The trace has the method, the route, the status and the time of each request, never its content. `format` is `json`, `text` or `csv`; `min_level` is `trace`, `debug`, `info`, `warn` or `error`. They are kept in memory: the last 100 traces, with 500 entries each.

In a cluster the log of a trace is asked to every node, and `x-trace-silent-peers` says how many did not give theirs.

### Cluster Debug (server-cluster feature, in `ai_cluster_node`)

```
GET /debug/cluster
```

Returns JSON with the node ID, uptime, peers, ring state and published models.

### Health Probes (server-cluster feature, in `ai_cluster_node`)

```
GET /health/ready
```

Readiness probe: 200 if the node takes requests, and 503 with the reason if it is shutting down or overloaded.

```
GET /health/live
```

Liveness probe: 200 while the process answers.

With authentication on they need a key like the rest: add them to `exempt_paths` if your probe has none.

---

## FreshContext API (rag feature)

### ContextMode

```rust
use ai_assistant::{AiAssistant, ContextMode};

let mut assistant = AiAssistant::new();
assistant.set_context_mode(ContextMode::FreshContext);
assert_eq!(assistant.context_mode(), ContextMode::FreshContext);
assistant.set_context_mode(ContextMode::Conversation);
```

### FreshContext Advisor

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();
let has_graph = false; // whether your application gives it a knowledge graph
let status = assistant.fresh_context_status(has_graph);

println!("mode: {:?}", status.mode);
println!("rag: {}, {} source(s)", status.rag_available, status.sources_indexed);
println!("graph: {}, memory: {}", status.graph_available, status.memory_available);
println!("tokens for knowledge: {}", status.available_knowledge_tokens);
println!("effectiveness: {:?}", status.effectiveness);
for warning in &status.warnings {
    println!("warning: {warning:?}");
}
```

**Warning variants**: `NoRag`, `NoSourcesIndexed`, `NoGraph`, `NoMemory`, `SmallBudget(usize)`

**Effectiveness levels**: `Optimal` (RAG+Graph+Memory), `Good` (RAG+one), `Limited` (RAG only), `Ineffective` (no RAG)

### Memory API

```rust
use ai_assistant::memory::MemoryConfig;
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();
assistant.enable_memory(MemoryConfig::default());
assert!(assistant.has_memory());
assert!(assistant.memory_manager().is_some()); // and memory_manager_mut()

let max_tokens = 500;
let context: String = assistant.build_memory_context("What did we decide?", max_tokens);

assistant.disable_memory();
assert!(!assistant.has_memory());
```

---

## MCP Knowledge Tools (rag feature)

Registered via `register_knowledge_tools(&mut server, db_path, graph_opt)`.

### search_knowledge

Search indexed documents using BM25.

**Parameters**:
- `query` (string, required): Search query
- `max_results` (integer, optional): Maximum results (default: 5)
- `max_tokens` (integer, optional): Maximum tokens in response (default: 2000)

**Annotations**: `readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`

### list_knowledge_sources

List all indexed document sources. No parameters.

### query_graph

Search entities and relations in the knowledge graph.

**Parameters**:
- `query` (string, required): Entity or relation to search for

**Requires**: Knowledge graph passed to `register_knowledge_tools()`

### get_entity

Get a specific entity by exact name.

**Parameters**:
- `name` (string, required): Entity name to look up

**Requires**: Knowledge graph passed to `register_knowledge_tools()`
