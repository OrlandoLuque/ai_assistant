# Deployment Guide — ai_assistant

> Version: v10 (2026-02-24)

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Building from Source](#building-from-source)
3. [Docker Deployment](#docker-deployment)
4. [Configuration](#configuration)
5. [Server Configuration](#server-configuration)
6. [Authentication](#authentication)
7. [TLS / HTTPS](#tls--https)
8. [Logging](#logging)
9. [Monitoring](#monitoring)
10. [Memory Persistence](#memory-persistence)
11. [Health Checks](#health-checks)
12. [Rate Limiting](#rate-limiting)
13. [What It Asks Outside](#what-it-asks-outside)
14. [Production Checklist](#production-checklist)

---

## Prerequisites

- **Rust 1.82+** (for building from source)
- **Docker** (optional, for containerized deployment)
- An LLM provider: Ollama, LM Studio, OpenAI, Anthropic, Gemini, etc.

---

## Building from Source

```bash
# Clone the repository
git clone <repo-url>
cd ai_assistant_standalone

# Build with all features
cargo build --release --features full

# Build with specific features only
cargo build --release --features "core,rag,security,streaming"

# The binary is at target/release/ai_assistant
```

### Feature Flags

| Flag | Description | In `full`? |
|------|-----------|-----------|
| `core` | Base LLM providers, config, error handling | Yes |
| `rag` | RAG pipeline, vector DBs, embeddings | Yes |
| `security` | RBAC, PII detection, guardrails | Yes |
| `streaming` | SSE, WebSocket streaming | Yes |
| `multi-agent` | Multi-agent orchestration | Yes |
| `autonomous` | Autonomous agent loop | No |
| `scheduler` | Cron scheduler (requires `autonomous`) | No |
| `browser` | CDP browser automation (requires `autonomous`) | No |
| `distributed-network` | QUIC/TLS P2P networking | No |
| `containers` | Docker-based execution (bollard) | No |
| `audio` | Speech STT/TTS providers | No |

---

## Docker Deployment

### Build the Image

```bash
docker build -t ai-assistant:latest .
```

The Dockerfile uses multi-stage builds:
- **Builder**: `rust:1.98.0-slim-bookworm`, the version of `rust-toolchain.toml`. It compiles `ai_assistant_server` with `full,server-axum,diagnostic-logging`; `--build-arg BINARY=...` and `--build-arg FEATURES=...` change it.
- **Runtime**: `debian:bookworm-slim`, with a user that is not root.

### Run the Container

```bash
docker run -d \
  --name ai-assistant \
  -p 127.0.0.1:8090:8090 \
  -v ./config:/app/config:ro \
  --add-host host.docker.internal:host-gateway \
  ai-assistant:latest \
  --host 0.0.0.0 --assistant-config /app/config/assistant.toml
```

The provider and the model come from `--assistant-config` ([format](#configuration)). From a container, `localhost` is the container: the Ollama of the machine is at `http://host.docker.internal:11434`, and it has to listen there too (`OLLAMA_HOST=0.0.0.0` in Ollama).

`-p 127.0.0.1:8090:8090` publishes the port on this machine only. To let others in, put a key and TLS first: a server without `--api-key` answers to anyone.

### Docker Compose Example

```yaml
services:
  ai-assistant:
    image: ai-assistant:latest
    ports:
      - "127.0.0.1:8090:8090"
    command: ["--host", "0.0.0.0", "--assistant-config", "/app/config/assistant.toml"]
    volumes:
      - ./config:/app/config:ro
    extra_hosts:
      - "host.docker.internal:host-gateway"
    environment:
      - RUST_LOG=info
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-sf", "http://localhost:8090/health"]
      interval: 30s
      timeout: 5s
      retries: 3
```

---

### A Cluster

The `docker-compose.yml` of the repository starts three nodes of `ai_cluster_node`:

```bash
export AI_JOIN_TOKEN="$(openssl rand -hex 32)"
docker compose up --build
```

They share a volume with the CA of the cluster, which the first node makes: a node whose certificate is of another CA is not let in. In different machines, copy `ca.der` and `ca_key.der` of the first node to the others and give them with `--ca-dir`. Whoever has `ca_key.der` and the token can add nodes.

---

## Configuration

`ai_assistant_server` and `ai_cluster_node` take two files: `--config`, a JSON with the settings of the server (address, keys, TLS, limits), and `--assistant-config`, a TOML or JSON with the assistant, which is the one below. The servers do all that it says except `[cache]`, `[logging]`, `[containers]` and `[rag.hybrid]`, which are for your own program: they warn in the log and go on. A key that does not exist, or a section whose feature is not in the program, is an error and they do not start.

### TOML Format (recommended)

```toml
[provider]
type = "ollama"
model = "llama2"

[urls]
ollama = "http://localhost:11434"
lm_studio = "http://localhost:1234"

[generation]
temperature = 0.7
max_history = 20

[rag]
enabled = true
knowledge_tokens = 2000
conversation_tokens = 1500
append_only = true            # documents can be added and not removed
database_path = "knowledge.db" # from the folder of this file

[security]
rate_limit_enabled = true     # for the whole assistant, whoever asks
requests_per_minute = 60
sanitize_input = true         # takes out control characters and invisible ones
audit_logging = true          # lines of the log, target ai_assistant::audit, without the texts

[anti_hallucination]
enabled = true
strategy = "verify-mark"      # asks the model about what nothing supports
max_verification_calls = 5    # at most, for each answer

[[quality_gates]]
name = "supported"
metric = "grounding_ratio"
threshold = 0.5
action = "warn"               # "fail" makes the answer an error
```

The check of an answer is of the whole text, at the end. Whoever reads a stream has seen the words before: if that matters, ask for the answer without streaming.

In your program, `AiAssistant::from_config_file(path)` does the same.

### JSON Format

```json
{
  "provider": {
    "type": "ollama",
    "model": "llama2"
  },
  "urls": {
    "ollama": "http://localhost:11434"
  },
  "generation": {
    "temperature": 0.7,
    "max_history": 20
  }
}
```

### Config Hot-Reload

The server binaries read their files once, when they start. While they run, `POST /config` changes `model` and `temperature`; the rest needs a restart.

In your own program, `ConfigWatcher` looks at the file from time to time and says which fields changed and whether each one can be applied without a restart. Applying them is up to you.

---

## Server Configuration

```rust
use ai_assistant::server::{AiServer, ServerConfig};

let config = ServerConfig::default()
    .with_host("0.0.0.0".to_string()) // Bind to all interfaces
    .with_port(8090)
    .with_max_body_size(1_048_576) // 1 MB
    .with_read_timeout_secs(30) // For each read
    .with_body_read_timeout_ms(30_000) // For the whole body: anti-slowloris
    .with_max_headers(100) // Anti-abuse: max header count
    .with_max_header_line(8192) // Anti-abuse: max header line length
    .with_max_message_length(100_000); // Max chat message chars

let server = AiServer::new(config);
server.run_blocking()?; // Blocks the current thread
```

### Several Requests at Once

Until 0.2.776 the server answered one request at a time, whatever was behind. Now it waits for the model without keeping the others out, and the limit is the one of the engine:

```rust
use ai_assistant::server::ServerConfig;
use ai_assistant::{AiProvider, EngineConfig, EnginePoolConfig};

let config = ServerConfig::default()
    .with_engines(vec![
        // This machine, with OLLAMA_NUM_PARALLEL=2
        EngineConfig::new("here").with_max_at_once(Some(2)),
        EngineConfig::new("next door")
            .with_provider(Some(AiProvider::Ollama))
            .with_url(Some("http://192.168.1.20:11434".to_string())),
    ])
    .with_engine_pool(EnginePoolConfig::default().with_max_waiting(20));
```

- **Without `engines`** there is one: the provider of the assistant, which takes one request at a time if it is yours and eight if it is in the cloud. Say `max_at_once` if yours takes more; asking for more than it does only moves the queue inside it.
- **When all are busy** the request waits. If too many wait already, or it waits too long, the answer is `503`. If no engine has the model, `404`.
- **`/chat` and `/chat/stream`** write in the one conversation that the server keeps, so those go one after the other. `/v1/chat/completions`, `/api/chat` and `/api/generate` bring their own and go at once.
- **A client that leaves** in the middle of a stream stops the model. `AxumServer` also notices it when the answer is not a stream.

### Background Mode

```rust
use ai_assistant::server::{AiServer, ServerConfig};

let server = AiServer::new(ServerConfig::default());
let handle = server.start_background()?;
println!("listening at {}", handle.url());
// ... do other work ...
handle.shutdown(); // Graceful shutdown
```

---

## Authentication

The server supports bearer tokens and API keys:

```rust
use ai_assistant::server::{AuthConfig, ServerConfig};

let auth = AuthConfig::default()
    .with_enabled(true)
    .with_bearer_tokens(vec!["my-secret-token".to_string()])
    .with_api_keys(vec!["api-key-123".to_string()])
    .with_exempt_paths(vec!["/health".to_string()]);
let config = ServerConfig::default().with_auth(auth);
```

### Request Examples

```bash
# Bearer token
curl -H "Authorization: Bearer my-secret-token" http://localhost:8090/chat

# API key
curl -H "X-API-Key: api-key-123" http://localhost:8090/chat

# Health check (exempt by default)
curl http://localhost:8090/health
```

When auth fails, the server returns `401 Unauthorized` with a JSON error body.
Authentication uses constant-time comparison to prevent timing attacks.

---

## TLS / HTTPS

TLS is configured via the `TlsConfig` struct:

```rust
use ai_assistant::server::{ServerConfig, TlsConfig};

let tls = TlsConfig::new("/path/to/cert.pem", "/path/to/key.pem");
let config = ServerConfig::default().with_tls(Some(tls));
```

> **TLS runtime** is available via the `server-tls` feature flag:
> `cargo build --features "full,server-tls"`.
> When `tls` is set in `ServerConfig`, the server terminates TLS natively using rustls.
> For production, a reverse proxy (nginx, Caddy, Traefik) is still recommended for
> certificate rotation and additional security layers.

### Reverse Proxy (nginx example)

```nginx
server {
    listen 443 ssl;
    server_name ai.example.com;

    ssl_certificate /etc/letsencrypt/live/ai.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/ai.example.com/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:8090;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Request-Id $request_id;
    }
}
```

---

## Logging

The library uses the `log` crate. `ai_assistant_server` and `ai_cluster_node` write the log to stderr if they are built with `diagnostic-logging`, as the Docker image is; without that feature `RUST_LOG` does nothing. Its level is `info` unless `RUST_LOG` says another:

```bash
# Basic levels
RUST_LOG=info ./ai_assistant_server
RUST_LOG=debug ./ai_assistant_server
RUST_LOG=warn ./ai_assistant_server

# Per-module filtering
RUST_LOG=ai_assistant=debug,ai_assistant::server=trace ./ai_assistant_server
```

### What Gets Logged

| Module | Events |
|--------|--------|
| `server` | Request method, path, status, latency, correlation ID |
| `providers` | Provider name, model, token count, latency, retries |
| `assistant` | Session creation, model changes, config loads |
| `cloud_connectors` | S3 operations (upload, download, list, delete) |
| `mcp_client` | MCP server connections, disconnections |

### Correlation IDs

Every request gets a unique 32-character hex correlation ID via the `X-Request-Id` header.
If the client provides `X-Request-Id`, the server reuses it. Otherwise, it generates one.

```bash
# Client-provided correlation ID
curl -H "X-Request-Id: my-trace-id-123" http://localhost:8090/health

# Server-generated (returned in response header)
curl -v http://localhost:8090/health
# < X-Request-Id: a1b2c3d4e5f6...
```

---

## Monitoring

### Prometheus Metrics

The server exposes metrics at `GET /metrics` in Prometheus exposition format:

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

### Prometheus Scrape Config

```yaml
scrape_configs:
  - job_name: 'ai-assistant'
    scrape_interval: 15s
    static_configs:
      - targets: ['localhost:8090']
    metrics_path: '/metrics'
```

### Audit Log

The server maintains an in-memory audit log of security-relevant events:
- `AuthSuccess` / `AuthFailure` — authentication outcomes
- `ConfigChange` — configuration modifications via POST /config
- `SessionCreated` / `SessionDeleted` — session lifecycle events
- `RequestProcessed` — general request processing

---

## Memory Persistence

All memory stores (episodic, procedural, entity) are in memory. To survive a restart your application saves them and loads them: nothing here does it on its own.

### Manual Save/Load

```rust
use ai_assistant::advanced_memory::EpisodicStore;
use std::path::Path;

let path = Path::new("/app/data/episodic.json");
let (max_episodes, decay_factor) = (1000, 0.95);

// Save
let store = EpisodicStore::new(max_episodes, decay_factor);
store.save_to_file(path)?;

// Load (the limits are not in the file)
let store = EpisodicStore::load_from_file(path, max_episodes, decay_factor)?;
```

### Compressed Snapshots

```rust
use ai_assistant::advanced_memory::EpisodicStore;
use ai_assistant::AutoPersistenceConfig;

let store = EpisodicStore::new(1000, 0.95);
let snapshots = AutoPersistenceConfig::new("/app/data/memory");

// Writes episodic_<seconds>.json.gz
snapshots.save_compressed("episodic", store.to_json()?.as_bytes())?;

// Load the last one
if let Some(last) = snapshots.list_snapshots("episodic").last() {
    let json = String::from_utf8(AutoPersistenceConfig::load_compressed(last)?)?;
    let mut store = EpisodicStore::new(1000, 0.95);
    store.from_json(&json)?;
}
```

### Checksum Verification

```rust
use ai_assistant::advanced_memory::EpisodicStore;
use ai_assistant::AutoPersistenceConfig;
use std::path::Path;

let path = Path::new("/app/data/episodic.json");
let store = EpisodicStore::new(1000, 0.95);

// Save with checksum (creates a .checksum file beside it)
AutoPersistenceConfig::save_with_checksum(path, store.to_json()?.as_bytes())?;

// Load: an error when the data is not what was saved
let json = AutoPersistenceConfig::load_with_checksum(path)?;
```

### Keeping the last snapshots

```rust
use ai_assistant::AutoPersistenceConfig;

let mut snapshots = AutoPersistenceConfig::new("/app/data/memory");
snapshots.max_snapshots = 10;

// After each save: removes the oldest beyond the ten
snapshots.rotate_snapshots("episodic");
```

`keep_saving` does it by itself every `save_interval_secs` (300 by default) and, with
`save_on_drop`, once more at the end. What has not changed is not saved again:

```rust
use ai_assistant::advanced_memory::EpisodicStore;
use ai_assistant::AutoPersistenceConfig;
use std::sync::{Arc, Mutex};

let store = Arc::new(Mutex::new(EpisodicStore::new(1000, 0.95)));
let watched = store.clone();
let saver = AutoPersistenceConfig::new("/app/data/memory").keep_saving("episodic", move || {
    let store = watched.lock().map_err(|e| e.to_string())?;
    Ok(store.to_json().map_err(|e| e.to_string())?.into_bytes())
})?;

// Your program goes on using `store`. At the end, `close` says if the last save went
// well; dropping it also saves, and then an error only reaches the log
saver.close()?;
```

---

## Health Checks

The `GET /health` endpoint returns detailed system status:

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

Use this for:
- **Docker HEALTHCHECK** (built into the Dockerfile)
- **Kubernetes liveness/readiness probes**
- **Load balancer health checks**

---

## Rate Limiting

The server supports per-instance rate limiting:

```rust
use ai_assistant::server::ServerRateLimiter;

let limiter = ServerRateLimiter::new(60); // 60 requests per minute
```

When the limit is exceeded, the server returns `429 Too Many Requests` with a `Retry-After` header.

---

## What It Asks Outside

Nine programs ask GitHub at start whether there is a newer release: `ai_assistant_cli`, `ai_assistant_server`, `ai_assistant_standalone`, `ai_cli`, `ai_cluster_node`, `ai_gui`, `ai_gui-pro`, `ai_proxy` and `kpkg_tool`. It is one `GET` to `api.github.com` that sends nothing about you or your configuration; GitHub sees the address it comes from, as with any request. With `AI_NO_EGRESS=1` in the environment they do not ask. The library alone never does.

---

## Production Checklist

- [ ] **Authentication enabled** — Set `auth.enabled = true` with strong tokens
- [ ] **CORS restricted** — Replace `*` with specific allowed origins
- [ ] **TLS termination** — Use a reverse proxy (nginx/Caddy) or the `server-tls` feature
- [ ] **Logging configured** — Build with `diagnostic-logging`
- [ ] **Metrics scraped** — Configure Prometheus to scrape `/metrics`
- [ ] **Memory persisted** — Enable `AutoPersistenceConfig` with appropriate `base_dir`
- [ ] **Rate limiting** — Configure `ServerRateLimiter` to prevent abuse
- [ ] **Body limits** — Review `max_body_size` and `max_message_length`
- [ ] **Health checks** — Verify `/health` returns expected data
- [ ] **Non-root user** — Docker image runs as `aiassistant` user by default
- [ ] **Secrets management** — API keys not hardcoded, loaded from env/config
- [ ] **Backups** — Periodic backup of `/app/data/` directory
