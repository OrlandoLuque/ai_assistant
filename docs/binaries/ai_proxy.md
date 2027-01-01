# `ai_proxy` — Hardened LLM gateway

| Field | Value |
|---|---|
| Group | Server |
| Binary path | `src/bin/ai_proxy.rs` |
| `required-features` | `server-axum` (router only); `server-axum,security` (full gateway) |

## Purpose

API gateway that sits in front of `ai_assistant` servers, or of other HTTP servers that speak the format of OpenAI. Two feature profiles:

- `--features server-axum` — router + load balancing with limits + session affinity + health checks + optional Bearer auth (V77 parity).
- `--features "server-axum,security"` — full gateway: rate limit, PII/toxicity/attack guards, budget enforcement, LRU cache, JSONL audit log (V78).

## Build

```bash
# Router only
cargo build --release --bin ai_proxy --features server-axum

# Hardened gateway (recommended)
cargo build --release --bin ai_proxy --features "server-axum,security"
```

## Usage

```bash
# TOML config
ai_proxy --config examples/ai_proxy.toml

# Dry-run: validate and print merged config
ai_proxy --config examples/ai_proxy.toml --dry-run

# CLI overrides win over the file
ai_proxy --config ai_proxy.toml --port 9000 --disable-cache
```

## CLI flags

`--config <PATH>` · `--port <PORT>` · `--backends <a:p,b:p,...>` · `--health-interval <SECS>` · `--audit-log <PATH>` · `--audit-max-files <N>` · `--enable-pii-redaction` · `--disable-cache` · `--cost-snapshot <PATH>` · `--dry-run` · `--api-key <KEY>` (prefer the `AI_PROXY_API_KEY` env var, so that the key does not show in the process list; if both are given, the flag wins) · `--trust-proxy` · `--routing-policy <P>` · `--tls-cert <PATH>` · `--tls-key <PATH>`.

`--enable-pii-redaction` puts a mark such as `[EMAIL]` in place of the personal data of each request. In the file, `pii_input_strategy` can also be `block` (refuse it, what it does if nothing is said) or `tag` (let it through with the header `x-pii-detected: input`), and `pii_output_strategy`, `block` or `redact`.

## Middleware pipeline (security feature on)

Rate limit → length → personal data, toxicity and attacks in the request → budget → cache → backend → budget charge → the same filters over the answer → cache store → audit log.

They look at `/v1/chat/completions`, `/v1/completions` and `/v1/embeddings` (of the last one, only at its personal data). While there is a filter or a budget on, a `POST` to another route is refused with a 403, unless `allow_unfiltered_routes = true`.

A streamed answer (`stream: true`) goes through the same filters and is charged too. Each sentence waits until it is over and has been looked at, so with filters the words arrive in groups. It does not go through the cache.

## Backends

Any server that speaks the format of OpenAI. It is up if `/health` answers well or, if it has no such route (Ollama does not), if `/v1/models` does. `weight` is its share when the requests are dealt in turns, and `max_at_once` how many it gets together (32 if it is not said).

A request goes to the freest backend. When they are all full it waits: up to `max_waiting` requests in `[routing]` (64), for up to `max_wait_secs` (300). After that it is a 503. A backend that cannot be reached counts as down, and its request goes to another one. One that gives three errors of its own in a row (5xx) gets nothing for half a minute, if there is another.

It listens on `127.0.0.1:8080` if nothing is said. With `bind = "0.0.0.0:8080"` it listens on the whole network: set an API key.

With `cost_snapshot_path`, what has been spent in the month is kept, and a restart goes on from there.

## Response headers

`X-Request-Id` (every response), `X-Cache: HIT|MISS` (chat answers that are not streamed), `X-Reason` on 403/429/503 (`input_guard`, `budget_exceeded`, `rate_limit`, `output_guard`).

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/IMPROVEMENTS_V78.md`](../IMPROVEMENTS_V78.md) — full design + 13 security mitigations
- [`examples/ai_proxy.toml`](../../examples/ai_proxy.toml)
