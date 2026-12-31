# `ai_assistant_standalone` — HTTP service and REPL in one binary

| Field | Value |
|---|---|
| Group | Server |
| Binary path | `src/bin/ai_assistant_standalone.rs` |
| `required-features` | `full`, `server-axum` |

## Purpose

The axum HTTP server, with the `/mcp` route, in one executable. `--repl` adds the interactive console, and `--auto-config` prints what it finds in your environment and what it advises.

## Build

```bash
cargo build --release --bin ai_assistant_standalone --features "full,server-axum"
```

## Usage

```bash
ai_assistant_standalone
ai_assistant_standalone --port 9090 --api-key <KEY>
ai_assistant_standalone --repl
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md)
