# `ai_logs_gui` — Log viewer (GUI)

| Field | Value |
|---|---|
| Group | GUI |
| Binary path | `src/bin/ai_logs_gui.rs` |
| `required-features` | `gui-logs` |

## Purpose

Desktop viewer for the same local JSONL trace logs that [`ai_logs`](ai_logs.md) reads.

## Build

```bash
cargo build --release --bin ai_logs_gui --features gui-logs
```

## Usage

```bash
ai_logs_gui
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_logs`](ai_logs.md) — CLI companion
