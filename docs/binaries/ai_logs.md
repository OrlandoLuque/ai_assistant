# `ai_logs` — Local trace log viewer (list, show, tail, export)

| Field | Value |
|---|---|
| Group | Setup & Ops |
| Binary path | `src/bin/ai_logs.rs` |
| `required-features` | `distributed-network` |

## Purpose

Reads JSONL trace logs from a local folder (`./logs` by default): lists the traces, shows one, follows new entries and exports them. It collects nothing over the network.

## Build

```bash
cargo build --release --bin ai_logs --features distributed-network
```

## Usage

```bash
ai_logs list
ai_logs show <TRACE_ID> --level warn
ai_logs tail --source ./logs
ai_logs export <TRACE_ID> --format csv -o trace.csv
```

`tail` follows every `.jsonl` file of the folder, also those that appear later. A file that cannot be read, or a line that is not an entry, is told in the error output.

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_logs_gui`](ai_logs_gui.md) — desktop viewer
