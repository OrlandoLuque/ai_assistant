# `ai_setup` — Setup and management from the terminal

| Field | Value |
|---|---|
| Group | Setup & Ops |
| Binary path | `src/bin/ai_setup.rs` |
| `required-features` | `full` |

## Purpose

`init` checks what is installed and writes a starter config with a provider and a model. The other commands manage the configuration, the server, Docker, backups, and advise a runtime or a model for your hardware. `start` launches `ai_assistant_server` with that configuration and says that it started only when it answers. If it ends first, you get what it wrote. `stop` ends only a server that `start` launched. It does not store API keys. The graphical one is [`ai_setup_gui`](ai_setup_gui.md).

## Build

```bash
cargo build --release --bin ai_setup --features full
```

## Usage

```bash
ai_setup init
ai_setup check
ai_setup hardware
ai_setup recommend-model --task coding
ai_setup config show --redact
ai_setup start
ai_setup status
ai_setup stop
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_setup_gui`](ai_setup_gui.md) — graphical variant
- [`docs/GETTING_STARTED.md`](../GETTING_STARTED.md)
