# `ai_setup` — Setup and management from the terminal

| Field | Value |
|---|---|
| Group | Setup & Ops |
| Binary path | `src/bin/ai_setup.rs` |
| `required-features` | `full` |

## Purpose

`init` checks what is installed and writes a starter config with a provider and a model. The other commands manage the configuration, the server, Docker, backups, and advise a runtime or a model for your hardware. It does not store API keys. The graphical one is [`ai_setup_gui`](ai_setup_gui.md).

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
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_setup_gui`](ai_setup_gui.md) — graphical variant
- [`docs/GETTING_STARTED.md`](../GETTING_STARTED.md)
