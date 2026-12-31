# `ai_setup_gui` — Setup wizard (GUI)

| Field | Value |
|---|---|
| Group | GUI |
| Binary path | `src/bin/ai_setup_gui.rs` |
| `required-features` | `gui` |

## Purpose

Graphical setup, with tabs for setup, configuration, nodes, Docker, models, hardware and backup. Graphical sibling of [`ai_setup`](ai_setup.md).

The configuration tab shows thirteen settings. Saving writes the ones you changed and leaves the rest of the file as it is, comments included. An API key typed there is written in the file as plain text. Deleting a model and restoring a backup ask first.

## Build

```bash
cargo build --release --bin ai_setup_gui --features gui
```

## Usage

```bash
ai_setup_gui
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_setup`](ai_setup.md) — terminal variant
