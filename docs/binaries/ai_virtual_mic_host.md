# `ai_virtual_mic_host` — Turns and priorities for a group of mics

| Field | Value |
|---|---|
| Group | Media |
| Binary path | `src/bin/ai_virtual_mic_host.rs` |
| `required-features` | `audio` |

## Purpose

A small TCP server for the Group Queue tab of `ai_virtual_mic`: it gives each connected program a slot and a priority, so that voices do not step on each other. It carries no audio and creates no device.

## Build

```bash
cargo build --release --bin ai_virtual_mic_host --features audio
```

## Usage

```bash
ai_virtual_mic_host
ai_virtual_mic_host --preset squad --callouts 3 --slots 8
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_virtual_mic`](ai_virtual_mic.md) — the program that connects to it
