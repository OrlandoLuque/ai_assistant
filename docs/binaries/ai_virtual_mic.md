# `ai_virtual_mic` — Voice effects for your microphone

| Field | Value |
|---|---|
| Group | Media |
| Binary path | `src/bin/ai_virtual_mic.rs` |
| `required-features` | `audio-io` |

## Purpose

Takes your microphone, applies effects (anonymiser, distorter, snore detector, pitch shifter, …) and plays the result on an audio device you choose. To use it in a meeting you need a virtual cable already installed, such as VB-Cable: the program does not create an audio device. The mode and the effects are chosen in its window; it takes no arguments.

## Build

```bash
cargo build --release --bin ai_virtual_mic --features audio-io
```

## Usage

```bash
ai_virtual_mic
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`ai_virtual_mic_host`](ai_virtual_mic_host.md) — the server that gives the turns
