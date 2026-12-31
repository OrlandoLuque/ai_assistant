# `ai_optimize` — Demo of the configuration optimiser

| Field | Value |
|---|---|
| Group | Setup & Ops |
| Binary path | `src/bin/ai_optimize.rs` |
| `required-features` | `full` |

## Purpose

Runs the configuration optimiser over a **built-in score**: a formula inside the program. It does not look at your deployment and asks no model, so its advice is a demonstration of the algorithm, not a recommendation for your machine.

## Build

```bash
cargo build --release --bin ai_optimize --features full
```

## Usage

```bash
ai_optimize run --rounds 20
ai_optimize status
ai_optimize report --json
```

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/IMPROVEMENTS_V71.md`](../IMPROVEMENTS_V71.md)
