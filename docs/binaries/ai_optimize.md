# `ai_optimize` — Configuration optimiser

| Field | Value |
|---|---|
| Group | Setup & Ops |
| Binary path | `src/bin/ai_optimize.rs` |
| `required-features` | `full` |

## Purpose

Asks a model questions whose answer you know, with different values of `temperature`, `top_p` and the limit of the reply, and says with which ones it gets more of them right. The rest of the configuration (RAG, cache, guardrails) is not tried: a question to the model does not go through it.

## Build

```bash
cargo build --release --bin ai_optimize --features full
```

## Usage

```bash
# tasks.json: [{"prompt": "What is 17 + 25? Only the number.", "expect": "42"}]
ai_optimize run --tasks tasks.json --model llama3.2:3b --rounds 20
ai_optimize status
ai_optimize report --json
```

The score is the part of the answers that have the text of `expect`, so a round with ten tasks moves in steps of 0.1: with few tasks, differences between configurations are chance. Each round asks every task once or twice: `--max-calls N` is the most questions in one, and `--timeout SECS` how long asking every task once may take. Without them there is no limit. A configuration that could not be measured stops the program, and nothing is saved.

The state is kept in `.ai_optimizer_state.json`, in the directory it runs in, with the model and the tasks it was measured on. With others it asks for `ai_optimize reset`.

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/IMPROVEMENTS_V71.md`](../IMPROVEMENTS_V71.md)
