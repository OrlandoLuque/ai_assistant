# `ai_gpu_share` — Local state of the GPU sharing design

| Field | Value |
|---|---|
| Group | GPU Sharing |
| Binary path | `src/bin/ai_gpu_share.rs` |
| `required-features` | `full`, `gpu-sharing` |
| Added in | V73 |

## Purpose

Manages the local side of the GPU sharing design: identity, configuration and credits. **It does not join any network yet**: `start` prints the mode and the identity, and says that peer discovery is pending. No inference is served or requested.

## Build

```bash
cargo build --release --bin ai_gpu_share --features "full,gpu-sharing"
```

## Subcommands

`start` · `stop` · `status` · `models` · `credits` · `peers` · `backup-keys` · `restore`.

## Usage

```bash
ai_gpu_share start --provider
ai_gpu_share status
ai_gpu_share credits
ai_gpu_share backup-keys ./keys.bak
ai_gpu_share restore ./keys.bak
```

## What the library has for it

The rules are written and tested as code, and nothing uses them over a network yet: credits locked before the work, receipts with three signatures, an auditor chosen by commit and reveal, a GPU challenge, and private networks with a list of members.

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/IMPROVEMENTS_V73.md`](../IMPROVEMENTS_V73.md)
