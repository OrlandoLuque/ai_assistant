# `ai_cluster_node` — Distributed cluster node

| Field | Value |
|---|---|
| Group | Server |
| Binary path | `src/bin/ai_cluster_node.rs` |
| `required-features` | `full`, `server-cluster` |

## Purpose

Starts one node of a cluster. The nodes join over QUIC through a list of peers and a join token, find each other and check who is alive. The shared counters are not merged between nodes yet, and there is no distributed search or agent pool in this binary.

## Build

```bash
cargo build --release --bin ai_cluster_node --features "full,server-cluster"
```

## Usage

```bash
# First node: makes the CA of the cluster in ./ca
ai_cluster_node --node-id node1 --host 0.0.0.0 --port 8091 --quic-port 9001 \
    --ca-dir ./ca --join-token "$AI_JOIN_TOKEN"

# Another machine, with ca.der and ca_key.der copied to ./ca
ai_cluster_node --node-id node2 --host 0.0.0.0 --port 8092 --quic-port 9002 \
    --ca-dir ./ca --join-token "$AI_JOIN_TOKEN" --bootstrap-peers 192.168.1.10:9001
```

- `--host` is where HTTP and QUIC listen, `127.0.0.1` by default.
- Two nodes accept each other if the same CA signed their certificates. Without `--ca-dir` each one makes its own and stays alone. Whoever has `ca_key.der` can add nodes: keep it as a password.
- `--assistant-config` is a TOML or JSON file with the provider and the model ([format](../DEPLOYMENT.md#configuration)).

## See also

- [`docs/BINARIES.md`](../BINARIES.md)
- [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md)
