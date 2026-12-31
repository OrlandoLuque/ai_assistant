# ai_assistant — Use Cases

This document wires the binaries listed in
[`docs/BINARIES.md`](BINARIES.md) into **end-to-end scenarios**. Each case
answers four questions:

1. **Problem** — what the user is trying to do
2. **Binaries involved** — which executables to run
3. **Commands** — a copy-pasteable recipe
4. **Required features** — the Cargo feature flags you need

Eleven canonical scenarios are documented below. Additional scenarios are
listed in the companion website page
[`ai_assistant-website/use_cases.html`](../../ai_assistant-website/use_cases.html).

---

## 1. Local chat with RAG over personal documents

**Problem.** You want a desktop chat UI that answers questions using your own
markdown and text notes, 100% locally.

**Binaries.** `ai_gui`, `kpkg_tool`.

**Commands.**

```bash
# 1. Package your docs into an encrypted .kpkg bundle
cargo run --bin kpkg_tool --features rag -- create \
    --input ./my_notes \
    --output ./knowledge.kpkg

# 2. Launch the desktop GUI and open the bundle from its file dialog
cargo run --bin ai_gui --features "gui,rag"
```

**Required features.** `gui`, `rag` (and optionally `full` for tools + memory).

**Security notes.** `.kpkg` files are AES-256-GCM encrypted. Without a passphrase, the key is
one built into the app: it keeps them from a glance, not from an attacker. `kpkg_tool`
can use your own passphrase (`--passphrase`), but `ai_gui` cannot open those packages yet.

---

## 2. Cost gate in CI/CD

**Problem.** You want your CI pipeline to **fail** if the projected monthly
cost of an LLM-powered feature branch exceeds a budget.

**Binaries.** `ai_cli` (the new V77 `cost` subcommand).

**Commands.**

```bash
# In your CI step, after running the feature-branch workload.
# The command prints the figures as JSON; the limit is yours.
ai_cli cost budget --snapshot "$CI_ARTIFACT/cost_snapshot.json" \
    | jq -e '.projected_monthly_usd <= 50' \
    || { echo "::error::Budget exceeded on feature branch"; exit 1; }
```

**Required features.** `full` (for the `CostDashboard` API).

**Security notes.** Snapshot paths are canonicalized before use. `NaN`, infinite
and negative costs are read as 0.

---

## 3. Scheduled questions to a model

**Problem.** You want a cron-like daemon that asks a model on a
schedule — for example, a question for the model every
weekday morning.

**Binaries.** `ai_jobs` (new in V77), optionally `ai_cli` for delegated jobs.

**Commands.**

```bash
# 1. Define a jobs.json manifest
cat > jobs.json <<'JSON'
{
  "assistant": {
    "provider": "ollama",
    "model": "llama3",
    "system_prompt": "You are a concise reporting assistant."
  },
  "jobs": [
    {
      "id": "daily_question",
      "name": "Question of the day",
      "cron": "0 8 * * 1-5",
      "runtime": "embedded",
      "session_id": "daily_brief",
      "type": "agent",
      "task": "Write three questions to open today's team meeting"
    },
    {
      "id": "health_check",
      "name": "Quick health ping",
      "cron": "*/5 * * * *",
      "type": "shell",
      "command": "curl -sf http://localhost:8080/health"
    }
  ]
}
JSON

# 2. Validate the manifest
cargo run --bin ai_jobs --features scheduler -- validate jobs.json

# 3. Run the daemon
cargo run --bin ai_jobs --features "full,scheduler" -- run jobs.json
```

**Required features.** `scheduler` (minimum); add `full` to enable the
`embedded` runtime mode (an in-process `AiAssistant`, without RAG or tools).

**Security notes.** `MAX_JOBS = 1000`, per-job `timeout_secs` default 60s,
`std::panic::catch_unwind` protects the daemon, API key env vars are
referenced by **name** (never logged).

---

## 4. Private team assistant behind TLS, with a gateway

**Problem.** You want a self-hosted HTTPS chat endpoint that multiple
colleagues can use, with a key, a filter for
personal data, a budget and an audit log.

**Azure OpenAI note (V80).** The upstream server supports Azure OpenAI
as a first-class provider. Set `provider = "azure_openai"` in your config,
or pass `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, and
`AZURE_OPENAI_DEPLOYMENT` as environment variables. Azure uses the
`api-key` header (not Bearer) and the Azure-specific deployment URL
automatically.

**Binaries.** `ai_assistant_server` (or `ai_assistant_standalone`) as
the upstream, **`ai_proxy` (V78)** as the hardened gateway.

**Commands.**

```bash
# 1. Launch the upstream server, reachable only from this machine
cargo run --bin ai_assistant_server --features full -- \
    --host 127.0.0.1 --port 8090

# 2. Put ai_proxy in front, with TLS and the filters you turn on.
#    See examples/ai_proxy.toml for every setting.
export AI_PROXY_API_KEY="$(cat /etc/ai_proxy/key)"
cargo run --bin ai_proxy --features "server-axum,security,server-axum-tls" -- \
    --config /etc/ai_proxy/ai_proxy.toml \
    --tls-cert /etc/ssl/ai_proxy.crt \
    --tls-key  /etc/ssl/ai_proxy.key

# 3. Test from a client
curl -H "Authorization: Bearer $AI_PROXY_API_KEY" \
     -H "Content-Type: application/json" \
     -d '{"model":"gpt-4","messages":[{"role":"user","content":"hi"}]}' \
     https://ai.internal.corp/v1/chat/completions
```

**What the gateway adds over a plain `ai_assistant_server`:**

- **PII filter**: it blocks the request or the answer that contains personal data.
  It does not redact it
- **Budget enforcement** — requests over the monthly cap
  get 429 with `X-Reason: budget-exceeded`
- **LRU response cache**
- **Append-only JSONL audit log** with rotation and symlink-safe open;
  API keys only ever logged as SHA-256 hash
- **Per-key rate limiting** with `key:/sess:/ip:` bucket priority
- `X-Request-Id` on every response, and `X-Cache` on chat answers that are not streamed
- **Streamed chat** only goes through the output filters: the input filters, the budget
  and the cache are skipped

**Required features.** Upstream: `full`.
Gateway: `server-axum` + `security` + `server-axum-tls`. See `docs/IMPROVEMENTS_V78.md` for
the full design and the list of 13 security mitigations.

---

## 5. A cluster of nodes

**Problem.** You want several servers that know about each other and which of them are
alive. They do not share documents or split a search, and their counters are not merged yet.

**Binaries.** `ai_cluster_node`.

**Commands.**

```bash
# First node: it makes the CA of the cluster in ./ca
cargo run --bin ai_cluster_node --features "full,server-cluster" -- \
    --node-id node1 --host 0.0.0.0 --port 8091 --quic-port 9001 \
    --ca-dir ./ca --join-token <TOKEN>

# The others, with ca.der and ca_key.der of the first copied to their ./ca
cargo run --bin ai_cluster_node --features "full,server-cluster" -- \
    --node-id node2 --host 0.0.0.0 --port 8092 --quic-port 9002 \
    --ca-dir ./ca --join-token <TOKEN> --bootstrap-peers 192.168.1.10:9001
```

**Required features.** `full`, `server-cluster`.

---

## 6. Speak with another voice

**Problem.** You want your voice to come out changed: with effects, or written down and
spoken again by a cloned voice, with the mood it guesses from your words.

**Binaries.** `ai_virtual_mic`.

**Commands.**

```bash
# Opens a window: choose there the mode, the effects and the output device.
# To use it in a meeting you need a virtual cable already installed, such as VB-Cable.
cargo run --bin ai_virtual_mic --features audio-io
```

**Required features.** `audio-io`.

---

## 7. Butler auto-configuration on a new machine

**Problem.** You just cloned the repo on a new laptop and want the assistant
to detect your environment, available providers, and GPU, then recommend a
starter config.

**Binaries.** `ai_cli butler`, `ai_setup`.

**Commands.**

```bash
# 1. What it finds on this machine, and what it advises
cargo run --bin ai_cli --features full -- butler

# 2. Write a starter config (it asks you again: it does not read the step above)
cargo run --bin ai_setup --features full -- init
```

**Required features.** `full`.

---

## 8. MCP server as a Claude Desktop backend

**Problem.** You want Claude Desktop (or any other MCP client) to talk to
your local `ai_assistant` instance — with 22 tools: configuration, tasks, knowledge
search and research.

**Binaries.** `ai_mcp_server` (JSON-RPC over stdio).

**Commands.**

```bash
# 1. Build it, and see the tools it offers
cargo build --release --bin ai_mcp_server --features full
./target/release/ai_mcp_server --list-tools

# 2. Add it to claude_desktop_config.json. Claude Desktop starts it by itself:
# {
#   "mcpServers": {
#     "ai_assistant": {
#       "command": "/path/to/target/release/ai_mcp_server",
#       "args": []
#     }
#   }
# }
```

**Required features.** `tools` is enough; `full` adds knowledge search and research.

---

## 9. NPCs in games via FFI (new in V79)

**Problem.** You're building a game in Unity, Unreal, or Bevy and want
non-player characters to drive their dialogue and behavior through an
LLM — without your game making HTTP requests itself, no tokio
runtime in the engine, and a native C ABI the game engine can consume directly.

**Binaries / libraries.** `libai_assistant.{so,dylib,dll}` +
`include/ai_assistant.h` — built with `--features ffi`.

**Commands.**

```bash
# 1. Build the shared library + auto-generated C header.
cargo build --features ffi --profile release-fast

# 2. Drop the artifacts into your engine's native plugin folder:
#    - include/ai_assistant.h
#    - target/release-fast/libai_assistant.{so,dylib,dll}
#    - target/release-fast/libai_assistant.a (optional, for Unreal
#      which prefers static linking)

# 3. Call from C (minimal NPC driver):
cat > npc_demo.c <<'C'
#include "ai_assistant.h"
#include <stdio.h>

int main(void) {
    AiAssistantHandle *h = ai_assistant_new_with_prompt(
        "You are a gruff blacksmith. Reply in <= 30 words, in-character.");
    ai_assistant_set_provider(h, AI_PROVIDER_KIND_OLLAMA);
    ai_assistant_set_model(h, "llama3.2:3b");

    char *reply = NULL;
    int rc = ai_assistant_send_message(
        h, "A stranger asks about your wares.", &reply);
    if (rc == 0) {
        printf("Blacksmith: %s\n", reply);
        ai_assistant_free_string(reply);
    }
    ai_assistant_free(h);
    return rc;
}
C

gcc -I include npc_demo.c -L target/release-fast -lai_assistant \
    -o /tmp/npc_demo
LD_LIBRARY_PATH=target/release-fast /tmp/npc_demo
```

**Required features.** `ffi` (minimum, zero-dep). Add `rag` to
automatically build RAG context from an indexed world lore corpus.
Add `full` for the rest of the providers and tools.

**Security notes.**

- Each `AiAssistantHandle *` is **single-threaded** (SQLite-style).
  Pin each NPC's handle to a dedicated worker thread, or use a
  message queue to serialize access.
- Every entry point has a `catch_unwind` panic boundary — panics
  never escape into the game engine.
- Strings from `ai_assistant_send_message` must be freed via
  `ai_assistant_free_string`, **not** `free(3)`.
- Do not build with `release-protected`: it aborts on a panic, and that closes the
  game. `release` and `release-fast` are fine.

**See also.**

- [`docs/FFI.md`](FFI.md) — full API reference
- [`examples/ffi_c/`](../examples/ffi_c/) — C example with per-platform
  build instructions
- [`examples/ffi_python/`](../examples/ffi_python/) — Python example
  (ctypes, zero-dep)
- [`examples/ffi_node/`](../examples/ffi_node/) — Node.js example
  (koffi, pure-JS FFI bridge)
- [`examples/ffi_java/`](../examples/ffi_java/) — Java example (JNA)
- [`docs/BINARIES.md`](BINARIES.md#library-artifacts-v79-new) —
  library artifact naming per platform

---

## 10. Verified AI responses with anti-hallucination pipeline

**Problem.** You want to compare what a model says with a document you trust, and see
which statements have no support in it. It helps you review; it does not replace a
professional.

**Binaries.** `ai_cli`.

**Commands.**

```bash
# Compare the answer with a leaflet you have
cargo run --bin ai_cli --features full -- \
    verify "What are the side effects of ibuprofen?" \
    --knowledge leaflet.md \
    --strategy verify-mark \
    --faithfulness \
    --quality-gates --exit-code-on-fail
```

**Required features.** `full` (includes `eval` which gates quality gates
and faithfulness scoring).

**How it works.** The anti-hallucination pipeline decomposes the LLM
response into atomic claims, scores each for groundedness against the
provided file (`--knowledge`), and applies the configured
strategy to ungrounded claims. Seven strategies are available:
`omit`, `mark`, `warn`, `footnote`, `verify-mark`, `verify-omit`, `ask`.

---

## 11. Academic literature review with BibTeX export

**Problem.** You are writing a research paper and need to search academic
databases, generate a structured literature review, and export citations
in BibTeX format.

**Binaries.** `ai_cli` (with `research` feature).

**Commands.**

```bash
# 1. Search across the five providers
cargo run --bin ai_cli --features "full" -- research \
    "transformer attention mechanisms" \
    --providers arxiv,scholar,pubmed,openalex,crossref \
    --max-results 20

# 2. Generate a literature review with its BibTeX bibliography.
#    `review` is a subcommand, and no model is involved.
cargo run --bin ai_cli --features "full" -- research review \
    "reinforcement learning from human feedback" \
    --mode systematic \
    --out review.md --bibtex

# 3. Index what was found, then ask it
cargo run --bin ai_cli --features "full" -- research \
    "reinforcement learning from human feedback" --index papers.db
cargo run --bin ai_cli --features "full" -- research ask \
    "which of them evaluate on human preferences?" --index papers.db

# 4. Import an existing .bib file into the knowledge base
# (MCP tool `import_bibtex`, or `BibParser` from Rust -- no CLI subcommand)
```

**Required features.** `full`, `research`.

**Security notes.** Academic API keys (`SEMANTIC_SCHOLAR_API_KEY`,
`NCBI_API_KEY`) are read from environment variables and never logged.
BibTeX input is sanitized against LaTeX injection (`\input`, `\write18`).
File size limits: max 10 MB, max 10K entries.

---

## Cross-references

- [`docs/GUIDE_ANTI_HALLUCINATION.md`](GUIDE_ANTI_HALLUCINATION.md) — practical
  guide to the anti-hallucination pipeline, strategies, and quality gates.
- [`docs/GUIDE_RESEARCH.md`](GUIDE_RESEARCH.md) — practical guide to academic
  search, literature reviews, BibTeX, and verified research.
- [`docs/BINARIES.md`](BINARIES.md) — the inventory of binaries.
- [`docs/FFI.md`](FFI.md) — V79 C FFI API reference (updated V80: Azure setters).
- [`docs/IMPROVEMENTS_V88.md`](IMPROVEMENTS_V88.md) — V88 anti-hallucination,
  research, and quality gates wiring.
- [`docs/IMPROVEMENTS_V80.md`](IMPROVEMENTS_V80.md) — V80 Azure OpenAI provider.
- [`docs/IMPROVEMENTS_V79.md`](IMPROVEMENTS_V79.md) — V79 workstreams
  and design decisions.
- [`docs/IMPROVEMENTS_V77.md`](IMPROVEMENTS_V77.md) — why V77 added `ai_jobs`
  and the `ai_cli cost` subcommand.
- [`CHANGELOG.md`](../CHANGELOG.md) — release history.
