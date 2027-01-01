# ai_assistant — Binary Catalogue

This document is the authoritative inventory of every executable binary
shipped by the `ai_assistant` crate. It is kept in lockstep with the
companion page
[`ai_assistant-website/binaries.html`](../../ai_assistant-website/binaries.html).

> **Total binaries: 42**
>
> Each binary is a first-class consumer of the library and is gated behind
> the feature flags listed below. Binaries with `required-features` that
> are not satisfied by your current build are simply skipped by Cargo.
>
> This count is checked against `Cargo.toml` by
> [`scripts/check_binaries_documented.py`](../scripts/check_binaries_documented.py)
> in CI. It used to say **26**, which had been wrong for fifteen binaries and
> for a long time — a page that calls itself the authoritative inventory and is
> 60 % complete is worse than no page, because it answers "does that binary
> exist?" with a confident no. Rows 27–41 are the ones it was missing.
>
> Rows without a link have no dedicated page yet. The link is omitted rather
> than pointed at a file that is not there.

## Summary table

Each binary has a dedicated page in [`docs/binaries/`](binaries/) — click the name to open it.

| # | Binary | Group | `required-features` | Purpose |
|---|--------|-------|---------------------|---------|
| 1 | [`ai_cli`](binaries/ai_cli.md) | CLI | — | Non-interactive CLI (scan, query, bench, test, cost, ...) |
| 2 | [`ai_assistant_cli`](binaries/ai_assistant_cli.md) | CLI | — | Interactive REPL (chat-style) |
| 3 | [`ai_assistant_server`](binaries/ai_assistant_server.md) | Server | `full` | HTTP server |
| 4 | [`ai_assistant_standalone`](binaries/ai_assistant_standalone.md) | Server | `full`, `server-axum` | HTTP service in one binary, with the `/mcp` route |
| 5 | [`ai_cluster_node`](binaries/ai_cluster_node.md) | Server | `full`, `server-cluster` | Distributed cluster node (QUIC mesh) |
| 6 | [`ai_proxy`](binaries/ai_proxy.md) | Server | `server-axum` | API gateway in front of servers that speak the format of OpenAI |
| 7 | [`ai_gui`](binaries/ai_gui.md) | GUI | `gui` | egui desktop chat |
| 8 | [`ai_gui-pro`](binaries/ai_gui-pro.md) | GUI | `gui-pro` | Extended desktop GUI (power users) |
| 9 | [`ai_setup_gui`](binaries/ai_setup_gui.md) | GUI | `gui`, `hardware-detection`, `model-recommender` | Graphical setup |
| 10 | [`ai_logs_gui`](binaries/ai_logs_gui.md) | GUI | `gui-logs` | Log viewer desktop app |
| 11 | [`ai_setup`](binaries/ai_setup.md) | Setup & Ops | `full` | Terminal setup: checks, starter config, server, Docker, models |
| 12 | [`ai_optimize`](binaries/ai_optimize.md) | Setup & Ops | `full` | Finds the sampling settings a model answers your tasks best with |
| 13 | [`ai_jobs`](binaries/ai_jobs.md) **(new in V77)** | Setup & Ops | `scheduler` | Cron-like job daemon (delegated + embedded) |
| 14 | [`ai_logs`](binaries/ai_logs.md) | Setup & Ops | `distributed-network` | Reads JSONL logs from a local folder |
| 15 | [`ai_virtual_mic`](binaries/ai_virtual_mic.md) | Media | `audio-io` | Voice effects for the microphone |
| 16 | [`ai_virtual_mic_host`](binaries/ai_virtual_mic_host.md) | Media | `audio` | Slots and priorities for the programs that share the mic |
| 17 | [`ai_virtual_cam`](binaries/ai_virtual_cam.md) | Media | `video-io` | Webcam preview with video effects |
| 18 | [`kpkg_tool`](binaries/kpkg_tool.md) | Knowledge | `rag` | Encrypted knowledge package tool (.kpkg) |
| 19 | [`ai_gpu_share`](binaries/ai_gpu_share.md) | GPU Sharing | `full`, `gpu-sharing` | Local state of the GPU sharing design; joins no network yet |
| 20 | [`ai_test_harness`](binaries/ai_test_harness.md) | Testing | `full`, `browser` | Multi-category test harness |
| 21 | [`ai_skills`](binaries/ai_skills.md) **(V96)** | Self-Learning | `skill-forge` | Skill Forge auditor CLI |
| 22 | [`ai_skills_gui`](binaries/ai_skills_gui.md) **(V96)** | Self-Learning | `skill-forge`, `gui-pro` | Skill Forge auditor GUI |
| 23 | [`ai_prompt_synth`](binaries/ai_prompt_synth.md) **(V96)** | Self-Learning | `prompt-synthesis` | Fragment Synthesis auditor CLI |
| 24 | [`ai_prompt_synth_gui`](binaries/ai_prompt_synth_gui.md) **(V96)** | Self-Learning | `prompt-synthesis`, `gui-pro` | Fragment Synthesis dashboard |
| 25 | [`ai_feedback`](binaries/ai_feedback.md) **(V96)** | Self-Learning | `feedback-loop` | Feedback Loop auditor CLI |
| 26 | [`ai_feedback_gui`](binaries/ai_feedback_gui.md) **(V96)** | Self-Learning | `feedback-loop`, `gui-pro` | Feedback Loop dashboard |
| 27 | `ai_corrections` | Self-Learning | `self-correction` | Audits the self-correction run ledger and the review queue |
| 28 | `ai_corrections_gui` | Self-Learning | `gui-corrections` | Visual auditor for the self-correction review queue |
| 29 | `ai_breeder` | Self-Learning | `prompt-breeder` | PromptBreeder auditor CLI |
| 30 | `ai_breeder_gui` | Self-Learning | `prompt-breeder`, `gui-pro` | PromptBreeder auditor GUI |
| 31 | `ai_recipes` | Self-Learning | — | Recipes auditor CLI |
| 32 | `ai_recipes_gui` | Self-Learning | `gui-recipes` | Visual auditor for recipe definitions |
| 33 | `ai_acp` | Server | `acp` | Agent Client Protocol server (JSON-RPC over stdio) |
| 34 | `ai_acp_audit` | Testing | `acp` | Checks SLO compliance of `ai_acp serve` logs (`--strict`: exit 1 on a breach, or with nothing to judge) |
| 35 | `ai_acp_audit_gui` | GUI | `gui-acp` | Visual auditor for ACP SLO log files |
| 36 | `ai_local_infer` | Media | `local-inference` | Drives the in-process `Backend` trait; streams chunks, logs SLO records |
| 37 | `ai_local_infer_audit` | Testing | `local-inference` | Checks SLO compliance of `ai_local_infer` records (same `--strict`) |
| 38 | `ai_local_infer_audit_gui` | GUI | `gui-local-inference` | Visual auditor for local-inference SLO logs |
| 39 | `ai_backup` | Setup & Ops | `backup` | Encrypted, signed backup archives (create / restore / verify) |
| 40 | `mock_llama_server` | Testing | `vision` | Stand-in for `llama-server` used by `embedded_server` integration tests |
| 41 | `ai_mcp_server` **(V305)** | Server | `tools` | MCP server over stdio (JSON-RPC 2.0) — the real transport, not the example |
| 42 | `ai_procedures_gui` **(V543)** | Self-Learning | `advanced-memory`, `gui-pro` | Read-only auditor of what procedures learnt: standing per model, versions, proposals, history. Its CLI is `ai_cli procedures` |

## Detailed descriptions

### MCP

#### `ai_mcp_server` (V305)

An MCP server over **stdio**, speaking newline-delimited JSON-RPC 2.0 — the transport
Claude Desktop, Claude Code and the rest of the MCP ecosystem use to launch a local
server. It registers the library's real tool sets: 22 tools in a full build (config, tasks,
knowledge and research), plus the tables you load with `--table`. The groups that execute
something (benchmarks, events, containers) stay off until you turn them on in
`mcp-publish.json`, next to the executable. Agents and voice also need something
that only a program of yours can give them. Home needs the `home-automation` feature and
the address of the house in the environment: `AI_HOME_URL`, and if they apply `AI_HOME_TYPE`
(`home_assistant`, which is the default, `openhab` or `mqtt`) and `AI_HOME_TOKEN`.
`ai_assistant_server` reads the same three, and without an address it has no home tools.

```bash
cargo run --bin ai_mcp_server --features tools -- --list-tools
```

Registering it with a client:

```json
{ "mcpServers": { "ai_assistant": { "command": "ai_mcp_server", "args": [] } } }
```

Two things about it are worth knowing before you extend it:

- **stdout belongs to the protocol.** Anything written there that is not a JSON-RPC frame
  desynchronises the client, and the symptom ("the server disconnected") appears nowhere
  near the cause. Every human-facing byte — `--help` included — goes to stderr.
- **Notifications get no reply.** A JSON-RPC request without an `id` must not be answered,
  and every client sends `notifications/initialized`. `McpServer::handle_stream_message`
  returns `Option<String>` for exactly this; `handle_message` returns `String` and cannot
  express it.

`examples/mcp_server.rs` is *not* this. It demonstrates the API against two requests it
writes itself and never reads stdin.

**Verified end to end**, not just unit-tested. Six messages into the real binary over a
pipe, five replies out — the `notifications/initialized` correctly got none:

| in | out |
|----|-----|
| `initialize` | negotiated `2025-03-26` |
| `notifications/initialized` | *(nothing, as the spec requires)* |
| `tools/call` &rarr; `task_create` | a task actually written to SQLite |
| `tools/call` &rarr; `task_list` | reads the same task back — state persists across calls |
| `tools/call` &rarr; a tool that does not exist | JSON-RPC `-32601`, not a crash |
| `resources/list` | `[]` — this build registers none |

stdout carried nothing but valid JSON frames; the diagnostics went to stderr.


### CLI & REPL

#### `ai_cli`
Non-interactive CLI for scripting, CI/CD, and one-shot queries. It has
21 subcommands.

```bash
cargo run --bin ai_cli -- scan
cargo run --bin ai_cli -- query "What is Rust?"
cargo run --bin ai_cli --features full -- cost report --snapshot cost.json
cargo run --bin ai_cli --features full -- verify "Is water wet?" --strategy mark --faithfulness
cargo run --bin ai_cli --features "full,research" -- research "transformer attention" --bibtex
cargo run --bin ai_cli --features full -- quality gates list
```

Subcommands: `scan`, `providers`, `models`, `config`, `butler`, `query`, `qa`, `profiles`,
`bench`, `test`, `cost`, `verify`, `vision-check`, `research`, `quality`, `tool`,
`workflow`, `benchmark`, `retrieval`, `recipes`, `procedures`, `help`.

**Three of them in more detail:**

- `verify <prompt>` — One-shot query with anti-hallucination pipeline.
  Flags: `--strategy <mark|omit|warn|footnote|verify-mark|verify-omit|ask>`,
  `--min-confidence <0.0-1.0>`, `--faithfulness`, `--cove`, `--quality-gates`.
- `research <query>` — Search academic databases (requires `research` feature).
  Flags: `--providers <arxiv,semantic_scholar,pubmed,openalex,crossref>`, `--max-results <N>`,
  `--bibtex`. `research review <topic>` builds a review of a topic.
- `quality gates list|check <text>` — Inspect or run quality gates.
- `quality judge --prompt <P> --response <R> [--judges N]` — Score a response with an
  LLM judge (Relevance, Coherence, Helpfulness, Safety on 0–10) against the configured
  provider. `--judges N` asks N times and takes the **median**, which is what survives
  one judge going off (the mean does not). A metric the judge did not score is **not
  shown and not counted as zero**, and the command exits 1 if it scored nothing.
- `quality bias <file.jsonl> [--judge <model>]` — Diagnose two biases of the judge over
  a **batch** of scores already put. No provider and no `eval` feature: reads notes and
  does arithmetic. Each line carries `score` plus either `response` or `length_chars`,
  and optionally `generator`.
  - **Verbosity**: the Spearman rank correlation between length and score. Rank and not
    Pearson because nothing says the relation should be linear; the question is whether
    one grows with the other.
  - **Self-preference**: the mean score of the judge's own family minus the rest, with
    the size of each side printed next to it, because a delta over two texts is noise.
  - A quantity that **cannot be measured** (fewer than three observations, no variation
    in length or score, one side of the batch empty) is reported as such and never as a
    zero — on a correlation, zero is the *best* possible news about the bias, so using it
    for "I could not measure" would turn ignorance into a clean bill of health.
  - Neither number proves a bias alone, and the command says so: a positive correlation
    is equally consistent with the long answers in that batch being genuinely better.
    What it gives is the signal that a controlled comparison is worth setting up, and a
    number to compare against after changing the prompt.

#### `ai_assistant_cli`
Interactive terminal REPL. Good for exploring models without leaving the
terminal.

### Servers

#### `ai_assistant_server`
HTTP server: chat, sessions, configuration and metrics. It has no MCP: for that, use
`ai_mcp_server`, or the `/mcp` route of `ai_assistant_standalone`. Requires `full`.

#### `ai_assistant_standalone`
The axum HTTP server and, with `--repl`, the interactive console, in one binary. Good
default for `systemd`-managed deployments.

#### `ai_cluster_node`
Starts one node of a cluster, that joins the others over QUIC. The shared counters are
not merged between nodes yet. Requires `full`, `server-cluster`.

#### `ai_proxy` **(gateway hardened in V78)**
API gateway that sits in front of `ai_assistant` servers, or of other HTTP servers that
speak the format of OpenAI. Two feature profiles:

- `--features server-axum` — router + round-robin LB + session affinity +
  health checks + optional Bearer auth. V77 parity.
- `--features "server-axum,security"` — full gateway with guardrails.

Gateway middlewares (feature-gated by `security`):

- Per-key **rate limiter** (sliding window, `key:sha256(bearer) → sess → ip`)
- **PII input/output** filter via `PiiGuard`: it **blocks** the request or
  the answer that contains personal data. It does not redact it, and turning on the
  input or the output turns on both
- **Toxicity** filter (input + output) via `ToxicityGuard`
- **Prompt-injection / attack** guard via `AttackGuard`
- **Budget enforcement** via `DefaultCostMiddleware` (returns 429
  `X-Reason: budget-exceeded`)
- **LRU response cache** (with the PII filter on, an answer with personal data
  is blocked and never stored)
- **Append-only JSONL audit log** with size + count rotation, symlink-safe
  open (`O_NOFOLLOW` on Unix, pre-check on Windows), API keys only logged
  as SHA-256 hash

Configuration:

```bash
# TOML config file (recommended)
ai_proxy --config examples/ai_proxy.toml

# Dry-run: validate and print the merged config
ai_proxy --config examples/ai_proxy.toml --dry-run

# CLI overrides still work and win over the file
ai_proxy --config ai_proxy.toml --port 9000 --disable-cache
```

CLI flags (all optional, all override the config file):

- `--config <PATH>` — TOML config file
- `--port <PORT>` — override listen port
- `--backends <a:p,b:p,...>` — override upstream list
- `--health-interval <SECS>` — override health check cadence
- `--audit-log <PATH>` — enable audit log at path
- `--audit-max-files <N>` — rotation count
- `--enable-pii-redaction` — put a mark in place of the personal data of each request
- `--disable-cache` — force cache off
- `--cost-snapshot <PATH>` — where what has been spent in the month is kept between starts
- `--dry-run` — validate config and exit
- `--api-key <KEY>` — prefer the `AI_PROXY_API_KEY` env var, so that the key does not
  show in the process list
- `--trust-proxy`, `--routing-policy <P>`, `--tls-cert <PATH>`, `--tls-key <PATH>`

Environment:

- `AI_PROXY_API_KEY` — Bearer auth key; wins over the config file, and `--api-key` wins
  over it

Response headers:

- `X-Request-Id` — UUID v4 echoed on every response
- `X-Cache: HIT|MISS` — cache status (chat answers that are not streamed)
- `X-Reason` — set on 403 (`input_guard`), 429 (`budget_exceeded`, `rate_limit`) and 503
  (`output_guard`)

Chats, completions and embeddings go through the filters and the budget, streamed or not.
While there is any of them, a `POST` to another route is refused with a 403, unless
`allow_unfiltered_routes = true`.

### GUIs

#### `ai_gui`
egui-based desktop chat for everyday interactive use.

#### `ai_gui-pro`
Extended variant, with workflow templates and a sessions panel.

#### `ai_setup_gui`
Graphical setup, with tabs for setup, config, nodes, Docker, models, hardware and backup.

#### `ai_logs_gui`
Desktop viewer for the same local logs as `ai_logs`.

### Setup & Ops

#### `ai_setup`
Setup from the terminal: checks what is installed, writes a starter config with a
provider and a model, and helps with the server, Docker, backups and models.

#### `ai_optimize`
Asks a model questions whose answer you know, with different temperatures, `top_p` and
reply limits, and says with which ones it gets more of them right.

#### `ai_jobs` **(new in V77)**
Cron-like job daemon.

```bash
cargo run --bin ai_jobs --features scheduler -- validate examples/jobs.json
cargo run --bin ai_jobs --features scheduler -- list      examples/jobs.json
cargo run --bin ai_jobs --features scheduler -- dry-run   examples/jobs.json --minutes 120
cargo run --bin ai_jobs --features scheduler -- run       examples/jobs.json
```

Two runtime modes per job:

- `delegated` *(default)* — shells out to `ai_cli` or any shell command.
  Always available.
- `embedded` — runs an in-process `AiAssistant` that keeps the session between
  jobs. It has no RAG, tools or memory. Gated behind `--features full`.

Manifest is **JSON** (see [`examples/jobs.json`](../examples/jobs.json)). A job can also be a
[workflow](binaries/ai_jobs.md#workflows): a file of steps, each after the ones it needs.

Security:

- Per-job `timeout_secs` (default 60s): the process is killed; an embedded job is only
  no longer waited for
- `MAX_JOBS = 1000` hard cap
- `std::panic::catch_unwind` protects the daemon from job panics
- A provider that does not exist, or a workflow that cannot run, is an error of `validate`. `run` does not start with that provider, and skips that job
- In a workflow, a shell step gets the output of another in a variable and never in the command itself, where it would be run
- A job of type `tool` runs one of the tools of `ai_cli tool list` in the folder where `ai_jobs` started, without a model or network
- API key env vars are referenced by **name** — never logged

#### `ai_logs`
Lists, shows, follows and exports the JSONL logs of a local folder (`./logs` by default).
It collects nothing over the network.

### Media

#### `ai_virtual_mic`
Voice effects for your microphone (anonymizer, distorter, snore detector, pitch shifter,
…). It plays the result on an audio device you already have, such as VB-Cable: it does
not create one.

#### `ai_virtual_mic_host`
A small TCP server that gives turns and priorities to the programs that want to use the
mic. It carries no audio.

#### `ai_virtual_cam`
Preview of your webcam with 19 video effects (blur, edge detect, sepia, …). It does not
create a virtual camera device yet.

### Knowledge

#### `kpkg_tool`
Create, list, inspect and extract encrypted knowledge packages (`.kpkg`). AES-256-GCM;
they are not signed.

### GPU Sharing

#### `ai_gpu_share`
CLI for the local state of the GPU sharing design: identity, config and credits. It does
not join any network or serve inference yet. Requires `full` + `gpu-sharing`.

### Testing

#### `ai_test_harness`
Multi-category test harness used by CI and by local developers to run
feature-gated integration tests without having to remember every
`cargo test` incantation. Requires `full` + `browser` (for crawl policy
tests).

**V88 categories added:** `anti-hallucination` (3 tests), `quality-gates`
(4 tests), `faithfulness` (2 tests), `verification` (2 tests),
`research` (4 tests, gated `research`).

## Library artifacts (V79, new)

Beyond the binaries, V79 ships `ai_assistant` itself as a shared
**and** static library via the new `ffi` Cargo feature. Downstream
C / C++ / C# / Unity / Unreal / Bevy consumers can link directly
against these outputs without cargo or Rust tooling.

| Platform       | cdylib                  | staticlib             | Import lib              |
|----------------|-------------------------|-----------------------|-------------------------|
| Linux          | `libai_assistant.so`    | `libai_assistant.a`   | —                       |
| macOS          | `libai_assistant.dylib` | `libai_assistant.a`   | —                       |
| Windows MSVC   | `ai_assistant.dll`      | `ai_assistant.lib`    | `ai_assistant.dll.lib`  |
| Windows GNU    | `ai_assistant.dll`      | `libai_assistant.a`   | `libai_assistant.dll.a` |

Build recipe:

```bash
cargo build --features ffi --profile release-fast
```

`release` and `release-fast` both unwind on a panic, which is what the `catch_unwind`
boundary of the FFI needs; `release-fast` compiles sooner. Do not use `release-protected`
here: it aborts, and a panic would close your program.

The committed `include/ai_assistant.h` header (auto-regenerated by
`build.rs` via `cbindgen`) declares:

- 23 `extern "C"` functions (`ai_assistant_new`,
  `ai_assistant_send_message`, ...)
- 9 return-code `extern const int` statics (`AI_OK`,
  `AI_ERR_NULL_PTR`, ...)
- Flat `AiProviderKind` C enum (18 variants)
- Opaque `struct AiAssistantHandle`

Full API reference: [`docs/FFI.md`](FFI.md). Minimal C example:
[`examples/ffi_c/`](../examples/ffi_c/).

**Required features.** `ffi` (minimum). Add `rag` to dispatch
`send_message` through `generate_sync_with_rag`. Add `full` to
enable every provider/tool/middleware the Rust side knows about.

## Cross-references

- [`docs/USE_CASES.md`](USE_CASES.md) — end-to-end scenarios that wire
  several binaries together.
- [`docs/FFI.md`](FFI.md) — V79 C FFI API reference.
- [`docs/IMPROVEMENTS_V79.md`](IMPROVEMENTS_V79.md) — V79 workstreams
  and design decisions.
- [`docs/IMPROVEMENTS_V77.md`](IMPROVEMENTS_V77.md) — rationale behind the
  V77 additions (`ai_jobs`, `ai_cli cost`, etc.).
- [`docs/IMPROVEMENTS_V88.md`](IMPROVEMENTS_V88.md) — V88 anti-hallucination,
  research, and quality gates wiring.
- [`CHANGELOG.md`](../CHANGELOG.md) — release-by-release history.
