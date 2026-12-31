<!-- Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander) -->

> **This software is licensed under [PolyForm Noncommercial 1.0.0](LICENSE). For commercial use, please contact [orlando.luque@gmail.com](mailto:orlando.luque@gmail.com).**

# ai_assistant

A comprehensive Rust library for LLM integration — local and cloud. 19 providers, 5-tier RAG, multi-agent orchestration, autonomous agents, distributed computing, anti-hallucination pipeline, academic research APIs, and 49+ MCP tools. Single crate, zero-runtime, 597K lines across 583 source files.

![Rust](https://img.shields.io/badge/Rust-Edition%202021-orange)
![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue)
![Tests](https://img.shields.io/badge/tests-9400-brightgreen)
![LOC](https://img.shields.io/badge/LOC-597K-blue)
![Gates](https://img.shields.io/badge/CI%20gates-19-blue)

> **Status: not production-validated. Single author. Use at your own risk.**
>
> It has never run in production and has no external users, so treat every capability as
> unproven in the field. What it does have is **verification you can check yourself**, because
> the honest answer to "is this any good?" is a measurement and not an adjective:
>
> - **9,400 tests** (`cargo test --features "$FEATURES_STD" --lib` — the set
>   [`ci.yml`](.github/workflows/ci.yml) defines and runs), and **19 automated gates** in CI —
>   not just compile-and-test. They enforce that the documentation does not lie: every
>   `ai_cli` command shown in the docs is accepted by the binary, every `use` in a Markdown
>   code fence resolves, every Rust block of the guide that can stand alone compiles (and the
>   ones that cannot are listed by name, a list that may only shrink), every intra-doc link points at a symbol that exists, the binary
>   inventory matches `Cargo.toml`, the front-page numbers above match the tree, and the list
>   of gates itself is checked against the gates that run.
> - **Mutation testing** (`scripts/mutate.py`), because a green suite proves the tests pass,
>   not that they would notice if the code were wrong. Each spec pairs an invariant with the
>   smallest change that breaks it, *and the reason it matters*.
> - **A documented defect-class habit.** The recurring failure here was capability that was
>   built, tested, documented — and never connected, or silently degraded to a weaker path.
>   The sweeps that hunted it, what they found, and the gates added so it cannot come back are
>   in [`CHANGELOG.md`](CHANGELOG.md) and [`docs/modus-operandi.md`](docs/modus-operandi.md).
>
> **And it still needs more hammering.** Those sweeps were *manual*, which means they found a
> lot and do not repeat themselves. Measured on 2026-10-09 across the 353 modules in `lib.rs`,
> **five** — `data_source_client`, `container_tools`, `rerank_service`, `gdpr`, `redis_backend`,
> 4,325 lines together — have no mention anywhere in the tree except their own `pub mod` line.
> They are `pub`, so an external consumer could use them; nothing here does. **There is no gate
> yet that would refuse a sixth**, and until there is, "it was swept" is a statement about the
> past. Tracked as N143.
>
> Known gaps are tracked rather than hidden: see [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md),
> which marks each capability `hecho` / `parcial` / `no` and says what is missing.

## Quick Start

### Option A: Download Pre-Built Binaries (No Rust Needed)

Download the latest release from [**GitHub Releases**](https://github.com/OrlandoLuque/ai_assistant/releases), extract, and run:

```bash
ai_assistant_cli.exe
```

### Option B: Install with cargo, from the repository

```bash
cargo install --git https://github.com/OrlandoLuque/ai_assistant --bin ai_assistant_cli --features "full,butler"
```

### Option C: Clone & Build

```bash
git clone https://github.com/OrlandoLuque/ai_assistant.git
cd ai_assistant
cargo build --release --bin ai_assistant_cli --features "full,butler"
```

> **Full guide**: See [**docs/GETTING_STARTED.md**](docs/GETTING_STARTED.md) for detailed instructions, server setup, code snippets in multiple languages, and more.

## Included Binaries

The crate declares **42** binaries; `docs/BINARIES.md` is the full inventory, checked
against `Cargo.toml` in CI.

The release archive ships **14 of them**: the headless ones, listed in
`.github/workflows/release.yml`. The desktop GUIs are excluded on purpose — they pull
`eframe` and need system libraries that would have to be present on the target machine.
This line used to read "all 26 binaries ship in the release zip", which was wrong about
the count and wrong about what ships: someone downloading it looking for `ai_gui` would
not find it, and nothing told them why.

The table below is a selection, not the inventory.

| Binary | Description |
|--------|-------------|
| `ai_cli` | Power-user CLI with scan, query, config, diagnostics (-v/-vv/-vvv) |
| `ai_assistant_cli` | Interactive REPL with auto-detection of local LLMs |
| `ai_assistant_server` | HTTP API server — OpenAI-compatible drop-in replacement |
| `ai_assistant_standalone` | All-in-one launcher with server + bundled GUI |
| `ai_gui` | Desktop GUI with chat, knowledge management, and FreshContext mode |
| `ai_gui-pro` | Full-feature desktop app with 18 panels across 6 categories |
| `ai_cluster_node` | Distributed cluster node with QUIC mesh and CRDTs |
| `ai_proxy` | OpenAI-compatible reverse proxy with failover + quality gates |
| `ai_optimize` | Context / prompt / RAG optimizer and tuner |
| `ai_jobs` | Background job runner for scheduled and autonomous tasks |
| `ai_logs` | CLI log viewer with redaction and filtering |
| `ai_logs_gui` | Desktop log viewer with live tail and search |
| `ai_setup` | Interactive setup + provider detection CLI |
| `ai_setup_gui` | Graphical onboarding wizard |
| `ai_test_harness` | End-to-end test and evaluation harness |
| `ai_gpu_share` | GPU sharing daemon for multi-process LLM inference |
| `ai_virtual_cam` | Virtual camera source driven by LLM output |
| `ai_virtual_mic` | Virtual microphone source driven by TTS |
| `ai_virtual_mic_host` | Audio routing host for ai_virtual_mic |
| `kpkg_tool` | Create, inspect, and extract encrypted knowledge packages |
| `ai_skills` | Skill Forge auditor CLI (list, inspect, verify ledger) — requires `skill-forge` |
| `ai_skills_gui` | Skill Forge auditor GUI with content/WASM hash verification — `skill-forge + gui-pro` |
| `ai_prompt_synth` | Fragment Synthesis auditor CLI (show ledger, arms summary) — `prompt-synthesis` |
| `ai_prompt_synth_gui` | Fragment Synthesis dashboard (clusters, arms, reward history) — `prompt-synthesis + gui-pro` |
| `ai_feedback` | Feedback Loop auditor CLI (ledger, stats, retractions) — `feedback-loop` |
| `ai_feedback_gui` | Feedback Loop dashboard (sinks, drops, retractions) — `feedback-loop + gui-pro` |
| `ai_breeder` | PromptBreeder V97 auditor CLI (list-runs, show-run, ledger-verify, export, compare) — `prompt-breeder` |
| `ai_breeder_gui` | PromptBreeder V97 dashboard (population, lineage, ledger, fitness timeline) — `prompt-breeder + gui-pro` |
| `ai_mcp_server` | MCP server over stdio (JSON-RPC 2.0) — point Claude Desktop or any MCP client at it — `tools` |

## Features

### Core Features
- **Multi-provider support**: 20 LLM providers — Ollama, LM Studio, OpenAI, Anthropic, Google Gemini, Azure OpenAI, AWS Bedrock, Mistral, DeepSeek, Groq, Together AI, Fireworks, Perplexity, OpenRouter, HuggingFace, LocalAI, Kobold.cpp, text-generation-webui, llama.cpp (incl. PrismML fork for 1-bit Bonsai), **vLLM (GPU-optimised: PagedAttention + continuous batching, 2-10x throughput under concurrent load)**, and any OpenAI-compatible API
- **Provider failover**: Automatic fallback with configurable retry and API key rotation
- **Streaming responses**: Real-time SSE and WebSocket (RFC 6455) streaming with cancellation support
- **Resumable streaming**: Checkpoint/replay for long-running generations with `Last-Event-ID`
- **Session management**: Save/load sessions (JSON, binary, JSONL journal, AES-256-GCM encrypted)
- **Context management**: Auto-truncation, compaction, summarization, context size cache
- **Adaptive thinking**: Automatic reasoning depth adjustment (5 levels: Trivial to Expert)

### RAG & Knowledge (`rag` feature)
- **5-tier RAG**: Self-RAG, CRAG, Graph RAG, RAPTOR, auto-selection, 28 configurable features
- **FreshContext mode**: Alternative context composition — maximizes token budget for knowledge retrieval (~54% more tokens)
- **MCP knowledge tools**: 4 MCP tools for knowledge access (search_knowledge, query_graph, list_sources, get_entity)
- **7 vector DB backends**: InMemory, Qdrant, LanceDB, Pinecone, Chroma, Milvus, pgvector
- **Document parsing**: PDF, EPUB, DOCX, ODT, HTML, TXT, CSV, EML, PPTX, XLSX
- **Knowledge graphs**: Entity/relation extraction, multi-layer graphs, graph traversal
- **Encrypted packages**: AES-256-GCM knowledge packages (.kpkg)
- **Hybrid search**: BM25 + semantic similarity, query expansion, reranking (MMR, RRF, cascade)

### OpenAI-Compatible API Server
- **Drop-in replacement**: Serve `/v1/chat/completions` and `/v1/models` — works with Open WebUI, LangChain, LiteLLM, Cursor, etc.
- **Enrichment pipeline**: 52 configurable fields across 7 sub-configs (guardrails, RAG, context, compaction, model selection, cost, thinking)
- **Selective guards**: Toggle individual input/output guardrails (attack, PII, toxicity, rate limit, patterns)
- **Budget manager**: Daily/monthly/per-request cost limits with automatic HTTP 429

### Multi-Agent & Autonomous
- **5-role orchestration**: Coordinator, Researcher, Analyst, Writer, Reviewer
- **Autonomous agent**: 5 autonomy levels, policy-based sandbox, cron scheduler
- **Browser automation**: Chrome DevTools Protocol (CDP) via WebSocket
- **Butler Advisor**: 37 optimization recommendations across 6 categories
- **FreshContext Advisor API**: Library-level diagnostic reporting (effectiveness, warnings) — usable from code and GUI
- **Memory integration**: Optional MemoryManager with auto-injection in FreshContext mode
- **Distributed agents**: an in-process ledger of nodes, tasks, heartbeats and map-reduce jobs. It sends nothing between nodes and runs no agent: the caller moves tasks and results

### Advanced Model Routing (`full` feature)
- **Bandit algorithms**: Thompson Sampling, UCB1, epsilon-greedy
- **NFA/DFA routing**: Automaton-based rule matching with Hopcroft minimization
- **Composite rewards**: Configurable quality + latency + cost scoring
- **Per-query preferences**: Arm exclusion/boosting, weight overrides
- **10 MCP tools**: Runtime routing management

### Security & Safety
- **RBAC**: MFA, CIDR ranges, time windows, usage limits
- **Guardrail pipeline**: Constitutional AI, bias detection, toxicity (9 categories), injection detection (6 types)
- **PII detection**: 4 redaction strategies with configurable per-type toggles
- **Content encryption**: AES-256-GCM for sessions and knowledge
- **Output guardrails**: PII redaction and toxicity filtering on responses

### Streaming & Protocols
- **SSE streaming**: With gzip compression and aggregation
- **WebSocket**: RFC 6455 with handshake from scratch
- **MCP protocol**: 2025-03-26 spec with 49+ tools (40 core + 6 research + 3 verification), annotations, pagination, knowledge tools
- **A2A protocol**: Agent-to-agent communication

### Distributed Computing (`distributed`, `distributed-network` features)
- **CRDTs**: GCounter, PNCounter, LWWRegister, ORSet, LWWMap
- **DHT**: Kademlia with consistent hashing
- **QUIC/TLS 1.3**: Mutual TLS transport with node security
- **P2P**: STUN/UPnP/NAT-PMP, ICE, knowledge broadcast, consensus

### Analytics & Observability
- **OpenTelemetry**: GenAI semantic conventions for traces, spans, metrics
- **Prometheus metrics**: Request counts, latency, status codes
- **Eval suite**: Benchmark runner with 10+ suites (LiveCodeBench, AiderPolyglot, APPS, etc.)
- **LLM-as-judge**: Multi-criteria evaluation
- **A/B testing**: Experiment framework with Welch's t-test significance

### Anti-Hallucination & Verification
- **Anti-hallucination checks**: 7 strategies for claims without support (Omit, Mark, Warn, Footnote, VerifyThenMark, VerifyThenOmit, Ask)
- **Calibrated abstention**: Refuses to answer when confidence < threshold instead of guessing
- **Faithfulness scoring**: NLI-based (word overlap + LLM) to verify claims against source context
- **Grounded generation**: Anchor every sentence to source chunks, mark ungrounded claims
- **Chain-of-Verification (CoVe)**: Decompose claims, verify each with RAG/web search, correct response
- **Auto-temperature**: Detect factual vs creative queries, force low temperature for facts
- **Quality gates**: Configurable metric thresholds (faithfulness, confidence, grounding ratio) with fail/warn/log actions

### Academic Research (`research` feature)
- **Academic search**: arXiv, Semantic Scholar, PubMed APIs with rate limiting and API key management
- **BibTeX**: Full parser (braces, LaTeX accents, author splitting) and generator with 9 entry types
- **Literature review pipeline**: Automated search, filter, synthesis in 4 styles (narrative, systematic, annotated, comparative)
- **Paper metadata extraction**: Title, authors, abstract, sections, DOI, references from plain text
- **Research agent roles**: ResearchAssistant, PeerReviewer, WritingCoach with specialized system prompts
- **MCP research tools**: 6 tools (search_papers, get_paper_metadata, import/export_bibtex, literature_review, extract_paper_metadata)

### Prompt composition (`prompt-fragments` feature)
- **Composable conditional prompts**: builder + catalog for system-prompt assembly from small, keyed fragments, each gated on runtime context (platform, tools, mode, region, …)
- **Curated presets**: `Minimal`, `ToolUseChatbot`, `RagAssistant`, `AgenticLoop`, `ResearchAgent`, `CodeDeveloper`
- **Built-in catalog**: shell notes, tool-use guidance, plan/execute mode, RAG citation reminder, GDPR-EU notice, TDD workflow, git commit conventions, Rust idioms, academic citation style
- **Override-by-key**: any caller fragment replaces a preset fragment with the same key — no forking needed
- **Introspection**: `build_with_trace` returns which fragments fired, in output order — ideal for debugging and OpenTelemetry spans
- See [`docs/PROMPT_FRAGMENTS.md`](docs/PROMPT_FRAGMENTS.md) for the complete guide

### Local-Model Bootstrap (V102)
- **GGUF auto-downloader** (`auto-download` feature): HuggingFace → local cache with resume, SHA256 verification, HF bearer token, progress callback, atomic rename. Works with llama.cpp, LM Studio, Kobold.cpp, LocalAI, text-gen-webui.
- **Ollama zero-copy registration**: `register_with_ollama_hardlink` pre-seeds Ollama's blob store with a hard link so the GGUF bytes exist once on disk instead of being duplicated.
- **`LlamaCppCapability` probe**: hits `llama-server`'s `/props` to detect PrismML fork / `Q1_0` / ternary support before loading a 1-bit Bonsai.
- **Curated-model picker widget** (`egui-widgets`): renders the V101 catalog with a `Requires:` banner for PrismML-fork-gated entries.

### vLLM + Runtime Recommender (V103)
- **`AiProvider::VLLM`**: first-class GPU-optimised runtime (PagedAttention + continuous batching). 2-10x aggregate throughput vs. Ollama/llama.cpp under concurrent load.
- **`probe_vllm`** + **`HfModelInfo`**: introspect the running vLLM server and HuggingFace repo metadata (gated / private / on-disk size / pipeline tag) before launch.
- **`vllm_launch_command` / `vllm_docker_command`**: generate ready-to-paste native and Docker commands from a `VLlmLaunchConfig` (tensor-parallel, AWQ/GPTQ/FP8, LoRA hot-swap, `--ipc=host`). Never executes.
- **8 curated vLLM models**: Qwen2.5-7B/32B-AWQ, Llama-3.1-8B/70B (gated), DeepSeek-R1-Distill, Qwen2.5-Coder, FP8 Llama-3-8B, bge-m3.
- **Butler `recommend_runtime(report, workload) -> RuntimeRecommendation`**: rule-based, deterministic, never hits the network. Takes a `WorkloadHint` (`InteractiveChat`, `CodeAssist`, `MultiAgent { concurrent_agents }`, `AgenticCoding`, `ResearchPipeline`, `EvalBatch { prompt_count }`, `AutonomousScheduler`, `Auto`) and returns preferred runtime + fallback + reason + speedup estimate + caveats + install hint.
- **`ai_setup recommend --workload <kind>`**: CLI surface for the recommender. Also `ai_setup install vllm` / `install llamacpp` now emit per-OS install instructions (Linux pip, Windows WSL/Docker, macOS experimental).
- **Advisor SC5**: fires a High-priority "switch to vLLM" recommendation when GPU is present, multi-agent / autonomous features are active, but vLLM is not running.
- See [`docs/RUNTIMES_INSTALL.md`](docs/RUNTIMES_INSTALL.md) and [`docs/RUNTIMES_COMPARISON.md`](docs/RUNTIMES_COMPARISON.md) for the full guide.

### More Features
- **Voice agent**: STT/TTS with cloud and local providers
- **Media generation**: image generation through DALL-E, Stable Diffusion and Replicate; provider traits for image editing and video, whose calls are not written yet
- **Event workflows**: DAG-based event-driven workflows with conditions
- **Prompt signatures**: DSPy-style optimizable prompt templates
- **Constrained decoding**: Grammar-guided generation (JSON, regex, CFG)
- **HITL**: Human-in-the-loop approval gates
- **Distillation**: Teacher-student model training data collection
- **WASM support**: web-sys, js-sys, wasm-bindgen
- **egui widgets**: Pre-built chat UI components

### Code Quality
- **Zero `.unwrap()` in production**: Proper error handling across all files
- **9,400 tests** under the feature set CI runs. `--features full` on its own builds 7,575 of
  them and the eight-feature minimum 5,412, which is why a single number needs the command
  next to it. `clippy --all-targets -- -D warnings` clean across two feature sets
- **583 source files**, 597K lines. This line used to claim the whole tree was complete, with
  nothing half-finished in it, and that was false — capability built and never connected is the
  recurring defect class here. The honest version is that it gets hunted in documented sweeps
  and then gated: `docs/CAPABILITIES.md` marks what is `hecho` / `parcial` / `no`, and
  `CHANGELOG.md` records each sweep and what it found
- **99 feature flags**: granular dependency control, with the minimum supported set compiled
  in CI so "it builds with everything on" is not the only thing verified
- **One compilation unit**: a single crate, modular by feature flag rather than by
  workspace member. This bullet used to repeat the line count too, with the figure from
  six months earlier, and the gate that checks the badge never read it
- **Security audited**: 300+ attack vectors catalogued and mitigated (exhaustive multi-pass audit)

## Building from Source

```bash
# Clone the repository
git clone https://github.com/OrlandoLuque/ai_assistant.git
cd ai_assistant

# Build with default features
cargo build

# Build with all lightweight features
cargo build --features full

# Build with autonomous agents
cargo build --features "full,autonomous,scheduler,butler,browser"

# Build with everything (including heavy deps)
cargo build --features "full,autonomous,scheduler,butler,browser,distributed-agents,containers,audio"

# Run tests -- this is the set CI runs (FEATURES_STD in .github/workflows/ci.yml).
# A narrower set compiles fewer tests, so it reports a different number: `--features
# full` alone builds 7,575 of the 9,400, and the eight-feature minimum 5,412.
cargo test --features "full,autonomous,scheduler,butler,browser,distributed-agents,containers,audio,workflows,prompt-signatures,a2a,voice-agent,media-generation,distillation,constrained-decoding,hitl,webrtc,devtools,eval-suite,chaos-testing,local-inference,ffi,tabular,test-utils" --lib
```

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
# From git:
ai_assistant = { git = "https://github.com/OrlandoLuque/ai_assistant", features = ["full"] }

# With autonomous agents:
ai_assistant = { git = "https://github.com/OrlandoLuque/ai_assistant", features = ["full", "autonomous", "scheduler", "butler", "browser"] }
```

A basic, providers-only package, `ai_assistant_core`, is published separately on crates.io.
It is a different crate with its own documentation; nothing on this page describes it.

### Feature Flags

| Flag | Description | In `full`? |
|------|-------------|:----------:|
| `core` | Basic LLM integration, providers, config | Yes |
| `rag` | 5-tier RAG, SQLite, vector DBs | Yes |
| `tools` | Unified tool system, MCP protocol | Yes |
| `security` | RBAC, guardrails, PII detection | Yes |
| `analytics` | OpenTelemetry, metrics, eval | Yes |
| `multi-agent` | 5-role orchestration | Yes |
| `advanced-memory` | Entity memory, episodic, plans | Yes |
| `workflows` | DAG-based event workflows | Yes |
| `prompt-signatures` | DSPy-style prompt templates | Yes |
| `a2a` | Agent-to-agent protocol | Yes |
| `async-runtime` | reqwest + tokio async providers | Yes |
| `egui-widgets` | Pre-built chat UI components | Yes |
| `research` | Academic search APIs, BibTeX, literature review | Yes |
| `autonomous` | Autonomous agent loop | No |
| `scheduler` | Cron scheduler (requires `autonomous`) | No |
| `butler` | Environment auto-detection (requires `autonomous`) | No |
| `browser` | CDP browser automation (requires `autonomous`) | No |
| `prompt-fragments` | Composable conditional prompt builder + curated presets | No |
| `stall-detection` | In-crate user-stall heuristic — 3 signals (RepeatedToolCall, Overheating, Frustrated) + EN/ES/FR/DE lexicons. Implies `autonomous`, `audio`, `analytics` — zero new deps | No |
| `stall-detection-llm` | LLM-assisted second-opinion wrapper over any `StallHeuristic` with a caller-provided verdict callback on a cooldown. Implies `stall-detection` — zero new deps | No |
| `sub-agents` | Ephemeral sub-agent spawning (Fork/Teammate/Explore) with pluggable `SubAgentRunner`. Implies `multi-agent`, `analytics` — zero new deps | No |
| `containers` | Docker execution via bollard | No |
| `audio` | Speech STT/TTS | No |
| `distributed` | CRDTs, DHT, MapReduce | Yes |
| `distributed-network` | QUIC/TLS 1.3 networking | No |
| `p2p` | P2P with STUN/UPnP/ICE | No |
| `hitl` | Human-in-the-loop approval | No |
| `webrtc` | WebRTC for voice | No |
| `devtools` | Agent debugging tools | No |
| `gui-pro` | Full-feature GUI (18 panels, all modules) | No |
| `diagnostic-logging` | Compile-time diagnostic log macros | No |

## Quick Start

### Basic Usage

```rust
use ai_assistant::{AiAssistant, AiResponse};

fn main() {
    // Create assistant with default system prompt
    let mut assistant = AiAssistant::new();

    // Or with custom system prompt
    let mut assistant = AiAssistant::with_system_prompt(
        "You are a helpful coding assistant. Be concise and accurate."
    );

    // Fetch available models from all providers
    assistant.fetch_models();

    // Poll until models are loaded
    while assistant.is_fetching_models {
        std::thread::sleep(std::time::Duration::from_millis(100));
        assistant.poll_models();
    }

    println!("Found {} models", assistant.available_models.len());

    // Select a model
    if let Some(model) = assistant.available_models.first() {
        assistant.config.selected_model = model.name.clone();
        assistant.config.provider = model.provider.clone();
        println!("Using: {} ({})", model.name, model.provider.display_name());
    }

    // Send a message
    assistant.send_message("What is Rust?".to_string(), "");

    // Poll for streaming response
    loop {
        if let Some(response) = assistant.poll_response() {
            match response {
                AiResponse::Chunk(text) => print!("{}", text),
                AiResponse::Complete(_) => {
                    println!();
                    break;
                }
                AiResponse::Error(e) => {
                    eprintln!("\nError: {}", e);
                    break;
                }
                _ => {}
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
```

### Synchronous Generation

For simpler use cases where you don't need streaming:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();
// ... configure model ...

let response = assistant.generate_sync(
    "Explain ownership in Rust".to_string(),
    ""  // optional knowledge context
)?;

println!("Response: {}", response);
```

### With Knowledge Context

You can inject domain knowledge into the system prompt:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

let knowledge = r#"
# Product Documentation
- ProductX supports REST and GraphQL APIs
- Rate limit: 100 requests/minute
- Authentication: Bearer token required
"#;

assistant.send_message(
    "How do I authenticate with ProductX?".to_string(),
    knowledge
);
```

## egui Widgets

Enable the `egui-widgets` feature for pre-built UI components:

```toml
ai_assistant = { path = "...", features = ["egui-widgets"] }
```

### Available Widgets

```rust
use ai_assistant::widgets::*;
use ai_assistant::AiAssistant;

struct MyApp {
    assistant: AiAssistant,
    selected_model: String,
    knowledge: String,
    input: String,
}

impl MyApp {
    // Call it from your egui update function
    fn chat(&mut self, ui: &mut egui::Ui) {
        let colors = ChatColors::default();

        // Connection status indicator
        connection_status(
            ui,
            self.assistant.is_fetching_models,
            self.assistant.available_models.len(),
        );

        // Model selector dropdown - returns Some(model) when selection changes
        if let Some(model) = model_selector(
            ui,
            &mut self.selected_model,
            &self.assistant.available_models,
        ) {
            self.assistant.config.selected_model = model.name;
            self.assistant.config.provider = model.provider;
        }

        // Context usage progress bar
        let usage = self.assistant.calculate_context_usage(&self.knowledge);
        context_usage_bar(ui, &usage, 120.0);

        // Display chat messages
        egui::ScrollArea::vertical().show(ui, |ui| {
            for msg in self.assistant.get_display_messages() {
                chat_message(ui, msg, &colors, 400.0);
            }

            // Show streaming response while generating
            if self.assistant.is_generating {
                streaming_response(ui, &self.assistant.current_response, &colors, 400.0);
            }
        });

        // Chat input with send button
        let busy = self.assistant.is_generating;
        if let Some(text) = chat_input(ui, &mut self.input, busy, "Ask something...") {
            self.assistant.send_message(text, &self.knowledge);
        }
    }
}
```

### Widget Reference

| Widget | Description |
|--------|-------------|
| `chat_message()` | Render a single chat message bubble (user/assistant/system) |
| `streaming_response()` | Show the current streaming response with spinner |
| `thinking_indicator()` | Simple "Thinking..." indicator |
| `error_message()` | Display an error in a styled box |
| `model_selector()` | Dropdown for model selection |
| `context_usage_bar()` | Progress bar showing context window usage |
| `session_list()` | Sidebar list of saved sessions |
| `chat_input()` | Single-line input with send button |
| `chat_input_multiline()` | Multi-line input with Ctrl+Enter to send |
| `suggestions()` | Horizontal row of suggestion buttons |
| `welcome_screen()` | Centered welcome message with suggestions |
| `connection_status()` | Model count or "Searching..." indicator |
| `rag_controls()` | Checkboxes for enabling/disabling RAG features |
| `rag_status_compact()` | Compact RAG status (chunks, archived messages) |
| `rag_status_panel()` | Detailed RAG status grid |
| `context_full_hint()` | Hint when context is full with RAG enable buttons |
| `NotesManager` | Complete notes management widget (struct) |
| `notes_buttons()` | Legacy: notes control buttons |
| `session_notes_editor()` | Legacy: session notes editor popup |
| `global_notes_editor()` | Legacy: global notes editor popup |
| `knowledge_notes_editor()` | Legacy: knowledge notes editor popup |

## Session Management

Save and restore conversation sessions:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

use std::path::Path;

// Auto-save current session
assistant.save_current_session();

// Create new session (saves current first)
assistant.new_session();

// Save all sessions to file
assistant.save_sessions_to_file(Path::new("ai_sessions.json"))?;

// Load sessions from file
assistant.load_sessions_from_file(Path::new("ai_sessions.json"))?;

// List available sessions
for session in assistant.get_sessions() {
    println!("{}: {} ({} messages)",
        session.id, session.name, session.messages.len());
}

// Load a specific session
assistant.load_session("session_1234567890");

// Delete a session
assistant.delete_session("session_1234567890");
```

## Context Usage Tracking

Monitor how much of the model's context window is being used:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();
let knowledge_context = "ProductX supports REST and GraphQL APIs.";

let usage = assistant.calculate_context_usage(knowledge_context);

println!("Context usage: {:.1}%", usage.usage_percent);
println!("Tokens: {} / {}", usage.total_tokens, usage.max_tokens);
println!("  System: {} tokens", usage.system_tokens);
println!("  Knowledge: {} tokens", usage.knowledge_tokens);
println!("  Conversation: {} tokens", usage.conversation_tokens);

if usage.is_critical {
    println!("Warning: Context almost full, old messages may be summarized");
} else if usage.is_warning {
    println!("Note: Context getting full");
}
```

### Automatic Summarization

When context usage exceeds 70%, old messages are automatically summarized:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();
let knowledge_context = "ProductX supports REST and GraphQL APIs.";

// Check if summarization should happen
assistant.summarize_old_messages(knowledge_context);

// After response completes, start background summarization
assistant.start_background_summarization();

// Poll for summarization completion (in update loop)
assistant.poll_summarization();
```

## Configuration

```rust
use ai_assistant::AiAssistant;

use ai_assistant::{AiConfig, AiProvider};

let mut config = AiConfig::default();

// Generation settings
config.temperature = 0.8;           // 0.0 - 2.0
config.max_history_messages = 30;   // Messages to keep in context

// Provider URLs
config.ollama_url = "http://localhost:11434".to_string();
config.lm_studio_url = "http://localhost:1234".to_string();
config.text_gen_webui_url = "http://localhost:5000".to_string();
config.kobold_url = "http://localhost:5001".to_string();
config.local_ai_url = "http://localhost:8080".to_string();

// Custom OpenAI-compatible endpoint
config.provider = AiProvider::OpenAICompatible {
    base_url: "http://my-server:8000".to_string()
};

let mut assistant = AiAssistant::new();
assistant.load_config(config);
```

## Supported Providers

| Provider | API Type | Default URL | Streaming |
|----------|----------|-------------|-----------|
| Ollama | Native | `http://localhost:11434` | Yes |
| LM Studio | OpenAI-compatible | `http://localhost:1234` | Yes |
| text-generation-webui | OpenAI-compatible | `http://localhost:5000` | Yes |
| Kobold.cpp | Native | `http://localhost:5001` | No* |
| LocalAI | OpenAI-compatible | `http://localhost:8080` | Yes |
| llama.cpp (incl. PrismML fork) | OpenAI-compatible | `http://localhost:8080` | Yes |
| vLLM (GPU-optimised) | OpenAI-compatible | `http://localhost:8000` | Yes |
| OpenAI (cloud) | Native | `https://api.openai.com` | Yes |
| Anthropic (cloud) | Native | `https://api.anthropic.com` | Yes |
| Google Gemini (cloud) | Native | `https://generativelanguage.googleapis.com` | Yes |
| Mistral AI (cloud) | OpenAI-compatible | `https://api.mistral.ai` | Yes |
| HuggingFace (cloud) | Native | `https://api-inference.huggingface.co` | Yes |
| AWS Bedrock (cloud) | SigV4 | Region-based | Yes |
| DeepSeek (cloud) | OpenAI-compatible | `https://api.deepseek.com` | Yes |
| Groq (cloud) | OpenAI-compatible | `https://api.groq.com/openai` | Yes |
| Together AI (cloud) | OpenAI-compatible | `https://api.together.xyz` | Yes |
| Fireworks AI (cloud) | OpenAI-compatible | `https://api.fireworks.ai/inference` | Yes |
| Perplexity (cloud) | OpenAI-compatible | `https://api.perplexity.ai` | Yes |
| OpenRouter (cloud) | OpenAI-compatible | `https://openrouter.ai/api` | Yes |
| Azure OpenAI (cloud) | Native (api-key) | `{endpoint}/openai/deployments/{deployment}` | Yes |
| Custom | OpenAI-compatible | User-defined | Yes |

*Kobold.cpp falls back to non-streaming responses.

Cloud providers require API keys. Set them via `AiConfig.api_key` or environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `AZURE_OPENAI_API_KEY`, etc.).

## Known Model Context Sizes

The library automatically detects context window sizes for popular models:

| Model Family | Context Size |
|--------------|--------------|
| Llama 3.2, 3.1 | 128K tokens |
| Llama 2 | 4K tokens |
| Qwen 2.5 (32B+) | 128K tokens |
| Qwen 2.5 (smaller) | 32K tokens |
| Mistral, Mixtral | 32K tokens |
| Phi-3 | 128K tokens |
| Gemma 2 | 8K tokens |
| DeepSeek | 32K tokens |
| CodeLlama | 16K tokens |
| GPT-4o, GPT-4o-mini | 128K tokens |
| GPT-4 | 8K tokens |
| GPT-4-turbo, o1, o3 | 128K-200K tokens |
| Claude (all models) | 200K tokens |
| Others | 8K tokens (default) |

## User Preferences

The library can extract and remember user preferences:

```rust
use ai_assistant::{AiAssistant, ResponseStyle, UserPreferences};

let mut assistant = AiAssistant::new();

// Manually set preferences
assistant.preferences.response_style = ResponseStyle::Concise;
assistant.preferences.interests.push("rust".to_string());

// Load preferences (the ones your application saved)
assistant.load_preferences(UserPreferences::default());

// Custom preference extraction
assistant.extract_preferences_with(|messages, prefs| {
    for msg in messages {
        if msg.content.contains("be brief") {
            prefs.response_style = ResponseStyle::Concise;
        }
    }
});
```

## RAG (Retrieval-Augmented Generation)

Enable the `rag` feature for SQLite-based knowledge storage and retrieval:

```toml
ai_assistant = { path = "...", features = ["rag"] }
```

### Document Registration (Recommended)

The preferred way to use RAG is to register documents. The crate handles initialization and indexing automatically:

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();

// Set RAG database path (lazy initialization - database created on first use)
assistant.set_rag_path(Path::new("./ai_data.db"));

// Register documents for automatic indexing
// Documents are indexed when first needed (on RAG query or manual process)
let guide = std::fs::read_to_string("docs/guide.md")?;
assistant.register_knowledge_document("User Guide", &guide);

let faq = std::fs::read_to_string("docs/faq.md")?;
assistant.register_knowledge_document("FAQ", &faq);

// Documents are indexed automatically when you use build_rag_context()
// The crate handles change detection - unchanged documents are skipped
let (knowledge_context, conversation_context) = assistant.build_rag_context("How do I configure X?");

// Or manually process pending documents if you want to control timing
let results = assistant.process_pending_documents();
for (source, chunks) in results {
    if chunks > 0 {
        println!("Indexed '{}': {} chunks", source, chunks);
    } else {
        println!("'{}' up-to-date (skipped)", source);
    }
}
```

### Direct Indexing (Alternative)

You can also use explicit initialization and indexing:

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();

// Initialize RAG database explicitly
assistant.init_rag(Path::new("./ai_data.db"))?;

// Index a markdown document (splits into chunks automatically)
let content = std::fs::read_to_string("docs/guide.md")?;
let chunks = assistant.index_knowledge_document("User Guide", &content)?;
println!("Indexed {} chunks", chunks);

// Get knowledge base stats
let (chunk_count, total_tokens) = assistant.get_knowledge_stats()?;
println!("Knowledge base: {} chunks, {} tokens", chunk_count, total_tokens);
```

### Document Management

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

// Get list of registered sources
let sources = assistant.get_registered_sources();

// Check if there are pending documents to index
if assistant.has_pending_documents() {
    println!("Documents pending indexing");
}

// Unregister a document (removes from pending, keeps in database)
assistant.unregister_knowledge_document("Old Guide");

// Delete a document (removes from pending and database)
assistant.delete_knowledge_document("Outdated FAQ")?;

// Check if database is initialized
if assistant.is_rag_initialized() {
    println!("RAG database is open");
}

// Check if RAG is available (path set or initialized)
if assistant.has_rag() {
    println!("RAG is configured");
}
```

### RAG-Enhanced Queries

Build context from relevant knowledge chunks:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

// Enable knowledge RAG
assistant.set_knowledge_rag_enabled(true);

// Build context based on user's query
// This automatically processes any pending documents first
let (knowledge_context, conversation_context) = assistant.build_rag_context("How do I configure X?");

// Use in message
assistant.send_message("How do I configure X?".to_string(), &knowledge_context);
```

### Conversation RAG

Store and retrieve conversation history for "infinite" context:

```rust
use ai_assistant::{AiAssistant, ChatMessage};

let mut assistant = AiAssistant::new();

// Enable conversation RAG
assistant.set_conversation_rag_enabled(true);

// Store messages in RAG database
let msg = ChatMessage::user("Hello!");
assistant.store_message_in_rag(&msg, true)?;  // true = in current context

// Archive old messages (moves them out of active context but keeps searchable)
assistant.archive_messages_to_rag(4)?;  // Archive oldest 4 messages

// Get stats
let (total, archived, archived_tokens) = assistant.get_conversation_rag_stats()?;
println!("{} total messages, {} archived ({} tokens)", total, archived, archived_tokens);
```

### Encrypted Knowledge Packages (KPKG)

Knowledge packages allow distributing encrypted knowledge bases. Packages are AES-256-GCM encrypted ZIP archives that are decrypted entirely in memory.

```rust
let mut assistant = ai_assistant::AiAssistant::new();
assistant.init_rag(std::path::Path::new("./ai_data.db"))?;

use ai_assistant::{
    KpkgBuilder, KpkgReader, AppKeyProvider,
    RagDbKpkgExt,  // trait for RAG integration
};

// Create a professional knowledge package
let encrypted = KpkgBuilder::<AppKeyProvider>::with_app_key()
    .name("Star Citizen Guide")
    .description("Comprehensive guide for Star Citizen")
    .version("1.0.0")
    // AI Configuration
    .system_prompt("You are an expert Star Citizen guide. Be helpful and accurate.")
    .persona("Veteran pilot with extensive experience")
    // Few-shot examples
    .add_example(
        "What ship should I buy for cargo?",
        "For cargo hauling, the Hull series offers the best capacity-to-price ratio..."
    )
    .add_example_with_category(
        "How do I quantum travel?",
        "Press B to spool your quantum drive, then hold B to initiate travel.",
        "controls"
    )
    // Package metadata
    .author("Your Name")
    .language("en")
    .license("CC-BY-4.0")
    .add_tag("gaming")
    .add_tag("guide")
    .url("https://example.com/guide")
    // RAG configuration
    .chunk_size(512)
    .top_k(5)
    .min_relevance(0.3)
    .priority_boost(10)
    // Add documents
    .add_document("ships/aurora.md", "# Aurora\n\nThe Aurora is a starter ship...", Some(5))
    .add_document("mechanics/quantum.md", "# Quantum Travel\n\n...", Some(8))
    // Add timestamps
    .with_current_timestamps()
    .build()?;

// Save the package
std::fs::write("guide.kpkg", &encrypted)?;

// Read a package
let data = std::fs::read("guide.kpkg")?;
let reader = KpkgReader::<AppKeyProvider>::with_app_key();

// Read just the manifest (for inspection)
let manifest = reader.read_manifest_only(&data)?;
println!("Package: {}", manifest.name);
if let Some(ref sys) = manifest.system_prompt {
    println!("System prompt: {}", sys);
}

// Read documents with manifest
let (docs, manifest) = reader.read_with_manifest(&data)?;
println!("Documents: {}", docs.len());
for example in &manifest.examples {
    println!("Example: {} -> {}", example.input, example.output);
}

// Index into RAG with extended result
let rag_db = assistant.rag_db().ok_or("RAG is not open")?;
let result = rag_db.index_kpkg_ext(&data)?;

println!("Indexed {} docs, {} chunks", result.documents_indexed(), result.chunks_created());

// Use manifest data
if let Some(prompt) = result.build_effective_system_prompt() {
    assistant.set_system_prompt(&prompt);
}

// Format examples for few-shot learning
let examples_text = result.format_examples_for_prompt();
```

#### KPKG CLI Tool

The `kpkg_tool` binary provides command-line operations:

```bash
# Create a package with professional options
kpkg_tool create -i ./knowledge -o guide.kpkg \
    -n "My Guide" \
    -d "A helpful guide" \
    -a "Author Name" \
    -l "en" \
    --license "MIT" \
    --system-prompt "You are a helpful assistant." \
    --persona "Expert in the field" \
    --examples examples.json \
    -t "guide" -t "documentation" \
    --chunk-size 512 \
    --top-k 5

# Inspect package manifest
kpkg_tool inspect guide.kpkg
kpkg_tool inspect guide.kpkg --json

# List documents
kpkg_tool list guide.kpkg

# Extract contents
kpkg_tool extract -i guide.kpkg -o ./extracted
```

#### Example File Format (examples.json)

```json
[
    {
        "input": "What is Rust?",
        "output": "Rust is a systems programming language focused on safety."
    },
    {
        "input": "How do I compile?",
        "output": "Use `cargo build` for debug or `cargo build --release` for optimized builds.",
        "category": "compilation"
    }
]
```

## Multi-User Support

The RAG system supports multiple users with isolated data:

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();
assistant.init_rag(Path::new("./ai_data.db"))?;

// Use default user (for single-user apps)
// the user id starts as DEFAULT_USER_ID ("default"); read it with assistant.get_user_id()

// Or set a specific user
assistant.set_user_id("user_123");

// Ensure user exists in database (creates if needed)
let global_notes = assistant.ensure_user()?;

// All RAG operations now use this user_id:
// - Knowledge notes
// - Session notes
// - Global notes
// - Conversation history
```

### User Data Isolation

Each user has isolated:
- **Global notes**: Persistent notes across all sessions
- **Session notes**: Notes specific to each chat session
- **Knowledge notes**: Notes about specific knowledge documents
- **Conversation history**: Messages stored per user

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

// Global notes (stored in database, per user)
let notes = assistant.get_rag_global_notes();
assistant.set_rag_global_notes("I prefer concise answers")?;

// Session notes (per user, per session)
let session_notes = assistant.get_rag_session_notes();
assistant.set_rag_session_notes("Discussing ship upgrades")?;

// Knowledge notes (per user, per document)
let guide_notes = assistant.get_knowledge_notes("CCU Guide");
assistant.set_knowledge_notes("CCU Guide", "Focus on Warbond CCUs")?;
```

### Notes with Messages

Include notes in the system prompt:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();
let knowledge_context = "ProductX supports REST and GraphQL APIs.";

// Get session-specific notes
let session_notes = assistant.get_rag_session_notes();

// Get global notes
let global_notes = assistant.get_rag_global_notes();

// Get notes for all knowledge sources
let knowledge_notes = assistant.build_knowledge_notes_context();

// Send message with all notes included
assistant.send_message_with_notes(
    "What ship should I get?".to_string(),
    knowledge_context,
    &session_notes,
    &knowledge_notes,
);
```

## Notes Manager Widget

The `egui-widgets` feature includes a complete notes management widget:

```rust
use ai_assistant::widgets::NotesManager;
use ai_assistant::AiAssistant;

struct MyApp {
    assistant: AiAssistant,
    notes_manager: NotesManager,
}

impl MyApp {
    fn update(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        // Get current notes values
        let session_notes = self.assistant.get_rag_session_notes();
        let global_notes = self.assistant.get_rag_global_notes();

        // Render notes buttons
        let (open_session, open_global, open_knowledge) =
            self.notes_manager.render_buttons(ui, &session_notes, &global_notes);

        // Open editors when buttons clicked
        if open_session {
            self.notes_manager.open_session_notes(&session_notes);
        }
        if open_global {
            self.notes_manager.open_global_notes(&global_notes);
        }
        if open_knowledge {
            self.notes_manager.open_knowledge_notes("", "");
        }

        // Render active editor and handle saves
        let sources = self.assistant.get_knowledge_sources();
        let response = self.notes_manager.render_editor(
            ctx,
            &sources,
            |source| self.assistant.get_knowledge_notes(source).unwrap_or_default(),
        );

        // Apply saved notes
        if let Some(notes) = response.session_saved {
            let _ = self.assistant.set_rag_session_notes(&notes);
        }
        if let Some(notes) = response.global_saved {
            let _ = self.assistant.set_rag_global_notes(&notes);
        }
        if let Some((source, notes)) = response.knowledge_saved {
            let _ = self.assistant.set_knowledge_notes(&source, &notes);
        }
    }
}
```

### Notes Widget Configuration

```rust
use ai_assistant::widgets::{NotesManager, NotesManagerConfig};

let config = NotesManagerConfig::default()
    .with_session_enabled(true)
    .with_global_enabled(true)
    .with_knowledge_enabled(true)
    .with_session_label("Session Notes")
    .with_global_label("Global Notes")
    .with_knowledge_label("Guide Notes")
    .with_session_tooltip("Notes for this conversation")
    .with_global_tooltip("Notes for all conversations")
    .with_knowledge_tooltip("Notes for knowledge guides")
    .with_session_title("Edit Session Notes")
    .with_global_title("Edit Global Notes")
    .with_knowledge_title("Edit Knowledge Notes");

let notes_manager = NotesManager::with_config(config);
```

## API Reference

### Core Types

- `AiAssistant` - Main assistant state and logic
- `AiConfig` - Configuration for providers and generation
- `AiProvider` - Enum of supported providers
- `ChatMessage` - A single conversation message
- `AiResponse` - Response variants (Chunk, Complete, Error, ModelsLoaded)
- `ModelInfo` - Information about an available model
- `ChatSession` - A saved conversation session
- `UserPreferences` - Learned user preferences
- `ContextUsage` - Context window usage statistics

### RAG Types (with `rag` feature)

- `RagDb` - SQLite database for knowledge and conversation storage
- `RagConfig` - Configuration for RAG retrieval
- `KnowledgeChunk` - A chunk of indexed knowledge
- `StoredMessage` - A conversation message in the database
- `User` - User information with global notes
- `DEFAULT_USER_ID` - Constant for single-user applications ("default")

### Event Types
- `AiEvent` - Event variants (MessageSent, ResponseComplete, ProviderFailed, etc.)
- `EventBus` - Event dispatcher with handler registration
- `EventHandler` - Trait for event processing
- `CollectingHandler` - Handler that collects events into a vector

### Server Types
- `ServerConfig` - Server configuration (host, port, body size, timeout)
- `AiServer` - HTTP server wrapping an AiAssistant
- `ServerHandle` - Handle to a running background server

### Async Types (with `async-runtime` feature)
- `AsyncHttpClient` - Trait for async HTTP operations
- `ReqwestClient` - Async client implementation using reqwest

### Cloud Provider Types
- `AiProvider::OpenAI` - OpenAI cloud provider variant
- `AiProvider::Anthropic` - Anthropic cloud provider variant

### Queue Types
- `RequestQueue` - Thread-safe priority queue
- `QueuedRequest` - A queued request with priority
- `RequestPriority` - Low, Normal, High

### Unified Tool Types (with `tools` feature)
- `ToolDef` - Tool definition with parameter schemas
- `ToolBuilder` - Fluent builder for tool definitions
- `ToolRegistry` - Registry for tool execution and validation
- `ToolCall` - Parsed tool invocation with typed accessors
- `ToolOutput` / `ToolError` - Tool execution results

### Widget Types (with `egui-widgets` feature)

- `NotesManager` - Complete notes management widget
- `NotesManagerConfig` - Configuration for NotesManager
- `NotesManagerResponse` - Response from notes widget (saved notes)
- `NotesEditorType` - Enum of notes editor types (Session, Global, Knowledge)
- `RagWidgetConfig` - Configuration for RAG control widgets
- `RagStatus` - RAG status information for display
- `ChatColors` - Color scheme for chat UI

### Key Methods

```text
impl AiAssistant {
    // Creation
    fn new() -> Self;
    fn with_system_prompt(prompt: &str) -> Self;

    // Model discovery
    fn fetch_models(&mut self);
    fn poll_models(&mut self) -> bool;

    // Generation
    fn send_message(&mut self, msg: String, knowledge: &str);
    fn send_message_with_notes(&mut self, msg: String, knowledge: &str, session_notes: &str, knowledge_notes: &str);
    fn poll_response(&mut self) -> Option<AiResponse>;
    fn generate_sync(&mut self, msg: String, knowledge: &str) -> AiResult<String>;

    // Session management
    fn new_session(&mut self);
    fn save_current_session(&mut self);
    fn load_session(&mut self, id: &str);
    fn delete_session(&mut self, id: &str);
    fn save_sessions_to_file(&self, path: &Path) -> AiResult<()>;
    fn load_sessions_from_file(&mut self, path: &Path) -> AiResult<()>;

    // Context management
    fn calculate_context_usage(&self, knowledge: &str) -> ContextUsage;
    fn summarize_old_messages(&mut self, knowledge: &str);
    fn start_background_summarization(&mut self);
    fn poll_summarization(&mut self);

    // Utilities
    fn clear_conversation(&mut self);
    fn get_display_messages(&self) -> &[ChatMessage];
    fn message_count(&self) -> usize;

    // RAG (with `rag` feature)
    fn set_rag_path(&mut self, db_path: &Path);  // Lazy initialization
    fn init_rag(&mut self, db_path: &Path) -> AiResult<()>;  // Explicit init
    fn has_rag(&self) -> bool;
    fn is_rag_initialized(&self) -> bool;
    fn set_user_id(&mut self, user_id: &str);
    fn get_user_id(&self) -> &str;
    fn ensure_user(&mut self) -> AiResult<String>;

    // Document registration (recommended approach)
    fn register_knowledge_document(&mut self, source: &str, content: &str);
    fn unregister_knowledge_document(&mut self, source: &str) -> AiResult<()>;
    fn delete_knowledge_document(&mut self, source: &str) -> AiResult<()>;
    fn get_registered_sources(&self) -> &[String];
    fn has_pending_documents(&self) -> bool;
    fn process_pending_documents(&mut self) -> Vec<(String, usize)>;

    // Direct indexing (alternative)
    fn index_knowledge_document(&mut self, source: &str, content: &str) -> AiResult<usize>;
    fn clear_knowledge(&mut self) -> AiResult<()>;
    fn get_knowledge_stats(&mut self) -> AiResult<(usize, usize)>;
    fn build_rag_context(&mut self, query: &str) -> (String, String);
    fn store_message_in_rag(&mut self, msg: &ChatMessage, in_context: bool) -> AiResult<()>;
    fn archive_messages_to_rag(&mut self, count: usize) -> AiResult<()>;
    fn get_conversation_rag_stats(&mut self) -> AiResult<(usize, usize, usize)>;
    fn set_knowledge_rag_enabled(&mut self, enabled: bool) -> bool;
    fn set_conversation_rag_enabled(&mut self, enabled: bool) -> bool;

    // Notes (with `rag` feature)
    fn get_rag_global_notes(&mut self) -> String;
    fn set_rag_global_notes(&mut self, notes: &str) -> AiResult<()>;
    fn get_rag_session_notes(&mut self) -> String;
    fn set_rag_session_notes(&mut self, notes: &str) -> AiResult<()>;
    fn get_knowledge_notes(&mut self, source: &str) -> Option<String>;
    fn set_knowledge_notes(&mut self, source: &str, notes: &str) -> AiResult<()>;
    fn get_knowledge_sources(&mut self) -> Vec<String>;
    fn build_knowledge_notes_context(&mut self) -> String;
}
```

## New Modules (v0.1+)

### Entity Extraction

Extract named entities and facts from text:

```rust
use ai_assistant::{EntityExtractor, EntityExtractorConfig, EntityType};

let extractor = EntityExtractor::new(EntityExtractorConfig::default());
let entities = extractor.extract("Contact user@example.com or visit https://example.com for v2.0 release");

for entity in entities {
    println!("{:?}: {} (confidence: {:.2})", entity.entity_type, entity.text, entity.confidence);
}
// Output:
// Email: user@example.com (confidence: 0.95)
// Url: https://example.com (confidence: 0.95)
// Version: v2.0 (confidence: 0.90)
```

Supported entity types: `Email`, `Url`, `Phone`, `Version`, `ProgrammingLanguage`, `Money`, `Percentage`, `Date`, `Time`, `Organization`, `Person`, `Location`, `Custom`.

### Fact Tracking

Extract and reinforce facts from conversations:

```rust
use ai_assistant::{FactExtractor, FactExtractorConfig, FactStore};

let extractor = FactExtractor::new(FactExtractorConfig::default());
let facts = extractor.extract_facts(
    "I prefer Rust over Python. My goal is to learn systems programming.",
    "chat", // where it was said
);

let mut store = FactStore::new();
for fact in facts {
    store.add_fact(fact);  // Deduplicates and reinforces existing facts automatically
}

println!("Stored {} facts", store.len());
```

### Quality Analysis

Evaluate response quality:

```rust
use ai_assistant::{QualityAnalyzer, QualityConfig};

let analyzer = QualityAnalyzer::new(QualityConfig::default());
let score = analyzer.analyze(
    "What is Rust?",
    "Rust is a systems programming language focused on safety, speed, and concurrency.",
    None,
);

println!("Overall: {:.0}%", score.overall * 100.0);
println!("Relevance: {:.0}%", score.relevance * 100.0);
println!("Coherence: {:.0}%", score.coherence * 100.0);
println!("Fluency: {:.0}%", score.fluency * 100.0);
println!("Issues: {:?}", score.issues);
```

### Language Detection

Detect language from text:

```rust
use ai_assistant::LanguageDetector;

let detector = LanguageDetector::new();

let result = detector.detect("Bonjour, comment allez-vous?");
println!("{} ({:.0}% confidence)", result.name, result.confidence * 100.0);
// Output: French (85% confidence)

let result = detector.detect("Hola, cómo estás?");
println!("{}", result.name);  // Spanish
```

Supported languages: English, Spanish, French, German, Italian, Portuguese, Russian, Chinese, Japanese, Korean.

### Export/Import

Export conversations to multiple formats:

```rust
use ai_assistant::{
    ConversationExporter, ExportFormat, ExportOptions, ExportedConversation, ExportedMessage,
};

// Your conversation, in the shape the exporter reads
let messages: Vec<ExportedMessage> = serde_json::from_str(
    r#"[{"role": "user", "content": "Write to me at ana@example.com"}]"#,
)?;
let conversation = ExportedConversation {
    id: "c-1".to_string(),
    title: "First contact".to_string(),
    messages,
    created_at: chrono::Utc::now(),
    updated_at: chrono::Utc::now(),
    metadata: Default::default(),
};

let options = ExportOptions::default()
    .with_format(ExportFormat::Markdown)
    .with_include_metadata(true)
    .with_redact_sensitive(true); // e-mail addresses and long key-like words

let markdown = ConversationExporter::new(options).export(&conversation)?;
assert!(!markdown.contains("ana@example.com"));

// Also: ExportFormat::Json, Csv, Html...
let options = ExportOptions::default().with_format(ExportFormat::Json);
let json = ConversationExporter::new(options).export(&conversation)?;
```

### Benchmarking

Run performance benchmarks:

```rust
use ai_assistant::{compare_results, run_all_benchmarks, BenchmarkConfig};

let config = BenchmarkConfig::default()
    .with_warmup_iterations(5)
    .with_iterations(100);

let baseline = run_all_benchmarks(config.clone());

println!("{}", baseline.summary());
for result in &baseline.results {
    println!(
        "{}: mean={:.2}ms, p95={:.2}ms, p99={:.2}ms",
        result.name, result.stats.mean_ms, result.stats.p95_ms, result.stats.p99_ms
    );
}

// Compare the same benchmark in two runs: positive is faster
let current = run_all_benchmarks(config);
for (before, now) in baseline.results.iter().zip(&current.results) {
    let comparison = compare_results(before, now);
    println!("{}: {:+.1}%", before.name, comparison.mean_speedup_percent);
}
```

Built-in benchmarks: token estimation, entity extraction, quality analysis, language detection, sentiment analysis, topic detection.

#### Dataset benchmarks (hallucination & faithfulness)

Under `feature = "eval"`, `ai_assistant::eval_benchmarks` exposes five
community benchmarks — **TruthfulQA**, **HaluEval-QA**, **FActScore**,
**RAGAS (WikiEval)**, and **FEVER** (opt-in, CC-BY-SA 3.0) — behind a
uniform `BenchmarkLoader` trait with on-disk cache, runner, post-hoc
threshold calibration, and text/JSON reports.

```bash
ai_cli benchmark list
ai_cli benchmark info truthfulqa
ai_cli benchmark download truthfulqa
ai_cli benchmark run truthfulqa --provider ollama --model mistral:7b-instruct --limit 50
ai_cli benchmark calibrate halueval_qa --objective f1 --json
```

HTTP surface: `GET /benchmarks` and `GET /benchmarks/<name>`.
MCP tools: `list_benchmarks`, `get_benchmark` (read-only, idempotent) —
register with `mcp_protocol::register_benchmark_tools(&mut server)`.
See `docs/GUIDE_ANTI_HALLUCINATION.md` and `docs/IMPROVEMENTS_V90.md`.

### Provider Plugins

Auto-discover and use LLM providers:

```rust
use ai_assistant::{discover_providers, DiscoveryConfig, create_registry_with_discovery};

// Discover available providers on the network
let config = DiscoveryConfig::default();
let providers = discover_providers(&config);

for provider in &providers {
    println!("Found: {}", provider.name());
    if provider.is_available() {
        let models = provider.list_models()?;
        println!("  Models: {:?}", models.iter().map(|m| &m.name).collect::<Vec<_>>());
    }
}

// Or create a registry with auto-discovery
let registry = create_registry_with_discovery(&config);
```

### Retry with Circuit Breaker

Automatic retry with exponential backoff:

```rust
use ai_assistant::{CircuitBreaker, ResilientExecutor, RetryConfig};
use std::time::Duration;

fn api_call() -> Result<String, std::io::Error> {
    Ok("answer".to_string()) // your request
}

// Circuit breaker for cascading failure protection
let breaker = CircuitBreaker::new(5, Duration::from_secs(30));

// Resilient executor: retry + circuit breaker combined
let mut executor = ResilientExecutor::new(
    RetryConfig::default(),
    5,                           // failure threshold
    Duration::from_secs(30),     // recovery timeout
);

let result = executor.execute(|| api_call())?;
```

### Model Profiles

Pre-defined generation settings for different use cases:

```rust
use ai_assistant::{ProfileManager, ProfileApplicator};

let manager = ProfileManager::new();

// Available profiles: balanced, creative, precise, coding, conversational, concise, detailed
let profile = manager.get_profile("coding").ok_or("no such profile")?;
println!("Temperature: {}", profile.temperature);

// Generate provider-specific parameters from a profile
let params = ProfileApplicator::to_openai_params(profile);
println!("OpenAI params: {}", params);
```

### Prompt Templates

Reusable prompt templates with variable substitution:

```rust
use ai_assistant::TemplateManager;
use std::collections::HashMap;

let manager = TemplateManager::with_builtins();
println!("{:?}", manager.list());

let values = HashMap::from([
    ("code".to_string(), "fn main() { ... }".to_string()),
    ("language".to_string(), "Rust".to_string()),
]);
let prompt = manager.render("code_review", &values)?;
```

### Streaming Metrics

Track real-time generation metrics:

```rust
use ai_assistant::StreamingMetrics;

let mut metrics = StreamingMetrics::new();
metrics.start();

// Record tokens as they arrive
metrics.record_token("Hello");

let snapshot = metrics.snapshot();
println!("Tokens so far: {}", snapshot.total_tokens);
println!("Time to first token: {:?}", snapshot.time_to_first_token);
println!("Tokens/second: {:?}", snapshot.average_tokens_per_second); // None at first
```

### Function Calling

OpenAI-compatible function calling:

```rust
use ai_assistant::ToolBuilder;

// Build a function definition for OpenAI-compatible function calling
let function = ToolBuilder::new("get_weather", "Get current weather")
    .required_string("location", "City name")
    .optional_string("unit", "Temperature unit")
    .build();

// Serialize to OpenAI function-calling format
let json = function.to_openai_function();
```

### Vision Support

Multimodal support for vision models:

```rust
use ai_assistant::{VisionMessage, ImageInput};
use std::path::Path;

let image = ImageInput::from_file(Path::new("photo.jpg"))?;
let message = VisionMessage::user("What's in this image?", vec![image]);

let openai_format = message.to_openai_format();
```

### Conversation Memory

Long-term memory with decay:

```rust
use ai_assistant::{MemoryManager, MemoryConfig, MemoryType};

let mut memory = MemoryManager::new(MemoryConfig::default());

// Remember facts (with decay over time)
memory.remember_fact("User prefers Rust", 0.8);
memory.remember_preference("Concise explanations");
memory.remember_goal("Learn systems programming");

// Recall relevant memories
let memories = memory.recall("What programming language?");

// Build context for prompts
let context = memory.build_context("Tell me about Rust", 500);
```

### Model Routing

Intelligent model selection based on task:

```rust
use ai_assistant::AiAssistant;

use ai_assistant::{ModelRouter, ModelRequirements, TaskType};

let router = ModelRouter::new();

// Auto-detect task type
let task = ModelRouter::detect_task_type("Write code to sort an array");
assert_eq!(task, TaskType::Coding);

// Select best model
let requirements = ModelRequirements::for_task(TaskType::Coding)
    .with_min_context(8000);

let assistant = AiAssistant::new(); // after `fetch_models`, it has the models there are
let best = router.select_best(&assistant.available_models, &requirements);
```

### Cost Estimation

Track API usage costs:

```rust
use ai_assistant::{CostEstimator, CostTracker, BudgetManager};

let estimator = CostEstimator::new();
let mut tracker = CostTracker::new();

// Estimate cost
let estimate = estimator.estimate("gpt-4", "openai", 1000, 500);
println!("Cost: {}", estimate.format());  // $0.06 USD (1000 in / 500 out)

// Track spending
tracker.add(estimate);
println!("{}", tracker.summary());

// Budget limits
let budget = BudgetManager::new()
    .with_daily_limit(5.0)
    .with_request_limit(0.50);

if budget.check(0.10).is_exceeded() {
    println!("Budget exceeded!");
}
```

### Response Caching

Cache responses with TTL:

```rust
use ai_assistant::{CacheConfig, ResponseCache};
use std::time::Duration;

let mut cache = ResponseCache::new(
    CacheConfig::default()
        .with_max_entries(1000)
        .with_default_ttl(Duration::from_secs(3600))
        .with_fuzzy_matching(true)
        .with_similarity_threshold(0.85),
);

// Cache a response
cache.put("What is Rust?", "llama-3", "Rust is...", 50, Some("factual"));

// Get from cache (with fuzzy matching)
if let Some(response) = cache.get("What's Rust?", "llama-3") {
    println!("Cached: {}", response.content);
}

println!("Hit rate: {:.1}%", cache.stats().hit_rate() * 100.0);
```

### Structured Output

JSON output with schema validation:

```rust
use ai_assistant::{JsonSchema, SchemaProperty, SchemaValidator, SchemaBuilder};

// Define schema
let schema = JsonSchema::new("sentiment")
    .with_property("sentiment", SchemaProperty::string()
        .with_enum(vec!["positive".into(), "negative".into(), "neutral".into()]))
    .with_property("confidence", SchemaProperty::number()
        .with_minimum(0.0)
        .with_maximum(1.0))
    .with_required("sentiment")
    .with_required("confidence");

// Generate prompt
let question = "How do they feel? «The delivery was late again.»";
let prompt = format!("{}\n{}", question, schema.to_prompt());

// Validate response (the JSON the model gave)
let json_response = serde_json::json!({ "sentiment": "negative", "confidence": 0.9 });
let validation = SchemaValidator::validate(&json_response, &schema);
if !validation.valid {
    println!("Validation errors: {:?}", validation.errors);
}

// Pre-built schemas
let sentiment = SchemaBuilder::sentiment_analysis();
let entities = SchemaBuilder::entity_extraction();
```

### Agent Framework

Multi-step task execution:

```rust
use ai_assistant::{create_builtin_agent_tools, AgentConfig, ReactAgent};

let mut agent = ReactAgent::new(
    AgentConfig::default()
        .with_max_steps(10)
        .with_verbose(true),
);

// Add tools
for tool in create_builtin_agent_tools() {
    agent.add_tool(tool);
}

// Execute step
let observation = agent.execute_step(
    "I need to calculate".to_string(),
    "calculator".to_string(),
    "2 + 2 * 3".to_string(),
)?;

// Check state
if agent.should_stop() {
    println!("Agent finished");
}
```

### Embedding Cache

Cache embedding vectors:

```rust
use ai_assistant::{cosine_similarity, EmbeddingCacheConfig, SharedEmbeddingCache};
use std::time::Duration;

let cache = SharedEmbeddingCache::new(
    EmbeddingCacheConfig::default()
        .with_max_entries(10_000)
        .with_ttl(Duration::from_secs(86_400)),
);

// Cache embeddings
cache.set("hello world", "text-embedding", vec![0.1, 0.2, 0.3]);

// Retrieve
let other_embedding = [0.1, 0.2, 0.4];
if let Some(embedding) = cache.get("hello world", "text-embedding") {
    let similarity = cosine_similarity(&embedding, &other_embedding);
}

// Stats
if let Some(stats) = cache.stats() {
    println!("Hit rate: {:.1}%", stats.hit_rate() * 100.0);
}
```

### Diff Viewer

Compare text and responses:

```rust
use ai_assistant::{diff, compare_responses};

// Line-by-line diff
let result = diff("old text\nline 2", "new text\nline 2\nline 3");

println!("Additions: {}, Deletions: {}", result.additions, result.deletions);
println!("{}", result.to_unified("old.txt", "new.txt"));

// Response comparison
let comparison = compare_responses(
    "The quick brown fox",
    "The fast brown fox jumps"
);

println!("Similarity: {:.1}%", comparison.similarity * 100.0);
println!("Common phrases: {:?}", comparison.common_phrases);
```

### Cloud Providers

Connect to OpenAI and Anthropic APIs natively:

```rust
use ai_assistant::{AiAssistant, AiConfig, AiProvider};

let mut config = AiConfig::default();
config.provider = AiProvider::OpenAI;
config.api_key = "sk-...".to_string(); // or set OPENAI_API_KEY env var
config.selected_model = "gpt-4o".to_string();

let mut assistant = AiAssistant::new();
assistant.load_config(config);
assistant.send_message("Hello!".to_string(), "");
```

For Anthropic:

```rust
use ai_assistant::{AiConfig, AiProvider};

let mut config = AiConfig::default();
config.provider = AiProvider::Anthropic;
config.api_key = "sk-ant-...".to_string(); // or set ANTHROPIC_API_KEY env var
config.selected_model = "claude-sonnet-4-5-20250929".to_string();
```

### Event System

Monitor assistant lifecycle events:

```rust
use ai_assistant::events::{EventBus, AiEvent, CollectingHandler};
use std::sync::Arc;

let mut bus = EventBus::new();

// Collect all events
let collector = Arc::new(CollectingHandler::new());
bus.add_handler(collector.clone());

// Or use a callback
bus.on(|event: &AiEvent| {
    println!("[{}] {}", event.category(), event.name());
});

// Emit events
bus.emit(AiEvent::MessageSent {
    content_length: 5,
    has_knowledge: false,
});

// Check collected events
assert_eq!(collector.len(), 1);
```

### Request Queue

Thread-safe priority queue for multi-threaded usage:

```rust
use ai_assistant::request_queue::{RequestQueue, QueuedRequest, RequestPriority};

let queue = RequestQueue::new(100);

// Enqueue with priority
queue.enqueue(
    QueuedRequest::new("Hello")
        .with_priority(RequestPriority::Normal)
        .with_session("session_1")
);

// Dequeue highest priority first
if let Some(request) = queue.try_dequeue() {
    println!("Processing: {}", request.message);
}

// Stats
let stats = queue.stats();
println!("Pending: {}, Processed: {}", stats.pending, stats.total_processed);
```

### Unified Tool System

Define and execute tools with validation (feature `tools`):

```rust
use ai_assistant::unified_tools::{ToolBuilder, ParamSchema, parse_tool_calls};

// Define a tool with the builder
let tool = ToolBuilder::new("get_weather", "Get current weather for a city")
    .required_string("city", "City name")
    .optional_string("unit", "Temperature unit")
    .build();

// Parse tool calls from multiple formats (bracket, XML, OpenAI JSON)
let calls = parse_tool_calls(r#"[TOOL:calculate(expression="2+2*3")]"#);
```

### Async Providers

Async model fetching and generation (feature `async-runtime`):

```rust
use ai_assistant::async_providers::{ReqwestClient, fetch_models_async, block_on_async};
use ai_assistant::AiConfig;

let client = ReqwestClient::new();
let config = AiConfig::default();

// Blocking bridge for sync code
let models = block_on_async(async move { fetch_models_async(&client, &config).await })??;

println!("Found {} models", models.len());
```

### Embedded HTTP Server

Expose the assistant as a REST API with OpenAI-compatible endpoints:

```rust
use ai_assistant::{AiServer, ServerConfig};

let mut config = ServerConfig::default().with_port(8090);
config.enrichment.enable_guardrails = true;
config.enrichment.enable_rag = true;
let server = AiServer::new(config);
let handle = server.start_background()?;
println!("Server at {}", handle.url());

// Native endpoints:
// GET  /health, /models, /config, /metrics, /sessions, /openapi.json
// POST /chat, /chat/stream, /config
// GET  /ws (WebSocket)
//
// OpenAI-compatible endpoints:
// POST /v1/chat/completions  (drop-in for any OpenAI-compatible tool)
// GET  /v1/models
```

## Database Schema

The RAG feature uses SQLite with FTS5 for full-text search. Tables:

| Table | Description |
|-------|-------------|
| `users` | User info with global_notes, created/updated timestamps |
| `knowledge_chunks` | Indexed document chunks (shared across users) |
| `knowledge_fts` | FTS5 virtual table for knowledge search |
| `knowledge_sources` | Tracks indexed documents with content hash for change detection |
| `knowledge_notes` | Per-user notes for each knowledge source |
| `session_notes` | Per-user notes for each chat session |
| `conversation_messages` | Per-user conversation history |
| `conversation_fts` | FTS5 virtual table for conversation search |

The `knowledge_sources` table tracks:
- Source name and content hash (for change detection)
- Chunk count and total tokens per document
- Indexed/updated timestamps

This enables smart re-indexing: documents are only re-indexed when their content has changed.

Migrations are automatic when opening an existing database with schema changes.

## Microservice Architecture (v30)

The crate supports three deployment tiers:

| Tier | Binary | Features | Use Case |
|------|--------|----------|----------|
| Embedded | Library (cargo dep) | `full` | Integrate into your Rust app |
| Standalone | `ai_assistant_standalone` | `full,server-axum` | Single-binary server + REPL |
| Cluster | `ai_cluster_node` + `ai_proxy` | `server-cluster` | Horizontal scaling with CRDT sync |

### Quick Start

```bash
# Standalone server
cargo run --features "full,server-axum" --bin ai_assistant_standalone -- --port 8090

# 3-node cluster with Docker
docker compose up

# Lightweight API proxy
cargo run --features "server-axum" --bin ai_proxy -- --backends "localhost:8091,localhost:8092"
```

### Competitive Advantages

| Metric | ai_assistant | Python (LangChain) |
|--------|-------------|-------------------|
| Binary size | ~5 MB | 300+ MB |
| RAM (idle) | ~10 MB | 200+ MB |
| Cold start | <100 ms | 5-10 s |
| GC pauses | None | Unpredictable |
| Runtime deps | None | Python + pip |
| Modules | 574 | ~50 |
| Tests | 9,400 | Varies |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for detailed comparisons.

## Contributing

This project is not currently accepting external contributions. A CLA (Contributor License Agreement) will be implemented before opening contributions.

## Author

**Orlando José Luque Moraira** — orlando.luque@gmail.com

## License

Licensed under [PolyForm Noncommercial 1.0.0](LICENSE).

This license permits personal, academic, and research use. **Commercial use requires a separate license** — contact orlando.luque@gmail.com for inquiries.

See [LICENSE](LICENSE) for the full text.
