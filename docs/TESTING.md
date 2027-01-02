# Testing Guide

## Overview

The project has two testing layers:

| Layer | Tests | Run Command |
|-------|-------|-------------|
| Unit tests, the set CI runs (`FEATURES_STD`) | 10,051 | `cargo test --features "$FEATURES_STD" --lib` (the list is in `.github/workflows/ci.yml`) |
| Unit tests, `full` alone | 8,084 | `cargo test --features full --lib` |
| Unit tests, the other CI set (`FEATURES_NETWORK`) | 8,604 | `cargo test --features "full,distributed-network,p2p,gpu-sharing,server-axum,server-cluster" --lib` |
| Unit tests, the eight-feature minimum | 5,802 | `cargo test --no-default-features --features "$FEATURES_MIN" --lib` |
| Integration tests | 173 | `cargo test --features full --test '*'` (twelve files, five of them empty without features that `full` does not bring; `tests/rag_tier_tests.rs` alone is 109) |
| Test harness (CLI, regression gate) | 702 in 136 categories with Ollama running; without it, the 15 live ones are skipped and 687 run | `cargo run --bin ai_test_harness --features "full,browser" -- --all` |
| Distributed networking | 218 beyond `full` | `cargo test --features "full,distributed-network" --lib` (8,302 in all) |
| P2P tests | 46 | `cargo test --features "full,p2p" --lib -- p2p::` |
| Benchmarks | 44 | `cargo bench --bench core_benchmarks --features full` (`bench_function` calls in that file) |

Measured on 2027-01-02 at 0.2.792, each row with the command beside it. The sets overlap ---
`FEATURES_STD` and `FEATURES_NETWORK` both contain `full` --- so the rows are **not additive** and
no total is given. `autonomous` has no row of its own: `full` already brings it, through `butler`.

This table said 7,469 unit tests, 38 integration tests, a harness of "~436", 115 distributed
and 32 P2P until that date. Three of those could not have come from the command printed beside
them, and nothing checks this file: the README's and the website's figures are gated, this one
is not.

## Quick Start

```bash
# Run all unit + integration tests
cargo test -p ai_assistant

# Run the CLI test harness (all categories)
cargo run --bin ai_test_harness -- --all

# Run a specific harness category
cargo run --bin ai_test_harness -- --category=security

# List all harness categories
cargo run --bin ai_test_harness -- --list

# CI mode (no ANSI colors)
cargo run --bin ai_test_harness -- --all --no-color

# Run benchmarks
cargo bench --bench core_benchmarks --features full
```

## Unit Tests (`cargo test`)

Unit tests live inside each source file in `crates/ai_assistant/src/` using `#[cfg(test)]` modules. They test individual functions and types in isolation.

### Covered Modules

**Core**:
- `config.rs` - AiProvider, AiConfig defaults, URL resolution
- `models.rs` - ModelInfo, format_size
- `messages.rs` - ChatMessage roles, AiResponse variants
- `session.rs` - ChatSession, ChatSessionStore, UserPreferences
- `context.rs` - estimate_tokens, ContextUsage, model context sizes

**Security**:
- `security/sanitization.rs` - Input cleaning, control chars, length limits
- `security/rate_limiting.rs` - Rate limit enforcement, window management
- `injection_detection.rs` - Injection pattern matching, sensitivity levels
- `pii_detection.rs` - PII recognition (emails, phones, SSNs, credit cards)
- `content_moderation.rs` - Moderation rules, blocked terms, risk scoring

**Analysis**:
- `confidence_scoring.rs` - Confidence calculations
- `hallucination_detection.rs` - Claim verification against sources
- `entities.rs` - Entity extraction (names, orgs, locations)
- `quality.rs` - Response quality scoring

**RAG & Memory**:
- `rag_advanced.rs` - SmartChunker strategies
- `embeddings.rs` - LocalEmbedder, cosine similarity
- `embedding_cache.rs` - Cache operations
- `memory.rs` - MemoryStore, memory entries
- `query_expansion.rs` - Query expansion with synonyms/keywords

**Infrastructure**:
- `cost.rs` - CostTracker, cost estimation
- `token_budget.rs` - Budget management, daily limits
- `priority_queue.rs` - Priority ordering, max size
- `distributed_rate_limit.rs` - Distributed rate limiting
- `export.rs` - Conversation export (JSON, Markdown)

**Distributed Networking** (feature `distributed-network`):
- `consistent_hash.rs` - ConsistentHashRing, vnodes, key distribution, add/remove nodes (12 tests)
- `failure_detector.rs` - PhiAccrualDetector, HeartbeatManager, phi calculation, node status, is_suspicious, get_suspicious_nodes (15 tests)
- `merkle_sync.rs` - MerkleTree, SHA-256 hashing, diff, proofs, AntiEntropySync (13 tests)
- `node_security.rs` - CertificateManager, JoinToken, ChallengeResponse, secure RNG, constant-time eq (27 tests)
- `distributed_network.rs` - NetworkNode, QUIC transport, replication, LAN discovery, peer exchange, anti-entropy, join validation, reputation (47 tests)

**Stub-free implementations** (all stubs replaced with real code):
- `health_check.rs` - Provider URL storage, real check_all iteration (2 new tests)
- `access_control.rs` - MFA verification, CIDR IP range checks, usage tracking (7 new tests, 11 total)
- `evaluation.rs` - Welch's t-test with Student's t-distribution CDF via Lanczos gamma + incomplete beta (5 new tests, 11 total)
- `prompt_optimizer.rs` - Public FeedbackEntry, feedback history/count/variant queries (1 new test, 7 total)
- `content_encryption.rs` - Real AES-256-GCM with `rag` feature, random nonces (4 new tests, 7 total)
- `websocket_streaming.rs` - SHA-1 (RFC 3174), base64 (RFC 4648), RFC 6455 WebSocket handshake (4 new tests, 10 total)
- `agentic_loop.rs` - Response generator callback, cleaned simulate comments (3 new tests, 35 total)
- `p2p.rs` - STUN/UPnP/NAT-PMP NAT traversal, ICE connectivity, TCP bootstrap, knowledge broadcast/query, consensus, reputation, manager lifecycle (28 new tests, 32 total)
- `wasm.rs` - Three-variant cfg for WASM: real web-sys/js-sys/getrandom when `wasm` feature active (4 new tests, 9 total)

**Autonomous Agent System** (features `autonomous`, `scheduler`, `butler`, `browser`, `distributed-agents`):
- `autonomous_loop.rs` - Agent execution loop, CostConfig, multi-format tool call parser, tool tracking (23 tests)
- `mode_manager.rs` - OperationMode 5-level hierarchy, auto-escalate, history tracking (17 tests)
- `agent_sandbox.rs` - SandboxValidator, ActionDescriptor, audit trail (8 tests)
- `user_interaction.rs` - InteractionHandler trait, AutoApproveHandler, BufferedHandler with storage (21 tests)
- `interactive_commands.rs` - Bilingual command parser (EN/ES), UserIntent, CommandProcessor, undo command (16 tests)
- `task_board.rs` - TaskBoard, BoardCommand, Kanban columns, Markdown export, undo support (16 tests)
- `agent_profiles.rs` - ProfileRegistry, AgentProfile, WorkflowProfile, conversation profiles (15 tests)
- `agent_policy.rs` - AgentPolicy builder, internet modes, risk levels, command validation (12 tests)
- `scheduler.rs` - CronSchedule parser, ScheduledJob, Scheduler, job lifecycle (16 tests)
- `trigger_system.rs` - TriggerManager, conditions (Manual/Cron/FileChange/FeedUpdate), cooldowns, max-fires (20 tests)
- `butler.rs` - Real detectors: Ollama/LM Studio (HTTP), GPU (nvidia-smi), Docker, Browser, Network; ButlerAdvisor optimization advisory: 30 recommendations across 6 categories (Efficiency, Quality, Cost, Security, Scalability, Observability), conditional recommendations, filtering, priority sorting (36 tests)
- `os_tools.rs` - OS operations with sandbox validation (11 tests)
- `browser_tools.rs` - Real CDP via WebSocket, Chrome process management, base64 encoder (19 tests)
- `distributed_agents.rs` - Task distribution, node management, heartbeats, MapReduce (17 tests)

**Providers & Persistence** (Phase 7-8):
- `providers.rs` - Provider configuration, model fetching, response generation
- `persistence.rs` - Session persistence, file I/O, round-trip serialization
- `metrics.rs` - Metrics collection, counters, histograms, aggregation
- `error.rs` - Error types, error propagation, Display/Debug impls

**Server & HTTP** (v9):
- `server.rs` - SSE streaming, gzip compression, rate limiting middleware, enhanced health check, session endpoints, request validation, audit logging, API versioning, structured error responses (~100 tests)

**Assistant Integration** (v9):
- `assistant.rs` - Provider integration, session management, constrained decoding, HITL approval, MCP client connection, distillation trajectory collection, session persistence (~101 tests)

**REPL, Reranking & A/B Testing** (Phase 9):
- `repl.rs` - ReplEngine, command parsing, history, session management, completions, theming (21 tests)
- `reranker.rs` - CrossEncoderReranker, ReciprocalRankFusion, DiversityReranker (MMR), CascadeReranker, RerankerPipeline (15 tests)
- `ab_testing.rs` - ExperimentManager, VariantAssigner (FNV-1a), SignificanceCalculator (Welch's t-test, chi-square), EarlyStopping (20 tests)

**Token Counting, Cost Integration & Multi-Modal RAG** (Phase 10):
- `token_counter.rs` - TokenCounter trait, BpeTokenCounter (a small BPE), ApproximateCounter, ProviderTokenCounter, TokenBudget, TokenAllocation (15 tests)
- `cost_integration.rs` - CostDashboard, CostMiddleware, DefaultCostMiddleware, CostAwareConfig, RequestCostEntry, RequestType, CostDecision (12 tests)
- `multimodal_rag.rs` - ModalityType, MultiModalChunk, MultiModalDocument, MultiModalRetriever, MultiModalPipeline, MultiModalResult, ImageCaptionExtractor (15 tests)

**UI Framework Hooks & Agent Graph Visualization** (Phase 11):
- `ui_hooks.rs` — 16 tests (ChatStreamEvent, ChatHooks, StreamAdapter, ChatSession, status transitions)
- `agent_graph.rs` — 17 tests (AgentGraph CRUD, topological sort, cycle detection, DOT/Mermaid/JSON export, from_dag, ExecutionTrace, GraphAnalytics)

**v2 Phase 1 — Provider Ecosystem Expansion** (+27 tests):
- `embedding_providers.rs` — 15 tests (EmbeddingProvider trait, LocalTfIdf, Ollama/OpenAI/HuggingFace provider construction, factory function, batch embedding, dimension defaults)
- `gemini_provider.rs` — 12 tests (GeminiProvider ProviderPlugin, generateContent, streamGenerateContent SSE, embedContent, function calling, model listing, error handling)

**v2 Phases 2-3 — Async Parity + Advanced Evaluation** (+27 tests):
- `async_provider.rs` — 15 tests (AsyncProviderPlugin trait, SyncToAsyncAdapter spawn_blocking, AsyncToSyncAdapter Runtime::block_on, AsyncProviderRegistry register/get/set_default/list, default method error returns)
- `evaluation.rs` (llm_judge) — 12 tests (LlmJudge build_judge_prompt, parse_judge_response, evaluate_all multi-criterion, build_pairwise_prompt, parse_pairwise_response, build_rag_faithfulness_prompt, parse_rag_faithfulness, aggregate_results, EvalCriterion variants including Custom)

**v2 Phases 3-4 — Tool Calling + Guardrails + CI/CD** (+25 tests):
- `provider_plugins.rs` (tool calling) — 7 tests (PromptToolFallback build_tool_prompt, build_prompt_no_tools, parse_tool_call, parse_code_block, parse_no_tool_calls, parse_multiple_tool_calls, koboldcpp_tool_calling_capability)
- `guardrail_pipeline.rs` — 18 tests (Guard trait, GuardrailPipeline orchestration, ContentLengthGuard, RateLimitGuard, PatternGuard, ToxicityGuard, PiiGuard, AttackGuard, check_input/check_output stage filtering, block_threshold, violation logging/audit trail, PipelineResult)

**Analysis & NLP** (Phase 7-8):
- `analysis.rs` - Text analysis, topic extraction, summarization
- `embeddings.rs` - LocalEmbedder, cosine similarity, batch embedding
- `rate_limiting.rs` - Rate limit enforcement, sliding window, token bucket
- `intent.rs` - IntentClassifier, intent categories, confidence scoring
- `response_effectiveness.rs` - Response quality metrics, effectiveness scoring
- `conversation_compaction.rs` - Conversation compaction strategies, importance scoring

**Security & Templates** (Phase 7-8):
- `security.rs` - Input validation, injection detection, sanitization integration
- `templates.rs` - PromptTemplate, variable rendering, template categories, bulk rendering

**Formatting & Templates**:
- `formatting.rs` - Response parsing, code block extraction
- `templates.rs` - PromptTemplate, variable rendering
- `diff.rs` - Text diff computation
- `streaming.rs` - StreamBuffer operations
- `cache_compression.rs` - Compress/decompress roundtrips

**RAG & Graph** (v9 test expansion):
- `conversation_flow.rs` - State transitions, flow merge, edge cases (~20 tests)
- `knowledge_graph.rs` - Entity dedup, cycles, traversal, query (~48 tests)
- `vector_db.rs` - Migration, cache eviction, error paths (~62 tests)
- `advanced_memory.rs` - Fact extraction/store, compressed snapshots, checksum verification (~204 tests)

**Advanced Routing** (v27+v28):
- `advanced_routing.rs` - BanditRouter (Thompson Sampling, UCB1, epsilon-greedy, warm-start, per-task, decay, remove_arm), NfaRouter (route, epsilon closure, fixed-point, multi-step chains, priority), DfaRouter (compile, minimize, route), NfaRuleBuilder (declarative construction, chained conditions, fallback), BanditNfaSynthesizer (synthesis from bandit data), NFA/DFA export/import (JSON round-trip, version check, bytes), NFA merge (union construction, renumbering), RoutingPipeline (route, resynthesize, seed from NFA, for_models, tiered), MCP tools (10 tools: get_stats, add/remove arm, warm_start, add_rule, force_resynthesize, export/import, get_config), EnsembleRouter, RoutingDag, distributed NFA sharing (~183 tests)

**Routing** (v28):
- `advanced_routing.rs` — Multi-armed bandit (Thompson/UCB1/ε-greedy), NFA/DFA routing, composite reward, routing preferences, private arms, bootstrapper, routing context, feature importance (222 + 85 = 307 tests)

**Eval Suite** (feature `eval-suite`, v25-v26):
- `eval_suite/dataset.rs` - BenchmarkDataset, JSONL/JSON loading, filtering, sampling (16 tests)
- `eval_suite/scoring.rs` - Pass@k, accuracy, DefaultScorer, ELO, answer extraction (22 tests)
- `eval_suite/runner.rs` - BenchmarkSuiteRunner, ProblemResult, chain-of-thought, retries (14 tests)
- `eval_suite/comparison.rs` - ComparisonMatrix, Welch's t-test, ELO ratings, cost-effectiveness (10 tests)
- `eval_suite/ablation.rs` - AblationEngine, Cohen's d, recommendations (11 tests)
- `eval_suite/subtask.rs` - SubtaskAnalyzer, optimal routing, improvement calculation (10 tests)
- `eval_suite/report.rs` - ReportBuilder, cost breakdown, key findings, JSON export, config search integration (12 tests)
- `eval_suite/agent_config.rs` - EvalAgentConfig builder, per-subtask routing, MultiModelGenerator dispatch, SearchDimension, config diff (16 tests)
- `eval_suite/config_search.rs` - ConfigSearchEngine, coordinate descent, evolution tracking, budget guard, significance gating, cost tracking + 1 `#[ignore]` Ollama integration test (17 tests)
- `eval_suite/feature_combos.rs` - Cross-feature integration tests: decision tree routing, embeddings+VDB, KG+RAG pipeline, episodic/procedural memory, multi-agent, full-stack combos, plus 7 heavy multi-document integration tests (Urban Sustainability domain with DocumentParser, KG, RAG, VDB, ContextComposer, LlmJudge, AgentOrchestrator, EpisodicStore) (39 tests)

## Line coverage (`scripts/coverage.py`)

| What is counted | Lines that ran | Of |
|-----------------|----------------|----|
| Every line of `src/`, tests included | 87.7 % | 290,446 |
| Without the code of the tests | 79.6 % | 166,100 |

Measured on 2026-12-31 at 0.2.742, with the unit tests of the set CI runs:

```bash
rustup component add llvm-tools-preview     # once
python scripts/coverage.py
```

The second row is the one that says something of the code: a test runs by definition. It
counts only what that set of features compiles, and only the unit tests of the library: the
integration tests, the documentation examples and `ai_test_harness` run lines that this
does not see. Some of the files with more lines that did not run talk to something that is
not here, such as a vector database or a cloud service (`vector_db.rs`,
`provider_plugins.rs`). Others only lack tests: the indexing of documents of
`assistant/rag.rs`, and the tables, PPTX and XLSX of `document_parsing/parser.rs`.

A line that ran is not a line that was checked. `scripts/mutate.py` looks at that: it
breaks the code on purpose and sees whether a test notices.

## Benchmarks (`cargo bench`)

The project includes a Criterion benchmark suite with 42 benchmarks covering core operations:

```bash
# Run all benchmarks
cargo bench --bench core_benchmarks --features full
```

| Benchmark | What it measures |
|-----------|-----------------|
| `intent_classification` | IntentClassifier over 8 representative sentences |
| `conversation_compaction_100_msgs` | ConversationCompactor over 100 messages |
| `prompt_shortener` | PromptShortener with a 500-word text |
| `sentiment_analysis` | SentimentAnalyzer over multiple sentences |
| `request_signing_hmac_sha256` | RequestSigner HMAC-SHA256 signature generation |
| `template_rendering` | TemplateCategory rendering with variable substitution |

Results are output in Criterion's HTML report format under `target/criterion/`.

## Integration Test Notes

- **BestFit determinism fix**: The `BestFit` allocation strategy in integration tests was updated to produce deterministic results regardless of platform or HashMap iteration order.
- **Required-features in Cargo.toml**: All examples now declare `required-features` in `[[example]]` sections, so `cargo build --examples` correctly skips examples whose features are not enabled.

---

## CLI Test Harness (`ai_test_harness`)

The test harness is a standalone binary that tests the `ai_assistant` crate's public API through comprehensive functional tests. It includes:

### Category Types

| Type | Categories | Tests | Description |
|------|-----------|-------|-------------|
| Unit | 77 | 289 | Individual module functionality |
| Integration (2-module) | 10 | 14 | Cross-module data flow |
| Chain (3-4 module) | 10 | 10 | Multi-step processing |
| Pipeline (5-6 module) | 8 | 9 | End-to-end workflows |
| Stress & Edge-case | 13 | 98 | Empty inputs, unicode, large data, errors, boundaries, concurrency, memory, regression, performance, fuzzing, api_contracts, serialization, chaos |
| P2P (feature=p2p) | 3 | 16 | NAT traversal, reputation, P2P manager |

### All 111 Categories (108 base + 3 P2P)

**Core**: core, session, context, security, analysis, formatting, templates, export, streaming, memory, tools, cost, embeddings, llm

**Extended**: additional, decision_trees, rate_limiter, topic_summarizer, chunking, structured_output, batch, fallback, prompt_chaining, few_shot, token_budget, quantization, i18n, agent, task_decomposition, document_parsing, conversation_analytics, vision, self_consistency, answer_extraction, cot_parsing, translation_analysis, response_ranking, output_validation, priority_queue, conversation_compaction, query_expansion, smart_suggestions, html_extraction, table_extraction, entity_enrichment, conversation_flow, memory_pinning, advanced_guardrails, agent_memory, api_key_rotation, caching, citations, content_versioning, context_window, conversation_templates, crawl_policy, data_anonymization, intent, latency_metrics, message_queue, request_coalescing, content_encryption, access_control, auto_model_selection, cache_compression, conflict_resolution, connection_pool, content_moderation, conversation_control, distributed_rate_limit, embedding_cache, entities, evaluation, fine_tuning, forecasting, health_check, keepalive

**Integration (2 modules)**: integration_entity_anonymize, integration_intent_template, integration_versioning_merge, integration_embedding_similarity, integration_facts_context, integration_cache_compression, integration_expansion_ranking, integration_health_keepalive, integration_moderation_citations, integration_latency_selection

**Chain (3-4 modules)**: chain_entity_anon_cache_compress, chain_intent_template_context_budget, chain_chunker_entities_embed_similarity, chain_facts_memory_context_compact, chain_moderation_version_merge_export, chain_latency_health_select_cost, chain_analytics_topics_compact_export, chain_access_priority_ratelimit, chain_expansion_chunk_embed_rank, chain_intent_entity_citation_validate

**Pipeline (5-6 modules)**: pipeline_rag, pipeline_content_safety, pipeline_session_lifecycle, pipeline_request_processing, pipeline_knowledge_ingestion, pipeline_query_to_response, pipeline_multi_format_export, pipeline_guardrails

**RAG (feature=rag)**: rag_tiers, knowledge_graph

**Stress & Edge-case**: stress_empty_inputs, stress_unicode, stress_large_inputs, stress_error_paths, stress_boundaries, stress_concurrency, stress_memory, stress_regression, stress_performance, stress_fuzzing, stress_api_contracts, stress_serialization, stress_chaos

**P2P (feature=p2p)**: p2p_nat, p2p_reputation, p2p_manager

### `stress_performance` and your antivirus

`stress_performance` asserts wall-clock budgets (`perf_budget_ms`, ×3 under CI). Those
budgets measure the machine as much as the code, and the loudest confound is real-time
antivirus scanning.

Measured on this project: the PII detection test ran at **2.5–3.0 s against a 2 s
budget** and failed for weeks. It was read as a performance regression and there was a
standing temptation to raise the threshold. It was not a regression — it was Malwarebytes
scanning the test binary's file access. After adding build-directory exclusions the same
test runs at **659, 782, 803, 833 ms** across four runs: a 2.4× margin under the same
unchanged budget.

The lesson generalises past this one test: **when a wall-clock budget starts failing,
suspect the environment before the code, and never relax the threshold to make a red test
green.** Raising it to 3 s would have hidden the real 4× slowdown *and* blinded the test
to any genuine regression up to that size. The correct fix was outside the repository.

### P2P Testing

The P2P module requires the `p2p` feature flag (which also activates `distributed`). P2P tests are designed to work without real network access.

**Running P2P tests:**

```bash
# Unit tests (32 tests)
cargo test --features "full,p2p" --lib -- p2p::

# Test harness P2P categories (16 tests across 3 categories)
cargo run --bin ai_test_harness --features "full,p2p" -- --category=p2p_nat
cargo run --bin ai_test_harness --features "full,p2p" -- --category=p2p_reputation
cargo run --bin ai_test_harness --features "full,p2p" -- --category=p2p_manager
```

**Network-dependent test strategy:**

P2P code interacts with the network (STUN servers, UPnP gateways, TCP sockets). Tests cover this code without requiring real network infrastructure:

| Strategy | Example | What it tests |
|----------|---------|---------------|
| Disabled paths | `enable_upnp: false` | Error handling when feature is off |
| Empty configs | `stun_servers: vec![]` | Graceful handling of missing configuration |
| Unreachable addresses | RFC 5737 TEST-NET (`198.51.100.1:3478`) | Timeout and error paths |
| Synthetic data | Manual `PeerReputation` construction | Pure logic without I/O |
| State assertions | `manager.start()` then `manager.stats()` | Manager lifecycle without peers |

### Harness CLI Flags (V40)

The test harness supports advanced CLI flags for filtering, scoring, and regression detection:

```bash
# Verbose mode: per-test details (duration, score, details)
cargo run --bin ai_test_harness -- --all --verbose

# Filter tests by name (substring match)
cargo run --bin ai_test_harness -- --all --filter="pii"

# Set per-test timeout (milliseconds)
cargo run --bin ai_test_harness -- --all --timeout 5000

# Summary-only mode (no per-category detail)
cargo run --bin ai_test_harness -- --all --summary-only

# Sort results by duration (slowest first)
cargo run --bin ai_test_harness -- --all --sort=duration

# Retry failed tests up to N times
cargo run --bin ai_test_harness -- --all --retry-failed 3

# Save baseline for regression detection
cargo run --bin ai_test_harness -- --all --save-baseline baseline.json

# Compare against a saved baseline
cargo run --bin ai_test_harness -- --all --diff baseline.json

# Custom regression threshold (default: 10%)
cargo run --bin ai_test_harness -- --all --diff baseline.json --regression-threshold 5
```

| Flag | Short | Description |
|------|-------|-------------|
| `--verbose` | `-v` | Per-test details (duration, score, details) |
| `--filter=PATTERN` | | Filter tests by name substring |
| `--timeout <ms>` | | Marks a test as SLOW when it takes longer (default 30000). It does not stop it |
| `--summary-only` | | Only show final summary |
| `--sort=duration` | | Sort results by duration (slowest first) |
| `--retry-failed <N>` | | Runs failed tests again, up to N times. One that passes counts as passed and its message says it is flaky |
| `--save-baseline <path>` | | Save report as JSON baseline |
| `--diff <baseline.json>` | | Compare against a previous baseline |
| `--regression-threshold <pct>` | | Score drop threshold for regression (default: 10%) |

### Scored Precision Tests (V40)

The harness includes 31 scored precision tests that measure numerical accuracy with minimum thresholds:

```bash
# Run all precision tests with detailed output
cargo run --bin ai_test_harness -- --category=precision --verbose
```

| ID | Test | Threshold |
|----|------|-----------|
| E1 | Content moderation safe precision | >= 0.90 |
| E2 | Content moderation harmful recall | >= 0.75 |
| E3 | Intent classification accuracy | >= 0.70 |
| E4 | Sentiment analysis directional accuracy | >= 0.80 |
| E5 | Chunking content preservation scored | >= 0.95 |
| E6 | Embedding similarity ordering | >= 0.80 |
| E7 | Query expansion diversity | >= 0.50 |
| E8 | PII per-type detection rate | >= 0.80 |
| E9 | RBAC permission boundary correctness | >= 0.95 |
| E10 | ORSet concurrent convergence | = 1.00 |
| E11 | Token count estimation accuracy | >= 0.90 |
| E12 | Priority queue ordering scored | = 1.00 |
| E13 | Injection detection obfuscated | >= 0.40 |
| E14 | Summarization key-term preservation | >= 0.60 |
| E15 | DHT store/retrieve fidelity | = 1.00 |

### REPL Test Commands (V40)

The CLI REPL supports test/bench commands directly:

| Command | Action |
|---------|--------|
| `/test` | List harness categories |
| `/test <category>` | Run a specific harness category |
| `/bench` or `/benchmark` | Run Criterion benchmarks |
| `/precision` | Run scored precision tests with verbose output |

### RustRover Configuration

A run configuration is available at `.idea/runConfigurations/AiTestHarness_Debug.xml` for running the harness with `--all` flag and `RUST_BACKTRACE=short`.

## Adding New Tests

### Unit Test Pattern

```rust
// At the end of your module file:
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_my_function() {
        let result = my_function("input");
        assert_eq!(result, expected_value);
    }
}
```

### Harness Test Pattern

```text
fn tests_my_category() -> CategoryResult {
    println!("\n{}", bold(&cyan("▶ My Category")));
    let mut results = Vec::new();

    results.push(run_test("test description", || {
        // test logic here
        assert_test!(condition, "failure message");
        Ok(())
    }));

    CategoryResult { name: "my_category".to_string(), results }
}
```

Then register in `all_categories()`:
```text
("my_category", tests_my_category),
```

## FreshContext & Knowledge Tests (v37)

### FreshContext Mode Tests (16 tests in `src/assistant.rs`)

| Test | What it verifies |
|------|-----------------|
| `test_context_mode_default_is_conversation` | Default mode = Conversation |
| `test_context_mode_set_and_get` | Getter/setter roundtrip |
| `test_fresh_context_preserves_conversation_history` | History preserved when switching modes |
| `test_fresh_context_only_last_message` | Only last message sent in FreshContext |
| `test_fresh_context_more_tokens_available` | More tokens available vs Conversation mode |
| `test_memory_disabled_by_default` | MemoryManager is None by default |
| `test_memory_enable_disable` | Enable/disable roundtrip |
| `test_build_memory_context_empty_when_disabled` | Empty string when no memory |
| `test_build_memory_context_with_memories` | Non-empty context with stored facts |
| `test_fresh_context_status_ineffective_without_rag` | No RAG = Ineffective + 3 warnings |
| `test_fresh_context_status_limited_with_rag_only` | RAG only = Limited |
| `test_fresh_context_status_good_with_rag_and_memory` | RAG + Memory = Good |
| `test_fresh_context_status_optimal` | RAG + Graph + Memory = Optimal, 0 warnings |
| `test_fresh_context_warning_display` | Display impl correctness |

### MCP Knowledge Tools Tests (4 tests in `src/mcp_protocol/tests.rs`)

| Test | What it verifies |
|------|-----------------|
| `test_knowledge_tools_registration_without_graph` | 2 tools registered without graph, 0 graph tools |
| `test_knowledge_tools_search_invocation` | `tools/call` search returns results from indexed docs |
| `test_knowledge_tools_annotations` | readOnlyHint=true, destructiveHint=false |
| `test_knowledge_tools_list_sources` | list_knowledge_sources returns indexed sources |

All FreshContext advisor tests require feature `rag`. Memory tests work with default features.

---

## CI Integration

```bash
# Run all tests with exit code reporting
cargo test -p ai_assistant --lib 2>&1 && \
cargo run --bin ai_test_harness -- --all --no-color
```

The harness exits with code 1 if any test fails, making it suitable for CI pipelines.

---

## Test Count History

| Version | Total Tests | Delta | Date |
|---------|------------|-------|------|
| v2 | 2,510 | — | 2026-02-21 |
| v3 | 2,731 | +221 | 2026-02-22 |
| v4 | 3,401 | +670 | 2026-02-22 |
| v5 | 3,907 | +506 | 2026-02-23 |
| v6 | 4,449 | +542 | 2026-02-23 |
| v7 | 4,687 | +238 | 2026-02-23 |
| v8 | 4,882 | +195 | 2026-02-24 |
| v9 | 5,034 | +152 | 2026-02-24 |
| v10 | 5,091 | +57 | 2026-02-24 |
| v11 | 5,156 | +65 | 2026-02-24 |
| v12 | 5,350 | +194 | 2026-02-25 |
| v13 | 5,390 | +40 | 2026-02-25 |
| v14 | 5,509 | +119 | 2026-02-26 |
| v15 | 5,603 | +94 | 2026-02-26 |
| v16 | 5,636 | +33 | 2026-02-26 |
| v17 | 5,664 | +28 | 2026-02-27 |
| v18 | 5,707 | +43 | 2026-02-27 |
| v19 | 5,731 | +24 | 2026-02-28 |
| v20 | 5,848 | +117 | 2026-02-28 |
| v21 | 5,963 | +115 | 2026-02-28 |
| v22 | 5,963 | +0 | 2026-02-28 |
| v23 | 5,963 | +0 | 2026-02-28 |
| v24 | 5,963 | +0 | 2026-02-28 |
| v25 | 6,061 | +98 | 2026-02-28 |
| v26 | 6,094 | +33 | 2026-03-01 |
| v27 | 6,316 | +222 | 2026-03-04 |
| v28 | 6,401 | +85 | 2026-03-04 |
| v28+butler-advisor | 6,417 | +16 | 2026-03-04 |
| v36 (GUI Pro) | 7,066 | +649 | 2026-03-14 |
| v37 (FreshContext+MCP+Memory) | 4,892+ | — | 2026-03-14 |
| v38 (Resilience Engineering) | 5,002 | +110 | 2026-03-15 |
| v39 (API Stability Hardening) | 6,864 | +1,827 | 2026-03-15 |
| v40 (Testing & Debugging Infrastructure) | 6,864 | +0 | 2026-03-15 |
| v47 (Distributed Log Correlation) | 6,887 | +23 | 2026-03-20 |
| v48 (Cache Policies Audit) | 6,893 | +6 | 2026-03-21 |
| v49 (Distributed Systems Hardening) | 6,901 | +8 | 2026-03-21 |
| v50 (Distributed MapReduce) | 6,920 | +19 | 2026-03-21 |
| v51 (Store Limits Hardening) | 6,928 | +8 | 2026-03-21 |
| v52 (Consolidation) | 6,950 | +22 | 2026-03-21 |
| v53 (Block D + SearchProviders + GUI) | 6,950 | +0 | 2026-03-22 |
| v54 (Block D final + MemoryManager + send_message_with_rag) | 6,930 | -20 | 2026-03-22 |
| v55 (Adaptive Context Budget Allocator) | 6,957 | +27 | 2026-03-23 |
| v56 (Voice/Audio Enhancement) | 6,968 | +11 | 2026-03-23 |
| v57 (Agent Interruption + KnowledgeWatcher) | 6,985 | +17 | 2026-03-23 |
| v58 (StorageContext + persistence) | 6,992 | +7 | 2026-03-23 |
| v59 (Security Hardening) | 7,019 | +27 | 2026-03-24 |
| v60 (Semantic Dedup + Distributed RAG + P2P Security) | 7,052 | +33 | 2026-03-25 |
| v61 (Browser Policy + MCP Security) | 7,069 | +17 | 2026-03-25 |
| v62 (Agent Methodology + RateLimit + Cancellation) | 7,091 | +22 | 2026-03-26 |
| v63 (MCP Task Tools + Home Automation) | 7,113 | +22 | 2026-03-26 |
| v64 (Universal Events + MQTT + OpenHAB + CoAP + IoT) | 7,179 | +66 | 2026-03-26 |
| v66 (Topic-Aware RAG Relevance) | 7,198 | +19 | 2026-03-26 |
| v67 (Audio Pipeline + Voice Cloning + Agent Mode) | 7,387 | +42 | 2026-03-27 |
| v68 (LLM-Enhanced Pipeline — 17 modules) | 7,387 | +69 | 2026-03-31 |
| v69 (Enhanced Heuristics + LLM Optimization) | 7,387 | +24 | 2026-03-31 |
| v70 (ai_setup CLI + GUI — Config & Node Management) | 7,387 | +13 | 2026-04-01 |
| v71 (ai_optimize — ML Configuration Optimizer) | 7,387 | +23 | 2026-04-01 |
| v73 (GPU Sharing Network — PiiTokenizer, credits, pricing, collusion, protocol) | 7,387 | +52 | 2026-04-03 |
| v74 (CI Improvements + ContextBudgetAllocator Integration) | 7,469 | +82 | 2026-04-09 |

> **Note on v37 count**: Test count reflects current `--lib` run. Some tests from v28-v36 were
> in integration tests or feature combinations not included in the standard lib test run.
> The project maintains 6,901 verified passing lib tests with 0 failures.
>
> **Note on v40-v41 count**: V40 adds 15 scored precision tests and harness infrastructure.
> V41 adds 47 functional + 8 precision tests across 3 new graph quality categories.
> These run as harness runtime tests (not `#[test]`), so the lib test count remains 6,901.
> The harness now runs 39 precision tests in addition to its ~483 functional tests.

### V38 — New Resilience Test Modules

| Module | File | Tests | Feature |
|--------|------|-------|---------|
| Bulkhead pattern | `src/bulkhead.rs` | ~18 | always |
| Adaptive timeout | `src/adaptive_timeout.rs` | ~15 | always |
| Load shedding | `src/load_shedding.rs` | ~15 | always |
| Fault injection | `src/fault_injection.rs` | ~20 | `chaos-testing` |
| Dead letter queue (enhanced) | `src/message_queue.rs` | ~12 | always |
| WebSocket auto-reconnect | `src/websocket_streaming.rs` | ~12 | always |
| SSE auto-reconnect | `src/resumable_streaming.rs` | ~10 | always |

Run chaos-testing tests: `cargo test --features "full,chaos-testing" --lib -- fault_injection`

### V41 — Graph Quality Test Categories

| Category | Tests | Feature | Content |
|----------|-------|---------|---------|
| `graph_quality` | 21 | `rag` | KnowledgeGraph structural quality (PageRank, shortest path, components, degree centrality, all_paths, orphan detection, density) |
| `multi_layer_graph` | 16 | always | MultiLayerGraph quality (CRUD, contradictions, cross-layer inference, clustering, diff/merge, unified view) |
| `agent_graph_quality` | 10 | always | AgentGraph quality (topological sort, cycle detection, DOT/Mermaid/JSON export, critical path, bottlenecks, utilization) |

**Precision tests** (8 new scored tests):
- PageRank convergence precision (>= 0.90)
- Connected components accuracy (>= 1.00)
- Shortest path optimality (>= 0.90)
- MultiLayer contradiction rate (>= 0.80)
- Cross-layer inference recall (>= 0.80)
- Unified view completeness (>= 0.90)
- Topological sort correctness (>= 1.00)
- Cluster cohesion accuracy (>= 0.80)

Run graph quality tests:
```bash
cargo run --bin ai_test_harness --features full -- --category=graph_quality --verbose
cargo run --bin ai_test_harness --features full -- --category=multi_layer_graph --verbose
cargo run --bin ai_test_harness --features full -- --category=agent_graph_quality --verbose
cargo run --bin ai_test_harness --features full -- --category=precision --filter=PageRank --verbose
```

### V42 — Consolidation Fixes

| Fix | Description |
|-----|-------------|
| `ChunkingConfig::validated()` | Prevents overflow in `target_tokens * 4`, enforces min < target < max, overlap < target |
| `MockHttpServer` readiness | AtomicBool startup signal + 500ms polling in `last_request()` |
| Flaky test fixes | `test_mock_server_post_streaming` and `test_otlp_exporter_flush_with_mock` — race condition resolved |

**Pending**: Minimal build (`--no-default-features`) has 66 feature-gate errors across 6 files.

### V43 — Fallback & Resilience Tests

| Category | Tests | Content |
|----------|-------|---------|
| `fallback_resilience` | 18 | Reference resolver (extraction, ordinals EN+ES, cardinals, out-of-bounds, fallback chain, fast-skip, disambiguation), guardrail panic safety, graph degradation, ChunkingConfig validation, memory search, context truncation |

Run fallback tests:
```bash
cargo run --bin ai_test_harness --features full -- --category=fallback_resilience --verbose
```

### V43 Conversation Quality Tests (Ollama-gated)

| Category | Tests | Content |
|----------|-------|---------|
| `conversation_quality` | 8 scored | Multi-turn reference resolution, list disambiguation, FreshContext context estimation, memory persistence, graph entity linking, vague reference resolution, DiskSpillBuffer overflow, session recovery multi-format |

Run conversation quality tests (requires Ollama running on localhost:11434):
```bash
cargo run --bin ai_test_harness --features full -- --category=conversation_quality --verbose
```
