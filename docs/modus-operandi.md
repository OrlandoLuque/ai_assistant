# Modus Operandi — ai_assistant (project-specific addendum)

This file extends the general modus operandi in Claude Code memory.
It contains ONLY project-specific rules, state, and patterns.

## How to continue after a session saturates

When starting a new session, say:
```
Continúa con el desarrollo del proyecto. Lee docs/modus-operandi.md y la cabecera del CHANGELOG.md para saber dónde estamos.
```

**Not** «el último `docs/IMPROVEMENTS_V*.md`»: that series stopped at V167 (0.2.119) and
everything since lives in `CHANGELOG.md`, so the highest-numbered file describes March 2026,
not today. The list below is history for the same reason — it is not maintained past V167.

## Current state (updated 2026-03-15 — history; see CHANGELOG.md for anything after V167)

- **Roadmap v1–v10**: ALL COMPLETE
- **Roadmap v11–v37**: ALL COMPLETE (v35 partial — Blocks E+G1+I done, B-D-F-G2-G3-H pending)
- **V38**: COMPLETE — Resilience Engineering (Bulkhead, Adaptive Timeouts, Load Shedding, Chaos Engineering, Enhanced DLQ, WS/SSE Auto-Reconnect)
- **V39**: COMPLETE — API Stability Hardening (#[non_exhaustive] on 454 enums + 246 structs, Default/new() constructors, trait stability docs)
- **V40**: COMPLETE — Testing & Debugging Infrastructure (harness scoring, 15 precision tests, 9 CLI flags, regression detection, REPL /test /bench /precision commands)
- **V41**: COMPLETE — Graph Quality Testing (21 KG structural + 16 multi-layer + 10 agent graph + 8 precision = 55 tests across 3 new categories)
- **V42**: IN PROGRESS — Consolidation & Production Readiness (thinking analysis of 6,730 blocks across 40+ sessions, 17/36 items verified already resolved, SmartChunker bounds + MockHttpServer fixes done, 22 items pending)
- **V43**: COMPLETE — FreshContext Total Integration + Fallback Chains (KG in core, overflow truncation, ReferenceResolver bilingüe EN+ES, auto-list tracking, guardrail catch_unwind, SQLite WAL mode, 18 fallback tests, UnifiedDb persistence + schema versioning + write-through sessions + memory store, DiskSpillBuffer, session recovery, 8 conversation quality scored tests)
- **V44**: COMPLETE — Procedural Memory Integration (ProceduralStore wired into conversation pipeline, WORKFLOW GUIDELINES injection, outcome tracking, CRUD API, 10 tests)
- **V45**: COMPLETE — Procedure Import/Export/Defaults + Multi-User Isolation (6 builtin procedures, versioned ProcedureExport, merge/replace import, UserScope classification, per-user session filtering, concepts 192-193)
- **V46**: ai_assistant_core v0.2.0 — Provider Service Mode (serve as OpenAI-compatible proxy, NAT traversal STUN/UPnP/NAT-PMP, ai_serve binary, published to crates.io)
- **V47**: COMPLETE — Distributed Log Correlation (TraceContext propagation, LogCollector buffer+merge, DistributedLogEntry, export JSON/Text/CSV, concepts 194-195, 13 tests)
- **V48**: COMPLETE — Cache Policies Audit (DHT max_entries/bytes/LRU/pinned/invalidation, EntityStore max 5K, Context cache cap 500, SearchCache/ResponseCache FIFO→LRU, EmbeddingCache memory limit, CompressedCache max 5K)
- **V49**: COMPLETE — Distributed Systems Hardening (DhtValue version auto-increment, replica tracking, NodeCapabilities catalog, FailureClassification temp/permanent, hinted handoff wired, reputation routing, NAT traversal integration)
- **V50**: COMPLETE — Distributed MapReduce (MapWorkerRegistry for closure serialization, execute_distributed_with_results, local+remote chunk splitting, self-as-worker, fallback to local, concept 198, 6 tests)
- **V51**: COMPLETE — Store Limits Hardening (A2A TaskStore max 10K evict completed-first, consolidation FactStore max 5K evict lowest-confidence, entities FactStore enforce 10K evict lowest-reinforcement, LWWMap optional max_entries evict oldest, push_configs max 5K, 8 tests)
- **V52**: COMPLETE — Consolidation & Production Readiness (HTTP log endpoints, JUnit XML/TAP harness export, Block B+F source renames complete (zero aliases), Block C container backend trait, Block G2 EntityStore generalization (query/embedding/TTL), Block G3 PlanStore persistence, Block H MCP agent management tools, 22 tests)
- **V53**: COMPLETE — Block D audit (deprecated tool_use+function_calling, unified_tools canonical), 4 SearchProviders (Google, Bing, SerpAPI, Tavily), web search in GUI, clippy clean
- **V54**: COMPLETE — Block D final (deleted tool_use.rs+function_calling.rs, -1423 LOC), MemoryManager in both context modes, send_message_with_rag(), diagrama flujo 7 corregido
- **V55**: COMPLETE — Adaptive Context Budget Allocator (ContextItem/ContextSource/ContextBudgetAllocator, score-based allocation, extractive compression RECOMP-style, LlmCompressor trait with domain filtering, StrategyBandit UCB1, RagTierDefinition shareable + TierStore import/export, 27 tests)
- **V56**: COMPLETE — Voice/Audio Enhancement (EmotionDetector trait, EmotionState, KeywordEmotionDetector, ExpressiveOpenAiTtsProvider, ElevenLabsProvider, VoiceCodec trait, empathetic loop wiring, diagram 25)
- **V57**: COMPLETE — Agent Interruption & Safety (ToolSafetyProfile, SnapshotStore cross-platform rollback, RollbackStrategy Snapshot/Git 5 modes, KnowledgeWatcher auto-reindex, ToolCallRecord saga tracking)
- **V58**: COMPLETE — StorageContext unified persistence (save_json/load_json atomic, DirtyFlags, drain_writes(), StrategyBandit + RagTierStore persistence)
- **V59**: COMPLETE — Security Hardening (6 concrete vulnerability fixes, ConfigLock, IntegrityChecker, SecurityAlertManager, LearningFreezeConfig, 256-vector audit)
- **V60**: COMPLETE — Semantic Dedup (3-level with batched fusion), Distributed RAG (DocumentScope, SharedChunkMeta, TTL/refresh), ICE NAT types, P2P Security (TrustLevel, MessageAuthorization, PeerAccessControl), concepts 210-217
- **V61**: COMPLETE — BrowserPolicy (URL validation, JS permission levels, SSRF, 16 dangerous patterns, 14 tool permission categories), concepts 218-219
- **V62**: COMPLETE — Agent Methodology (AgentMethodology, WorkflowProtocol 6 phases, ReviewTriggers 8 conditions, QualityGate, 4 presets, wired into AutonomousAgent), RateLimitStrategy (4 strategies, patient preset), RagFeatures +5 new fields (semantic_dedup_fusion, distributed_search, context_budget_allocation, fresh_context, emotion_aware), cancellation propagation (partial response save, HTTP endpoint cancel, CancelTask/CancelAck P2P, MapReduceJob.cancel(), DistributedRagConfig timeout), concepts 220-221
- **V63**: COMPLETE — MCP Task Tools (8 tools: CRUD + soft-delete rollback + FTS5 search, SQLite migration V5), MCP Home Automation (10 tools: lights/switches/climate/scenes/automations, HomeBackend trait, HomeAssistantBackend, SSRF protection, input validation), concepts 225-226
- **V64**: COMPLETE — Universal Event System (8 source types, EventSourceManager, prompt template rendering), MQTT Backend (Zigbee2MQTT/Tasmota/HA Discovery, DeviceRegistry, rate limiting), OpenHAB Backend (REST API), CoAP Backend (UDP, RFC 7252, retransmission), Custom IoT Devices (ThresholdAlerts, StateSource/CommandTarget), mDNS Discovery, 51 attack vectors identified, concepts 227-233
- **V65**: COMPLETE — Model-Aware Tokenization (TokenPrecision enum, TiktokenCounter cfg-gated, ProviderTokenCounter fallback chain, dynamic reserve 10-20%, model-aware budget allocation in assistant.rs), feature flag `precise-tokens`
- **V66**: COMPLETE — Topic-Aware RAG Relevance (TopicMatcher Jaccard, autocut score gap, LLM topic classifier, Self-Query filter extraction, ChunkRAG sub-chunk granular scoring, 5 new RagFeatures 33→38, Butler RAG warnings, 12 attack vectors), concept 235
- **V67**: COMPLETE — Audio Filter Pipeline + Voice Transform Pipeline + Agent Mode (audio_filter.rs effects chain + SpeakerDiarizer, voice_agent wiring to real STT/TTS/emotion providers, VoiceCloneProvider + ElevenLabs/XTTS, AudioModelRegistry, ai_virtual_mic GUI binary 5 modes incl. Agent with AiAssistant/RAG integration + name addressing + wait-for-silence + diarization, 8 MCP voice tools, Discord AI preset, config persistence, 12 attack vectors, 42 new tests)
- **V68**: COMPLETE — LLM-Enhanced Pipeline (17 modules with optional LLM enhancement: conversation compaction, entity extraction, intent classification, query expansion, response quality, topic detection, auto-model selection, guardrail evaluation, RAG tier auto-selection, document chunking, KG enrichment, procedural evolution, speaker intent, home automation intent, agent task decomposition, sentiment trend, multi-agent consensus + LlmEnhancer trait + MockLlm + MockSpeechProvider)
- **V69**: COMPLETE — Enhanced Heuristics + LLM Pipeline Optimization (CachedLlmEnhancer, progressive enhancement, cost tracking, prompt batching, few-shot examples, multilingual entity/intent/emotion ES, emoji/CAPS/negation detection, opinion+chitchat intents, embedding-based topic clustering)
- **V70**: COMPLETE — ai_setup: Configuration & Node Management (setup module with 5 sub-modules, CLI binary with 14 subcommands, GUI binary with 6 tabs, init wizard, Docker management, hot-reload config, backup/restore, prerequisite detection/install)
- **V71**: COMPLETE — ai_optimize: ML Configuration Optimizer (ablation + Bayesian + bandit)
- **V73**: COMPLETE — GPU Sharing Network (PiiTokenizer, credit system, dynamic pricing, collusion detection, compute proof, gpu_sharing protocol, ai_gpu_share binary)
- **V73 Wiring Audit**: COMPLETE — Full wiring audit (MCP home tools registered, Docker feature gate fixed, GPU sharing integrated with credit/pricing/collusion subsystems, LLM enhancer hook in AiAssistant, setup re-exports, PiiTokenizer auto-enabled for cloud)
- **V74**: COMPLETE — CI Improvements + ContextBudgetAllocator Full Integration (CI: env vars, feature-matrix 19→36, cargo audit, integration tests, binary compilation, coverage fix; Allocator: ContextBudgetConfig, ScoringMode 4 modes, intent-based scoring, graph as ContextItem, StrategyBandit in production, LlmEnhancerCompressor bridge, RagFeatures scoring mode)
- **Latest**: V74 — CI + ContextBudgetAllocator Integration (COMPLETE)
- **Test count**: 7,469 lib tests (0 failures) + 39 harness precision + 18 fallback resilience + 8 conversation quality scored tests
- **Source files**: 360 .rs files, ~410K LOC
- **Feature flags**: 60 (+1: gpu-sharing)
- **Feature flags**: 59 (+4: home-automation, coap, precise-tokens, audio-io)
- **Status**: Experimental — compiles and passes tests, but not validated in production
- **Website**: Separated to `ai_assistant-website` repo (GitHub Pages ready)
- **License**: PolyForm Noncommercial 1.0.0
- **Domain**: ai-assistant.runawaybrains.com (CNAME configured)

## Project-specific patterns

### lib.rs module organization
Modules are organized by feature gate. Core modules are always available, optional modules
behind `#[cfg(feature = "...")]`. See lib.rs header comments for the full list.

### Feature flag rules
- `dep:X` prefix: if ANY feature uses `dep:X`, ALL must use `dep:X` (never mix)
- `full` feature includes lightweight features only
- Heavy features (`distributed-network`, `autonomous`, `p2p`, `containers`, `audio`, etc.) are opt-in
- See README.md for the complete feature flags table

### Async pattern
Uses `Pin<Box<dyn Future<Output = T> + Send + '_>>` — NOT `async-trait` crate.

### Name collision pattern
When re-exporting types that conflict across modules, use `as` aliases in lib.rs:
```text
pub use module_a::Foo as ModuleAFoo;
pub use module_b::Foo as ModuleBFoo;
```
See MEMORY.md for the full list of resolved name collisions.

### Wiring checklist (after implementing a new module or type)
1. Add `pub mod <new_module>;` in lib.rs under the correct feature gate section
2. Add `pub use <new_module>::{Type1, Type2, ...};` re-exports (check for name collisions)
3. **Review ALL existing code that could use the new functionality** — don't just export it, wire it into every place where it's useful:
   - `assistant.rs` — if it affects the main user-facing API
   - `server.rs` / `server_axum.rs` — if it should be exposed via HTTP
   - `mcp_protocol/` — if it should be an MCP tool
   - GUI modules — if it has user-visible state
   - Other modules that handle related concerns (e.g., new persistence → wire into session management, new fallback → wire into error paths)
4. Run compile check
5. Run tests
6. Run clippy

### Documentation files to update per phase
- `docs/GUIDE.md` — add numbered sections at end
- `docs/AGENT_SYSTEM_DESIGN.md` — add numbered sections at end
- `docs/TESTING.md` — update test count
- `docs/CONCEPTS.md` — add concept explanations
- `docs/IMPROVEMENTS_V*.md` — mark items HECHO/PARCIAL
- **HTML docs** are in separate `ai_assistant-website` repo

## Verification rules learned the hard way

Every rule below has a **case** attached, and that is deliberate: a rule without its corpse
reads as advice and gets skipped. They are grouped by the question they answer.

### A. Before believing a green suite

1. **Mutate before trusting a green.** A passing test suite says the tests pass, not that they
   *discriminate*. `scripts/mutate.py --spec scripts/mutations/<module>.toml` runs the declared
   mutations; `--dry-run` checks the specs still match the code without compiling anything (it
   runs in CI); `--self-test` proves `--dry-run` actually fails on drift.
2. **A surviving mutation means one of three things, and they need different actions:** no test
   covers the invariant (**add the test**), the mutated code is redundant (**delete the code**),
   or the mutation is behaviourally equivalent (**record why**). *Case: the `''` escape handling
   in the SQLite engine was inert code — protecting it with a test would have preserved
   something that should have gone.*
3. **If a mutation's pattern appears N times, that is N mutations** — one per site, with a verdict
   per site. *Case (V355): mutating both copies of the numeric-insert path at once reported
   "killed", hiding that the `Real` branch had no test at all, so `10.5, -, 30` still produced a
   wrong `AVG`.* Always set `occurrences` so the script refuses to run when the count disagrees.
4. **A test name that promises more than its assertion is the same defect with a green tick.**
   *Case: `the_configured_timeout_reaches_the_agent` only checked that the struct remembered the
   number. Killing that mutation required measuring the clock — 10.0019 s without the timeout.*
5. **"The test passes" is not "the test discriminates."** *Case: `SELECT 1 -- ;` passed for the
   wrong reason — the `;` was last, so both the correct and the broken version answered the same.*
6. **Route the test through the path that actually breaks.** Before believing a new test, revert
   the fix and check the test fails. *Case (V366): a `mutate.py` defect lived in `apply_one`,
   which decoded raw bytes; the first test for it went through `--dry-run`, whose `read_text()`
   already normalised newlines. The test passed with the bug present and absent — and a test that
   cannot fail reads as coverage.*
7. **After killing a mutation run, `git diff` before anything else.** The script restores in a
   `finally`, and a `finally` does not survive a SIGTERM. *Case (V365): a run killed by the tool
   timeout left mutation M8 applied in the working tree, so the next commit would have shipped a
   mutation as real code — silently changing which text gets indexed.*
8. **A mutation spec's `before` is coupled to the formatter.** `cargo fmt` reflowing a line turns
   a mutation into `NOT_APPLIED`, which tests nothing. *Case (V365/V366): the same spec scored
   8/8 and then 6/8 across a `cargo fmt`, and worse, `--dry-run` reported all eight fine because
   it read the file with different newline handling than the real run. Re-run `--dry-run` **after**
   `cargo fmt`, not before.*
9. **When the pre-flight says "says 1, file has N", go read the other N-1 sites.** The mismatch
   is the finding; narrowing the anchor to make it pass is the wrong reflex, and only correct
   after confirming the other sites are guarded. *Case (V388): writing one mutation for
   `ToolResult::from_unified`, the same `success: false` / `output: String::new()` pair turned out
   to appear **4** times -- the bridge plus the three failure paths of
   `tool_calling::ToolRegistry::execute`, and **none of those three had a test**. Every test in
   the module asserted `result.success`, the happy path, in the registry `agentic_loop` and
   `model_integration` use.* And when adding the missing failure tests, add the **positive** one
   too: three failure tests alone also pass on a thing that reports everything as a failure.

6b. **A replaceable closure is not an injection point if it replaces the rule you want to test.**
    *Case (V441): `HealthChecker::with_check_fn` takes a closure and substitutes the **whole**
    check, so a test using it never reaches this module's own rule --- that a 4xx counts as
    HEALTHY, because what a health probe measures is that the server answers. That rule shipped
    untested for as long as the module existed, not through carelessness but because the only
    available mechanism replaced it along with everything else.* Inject the **collaborator**
    (`Arc<dyn HttpClient>`), not the decision.

6c. **A selector that matches nothing must fail, never report success.** *Case (V440):
    `mutate.py --only M22,M23` printed "0 of 0 mutations behaved as the spec says" and exited
    zero. Two bugs in one line --- the flag was `action="append"`, so the comma list arrived as
    a single id, and selecting nothing was not an error.* A gate that answers a question nobody
    asked is worse than a gate that is absent, because its OK gets quoted.

### B. Claims, documentation and gates

6. **No claim about somebody else's code without a test that proves it.** *Case: two confident
   sentences about SQLite (`readonly()` covers `ATTACH`; `prepare` rejects a second statement),
   both false, and a security layer built on one of them.*
7. **A suppression whose written reason is false looks reviewed, so nobody re-reads it.** *Case
   (V356): a RUSTSEC ignore said "no pdf-extract release uses lopdf >= 0.42 yet" — 0.12.1 did.
   The entry's own revisit condition had been met for weeks.* Check the claim, not that a claim
   exists.
8. **Before tightening a gate, find out whether its slack was deliberate.** *Case (V358): raised
   `clippy --lib` to `--lib --tests` believing the `--lib` was an oversight; it exposed **109
   pre-existing errors** (N79) and turned CI red.* If the slack is not argued anywhere, the fix
   is to **write the argument** plus its upgrade condition — not to tighten blindly.
9. **Re-run the gate after touching what the gate watches.** *Case (V359): documented in V358,
   did not re-run the doc-link gate, and the next red was a broken link of mine.*
10. **A capability is not done until a surface calls it.** Five cases in one week
    (`RrfFusion::fuse`, `rag_methods::LlmReranker`, `search_knowledge_hybrid`, `MmrScorer`,
    `reranker::CascadeReranker`). See the closure cycle in N116.
11. **A number in the documentation must carry the command that produces it, and that command
    must be one CI runs.** *Case (V387): the README said "8,991 tests (`cargo test --features
    full --lib`)" in four places. That command yields **7,235**, because the figure came from the
    much wider FEATURES_STD set. Anyone reproducing it concludes the claim is inflated by 1,756 --
    when the real number under the right command is **higher**.* Checked now by
    `check_readme_numbers.py`, comparing feature **sets** and not strings. On its first real run
    it found a second case: the README's own "Run tests" block named a hand-written six-feature
    subset CI never runs, so a reader following the README ran a narrower suite and got a third
    number.
12. **A tool's scope is configuration, and its output does not state it. Ask what it looked at
    before trusting what it said.** *Case (V385): `deny.toml` had `[graph] all-features = false`,
    so `cargo deny` checked **299 of 955** crates -- 656 never examined for licences, bans or
    sources, in a crate with 95 feature flags -- while printing the identical line, `advisories
    ok, bans ok, licenses ok, sources ok`. The narrow configuration is not a weaker green, it is
    the **same** green.* The symptom pointed the wrong way: six suppressed advisories reporting
    `advisory-not-detected` looked like six stale entries and were five live advisories on crates
    nobody was looking at. Related: `cargo-audit` reads the whole lock and `cargo-deny` reads a
    configured graph, so the two do **not** cover the same thing, and a suppression can be
    load-bearing for one and inert for the other.

10b. **A gate that does not run in CI is a gate that lies in peace.** Not "might rot" --- it
    rots, and nobody sees the message it has been printing. *Case (V439): the feature-coverage
    ratchet existed since V313, with its reasons written and its two-way check. It lived in the
    harness battery, which is launched by hand. First run in months: **red, and saying something
    false** --- it accused `tabular-polars` of being uncompiled while a job was testing it,
    because its parser read neither the inline `--features` on `run:` lines nor the Cargo
    feature graph.* The cheap way to silence a gate that cries wolf is to add the name to its
    exclusion list with an invented reason, and then the list asserts "nobody compiles this"
    about something CI builds. **Put the gate in CI the same day you write it, or it is a
    private script.**

10c. **The same number is written in as many spellings as it has sites.** A text sweep for one
    spelling leaves the others, and what is left reads as reviewed. *Case (V442b-V443b): the
    test count lived as `9,096` in 26 places, `9096` without a separator in one, and `9.096`
    with a dot --- the Spanish page --- in three more; and after fixing the four `9,091` in the
    README prose, a fifth survived in the badge URL as `tests-9091`.* Ask the gate, not the
    editor: `check_readme_numbers.py` and `check_website_numbers.py` compare against the tree
    and found every one of them.

10d. **A doctest is the only instrument that answers "can a consumer use this?"** A unit test
    compiles **inside** the crate, where a type is reachable by its module path, so it cannot
    see a missing re-export. The hole is invisible by construction. *Case (V443): widening
    `#[cfg(test)]` to `#[cfg(any(test, feature = "test-utils"))]` makes `MockHttpServer` compile
    --- and it still cannot be **named** from another crate without the `pub use` in `lib.rs`.
    Two changes, and only one of them is visible from in here.* Same family as
    `#[non_exhaustive]` without a constructor: public in name, not in use.

10e. **Run the numbers gates as part of a change, not after pushing it.** A change to
    `Cargo.toml` metadata moves figures that live nowhere near it, and the gates know which.
    *Case (V443, the night's only red CI): declaring one feature made the tree 99 where the
    README said 98, and the same push left a fifth `9091` in the badge URL and a
    `cargo test --features ...` line naming 23 features when CI's set had 24 --- three
    complaints, all of them mine to have found. I ran `check_readme_numbers.py` only after the
    **website** gate objected, which was after the push.* The cost of asking first is seconds:
    ```bash
    python scripts/check_readme_numbers.py && python scripts/check_website_numbers.py ../ai_assistant-website
    ```
    And the same number lives in `docs/CAPABILITIES.md`, which **no gate reads** --- which
    is how `95 features` survived four features being added.

10f. **Run *every* `scripts/check_*.py` before pushing, not the ones the change seems to be
    about.** The previous rule was followed and still produced a red: V446 added one job to
    `ci.yml`, I ran the two numbers gates, fixed the README's `14 automated gates` and the
    website's, and pushed --- and `check_checkers_documented.py` went red in CI because
    `docs/README.md` still said *«All fourteen run in CI»* and its per-gate list was missing the
    new one. **Adding a CI job is itself a numbers change, in three places.** There are 18
    checkers and they cost seconds next to one red run:
    ```bash
    for s in scripts/check_*.py; do python "$s" || echo "FALLO $s"; done
    # las dos `check_website_*` quieren la ruta del repo de la web
    ```

10g. **Do not reason about cross-crate visibility from memory --- two crates and one
    `cargo run` settle it in ten seconds.** *Case (V446): I wrote "a consumer can read the
    default and change NOTHING" into a gate docstring, a CI comment, a CHANGELOG entry and
    `docs/GUIDE.md` before measuring. `#[non_exhaustive]` rejects the struct **expression**
    (`..Default::default()` included) and does **not** stop assigning to a `pub` field of a
    value you own. The claim had to be rewritten in all four places.* What tipped me off was the
    website's own older text, which said the correct thing. The distinction that matters: a type
    with a `Default` and `pub` fields was **awkward** (a `mut` binding, one statement per field,
    no construction in argument position); a type that nothing returns and that has no `Default`
    is **unobtainable**, and there no setter helps. The gate keeps them as separate failing
    classes for that reason.

### C. Features and CI

11. **A superset of features does not substitute for each set CI builds.** Passing on `A` and on
    `A+B` says **nothing** about `B` alone. Enumerate them:
    ```bash
    grep -nE "^\s+run: cargo (test|clippy|check)" .github/workflows/ci.yml
    ```
    That is 19 invocations over five feature sets plus a matrix — including `--test '*'`,
    `--doc` and `FEATURES_NETWORK`, none of which a `FEATURES_STD --lib` run touches.
    *Case (V357): verified `tabular` and `tabular,tabular-polars`, and the red was in
    `FEATURES_MIN`.*
12. **A test that asserts on feature-gated behaviour needs the same gate — and its complement.**
    *Case: a test asserted on what `build_server` reports as absent; with no tabular engine the
    whole block is `cfg`-ed out, so it asserted something no build did.* The complement (without
    the feature, the server must **say so**) is what stops the gate hiding the hole.
13. **Do not theorise about why CI failed — ask it.** The order is
    `gh run view <id> --json jobs` → which job → `--log-failed` → **and then** a theory.
    *Case: found a broken clippy locally, assumed it was CI's, fixed it, still red — that job
    runs `--lib`, which does not compile `#[cfg(test)]`, so it could never have seen what I
    "fixed". A local failure found the same afternoon is a second bug, not evidence.*

13b. **"Compiled by CI" and "exercised by CI" are different questions, and conflating them hides
    behaviour regressions.** A feature reachable only from a `cargo clippy --bin` job compiles
    the library and runs **no test**: a compile error gets caught, a behaviour change does not.
    *Case (V439): `cloud-connectors` reached **57 tests, ten of them about SSRF**, that no job
    ran --- it enters only through `gui-pro`, which is a clippy job.* The ratchet keeps two
    lists for that reason (`UNCOVERED_BACKLOG` / `COMPILED_BUT_NOT_EXERCISED`), each with its
    own failure class. When teaching a gate about the feature graph, check you have not just
    taught it to stop reporting the gap that motivated it.

13c. **Where a feature goes in CI decides whether your test runs.** The matrix runs `--lib`; the
    doctest job runs `--features "$FEATURES_STD" --doc`. *Case (V443): adding `test-utils` to
    the matrix instead of `FEATURES_STD` would have left the new doctest **compiled and never
    executed** --- literally the distinction in 13b, fallen into the day after writing it.*

13d. **Verify with the command CI runs, not an equivalent-looking one.** *Case (V439b): verified
    with `cargo test --bin ai_test_harness` and clippy over the library, and CI runs
    `clippy --features "$FEATURES_STD" --all-targets`, which compiles the harness binary's
    **test** target. One blank line between a doc comment and its constant --- an error under
    `-D warnings` --- that neither of my two commands could see.*

### D. Reading tool output

14. **One `cargo` at a time.** Two processes over the same `target/` produce
    `failed to rename archive file: Acceso denegado (os error 5)`, which reads like a broken test
    and is not one. *Case: a false "3 failures" in `FEATURES_MIN`.*
15. **The output filter must let the failure's NAME through.** Never `tail`, never `head`: save
    the **complete** log to a file and filter by pattern (`FAILED|panicked|failures:`). *Case: a
    `tail -3` lost the name of the flaky test in N122, and a `tail -8` hid a failure block the
    same day.*
16. **When a gate's output does not add up, capture the tool's raw output before obeying it.**
    *Case: the doc-link gate reported 1 broken link when there were 8, and blamed an unrelated
    file.*
17. **Counting a type's name is not counting its use.** *Case: `grep -c ParamSchema` returned 0
    in `browser_tools.rs` because the schemas go through a constructor — nearly wrote that the
    file declared none.*
18. **Never chain `&&` behind a pipe when the exit code is what matters.** A pipeline's status is
    the status of its **last** command, so `gate.py | head -1 && git commit` commits whatever the
    gate said: `head` always succeeds. *Case (V398): `check_readme_numbers.py` correctly refused
    a stale file count, printed FAIL, and the `&&` never saw it — so the commit went out, and the
    `Tests` job of CI went **red** on it.* (This rule first said the mistake was caught "before CI
    did". It was not: run 9892b43 failed on `Check the README's front-page numbers`, and the
    correction landed one commit later. Getting a near-miss wrong in the direction that flatters
    the author is how a rule loses the weight of its case.) Run the gate as its own command and
    read its status, or use `set -o pipefail`. This is rule 15's twin: there the filter hid the
    failure's **name**, here it hid its **exit code**, and both turn a check into decoration.
    *Two more cases, V409, and they matter because **no `&&` was involved** — the reader was a
    human: (a) `cargo check --features gui --bin ai_gui --bin ai_gui-pro | tail -40` reported
    exit 0, so it went into the report as "compiles clean", while cargo had refused to start
    (`target ai_gui-pro requires the features: gui-pro`) and built nothing; (b) three
    supply-chain gates chained as `python gate.py | tail -2` printed plausible text while **two
    of the three were failing** with `EXIT=1`, and the failure was the one saying the new `zip`
    suppressions had no per-entry reason. Both were caught only by re-running as
    `cmd > file; echo "EXIT=$?"`.* So the rule is not just "don't put `&&` after a pipe": **never
    let a pipe stand between a command and its verdict**, whoever is reading. Rules 15 and 18
    were both already written when this happened, which is the part worth remembering — the cost
    was not a missing rule, it was taking the convenient shortcut twice in one night.
19. **A deadline nobody enforces is a comment.** If a policy says "re-check by *date*", something
    has to **fail** on that date. *Case (V401): `deny.toml`'s eight advisory suppressions each
    carried a reason and a re-check trigger, exactly as the policy demands — and six of the dates
    had passed with one re-check recorded between them. The monthly workflow built to force the
    review was not broken: it ran every month from June to October 2026 and opened a tracking
    issue each time, and all five issues were still open.* A nag in the Issues tab of a
    one-developer repository produces no force; a red run does. And re-checking those six found
    **five of the eight written reasons false or naming the wrong cause**, two with a condition
    that could never come true — which is the second half of the lesson: an entry that carries a
    reason *looks* reviewed, so nobody re-reads it. The renewal must **move the deadline**, not
    append a note under an expired one.
20. **Ask the resolved graph, not the declared dependencies.** `cargo metadata` lists what every
    crate *declares*, including optional dependencies that are switched off, so it will happily
    name a crate that has nothing to do with your build. *Case (V401): the quick-xml suppression
    blamed a Linux GUI chain for a crate that `cargo tree --features tabular-polars -e features -i
    quick-xml` shows arriving through `polars` → `object_store` with `cloud` and `http` enabled —
    network XML, not build-time protocol files, which inverted the whole trust argument.* Use
    `cargo tree -e features -i <crate>`; it answers the question actually being asked.

### E. Syntax that leaks between contexts

18. **`[[name]]` belongs to tasks and to the memory directory. In rustdoc `[...]` means a
    symbol**, so a memory link there becomes a broken intra-doc link. And a type reached only
    *indirectly* in code is **not in scope** for a short rustdoc link — use the full path.
    *Case (V359): `[ColumnInfo::is_mixed_numeric]` from `table_tools`, where `ColumnInfo` is only
    ever touched through `TableInfo::columns`.*

## Test commands

```bash
# Standard full test -- this is FEATURES_STD, the set CI runs. It used to be a
# hand-written subset of it (missing local-inference, ffi and tabular), which is
# the V387 defect in the file that teaches how to work here: a command presented
# as "the standard" that compiles fewer tests than CI and so reports a different
# number. Keep it equal to FEATURES_STD in .github/workflows/ci.yml.
cargo test --features "full,autonomous,scheduler,butler,browser,distributed-agents,containers,audio,workflows,prompt-signatures,a2a,voice-agent,media-generation,distillation,constrained-decoding,hitl,webrtc,devtools,eval-suite,chaos-testing,local-inference,ffi,tabular" --lib

# With distributed network
cargo test --features "full,distributed-network" --lib

# P2P only
cargo test --features "full,p2p" --lib -- p2p::

# Quick check (lightweight features only).
#
# The three commands above are DELIBERATELY narrower than FEATURES_STD and so
# report fewer tests -- measured 2026-10-14: 9,030 under FEATURES_STD, 7,252
# under `full` alone, 5,224 under the eight-feature minimum. That is fine for
# focused work and wrong for a figure anyone publishes, which is why
# `check_readme_numbers.py` refuses a test count in the README whose command is
# not one CI runs. It does NOT police this file: an ad-hoc command here is a
# convenience, not a claim, and telling the two apart automatically needs a
# heuristic (V379 measured two and neither separated them).
cargo test --features full --lib

# --- Harness (V40 flags) ---

# Run harness with verbose output
cargo run --bin ai_test_harness -- --all --verbose

# Filter harness tests by name
cargo run --bin ai_test_harness -- --all --filter="security"

# Run precision tests only
cargo run --bin ai_test_harness -- --category=precision --verbose

# Save baseline and compare
cargo run --bin ai_test_harness -- --all --save-baseline baseline.json
cargo run --bin ai_test_harness -- --all --diff baseline.json

# Sort by duration, summary only
cargo run --bin ai_test_harness -- --all --sort=duration --summary-only

# V41: Graph quality categories
cargo run --bin ai_test_harness --features full -- --category=graph_quality --verbose
cargo run --bin ai_test_harness --features full -- --category=multi_layer_graph --verbose
cargo run --bin ai_test_harness --features full -- --category=agent_graph_quality --verbose
```

## Build check

```bash
# Lightweight features
cargo check --features full

# All features
cargo check --features "full,autonomous,scheduler,butler,browser,distributed-agents,distributed-network,containers,audio"
```

## What's next

- **Wire ContextBudgetAllocator into send_message()**: replace hardcoded injection with allocator (task #57)
- **LLM-enhancement de pipeline completo**: 17 módulos identificados para mejora opcional (conversation compaction, entity NER, guardrails, auto-model selection, etc.)
- **Actualizar diagramas de flujo**: reflejar el nuevo pipeline con allocator
- **GitHub publication**: repos ready, domain configured
- **PI registration**: Spain (cultura.gob.es), WIPO PROOF, Safe Creative — PENDING

### Backlog (tareas pendientes no urgentes)

- **Web search en GUI**: Cablear web_search.rs al GUI para que el asistente pueda buscar en internet.
  Ya implementados en web_search.rs: DuckDuckGo (scraping), Brave Search (API), SearXNG (self-hosted).
  Pendiente de implementar como SearchProvider: SerpAPI, Tavily, Google Custom Search API, Bing Web Search API.
  Requiere: UI para configurar el endpoint/API key, integrar resultados como contexto RAG antes de enviar al LLM.
- **Build release + GitHub Release**: Ejecutar `scripts/build_release.ps1`, subir el zip a GitHub Releases, commit + push de toda la documentación Getting Started.

## File map (key files)

| File | Purpose |
|------|---------|
| `src/lib.rs` | Module declarations + re-exports |
| `src/assistant.rs` | AiAssistant — main user-facing struct |
| `src/config.rs` | AiProvider enum + AiConfig |
| `src/providers.rs` | Provider routing (generate_response, streaming) |
| `src/server.rs` | Embedded HTTP server (OpenAI-compatible) |
| `src/server_axum.rs` | Axum-based server (standalone/cluster) |
| `src/agent_definition.rs` | AgentDefinition — declarative agent config (JSON/TOML) |
| `src/agent_wiring.rs` | AgentPool, definition→runtime wiring, supervisor |
| `src/agent_methodology.rs` | AgentMethodology — workflow, reasoning, review triggers, quality gates |
| `src/autonomous_loop.rs` | AutonomousAgent — loop with policy, sandbox, cost tracking, methodology |
| `src/multi_agent.rs` | MultiAgentSession, orchestration strategies |
| `src/memory_service.rs` | Background memory service (episodic, entity, plans) |
| `src/rag.rs` | RAG database (SQLite + FTS5) |
| `src/guardrail_pipeline.rs` | Constitutional AI, PII, toxicity, injection detection |
| `src/mcp_protocol/` | MCP server and client, and the tools the servers offer (`tools/list` gives them) |
| `src/advanced_memory/` | Entity memory, episodic, consolidation |
| `src/prompt_signature/` | DSPy-style optimizable prompts |
| `src/document_parsing/` | PDF, EPUB, DOCX, HTML, etc. |
| `src/advanced_routing.rs` | Bandit algorithms, NFA/DFA routing |
| `src/distributed_network.rs` | QUIC/TLS 1.3, node security, anti-entropy |
| `src/audio_filter.rs` | Audio effects chain, MFCC speaker verification, SpeakerGate |
| `src/audio_model_registry.rs` | Audio model catalog, download, SHA-256 verification |
| `src/mcp_voice_tools.rs` | 8 MCP tools for speaker enrollment + voice cloning |
| `src/bin/ai_virtual_mic.rs` | Real-time voice transform binary (4 modes) |
| `src/pii_tokenizer.rs` | Reversible PII masking (mask/unmask) |
| `src/credit_system.rs` | Credit economy (escrow, maturity, epochs, pool) |
| `src/dynamic_pricing.rs` | Load/idle/market-aware auto-pricing |
| `src/collusion_detection.rs` | Transaction graph fraud analysis |
| `src/gpu_sharing.rs` | GPU sharing protocol (receipts, routing, challenges) |
| `src/config_optimizer.rs` | ML config optimization (ablation, Bayesian, bandit) |
| `src/bin/ai_gpu_share.rs` | GPU sharing network binary |
| `src/bin/ai_optimize.rs` | Configuration optimizer binary |
| `src/bin/ai_setup.rs` | Setup/management CLI |
| `src/bin/ai_setup_gui.rs` | Setup/management GUI |
| `Cargo.toml` | Feature flags + dependencies |
| `src/unified_persistence.rs` | UnifiedDb, SqliteSessionStore, SqliteMemoryStore |
| `docs/IMPROVEMENTS_V43.md` | V43 — FreshContext + Fallback Chains |
| `docs/IMPROVEMENTS_V44.md` | V44 — Procedural Memory Integration |
| `docs/IMPROVEMENTS_V48.md` | V48 — Cache Policies Audit |
| `docs/IMPROVEMENTS_V49.md` | V49 — Distributed Systems Hardening |
| `docs/IMPROVEMENTS_V50.md` | V50 — Distributed MapReduce |
| `docs/IMPROVEMENTS_V52.md` | V52 — Consolidation & Production Readiness |
| `docs/IMPROVEMENTS_V62.md` | V62 — Agent Methodology |
| `README.md` | Project overview for GitHub |

## Repository structure

| Repo | Content |
|------|---------|
| `ai_assistant` (this) | Rust crate source code + dev docs (full project, PolyForm Noncommercial) |
| `ai_assistant_core` | **Separate crate** — lightweight LLM client (MIT/Apache-2.0). Path: `_varios/_dev/ai_assistant_core` |
| `ai_assistant-website` | Landing page + interactive HTML docs (GitHub Pages) |

## Disk space

Cargo never deletes what it built for another version or another set of features. `python scripts/build_space.py` cleans what it built of this crate when that passes 60 GB or the disk has less than 50 GB free, and fails if there is still no room, so it can go before a build. To have it run by itself, add this to `.git/hooks/post-commit`:

```sh
if [ -f scripts/build_space.py ] && [ -d target ]; then
    (python scripts/build_space.py >> target/build_space.log 2>&1 &)
fi
```

For a run that compiles many combinations once, such as the whole battery, `CARGO_INCREMENTAL=0` keeps most of it from being written. For everyday changes leave the cache on: with it the tests compile in 22 s after a small change, and in 70 s without it (measured 2027-01-01).
