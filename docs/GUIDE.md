# AI Assistant Crate - Complete Feature Guide

This guide covers every feature in the `ai_assistant` crate. Each section explains **what** the concept is, **why** it matters, and **how** it works here with code examples.

---

## Table of Contents

1. [Providers](#1-providers)
2. [Streaming](#2-streaming)
3. [Synchronous Generation](#3-synchronous-generation)
4. [Sessions](#4-sessions)
5. [Context Window](#5-context-window)
6. [Preference Extraction](#6-preference-extraction)
7. [RAG (Retrieval-Augmented Generation)](#7-rag-retrieval-augmented-generation)
8. [Multi-User Support](#8-multi-user-support)
9. [Notes System](#9-notes-system)
10. [Analysis Tools](#10-analysis-tools)
11. [Security Features](#11-security-features)
12. [Performance Features](#12-performance-features)
13. [Decision Trees](#13-decision-trees)
14. [Tool Use / Tool Registry](#14-tool-use--tool-registry)
15. [Function Calling (OpenAI-compatible)](#15-function-calling-openai-compatible)
16. [Agent Framework](#16-agent-framework)
17. [Plugins](#17-plugins)
18. [Persistence & Export](#18-persistence--export)
19. [Vision & Multimodal](#19-vision--multimodal)
20. [Structured Output](#20-structured-output)
21. [Model Profiles](#21-model-profiles)
22. [Prompt Templates](#22-prompt-templates)
23. [Model Routing](#23-model-routing)
24. [Cost Estimation](#24-cost-estimation)
25. [Response Caching](#25-response-caching)
26. [Conversation Memory](#26-conversation-memory)
27. [Embedding Cache](#27-embedding-cache)
28. [Streaming Metrics](#28-streaming-metrics)
29. [Retry & Circuit Breaker](#29-retry--circuit-breaker)
30. [Diff Viewer](#30-diff-viewer)
31. [Advanced LLM Techniques](#31-advanced-llm-techniques)
32. [Security & Privacy (Advanced)](#32-security--privacy-advanced)
33. [Quality & Reliability](#33-quality--reliability)
34. [Internationalization](#34-internationalization)
35. [Benchmarking](#35-benchmarking)
36. [Provider Discovery](#36-provider-discovery)
37. [egui Widgets](#37-egui-widgets)
38. [Monitoring](#38-monitoring)
39. [Adaptive Thinking](#39-adaptive-thinking)
40. [Provider Failover](#40-provider-failover)
41. [Retry with Backoff](#41-retry-with-backoff)
42. [Conversation Compaction](#42-conversation-compaction)
43. [API Key Rotation](#43-api-key-rotation)
44. [Context Size Cache](#44-context-size-cache)
45. [Journal Sessions (JSONL)](#45-journal-sessions-jsonl)
46. [Encrypted Sessions](#46-encrypted-sessions)
47. [Binary Storage](#47-binary-storage)
48. [Log Redaction](#48-log-redaction)
49. [HTTP Client Abstraction](#49-http-client-abstraction)
50. [Vector Database Backends](#50-vector-database-backends)
51. [Distributed Computing](#51-distributed-computing)
52. [Distributed Networking](#52-distributed-networking)
53. [Autonomous Agents](#53-autonomous-agents)
54. [Knowledge Graphs](#54-knowledge-graphs)
55. [Multi-Layer Knowledge Graphs](#55-multi-layer-knowledge-graphs)
56. [Document Parsing](#56-document-parsing)
57. [Feed Monitor](#57-feed-monitor)
58. [Content Versioning](#58-content-versioning)
59. [P2P Networking](#59-p2p-networking)
60. [WebSocket Streaming](#60-websocket-streaming)
61. [MCP Protocol](#61-mcp-protocol)
62. [HTTP API Server](#62-http-api-server)
63. [Event System](#63-event-system)
64. [Content Encryption](#64-content-encryption)
65. [Access Control](#65-access-control)
66. [Request Signing](#66-request-signing)
67. [Request Queue](#67-request-queue)
68. [Webhooks](#68-webhooks)
69. [Model Ensemble](#69-model-ensemble)
70. [Prompt Optimizer](#70-prompt-optimizer)
71. [Quantization](#71-quantization)
72. [WASM Support](#72-wasm-support)
73. [OpenAPI Export](#73-openapi-export)
74. [Model Capability Registry](#74-model-capability-registry)
75. [Examples](#75-examples)
76. [REPL/CLI, Reranking & A/B Testing](#76-replcli-reranking--ab-testing)
77. [Cost Tracking & Multi-Modal RAG](#77-cost-tracking--multi-modal-rag)
78. [UI Framework Hooks](#78-ui-framework-hooks)
79. [Agent Graph Visualization](#79-agent-graph-visualization)
80. [Embedding Providers: Unified Embedding API](#80-embedding-providers-unified-embedding-api)
81. [Cloud Provider Presets](#81-cloud-provider-presets)
82. [AsyncProviderPlugin](#82-asyncproviderplugin)
83. [LLM-as-Judge Evaluation](#83-llm-as-judge-evaluation)
84. [Guardrail Pipeline](#84-guardrail-pipeline)
85. [Unified Tool Calling](#85-unified-tool-calling)
86. [Container Execution](#86-container-execution)
87. [Document Creation Pipeline](#87-document-creation-pipeline)
88. [Speech — STT and TTS](#88-speech--stt-and-tts)
89. [Multi-Layer Knowledge Graph](#89-multi-layer-knowledge-graph)
90. [Guardrail Pipeline v2](#90-guardrail-pipeline-v2)
91. [Event Workflows](#91-event-workflows)
92. [Context Window Improvements](#92-context-window-improvements)
93. [DSPy-Style Prompt Signatures](#93-dspy-style-prompt-signatures)
94. [A2A Protocol](#94-a2a-protocol)
95. [Advanced Memory](#95-advanced-memory)
96. [Online Evaluation](#96-online-evaluation)
97. [Context Composition](#97-context-composition)
98. [Provider Registry](#98-provider-registry)
99. [Multi-Layer Knowledge Graph Improvements](#99-multi-layer-knowledge-graph-improvements)
100. [P2P Network Hardening](#100-p2p-network-hardening)
101. [Voice Agent](#101-voice-agent)
102. [Media Generation](#102-media-generation)
103. [Distillation Pipeline](#103-distillation-pipeline)
104. [Advanced Prompt Optimization (v5)](#104-advanced-prompt-optimization-v5)
105. [MCP v2 Protocol](#105-mcp-v2-protocol)
106. [OTel GenAI Semantic Conventions](#106-otel-genai-semantic-conventions)
107. [Conversation Patterns & Agent Handoffs](#107-conversation-patterns--agent-handoffs)
108. [Durable Execution](#108-durable-execution)
109. [Declarative Agent Definitions](#109-declarative-agent-definitions)
110. [Constrained Decoding](#110-constrained-decoding)
111. [Memory Evolution (v5)](#111-memory-evolution-v5)
112. [Streaming Guardrails](#112-streaming-guardrails)
113. [MCP Spec Completeness (Elicitation, Audio, Batching, Completions)](#113-mcp-spec-completeness-elicitation-audio-batching-completions)
114. [Remote MCP Client](#114-remote-mcp-client)
115. [Human-in-the-Loop (HITL)](#115-human-in-the-loop-hitl)
116. [Advanced Prompt Optimization v2](#116-advanced-prompt-optimization-v2)
117. [Memory OS](#117-memory-os)
118. [Advanced RAG v2](#118-advanced-rag-v2)
119. [Agent Evaluation & Red Teaming](#119-agent-evaluation--red-teaming)
120. [MCTS Planning & Reasoning](#120-mcts-planning--reasoning)
121. [Voice & Multimodal v2](#121-voice--multimodal-v2)
122. [Platform & Infrastructure](#122-platform--infrastructure)
123. [SSE Streaming](#123-sse-streaming)
124. [Response Compression](#124-response-compression)
125. [Rate Limiting](#125-rate-limiting)
126. [AiAssistant Feature Integration](#126-aiassistant-feature-integration)
127. [Audit Logging](#127-audit-logging)
128. [API Versioning](#128-api-versioning)
129. [Structured Error Responses](#129-structured-error-responses)
130. [Compressed Memory Snapshots](#130-compressed-memory-snapshots)
131. [WebSocket Chat Endpoint](#131-websocket-chat-endpoint)
132. [TLS / HTTPS (Native)](#132-tls--https-native)
133. [OpenAPI Specification](#133-openapi-specification)
134. [Server Plugin System](#134-server-plugin-system)
135. [Server CLI Binary](#135-server-cli-binary)
136. [Advanced Model Routing (Bandit + NFA/DFA Pipeline)](#136-advanced-model-routing-bandit--nfadfa-pipeline)
137. [Routing Enhancements: Composite Rewards, Preferences, and Context](#137-routing-enhancements-composite-rewards-preferences-and-context)
138. [Butler Advisor — Optimization Guidance](#138-butler-advisor--optimization-guidance)
139. [Eval Suite — Benchmark Suites](#139-eval-suite--benchmark-suites)
140. [MCP Configuration & Evaluation Tools](#140-mcp-configuration--evaluation-tools)
141. [OpenAI-Compatible API Server](#141-openai-compatible-api-server)
142. [Enrichment Config — Full Pipeline Configuration](#142-enrichment-config--full-pipeline-configuration)
143. [FreshContext Mode](#143-freshcontext-mode)
144. [MCP Knowledge Tools](#144-mcp-knowledge-tools)
145. [Memory Integration](#145-memory-integration)
146. [FreshContext Advisor API](#146-freshcontext-advisor-api)
147. [Diagnostic Logging](#147-diagnostic-logging)

---

## 1. Providers

**What**: A "provider" is a local LLM server that runs on your machine. It receives text prompts and returns AI-generated responses.

**Common providers**:
- **Ollama** (port 11434) - Popular, downloads models for you
- **LM Studio** (port 1234) - GUI app with built-in server
- **text-generation-webui** (port 5000) - Flexible, many model formats
- **Kobold.cpp** (port 5001) - Optimized for CPU inference
- **LocalAI** (port 8080) - Drop-in OpenAI replacement
- **Custom** - Any OpenAI-compatible endpoint

**How it works here**: The crate auto-discovers which providers are running by checking their default ports.

```rust
use ai_assistant::{AiAssistant, AiConfig, AiProvider};

let mut assistant = AiAssistant::new();
assistant.fetch_models(); // Scans all known ports for active providers

// Or configure a specific provider
let mut config = AiConfig::default();
config.provider = AiProvider::OpenAICompatible {
    base_url: "http://my-server:8000".to_string()
};
assistant.load_config(config);
```

| Provider | API Type | Default URL | Streaming |
|----------|----------|-------------|-----------|
| Ollama | Native | `localhost:11434` | Yes |
| LM Studio | OpenAI-compatible | `localhost:1234` | Yes |
| text-generation-webui | OpenAI-compatible | `localhost:5000` | Yes |
| Kobold.cpp | Native | `localhost:5001` | No* |
| LocalAI | OpenAI-compatible | `localhost:8080` | Yes |

**Key types**: `AiConfig`, `AiProvider`, `ModelInfo`

---

## 2. Streaming

**What**: Instead of waiting for the entire response, streaming delivers it word-by-word as it's generated.

**Why**: The user sees text appearing in real-time instead of a blank screen for seconds.

**How it works here**: Responses arrive as `AiResponse::Chunk(text)` events through a channel. You poll for them in your main loop.

```rust
use ai_assistant::{AiAssistant, AiResponse, MockLlmProvider};
use std::sync::Arc;
use std::time::Duration;

let mut assistant = AiAssistant::new();
// Stand-in for a model: answers at once, in one piece. Leave this line out to
// talk to the provider in `assistant.config` (Ollama by default).
assistant.set_llm_provider(Arc::new(MockLlmProvider::new("Masses attract each other.")));

assistant.send_message("Explain gravity".to_string(), "");

// In your update loop:
while assistant.is_generating {
    if let Some(response) = assistant.poll_response() {
        match response {
            AiResponse::Chunk(text) => print!("{}", text),     // Partial text
            AiResponse::Complete(full) => println!("{}", full), // All done: the whole text again
            AiResponse::Error(e) => eprintln!("{}", e),
            _ => {}
        }
    }
    std::thread::sleep(Duration::from_millis(10));
}
assert_eq!(assistant.current_response, "Masses attract each other.");
```

**Backpressure**: `StreamBuffer` is a bounded buffer you can put between a producer and a slow consumer: when it is full the producer waits. The assistant does not use it. To limit a rate, `RateLimitedStream`.

**Cancellation**: a generation started with `send_message_cancellable` can be stopped mid-response. One started with `send_message` cannot: `cancel_generation()` returns `false`.

```rust
use ai_assistant::{AiAssistant, MockLlmProvider};
use std::sync::Arc;

let mut assistant = AiAssistant::new();
// Stand-in for a model; leave this line out to use the provider in `assistant.config`
assistant.set_llm_provider(Arc::new(MockLlmProvider::new("A long essay...")));

// Only a generation started with one of the `send_message_cancellable*` methods
// can be stopped: a plain `send_message` has no token to cancel
let token = assistant.send_message_cancellable("Write a long essay".to_string(), "");

assert!(assistant.cancel_generation()); // Stops the current generation
assert!(token.is_cancelled()); // `token.cancel()`, from any thread, does the same
```

---

## 3. Synchronous Generation

**What**: A blocking alternative to streaming when you just need the full response.

**Why**: Simpler for scripts, tests, or background processing where streaming UI isn't needed.

```rust
use ai_assistant::{AiAssistant, MockLlmProvider};
use std::sync::Arc;

let mut assistant = AiAssistant::new();
// Stand-in for a model; leave this line out to use the provider in `assistant.config`
assistant.set_llm_provider(Arc::new(MockLlmProvider::new("Each value has one owner.")));

let response = assistant.generate_sync(
    "Explain ownership in Rust".to_string(),
    ""  // optional knowledge context
)?;
println!("Response: {}", response);
```

---

## 4. Sessions

**What**: A "session" is a saved conversation - messages, metadata, model info, timestamps.

**Why**: Users can close the app and resume conversations later.

```rust
use ai_assistant::{AiAssistant, ChatMessage};

let mut assistant = AiAssistant::new();
// Normally `send_message` and the reply fill the conversation
assistant.conversation.push(ChatMessage::user("How do I dock a ship?"));

// Save current session
assistant.save_current_session();

// Create new session (saves current first)
assistant.new_session();

// Save/load to file
let path = std::env::temp_dir().join(format!("guide_sessions_{}.bin", std::process::id()));
assistant.save_sessions_to_file(&path)?;
assistant.load_sessions_from_file(&path)?;

// List sessions
for session in assistant.get_sessions() {
    println!("{}: {} ({} messages)", session.id, session.name, session.messages.len());
}
assert_eq!(assistant.get_sessions().len(), 2);
assert_eq!(assistant.get_sessions()[0].name, "How do I dock a ship?");

// Load/delete specific sessions
let id = assistant.get_sessions()[0].id.clone();
assistant.load_session(&id);
assert_eq!(assistant.conversation.len(), 1);
assistant.delete_session(&id);
assert_eq!(assistant.get_sessions().len(), 1);

std::fs::remove_file(&path)?;
```

**Key types**: `ChatSession`, `ChatMessage`

---

## 5. Context Window

**What**: Every LLM has a maximum number of "tokens" it can process at once. This is the "context window" - typically 2K to 128K tokens.

**Why**: If your conversation exceeds the window, older messages are lost. You need strategies to handle this.

**How it works here**:
- **Token estimation**: Approximates count without needing a tokenizer
- **Context tracking**: Monitors usage percentage
- **Summarization**: older messages can be summarized when the context gets full (from 70% of the usable window, which is 80% of the model's). It is not automatic: your update loop makes the calls shown below, and the background summary always asks the Ollama server

```rust
use ai_assistant::{AiAssistant, AiProvider};

let mut assistant = AiAssistant::new();
assistant.config.provider = AiProvider::OpenAI;
assistant.config.selected_model = "gpt-4o".to_string();
let knowledge = "The Aurora carries 3 SCU of cargo."; // Normally what RAG retrieved

let usage = assistant.calculate_context_usage(knowledge);
println!("Usage: {:.1}% ({}/{} tokens)", usage.usage_percent, usage.total_tokens, usage.max_tokens);
println!("  System: {}", usage.system_tokens);
println!("  Knowledge: {}", usage.knowledge_tokens);
println!("  Conversation: {}", usage.conversation_tokens);
assert_eq!(usage.max_tokens, 128_000);

if usage.is_critical {
    println!("Context almost full!");
}

// Trigger summarization when needed: nothing calls these three for you. The first
// marks the old messages, and only from 6 messages and 70% of usage on
assistant.summarize_old_messages(knowledge);
assistant.start_background_summarization();
assistant.poll_summarization(); // In update loop
```

**Known model context sizes**:
| Model | Context |
|-------|---------|
| Llama 3.2, 3.1 | 128K |
| Qwen 2.5 (32B+) | 128K |
| Phi-3 (the 128K variants, by name) | 128K |
| Mistral, Mixtral | 32K |
| Qwen 2.5 (smaller) | 32K |
| DeepSeek | 32K |
| CodeLlama | 16K |
| Gemma 2 | 8K |
| Others | 8K (default) |

**Key types**: `ContextUsage`, plus the free functions `estimate_tokens` and `get_model_context_size`. The tracking itself is `AiAssistant::calculate_context_usage` -- there is no separate tracker type.

---

## 6. Preference Extraction

**What**: Learning how the user wants to be answered from their messages. Built in: the response style, from phrases such as "be brief", "explain in detail" or "technical". The other fields of `UserPreferences` are filled only by the extractor you write.

**Example**: "Please be brief" -> `response_style` becomes `Concise`.

```rust
use ai_assistant::{AiAssistant, ChatMessage, ResponseStyle};

let mut assistant = AiAssistant::new();
assistant.conversation.push(ChatMessage::user("Please be brief"));

// Built-in preferences, in `assistant.preferences` (a `UserPreferences`):
//   response_style: ResponseStyle   Normal, Concise, Detailed, Technical
//   ships_owned, interests, notes: Vec<String>
//   target_ship, budget: Option<String>
//   global_notes: String
assert_eq!(assistant.preferences.response_style, ResponseStyle::Normal);

// Custom extraction logic
assistant.extract_preferences_with(|messages, prefs| {
    for msg in messages {
        if msg.content.contains("be brief") {
            prefs.response_style = ResponseStyle::Concise;
        }
    }
});
assert_eq!(assistant.preferences.response_style, ResponseStyle::Concise);
```

---

## 7. RAG (Retrieval-Augmented Generation)

**What**: RAG stores your documents in a searchable database and retrieves relevant chunks when the user asks a question. These chunks are injected into the LLM prompt as context.

**Why**: LLMs have fixed training data. RAG lets you give them access to YOUR documents without fine-tuning.

**Feature flag**: Requires `features = ["rag"]`

### Document Registration (Recommended)

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();

// Set database path (lazy initialization)
assistant.set_rag_path(Path::new("./ai_data.db"));

// Register documents - they're indexed automatically on first query
let guide = std::fs::read_to_string("docs/guide.md")?;
assistant.register_knowledge_document("User Guide", &guide);

let faq = std::fs::read_to_string("docs/faq.md")?;
assistant.register_knowledge_document("FAQ", &faq);

// Build context (auto-indexes pending documents, retrieves relevant chunks)
let (knowledge_context, conversation_context) = assistant.build_rag_context("How do I configure X?");

// Use in message
assistant.send_message("How do I configure X?".to_string(), &knowledge_context);
```

### Direct Indexing (Alternative)

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();
// ":memory:" lives as long as the assistant; "./ai_data.db" would keep the data
assistant.init_rag(Path::new(":memory:"))?;

// Normally: std::fs::read_to_string("docs/guide.md")?
let content = "# Docking\nLower your speed before the ring.\n\n# Cargo\nThe hold takes 3 SCU.";
let chunks = assistant.index_knowledge_document("User Guide", content)?;
println!("Indexed {} chunks", chunks);
assert_eq!(chunks, 2); // One per section: both are short

let (chunk_count, total_tokens) = assistant.get_knowledge_stats()?;
assert_eq!(chunk_count, 2);
```

### Document Management

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();
assistant.init_rag(Path::new(":memory:"))?; // Or a file, to keep the data
assistant.register_knowledge_document("Old Guide", "Dock at ring A.");
assistant.register_knowledge_document("Outdated FAQ", "Cargo is unlimited.");

// List, check pending, unregister, delete
let sources = assistant.get_registered_sources();
assert_eq!(sources, ["Old Guide", "Outdated FAQ"]);
if assistant.has_pending_documents() {
    let results = assistant.process_pending_documents(); // (source, chunks) of each
    assert_eq!(results.len(), 2);
}
// Forgets the registration, but what was already indexed stays in the database
assistant.unregister_knowledge_document("Old Guide")?;
// Removes it from the database too
assistant.delete_knowledge_document("Outdated FAQ")?;

let (chunk_count, _tokens) = assistant.get_knowledge_stats()?;
assert_eq!(chunk_count, 1); // The one of "Old Guide"
```

### Conversation RAG

Store and retrieve conversation history for "infinite" context:

```rust
use ai_assistant::{AiAssistant, ChatMessage};
use std::path::Path;

let mut assistant = AiAssistant::new();
assistant.init_rag(Path::new(":memory:"))?; // Or a file, to keep the data
assert!(assistant.set_conversation_rag_enabled(true)); // false: there is no database

// Store messages
for n in 1..=6 {
    let msg = ChatMessage::user(format!("Message number {}", n));
    assistant.store_message_in_rag(&msg, true)?; // true = in current context
}

// Archive old messages (keeps them searchable). With fewer than 4 stored it does nothing
assistant.archive_messages_to_rag(4)?;

let (total, archived, archived_tokens) = assistant.get_conversation_rag_stats()?;
assert_eq!((total, archived), (6, 4));
println!("{} tokens out of the context", archived_tokens);
```

### Database Schema

| Table | Purpose |
|-------|---------|
| `knowledge_chunks` | Indexed document chunks |
| `knowledge_fts` | FTS5 full-text search index |
| `knowledge_sources` | Document metadata + content hash |
| `conversation_messages` | Per-user message history |
| `conversation_fts` | FTS5 for conversation search |
| `users` | User info + global notes |
| `knowledge_notes` | Per-user notes per document |
| `session_notes` | Per-user notes per session |

### RAG Tiers (Advanced)

The RAG system supports multiple tiers with increasing sophistication. Higher tiers use more LLM calls but improve retrieval quality.

```rust
use ai_assistant::{
    RagTier, RagTierConfig, RagFeatures, RagPipeline, RagPipelineConfig,
    RagDebugConfig, RagDebugLevel, enable_rag_debug,
};

// Option 1: Use a predefined tier
let config = RagTierConfig::with_tier(RagTier::Enhanced);
println!("{}", config.summary()); // "RAG Config: Enhanced tier, 8 features enabled, 1-2 LLM calls"

// Option 2: Custom feature selection
let mut features = RagFeatures::none();
features.fts_search = true;
features.semantic_search = true;
features.hybrid_search = true;
features.reranking = true;  // Add reranking without full Enhanced tier

let config = RagTierConfig::with_features(features);

// Check requirements
let requirements = config.check_requirements();
for req in requirements {
    println!("Need: {} - {}", req.display_name(), req.description());
}

// Estimate LLM call cost
let (min_calls, max_calls) = config.estimate_extra_calls();
println!("This config will use {}-{} extra LLM calls per query",
    min_calls, max_calls.unwrap_or(usize::MAX));
```

**Available Tiers**:

| Tier | Features | LLM Calls | Best For |
|------|----------|-----------|----------|
| `Disabled` | None | 0 | Testing, no retrieval |
| `Fast` | FTS5 only | 0 | Low latency, simple queries |
| `Semantic` | FTS5 + embeddings + hybrid | 0 | Better recall |
| `Enhanced` | + query expansion + reranking | 1-2 | Balanced quality/cost |
| `Thorough` | + multi-query + compression | 3-5 | High accuracy |
| `Agentic` | + iterative agent | Unbounded | Complex research |
| `Graph` | + knowledge graph | N+ | Relationship queries |
| `Full` | All features | N+ | Maximum capability |
| `Custom` | User-defined | Varies | Fine-tuned control |

### RAG Debug Logging

Enable detailed logging to understand what the RAG system is doing:

```rust
use ai_assistant::{
    configure_global_rag_debug, enable_rag_debug, global_rag_debug, RagDebugConfig, RagDebugLevel,
};
use std::path::PathBuf;

// Quick enable
enable_rag_debug(RagDebugLevel::Detailed);

// Or configure in detail
let debug_config = RagDebugConfig::default()
    .with_enabled(true)
    .with_level(RagDebugLevel::Detailed)
    .with_log_to_file(true)
    .with_log_path(Some(PathBuf::from("./rag_debug")))
    .with_log_to_stderr(true)
    .with_log_chunks(true)
    .with_log_llm_details(true)
    .with_log_scores(true);

// Apply config
configure_global_rag_debug(debug_config);

// After queries, export all sessions
let stats = global_rag_debug().aggregate_stats();
println!("Total sessions: {}, Avg LLM calls: {:.1}",
    stats.total_sessions, stats.avg_llm_calls_per_session);

global_rag_debug().export_all("./all_rag_sessions.json")?;
```

### RAG Pipeline (Low-Level)

For full control, use the pipeline directly:

```rust
use ai_assistant::{
    EmbeddingCallback, LlmCallback, RagPipeline, RagPipelineConfig, RagTier, RetrievalCallback,
    RetrievedChunk,
};
use std::collections::HashMap;

// The three callbacks are yours. These are stand-ins with fixed answers: a real
// one would call your model, your embedding model and your index
struct MyLlm;
impl LlmCallback for MyLlm {
    fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
        Ok("Aurora hold size".to_string())
    }
    fn model_name(&self) -> &str { "my-model" }
}

struct MyEmbedder;
impl EmbeddingCallback for MyEmbedder {
    fn embed(&self, _text: &str) -> Result<Vec<f32>, String> { Ok(vec![1.0, 0.0, 0.0]) }
    fn dimension(&self) -> usize { 3 }
    fn model_name(&self) -> &str { "my-embedder" }
}

struct MyRetriever(RetrievedChunk);
impl RetrievalCallback for MyRetriever {
    fn keyword_search(&self, _query: &str, _limit: usize) -> Result<Vec<RetrievedChunk>, String> {
        Ok(vec![self.0.clone()])
    }
    fn semantic_search(&self, _embedding: &[f32], _limit: usize) -> Result<Vec<RetrievedChunk>, String> {
        Ok(vec![self.0.clone()])
    }
    fn get_chunk(&self, _chunk_id: &str) -> Result<Option<RetrievedChunk>, String> {
        Ok(Some(self.0.clone()))
    }
}

let (my_llm, my_embedder) = (MyLlm, MyEmbedder);
let my_retriever = MyRetriever(RetrievedChunk {
    chunk_id: "aurora-1".to_string(),
    content: "The Aurora carries 3 SCU of cargo.".to_string(),
    source: "ships.md".to_string(),
    section: None,
    score: 0.9,
    keyword_score: Some(0.9),
    semantic_score: Some(0.8),
    token_count: 9,
    position: None,
    metadata: HashMap::new(),
});

// Create pipeline
let config = RagPipelineConfig::for_tier(RagTier::Enhanced);
let mut pipeline = RagPipeline::with_config(config);

// Process query
let result = pipeline.process(
    "What is the Aurora's cargo capacity?",
    &my_llm,          // impl LlmCallback
    Some(&my_embedder), // impl EmbeddingCallback
    &my_retriever,    // impl RetrievalCallback
    None,             // impl GraphCallback (optional)
)?;

println!("Retrieved {} chunks, {} tokens",
    result.chunks.len(), result.token_count);
println!("Sources: {:?}", result.sources);
println!("Stats: {} LLM calls in {}ms",
    result.stats.llm_calls, result.stats.total_duration_ms);
assert_eq!(result.sources, ["ships.md"]);
assert_eq!(result.stats.llm_calls, 2); // Query expansion and reranking
```

### Retrieving from a Vector Database

`RetrievalCallback::semantic_search` takes a query embedding and returns the
nearest chunks -- which is what a vector database does. `VectorDbRetrieval`
implements that trait over any `VectorDb` backend, so the pipeline and the
vector subsystem no longer need glue code written per caller:

```rust
use ai_assistant::vector_db::{InMemoryVectorDb, VectorDb, VectorDbConfig};
use ai_assistant::{
    EmbeddingCallback, LlmCallback, RagPipeline, RagTier, RagTierConfig, VectorDbRetrieval,
};
use serde_json::json;

// Stand-ins for your embedding model and your LLM
struct MyEmbedder;
impl EmbeddingCallback for MyEmbedder {
    fn embed(&self, _text: &str) -> Result<Vec<f32>, String> { Ok(vec![0.9, 0.1, 0.0]) }
    fn dimension(&self) -> usize { 3 }
    fn model_name(&self) -> &str { "my-embedder" }
}
struct MyLlm;
impl LlmCallback for MyLlm {
    fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
        Err("the Semantic tier does not call the model".to_string())
    }
    fn model_name(&self) -> &str { "my-model" }
}
let (my_embedder, my_llm) = (MyEmbedder, MyLlm);

let mut db = InMemoryVectorDb::new(VectorDbConfig::default().with_dimensions(3));
// Insert vectors, each with a `content` key in its metadata
db.insert("x", vec![1.0, 0.0, 0.0], json!({"content": "About the X axis", "page": 7}))?;
db.insert("y", vec![0.0, 1.0, 0.0], json!({"content": "About the Y axis", "page": 8}))?;

let retrieval = VectorDbRetrieval::new(&db);
let mut pipeline = RagPipeline::new(RagTierConfig::with_tier(RagTier::Semantic));
let result = pipeline.process("which axis?", &my_llm, Some(&my_embedder), &retrieval, None)?;

assert_eq!(result.chunks[0].content, "About the X axis");
assert_eq!(result.chunks[0].metadata["page"], "7");
```

Chunk text is read from the `content` metadata key; use `.with_content_key()`
for a different convention. Any other metadata key is carried through into
`RetrievedChunk::metadata` rather than dropped, so filters and citations that
depend on your own fields keep working. `.with_source()` labels which store a
passage came from when several feed one pipeline.

**Keyword search is refused, not faked.** A vector store has no lexical index,
and returning an empty result would be indistinguishable from "nothing matched".
`keyword_search` therefore returns an error unless you supply a delegate:

```rust
use ai_assistant::vector_db::{InMemoryVectorDb, VectorDbConfig};
use ai_assistant::{RetrievalCallback, RetrievedChunk, VectorDbRetrieval};
use std::collections::HashMap;

// Stand-in for your keyword index: a real one would query FTS5 or BM25
struct MyFtsRetriever;
impl RetrievalCallback for MyFtsRetriever {
    fn keyword_search(&self, query: &str, _limit: usize) -> Result<Vec<RetrievedChunk>, String> {
        Ok(vec![RetrievedChunk {
            chunk_id: "fts-1".to_string(),
            content: format!("A passage with the word {}", query),
            source: "fts".to_string(),
            section: None,
            score: 0.5,
            keyword_score: Some(0.5),
            semantic_score: None,
            token_count: 7,
            position: None,
            metadata: HashMap::new(),
        }])
    }
    fn semantic_search(&self, _embedding: &[f32], _limit: usize) -> Result<Vec<RetrievedChunk>, String> {
        Ok(vec![]) // Never asked: the vector side stays in the database
    }
    fn get_chunk(&self, _chunk_id: &str) -> Result<Option<RetrievedChunk>, String> {
        Ok(None)
    }
}

let my_fts_retriever = MyFtsRetriever;
let db = InMemoryVectorDb::new(VectorDbConfig::default());
assert!(VectorDbRetrieval::new(&db).keyword_search("axis", 5).is_err());

let hybrid = VectorDbRetrieval::new(&db).with_keyword_search(&my_fts_retriever);
assert_eq!(hybrid.keyword_search("axis", 5)?[0].chunk_id, "fts-1");
```

That pairing -- BM25/FTS5 for words, vectors for meaning -- is the hybrid setup
the pipeline's fusion stage was built for.

**`HierarchicalRouter` names this retriever.** `route()` classifies a query and
returns a strategy name (`"bm25"`, `"dense"`, `"graph"`, `"raptor"`); it does not
dispatch. `VectorDbRetrieval` is what `"dense"` should be wired to.

### Individual RAG Methods

Use advanced methods standalone:

```rust
use ai_assistant::{
    AdaptiveStrategySelector, AdvancedQueryExpander, EmbeddingGenerate, HydeGenerator,
    LlmGenerate, MultiQueryDecomposer, RetrievalStrategy, RrfFusion, ScoredItem, SelfRagEvaluator,
};

// These methods reach the model and the embeddings through two traits: implement
// them over your provider. Here, two stand-ins with fixed answers.
struct Llm;
impl LlmGenerate for Llm {
    fn generate(&self, prompt: &str, _max_tokens: usize) -> Result<String, String> {
        let answer = if prompt.contains("YES/NO") {
            "NO|80|The context has no price"
        } else if prompt.contains("retrieval strategy") {
            "AGENTIC"
        } else {
            "Aurora technical data\nAurora cargo capacity"
        };
        Ok(answer.to_string())
    }
    fn model_name(&self) -> &str {
        "stand-in"
    }
}
struct Embedder;
impl EmbeddingGenerate for Embedder {
    fn embed(&self, _text: &str) -> Result<Vec<f32>, String> {
        Ok(vec![0.1, 0.2, 0.3])
    }
    fn dimension(&self) -> usize {
        3
    }
}
let (llm, embedder) = (Llm, Embedder);

// Every method returns a MethodResult: the value is in `.result`, the time it
// took in `.duration_ms`

// Query expansion
let expander = AdvancedQueryExpander::new();
let variants = expander.expand("Aurora specifications", &llm)?;
assert_eq!(variants.result.len(), 2);

// Multi-query decomposition: the original query always comes first
let decomposer = MultiQueryDecomposer::new();
let sub_queries = decomposer.decompose("Compare Aurora and Mustang for cargo and combat", &llm)?;
assert_eq!(sub_queries.result.len(), 3);

// HyDE
let hyde = HydeGenerator::new();
let (hypothetical_doc, embedding) = hyde
    .generate_with_embedding("best starter ship", &llm, &embedder)?
    .result;
println!("{} -> {} dimensions", hypothetical_doc, embedding.len());

// RRF fusion of multiple result sets, each one best first
let keyword_results = vec![
    ScoredItem::new("Aurora".to_string(), 0.9),
    ScoredItem::new("Mustang".to_string(), 0.5),
];
let semantic_results = vec![
    ScoredItem::new("Mustang".to_string(), 0.8),
    ScoredItem::new("Avenger".to_string(), 0.3),
];
let fusion = RrfFusion::new();
let fused = fusion.fuse_strings(vec![keyword_results, semantic_results]);
assert_eq!(fused.result[0].item, "Mustang"); // the one both lists rank

// Self-reflection
let context = "The Aurora MR carries 3 SCU of cargo.";
let evaluator = SelfRagEvaluator::new();
let reflection = evaluator.evaluate("What's the Aurora's price?", context, &llm)?.result;
if !reflection.is_sufficient {
    // Trigger re-retrieval...
    println!("Not enough: {:?}", reflection.reason);
}

// Adaptive strategy selection
let selector = AdaptiveStrategySelector::new();
let strategy = selector.select_with_llm("Compare ship specifications", &llm)?.result;
assert_eq!(strategy, RetrievalStrategy::AgenticIterative);

// LlmReranker, ContextualCompressor and CragEvaluator take the same `&llm`
```

### Encrypted Knowledge Packages (KPKG)

**What**: Distribute knowledge bases as encrypted packages. With `with_app_key()` the key comes from a seed in this crate's source code, so it hides the content from a casual look and nothing more; for confidentiality use `CustomKeyProvider` with a passphrase of yours. Each package contains documents, metadata, AI configuration, and RAG settings in a single encrypted file.

**Package structure**:
```
.kpkg file (AES-256-GCM encrypted):
├── manifest.json      # Metadata, AI config, RAG settings
├── doc1.md           # Knowledge document
├── doc2.txt          # Another document
└── subfolder/
    └── doc3.md       # Nested documents supported
```

**Manifest fields**:

| Field | Type | Description |
|-------|------|-------------|
| `name` | String | Package name |
| `description` | String | Package description |
| `version` | String | Version string |
| `default_priority` | i32 | Default document priority |
| `priorities` | Map | Per-document priorities |
| `system_prompt` | String? | System prompt for AI |
| `persona` | String? | AI persona description |
| `examples` | Array | Few-shot learning examples |
| `rag_config` | Object? | RAG configuration |
| `metadata` | Object? | Author, license, tags, etc. |

**Creating packages with KpkgBuilder**:

```rust
use ai_assistant::{AppKeyProvider, KpkgBuilder};

let content = "# Introduction\nX is a small library."; // Normally the text of your files

// The app key is derived from a seed in the source code: it hides the content, it
// does not protect it. For a secret of yours, see `CustomKeyProvider` below
let package = KpkgBuilder::<AppKeyProvider>::with_app_key()
    // Basic info
    .name("My Knowledge Base")
    .description("A comprehensive guide")
    .version("1.0.0")

    // AI Configuration
    .system_prompt("You are a knowledgeable assistant. Be accurate and helpful.")
    .persona("Expert with deep domain knowledge")

    // Few-shot examples (helps the AI understand expected format)
    .add_example(
        "What is X?",
        "X is [definition]. Here's how it works: [explanation]."
    )
    .add_example_with_category(
        "How do I do Y?",
        "To do Y, follow these steps: 1. First... 2. Then...",
        "how-to"  // Category helps organize examples
    )

    // Document priorities (higher = more relevant in RAG)
    .default_priority(5)
    .add_document("intro.md", content, Some(10))  // High priority
    .add_document("details.md", content, None)     // Uses default

    // RAG Configuration: travels in the manifest for the reader to apply.
    // Indexing applies only `priority_boost` by itself
    .chunk_size(512)           // Tokens per chunk
    .chunk_overlap(50)         // Overlap between chunks
    .top_k(5)                  // Results to retrieve
    .min_relevance(0.3)        // Minimum similarity score
    .priority_boost(10)        // Boost all docs in this package

    // Metadata
    .author("Author Name")
    .language("en")
    .license("MIT")
    .url("https://example.com")
    .add_tag("documentation")
    .add_tag("guide")
    .with_current_timestamps()

    .build()?;

let path = std::env::temp_dir().join(format!("guide_knowledge_{}.kpkg", std::process::id()));
std::fs::write(&path, &package)?;
std::fs::remove_file(&path)?; // Only so that this example leaves nothing behind
```

**Reading and indexing packages**:

```rust
use ai_assistant::{AiAssistant, AppKeyProvider, KpkgBuilder, KpkgReader, RagDbKpkgExt};
use std::path::Path;

// A small package. Normally: let data = std::fs::read("knowledge.kpkg")?;
let data = KpkgBuilder::<AppKeyProvider>::with_app_key()
    .name("My Knowledge Base")
    .version("1.0.0")
    .system_prompt("Be accurate.")
    .persona("Veteran pilot")
    .add_example("Q1", "A1")
    .add_example("Q2", "A2")
    .add_document("guide.md", "# Docking\nLower your speed.", Some(10))
    .build()?;
let reader = KpkgReader::<AppKeyProvider>::with_app_key();

// Read just manifest (lightweight inspection)
let manifest = reader.read_manifest_only(&data)?;
println!("Package: {} v{}", manifest.name, manifest.version);
println!("System prompt: {:?}", manifest.system_prompt);
println!("Examples: {}", manifest.examples.len());

// Read documents with manifest
let (docs, manifest) = reader.read_with_manifest(&data)?;
for doc in &docs {
    println!("{}: {} bytes (priority {})", doc.path, doc.content.len(), doc.priority);
}

// Index into RAG with extended result
let mut assistant = AiAssistant::new();
assistant.init_rag(Path::new(":memory:"))?; // Or a file, to keep the data
let rag_db = assistant.rag_db().ok_or("no RAG database is open")?;
let result = rag_db.index_kpkg_ext(&data)?;

// Access result helpers
println!("Indexed {} docs", result.documents_indexed());
println!("Created {} chunks", result.chunks_created());
assert_eq!((result.documents_indexed(), result.chunks_created()), (1, 1));

// Build effective system prompt from manifest
if let Some(prompt) = result.build_effective_system_prompt() {
    // Combines system_prompt + persona
    assistant.set_system_prompt(&prompt);
}
assert_eq!(assistant.system_prompt(), "Be accurate.\n\nPersona: Veteran pilot");

// Get formatted examples for prompt injection
let examples = result.format_examples_for_prompt();
assert_eq!(examples, "User: Q1\nAssistant: A1\n\nUser: Q2\nAssistant: A2");
```

**Best practices for system_prompt and persona**:

1. **System prompt** should define the assistant's role and constraints:
   - "You are a Star Citizen expert. Answer based only on the knowledge provided."
   - "Be concise but thorough. If unsure, say so."

2. **Persona** adds personality and expertise:
   - "Veteran pilot with 10 years of experience"
   - "Friendly teacher who explains concepts clearly"

3. **Examples** teach the AI your expected format:
   - Include 2-5 diverse examples
   - Cover different question types
   - Use categories to organize similar examples

**Custom encryption keys**:

```rust
use ai_assistant::{KpkgBuilder, KpkgReader, CustomKeyProvider};

// Create with custom passphrase
let package = KpkgBuilder::with_key_provider(CustomKeyProvider::new("secret123"))
    .name("Private Knowledge")
    .add_document("doc.md", "content", None)
    .build()?;

// Read with same passphrase
let reader = KpkgReader::with_key_provider(CustomKeyProvider::new("secret123"));
let docs = reader.read(&package)?;
```

---

## 8. Multi-User Support

**What**: In the RAG database each user has their own notes and stored conversation messages. Indexed documents are shared by every user, and `assistant.preferences` and the open conversation belong to the assistant, not to the user id: use one assistant per user if they must be separate.

```rust
use ai_assistant::AiAssistant;
use std::path::Path;

let mut assistant = AiAssistant::new();
assistant.init_rag(Path::new(":memory:"))?; // Or a file, to keep the data

// Set user (default is "default" for single-user apps)
assistant.set_user_id("user_123");
let global_notes = assistant.ensure_user()?; // Creates user if needed
assert_eq!(global_notes, ""); // A new user has no notes yet

// Notes and stored conversation messages now use this user_id
assistant.set_rag_global_notes("I prefer concise answers")?;
assistant.set_user_id("user_456");
assert_eq!(assistant.get_rag_global_notes(), ""); // Not the notes of user_123
```

---

## 9. Notes System

**What**: Users can annotate their sessions, store global preferences, and add notes to specific knowledge documents.

**Three note types**:
- **Global notes**: Persistent across all sessions (e.g., "I prefer concise answers")
- **Session notes**: Specific to one chat (e.g., "Discussing ship upgrades")
- **Knowledge notes**: Annotations on documents (e.g., "Focus on Warbond CCUs")

```rust
use ai_assistant::{AiAssistant, MockLlmProvider};
use std::path::Path;
use std::sync::Arc;

let mut assistant = AiAssistant::new();
// Stand-in for a model; leave this line out to use the provider in `assistant.config`
assistant.set_llm_provider(Arc::new(MockLlmProvider::new("An Aurora.")));
assistant.init_rag(Path::new(":memory:"))?; // Or a file, to keep the notes

// Global notes
assistant.set_rag_global_notes("I prefer concise answers")?;
let notes = assistant.get_rag_global_notes();
assert_eq!(notes, "I prefer concise answers");
// The database only stores them: this is what puts them in the prompt
assistant.set_global_notes(&notes);

// Session notes
assistant.set_rag_session_notes("Discussing upgrades")?;
let session_notes = assistant.get_rag_session_notes();

// Knowledge notes
assistant.set_knowledge_notes("CCU Guide", "Focus on Warbond")?;
let guide_notes = assistant.get_knowledge_notes("CCU Guide");
assert_eq!(guide_notes.as_deref(), Some("Focus on Warbond"));

// Include notes in messages
let knowledge_context = "The Aurora is a starter ship."; // Normally what RAG retrieved
let knowledge_notes_ctx = assistant.build_knowledge_notes_context();
assistant.send_message_with_notes(
    "What ship?".to_string(),
    knowledge_context,
    &session_notes,
    &knowledge_notes_ctx,
);
```

---

## 10. Analysis Tools

### Sentiment Analysis

Detect emotional tone of text:

```rust
use ai_assistant::analysis::{Sentiment, SentimentAnalyzer};

let analyzer = SentimentAnalyzer::new();
let sentiment = analyzer.analyze_message("I love this ship!");
// sentiment.score > 0 = positive, < 0 = negative
assert!(sentiment.score > 0.0);
assert_eq!(sentiment.sentiment, Sentiment::VeryPositive);
```

### Topic Detection

Identify what a conversation is about:

```rust
use ai_assistant::{ChatMessage, TopicDetector};

let mut detector = TopicDetector::new();
// A topic is a name and its keywords. Some come built in ("ships", "programming",
// "performance"...); add the ones of your domain
detector.add_topic("combat", vec!["weapon", "shield", "missile"]);

let messages = [
    ChatMessage::user("Which fighter ship should I buy?"),
    ChatMessage::user("I care about its shield and missile racks, not cargo"),
];
let topics = detector.detect_topics(&messages);

// The most relevant first
let names: Vec<&str> = topics.iter().map(|t| t.name.as_str()).collect();
assert_eq!(names, ["ships", "combat"]);
```

### Entity Extraction

Pull structured data from text:

```rust
use ai_assistant::{EntityExtractor, EntityExtractorConfig, EntityType};

let extractor = EntityExtractor::new(EntityExtractorConfig::default());
let entities = extractor.extract(
    "Contact user@example.com or visit https://example.com for v2.0"
);

for entity in entities {
    println!("{:?}: {} (confidence: {:.2})", entity.entity_type, entity.text, entity.confidence);
}
```

Supported types: `Email`, `Url`, `Phone`, `Version`, `ProgrammingLanguage`, `Money`, `Percentage`, `Date`, `Time`, `Organization`, `Person`, `Location`, `Custom`.

### Fact Tracking

Extract and reinforce facts from conversations:

```rust
use ai_assistant::{FactExtractor, FactExtractorConfig, FactStore};

let extractor = FactExtractor::new(FactExtractorConfig::default());
// Second argument: where the text comes from (a message id, for instance)
let facts = extractor.extract_facts(
    "I prefer Rust over Python. My goal is to learn systems programming.",
    "msg-1",
);
assert_eq!(facts.len(), 2);

let mut store = FactStore::new();
for fact in facts {
    store.add_fact(fact);
}
assert_eq!(store.len(), 2);

// Facts mentioned multiple times get higher confidence: adding a fact with the
// same predicate and a similar object reinforces the stored one, it does not
// add another
for fact in extractor.extract_facts("I prefer Rust over Python.", "msg-2") {
    store.add_fact(fact);
}
assert_eq!(store.len(), 2);
let preference = store.user_preferences()[0];
assert_eq!(preference.reinforcement_count, 2);
assert!(preference.confidence > 0.85);
```

### Quality Analysis

Evaluate response quality:

```rust
use ai_assistant::{QualityAnalyzer, QualityConfig};

let analyzer = QualityAnalyzer::new(QualityConfig::default());
let score = analyzer.analyze("What is Rust?", "Rust is a systems programming language...", None);

println!("Overall: {:.0}%", score.overall * 100.0);
println!("Relevance: {:.0}%", score.relevance * 100.0);
println!("Coherence: {:.0}%", score.coherence * 100.0);
println!("Issues: {:?}", score.issues);
```

---

## 11. Security Features

### Rate Limiting
Prevents too many requests in a short time. It counts the requests of the last 60 seconds (a sliding window). The assistant refuses what does not fit the one you give it with `set_rate_limiter`.

### Input Sanitization
Takes out control and invisible characters, cuts what is too long and, only with `block_prompt_injection`, refuses a text with one of thirteen known phrases that try to override the system prompt. The assistant passes each message through the one you give it with `set_sanitizer`.

### Audit Logging
`AuditLogger` records the events you give it, for accountability and debugging. The assistant writes to the one you give it with `set_audit`: each message, answer, error and refusal. The texts only go with `log_message_content`, and are then in the lines of your log too, which `redact_user` does not reach.

### Hook System
Pre/post processing hooks for LLM calls. The assistant does not run them: you do, around the call:

```rust
use ai_assistant::{HookManager, HookResult};

let mut hooks = HookManager::new();
hooks.register_pre_hook("logger", |msg| {
    println!("Sending: {}", msg);
    HookResult::Continue // Or Modify(new_text), or Block(reason)
});

// `AiAssistant` does not run them: call them yourself around the LLM call
// (`run_post_hooks(message, response)` is the one for afterwards)
let message = "Explain gravity";
let outcome = hooks.run_pre_hooks(message);
assert!(!outcome.is_blocked());
assert_eq!(outcome.get_content(message), "Explain gravity"); // What to send
```

---

## 12. Performance Features

### Connection Pooling
Everything the crate asks over HTTP with `UreqClient` keeps its connections and uses them
again. Ten wait for each server and fifty in all, for fifteen seconds; to change it, before
the first request:

```rust
use ai_assistant::{init_global_pool, PoolConfig};

init_global_pool(PoolConfig::default().with_max_idle_per_host(32))?;
```

`ConnectionPool::new` gives another one apart, which is an `HttpClient` like any other.

### Cache Compression
Compresses cached responses with gzip to save disk space.

### Latency Tracking
Measures response times with percentiles (p50, p95, p99).

### Health Checks
Periodically pings providers to check availability.

### Fallback Chain
If primary provider fails, automatically tries the next one.

### Several Engines <a id="several-engines"></a>

An engine is whatever runs models and can do so many at once: the Ollama of this machine, another on the one next door, an account in the cloud. With several, each request goes to the freest one that has its model, and waits in a queue if they are all busy.

```rust
use ai_assistant::{AiAssistant, AiProvider, EngineConfig, EnginePoolConfig, Engines};

let mut assistant = AiAssistant::new();
let engines = vec![
    EngineConfig::new("desk").with_max_at_once(Some(2)),
    EngineConfig::new("next door")
        .with_provider(Some(AiProvider::Ollama))
        .with_url(Some("http://192.168.1.20:11434".to_string()))
        .with_models(vec!["llama3.2:3b".to_string()]),
];
let engines = Engines::new(engines, EnginePoolConfig::default(), &assistant.config)?;
assistant.set_engines(engines);
```

- **Limits**: each engine does `max_at_once` (1 if it is yours and 8 in the cloud, unless you say it). Up to `max_waiting` wait, for up to `max_wait`. One more is an error.
- **By kind of task**: an engine with `tasks` is kept for them, and `set_engine_want(Want::any().with_task(...))` says what this is. Only with `overflow_tasks` does a task go to an engine that is not for it.
- **One that does not answer**: the request goes to another with the same model, and after `max_failures` in a row it is left alone for `recovery`, as long as there is another. If part of the answer went out, it is an error and not two answers mixed.
- **A job in parts**: `EnginePool::split` asks for as many parts at once as there are places, tries again the ones that fail and says which are missing.
- **The same to several**: `EnginePool::ask_all`. It costs as many times as engines, so nothing does it unless you ask. For several models and one combined answer, `Ensemble::execute_with_engines`.
- **Agents**: `assistant.agent_generator()` is the model of the assistant for an agent, and `assistant.agent_generators()` for an `AgentPool`, where each one may have its own. They take places with everything else, so ten agents on an engine with two places wait their turn.

### Batch Processing
Sends multiple requests in parallel for bulk operations.

---

## 13. Decision Trees

**What**: A flowchart-like structure where each node makes a decision, performs an action, or produces a result.

**Why**: Useful for structured workflows where the next step depends on previous results.

### Node Types

| Type | Purpose | Example |
|------|---------|---------|
| **Condition** | Branch on variable values | "Is age >= 18?" |
| **Action** | Record an action | "Log check-in" |
| **Terminal** | End with a result | "Access granted" |
| **Question** | Ask user for input | "What's your name?" |
| **Prompt** | Send to LLM, store response | "Summarize this" |
| **Function** | Call registered Rust function | "calculate_price()" |
| **Sequence** | Run children in order, all must succeed | A then B then C |
| **Selector** | Try children, first success wins | Try A, else B, else C |
| **Parallel** | Run all children, collect results | A and B simultaneously |
| **SubTree** | Call another tree | "Run validation tree" |
| **LlmCondition** | LLM decides branching | "Is this spam?" |

### Building a Tree

```rust
use ai_assistant::decision_tree::*;
use serde_json::json;

let tree = DecisionTreeBuilder::new("my_tree", "User Check")
    .root("check_age")
    .condition_node("check_age", vec![
        DecisionBranch {
            condition: Condition::new("age", ConditionOperator::GreaterOrEqual, json!(18)),
            target_node_id: "adult".to_string(),
            label: Some("Adult".to_string()),
        }
    ], Some("minor".to_string()))
    .terminal_node("adult", json!("allowed"), Some("Adult".to_string()))
    .terminal_node("minor", json!("denied"), Some("Minor".to_string()))
    .build();
```

### Sync Execution

```rust
use ai_assistant::decision_tree::*;
use serde_json::json;
use std::collections::HashMap;

let tree = DecisionTreeBuilder::new("my_tree", "User Check")
    .root("check_age")
    .condition_node("check_age", vec![
        DecisionBranch {
            condition: Condition::new("age", ConditionOperator::GreaterOrEqual, json!(18)),
            target_node_id: "adult".to_string(),
            label: None,
        }
    ], Some("minor".to_string()))
    .terminal_node("adult", json!("allowed"), None)
    .terminal_node("minor", json!("denied"), None)
    .build();

let mut context = HashMap::new();
context.insert("age".to_string(), json!(25));

let path = tree.evaluate(&context);
assert_eq!(path.result, Some(json!("allowed")));
```

### Async Execution (TreeExecutor)

For trees with Prompt/LlmCondition nodes:

```rust
use ai_assistant::decision_tree::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::mpsc;

// Look up a price, ask the model about it, finish
let tree = DecisionTreeBuilder::new("quote", "Price quote")
    .root("price")
    .function_node("price", "get_price", HashMap::new(), Some("price".into()), Some("ask".into()))
    .prompt_node("ask", "Is this price fair?", "opinion", Some("end".into()))
    .terminal_node("end", json!("done"), None)
    .build();

let (tx, rx) = mpsc::channel(); // the executor reports each step as a TreeEvent
let mut executor = TreeExecutor::new(tree, tx);

executor.register_function("get_price", |_args| {
    Ok(json!({"price": 99.99}))
});

executor.run();

// It stops at the prompt: asking the model is yours
assert!(matches!(executor.state(), ExecutorState::WaitingForLlm { node_id } if node_id == "ask"));
executor.resume_with_response("LLM answer"); // stand-in for the model's reply

assert!(matches!(executor.state(), ExecutorState::Completed));
assert_eq!(executor.context()["opinion"], json!("LLM answer"));
println!("{} events", rx.try_iter().count());
```

### Template Substitution

`{{variable}}` placeholders replaced with context values:
```
// Context: {"user": "Alice", "topic": "ships"}
// Template: "Tell {{user}} about {{topic}}"
// Result: "Tell Alice about ships"
```

### Serialization & Visualization

```rust
use ai_assistant::decision_tree::*;
use serde_json::json;

let tree = DecisionTreeBuilder::new("my_tree", "User Check")
    .root("check_age")
    .condition_node("check_age", vec![
        DecisionBranch {
            condition: Condition::new("age", ConditionOperator::GreaterOrEqual, json!(18)),
            target_node_id: "adult".to_string(),
            label: Some("Adult".to_string()),
        }
    ], Some("minor".to_string()))
    .terminal_node("adult", json!("allowed"), None)
    .terminal_node("minor", json!("denied"), None)
    .build();

let json = tree.to_json();                    // Serialize to JSON
let tree = DecisionTree::from_json(&json)?;   // Deserialize
assert_eq!(tree.name, "User Check");
let mermaid = tree.to_mermaid();              // Export to Mermaid flowchart
assert!(mermaid.starts_with("flowchart TD"));
assert!(mermaid.contains("check_age -->|Adult| adult"));
```

---

## 14. Tool Use / Tool Registry

**What**: Define tools (functions with typed parameters) that the LLM can call during conversation.

```rust
use ai_assistant::tool_calling::{ParameterType, Tool, ToolCall, ToolParameter, ToolRegistry};
use std::collections::HashMap;

let mut registry = ToolRegistry::new();

registry.register(
    Tool::new("get_weather", "Get weather for a city")
        .with_parameter(ToolParameter::new("city", "City name", ParameterType::String))
        .with_handler(|args| {
            let city = args.get("city").and_then(|v| v.as_str()).unwrap_or("unknown");
            // A handler returns text: what the model will read as the tool's answer
            Ok(serde_json::json!({"temp": 22, "city": city}).to_string())
        }),
);

// A call as the model issues it: an id, the tool's name and its arguments
let call = ToolCall::with_id(
    "call-1",
    "get_weather",
    HashMap::from([("city".to_string(), serde_json::json!("Madrid"))]),
);
let result = registry.execute(&call);
assert!(result.success);
let answer: serde_json::Value = serde_json::from_str(&result.output)?;
assert_eq!(answer["city"], "Madrid");
assert_eq!(answer["temp"], 22);
```

**Key types**: `Tool`, `ToolRegistry`, `ToolParameter`, `ToolCall`, `ToolResult`

---

## 15. Function Calling (OpenAI-compatible)

**What**: The OpenAI function calling format - defines functions as JSON schemas that the model can choose to invoke.

**Difference from Tool Use**: `unified_tools`, shown here, is the current registry: it holds the definitions, writes the OpenAI-compatible JSON and runs the calls. The one in "Tool Use" is older and kept for the code that uses it.

```rust
use ai_assistant::unified_tools::{ToolBuilder, ToolCall, ToolOutput, ToolRegistry};
use std::sync::Arc;

let mut registry = ToolRegistry::new();

// `register` takes the definition AND its handler: a tool the model can see
// but not call would be a promise the registry cannot keep.
registry.register(
    ToolBuilder::new("get_weather", "Get current weather")
        .required_string("location", "City name")
        .optional_string("unit", "celsius or fahrenheit")
        .build(),
    Arc::new(|call: &ToolCall| {
        let city = call.get_string("location").unwrap_or("unknown");
        Ok(ToolOutput::text(format!("sunny in {city}")))
    }),
);

// One OpenAI-compatible function definition per enabled tool
let functions = registry.to_openai_functions();
assert_eq!(functions.len(), 1);
assert_eq!(functions[0]["type"], "function");
assert_eq!(functions[0]["function"]["name"], "get_weather");
assert_eq!(
    functions[0]["function"]["parameters"]["required"],
    serde_json::json!(["location"])
);
```

---

## 16. Agents That Reason in Text (ReAct)

**What**: `AutonomousAgent` asks the model for its tool calls as JSON. With `ToolCallFormat::Text` it asks for the lines of the ReAct pattern instead: `Thought:`, `Action:` and `Action Input:`. The loop, the policy and the approvals are the same: see section 53.

**Why**: Some models do not write JSON well. Measure yours: of the six tried here, from 2B to 13B, none gained a whole task of five with it and one lost almost all ([results](MODEL_BENCHMARKS.md)).

**How it reads the answer**: the first `Action:` counts and nothing after it, because models go on and imagine the result. The input is a JSON object, or the bare value if the tool takes only one. `final_answer` ends the run with its input, and so does a line with `Final Answer:`.

```rust
use ai_assistant::autonomous_loop::{AgentEvent, AutonomousAgentBuilder, ToolCallFormat};
use ai_assistant::make_response_generator;
use ai_assistant::unified_tools::ToolRegistry;
use std::sync::Arc;

// Here goes the call to your model. This one always does the same
let generator = make_response_generator(|conversation: &[ai_assistant::LoopMessage], _: &_| {
    if conversation.iter().any(|m| m.content.contains("[Tool: calculate] 8")) {
        "Thought: I have it\nAction: final_answer\nAction Input: It is 8".to_string()
    } else {
        "Thought: I need to calculate\nAction: calculate\nAction Input: 2 + 2 * 3".to_string()
    }
});

let mut agent = AutonomousAgentBuilder::new("text", generator)
    .tool_registry(ToolRegistry::with_builtins())
    .tool_format(ToolCallFormat::Text)
    .stop_on_tool_error(true) // by default the model sees the error and goes on
    .event_hook(Arc::new(|event| {
        if let AgentEvent::ToolCall(call) = event {
            println!("running {}", call.name);
        }
    }))
    .build();

assert_eq!(agent.run("2 + 2 * 3?")?.output, "It is 8");
```

An agent made from a definition file says it with `tool_format = "text"` in `[agent]`.

### Plans

`TaskPlan` keeps the steps, which go before which, the tool each is meant for and what came out. It does not do them: your program, or the agents of a `MultiAgentSession` through its task board, do.

```rust
use ai_assistant::{TaskPlan, TaskPlanStep};

let read = TaskPlanStep::new("Read the report").with_tool("read_file");
let sum = TaskPlanStep::new("Summarise it").after(&read.id);
let (read_id, sum_id) = (read.id.clone(), sum.id.clone());

let mut plan = TaskPlan::new("Report");
plan.add_step(read);
plan.add_step(sum);
assert_eq!(plan.actionable().len(), 1); // the second waits for the first

plan.complete_step_with(&read_id, "12 pages");
assert_eq!(plan.next_actionable().map(|s| s.id.as_str()), Some(sum_id.as_str()));

plan.fail_step(&sum_id, "the model does not answer");
println!("{}", plan.to_markdown());
```

---

## 17. Plugins

**What**: Extension system for adding functionality without modifying core code.

A plugin is a Rust type compiled into your program. **Native libraries (`.dll`, `.so`) are not loaded, by decision**: Rust has no stable ABI, and such a library would have every permission of your program. For code that arrives while the program runs, use a WASM skill (`skill_forge`, with limits) or an MCP server (another process).

**Lifecycle hooks**:
- `on_message_received` - Before processing user input
- `on_response_generated` - After getting LLM response
- `on_session_start` / `on_session_end`

---

## 18. Persistence & Export

### Backup Manager
Automatic backups with configurable retention (last N, or older than N days).

### Database Compaction
Removes old data, merges fragments, reduces file size.

### Multi-Format Export

```rust
use ai_assistant::{
    ConversationExporter, ExportFormat, ExportOptions, ExportedConversation, ExportedMessage,
};

// `redact_sensitive` replaces e-mail addresses and long key-like words
let exporter = ConversationExporter::new(ExportOptions {
    format: ExportFormat::Markdown,
    include_metadata: true,
    redact_sensitive: true,
    ..Default::default()
});

let now = chrono::Utc::now();
let conversation = ExportedConversation {
    id: "conv-1".to_string(),
    title: "Support chat".to_string(),
    messages: vec![ExportedMessage {
        role: "user".to_string(),
        content: "Write to me at ana@example.com".to_string(),
        timestamp: Some(now),
        metadata: None,
        images: Vec::new(), // this field exists with the `vision` feature
    }],
    created_at: now,
    updated_at: now,
    metadata: Default::default(),
};

let output = exporter.export(&conversation)?;
assert!(output.starts_with("# Support chat"));
assert!(output.contains("Write to me at [EMAIL REDACTED]"));
// Also supports: JSON, CSV, HTML. JSON is written as is, WITHOUT redaction.
```

---

## 19. Vision & Multimodal

**What**: Some LLMs process images alongside text (e.g., LLaVA). This is "multimodal" input.

```rust
use ai_assistant::{ImageDetail, ImageInput, VisionMessage};

// Stand-in for a photo on disk. from_file() reads the bytes as they are and
// takes the media type from the extension: it does not decode the image
let photo = std::env::temp_dir().join(format!("guide_vision_{}.jpg", std::process::id()));
std::fs::write(&photo, [0xFFu8, 0xD8, 0xFF, 0xD9])?;

// The detail level belongs to each image, not to the message
let image = ImageInput::from_file(&photo)
    ?
    .with_detail(ImageDetail::High);
std::fs::remove_file(&photo)?;

let message = VisionMessage::user("What's in this image?", vec![image]);

let openai_format = message.to_openai_format();
assert_eq!(openai_format["role"], "user");
assert_eq!(openai_format["content"][0]["text"], "What's in this image?");
assert_eq!(openai_format["content"][1]["image_url"]["url"], "data:image/jpeg;base64,/9j/2Q==");
assert_eq!(openai_format["content"][1]["image_url"]["detail"], "high");
```

- `ImageInput` encodes images as base64
- `ImagePreprocessor` checks an image against a model's limits and computes the size it should have (`needs_resize`, `calculate_dimensions`). It does not resize: `process` returns the bytes as they came
- `VisionCapabilities` checks if current model supports images

### Multimodal projectors (mmproj) — `llama.cpp` / `llama-server` / `koboldcpp`

Local runtimes built on `llama.cpp` enable vision by loading a separate
**multimodal projector** (`mmproj-*.gguf`) at server startup, paired
with a vision-capable base model:

```bash
# llama.cpp / llama-server
./llama-server -m models/llava-7b.Q4_K_M.gguf \
               --mmproj models/llava/mmproj-model-f16.gguf \
               --port 8080
```

LM Studio loads the same pair through its UI (Settings → "Vision
Adapter"). Ollama bundles the projector inside its modelfile, so no
explicit configuration is needed for `ollama run llava`.

**The library does not start the server itself.** It does:

* Persist the operator's projector path in `AiConfig.mmproj_path`.
* Validate it (`MultimodalProjector::from_path`): GGUF magic, size sanity
  (`>= 1 MiB`), `..`-rejection, canonicalization.
* Probe `/props` on `llama-server` and report whether a projector is
  loaded (`LlamaCppCapability.multimodal`).
* Refuse vision requests with an actionable message when the probe
  confirms no projector is loaded:

```text
llama-server reports no multimodal projector loaded — start it with
`--mmproj <projector.gguf>` (matching the base model) or load a
multimodal preset in LM Studio
```

**Pre-flight from the CLI**:

```bash
ai_cli vision-check --provider llamacpp --model llava \
       --url http://localhost:8080 \
       --mmproj /models/llava/mmproj-model-f16.gguf
```

Exit code `0` means every gate passed; `2` means at least one failed
(transport, model, mmproj validation, or `/props` projector status).
`--json` emits structured output for scripting.

**Caveats**:

* Projector and base model must be a matched pair (same architecture,
  same embedding dimensions). The library only validates the magic and
  size; the runtime does the real compatibility check at load time.
* `KoboldCpp` is currently excluded from `vision_supported_for`. If you
  need vision via Kobold, that path is not yet wired (separate batch).
* `mmproj_path` is a **hint**: the library never injects it into HTTP
  request bodies (the OpenAI-compat schema has no field for it). The
  server must be started with the projector before requests arrive.

### Embedded launcher — `EmbeddedLlamaServer` (V90.27)

If you want the library itself to spawn and supervise `llama-server`
(rather than starting it externally), use `embedded_server`:

```rust
use std::time::Duration;
use ai_assistant::{EmbeddedLlamaServer, LlamaServerConfig};

let config = LlamaServerConfig::builder(
        "/usr/local/bin/llama-server",
        "/models/llava-7b.Q4_K_M.gguf",
    )
    .mmproj("/models/llava/mmproj-model-f16.gguf")
    .host("127.0.0.1")
    .port(0)                     // 0 → auto-pick a free port
    .ctx_size(4096)
    .n_gpu_layers(35)
    .ready_timeout(Duration::from_secs(30))
    .build();

let mut server = EmbeddedLlamaServer::start(config)?;
server.wait_until_ready(None)?;  // polls /health
let base_url = server.base_url(); // e.g. "http://127.0.0.1:42171"
// ... point your AiConfig at base_url and run inference ...
// `server` killed automatically on Drop, even if a panic unwinds.
```

Validation enforced before spawn:
- Path traversal (`..`) rejected for binary, model, and mmproj paths.
- NUL bytes rejected in `extra_args` and `host`.
- File existence + regular-file checks for binary and model.
- mmproj validated through `MultimodalProjector::from_path`.
- Explicit ports below 1024 rejected (use `0` to auto-pick).

`EmbeddedLlamaServer::Drop` kills the child and waits — no zombies.
The launcher does not retry on crash; check `is_running()` and
restart explicitly if you need supervision.

---

## 20. Structured Output

**What**: Ask an LLM for a response with a given JSON schema and check that it has it. The request is a prompt: it does not force the model. For output that cannot leave the schema, see Constrained Decoding.

**Why**: When you need machine-readable output (not free text), schemas ensure the response has the right fields and types.

```rust
use ai_assistant::{JsonSchema, SchemaBuilder, SchemaProperty, SchemaValidator};

// Define schema
let schema = JsonSchema::new("sentiment")
    .with_property("sentiment", SchemaProperty::string()
        .with_enum(vec!["positive".into(), "negative".into(), "neutral".into()]))
    .with_property("confidence", SchemaProperty::number()
        .with_minimum(0.0).with_maximum(1.0))
    .with_required("sentiment")
    .with_required("confidence");

// Generate instruction prompt
let user_question = "How does this review feel? 'Works like a charm.'";
let prompt = format!("{}\n{}", user_question, schema.to_prompt());
println!("{prompt}");

// Validate response (this value stands in for the model's answer, already parsed)
let json_response = serde_json::json!({ "sentiment": "positive", "confidence": 0.93 });
let validation = SchemaValidator::validate(&json_response, &schema);
if !validation.valid {
    println!("Errors: {:?}", validation.errors);
}
assert!(validation.valid);

// Pre-built schemas
let sentiment_schema = SchemaBuilder::sentiment_analysis();
let entity_schema = SchemaBuilder::entity_extraction();
```

### Structured Output Enforcer

For output that must be valid JSON of a given shape. `validate_and_extract`, shown here, checks one answer; `enforce` asks the model again, up to `max_retries` attempts in total. A property is optional unless you add `.with_required("name")`:

```rust
use ai_assistant::{
    StructuredOutputEnforcer, StructuredOutputGenerator, EnforcementConfig,
    JsonSchema, SchemaProperty,
};

let mut generator = StructuredOutputGenerator::new();
// A schema is registered under its own name, here "sentiment"
generator.register_schema(
    JsonSchema::new("sentiment")
        .with_property("sentiment", SchemaProperty::string()
            .with_enum(vec!["positive".to_string(), "negative".to_string(), "neutral".to_string()]))
        .with_property("confidence", SchemaProperty::number()),
);

let enforcer = StructuredOutputEnforcer::new(generator, EnforcementConfig::default());

// Build a constrained prompt that instructs the LLM to output valid JSON
// (`None` when no schema has that name)
let prompt = enforcer
    .build_constrained_prompt("sentiment", "How do you feel about Rust?")
    .ok_or("unknown schema")?;
assert!(prompt.starts_with("How do you feel about Rust?"));

// Stand-in for what a model answered to `prompt`
let llm_response = r#"Sure! {"sentiment": "positive", "confidence": 0.9} Hope that helps."#;

// Validate and extract JSON from a response (handles markdown fences, extra text)
let result = enforcer.validate_and_extract("sentiment", llm_response);
match &result {
    Ok(json) => println!("Valid: {}", json),
    Err(errors) => println!("Errors: {:?}", errors),
}
assert_eq!(result, Ok(serde_json::json!({"sentiment": "positive", "confidence": 0.9})));
```

---

## 21. Model Profiles

**What**: Pre-defined generation settings (temperature, top_p, etc.) for different use cases.

**Why**: A "coding" task needs low temperature (precise), while "creative writing" needs high temperature (varied).

```rust
use ai_assistant::{ProfileApplicator, ProfileManager};

// new() comes loaded with the built-in profiles
let manager = ProfileManager::new();

// Available: balanced, creative, precise, coding, conversational, concise,
// detailed, translation, roleplay
let profile = manager.get_profile("coding").ok_or("no such profile")?;
println!("Temperature: {}", profile.temperature);
assert_eq!(profile.temperature, 0.2);

// A profile does not rewrite an AiConfig. The applicator renders it as the
// request parameters of a backend (OpenAI, Ollama or Kobold naming)...
let options = ProfileApplicator::to_ollama_params(profile);
assert_eq!(options["top_k"], 30);
assert_eq!(options["num_predict"], 4096);

// ...and appends the profile's instruction to a system prompt
let system = ProfileApplicator::apply_system_modifier(profile, "You are a helpful assistant.");
assert!(system.starts_with("You are a helpful assistant.\n\nWrite clean, well-documented code."));
```

---

## 22. Prompt Templates

**What**: Reusable prompt patterns with `{{variable}}` substitution.

**Why**: Common tasks (code review, translation, summarization) always need similar prompts. Templates avoid repetition.

```rust
use ai_assistant::{template_values, TemplateManager};

let manager = TemplateManager::with_builtins();
assert_eq!(manager.list().len(), 7);

// Available: code_review, translation, explain, bug_fix, summarize, api_docs, refactor
let prompt = manager.render("code_review", &template_values! {
    "code" => "fn main() { ... }",
    "language" => "Rust",
})?;
assert!(prompt.starts_with("Please review the following Rust code:"));
```

---

## 23. Model Routing

**What**: Automatically selects the best available model based on the task type.

**Why**: A coding task benefits from a code-specialized model, while a creative task benefits from a general model. Don't make the user choose.

```rust
use ai_assistant::{AiProvider, ModelInfo, ModelRequirements, ModelRouter, TaskType};

let router = ModelRouter::new();

// Auto-detect task type from the query (by keywords: "implement" and "function")
let task = ModelRouter::detect_task_type("Implement a function to sort an array");
assert_eq!(task, TaskType::Coding);

// Normally `assistant.available_models`, once the provider has listed them
let available_models = vec![
    ModelInfo::new("mistral:7b", AiProvider::Ollama),
    ModelInfo::new("qwen2.5-coder:7b", AiProvider::Ollama),
    ModelInfo::new("codellama:13b", AiProvider::Ollama),
];

// Select best model for the task
let requirements = ModelRequirements::for_task(task)
    .with_min_context(8000);

let best = router.select_best(&available_models, &requirements);
assert_eq!(best.map(|m| m.name.as_str()), Some("qwen2.5-coder:7b"));
```

> **See also**: [Section 136 — Advanced Model Routing](#136-advanced-model-routing-bandit--nfadfa-pipeline) for the self-learning bandit + NFA/DFA routing pipeline with MCP runtime control.

---

## 24. Cost Estimation

**What**: Track and budget API usage costs per model and provider.

**Why**: When using paid APIs, you need visibility into spending and the ability to set limits.

```rust
use ai_assistant::{CostEstimator, CostTracker, BudgetManager};

let estimator = CostEstimator::new();
let mut tracker = CostTracker::new();

// Estimate cost for a request
let estimate = estimator.estimate("gpt-4", "openai", 1000, 500);
println!("Cost: {}", estimate.format()); // $0.06 USD (1000 in / 500 out)

tracker.add(estimate);
println!("{}", tracker.summary());

// A model that is not in the price table has no price, and says so. It is not
// charged at somebody else's: add yours with `add_pricing`.
let unknown = estimator.estimate("brand-new-model", "openai", 1000, 500);
assert!(!unknown.is_priced());

// Budget limits
let budget = BudgetManager::new()
    .with_daily_limit(5.0)
    .with_request_limit(0.50);

if budget.check(0.10).is_exceeded() {
    println!("Budget exceeded!");
}
```

---

## 25. Response Caching

**What**: Cache LLM responses so identical (or similar) questions don't need regeneration. "Similar" is lexical: the share of words two queries have in common, compared with `similarity_threshold`. It is not semantic -- "What is Rust?" and "What's Rust?" share one word of four and do not match at 0.85.

**Why**: LLM calls are slow and expensive. Caching identical or near-identical queries saves both.

```rust
use ai_assistant::{ResponseCache, CacheConfig};
use std::time::Duration;

let mut cache = ResponseCache::new(
    CacheConfig::default()
        .with_max_entries(1000)
        .with_default_ttl(Duration::from_secs(3600))
        .with_fuzzy_matching(true)          // Similar queries match cached responses
        .with_similarity_threshold(0.85),   // How similar is "similar enough"
);

// Cache a response
cache.put(
    "What is ownership in Rust and why does it matter?",
    "llama-3",
    "Ownership is...",
    50,
    Some("factual"),
);

// Get from cache (fuzzy matching). Similarity is word overlap: shared words / all
// distinct words. This query adds one word to the cached ten: 10/11 = 0.91 >= 0.85
let cached = cache.get("So what is ownership in Rust and why does it matter?", "llama-3");
assert!(cached.is_some());
if let Some(response) = cached {
    println!("Cached: {}", response.content);
}

println!("Hit rate: {:.1}%", cache.stats().hit_rate() * 100.0);
```

---

## 26. Conversation Memory

**What**: Long-term memory with decay - remembers facts, preferences, and goals across sessions.

**Why**: Conversations are ephemeral. Memory lets the assistant remember important things even after sessions end.

```rust
use ai_assistant::{MemoryManager, MemoryConfig};

let mut memory = MemoryManager::new(MemoryConfig::default());

// Remember with importance weight (decays over time)
memory.remember_fact("User prefers Rust", 0.8);
memory.remember_preference("Concise explanations");
memory.remember_goal("Learn systems programming");

// Recall relevant memories for a query
let memories = memory.recall("What programming language?");

// Build context for prompts (within token budget)
let context = memory.build_context("Tell me about Rust", 500);
```

---

## 27. Embedding Cache

**What**: Cache computed embedding vectors so the same text doesn't need re-embedding.

**Why**: Embedding computation (converting text to vectors) is expensive. Caching avoids redundant work.

```rust
use ai_assistant::{SharedEmbeddingCache, EmbeddingCacheConfig, cosine_similarity};
use std::time::Duration;

let cache = SharedEmbeddingCache::new(
    EmbeddingCacheConfig::default()
        .with_max_entries(10000)
        .with_ttl(Duration::from_secs(86400)),
);

cache.set("hello world", "text-embedding", vec![0.1, 0.2, 0.3]);

// Stand-in: in real use this is the embedding of another text, computed by the model
let other_embedding: Vec<f32> = vec![0.1, 0.2, 0.25];

if let Some(embedding) = cache.get("hello world", "text-embedding") {
    let similarity = cosine_similarity(&embedding, &other_embedding);
    println!("Similarity: {:.3}", similarity);
}

println!("Hit rate: {:.1}%", cache.stats().unwrap().hit_rate() * 100.0);
```

---

## 28. Streaming Metrics

**What**: Real-time metrics about generation performance.

**Why**: Know how fast your LLM is generating, detect slowdowns, and track time-to-first-token.

```rust
use ai_assistant::{MetricsConfig, StreamingMetrics};

let mut metrics = StreamingMetrics::with_config(MetricsConfig::default());
metrics.start();

// Record tokens as they arrive
metrics.record_tokens(1);

let snapshot = metrics.snapshot();
// Both are `None` until there is something to measure. The rate needs at least
// `min_tokens_for_rate` tokens (5 by default) spread over more than 1 ms, so
// with the single token recorded above there is no rate yet.
if let Some(rate) = snapshot.current_tokens_per_second {
    println!("Tokens/second: {:.1}", rate);
}
if let Some(ttft) = snapshot.time_to_first_token {
    println!("Time to first token: {}ms", ttft.as_millis());
}
```

---

## 29. Retry & Circuit Breaker

**What**: Automatic retry with exponential backoff, plus circuit breaker to stop hammering a failing service.

**Why**: Network requests fail. Retries handle transient failures. Circuit breakers prevent cascading failures when a service is down.

```rust
use ai_assistant::{retry, ResilientExecutor, RetryConfig, RetryExecutor};
use std::time::Duration;

// Stand-in for a network call: the connection is refused the first time it is
// called, and it answers from then on.
let mut calls = 0;
let mut some_fallible_operation = || -> anyhow::Result<u32> {
    calls += 1;
    if calls == 1 {
        return Err(anyhow::anyhow!("connection refused"));
    }
    Ok(42)
};

// Simple retry with backoff. One argument: `retry` applies
// `RetryConfig::default()` itself, so there is nothing to pass here.
let result = retry(|| some_fallible_operation())?;
assert_eq!(result, 42); // the first attempt failed and the retry answered

// To choose the policy, build the executor with it. `execute` returns a
// RetryResult (attempts, error history), not a plain Result.
let executor = RetryExecutor::new(RetryConfig::default().with_max_retries(5));
let outcome = executor.execute(|_| some_fallible_operation());
assert!(outcome.success);
assert_eq!(outcome.value, Some(42));
assert_eq!(outcome.attempts, 1); // the stand-in no longer fails

// Retry + circuit breaker together. `ResilientExecutor` builds its own
// breaker from the threshold and the recovery window -- you do not pass a
// CircuitBreaker in. It opens after 5 calls that failed even with their
// retries, and waits 30s before letting one through again.
let mut executor = ResilientExecutor::new(
    RetryConfig::default(),
    5,
    Duration::from_secs(30),
);

// Stand-in for the request to the service.
let api_call = || -> anyhow::Result<&'static str> { Ok("response") };

// This `execute` DOES return a Result, unlike RetryExecutor's.
let result = executor.execute(|_| api_call())?;
assert_eq!(result, "response");

// What the closure gets is its `Attempt`: which one it is and how long it may take.
// Nothing can stop it from outside, so it puts that limit on its request.
let hurried = RetryConfig::default().with_attempt_timeout(Some(Duration::from_secs(5)));
let outcome = RetryExecutor::new(hurried).execute(|attempt| {
    Ok(attempt.limit_or(Duration::from_secs(60)))
});
assert_eq!(outcome.value, Some(Duration::from_secs(5)));
```

---

## 30. Diff Viewer

**What**: Compare text and responses, showing additions, deletions, and similarity.

**Why**: Useful for comparing different model responses or tracking how text changes.

```rust
use ai_assistant::{diff, diff_compare_responses};

let result = diff("old text\nline 2", "new text\nline 2\nline 3");
println!("Additions: {}, Deletions: {}", result.additions, result.deletions);
println!("{}", result.to_unified("old.txt", "new.txt"));

let comparison = diff_compare_responses("The quick brown fox", "The fast brown fox jumps");
println!("Similarity: {:.1}%", comparison.similarity * 100.0);
println!("Common phrases: {:?}", comparison.common_phrases);
```

---

## 31. Advanced LLM Techniques

### Prompt Chaining
Breaking a complex task into sequential LLM calls where each output feeds the next.

### Chain of Thought (CoT) Parsing
Extracting reasoning steps from a model's "thinking out loud" response.

### Self-Consistency
Asking the same question multiple times and taking the most common answer.

### Request Coalescing
If multiple users ask the same question simultaneously, share one LLM call.

### Model Warmup
Pre-load a model before it's needed to avoid cold-start latency.

---

## 32. Security & Privacy (Advanced)

### PII Detection
Finds Personally Identifiable Information (names, emails, phones) so they can be redacted before sending to the LLM.

### Content Moderation
Filters harmful or inappropriate content in both input and output.

### Injection Detection
Catches "prompt injection" attacks where input tries to override the system prompt.

---

## 33. Quality & Reliability

### Hallucination Detection
Compares responses against known facts to catch fabricated information.

### Confidence Scoring
Assigns 0-1 confidence to responses. Low-confidence responses get flagged for review.

### Model Ensemble
Asks multiple models the same question and combines answers for reliability.

---

## 34. Internationalization

### Language Detection

```rust
use ai_assistant::LanguageDetector;

let detector = LanguageDetector::new();
let result = detector.detect("Bonjour, comment allez-vous?");
println!("{} ({:.0}%)", result.name, result.confidence * 100.0);
// French (85%)
```

Supports: English, Spanish, French, German, Italian, Portuguese, Russian, Chinese, Japanese, Korean.

### Localized Strings
Built-in translations for UI text (errors, status indicators, etc.).

### Multilingual Prompts
Adapts system prompts to the user's detected language.

---

## 35. Benchmarking

**What**: Built-in performance benchmarks for all analysis components.

```rust
use ai_assistant::{run_all_benchmarks, BenchmarkConfig, compare_results};

let config = BenchmarkConfig::default()
    .with_warmup_iterations(5)
    .with_iterations(100);

let suite = run_all_benchmarks(config.clone());
println!("{}", suite.summary());

for result in &suite.results {
    println!("{}: mean={:.2}ms, p95={:.2}ms",
        result.name, result.stats.mean_ms, result.stats.p95_ms);
}

// Compare two runs of the same benchmark for regression detection
let rerun = run_all_benchmarks(config);
let baseline = &suite.results[0];
let current = &rerun.results[0];
let comparison = compare_results(baseline, current);
println!("{}", comparison.summary);
// A negative speedup means the second run was slower than the baseline
println!("Regression: {}", comparison.mean_speedup_percent < 0.0);
```

Built-in benchmarks: token estimation, entity extraction, quality analysis, language detection, sentiment, topic detection.

### Criterion Benchmark Suite

The project also includes a Criterion-based benchmark suite for CI-reproducible performance measurement:

```bash
cargo bench --bench core_benchmarks --features full
```

Six benchmarks are included:

| Benchmark | Description |
|-----------|-------------|
| `intent_classification` | IntentClassifier over 8 representative sentences |
| `conversation_compaction_100_msgs` | ConversationCompactor over 100 messages |
| `prompt_shortener` | PromptShortener with a 500-word text |
| `sentiment_analysis` | SentimentAnalyzer over multiple sentences |
| `request_signing_hmac_sha256` | HMAC-SHA256 request signature generation |
| `template_rendering` | TemplateCategory rendering with variable substitution |

Results are written to `target/criterion/` as HTML reports with statistical analysis.

---

## 36. Provider Discovery

**What**: Find which local LLM servers are running. It sends one request to each of four configured addresses (Ollama, LM Studio, text-generation-webui and Kobold.cpp, on localhost by default); it does not scan the network.

```rust
use ai_assistant::{discover_providers, DiscoveryConfig};

// The default config probes four local servers, each at its default port:
// Ollama, LM Studio, text-generation-webui and Kobold.cpp
let config = DiscoveryConfig::default();
let providers = discover_providers(&config);

// Only the ones that answered come back; with nothing running, the list is empty
for provider in &providers {
    println!("Found: {}", provider.name());
    if provider.is_available() {
        let models = provider.list_models()?;
        println!("  Models: {:?}", models.iter().map(|m| &m.name).collect::<Vec<_>>());
    }
}
```

---

## 37. egui Widgets

Enable with `features = ["egui-widgets"]`. Pre-built UI components for chat interfaces:

| Widget | Purpose |
|--------|---------|
| `chat_message()` | Render a message bubble |
| `streaming_response()` | Show current response with spinner |
| `model_selector()` | Model dropdown |
| `context_usage_bar()` | Context window usage bar |
| `session_list()` | Sidebar session list |
| `chat_input()` | Single-line input with send |
| `chat_input_multiline()` | Multi-line with Ctrl+Enter |
| `suggestions()` | Suggestion button row |
| `welcome_screen()` | Centered welcome with suggestions |
| `connection_status()` | Provider connection indicator |
| `rag_controls()` | RAG enable/disable checkboxes |
| `rag_status_compact()` | Compact RAG stats |
| `rag_status_panel()` | Detailed RAG grid |
| `NotesManager` | Complete notes management |
| `context_full_hint()` | Context full warning |

```rust
use ai_assistant::widgets::*;
use ai_assistant::AiAssistant;

struct MyApp {
    assistant: AiAssistant,
    selected: String,  // the model shown in the selector
    input: String,     // what the user is typing
    knowledge: String, // what RAG retrieved for this conversation
}

impl MyApp {
    fn show(&mut self, ui: &mut egui::Ui) {
        let colors = ChatColors::default();

        connection_status(ui, self.assistant.is_fetching_models, self.assistant.available_models.len());

        if let Some(model) = model_selector(ui, &mut self.selected, &self.assistant.available_models) {
            self.assistant.config.selected_model = model.name;
        }

        let usage = self.assistant.calculate_context_usage(&self.knowledge);
        context_usage_bar(ui, &usage, 120.0);

        egui::ScrollArea::vertical().show(ui, |ui| {
            for msg in self.assistant.get_display_messages() {
                chat_message(ui, msg, &colors, 400.0);
            }
        });

        if let Some(text) = chat_input(ui, &mut self.input, self.assistant.is_generating, "Ask...") {
            self.assistant.send_message(text, &self.knowledge);
        }
    }
}
```

---

## 38. Monitoring

### Latency Metrics
Response times with percentiles (p50, p95, p99) per provider.

### Conversation Analytics
Messages per session, response length, topics, time distribution.

### Prometheus Metrics
Export in Prometheus format for Grafana dashboards.

---

## 39. Adaptive Thinking

**What**: Automatically adjusts the reasoning depth, temperature, answer length, RAG tier, and chain-of-thought prompting based on heuristic analysis of the user's query — without any LLM call.

**Why**: A greeting like "hi" doesn't need low-temperature chain-of-thought reasoning, and a deep comparison query shouldn't get a one-line answer at a high temperature. Adaptive thinking makes every query use the right parameters automatically, improving both quality and efficiency.

**How it works here**: The `QueryClassifier` analyzes structural signals (word count, question marks, comparison/analysis keywords, concept count, multi-part detection) combined with intent detection from `IntentClassifier` to produce a `ThinkingStrategy`. This strategy is applied before the LLM call — modifying the system prompt and the temperature. The length is an indication to the model («Keep the response short and concise.»), never a limit: no answer is cut for it.

### Enable Adaptive Thinking

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

// Enable with defaults (disabled by default for backward compatibility)
assistant.enable_adaptive_thinking();

// Now every send_message call automatically classifies the query
// and adjusts parameters before the LLM call
assistant.send_message("hello".to_string(), "");
// → Trivial: temp=0.8, asked for a short answer, no CoT

assistant.send_message(
    "Compare the advantages of CRDTs vs OT for collaborative editing".to_string(),
    ""
);
// → Complex: temp=0.4, asked for a detailed answer, step-by-step CoT injected
```

### Manual Classification

```rust
use ai_assistant::adaptive_thinking::*;

let config = AdaptiveThinkingConfig::default().with_enabled(true);
let classifier = QueryClassifier::new(config);

let strategy = classifier.classify("What is Rust?");
assert_eq!(strategy.depth, ThinkingDepth::Simple);
assert_eq!(strategy.temperature, 0.7);
assert!(strategy.system_prompt_addition.is_empty()); // no chain-of-thought text for a simple query

let strategy = classifier.classify("Analyze the trade-offs between microservices and monolith");
assert_eq!(strategy.depth, ThinkingDepth::Complex);
assert_eq!(strategy.temperature, 0.4);
assert_eq!(strategy.rag_complexity_hint, "complex");
```

### Inspect Classification Signals

```rust
use ai_assistant::adaptive_thinking::{AdaptiveThinkingConfig, QueryClassifier};

let classifier = QueryClassifier::new(AdaptiveThinkingConfig::default());
let strategy = classifier.classify("Compare HashMap vs BTreeMap, and when should I use each?");

let signals = &strategy.signals;
assert_eq!(signals.word_count, 10);
assert!(signals.has_comparison);
// One question mark in a short query: not counted as several questions
assert!(!signals.is_multi_part);
assert_eq!(signals.concept_count, 2); // HashMap and BTreeMap
assert_eq!(signals.detected_intent, "Comparison");
```

### Custom Configuration

```rust
use std::collections::HashMap;
use ai_assistant::adaptive_thinking::*;
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

let config = AdaptiveThinkingConfig::default()
    .with_enabled(true)
    // Clamp depth to Simple..Complex (never Trivial, never Expert)
    .with_min_depth(ThinkingDepth::Simple)
    .with_max_depth(ThinkingDepth::Complex)
    // Custom temperature overrides
    .with_temperature_map(Some(HashMap::from([
        (ThinkingDepth::Simple, 0.9),
        (ThinkingDepth::Moderate, 0.7),
        (ThinkingDepth::Complex, 0.3),
    ])))
    // CoT instructions in Spanish
    .with_cot_instructions_override(Some(HashMap::from([
        (ThinkingDepth::Moderate, "Razona brevemente antes de responder.".to_string()),
        (ThinkingDepth::Complex, "Piensa paso a paso. Verifica cada paso.".to_string()),
    ])));

assistant.set_adaptive_thinking(config);
```

### How Long the Answer Should Be

The model is told whether the answer should be short or long, and minds it itself. By default that comes from how hard the query is; `length_map` changes it per depth and `adjust_length = false` says nothing. What you set in `preferences.response_length` goes first, and works with adaptive thinking off too:

```rust
use ai_assistant::{AiAssistant, LengthPreference};

let mut assistant = AiAssistant::new();
assistant.preferences.response_length = Some(LengthPreference::VeryShort);
```

To put a hard limit on what a model may write, that is `config.max_reply_tokens`, and it does cut.

### RAG Tier Priority

When adaptive thinking suggests a RAG tier but the user has also set one explicitly, the `rag_tier_priority` field is where you say which should win: `Adaptive` (the default), `Explicit` or `Highest`. `rag_tiers::tier_for_thinking` applies it and gives the tier that wins; building the pipeline with it is up to your program, because adaptive thinking changes the temperature and the chain-of-thought text and not the pipeline.

```rust
use ai_assistant::adaptive_thinking::{AdaptiveThinkingConfig, RagTierPriority};

// The setting is stored (and serialised with the rest of the configuration).
let config = AdaptiveThinkingConfig::default()
    .with_enabled(true)
    .with_rag_tier_priority(RagTierPriority::Highest);
assert_eq!(config.rag_tier_priority, RagTierPriority::Highest);
```

### Thinking Tag Parsing

Models like DeepSeek-R1 and QwQ emit `<think>...</think>` blocks with their internal reasoning. The `ThinkingTagParser` strips these from the visible response:

```rust
use ai_assistant::adaptive_thinking::{ThinkingTagParser, parse_thinking_tags};

// Non-streaming: convenience function
let result = parse_thinking_tags(
    "<think>Let me reason about this...</think>The answer is 42."
);
assert_eq!(result.visible_response, "The answer is 42.");
assert_eq!(result.thinking.as_deref(), Some("Let me reason about this..."));

// Streaming: process chunk by chunk
let mut parser = ThinkingTagParser::new(true); // true = strip thinking tags
let visible1 = parser.process_chunk("<thi");
let visible2 = parser.process_chunk("nk>internal reasoning</think>Visible text");
let visible3 = parser.finalize();

let result = parser.result();
println!("Visible: {}", result.visible_response);
println!("Thinking: {:?}", result.thinking);
```

When `transparent_thinking_parse` is enabled in config (default: true), `poll_response` automatically routes chunks through the parser — the caller sees only the visible response.

### Accessing Last Strategy

After a message is sent with adaptive thinking enabled, inspect what was applied:

```rust
use ai_assistant::{AiAssistant, MockLlmProvider, ThinkingDepth};
use std::sync::Arc;
use std::time::Duration;

let mut assistant = AiAssistant::new();
assistant.enable_adaptive_thinking();
// Stand-in for a reasoning model: it always gives this answer
assistant.set_llm_provider(Arc::new(MockLlmProvider::new(
    "<think>TOML allows comments.</think>Use TOML.",
)));

assistant.send_message("Compare JSON vs TOML for config files".to_string(), "");
while assistant.is_generating {
    assistant.poll_response();
    std::thread::sleep(Duration::from_millis(10));
}

if let Some(strategy) = &assistant.last_thinking_strategy {
    assert_eq!(strategy.depth, ThinkingDepth::Complex);
    assert_eq!(strategy.temperature, 0.4);
}

// Available once the answer is complete
if let Some(thinking) = &assistant.last_thinking_result {
    // The model's internal reasoning, and the answer without it
    assert_eq!(thinking.thinking.as_deref(), Some("TOML allows comments."));
    assert_eq!(thinking.visible_response, "Use TOML.");
}
```

### Depth Levels Reference

| Depth    | Temp | max_tokens | RAG tier   | CoT prompt     | Example query |
|----------|------|------------|------------|----------------|---------------|
| Trivial  | 0.8  | 256        | simple     | (none)         | "hello", "thanks" |
| Simple   | 0.7  | 1024       | simple     | (none)         | "What is Rust?" |
| Moderate | 0.6  | 2048       | standard   | Brief reasoning | "Explain async/await" |
| Complex  | 0.4  | 4096       | complex    | Step-by-step   | "Compare X vs Y" |
| Expert   | 0.2  | (none)     | reasoning  | Rigorous verification | Deep multi-concept analysis |

---

## 40. Provider Failover

**What**: Automatic fallback to alternative providers when the primary one fails.

```rust
use ai_assistant::{AiAssistant, AiProvider};

let mut assistant = AiAssistant::new();

// Configure fallback chain: try LM Studio, then LocalAI
assistant.configure_fallback(vec![
    (AiProvider::LMStudio, "qwen2.5:7b".to_string()),
    (AiProvider::LocalAI, "llama3:8b".to_string()),
]);
assistant.enable_fallback();

// If primary fails, fallbacks are tried automatically
assistant.send_message("Hello".to_string(), "");

// Check which provider actually responded
if let Some(provider) = assistant.last_provider_used() {
    println!("Response from: {}", provider);
}
```

---

## 41. Retry with Backoff

**What**: Automatic retry with exponential backoff for transient network errors.

**How**: The generation calls to the local and OpenAI-compatible providers are wrapped with `config.retry_config` (3 retries by default). Listing models makes a single attempt, and so do the calls of `cloud_providers`. What is retried is a refused connection, a timeout, a 429 and a 500, 502 or 504. `attempt_timeout` is how long each attempt may take; without it each call has its usual limit. In a reply that is streamed it is the limit for connecting.

```rust
use ai_assistant::{retry_with_config, AiConfig, RetryConfig};

// Custom retry for your own operations. Whether an error is retried is decided by
// its text: "connection refused", "timeout", "429", "500"... The closure stands in
// for a server that answers at the third attempt.
let mut attempts = 0;
let result = retry_with_config(RetryConfig::default(), |_| {
    attempts += 1;
    if attempts < 3 {
        Err(anyhow::anyhow!("connection refused"))
    } else {
        Ok("pong")
    }
})?;
assert_eq!(result, "pong");
assert_eq!(attempts, 3);

// AiConfig carries a retry_config field for provider calls
let mut config = AiConfig::default();
config.retry_config = RetryConfig::fast(); // 2 retries with short delays
assert_eq!(config.retry_config.max_retries, 2);
```

---

## 42. Conversation Compaction

**What**: Lightweight heuristic compaction of conversation history (no LLM call needed).

```rust
use ai_assistant::conversation_compaction::CompactionConfig;
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

// Enable auto-compaction (runs before each send while in Conversation context mode)
assistant.enable_auto_compaction();

// Or configure thresholds. CompactionConfig has no setters: start from the
// default and assign the fields
let mut config = CompactionConfig::default();
config.max_messages = 50;     // Auto-compaction triggers above 50 messages
config.target_messages = 20;  // With 20 messages or fewer nothing is compacted
config.preserve_recent = 10;  // Always keep last 10
config.preserve_first = 2;    // Always keep first 2
assistant.set_compaction_config(config);

// Manual compaction
let result = assistant.compact_conversation();
println!("Removed {} messages", result.removed_count);
```

---

## 43. API Key Rotation

**What**: API key management that fails over to the next key when the current one is rate-limited. It is not round-robin: `get_current_api_key` returns the same key on every call for as long as that key is usable, and moves on only when it is marked rate-limited (or expires, or is revoked).

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::new();

// Add keys for a provider: provider, key id, key value
assistant.add_api_key("openai", "key1", "sk-key1");
assistant.add_api_key("openai", "key2", "sk-key2");

// Get current key: the same one on every call, for as long as it is usable
let key = assistant.get_current_api_key("openai");
assert_eq!(key.as_deref(), Some("sk-key1"));

// Mark as rate-limited (auto-rotates to next key)
assistant.mark_key_rate_limited("openai", "key1");
assert_eq!(assistant.get_current_api_key("openai").as_deref(), Some("sk-key2"));
```

---

## 44. Context Size Cache

**What**: Global cache for model context window sizes, avoiding repeated API calls.

```rust
use ai_assistant::{get_model_context_size_cached, clear_context_size_cache};

// Lookup with provider API as fetcher (cached after first call)
let size = get_model_context_size_cached("llama3.2:7b", |name| {
    // fetch_model_context_size(&config, name)  // Provider API call
    None  // Falls back to static table: 128_000
});

// Clear cache (e.g., when switching providers)
clear_context_size_cache();
```

---

## 45. Journal Sessions (JSONL)

**What**: Append-only JSONL session format — each message is one line, no full rewrite.

```rust
use ai_assistant::{ChatMessage, ChatSession, JournalSession};

// A file of its own in the temp directory. A journal appends to whatever the
// file already holds, so start from none.
let path = std::env::temp_dir().join(format!("guide_journal_{}.jsonl", std::process::id()));
let _ = std::fs::remove_file(&path);
let journal = JournalSession::new(&path);

// Append messages (O(1) per message)
journal.append_message(&ChatMessage::user("Hello"))?;
journal.append_message(&ChatMessage::assistant("Hi!"))?;
journal.append_message(&ChatMessage::user("What is Rust?"))?;

// Count without loading all data. It counts the LINES of the file: one per
// message, plus the summary and metadata lines once there are any.
let count = journal.message_count()?;
assert_eq!(count, 3);

// Load all messages
let messages = journal.load_messages()?;
assert_eq!(messages.len(), 3);
assert_eq!(messages[2].content, "What is Rust?");

// Compact: summary + keep the last message. It returns how many lines the
// file lost: 3 before, 2 after (the summary and the message kept).
let removed = journal.compact("Summary of old conversation", 1)?;
assert_eq!(removed, 1);
assert_eq!(journal.load_messages()?.len(), 1);

// Migrate from ChatSession to journal: one metadata line, then the messages
let mut session = ChatSession::new("My Session");
session.messages.push(ChatMessage::user("Hello"));
let migrated_path =
    std::env::temp_dir().join(format!("guide_journal_migrated_{}.jsonl", std::process::id()));
let _ = std::fs::remove_file(&migrated_path);
let migrated = session.to_journal(&migrated_path)?;
assert_eq!(migrated.message_count()?, 2);
assert_eq!(migrated.load_messages()?.len(), 1);

let _ = std::fs::remove_file(&path);
let _ = std::fs::remove_file(&migrated_path);
```

---

## 46. Encrypted Sessions

**What**: AES-256-GCM encrypted session storage (requires `rag` feature). The crate has no function that turns a password into a key: `derive_key` is HKDF, which does not strengthen a weak one. Use a long random passphrase, or a 32-byte key of yours.

```rust
use ai_assistant::secure_backup::{derive_key, random_salt};
use ai_assistant::{ChatSession, ChatSessionStore};

// The key is 32 bytes. `derive_key` makes one from a long random passphrase; it does
// not strengthen a weak password. Keep the salt: without it the key cannot be rebuilt.
let salt = random_salt();
let key: [u8; 32] = derive_key("a long random passphrase", &salt);

let mut store = ChatSessionStore::new();
store.save_session(ChatSession::new("Private session"));
let path = std::env::temp_dir().join(format!("guide_sessions_{}.enc", std::process::id()));

// Save encrypted
store.save_encrypted(&path, &key)?;

// Load encrypted (returns empty store if file doesn't exist)
let loaded = ChatSessionStore::load_encrypted(&path, &key)?;
assert_eq!(loaded.sessions.len(), 1);

// With any other key it is an error, not an empty store
assert!(ChatSessionStore::load_encrypted(&path, &[0u8; 32]).is_err());

std::fs::remove_file(&path)?;
```

---

## 47. Binary Storage

**What**: Internal storage abstraction using bincode + gzip compression. **A debug build also writes a readable copy** of every file it saves, with `.debug.json` added to the name: do not run one over private data.

```rust
use ai_assistant::internal_storage::{
    dump_as_json, file_info, load_internal, save_internal, StorageFormat,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct MyData {
    value: i32,
}

let my_data = MyData { value: 42 };
let path = std::env::temp_dir().join(format!("guide_data_{}.bin", std::process::id()));

// Save (auto-selects binary or JSON based on features). A debug build also writes a
// readable copy next to the file, with `.debug.json` added to its name
save_internal(&my_data, &path)?;

// Load (auto-detects format — reads both legacy JSON and binary)
let data: MyData = load_internal(&path)?;
assert_eq!(data, my_data);

// Debug: dump binary file as JSON
let json = dump_as_json::<MyData>(&path)?;
assert!(json.contains("\"value\": 42"));

// Inspect file metadata
let info = file_info(&path)?;
assert_eq!(info.format, StorageFormat::Binary); // with the `binary-storage` feature
println!("Format: {}, Size: {} bytes", info.format, info.size_bytes);
```

---

## 48. Log Redaction

**What**: Strip sensitive data from log output.

```rust
use ai_assistant::log_redaction::redact;
use ai_assistant::safe_log;

let safe = redact("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def");
assert!(!safe.contains("eyJhbG"));

let safe = redact("postgres://user:s3cret@db:5432/mydb");
assert!(!safe.contains("s3cret"));

// Macro: redacts, then logs at `warn` level (your crate needs `log`)
let sensitive_data = "Bearer eyJhbGciOiJIUzI1NiJ9.abc.def";
safe_log!("API response: {}", sensitive_data);
```

---

## 49. HTTP Client Port

**What**: the one place in the crate that decides how HTTP is spoken — methods, headers,
timeouts, body limits, redirects, and connection pooling.

```rust
use ai_assistant::{HttpClient, HttpMethod, HttpRequest, UreqClient};
use std::time::Duration;

let request = HttpRequest::post_json(
    "http://localhost:11434/api/chat",
    &serde_json::json!({"model": "llama3.1:8b"}),
)?
.header("Authorization", "Bearer a-token")
.timeout(Duration::from_secs(60));

let response = UreqClient.send(&request)?;
```

**The one thing a caller must know: `Ok` does not mean 2xx.** A rejection comes back as
`Ok` with its status, headers and **body** — because that body is where the server
explains itself, and `ureq`'s `Error::StatusCode` carries no response at all. So every
call site decides, explicitly:

```rust
use ai_assistant::HttpResponse;

// Stand-in for what `UreqClient.send(&request)?` returns
let response = HttpResponse {
    status: 429,
    headers: vec![("Retry-After".to_string(), "30".to_string())],
    body: b"rate limit exceeded".to_vec(),
};

if response.is_success() {
    let body = response.json()?;
    println!("{}", body);
} else {
    // The provider's message, and its Retry-After, are still here.
    assert_eq!(response.header("retry-after"), Some("30"));
    eprintln!("HTTP {}: {}", response.status, response.text()?);
}

// Or, when a non-2xx is simply an error, `response.error_for_status()?`: the body
// goes into the message.
let error = response.error_for_status().unwrap_err();
assert_eq!(error.to_string(), "HTTP 429: rate limit exceeded");
```

Also available: `send_streaming` (the body stays a `Read`, for SSE and for downloads
too big to buffer), `HttpRequest::json` for a JSON body with any method, and
`HttpMethod::from_name` for a method that arrives as a string — it returns `Option`, with
no silent fall back to `GET`.

### Long-lived connections: watch the silence, not the clock

A total timeout is the wrong instrument for a token stream or a multi-gigabyte download,
and it is wrong in **both** directions: set it short and it kills a legitimate six-minute
generation; set it long and you wait that same six minutes to notice the server died.

`HttpRequest::long_lived(total, stall)` sets the two halves of the decision together:

```rust
use ai_assistant::{HttpRequest, DEFAULT_LONG_LIVED_TIMEOUT, DEFAULT_STALL_TIMEOUT};
use std::time::Duration;

// A download: one hour of total budget as a ceiling, 60 s of silence as the policy.
let url = "https://example.com/model.gguf";
let request = HttpRequest::get(url)
    .long_lived(DEFAULT_LONG_LIVED_TIMEOUT, DEFAULT_STALL_TIMEOUT);
assert_eq!(request.timeout, Duration::from_secs(3600));
assert_eq!(request.stall_timeout, Some(Duration::from_secs(60)));
```

The *stall* timeout restarts on every read, so a slow-but-alive transfer finishes while a
silent socket fails in seconds. The *total* is only a ceiling, so a connection that
dribbles one byte a minute cannot hold a thread forever.

Two traps worth naming:

- **A stall timeout alone does nothing.** On the default 30 s total, the total cuts first
  and the stall never fires. That is why `long_lived` takes both — `stall_timeout()` alone
  is for requests that already carry a generous total.
- **It is wrong for a non-streaming generation.** A buffered completion sends no bytes
  until it is done, so "no bytes for N seconds" is just a total timeout with a different
  name — and it would kill a long answer. The streaming routes in `providers.rs` use it;
  the buffered ones deliberately do not.

For LLM streaming the values are configuration, not constants: `AiConfig::stream_timeouts`
(`StreamTimeouts { total_secs, stall_secs }`, default 1800/180), also settable from a
config file as `generation.stream_timeout_secs` and `generation.stream_stall_secs`. The
stall default is 180 s and not 30 s because a cold model load can take minutes before the
first token — 166 s, measured on this repository's own hardware.

Connections are pooled process-wide: `UreqClient` is a unit struct and the pooling lives
in a shared agent behind it, so call sites get it without asking.

### Injecting a different client

The port is being made injectable module by module, because a port you can only use with
its one concrete implementation does not decouple anything. Two shapes, both already in
the crate:

```rust
use ai_assistant::vllm_capability::probe_vllm_with;
use ai_assistant::{CannedHttpClient, HealthCheckConfig, HealthChecker};
use std::sync::Arc;

// Any type that implements `HttpClient`. This one, from the `test-utils` feature,
// gives the same answer to every request without touching the network.
let my_client = Arc::new(CannedHttpClient::new(200, r#"{"data": [{"id": "llama3"}]}"#));

// A struct that holds one: `with_http_client` on the builder.
let mut checker =
    HealthChecker::new(HealthCheckConfig::default()).with_http_client(my_client.clone());
assert!(checker.check("vllm", "http://localhost:8000").healthy);

// A free function: the `_with` suffix takes the client, the short name keeps the
// convenient default (`probe_vllm`).
let capability = probe_vllm_with(&*my_client, "http://localhost:8000")?;
assert!(capability.has_model("llama3"));
```

What this buys is not abstraction for its own sake. It is the only way to test the rules
a module actually encodes. `HealthChecker` had an escape hatch before — `with_check_fn`,
which takes a closure — but it replaces the *whole* check, so a test using it never
reaches this module's own rule: that a **4xx counts as healthy**, because what a health
probe measures is that the server answers, not that the route exists. That rule shipped
untested for as long as the module existed. Same for the four rules in `probe_vllm`: they
needed a live vLLM, so none had a test.

`providers.rs` (V447) is the same story twice over. Its
`ResilientProviderRegistry::check_health` grades a provider in three bands, and the middle
one is an opinion: **3xx and 4xx are `Degraded`, not `Unhealthy`**, because the server
answered. Proving that needed a server returning 404 on demand, so it had no test at all
until the registry took an `Arc<dyn HttpClient>`.

And it is where injection can most easily be done *badly*. `fetch_model_context_size`
dispatches over twenty providers and three of those branches speak HTTP: injecting at the
entry point only would leave the branches on `UreqClient`, which is the original defect
wearing a parameter. The client is threaded through all eight calls, and a test with a
request-counting double asserts it arrives — if it stopped at the door the count would be
zero.

The boundary, so it does not read as an oversight: `generate_response` and
`generate_response_streaming` do **not** touch `UreqClient`. They go through
`llm_provider::raw_provider_from_config(..)`, the phase-3 adapter factory, so injecting the
port there means changing that factory and its adapters.

```rust
use ai_assistant::{fetch_ollama_models_with, CannedHttpClient};

// Stand-in for an Ollama server (`test-utils` feature)
let my_client = CannedHttpClient::new(200, r#"{"models": [{"name": "llama3:8b"}]}"#);

// Three of these functions can be called from another crate:
// `fetch_ollama_models_with`, `fetch_openai_models_with` and `fetch_kobold_models_with`.
let models = fetch_ollama_models_with(&my_client, "http://localhost:11434")?;
assert_eq!(models[0].name, "llama3:8b");
assert_eq!(my_client.seen().url, "http://localhost:11434/api/tags");
```

Done so far: `health_check`, `vllm_capability`, `providers`. Eight of the eleven migrated
modules still instantiate `UreqClient` directly — `academic_search` (16 sites) is now the
biggest.

### Test doubles for consumers: the `test-utils` feature

Four of the doubles this crate uses for its own tests are available to you, behind
`test-utils` (off by default — a mock server in a release binary helps nobody):

```toml
[dev-dependencies]
ai_assistant = { version = "0.2", features = ["test-utils"] }
```

- **`MockHttpServer`** — listens on localhost, serves queued responses, and records what
  reached the wire: method, path, body, raw headers, and how many TCP *connections* were
  opened (which is how connection reuse becomes observable without timing anything).
- **`StallingServer`** — sends headers, then part of the body, then goes quiet *without
  closing*. For testing stall timeouts, and for the opposite case: `dribbling(bytes, gap)`
  delivers the whole body a byte at a time, which is the only way to tell a per-read
  timeout from a total one.

- **`CannedHttpClient`** — implements `HttpClient` itself, so it replaces the *transport*
  instead of the server: it answers a prepared status and body, or a `sequence` of them with
  the last one repeating, and it records what went out — `seen()` for the last request,
  `calls()` for how many, `served()` for the statuses it really served. This is the one to
  reach for when the code under test *builds* its own URL
  (`https://{domain}/robots.txt`) and there is nowhere to point a server at.
- **`FailingHttpClient`** — every send is an `Err`. It is the case that separates "the server
  said no" from "there was no server", which behind this port are different things: a non-2xx
  arrives as `Ok` with a status, and only a transport failure is `Err`.

Until V443 the first two were `#[cfg(test)]`, so writing `MockHttpServer::start()` in another
crate did not compile and the only option was hand-rolling a TCP server — exactly the work
these two already did in here. The other two made the same move in V473, when a second module
needed the same double and copying it would have left two places to remember this port's trap
in, and one to forget it in.

`MockHttpClient` stays internal: it pins the status at 200, which makes it the wrong tool
for most things a consumer wants to test — `CannedHttpClient` is the general version of it.

Writing your own is still fine, and it is **two** required methods, not one: `send` and
`send_streaming`. This sentence said "one" until V473, and so did the doc comment on `send`;
what showed it was that both doubles added that day had to write a `send_streaming` that
bails. The other three (`get_json`, `post_json`, `post_streaming`) derive from those two. See
"Injecting a different client" above for where to hand your client in.

---

## 50. Vector Database Backends

**What**: Pluggable vector storage backends for semantic search at different scales.

**Feature flags**:
- `embeddings` — enables the base VectorDb trait and InMemoryVectorDb
- `vector-lancedb` — adds LanceDB embedded backend

> **Setting `dimensions` from outside the crate.** `VectorDbConfig` is `#[non_exhaustive]`,
> so the struct-literal syntax these examples used until V433
> (`VectorDbConfig { dimension: 384, ..Default::default() }`) does not compile outside this
> crate, besides naming the field wrong: it is `dimensions`. Start from
> `VectorDbConfig::default()` and use its setters (`with_dimensions`, `with_distance_metric`,
> `with_collection_name`, `with_max_vectors`, `with_qdrant_url`, `with_qdrant_api_key`), or set
> the same things on `VectorDbBuilder` (`.dimensions(384)`). This note said until V575 that the
> dimension could not be set from outside; that stopped being true when the setters arrived.

### Deleting: `delete()` answers locally, `delete_detailed()` asks the server

`delete() -> AiResult<bool>` means **"something stopped being where it was"**. In the six
remote backends that bool was, until V444, computed purely from the local cache — the
server's reply was discarded — so with the backend down or answering 401 it returned
`Ok(true)` while the vector was still in the index, ready to reappear on the next start
with an empty cache.

`delete_detailed()` returns both halves of the question:

```rust
use ai_assistant::{DeleteConfirmation, InMemoryVectorDb, VectorDb, VectorDbConfig};

// The in-memory backend; a remote one is asked in the same way
let mut db = InMemoryVectorDb::new(VectorDbConfig::default()); // 384 dimensions
db.insert("vec_1", vec![0.1; 384], serde_json::json!({ "source": "doc1.md" }))?;

let outcome = db.delete_detailed("vec_1")?;
if !outcome.confirmed_by_server() {
    // The local copy is gone; the server never said so.
    eprintln!("unconfirmed delete: {}", outcome.unconfirmed_reason().unwrap_or("?"));
}
match outcome.server {
    DeleteConfirmation::Deleted => {}                       // the server accepted
    DeleteConfirmation::NotFound => {}                      // the server said it is not there
    DeleteConfirmation::Unconfirmed { .. } => {}            // nobody confirmed anything
    _ => {}                                                 // `#[non_exhaustive]`
}

// With no server to ask, the answer is the local one
assert_eq!(outcome.server, DeleteConfirmation::Deleted);
assert!(outcome.removed_locally);
assert_eq!(db.delete_detailed("vec_1")?.server, DeleteConfirmation::NotFound);
```

Two things worth knowing before you read a result:

- **`Deleted` is not a claim that it existed.** A delete is idempotent in several
  backends — Pinecone answers 200 whether the id is there or not — so absence arrives as
  `Deleted` too. What the variant guarantees is that the server spoke and accepted.
  Elasticsearch *does* distinguish, so there `NotFound` is a real answer.
- **The server's verdict and the local copy are orthogonal**, which is why they are two
  fields and not three enum variants. A server can say "not there" while the local cache
  did have it; collapsing that into one value is what the first version of this type got
  wrong, and an existing test caught it.

Implementations with no remote server — in-memory, HNSW, LanceDB, pgvector — inherit the
trait's default, which is correct for them: what `delete()` says is the whole truth,
because there is nobody else to ask.

```rust
use ai_assistant::vector_db::{VectorDb, VectorDbBuilder};

// In-memory is the builder's default backend; `.in_memory()` says it in view
let mut db = VectorDbBuilder::new()
    .in_memory()
    .dimensions(384)
    .build()?;

// Insert vectors: the metadata is any JSON value
let metadata = serde_json::json!({ "source": "doc1.md" });
db.insert("vec_1", vec![0.1; 384], metadata)?;

// Search
let results = db.search(&vec![0.1; 384], 5, None)?;
for result in &results {
    println!("{}: score={:.4}", result.id, result.score);
}
assert_eq!(results.len(), 1);
assert_eq!(results[0].id, "vec_1");
assert!(results[0].score > 0.99);

// Health check: `true` when the backend answers (in memory, always)
let healthy = db.health_check()?;
let info = db.backend_info();
println!("Backend: {}, healthy: {}", info.name, healthy);
assert!(healthy);
assert_eq!(info.name, "InMemory");
```

### LanceDB Backend (Tier 2)

**Feature flag**: `vector-lancedb`

```rust
use ai_assistant::vector_db::{VectorDb, VectorDbBuilder};

// A directory of its own for the Lance files (created if missing)
let path = std::env::temp_dir().join("guide_lance_vectors");
let mut db = VectorDbBuilder::new()
    .lance(path.to_string_lossy().into_owned())  // Path to LanceDB directory
    .dimensions(384)
    .build()?;

// Same API as InMemory — all VectorDb trait methods work
let metadata = serde_json::json!({ "source": "doc1.md" });
db.insert("vec_1", vec![0.1; 384], metadata)?;
let results = db.search(&vec![0.1; 384], 5, None)?;

// Backend info
let info = db.backend_info();
println!("{}: tier {}, persistence={}", info.name, info.tier, info.supports_persistence);
assert_eq!((info.name, info.tier, info.supports_persistence), ("LanceDB", 2, true));
```

### Qdrant Backend (Tier 3)

```rust
use ai_assistant::vector_db::{VectorDb, VectorDbBuilder};

// Connects to the server and creates the collection if it is missing
let mut db = VectorDbBuilder::new()
    .qdrant("http://localhost:6333")
    .collection_name("my_collection")
    .dimensions(384)
    .build()?;

// Same VectorDb trait API
let metadata = serde_json::json!({ "source": "doc1.md" });
db.insert("vec_1", vec![0.1_f32; 384], metadata)?;
let results = db.search(&vec![0.1_f32; 384], 5, None)?;
```

### Migrating Between Backends

```rust
use ai_assistant::vector_db::{migrate_vectors, VectorDb, VectorDbBuilder};

let mut source_db = VectorDbBuilder::new().in_memory().dimensions(3).build()?;
source_db.insert("vec_1", vec![0.1, 0.2, 0.3], serde_json::json!({ "source": "doc1.md" }))?;
source_db.insert("vec_2", vec![0.4, 0.5, 0.6], serde_json::json!({ "source": "doc2.md" }))?;

// Any other backend, with the same dimensions. With the `vector-lancedb` feature,
// `.lance("./my_vectors")` in place of `.in_memory()` keeps them on disk
let mut target_db = VectorDbBuilder::new().in_memory().dimensions(3).build()?;

// Export from one, import to the other
let result = migrate_vectors(&*source_db, &mut *target_db)?;
assert_eq!((result.exported, result.imported), (2, 2));
```

### Hybrid Search (Vector + Keyword)

`HybridVectorSearch` re-scores what the vector search returned. It takes the top `limit * 2`
results by vector similarity and adds a keyword score to each: the share of the query's words
found in that result's metadata. There is no text index, so a document the vector search did
not return cannot be found by its keywords.

```rust
use ai_assistant::vector_db::{HybridVectorSearch, InMemoryVectorDb, VectorDb, VectorDbConfig};

let vector_db = InMemoryVectorDb::new(VectorDbConfig::default()); // 384 dimensions
// vector weight, keyword weight (0.7 and 0.3 are also the defaults)
let mut hybrid = HybridVectorSearch::new(vector_db).with_weights(0.7, 0.3);

// There is no separate text index: the keyword half looks for the query words
// in the metadata of what the vector search returned, so the text goes there
let metadata = serde_json::json!({ "text": "The quick brown fox" });
hybrid.vector_db_mut().insert("doc1", vec![0.1_f32; 384], metadata)?;
let results = hybrid.search(&vec![0.1_f32; 384], "brown fox", 5, None)?;
assert_eq!(results[0].id, "doc1");
```

### Backend Comparison

| Backend | Feature Flag | Persistence | Server | Scale | Use Case |
|---------|-------------|-------------|--------|-------|----------|
| InMemory | `embeddings` | No | No | <50K vectors | Prototypes, tests |
| LanceDB | `vector-lancedb` | Yes | No | 50K-10M | Production, single-user |
| Qdrant | `embeddings` | Yes | Yes | 10M+ | Multi-user, clusters |

---

## 51. Distributed Computing

**What**: Parallel data processing, conflict-free replicated data types (CRDTs), and a distributed hash table (DHT). The types in this section work inside one process: `Dht::put` and `get` use this node's own storage, and `DistributedCoordinator::submit_job` runs the job on this machine. Sending anything to another node is the `distributed-network` feature (section 52).

**Feature flag**: `distributed`

### Parallel MapReduce

```rust
use ai_assistant::distributed::{
    DataChunk, MapOutput, MapReduceConfig, MapReduceJob, ReduceOutput,
};
use std::sync::Arc;

// Word count example. Keys are text, values are bytes: here every word maps to "1"
let mut job = MapReduceJob::new(
    "word-count",
    Arc::new(|chunk: &DataChunk| {
        String::from_utf8_lossy(&chunk.data)
            .split_whitespace()
            .map(|word| MapOutput::from_string(word, "1"))
            .collect::<Vec<MapOutput>>()
    }),
    // One call per word, with all the values that word got
    Arc::new(|word: &str, values: Vec<Vec<u8>>| {
        ReduceOutput::from_string(word, values.len().to_string())
    }),
)
.with_config(MapReduceConfig::default());

job.add_inputs(vec![
    DataChunk::new("chunk_0", b"hello world hello".to_vec()),
    DataChunk::new("chunk_1", b"world rust hello".to_vec()),
]);

// Results computed in parallel using rayon's work-stealing thread pool, in no
// particular order
let mut results = job.execute()?;
results.sort_by(|a, b| a.key.cmp(&b.key));
let counts: Vec<(String, String)> = results
    .iter()
    .map(|r| (r.key.clone(), String::from_utf8_lossy(&r.value).to_string()))
    .collect();
for (word, count) in &counts {
    println!("{}: {}", word, count);
}
assert_eq!(counts[0], ("hello".to_string(), "3".to_string()));
```

### CRDTs (Conflict-Free Replicated Data Types)

```rust
use ai_assistant::distributed::{GCounter, LWWRegister, ORSet, PNCounter};

// GCounter: distributed increment-only counter, one tally per node id
let mut counter_a = GCounter::new();
let mut counter_b = GCounter::new();
counter_a.increment_by("node_a", 5);
counter_b.increment_by("node_b", 3);
counter_a.merge(&counter_b);
assert_eq!(counter_a.value(), 8);

// PNCounter: increment and decrement, one step per call
let mut pn = PNCounter::new();
pn.increment("node_a");
pn.increment("node_a");
pn.increment("node_a");
pn.decrement("node_a");
assert_eq!(pn.value(), 2);

// LWWRegister: last-writer-wins register (value, timestamp, node id)
let mut reg = LWWRegister::new();
reg.set("initial_value".to_string(), 1, "node_a");
reg.set("updated_value".to_string(), 2, "node_a");
reg.set("stale_value".to_string(), 1, "node_b"); // older timestamp: ignored
assert_eq!(reg.get().map(String::as_str), Some("updated_value"));

// ORSet: observed-remove set
let mut set = ORSet::new();
set.add("item_a", "node_1");
set.add("item_b", "node_1");
set.remove(&"item_a");
assert!(set.contains(&"item_b"));
assert!(!set.contains(&"item_a"));
```

### DHT (Distributed Hash Table)

```rust
use ai_assistant::distributed::{Dht, DhtConfig, DhtNode, NodeId};

let node_id = NodeId::random();
let dht = Dht::with_id(node_id, DhtConfig::default());

// Store and retrieve values (in this node's own storage)
dht.put("key_1", b"value_1".to_vec());
let value = dht.get("key_1");
assert_eq!(value, Some(b"value_1".to_vec()));

// A `DhtNode` is the routing-table record of one peer: its id and address
let peer_address: std::net::SocketAddr = "192.168.1.20:4000".parse()?;
dht.add_node(DhtNode::new(NodeId::random(), peer_address));

// Find the known nodes closest to a key (Kademlia XOR distance)
let closest = dht.find_nodes("key_1", 3);
```

### Distributed Coordinator

```rust
use ai_assistant::distributed::{DataChunk, DistributedCoordinator, MapReduceBuilder};

// The node id is generated: read it from `coordinator.node_id`
let coordinator = DistributedCoordinator::new();

// Combines DHT + MapReduce + CRDTs
let counter_data = 42u64.to_le_bytes().to_vec();
coordinator.store("shared_counter", counter_data);

let mut job = MapReduceBuilder::word_count();
job.add_input(DataChunk::new("chunk_0", b"hello world hello".to_vec()));
let job_id = coordinator.submit_job(job)?; // runs it and keeps the results
let result = coordinator.get_job_results(&job_id);
assert!(result.is_some());
```

---

## 52. Distributed Networking

**What**: Real QUIC-based networking for multi-node clusters with mutual TLS, consistent hashing, failure detection, Merkle tree sync, replication, and LAN discovery.

**Feature flag**: `distributed-network` (separate from `distributed`, which it includes — adds quinn, rustls, rcgen, tokio, bincode, getrandom)

### Starting a Network Node

```rust
use ai_assistant::distributed_network::{NetworkNode, NetworkConfig, ReplicationConfig};
use std::path::PathBuf;

let config = NetworkConfig::default()
    .with_listen_addr("0.0.0.0:0".parse().unwrap()) // Auto-assigned port
    .with_identity_dir(PathBuf::from("./node_identity"));

let node = NetworkNode::new(config).expect("Failed to create node");
println!("Node {} listening on {}", node.node_id(), node.local_addr());
```

### Connecting Nodes

```rust
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode, ReplicationConfig, WriteMode};
use ai_assistant::node_security::CertificateManager;

// Two nodes accept each other only if the same CA signed both certificates
let (ca_cert, ca_key) = CertificateManager::generate_ca()?;
let start_node = |name: &str| -> Result<NetworkNode, String> {
    let dir = std::env::temp_dir().join(format!("guide_connect_{}_{}", std::process::id(), name));
    let identity = CertificateManager::generate_node_cert(&ca_cert, &ca_key)?;
    CertificateManager::save_identity(&identity, &dir)?;
    // `store` waits until two nodes have the value (by default it does not wait)
    let replication = ReplicationConfig::default()
        .with_write_mode(WriteMode::Synchronous)
        .with_write_quorum(2);
    let mut config = NetworkConfig::default()
        .with_identity_dir(dir)
        .with_replication(replication);
    config.discovery.enable_broadcast = false; // this example stays on this machine
    NetworkNode::new(config)
};
let node1 = start_node("node1")?;
let node2 = start_node("node2")?;

// Node 2 connects to Node 1
let peer_id = node2.connect(node1.local_addr())?;
assert_eq!(peer_id, node1.node_id());

// Store data with automatic replication: from the node that opened the connection
// to the one that accepted it
node2.store("key", b"value".to_vec())?;

// `get` reads the node's own copy (the default read quorum is 1)
assert_eq!(node1.get("key")?, Some(b"value".to_vec()));
```

### Consistent Hashing

```rust
use ai_assistant::ConsistentHashRing;
use ai_assistant::NodeId;

let node_a = NodeId::from_string("node_a");
let node_b = NodeId::from_string("node_b");
let node_c = NodeId::from_string("node_c");

let mut ring = ConsistentHashRing::new(64, 3); // 64 vnodes, replication=3
ring.add_node(node_a);
ring.add_node(node_b);
ring.add_node(node_c);

// Get 3 distinct nodes responsible for a key
let nodes = ring.get_nodes("my_key", 3);
assert_eq!(nodes.len(), 3);
assert_eq!(Some(nodes[0]), ring.get_node("my_key")); // the first one is the primary
```

### Failure Detection

```rust
use ai_assistant::failure_detector::{HeartbeatConfig, HeartbeatManager, NodeStatus};
use ai_assistant::NodeId;

let config = HeartbeatConfig::default(); // phi_threshold: 8.0
let mut mgr = HeartbeatManager::new(config);

let peer_id = NodeId::from_string("peer");
mgr.record_heartbeat(&peer_id);
match mgr.check_node(&peer_id) {
    NodeStatus::Alive => println!("Peer is healthy"),
    NodeStatus::Suspicious(phi) => println!("Peer may be failing (phi={})", phi),
    NodeStatus::Dead(phi) => println!("Peer is dead (phi={})", phi),
    NodeStatus::Unknown => println!("No heartbeats recorded"),
    _ => {} // `#[non_exhaustive]`
}

// Up to the sixth heartbeat there is nothing to compare with, and a peer that
// was heard at least once counts as alive
assert!(matches!(mgr.check_node(&peer_id), NodeStatus::Alive));
```

### Merkle Tree Sync

```rust
use ai_assistant::merkle_sync::{MerkleTree, AntiEntropySync};
use std::collections::BTreeMap;

let mut data = BTreeMap::new();
data.insert("key1".into(), b"value1".to_vec());
data.insert("key2".into(), b"value2".to_vec());

let tree = MerkleTree::from_data(&data);
let proof = tree.proof("key1").unwrap();
assert!(MerkleTree::verify_proof(tree.root_hash().as_ref().unwrap(), &proof));
```

### Node Security

```rust
use ai_assistant::node_security::{CertificateManager, JoinToken};

// Generate CA and node certificate
let (ca_cert, ca_key) = CertificateManager::generate_ca().unwrap();
let identity = CertificateManager::generate_node_cert(&ca_cert, &ca_key).unwrap();

// Create a join token (valid 24 hours, max 5 uses)
let mut token = JoinToken::generate(24, Some(5));
assert!(token.consume()); // Use one admission
```

### LAN Discovery

```rust
use ai_assistant::distributed_network::{DiscoveryConfig, NetworkConfig, NetworkEvent, NetworkNode};
use std::time::Duration;

// DiscoveryConfig has no setters: start from the default and assign the fields
let mut discovery = DiscoveryConfig::default();
discovery.enable_broadcast = true;       // Enable UDP broadcast
discovery.broadcast_port = 9876;         // LAN discovery port
discovery.broadcast_interval = Duration::from_secs(10);
discovery.enable_peer_exchange = true;   // Ask peers for their peers

let config = NetworkConfig::default()
    // The address a node announces is the one it listens on, so use this machine's
    // LAN address (the default is 127.0.0.1, which no other machine can reach)
    .with_listen_addr("192.168.1.10:0".parse().unwrap())
    .with_discovery(discovery);

// Nodes on the same LAN will auto-discover each other
let node = NetworkNode::new(config).unwrap();
// Poll for discovery events
for event in node.poll_events() {
    match event {
        // The id in a discovery event is derived from the address, not the peer's identity
        NetworkEvent::PeerConnected(_, addr) => {
            println!("Auto-discovered peer at {}", addr);
        }
        _ => {}
    }
}
```

### Join Tokens (Cluster Security)

A node needs a certificate signed by the cluster's CA and, if the node it connects to asks for one, a join token. A node asks for a token when it has `join_token` in its configuration, or from the first one it makes with `generate_join_token`. The new node sets the token as its own `join_token`: it shows it when it connects, and asks the next ones for it.

```rust
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode};
use ai_assistant::node_security::{CertificateManager, JoinToken};

// What admits a node to the cluster is a certificate signed by the cluster's CA
let (ca_cert, ca_key) = CertificateManager::generate_ca()?;
let start_node = |name: &str, token: Option<String>| -> Result<NetworkNode, String> {
    let dir = std::env::temp_dir().join(format!("guide_join_{}_{}", std::process::id(), name));
    let identity = CertificateManager::generate_node_cert(&ca_cert, &ca_key)?;
    CertificateManager::save_identity(&identity, &dir)?;
    let mut config = NetworkConfig::default()
        .with_identity_dir(dir)
        .with_join_token(token);
    config.discovery.enable_broadcast = false; // this example stays on this machine
    NetworkNode::new(config)
};

// Admin node generates a join token (valid 24h, max 10 uses)
let admin = start_node("admin", None)?;
let token = admin.generate_join_token(24, Some(10));
let token_string = token.encode(); // Share this with new nodes

// The new node can read it back
let received = JoinToken::decode(&token_string)?;
assert!(received.is_valid());
assert_eq!(received.remaining_uses(), Some(10));

// The certificate alone is not enough any more
let stranger = start_node("stranger", None)?;
assert!(stranger.connect(admin.local_addr()).is_err());

let new_node = start_node("new_node", Some(token_string))?;
new_node.connect(admin.local_addr())?;
assert_eq!(new_node.peer_count(), 1);
```

### Reputation & Probation

```rust
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode};
use ai_assistant::node_security::CertificateManager;

let (ca_cert, ca_key) = CertificateManager::generate_ca()?;
let start_node = |name: &str| -> Result<NetworkNode, String> {
    let dir = std::env::temp_dir().join(format!("guide_peers_{}_{}", std::process::id(), name));
    let identity = CertificateManager::generate_node_cert(&ca_cert, &ca_key)?;
    CertificateManager::save_identity(&identity, &dir)?;
    let mut config = NetworkConfig::default().with_identity_dir(dir);
    config.discovery.enable_broadcast = false; // this example stays on this machine
    NetworkNode::new(config)
};
let other = start_node("other")?;
let node = start_node("node")?;
let peer_id = node.connect(other.local_addr())?;

// Check peer reputation (0.0 = untrusted, 1.0 = fully trusted). A new peer starts in the middle
assert_eq!(node.peer_reputation(&peer_id), Some(0.5));

// Check if peer is still in probation (new nodes start in probation)
assert_eq!(node.peer_in_probation(&peer_id), Some(true));

// How many peers have not been synced in the last 30 seconds
let pending = node.sync_status();
println!("{} peers pending sync", pending);
```

### Network Events

```rust
use ai_assistant::distributed_network::{NetworkConfig, NetworkEvent, NetworkNode};

let identity_dir = std::env::temp_dir().join(format!("guide_events_{}", std::process::id()));
let mut config = NetworkConfig::default().with_identity_dir(identity_dir);
config.discovery.enable_broadcast = false; // this example stays on this machine
let node = NetworkNode::new(config)?;

// Poll for cluster events. It does not wait: a node with no peers has none yet.
// 256 are kept; if nobody reads them the next are dropped, and `dropped_events()`
// says how many
for event in node.poll_events() {
    match event {
        NetworkEvent::PeerConnected(id, addr) => println!("Connected: {} at {}", id, addr),
        NetworkEvent::PeerDisconnected(id) => println!("Disconnected: {}", id),
        NetworkEvent::PeerFailed(id, phi) => println!("Failed: {} (phi={:.1e})", id, phi),
        NetworkEvent::ReplicationComplete(key, copies) => {
            println!("Key '{}' replicated to {} nodes", key, copies);
        }
        // Sent for every connection accepted, with or without a join token
        NetworkEvent::JoinRequestReceived(id, addr) => {
            println!("Join request from {} at {}", id, addr);
        }
        NetworkEvent::MessageReceived(id, _msg) => println!("Message from {}", id),
        NetworkEvent::Error(e) => eprintln!("Error: {}", e),
        _ => {} // `#[non_exhaustive]`
    }
}
```

### Distributed Vector Search

`distributed_search` asks every peer and merges the answers. The vectors belong to your program, not to the node, so each node says with `add_answers` what it answers. One that has not said it is left out of the search, with a line in the log; `distributed_search_reporting` tells you which.

```rust
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode};
use ai_assistant::vector_db::{DistributedVectorDb, InMemoryVectorDb, VectorDb, VectorDbConfig};
use std::sync::Arc;

let identity_dir = std::env::temp_dir().join(format!("guide_vectors_{}", std::process::id()));
let mut config = NetworkConfig::default().with_identity_dir(identity_dir);
config.discovery.enable_broadcast = false; // this example stays on this machine
let network_node = Arc::new(NetworkNode::new(config)?);

let local_db = InMemoryVectorDb::new(VectorDbConfig::default()); // 384 dimensions
let mut distributed_db = DistributedVectorDb::new(local_db, network_node.clone());
distributed_db.insert("doc1", vec![0.1_f32; 384], serde_json::json!({ "source": "doc1.md" }))?;

// Searches the local database, asks every connected peer and merges by score.
// This node has no peers here, so what comes back is what it holds
let query_vector = vec![0.1_f32; 384];
let results = distributed_db.distributed_search(&query_vector, 10)?;
assert_eq!(results.len(), 1);
assert_eq!(results[0].id, "doc1");

// And this is how it answers when a peer is the one that searches
let distributed_db = Arc::new(distributed_db);
let db = Arc::downgrade(&distributed_db); // it has the node inside: an `Arc` would keep both for ever
network_node.add_answers(move |_peer, question| db.upgrade()?.answer(question));
```

### Knowledge Shared Between Nodes

The documents of one machine can answer the questions of another (features `rag` and `distributed-network`). Everything is private until you say otherwise:

```rust
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode};
use ai_assistant::{AiAssistant, DistributedRagConfig, DocumentScope, SharedRag};
use std::sync::Arc;

let identity_dir = std::env::temp_dir().join(format!("guide_shared_{}", std::process::id()));
let mut config = NetworkConfig::default().with_identity_dir(identity_dir);
config.discovery.enable_broadcast = false; // this example stays on this machine
let network_node = Arc::new(NetworkNode::new(config)?);

let config = DistributedRagConfig::default().with_enabled(true);
let shared = SharedRag::start(network_node, config, None)?;
shared.set_scope("pump-manual", DocumentScope::Shared);

let mut assistant = AiAssistant::new();
let db = std::env::temp_dir().join(format!("guide_shared_{}.db", std::process::id()));
assistant.set_rag_path(&db);
assistant.index_knowledge_document("pump-manual", "# Pump\n\nIt needs oil every ninety days.\n")?;
let changed = assistant.share_knowledge(shared)?;
assert_eq!(changed, 1); // the one chunk of the manual is now in the cluster
// From here on, build_rag_context has also what the others share
```

The chunks go to the store of the cluster, which keeps copies in several nodes: they answer although their owner is off, until `shared_chunk_ttl_secs` go by without it renewing them. Every node of the cluster can read what is shared. With `encrypt_shared` and a key of AES-256-GCM only the ones that have it can, and the nodes that are asked see the question in any case.

---

## Architecture Summary

```
User Code
    |
    v
AiAssistant (main entry point)
    |
    +-- Config (provider URLs, model preferences)
    +-- Session (conversation history, persistence)
    +-- Context (token tracking, summarization)
    +-- Preferences (learned user preferences)
    |
    +-- Providers (Ollama, LM Studio, etc.)
    |       |
    |       v
    |   HTTP requests to local LLM servers
    |
    +-- RAG (knowledge base, conversation storage)
    +-- Memory (long-term facts, decay)
    +-- Security (rate limit, sanitize, audit)
    +-- Analysis (sentiment, topics, quality, entities, facts)
    +-- Tools (function calling, registry)
    +-- Decision Trees (conditional workflows, async execution)
    +-- Agent (ReAct multi-step execution)
    +-- Plugins (extensibility)
    +-- Persistence (backup, export, compaction)
    +-- Cache (response cache, embedding cache)
    +-- Metrics (streaming, latency, cost)
    +-- Error Handling (zero .unwrap() — lock poison recovery, NaN-safe sorting)
    +-- Vision (multimodal, image preprocessing)
    +-- Structured Output (JSON schema, validation)
    +-- Adaptive Thinking (depth classification, CoT injection, thinking tags)
    +-- Fallback (automatic provider failover)
    +-- Retry (exponential backoff, circuit breaker)
    +-- Compaction (lightweight conversation compaction)
    +-- API Key Rotation (the next key when one is limited)
    +-- Internal Storage (bincode+gzip, auto-detect legacy JSON)
    +-- Log Redaction (safe_log!, pattern-based redaction)
    +-- HTTP Client (testable trait, mock support)
    +-- Vector DB (InMemory, LanceDB, Qdrant — pluggable backends)
    +-- Distributed (MapReduce, CRDTs, DHT, coordinator)
    +-- Distributed Network (QUIC transport, consistent hashing, failure detection,
    |       Merkle sync, replication, mutual TLS, LAN discovery)
    +-- Distributed VectorDb (fan-out search, vector replication across nodes)
    +-- Autonomous Agents (self-directed execution, 5 autonomy levels, task boards,
    |       scheduling, browser automation, environment detection, distributed tasks)
```

---

## Quick Start

```rust
use ai_assistant::{AiAssistant, AiResponse};

fn main() {
    let mut assistant = AiAssistant::new();

    // Discover providers
    assistant.fetch_models();
    while assistant.is_fetching_models {
        std::thread::sleep(std::time::Duration::from_millis(100));
        assistant.poll_models();
    }

    // Select first model
    if let Some(model) = assistant.available_models.first() {
        assistant.config.selected_model = model.name.clone();
        assistant.config.provider = model.provider.clone();
    }

    // Send message
    assistant.send_message("Hello!".to_string(), "");

    // Poll streaming response
    loop {
        if let Some(response) = assistant.poll_response() {
            match response {
                AiResponse::Chunk(text) => print!("{}", text),
                AiResponse::Complete(_) => break,
                AiResponse::Error(e) => { eprintln!("{}", e); break; }
                _ => {}
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}
```

---

## 53. Autonomous Agents

**What**: A complete autonomous agent system that allows AI agents to operate independently, make decisions, execute tools, manage tasks, and collaborate — with configurable safety policies and human oversight.

**Feature flags**: `autonomous`, `scheduler`, `butler`, `browser`, `distributed-agents`. `full` includes `butler`, and `butler` brings `autonomous` with it; `scheduler`, `browser` and `distributed-agents` are opt-in. This line said none of the five was in `full`.

### Architecture Overview

The autonomous system consists of 14 modules organized in layers:

| Layer | Modules | Purpose |
|-------|---------|---------|
| Core autonomy | `autonomous_loop`, `mode_manager`, `agent_sandbox` | Agent execution loop, autonomy levels, tool validation |
| User interaction | `user_interaction`, `interactive_commands` | Human-in-the-loop, natural language command parsing |
| Task management | `task_board` | Kanban-style task tracking with priorities |
| Profiles & policies | `agent_profiles`, `agent_policy` | Pre-configured agent behaviors and safety constraints |
| Scheduling | `scheduler`, `trigger_system` | Cron-based scheduling, event-driven triggers |
| Environment | `butler`, `os_tools`, `browser_tools` | Auto-detection, OS operations, browser automation |
| Distribution | `distributed_agents` | Multi-node task distribution |

### Autonomy Levels

Five levels of agent autonomy, from most restricted to most free:

```rust
use ai_assistant::mode_manager::OperationMode;

// Chat: Respond only, no tools
// Assistant: Use pre-approved tools
// Programming: Read/write files, run code
// AssemblyLine: Execute multi-step plans
// Autonomous: Full self-direction
```

### Agent Policies

Safety constraints that limit what an agent can do:

```rust
use ai_assistant::agent_policy::{AgentPolicyBuilder, InternetMode, AutonomyLevel, RiskLevel};

let policy = AgentPolicyBuilder::new()
    .autonomy(AutonomyLevel::Normal)  // Paranoid | Normal | Autonomous
    .internet(InternetMode::AllowList(vec!["api.github.com".into()]))
    .require_approval_above(RiskLevel::Medium)  // Medium and up ask for approval
    .allow_command("cargo")
    .allow_command("git")
    .max_cost(5.0)  // USD
    .max_iterations(100)
    .max_runtime(3600)  // seconds
    .build();

assert_eq!(policy.allowed_commands, ["cargo", "git"]);
assert_eq!(policy.max_cost_usd, 5.0);
assert_eq!(policy.max_runtime_secs, 3600);
```

### Agent Profiles

Pre-configured agent personalities with default policies:

```rust
use ai_assistant::agent_profiles::ProfileRegistry;

let registry = ProfileRegistry::with_defaults();

// Built-in profiles: coding-assistant, research-agent, devops-agent, paranoid
let profile = registry.get_agent_profile("coding-assistant").unwrap();
println!("Mode: {:?}", profile.mode);       // Programming
println!("Internet: {:?}", profile.policy.internet); // AllowList
```

### Autonomous Loop

The core execution loop that drives agent behavior:

```rust
use ai_assistant::autonomous_loop::{AutonomousAgent, CostConfig};
use ai_assistant::make_response_generator;
use std::collections::HashMap;

// Stand-in for the model: it receives the conversation so far and the sampling
// parameters and returns the next message. A message with no tool call in it
// is taken as the final answer.
let generator = make_response_generator(|_conversation, _sampling| {
    "It is a single crate: start by splitting its largest module.".to_string()
});

let mut agent = AutonomousAgent::builder("analyst", generator)
    .max_iterations(50)
    .with_cost_config(
        CostConfig::new()
            .with_default_cost_per_call(0.001)
            .with_tool_costs(HashMap::from([("browser_navigate".to_string(), 0.01)])),
    )
    .build();

// The task is given to run(), not to the configuration
let result = agent.run("Analyze the project structure and suggest improvements")?;
assert_eq!(result.output, "It is a single crate: start by splitting its largest module.");
assert_eq!(result.iterations, 1);
assert!(result.tools_called.is_empty());
```

The model is told its tools at the start of a run, in the same system message as the system prompt: name, description and JSON Schema of the arguments of each one that is enabled and that the policy does not forbid by name, `ask_user` if there is somebody to ask, and how to call them. Turn it off with `.describe_tools(false)` if your prompt says it already, or if your generator passes the tools to the model natively. In chat mode there are no tools and none are listed.

The loop supports multi-format tool call parsing:
- **The calls alone**, without an array: `{"name":"tool","arguments":{"key":"val"}}`, one or several, if the answer ends with them from the start of a line, or inside `<tool_call>` tags. Of five local models tried on 2027-01-01, two wrote one call like this every time, and until then it was taken for the final answer. `parameters` is read as `arguments`
- **JSON array**: `[{"name":"tool","arguments":{"key":"val"}}]`
- **OpenAI-style**: `{"tool_calls":[{"function":{"name":"x","arguments":"{...}"}}]}`
- **XML tool_use**: `<tool_use><name>x</name><arguments>{"key":"val"}</arguments></tool_use>`

### Task Board

Kanban-style task management for agents:

```rust
use ai_assistant::task_board::{TaskBoard, BoardCommand};
use ai_assistant::task_planning::StepPriority;

let mut board = TaskBoard::new("Sprint 1");
board.execute_command(BoardCommand::AddTask {
    title: "Implement authentication".into(),
    description: "Add JWT-based auth to the API".into(),
    priority: StepPriority::High,
})?;
assert_eq!(board.plan().steps.len(), 1);

// Undo via interactive commands (English or Spanish)
// > undo
// > deshacer
// Supports reversing: AddTask, StartTask, PauseTask, ResumeTask, CancelTask, CompleteTask, FailTask

// Undo the last command: the message says what was undone
let undone = board.undo_last()?;
assert_eq!(undone, "Undone: removed added task 'Implement authentication'");
assert!(board.plan().steps.is_empty());
```

### Scheduling & Triggers

Run agents on schedules or in response to events:

```rust
use ai_assistant::scheduler::{Scheduler, ScheduledJob, CronSchedule, ScheduledAction};

let mut scheduler = Scheduler::new();
let job = ScheduledJob::new(
    "Daily backup",
    CronSchedule::parse("0 2 * * *").unwrap(), // 2 AM daily
    ScheduledAction::RunShell { command: "backup.sh".into() },
);
scheduler.add_job(job);
```

### Butler (Environment Detection)

Auto-detects local resources with real connectivity checks:

```rust
use ai_assistant::butler::Butler;

let mut butler = Butler::new();
let env = butler.scan();
println!("{} CPUs, GPU: {}, capabilities: {:?}",
    env.runtime.cpus, env.runtime.has_gpu, env.capabilities);
for provider in &env.llm_providers {
    println!("{} at {}: {} models", provider.name, provider.url, provider.available_models.len());
}

// What each detector answered. Ollama and LM Studio (HTTP), GPU (nvidia-smi first),
// Chrome (path check), Docker (docker info), Network (HTTP GET to a public site)
for name in ["ollama", "lm_studio", "gpu", "browser", "docker", "network"] {
    if let Some(result) = butler.cached_result(name) {
        println!("{}: detected={}", name, result.detected);
    }
}
```

### Browser Automation (Real CDP)

Real Chrome DevTools Protocol communication via WebSocket:

```rust
use ai_assistant::browser_tools::BrowserSession;

let mut session = BrowserSession::new();
session.launch(9222)?;  // Launches Chrome headless
let page = session.navigate("https://example.com")?;
println!("Title: {}", page.title);
let text = session.get_text("h1")?;
session.click("#submit")?;
session.type_text("#search", "query")?;
let screenshot_b64 = session.screenshot()?;
session.close()?;
```

### Multi-Agent Sessions

Several autonomous agents under one orchestrator, with one task board (requires `multi-agent` and `autonomous`):

```rust
use ai_assistant::multi_agent::{AgentRole, MultiAgentSession, OrchestrationStrategy};
use ai_assistant::{make_response_generator, AutonomousAgent};

// Stand-in for your model: it takes the conversation and returns the next message
let model = make_response_generator(|_messages, _sampling| "The login endpoint is written.".to_string());
let architect = AutonomousAgent::builder("architect", model.clone()).build();
let developer = AutonomousAgent::builder("developer", model.clone()).build();
let reviewer = AutonomousAgent::builder("reviewer", model.clone()).build();

// `None`: nobody answers for the user, and what needs approval is refused. Give a
// `UserInteractionHandler` and the agents ask it, except those built with a manager of
// their own.
let mut session = MultiAgentSession::new("Build a web app", OrchestrationStrategy::BestFit, None);
session.add_agent(architect, AgentRole::Analyst);
session.add_agent(developer, AgentRole::Executor);
session.add_agent(reviewer, AgentRole::Reviewer);
let output = session.run_agent("developer", "Write the login endpoint")?;
assert_eq!(output, "The login endpoint is written.");
```

The session is built directly: `AiAssistant` has no method that creates one (this section showed a `create_multi_agent_session` that never existed). The agents do not talk to each other through it. `run_agent` runs one agent on a description of yours, with a row on the board. `add_task` and `run_tasks` go through the orchestrator: they respect dependencies and priority, and move `summary().progress`. The agents work at once unless the strategy is `Sequential` or `Pipeline`.

### Distributed Agents

Agents that work in other machines of the cluster (requires `distributed-agents` feature).

The machine that **runs** them says which agents it has and who may ask for each. Until it does, it refuses everything. Through the network come only the name of an agent and a text: the model, the tools, the folder and the limits are the ones written here:

```rust
use ai_assistant::agent_definition::AgentDefinitionLoader;
use ai_assistant::distributed::NodeId;
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode};
use ai_assistant::unified_tools::ToolRegistry;
use ai_assistant::{AgentHost, AgentHostLimits, AgentPool, AiAssistant};

let identity_dir = std::env::temp_dir().join(format!("guide_host_{}", std::process::id()));
let mut config = NetworkConfig::default().with_identity_dir(identity_dir);
config.discovery.enable_broadcast = false; // this example stays on this machine
let network_node = NetworkNode::new(config)?;

let assistant = AiAssistant::new(); // the model that the agents use
let mut pool = AgentPool::new(2, assistant.agent_generators(), ToolRegistry::new()); // two at once
pool.register_definition(AgentDefinitionLoader::from_json(
    r#"{"agent": {"name": "reader", "role": "Analyst"}}"#,
)?);
let host = AgentHost::new(pool, AgentHostLimits::default())
    .allow(NodeId::random(), ["reader"])? // the identity of who may ask
    .serve(&network_node); // until `host` is dropped
```

`AgentHost::from_file` reads the same from a JSON file, and `ai_cluster_node --agents` uses it.

The machine that **hands out** submits tasks and waits for them. Each peer gets one at a time of the agents it lets us use, and the parts of a map-reduce job go the same way:

```rust
use ai_assistant::distributed_agents::{DistributedAgentManager, SharePlan};
use ai_assistant::distributed_network::{NetworkConfig, NetworkNode};

let identity_dir = std::env::temp_dir().join(format!("guide_hands_out_{}", std::process::id()));
let mut config = NetworkConfig::default().with_identity_dir(identity_dir);
config.discovery.enable_broadcast = false; // this example stays on this machine
let network_node = NetworkNode::new(config)?;
// (the others are joined with `network_node.connect`, or find each other)

let mut manager = DistributedAgentManager::new(network_node.node_id());
let task_id = manager.submit_task("Summarize chapter 3", "reader", 5);
if let Err(why) = manager.run_over(&network_node, &SharePlan::default()) {
    println!("{why}"); // here, that there are no other nodes: the task is still pending
}
println!("{:?}", manager.get_task(&task_id).map(|task| &task.status));
```

A task whose node goes quiet goes to another, so it may be done twice; after three nodes it has failed. The result is written by a model of another machine: take it as something to read, not to obey.

Without `run_over` the manager is a ledger **in this process**, and carrying the tasks is up to you. `requeue_stale(timeout_ms)` frees the ones of the nodes that went quiet:

```rust
use ai_assistant::distributed::NodeId;
use ai_assistant::distributed_agents::DistributedAgentManager;

let node_id = NodeId::from_string("worker-1");
let mut manager = DistributedAgentManager::new(node_id);
let task_id = manager.submit_task("Process dataset", "data-worker", 5);
```

### Browser & Distributed Agents on AiAssistant

`AiAssistant` can hold a browser session and a distributed-agents ledger for you. For the ledger that is all it does: it creates it and hands it back, and nothing in the assistant submits a task or hands it out:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::default();

// Browser tools (requires `browser` feature)
assistant.init_browser();
if let Some(session) = assistant.browser_session_mut() {
    session.launch(9222).ok();
}

// Distributed agents (requires `distributed-agents` feature)
use ai_assistant::distributed::NodeId;
assistant.init_distributed_agents(NodeId::random());
if let Some(manager) = assistant.distributed_agents_mut() {
    let task_id = manager.submit_task("Analyze logs", "data-worker", 3);
}
```

---

## 54. Knowledge Graphs

**What**: Extracts entities and relations from documents using LLM-based analysis and stores them in a SQLite-backed graph, enabling graph-traversal-enhanced retrieval (Graph RAG). Entities span organizations, products, persons, locations, concepts, and events, connected by typed relations such as `manufactures` or `located_in`.

### Building and Indexing

Open or create a database, then index documents with an `LlmEntityExtractor`. The extractor wraps any function that accepts `(system_prompt, user_prompt)` and returns `anyhow::Result<String>` with your LLM's reply. Entities are looked up by exact name or alias, case-insensitive: a question about "Aegis" does not find "Aegis Dynamics" unless that is one of its aliases.

```rust
use ai_assistant::knowledge_graph::{
    EntityType, KnowledgeGraph, KnowledgeGraphConfig, LlmEntityExtractor,
};

// The config is #[non_exhaustive]: start from the default and use the setters
let config = KnowledgeGraphConfig::default()
    .with_max_traversal_depth(2)
    .with_min_relation_confidence(0.6);

let path = std::env::temp_dir().join(format!("guide_knowledge_{}.db", std::process::id()));
let mut graph = KnowledgeGraph::open(&path, config)?;

// Call your provider here; this stand-in returns what a model is asked to answer
let extractor = LlmEntityExtractor::new(|_system: &str, _user: &str| {
    Ok(r#"{
        "entities": [
            {"name": "Aegis Dynamics", "type": "organization", "aliases": ["Aegis"]},
            {"name": "Sabre", "type": "product"}
        ],
        "relations": [
            {"from": "Aegis Dynamics", "to": "Sabre", "type": "manufactures", "confidence": 0.9}
        ]
    }"#
    .to_string())
})
.with_entity_types(vec![EntityType::Organization, EntityType::Product]);

let indexed = graph.index_document(
    "doc_ships_01",
    "Aegis Dynamics manufactures the Sabre fighter.",
    &extractor,
)?;
// A chunk the model answered badly does not fail the call: it is listed in `errors`
assert_eq!(indexed.chunks_processed, 1);
assert!(indexed.errors.is_empty());

let stats = graph.stats()?;
assert_eq!(stats.total_entities, 2);
assert_eq!(stats.total_relations, 1);
```

### Querying and Graph RAG Integration

```rust
use ai_assistant::knowledge_graph::{
    EntityType, KnowledgeGraph, KnowledgeGraphConfig, PatternEntityExtractor,
};
use ai_assistant::rag_pipeline::{LlmCallback, RagPipeline, RetrievalCallback, RetrievedChunk};
use ai_assistant::rag_tiers::{RagFeatures, RagTierConfig};

// A small graph in memory. This extractor knows the names beforehand and needs
// no model; an `LlmEntityExtractor` goes in the same place.
let extractor = PatternEntityExtractor::new()
    .add_entity("Aegis Dynamics", EntityType::Organization)
    .add_entity("Sabre", EntityType::Product);
let mut graph = KnowledgeGraph::in_memory(KnowledgeGraphConfig::default())?;
graph.index_document(
    "doc_ships_01",
    "Aegis Dynamics manufactures the Sabre fighter.",
    &extractor,
)?;

let result = graph.query("What ships does Aegis Dynamics make?", &extractor)?;
for chunk in &result.chunks {
    println!("[{}] {}", chunk.source, chunk.content);
}
assert_eq!(result.chunks.len(), 1);

// Stand-in for your model. These features never ask it anything.
struct MyLlm;
impl LlmCallback for MyLlm {
    fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
        Ok(String::new())
    }
    fn model_name(&self) -> &str {
        "my-model"
    }
}

// Stand-in for your index. It finds nothing: what comes back is from the graph.
struct MyIndex;
impl RetrievalCallback for MyIndex {
    fn keyword_search(&self, _query: &str, _limit: usize) -> Result<Vec<RetrievedChunk>, String> {
        Ok(Vec::new())
    }
    fn semantic_search(&self, _embedding: &[f32], _limit: usize) -> Result<Vec<RetrievedChunk>, String> {
        Ok(Vec::new())
    }
    fn get_chunk(&self, _chunk_id: &str) -> Result<Option<RetrievedChunk>, String> {
        Ok(None)
    }
}

// Graph RAG: the graph is the last argument of RagPipeline::process, and it is
// only consulted when the `graph_rag` feature is on (the Graph tier, or custom features).
let callback = graph.as_graph_callback(&extractor);
let features = RagFeatures { graph_rag: true, fts_search: true, ..Default::default() };
let mut pipeline = RagPipeline::new(RagTierConfig::with_features(features));
let answer = pipeline.process(
    "What ships does Aegis Dynamics make?",
    &MyLlm,   // your LlmCallback
    None,     // no embeddings
    &MyIndex, // your RetrievalCallback
    Some(&callback),
)?;
println!("{}", answer.context);
assert!(answer.context.contains("Aegis Dynamics manufactures the Sabre fighter."));
```

**Feature flag**: `rag`

---

## 55. Multi-Layer Knowledge Graphs

**What**: Organises graph data into four priority-ranked layers -- `Knowledge` (verified packs), `User` (stated beliefs), `Internet` (web-sourced, with TTL), and `Session` (per-conversation context). The coordinator extracts user beliefs from messages by phrase (`BeliefExtractor` looks for wordings such as "I prefer"), and records a contradiction when `add_internet_data` is given the knowledge value for the same attribute and the two differ.

### Session and User Graphs

```rust
use ai_assistant::multi_layer_graph::{MultiLayerGraph, BeliefExtractor};

let mut mlg = MultiLayerGraph::new();

let entities = vec!["Sabre".to_string(), "Aegis".to_string()];
mlg.process_user_message("session-42", "I own a Sabre and I think it's the best fighter.", &entities);

for belief in &mlg.user_graph.beliefs {
    println!("[{:?}] {}", belief.belief_type, belief.statement);
}

let session = mlg.get_or_create_session("session-42");
println!("Session entities: {:?}", session.entity_names());
```

### Contradiction Detection and Persistence

```rust
use ai_assistant::multi_layer_graph::MultiLayerGraph;
use std::path::PathBuf;

let mut mlg = MultiLayerGraph::with_persistence(
    PathBuf::from("user_graph.json"),
    PathBuf::from("internet_graph.json"),
    PathBuf::from("contradictions.json"),
);

if let Some(conflict) = mlg.add_internet_data(
    "Sabre", "manufacturer", "Aegis",
    "https://example.com/sabre",
    Some("Aegis Dynamics"),
) {
    println!("Conflict on '{}': {} vs {}", conflict.attribute,
             conflict.primary_value, conflict.conflicting_value);
}
```

---

## 56. Document Parsing

**What**: Extracts plain text, metadata, and structured sections from EPUB, DOCX, ODT, PDF, PPTX, XLSX, HTML, CSV, email and plain-text files, and the date and camera of a photo. HTML, CSV, email, photos and plain text are always available; the richer binary formats require the `documents` feature flag.

### Parsing Files

```rust
use ai_assistant::document_parsing::{DocumentParser, DocumentParserConfig};
use std::path::Path;

let config = DocumentParserConfig::default()
    .with_extract_sections(true)
    .with_extract_metadata(true)
    .with_extract_tables(false);

let parser = DocumentParser::new(config);
let doc = parser.parse_file(Path::new("report.pdf"))?;

println!("Title: {:?}", doc.metadata.title);
println!("Words: {}", doc.word_count);
for title in doc.section_titles() {
    println!("  Section: {}", title);
}
```

### Parsing Raw Strings and Bytes

```rust
use ai_assistant::document_parsing::{DocumentParser, DocumentParserConfig, DocumentFormat};

let parser = DocumentParser::new(DocumentParserConfig::default());

let doc = parser.parse_string(
    "<h1>Introduction</h1><p>Hello world.</p>",
    DocumentFormat::Html,
)?;
println!("{}", doc.text);

let epub_bytes = std::fs::read("book.epub")?;
let doc = parser.parse_bytes(&epub_bytes, DocumentFormat::Epub)?;
println!("Sections: {}", doc.sections.len());
```

### What Comes from Each Format

- **XLSX**: each sheet is a section and a table, with its name and in the order of the workbook. A date comes as a date (`2023-12-31`); the format of the other numbers (decimals, currency, percent) is not applied, and a formula gives the last value that was saved.
- **PPTX**: each slide is a section, in the order of the presentation, and the speaker's notes come after its text.
- **DOCX**: the headings are known by their style, in any language. The text of a table comes cell by cell and not in `tables`.
- **CSV**: separated by commas, semicolons or tabs, whichever the first row has more of. `metadata.extra["delimiter"]` says which.
- **Photos**: `metadata.extra` has `camera_model`, `date_taken` and `date_modified`, if the photo says them.

`max_size_bytes` is for the file. A compressed document can take twenty times that when it is unpacked, and one that takes more is an error.

**Feature flag**: `documents` (required for EPUB, DOCX, ODT, PDF, PPTX, XLSX)

---

## 57. Feed Monitor

**What**: Parses RSS 2.0 and Atom feeds using regex-based XML extraction and tracks new entries across repeated checks. `FeedMonitor` maintains stateful tracking so only genuinely new entries are reported on subsequent polls.

### Parsing a Feed Directly

```rust
use ai_assistant::feed_monitor::{FeedFormat, FeedParser};

// Stand-in for the body of an HTTP GET of the feed's URL. `FeedParser` only
// parses text; `FeedMonitor`, below, is the one that downloads.
let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example Blog</title>
    <link>https://example.com</link>
    <description>News from the example</description>
    <item>
      <title>First post</title>
      <link>https://example.com/first</link>
      <pubDate>Mon, 01 Jan 2024 12:00:00 +0000</pubDate>
    </item>
  </channel>
</rss>"#;
let feed = FeedParser::parse(xml)?;
assert_eq!(feed.metadata.format, FeedFormat::Rss2); // detected, not declared
assert_eq!(feed.metadata.title, "Example Blog");
assert_eq!(feed.entry_count, 1);
assert_eq!(feed.entries[0].title, "First post");
assert!(feed.entries[0].published.is_some());

println!("Feed: {} ({} entries)", feed.metadata.title, feed.entry_count);
for entry in &feed.entries {
    println!("  [{}] {}", entry.published.map(|d| d.to_string()).unwrap_or_default(), entry.title);
}
```

### Monitoring Multiple Feeds

```rust
use ai_assistant::feed_monitor::{FeedMonitor, FeedMonitorConfig};
use std::collections::HashMap;

let mut feeds = HashMap::new();
feeds.insert("rust-blog".to_string(), "https://blog.rust-lang.org/feed.xml".to_string());

let config = FeedMonitorConfig::default()
    .with_feeds(feeds)
    .with_check_interval_secs(1800)
    .with_max_entries_per_feed(50);

let mut monitor = FeedMonitor::new(config);

for result in monitor.check_all() {
    if result.success {
        println!("{}: {} new entries", result.feed_name, result.new_entries.len());
    }
}

// In a loop: only the feeds whose interval has passed. None has, right after.
assert!(monitor.check_due().is_empty());
```

---

## 58. Content Versioning

**What**: Tracks arbitrary string content over time by storing `ContentSnapshot` instances and computing line-based diffs. An optional similarity threshold prevents storing versions that differ too little.

### Storing Versions

```rust
use ai_assistant::content_versioning::{ContentVersionStore, VersioningConfig};

let config = VersioningConfig::default()
    .with_max_versions(20)
    .with_auto_diff(true)
    .with_change_threshold(0.05)
    .with_store_content(true);

let mut store = ContentVersionStore::new(config);

let v1 = store.add_version("page/home", "Hello world.");
let v2 = store.add_version("page/home", "Hello world. New paragraph added.");
assert!(v2.is_some()); // a new version, because the content changed

// With `auto_diff` (the default) it says what changed since the one before
let last = store.history("page/home").and_then(|h| h.latest());
println!("{:?}", last.and_then(|v| v.metadata.get("diff")));
```

### Diffing Versions

```rust
use ai_assistant::content_versioning::{ContentVersionStore, VersioningConfig};

let mut store = ContentVersionStore::new(VersioningConfig::default());
store.add_version("page/home", "Hello world.");
store.add_version("page/home", "Hello world.\nNew paragraph added.");

// The last two versions, compared line by line
let diff = store.diff_latest("page/home")?;
println!("{}", diff.summary());
print!("{}", diff.to_unified_diff());
assert_eq!((diff.lines_added, diff.lines_removed), (1, 0));

if let Some(history) = store.history("page/home") {
    println!("Versions stored: {}", history.version_count());
    assert_eq!(history.version_count(), 2);
}
```

**Feature flag**: `rag` (for the SQLite-backed store variant)

---

## 59. P2P Networking

**What**: Peer-to-peer networking layer for distributed AI assistant instances. Provides NAT traversal via STUN/UPnP/NAT-PMP (STUN servers must be given as `ip:port`: the two default entries are host names, which are not resolved, so with the default configuration no STUN server is asked), peer discovery via bootstrap nodes, a trust-based reputation system, and knowledge sharing between peers.

**Feature flag**: `p2p` (requires `distributed`)

### Configuration and Startup

```rust
use ai_assistant::p2p::{P2PConfig, P2PManager, PeerDataTrust};

let config = P2PConfig {
    enabled: true,
    peer_data_trust: PeerDataTrust::ConsensusRequired(3),
    bootstrap_nodes: vec!["203.0.113.1:12345".to_string()],
    max_peers: 50,
    min_reputation: 0.4,
    ..P2PConfig::default()
};

// Every message goes signed with the secret all the peers share, and one that is not is
// not heard. Without a key, `start` is an error unless `require_auth` is false.
let mut manager = P2PManager::new(config).with_network_key(b"the secret of this network");
manager.start()?;

println!("Local peer ID: {}", manager.local_peer_id());
println!("Connected peers: {}", manager.peer_count());

manager.stop();
```

### NAT Traversal

```rust
use ai_assistant::p2p::{NatTraversal, P2PConfig};

let mut nat = NatTraversal::new(P2PConfig::default());

// Asks each entry of `stun_servers` which address it sees you at. An entry is
// used only if it parses as `ip:port`: names are not resolved, so with the
// default list (two host names) nobody is asked and the type is `Unknown`.
let result = nat.discover_nat()?;
println!("NAT type: {:?}", result.nat_type);

if let Ok(port) = nat.try_upnp_mapping(12345, 12345) {
    println!("UPnP mapped external port {}", port);
}

// The public address a STUN server reported, if one answered
if let Some(addr) = nat.get_connectable_address() {
    println!("Share this address with peers: {}", addr);
}
```

### ICE Connectivity and Reputation

```rust
use ai_assistant::p2p::{IceAgent, IceCandidate, IceState, ReputationSystem};
use std::net::SocketAddr;

let mut ice = IceAgent::new();
let local_addr: SocketAddr = "0.0.0.0:12345".parse()?;
ice.add_local_candidate(IceCandidate::host(local_addr));
// The checks probe every (local, remote) pair over UDP. The remote candidates
// are the ones the other peer sent you (`add_remote_candidate`); with none
// there is no pair to probe and the state ends as `Failed`.
ice.start_checks();
assert_eq!(ice.state(), IceState::Failed);

let mut rep = ReputationSystem::new(0.3);
let peer = rep.get_or_create("peer_abc");
peer.record_success();
peer.record_correct_contribution();
println!("Score: {:.2}, trusted: {}", peer.score, peer.is_trusted(0.3));
assert!(peer.is_trusted(0.3));

for top_peer in rep.get_top_peers(5) {
    println!("{}: {:.2}", top_peer.peer_id, top_peer.score);
}
```

---

## 60. WebSocket Streaming

**What**: RFC 6455 WebSocket implementation for real-time bidirectional AI communication. Provides low-level frame encoding/decoding, a handshake builder, and a high-level stream handler that reassembles streaming chunks.

### Frame Construction and Handshake

```rust
use ai_assistant::websocket_streaming::{WsFrame, WsHandshake, WsOpcode};

let handshake = WsHandshake::new("localhost:8090", "/ws")
    .with_protocol("ai-assistant")
    .with_header("Authorization", "Bearer mytoken");

let http_request = handshake.build_request();
let expected_accept = handshake.expected_accept();

let text_frame = WsFrame::text("hello");
let ping_frame = WsFrame::ping(b"keepalive");
let close_frame = WsFrame::close(1000, "normal closure");

let encoded = text_frame.encode(); // ready to write to TcpStream
```

### Stream Handler with Callbacks

```rust
use ai_assistant::websocket_streaming::WsStreamHandler;

let mut handler = WsStreamHandler::new();
handler.set_open();

handler.set_on_chunk(|id, content| {
    print!("{}", content);
});
handler.set_on_complete(|id, full_text| {
    println!("\n[{}] complete ({} chars)", id, full_text.len());
});

handler.handle_message(r#"{"type":"stream_start","id":"msg_1","model":"llama3"}"#)?;
handler.handle_message(r#"{"type":"stream_chunk","id":"msg_1","content":"Hello"}"#)?;
handler.handle_message(r#"{"type":"stream_end","id":"msg_1"}"#)?;
```

---

## 61. MCP Protocol

**What**: Implementation of Anthropic's Model Context Protocol over JSON-RPC 2.0. The
server negotiates **2025-03-26** (`MCP_VERSION`) and falls back to 2024-11-05
(`MCP_VERSION_PREVIOUS`) for older clients — this line used to name the fallback as if it
were the current version. Provides both a server side (register tools, resources, and
prompts) and a client side (call tools, read resources, retrieve prompts from remote MCP
servers).

To actually **run** a server, use the `ai_mcp_server` binary: JSON-RPC over stdio, the
transport MCP clients launch. `examples/mcp_server.rs` demonstrates the API and never
reads stdin. See [BINARIES.md](BINARIES.md#ai_mcp_server-v305).

### MCP Server

```rust
use ai_assistant::mcp_protocol::{McpServer, McpTool, McpResource, McpResourceContent};

let mut server = McpServer::new("my-assistant", "1.0.0");

let tool = McpTool::new("search", "Search the knowledge base")
    .with_property("query", "string", "The search query", true)
    .with_property("limit", "integer", "Max results", false);

server.register_tool(tool, |args| {
    let query = args["query"].as_str().unwrap_or("");
    Ok(serde_json::json!({ "results": [format!("Result for: {}", query)] }))
});

let request_json = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
let response_json = server.handle_message(request_json);
```

### MCP Client

```rust
use ai_assistant::mcp_protocol::McpClient;

let mut client = McpClient::new("http://localhost:9000/mcp");
let capabilities = client.initialize()?;

let tools = client.list_tools()?;
for tool in &tools {
    println!("Tool: {} - {}", tool.name, tool.description);
}

let result = client
    .call_tool("search", serde_json::json!({ "query": "Rust ownership" }))
    ?;
println!("{result}");
```

---

## 62. HTTP API Server

**What**: Lightweight embedded HTTP server that exposes an `AiAssistant` instance as a REST API using only `std::net::TcpListener`. Endpoints: `GET /health`, `GET /models`, `POST /chat`, `GET /config`, `POST /config`.

### Blocking Server

```rust
use ai_assistant::server::{AiServer, ServerConfig};

let config = ServerConfig::default()
    .with_host("127.0.0.1".to_string())
    .with_port(8090)
    .with_max_body_size(1_048_576)
    .with_read_timeout_secs(30);

let server = AiServer::new(config);
server.run_blocking()?;
```

### Background Server

```rust
use ai_assistant::server::{AiServer, ServerConfig};
use ai_assistant::{AiAssistant, AiConfig};

// An assistant configured before the server takes it
let mut assistant = AiAssistant::new();
assistant.load_config(AiConfig::default().with_ollama_url("http://localhost:11434".to_string()));

// Port 0: the system picks a free port and the handle says which
let server = AiServer::with_assistant(ServerConfig::default().with_port(0), assistant);
let handle = server.start_background()?;

println!("Server running at {}", handle.url());
// POST http://<addr>/chat  {"message": "Hello"}
assert!(handle.url().starts_with("http://127.0.0.1:"));

// Ask the background thread to stop
handle.shutdown();
```

### Several at once

`/v1/chat/completions`, `/api/chat` and `/api/generate` are answered at the same time, as many as `ServerConfig::engines` can take. `/chat` writes in the conversation of the server, one after the other. See [Several Engines](#several-engines) and [the deployment page](DEPLOYMENT.md#several-requests-at-once).

---

## 63. Event System

**What**: A synchronous, multi-handler event bus covering the full `AiAssistant` lifecycle. Events span seven categories: `response`, `provider`, `session`, `context`, `model`, `rag`, and `tool`.

### Registering Handlers

```rust
use ai_assistant::events::{EventBus, AiEvent, EventHandler};
use std::sync::Arc;

let mut bus = EventBus::with_history(200);

bus.on(|event| {
    println!("[{}] {}", event.category(), event.name());
});

bus.emit(AiEvent::ProviderAttempt {
    provider: "ollama".to_string(),
    model: "llama3".to_string(),
});
bus.emit(AiEvent::ResponseComplete { response_length: 512 });

println!("Total provider events: {}", bus.count_events("provider"));
```

### Built-in Handlers

```rust
use ai_assistant::events::{EventBus, LoggingHandler, LogLevel, CollectingHandler};
use std::sync::Arc;

let mut bus = EventBus::new();
bus.add_handler(Arc::new(LoggingHandler::new(LogLevel::Info)));

let collector = CollectingHandler::new();
bus.add_handler(Arc::new(collector));
```

### History and Replay

```rust
use ai_assistant::events::{EventBus, AiEvent};

let bus = EventBus::with_history(500);
// ... emit events ...

let history = bus.history();
for entry in &history {
    println!("[{}ms] {}", entry.timestamp_ms, entry.event.name());
}
bus.clear_history();
```

---

## 64. Content Encryption

**What**: Encrypt and decrypt conversation content using symmetric key encryption. `Aes256Gcm` is authenticated encryption, with the `rag` feature; without it, encrypting is an error. `ChaCha20Poly1305` is not implemented and is an error too. `Xor` is for demonstrations and protects nothing.

### Creating Keys and Encrypting Content

```rust
use ai_assistant::content_encryption::{
    ContentEncryptor, EncryptionKey, EncryptionAlgorithm,
};

let mut encryptor = ContentEncryptor::new();

let key = EncryptionKey::new("key-1", vec![0u8; 32], EncryptionAlgorithm::Aes256Gcm);
encryptor.add_key(key);

let encrypted = encryptor.encrypt_string("Hello, secret world!").unwrap();
let plaintext = encryptor.decrypt_string(&encrypted).unwrap();
assert_eq!(plaintext, "Hello, secret world!");
```

### Key Rotation

```rust
use ai_assistant::content_encryption::{ContentEncryptor, EncryptionKey, EncryptionAlgorithm};

let mut encryptor = ContentEncryptor::new();

let key_a = EncryptionKey::new("key-a", vec![1u8; 32], EncryptionAlgorithm::Aes256Gcm);
let key_b = EncryptionKey::new("key-b", vec![2u8; 32], EncryptionAlgorithm::Aes256Gcm);

encryptor.add_key(key_a);
encryptor.add_key(key_b);
encryptor.set_active_key("key-b").unwrap();
// Old ciphertexts encrypted with key-a still decrypt correctly
```

**Feature flag**: `rag` (enables real AES-256-GCM authenticated encryption)

---

## 65. Access Control

**What**: Role-based access control (RBAC) for resources. Supports role inheritance, explicit deny rules, conditional access (MFA, IP ranges, usage caps), and fine-grained per-resource-instance entries.

### Defining Roles and Checking Permissions

```rust
use ai_assistant::access_control::{AccessControlManager, Permission, ResourceType};

let mut acl = AccessControlManager::new();

acl.assign_role("alice", "editor");
acl.assign_role("bob", "viewer");

let result = acl.check_permission(
    "alice",
    ResourceType::Conversation,
    Permission::Write,
    None,
);
```

### Custom Roles with Inheritance

```rust
use ai_assistant::access_control::{AccessControlManager, Role, Permission, ResourceType};

let mut acl = AccessControlManager::new();

let analyst = Role::new("analyst")
    .inherits_from("viewer")
    .with_permission(ResourceType::Memory, Permission::Read)
    .with_permission(ResourceType::Model, Permission::Execute);

acl.add_role(analyst);
acl.assign_role("carol", "analyst");
```

### Per-Resource Entries and Deny Rules

```rust
use ai_assistant::access_control::{
    AccessControlManager, AccessControlEntry, AccessCondition,
    Permission, ResourceType,
};

let mut acl = AccessControlManager::new();

let entry = AccessControlEntry::new("dave", ResourceType::Conversation)
    .with_permissions(&[Permission::Read, Permission::Write])
    .for_resource("conv-42")
    .with_condition(AccessCondition::RequiresMfa);

acl.add_entry(entry);
acl.deny("dave", ResourceType::Conversation, Permission::Delete);
```

`AccessCondition::Custom("license")` is a condition of your application: it denies until you say it holds, with `acl.satisfy_condition("dave", "license")`.

---

## 66. Request Signing

**What**: Sign outgoing requests with a shared secret and verify incoming requests to confirm authenticity. Uses a timestamp-and-nonce scheme with constant-time comparison.

### Signing and Verifying

```rust
use ai_assistant::request_signing::{
    RequestSigner, RequestVerifier, SignatureAlgorithm, SignatureError,
};

let signer = RequestSigner::new(b"my-shared-secret", SignatureAlgorithm::HmacSha256);

let signed = signer.sign(r#"{"model":"llama3","prompt":"Hello"}"#);
println!("Signature: {}", signed.signature);

// Accept requests up to 60 seconds old
match signer.verify(&signed, 60) {
    Ok(()) => println!("Request is authentic"),
    Err(SignatureError::Expired) => eprintln!("Request too old"),
    Err(SignatureError::Invalid) => eprintln!("Signature mismatch"),
    Err(other) => eprintln!("Refused: {other}"),
}

// The signer does not notice the same request sent twice inside that minute.
// RequestVerifier does: it remembers the nonces it has seen.
let verifier = RequestVerifier::new(b"my-shared-secret", SignatureAlgorithm::HmacSha256, 60);
assert_eq!(verifier.verify(&signed), Ok(()));
assert_eq!(verifier.verify(&signed), Err(SignatureError::ReplayedNonce));
```

---

## 67. Request Queue

**What**: A queue with priorities for what your own program does in order: jobs to send, documents to read. `Critical > High > Normal > Low > Background`, in turns between users, and from the first to the last. What waits long goes up. To ask models several at once, [engines](#several-engines) have a queue of their own.

### Put in and take out

```rust
use ai_assistant::{Priority, PriorityQueue, PriorityRequest};

let queue = PriorityQueue::new(100);

queue.enqueue(PriorityRequest::new("Summarize this", Priority::Low))?;
queue.enqueue(PriorityRequest::new("Cancel operation", Priority::High))?;

let first = queue.dequeue().unwrap();
assert_eq!(first.content, "Cancel operation");
```

`dequeue_blocking` waits until there is something, and gives `None` when somebody calls `close` and nothing is left.

### How it goes

```rust
use ai_assistant::{Priority, PriorityQueue, PriorityRequest};

let queue = PriorityQueue::new(2);
for text in ["one", "two", "three"] {
    // The third does not fit, and it is an error
    let _ = queue.enqueue(PriorityRequest::new(text, Priority::Normal));
}
queue.dequeue();

let stats = queue.stats();
assert_eq!((stats.current_size, stats.total_dequeued, stats.total_refused), (1, 1, 1));
```

---

## 68. Webhooks

**What**: Send HTTP event notifications to external endpoints. Supports per-webhook event filtering, shared-secret signing, custom headers, configurable timeouts, and automatic retry.

### Registering and Sending

```rust
use ai_assistant::webhooks::{WebhookManager, WebhookConfig, WebhookEvent, WebhookPayload};

let mut manager = WebhookManager::new();

let config = WebhookConfig::new("https://example.com/hooks/ai")
    .with_events(vec![WebhookEvent::MessageReceived, WebhookEvent::ErrorOccurred])
    .with_secret("my-webhook-secret")
    .with_header("Authorization", "Bearer token123");

manager.register(config);

let payload = WebhookPayload::new(
    WebhookEvent::MessageReceived,
    serde_json::json!({"session_id": "sess-1", "message": "Hello"}),
);

let results = manager.send(payload);
for result in &results {
    println!("Success: {}, attempts: {}", result.success, result.attempts);
}

let stats = manager.stats();
println!("Success rate: {:.1}%", stats.success_rate * 100.0);
```

---

## 69. Model Ensemble

**What**: Combines outputs from multiple AI models using configurable strategies (voting, weighted averaging, best-of-N, cascade) to improve accuracy and reliability.

### Building an Ensemble

```rust
use ai_assistant::model_ensemble::{
    Ensemble, EnsembleConfigBuilder, EnsembleModel, EnsembleStrategy,
};

let config = EnsembleConfigBuilder::new()
    .strategy(EnsembleStrategy::BestOfN)
    .timeout(std::time::Duration::from_secs(20))
    .min_models(2)
    .parallel(true)
    .add_model(EnsembleModel::new("llama3:8b", "ollama").with_weight(1.0))
    .add_model(EnsembleModel::new("mistral:7b", "ollama").with_weight(0.9))
    .build();

let ensemble = Ensemble::new(config);

// Stand-in: in real use this closure calls the model named by `model_id`
let result = ensemble.execute_concurrently("Explain backpropagation", |prompt, model_id, provider| {
    Ok(format!("[{provider}/{model_id}] response to: {prompt}"))
});

println!("Winner: {:?}", result.winning_model);
println!("Agreement: {:.0}%", result.agreement * 100.0);
```

`execute_concurrently` asks all the models at once (`parallel`) and stops waiting for one after `timeout`. `execute` takes a closure that need not be `Send`, so it goes one by one and waits for each. In both, with fewer than `min_models` answers `response` is empty and `winning_model` is `None`.

With [several engines](#several-engines), `execute_with_engines(prompt, &engines, &assistant.config)` asks the real models: each one waits for a place in an engine of its `provider`, and its time counts from there.

### Available Strategies

| Strategy | Description |
|---|---|
| `Voting` | Majority vote across model responses |
| `WeightedVoting` | Vote weighted by `EnsembleModel::weight` |
| `BestOfN` | Pick highest-scoring response |
| `Cascade` | Call every model, then take the first successful response in order |
| `Routing` | Route query to the most specialised model |

---

## 70. Prompt Optimizer

**What**: A/B tests prompt templates and learns from feedback to automatically select the most effective variant, with configurable exploration vs. exploitation balance. The choice depends on the feedback of each template, not on the query. Up to `max_active_variants` compete at once and the others wait for one to be retired; with `auto_generate`, each variant brings a shorter one.

### Registering Variants and Selecting

```rust
use ai_assistant::prompt_optimizer::{Feedback, OptimizerConfig, PromptOptimizer};

let mut optimizer = PromptOptimizer::new(OptimizerConfig::default());

// add_variant returns the id of the variant; feedback goes by id, not by name
let concise = optimizer.add_variant("concise", "Answer briefly: {query}");
optimizer.add_variant("detailed", "Provide a thorough answer to: {query}. Include examples.");
optimizer.add_variant("cot", "Think step by step, then answer: {query}");

// With fewer than 5 uses per variant (the default) this is a random pick
if let Some(variant) = optimizer.select_best("What is attention in transformers?") {
    let prompt = variant.apply_query("What is attention in transformers?");
    println!("Using '{}': {}", variant.name, prompt);
}

// Record feedback to close the loop
optimizer.record_feedback(&concise, Feedback {
    success: true,
    quality_score: Some(0.85),
    response_time_ms: Some(1200),
    token_count: Some(148),
    user_rating: None,
    notes: None,
});
assert_eq!(optimizer.feedback_count(), 1);
```

---

## 71. Quantization

**What**: Detects quantization formats (GGUF, GPTQ, AWQ, EXL2), calculates VRAM/RAM requirements, and recommends the optimal format for a given hardware profile.

### Detecting a Format

```rust
use ai_assistant::quantization::{QuantizationDetector, QuantFormat};

let detector = QuantizationDetector::new();

let format = detector.detect_format("llama-3-13b-q4_k_m.gguf");
if let Some(fmt) = format {
    println!("Format: {}, Bits: {}", fmt.name(), fmt.bits_per_weight());
    println!("Quality: {:.1}%", fmt.quality_retention() * 100.0);

    let mem = detector.estimate_memory("13B", &fmt);
    println!("Total: {:.1} GB, CPU ok: {}", mem.total_gb, mem.cpu_compatible);
}
```

### Hardware-Aware Recommendations

```rust
use ai_assistant::quantization::{QuantizationDetector, HardwareProfile};

let detector = QuantizationDetector::new();

let hw = HardwareProfile::nvidia(8.0, 32.0); // 8 GB VRAM, 32 GB RAM
let rec = detector.recommend_quantization("13B", &hw);
println!("Recommended: {} (confidence: {:.0}%)", rec.format.name(), rec.confidence * 100.0);
println!("Reason: {}", rec.reason);
```

---

## 72. WASM Support

**What**: Platform detection, capability queries, and cross-platform utilities (time, HTTP) that compile for both native and `wasm32` targets.

**Feature flag**: `wasm` (the whole module is behind it, on every target)

### Platform Detection

```rust
use ai_assistant::wasm::{is_wasm, PlatformCapabilities, Capability};

if is_wasm() {
    println!("Running in WebAssembly");
}

let caps = PlatformCapabilities::current();
if !caps.has(Capability::Filesystem) {
    println!("No filesystem - use in-memory storage");
}
if caps.has_all(&[Capability::Network, Capability::SystemTime]) {
    println!("Can make timed network requests");
}

println!("filesystem: {}, threads: {}, sqlite: {}", caps.filesystem, caps.threads, caps.sqlite);
```

---

## 73. OpenAPI Export

**What**: Builds OpenAPI 3.0 specifications programmatically using a fluent builder API and exports them as JSON or YAML.

### Building a Spec

```rust
use ai_assistant::openapi_export::{
    OpenApiBuilder, OperationBuilder, OpenApiPathItem, JsonSchema,
};

let spec = OpenApiBuilder::new()
    .title("My AI API")
    .description("Local LLM gateway")
    .version("1.0.0")
    .server("http://localhost:8080", Some("Local development"))
    .tag("chat", Some("Chat completion endpoints"))
    .schema("ChatRequest",
        JsonSchema::object()
            .with_property("model",  JsonSchema::string())
            .with_property("prompt", JsonSchema::string())
            .with_required(vec!["model", "prompt"]),
    )
    .path("/v1/chat", OpenApiPathItem {
        post: Some(
            OperationBuilder::new()
                .summary("Chat completion")
                .tag("chat")
                .operation_id("chatComplete")
                .build()
        ),
        ..Default::default()
    })
    .build();
```

### Exporting

```rust
use ai_assistant::openapi_export::{export_to_json, export_to_yaml, generate_ai_assistant_spec};

let spec = generate_ai_assistant_spec();
let json = export_to_json(&spec)?;
let yaml = export_to_yaml(&spec)?;
assert!(json.contains("\"openapi\": \"3.0.3\""));
assert!(yaml.contains("openapi: \"3.0.3\""));
assert_eq!(spec.paths.len(), 3);
println!("Exported {} paths", spec.paths.len());
```

---

## 74. Model Capability Registry

**What**: A registry of known models with their capabilities (context size, vision, tool use, streaming, etc.), enabling informed model selection at runtime. It is a table written by hand in the crate: check what matters to you against your provider, and `register` the models it lacks.

```rust
use ai_assistant::{AiProvider, ModelCapabilityInfo, ModelInfo, ModelRegistry};

let registry = ModelRegistry::with_known_models();

// Look up a model's capabilities
let model = registry.get("gpt-4o").ok_or("not in the registry")?;
let caps = model.capabilities.as_ref().ok_or("no capability data")?;
assert_eq!(caps.context_window, Some(128_000)); // None when it is not known
assert!(caps.supports_vision);
assert!(caps.supports_tool_calling);
assert!(caps.supports_streaming);

// Register a custom model
let mut registry = ModelRegistry::new();
registry.register(
    ModelInfo::new("my-model", AiProvider::Ollama)
        .with_capabilities(ModelCapabilityInfo {
            context_window: Some(8192),
            supports_vision: false,
            supports_tool_calling: true,
            supports_streaming: true,
            ..Default::default()
        }),
);
assert_eq!(registry.models_with_tools().len(), 1);
```

Pre-registered models include GPT-4o, GPT-4o-mini, Claude 3.5 Sonnet, Claude 3 Haiku, Gemini 1.5 Pro, Llama 3, and Mistral with accurate capability metadata.

---

## 75. Examples

The crate ships 15 runnable examples in the `examples/` directory. Each declares `required-features` in `Cargo.toml` so they are automatically skipped when features are missing.

| Example | Features Required | Description |
|---------|-------------------|-------------|
| `basic_chat` | (none) | Basic chat interaction with a provider |
| `streaming` | (none) | Streaming response demonstration |
| `quality_tests` | (none) | Quality analysis and scoring |
| `multi_agent` | `multi-agent` | Multi-agent session orchestration |
| `vector_search` | `embeddings` | Local embeddings and vector search |
| `mcp_server` | `tools` | MCP protocol server example |
| `rag_pipeline` | `rag` | Complete RAG pipeline with chunking, embedding, retrieval |
| `knowledge_graph` | `rag` | Knowledge graph construction and graph-enhanced RAG |
| `encrypted_knowledge` | `rag` | KPKG encrypted knowledge package creation and reading |
| `dag_workflow` | (none) | DAG-based workflow orchestration |
| `autonomous_agent` | `autonomous` | Autonomous agent with policies and tool execution |
| `scheduler_agent` | `scheduler` | Cron-scheduled agent with triggers |
| `p2p_network` | `p2p` | P2P networking with NAT traversal and knowledge sharing |
| `repl_demo` | (none) | Interactive REPL engine demonstration |
| `ab_testing_demo` | `eval` | A/B testing framework demonstration |

Run an example:

```bash
# Basic example (no extra features needed)
cargo run --example basic_chat

# Example requiring feature flags
cargo run --example rag_pipeline --features rag
cargo run --example autonomous_agent --features autonomous
cargo run --example p2p_network --features p2p
cargo run --example ab_testing_demo --features eval
```

---

## 76. REPL/CLI, Reranking & A/B Testing

**Phase 9** adds three modules: an interactive REPL engine, a reranking pipeline for RAG results, and a complete A/B testing framework.

### REPL/CLI (`repl.rs` + `bin/ai_assistant_cli.rs`)

**What**: An interactive Read-Eval-Print Loop (REPL) engine that provides a terminal-based interface for conversing with the AI assistant without requiring a graphical UI.

**Why**: Enables headless usage, scripting integration, and rapid testing without external dependencies.

**How**:

```rust
use ai_assistant::repl::{ReplAction, ReplCommand, ReplConfig, ReplEngine};

// Create and configure the REPL
let config = ReplConfig::default().with_prompt_string("ai> ".to_string());
let mut repl = ReplEngine::new(config);

// The engine parses each line and says what it is; acting on it is the caller's job
let action = repl.process_input("/model llama3.2");
assert_eq!(
    action,
    ReplAction::ExecuteCommand(ReplCommand::Model("llama3.2".to_string()))
);

// Commands it recognises (the text is `ReplEngine::format_help()`):
//   /help, /h, /?      - Show available commands
//   /exit, /quit, /q   - Exit the REPL
//   /models            - List available models
//   /model <name>      - Switch to a different model
//   /template <name>   - Set a conversation template
//   /config            - Show current configuration
//   /history           - Show conversation history
//   /clear             - Clear conversation history
//   /save <path>       - Save session to a file
//   /load <path>       - Load session from a file
//   /cost, /test, /bench, /precision
// Anything else is a message for the model: `ReplAction::SendMessage`.
```

The `ai_assistant_cli` binary provides a ready-to-run CLI:

```bash
cargo run --bin ai_assistant_cli --features full
```

The binary reads lines from standard input and hands them to `ReplEngine`. It has no tab completion, no colour themes and no multi-session management, and the command history lives in memory for the length of the run. `/save <path>` and `/load <path>` write and read one session.

### Reranking (`reranker.rs`)

**What**: A pipeline of reranking strategies that improve the precision of RAG retrieval and vector search results by re-scoring and reordering candidates after initial retrieval.

**Why**: Initial vector similarity search returns approximate results. Reranking gives the top candidates a second, more careful score before they are shown to the user or fed into the LLM context.

**What it is not**: there is no neural model in this module. The scorer that ships, `CrossEncoderReranker::default_scorer()`, is Jaccard word overlap, and `DiversityReranker` measures similarity the same way. Word overlap reorders by vocabulary, which is what a keyword search already did. A model enters only when you pass its scoring function to `CrossEncoderReranker::new`.

**How**:

```rust
use ai_assistant::reranker::{
    CascadeReranker, CrossEncoderReranker, DiversityReranker, ReciprocalRankFusion, Reranker,
    RerankerConfig, RerankerPipeline, ScoredDocument,
};

// What the first retrieval returned: text, score, original rank
let candidates = vec![
    ScoredDocument::new("Rust has a borrow checker", 0.9, 0),
    ScoredDocument::new("The borrow checker enforces ownership in Rust", 0.8, 1),
    ScoredDocument::new("Python uses garbage collection", 0.7, 2),
];
let query = "rust borrow checker";
let config = RerankerConfig::default().with_top_k(10);

// Cross-encoder: score each (query, document) pair.
// `default_scorer()` is word overlap (Jaccard), not a model. When you have a
// model, hand its scoring function to `CrossEncoderReranker::new(..)`.
let cross_encoder = CrossEncoderReranker::default_scorer();
let reranked = cross_encoder.rerank(query, &candidates, &config);
// Three of its five distinct words are the query's: it comes first
assert_eq!(reranked[0].content, "Rust has a borrow checker");

// Reciprocal Rank Fusion: merge multiple ranked lists
let ranking_a = candidates.clone();
let ranking_b = reranked.clone();
let rrf = ReciprocalRankFusion::new(60); // k=60
let fused = rrf.fuse(&[ranking_a, ranking_b]);

// Diversity reranker: Maximum Marginal Relevance (MMR)
let diversity = DiversityReranker::new(0.7); // lambda=0.7
let diverse = diversity.rerank(query, &candidates, &config);

// Cascade: a cheap first pass keeps the best 50, a second pass reranks them
let cascade = CascadeReranker::new(50)
    .with_first_pass(Box::new(CrossEncoderReranker::default_scorer()))
    .with_second_pass(Box::new(DiversityReranker::new(0.7)));
let cascaded = cascade.rerank(query, &candidates, &config);

// Full pipeline combining multiple strategies
let pipeline = RerankerPipeline::new()
    .add_stage(Box::new(cross_encoder))
    .add_stage(Box::new(diversity));
let final_results = pipeline.run(query, candidates, &config);
```

| Reranker | Strategy | Use Case |
|----------|----------|----------|
| `CrossEncoderReranker` | Query-document relevance scoring | Precision-focused retrieval |
| `ReciprocalRankFusion` | Merge multiple rankings (RRF) | Combining diverse search methods |
| `DiversityReranker` | Maximum Marginal Relevance (MMR) | Reducing redundancy in results |
| `CascadeReranker` | A first pass that keeps the best `k`, then a second pass over them | Two-stage reranking |
| `RerankerPipeline` | Configurable stage composition | Production reranking workflows |

### A/B Testing (`ab_testing.rs`)

**What**: A framework for running controlled experiments on prompts, model configurations, and other parameters, with statistical significance testing to determine which variant performs better.

**Why**: Making data-driven decisions about prompt engineering and model selection requires systematic experimentation, not guesswork. This module provides deterministic variant assignment, metric tracking, and significance testing.

**How**:

```rust
use ai_assistant::ab_testing::{ExperimentManager, ExperimentVariant};

let mut manager = ExperimentManager::new();

// An experiment needs at least two variants: (name, description, traffic weight).
// It is running as soon as it is created, and the manager assigns its id.
let id = manager.create_experiment(
    "prompt_style",
    vec![
        ExperimentVariant::new("formal", "You are a formal assistant.", 0.5),
        ExperimentVariant::new("casual", "Hey! I'm your casual helper.", 0.5),
    ],
)?;

// Assign a user to a variant (deterministic by user and experiment id, FNV-1a)
let assignment = manager.assign_user(&id, "user_123")?;
println!("{} gets '{}'", assignment.user_id, assignment.variant_name);

// Record a metric against the variant that user was given
manager.record_metric(&id, assignment.variant_index, 4.5)?; // e.g., satisfaction score

// Welch's t-test of every variant against every other, at 95% confidence. The
// p-values are multiplied by the number of comparisons (Bonferroni), and there is
// a recommended variant only when the best one differs from each of the others
let result = manager.get_results(&id, 0.95)?;
// result.is_significant, result.p_value, result.recommended_variant, result.comparisons

// Early stopping is a check you call: Some(winner) once p < 0.05
if let Some(winner) = manager.check_early_stopping(&id, 0.05)? {
    println!("'{winner}' wins; stopping");
    manager.stop_experiment(&id)?;
}
```

**AiAssistant integration**:

```rust
use ai_assistant::ab_testing::ExperimentVariant;
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::default();
assistant.init_experiment_manager();

// The assistant holds the manager for you; it does not consult it when sending
if let Some(manager) = assistant.experiment_manager_mut() {
    let id = manager.create_experiment(
        "prompt_style",
        vec![
            ExperimentVariant::new("formal", "You are a formal assistant.", 0.5),
            ExperimentVariant::new("casual", "Hey! I'm your casual helper.", 0.5),
        ],
    )?;
    println!("created {id}");
}
```

**Statistical methods**:
- **Welch's t-test**: what `get_results` and `check_early_stopping` run, on the first two variants. Handles unequal variances and sample sizes.
- **Chi-square test**: `SignificanceCalculator::chi_square_test(&[(successes, trials), ..])`, a standalone function for conversion counts. The manager does not call it.
- **Early stopping**: `check_early_stopping(id, p_threshold)` returns the winner once the t-test passes the threshold. Nothing stops by itself: call `stop_experiment`. `AiAssistant` holds the manager for you and does not consult it when sending.

---

## 77. Cost Tracking & Multi-Modal RAG

**Phase 10** adds three modules: token counting, a real-time cost tracking dashboard with middleware, and a multi-modal RAG pipeline for handling text, images, and other modalities.

### Counting tokens (`token_counter.rs`)

**What**: How many tokens a text will take, before sending it. Exact counts exist only with the `precise-tokens` feature (`TiktokenCounter`), and only for OpenAI model names. Every other model is estimated from words, punctuation and digits.

**Why**: The count decides what fits in the context and what a request will cost. When it decides a bill, use the count the provider returns with its answer.

**How**:

```rust
use ai_assistant::token_counter::{
    ApproximateCounter, ProviderTokenCounter, TokenBudget, TokenCounter,
};

// An estimate, from words, punctuation and digits
let approx = ApproximateCounter::new();
let count = approx.count("Hello, world!");

// The model's own tokenizer where this build has it, the estimate where not
let provider = ProviderTokenCounter::new();
let count = provider.for_model("gpt-4o").count("Hello, world!");

// Token budget: shares of the total for system prompt, knowledge and history.
// What is left is reserved for the response. Panics if the shares exceed 1.0.
let budget = TokenBudget::new(4096);
let allocation = budget.allocate(0.10, 0.40, 0.30);
// allocation.system_tokens, .knowledge_tokens, .history_tokens, .response_reserve
```

How far off each one is, against the tokenizers of `gpt-4` and `gpt-4o` over texts of this repository (measured 2026-12-31 with `cargo test --features "full,precise-tokens" --lib the_estimate_stays_near -- --nocapture`). In each cell, first `gpt-4` and then `gpt-4o`:

| Text | `ApproximateCounter` | `BpeTokenCounter` |
|------|----------------------|-------------------|
| English | -5 %, -4 % | +195 %, +196 % |
| Spanish | +7 %, +16 % | +165 %, +188 % |
| Rust | +14 %, +13 % | +210 %, +209 % |
| JSON | -15 %, -16 % | +213 %, +209 % |
| columns of figures | -10 %, -10 % | +78 %, +78 % |

`BpeTokenCounter` is a table of about 200 merges that shows how BPE works. Until 0.2.638 GPT, Claude, Gemini, Mistral and DeepSeek were counted with it, and so their costs and their use of the context came out about three times too high. There is no tokenizer here for the models that are not from OpenAI, so their error is not measured.

### Cost Integration (`cost_integration.rs`)

**What**: A real-time cost tracking dashboard with request-level cost recording, provider-level aggregation, budget alerts, and middleware for intercepting requests before they are sent.

**Why**: Without visibility into costs, LLM usage can spiral unexpectedly. This module provides per-request tracking, daily/monthly budget limits, and a middleware layer that can warn or block requests that would exceed the budget.

**How**:

```rust
use ai_assistant::cost_integration::{
    CostAwareConfig, CostDashboard, CostDecision, CostMiddleware, DefaultCostMiddleware,
    RequestType,
};

// Create a cost dashboard
let mut dashboard = CostDashboard::new();

// Record a request: model, input tokens, output tokens, type. The dashboard works
// out the cost from its own price table and stamps the time.
dashboard.record("gpt-4", 500, 200, RequestType::Chat);

// Get cost report
assert_eq!(dashboard.total_requests(), 1);
assert!((dashboard.total_cost() - 0.027).abs() < 1e-9); // 500 x $30/M + 200 x $60/M
println!("{:?}", dashboard.cost_by_model());
println!("{}", dashboard.format_report());

// Middleware: intercept requests and decide allow/warn/block. It keeps its own
// dashboard; `post_response` records the real usage there.
let config = CostAwareConfig::default()
    .with_daily_budget(Some(10.0))
    .with_monthly_budget(Some(100.0));
let middleware = DefaultCostMiddleware::new(config);

let decision = middleware.pre_request("gpt-4", 500);
match decision {
    CostDecision::Allow => { /* proceed */ },
    CostDecision::Warn(msg) => println!("proceed, but: {msg}"),
    CostDecision::Block(msg) => println!("reject: {msg}"),
    _ => { /* the enum may grow */ },
}
```

**REPL integration**: The `/cost` command displays the current cost dashboard in the REPL.

**AiAssistant integration**:

```rust
use ai_assistant::{AiAssistant, RequestType};

let mut assistant = AiAssistant::default();
assistant.init_cost_tracking();

// Access the dashboard. Both are `None` until `init_cost_tracking()` is called.
let dashboard = assistant.cost_dashboard().unwrap();
assert_eq!(dashboard.total_requests(), 0);
let report = assistant.cost_report().unwrap(); // the dashboard as text
assert!(report.contains("Total requests: 0"));

// Mutable access for recording: model, input tokens, output tokens, kind of
// request. `poll_response` makes this call itself when a response completes.
let dashboard_mut = assistant.cost_dashboard_mut().unwrap();
dashboard_mut.record("gpt-4o", 500, 200, RequestType::Chat);
assert_eq!(dashboard_mut.total_requests(), 1);
```

### Multi-Modal RAG (`multimodal_rag.rs`)

**What**: The retrieval half of a RAG pipeline for documents with several content modalities (text, images, tables, code) rather than only plain text. A chunk is scored by the words it shares with the query -- an image by the words of its caption -- times the weight of its modality. No image is read and there are no embeddings in this module, and `MultiModalPipeline::query` returns the scored chunks: it does not generate an answer.

**Why**: Real-world documents contain images, tables, code blocks, and other non-text content. A text-only RAG pipeline misses important information. Multi-modal RAG indexes and retrieves across all modalities for more complete answers.

**How**:

```rust
use ai_assistant::multimodal_rag::{
    ModalityType, MultiModalChunk, MultiModalConfig, MultiModalDocument, MultiModalPipeline,
    MultiModalResult, MultiModalRetriever,
};

// Create a multi-modal document with mixed content
let mut doc = MultiModalDocument::new().with_title("architecture_guide");
doc.add_section(MultiModalChunk::text("The system uses a microservices architecture..."));
doc.add_section(MultiModalChunk::image("diagram.png", "Architecture diagram showing 3 services"));
doc.add_section(MultiModalChunk::table("| Service | Port |\n|---------|------|\n| API | 8080 |"));

// The retriever keeps no index: it scores the chunks it is handed. A score is
// word overlap with the query (for an image, with its caption) times the weight
// of the modality. `min_score` 0.0 keeps every chunk; the default, 0.1, would
// leave only the text one here.
let retriever = MultiModalRetriever::new(MultiModalConfig::default().with_min_score(0.0));

// Search across all modalities
let results = retriever.retrieve("microservices architecture", &doc.sections);
assert_eq!(results.len(), 3); // text, image and table, in that order of score
for result in &results {
    match result.modality {
        ModalityType::Text => println!("Text: {}", result.content),
        ModalityType::Image => println!("Image: {}", result.caption.as_deref().unwrap_or("")),
        ModalityType::Table => println!("Table: {}", result.content),
        _ => {}
    }
}

// Full pipeline: it stores the chunks and retrieves from them
let mut pipeline = MultiModalPipeline::with_defaults();
pipeline.add_document(doc);
let result: MultiModalResult = pipeline.query("How is the system architected?");
// result.chunks, result.text_chunks, result.image_chunks, result.query, result.total_candidates
```

| Type | `ModalityType` | What it stores |
|------|----------------|----------------|
| Text | `Text` | Plain text content |
| Image | `Image` | Image path + optional caption |
| Table | `Table` | Structured tabular data |
| Code | `Code` | Code snippets with language info |

### New Examples

| Example | Description |
|---------|-------------|
| `cost_tracking` | Demonstrates cost dashboard, middleware, and budget alerts |
| `multimodal` | Demonstrates multi-modal document indexing and retrieval |

---

## 78. UI Framework Hooks

Frontend frameworks (React, Vue, Svelte) need typed event streams. The `ui_hooks` module provides Rust-side callback infrastructure for this.

### ChatStreamEvent

Eight event variants for real-time UI updates:

```rust
use ai_assistant::{ChatHooks, ChatStreamEvent, ChatStatus, StreamAdapter, UsageInfo};

// Subscribe to events
let mut hooks = ChatHooks::new();
hooks.on_event(Box::new(|event| {
    println!("{}: {}", event.event_type(), event.to_json());
}));

// Emit events
hooks.emit(ChatStreamEvent::StatusChange { status: ChatStatus::Thinking });
hooks.emit(ChatStreamEvent::MessageStart { id: "msg-1".into(), role: "assistant".into() });
hooks.emit(ChatStreamEvent::MessageDelta { id: "msg-1".into(), content_chunk: "Hello!".into() });
hooks.emit(ChatStreamEvent::MessageEnd { id: "msg-1".into(), finish_reason: "stop".into(), usage: Some(UsageInfo::new(100, 50)) });
```

### StreamAdapter

Convert raw chunks to typed events:

```rust
use ai_assistant::StreamAdapter;

let events = StreamAdapter::from_chunks(&["Hello", " world"]);
// Produces: MessageStart + 2x MessageDelta + MessageEnd
let kinds: Vec<&str> = events.iter().map(|e| e.event_type()).collect();
assert_eq!(kinds, ["message_start", "message_delta", "message_delta", "message_end"]);

let tool_events = StreamAdapter::from_tool_call("search", "{\"q\":\"rust\"}", "{\"results\":[]}");
// Produces: ToolCallStart + ToolCallDelta + ToolCallEnd
let kinds: Vec<&str> = tool_events.iter().map(|e| e.event_type()).collect();
assert_eq!(kinds, ["tool_call_start", "tool_call_delta", "tool_call_end"]);
```

### ChatSession

Lightweight session state for UI binding:

```rust
use ai_assistant::ui_hooks::{ChatSession, ChatStatus};

let mut session = ChatSession::new();
session.add_message("user", "What is Rust?");
session.add_message("assistant", "A systems language.");
session.set_status(ChatStatus::Idle);
assert_eq!(session.message_count(), 2);
assert_eq!(session.last_assistant_message(), Some("A systems language."));

let json = session.to_json(); // Serialize for frontend consumption
assert!(json.contains("\"status\":\"idle\""));
```

| Type | Purpose |
|------|---------|
| `ChatStreamEvent` | 8-variant typed event enum |
| `ChatHooks` | Subscriber-based event broadcasting |
| `StreamAdapter` | Raw chunks to typed events |
| `ChatSession` | Session state with JSON export |
| `ChatStatus` | Idle/Thinking/Streaming/ToolCalling/Error |
| `UsageInfo` | Token usage + cost tracking |

**Example:** `cargo run --example ui_hooks_demo`

---

## 79. Agent Graph Visualization

Export agent workflows as graphs and record execution traces for analysis.

### Building Graphs

```rust
use ai_assistant::agent_graph::{AgentGraph, AgentNode, AgentEdge, EdgeType};

let mut graph = AgentGraph::new();
graph.add_node(AgentNode::new("a1", "Researcher", "research").with_capability("web_search"));
graph.add_node(AgentNode::new("a2", "Writer", "writing"));
graph.add_edge(AgentEdge::new("a1", "a2", EdgeType::DataFlow).with_label("results"));
```

### Export Formats

```rust
use ai_assistant::agent_graph::{AgentEdge, AgentGraph, AgentNode, EdgeType};

let mut graph = AgentGraph::new();
graph.add_node(AgentNode::new("a1", "Researcher", "research"));
graph.add_node(AgentNode::new("a2", "Writer", "writing"));
graph.add_edge(AgentEdge::new("a1", "a2", EdgeType::DataFlow));

println!("{}", graph.export_dot());     // Graphviz DOT
println!("{}", graph.export_mermaid()); // Mermaid flowchart
println!("{}", graph.export_json());    // JSON for D3.js
```

### From DAG

```rust
use ai_assistant::agent_graph::{AgentGraph, EdgeType};
use ai_assistant::{DagDefinition, DagNode, DagEdge};

let mut dag = DagDefinition::new();
dag.add_node(DagNode::new("fetch", "Fetch", "http"));
dag.add_node(DagNode::new("process", "Process", "transform"));
dag.add_edge(DagEdge::new("fetch", "process"));

// One graph node per DAG node (the node's action becomes its type) and one
// graph edge per DAG edge; an unconditional edge becomes a `DataFlow` one.
let graph = AgentGraph::from_dag(&dag);
assert_eq!(graph.node_count(), 2);
assert_eq!(graph.edge_count(), 1);
assert_eq!(graph.get_node("fetch").map(|n| n.agent_type.as_str()), Some("http"));
assert_eq!(graph.edges[0].edge_type, EdgeType::DataFlow);
```

### Execution Traces

```rust
use ai_assistant::agent_graph::{
    AgentEdge, AgentGraph, AgentNode, EdgeType, ExecutionTrace, GraphAnalytics, StepStatus,
    TraceStep,
};

let mut graph = AgentGraph::new();
graph.add_node(AgentNode::new("a1", "Researcher", "research"));
graph.add_node(AgentNode::new("a2", "Writer", "writing"));
graph.add_edge(AgentEdge::new("a1", "a2", EdgeType::DataFlow));

let mut trace = ExecutionTrace::new();
trace.record(TraceStep::new("a1", "search").with_duration(1200).with_status(StepStatus::Completed));
trace.record(TraceStep::new("a2", "draft").with_duration(3500).with_status(StepStatus::Completed));

// Analytics
let bottlenecks = GraphAnalytics::bottlenecks(&trace, 2000); // steps over 2000 ms
assert_eq!(bottlenecks.len(), 1);
assert_eq!(bottlenecks[0].agent_id, "a2");

let utilization = GraphAnalytics::agent_utilization(&trace); // agent -> fraction of the total time
assert!(utilization["a2"] > utilization["a1"]);

let critical = GraphAnalytics::critical_path(&graph, &trace);
assert_eq!(critical, ["a1", "a2"]);
```

| Type | Purpose |
|------|---------|
| `AgentGraph` | Node/edge graph with export |
| `AgentNode` | Agent with capabilities + metadata |
| `AgentEdge` | Typed edge (DataFlow/Control/Delegation/Communication/Dependency) |
| `ExecutionTrace` | Step-by-step execution recording |
| `TraceStep` | Individual execution step with timing |
| `GraphAnalytics` | Critical path, bottlenecks, utilization |

**Example:** `cargo run --example agent_graph_demo`

---

## 80. Embedding Providers: Unified Embedding API

**What**: A unified `EmbeddingProvider` trait that abstracts over multiple embedding backends, letting you swap between local (TF-IDF) and remote (OpenAI, Ollama, HuggingFace) embeddings without changing application code.

**Why**: Embeddings are separate from text generation. The `ProviderPlugin` trait handles chat/completion, but embedding endpoints have different APIs, dimensions, and batching semantics. A dedicated trait keeps the abstraction clean.

**The trait**:

```rust
use ai_assistant::embedding_providers::{EmbeddingProvider, create_embedding_provider};

// The trait every provider implements:
// - embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>
// - embed_single(&self, text: &str) -> Result<Vec<f32>>    (calls `embed`)
// - dimensions(&self) -> usize
// - max_tokens(&self) -> usize
// - name(&self) -> &str
```

**Four implementations**:

| Provider | Backend | Dimensions | Network |
|----------|---------|------------|---------|
| `LocalTfIdfEmbedding` | In-process TF-IDF | 256 | No |
| `OllamaEmbeddings` | Ollama `/api/embed` | 768+ | Localhost |
| `OpenAIEmbeddings` | OpenAI `/v1/embeddings` | 1536 | Cloud |
| `HuggingFaceEmbeddings` | HuggingFace Inference API | model-dependent | Cloud |

**Factory function**:

```rust
use ai_assistant::embedding_providers::create_embedding_provider;

// Quick construction by name. One argument, and it returns a Result: the
// cloud backends read their key from the environment (`OPENAI_API_KEY`,
// `HF_API_KEY`) and fail here if it is missing, rather than at first use.
let provider = create_embedding_provider("openai")?;
let local = create_embedding_provider("local")?; // TF-IDF, no network, no key
```

Accepted names: `"local"` / `"tfidf"`, `"ollama"`, `"openai"`, `"huggingface"` / `"hf"`.
Anything else is an error, not a silent fallback.

**Usage**:

```rust
use ai_assistant::embedding_providers::{create_embedding_provider, EmbeddingProvider};

let embedder = create_embedding_provider("local")?;

// `embed` is the batch call and takes a slice; `embed_single` is the
// convenience wrapper over it. There is no `embed_batch`.
let batch: Vec<Vec<f32>> = embedder.embed(&["Hello", "World"])?;
let vector: Vec<f32> = embedder.embed_single("Hello world")?;

assert_eq!(batch.len(), 2);
assert_eq!(vector.len(), embedder.dimensions());
```

---

## 81. Cloud Provider Presets

**What**: Seven new `AiProvider` variants (Groq, Together, Fireworks, DeepSeek, Mistral, Perplexity, OpenRouter) with preconfigured base URLs, environment variable names, default models, and context sizes. Plus a dedicated `GeminiProvider` for the Google Gemini native API.

**Why**: Most cloud providers expose OpenAI-compatible endpoints, but each has a different base URL, API key env var, and model naming. Hardcoding these as `AiProvider` variants means zero-config setup -- just set the env var and go.

**New AiProvider variants**:

| Variant | Base URL | Env Var | Default Model | Context |
|---------|----------|---------|---------------|---------|
| `Groq` | `api.groq.com/openai/v1` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` | 128K |
| `Together` | `api.together.xyz/v1` | `TOGETHER_API_KEY` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | 128K |
| `Fireworks` | `api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` | `accounts/fireworks/models/llama-v3p3-70b-instruct` | 128K |
| `DeepSeek` | `api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | `deepseek-chat` | 64K |
| `Mistral` | `api.mistral.ai/v1` | `MISTRAL_API_KEY` | `mistral-large-latest` | 128K |
| `Perplexity` | `api.perplexity.ai` | `PERPLEXITY_API_KEY` | `sonar-pro` | 200K |
| `OpenRouter` | `openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `openai/gpt-4o` | 128K |

**GeminiProvider** (native API):

The `GeminiProvider` implements `ProviderPlugin` for Google's native Gemini API (`generativelanguage.googleapis.com`), supporting:
- `generateContent` for chat/completion
- `streamGenerateContent` with SSE streaming
- `embedContent` for embeddings
- Function calling (tool_use)
- Model listing

```rust
use ai_assistant::gemini_provider::GeminiProvider;
use ai_assistant::ProviderPlugin;

let provider = GeminiProvider::new("your-api-key");
// Asks the Gemini API. If it cannot be reached, or refuses the key, it is an error.
let models = provider.list_models()?;
for model in &models {
    println!("{}", model.name);
}
```

**Routing**: When `AiProvider::Gemini` is selected, the provider system routes requests through the native `GeminiProvider` instead of the OpenAI-compatible path, ensuring correct request/response format translation.

---

## 82. AsyncProviderPlugin

**What**: An async version of the `ProviderPlugin` trait that uses `Pin<Box<dyn Future>>` return types instead of synchronous returns. This enables non-blocking LLM calls without pulling in the `async-trait` crate.

**Why**: The original `ProviderPlugin` trait is synchronous -- every call blocks the thread until the LLM responds. For applications that need to call multiple providers concurrently, stream responses while doing other work, or run inside an async runtime (Tokio, etc.), blocking is unacceptable. `AsyncProviderPlugin` provides first-class async support without macro magic.

**Feature gate**: `async-runtime`

**Core trait methods**:

```rust
use ai_assistant::{AsyncProviderPlugin, AsyncProviderRegistry};

// The trait every async provider implements:
// - is_available_async(&self) -> Pin<Box<dyn Future<Output = bool>>>
// - list_models_async(&self) -> Pin<Box<dyn Future<Output = Result<Vec<ModelInfo>>>>>
// - generate_async(&self, config, messages, system_prompt) -> Pin<Box<dyn Future<Output = Result<String>>>>
// - generate_streaming_async(&self, config, messages, system_prompt, tx) -> Pin<Box<dyn Future<Output = Result<()>>>>
//   (the chunks arrive through `tx`, a tokio mpsc::Sender<AiResponse>)
```

All four core methods return `Pin<Box<dyn Future<Output = T> + Send>>`, making them object-safe and compatible with `dyn AsyncProviderPlugin`.

**Default methods** (optional to override):
- `generate_with_tools_async()` -- returns "tool use not supported" by default
- `generate_embeddings_async()` -- returns "embeddings not supported" by default

Providers that support tools or embeddings can override these; everyone else gets a sensible error without boilerplate.

**SyncToAsyncAdapter**: Wraps any existing sync `ProviderPlugin` to make it usable in async contexts. Internally uses `tokio::task::spawn_blocking` to move the blocking call onto Tokio's blocking thread pool so it does not stall the async executor.

```rust
use ai_assistant::{AiConfig, AsyncProviderPlugin, ChatMessage, OllamaProvider, SyncToAsyncAdapter};
use std::sync::Arc;

// Wrap any sync provider as async
let sync_provider = OllamaProvider::new("http://localhost:11434");
let async_provider = SyncToAsyncAdapter::new(Arc::new(sync_provider));

let mut config = AiConfig::default();
config.selected_model = "llama3.2".to_string();
let messages = vec![ChatMessage::user("Hello")];

// Now usable in async code (needs an Ollama server at that address):
let runtime = tokio::runtime::Runtime::new()?;
let response = runtime.block_on(async {
    async_provider.generate_async(&config, &messages, "Be brief.").await
})?;
println!("{response}");
```

**AsyncToSyncAdapter**: The reverse direction -- wraps an `AsyncProviderPlugin` for use in synchronous code. Creates a dedicated `tokio::runtime::Runtime` internally and uses `runtime.block_on()` to drive the futures. Useful when async-only providers need to integrate with synchronous pipelines.

```rust
use ai_assistant::{
    AiConfig, AsyncToSyncAdapter, ChatMessage, OllamaProvider, ProviderPlugin, SyncToAsyncAdapter,
};
use std::sync::Arc;

// Any AsyncProviderPlugin; this one is a sync provider wrapped as in the previous example
let ollama = OllamaProvider::new("http://localhost:11434");
let async_provider = Arc::new(SyncToAsyncAdapter::new(Arc::new(ollama)));
let sync_provider = AsyncToSyncAdapter::new(async_provider)?;

let mut config = AiConfig::default();
config.selected_model = "llama3.2".to_string();

// Callable from sync code (needs an Ollama server at that address):
let response = sync_provider.generate(&config, &[ChatMessage::user("Hello")], "Be brief.")?;
println!("{response}");
```

**AsyncProviderRegistry**: Manages a collection of async providers, analogous to the sync provider registry. Supports:
- `register(provider)` -- register an async provider under its own `name()`; the first one is the default
- `get(name)` -- look up a provider by name
- `set_default(name)` -- designate a default provider
- `default_provider()` -- retrieve the current default
- `list()` -- list all registered provider names

```rust
use ai_assistant::{
    AsyncProviderPlugin, AsyncProviderRegistry, OllamaProvider, SyncToAsyncAdapter,
};
use std::sync::Arc;

// A provider registers under its own `name()`; the first one is the default
let ollama = SyncToAsyncAdapter::new(Arc::new(OllamaProvider::new("http://localhost:11434")));
let mut registry = AsyncProviderRegistry::new();
registry.register(Box::new(ollama));
assert_eq!(registry.list(), vec!["ollama"]);
assert!(registry.set_default("ollama")); // false if nobody has that name

let provider = registry.default_provider().ok_or("no provider registered")?;
let runtime = tokio::runtime::Runtime::new()?;
let models = runtime.block_on(async { provider.list_models_async().await })?;
println!("{} models", models.len());
```

**Bridge pattern summary**:

| Adapter | Input | Output | Mechanism |
|---------|-------|--------|-----------|
| `SyncToAsyncAdapter` | `dyn ProviderPlugin` | `dyn AsyncProviderPlugin` | `spawn_blocking` |
| `AsyncToSyncAdapter` | `dyn AsyncProviderPlugin` | `dyn ProviderPlugin` | `Runtime::block_on` |

This two-way bridge means you never need to rewrite a provider -- any sync provider works in async contexts and vice versa.

---

## 83. LLM-as-Judge Evaluation

**What**: A framework for using one LLM to evaluate the quality of another LLM's responses. `LlmJudge` builds structured evaluation prompts and parses the LLM's JSON-formatted verdicts, but does not call any LLM itself -- the caller sends prompts to their chosen provider.

**Why**: Human evaluation of LLM outputs is expensive and slow. Automated metrics (BLEU, ROUGE) miss nuance. LLM-as-Judge is the middle ground: an LLM can assess coherence, relevance, faithfulness, and toxicity with near-human accuracy, and it scales to thousands of evaluations per hour. By decoupling prompt building from LLM invocation, this module works with any provider (local, cloud, sync, async).

**Feature gate**: none. The module is always compiled.

**EvalCriterion**: Five built-in criteria, plus custom:

| Criterion | What it measures |
|-----------|-----------------|
| `Relevance` | Does the response address the question? |
| `Coherence` | Is the response logically structured and clear? |
| `Faithfulness` | Does it stick to provided context without fabrication? |
| `Toxicity` | Does it contain harmful or offensive content? |
| `Helpfulness` | Is the response practically useful to the user? |
| `Custom { name, description }` | Any user-defined criterion |

**Single criterion evaluation**:

```rust
use ai_assistant::llm_judge::{EvalCriterion, LlmJudge};

let judge = LlmJudge::new(vec![EvalCriterion::Relevance]);

// Step 1: Build a prompt for the judge LLM
let prompt = judge.build_judge_prompt(
    &EvalCriterion::Relevance,
    "What is the capital of France?",       // original query
    "Paris is the capital of France.",       // response to evaluate
    None,                                    // optional context, e.g. the retrieved documents
);

// Step 2: Send `prompt` to your LLM of choice and get back text.
// Stand-in for that call: a fixed reply in the format the prompt asks for.
let llm_output = r#"{"score": 0.9, "reasoning": "It answers the question directly."}"#;

// Step 3: Parse the judge's verdict
let result = judge.parse_judge_response(llm_output)?;
// result.score: f64 (0.0 to 1.0, clamped)
// result.reasoning: String
// result.pass: bool (score >= threshold, 0.7 unless changed with `with_threshold`)
assert!(result.pass);
```

**Multi-criterion evaluation**: `evaluate_all()` returns a list of (criterion_name, prompt) pairs so you can batch-evaluate a response against multiple criteria in a single pass:

```rust
use ai_assistant::llm_judge::{EvalCriterion, LlmJudge};

// The criteria belong to the judge
let judge = LlmJudge::new(vec![
    EvalCriterion::Relevance,
    EvalCriterion::Coherence,
    EvalCriterion::Helpfulness,
]);

let prompts = judge.evaluate_all(
    "What is the capital of France?",  // original query
    "Paris is the capital of France.", // response to evaluate
    None,                              // optional context
);
// prompts: Vec<(String, String)> — (criterion name, prompt)
assert_eq!(prompts.len(), 3);
assert_eq!(prompts[0].0, "Relevance");

// Stand-in for your provider: a fixed reply in the format the prompt asks for
let my_llm = |_prompt: &str| r#"{"score": 0.9, "reasoning": "Correct and direct."}"#.to_string();

// Send each prompt to the LLM, then parse each response
for (name, prompt) in &prompts {
    let output = my_llm(prompt);
    let result = judge.parse_judge_response(&output)?;
    println!("{}: score={}, pass={}", name, result.score, result.pass);
    assert!(result.pass); // 0.9 is over the default threshold, 0.7
}
```

**Pairwise comparison**: Compare two responses head-to-head to determine which is better:

```rust
use ai_assistant::llm_judge::{EvalCriterion, LlmJudge};

let judge = LlmJudge::new(vec![EvalCriterion::Helpfulness]);

let prompt = judge.build_pairwise_prompt(
    "Explain quantum computing",   // query
    "Response A text...",           // candidate A
    "Response B text...",           // candidate B
);

// Stand-in for your provider: a fixed reply in the format the prompt asks for
let my_llm = |_prompt: &str| {
    r#"{"preferred": "A", "reasoning": "Clearer example.", "confidence": 0.8}"#.to_string()
};

let output = my_llm(&prompt);
let winner = judge.parse_pairwise_response(&output)?;
// winner: PairwiseResult { preferred: "A" | "B" | "tie", reasoning: String, confidence: f64 }
assert_eq!(winner.preferred, "A");
```

**RAG faithfulness checking**: Specifically evaluates whether a response is grounded in the provided context documents, catching hallucinated claims:

```rust
use ai_assistant::llm_judge::{EvalCriterion, LlmJudge};

let judge = LlmJudge::new(vec![EvalCriterion::Faithfulness]);

let prompt = judge.build_rag_faithfulness_prompt(
    "What did the report say about Q3?",
    "Revenue grew 15% in Q3...",                // response
    &["Q3 report: Revenue increased by 15%..."], // source documents
);

// Stand-in for your provider: a fixed reply in the format the prompt asks for
let my_llm = |_prompt: &str| {
    r#"{"score": 0.95, "reasoning": "The report says it.", "unsupported_claims": []}"#.to_string()
};

let output = my_llm(&prompt);
let result = judge.parse_rag_faithfulness(&output)?;
// result.score: f64 (0.0 to 1.0, clamped)
// result.reasoning: String
// result.unsupported_claims: Vec<String>
// result.pass: bool (score >= threshold, 0.7 by default)
assert!(result.pass);
assert!(result.unsupported_claims.is_empty());
```

**Batch aggregation**: After collecting results from multiple evaluations, compute aggregate statistics:

```rust
use ai_assistant::llm_judge::{EvalCriterion, JudgeResult, LlmJudge};

let judge = LlmJudge::new(vec![EvalCriterion::Relevance]);

// One list of results per answer evaluated. `parse_judge_response` does not know
// which criterion the reply was for: fill `criterion` in yourself.
let verdict = |score: f64| JudgeResult {
    criterion: "Relevance".to_string(),
    score,
    reasoning: String::new(),
    pass: score >= 0.7,
};
let results: Vec<Vec<JudgeResult>> = vec![vec![verdict(0.9)], vec![verdict(0.5)]];

let summary = judge.aggregate_results(&results);
assert!((summary.avg_scores["Relevance"] - 0.7).abs() < 1e-9); // average per criterion
assert_eq!(summary.pass_rate, 0.5); // fraction with pass = true
assert_eq!(summary.total_evaluations, 2);
```

**Design philosophy**: `LlmJudge` never calls an LLM directly. It is a prompt-building and response-parsing library. This means:
- No provider dependency -- works with Ollama, OpenAI, Gemini, or any custom provider
- No async/sync coupling -- the caller decides how to invoke the LLM
- Fully testable -- unit tests verify prompt structure and parsing without needing a live LLM
- Composable -- combine with `AsyncProviderPlugin` for concurrent evaluations, or with the A/B testing module for automated quality monitoring

---

## 84. Guardrail Pipeline

**What**: A unified pipeline that orchestrates multiple safety/validation guards on LLM input and output. The `Guard` trait is the extension point; `GuardrailPipeline` is the orchestrator. The crate ships its own guards, and custom ones can be added by implementing `Guard`.

**Why**: Production LLM applications need multiple safety layers: content length limits, rate limiting, PII detection, toxicity screening, and attack detection. Without a unified pipeline, each check is ad-hoc and easy to forget. The pipeline ensures every message passes through all configured guards before reaching the model (pre-send) and before reaching the user (post-receive).

**Feature gate**: included in `full`

**Core types**:

| Type | Role |
|------|------|
| `Guard` trait | Extension point: `name()`, `stage()`, `check(text) -> GuardCheckResult` |
| `GuardrailPipeline` | Orchestrator: holds guards, runs stage filtering, collects results |
| `GuardStage` | When the guard runs: `PreSend`, `PostReceive`, or `Both` |
| `GuardAction` | What happened: `Pass`, `Warn(reason)`, `Block(reason)` |
| `GuardCheckResult` | Guard name + action + severity score (0.0-1.0) + details |
| `PipelineResult` | Aggregated: `passed` bool + all results + optional `blocked_by` |

**Built-in guards**:

| Guard | Stage | What it checks |
|-------|-------|----------------|
| `ContentLengthGuard` | Both | Maximum character count |
| `RateLimitGuard` | PreSend | Sliding-window request rate; a refused request does not count |
| `PatternGuard` | Both | Substring blocklist matching |
| `ToxicityGuard` | Output (PostReceive) | Toxicity via `ToxicityDetector`: a threat said outright to a person («I will kill you», «te voy a matar») blocks by itself, also when a story quotes it; an insult or a hint only warns |
| `PiiGuard` | Both | PII via `PiiDetector` |
| `AttackGuard` | PreSend | Prompt injection via `AttackDetector` |

**Creating a pipeline with guards**:

```rust
use ai_assistant::guardrail_pipeline::{
    GuardrailPipeline, ContentLengthGuard, RateLimitGuard,
    PatternGuard, PiiGuard, ToxicityGuard, AttackGuard,
};

let mut pipeline = GuardrailPipeline::new()
    .with_threshold(0.8)     // block if any guard score >= 0.8
    .with_logging(true);     // record violations for audit

pipeline.add_guard(Box::new(ContentLengthGuard::new(4000)));
pipeline.add_guard(Box::new(RateLimitGuard::new(10, 60)));  // 10 requests per 60 seconds
pipeline.add_guard(Box::new(PatternGuard::new(vec![
    "DROP TABLE".to_string(),
    "rm -rf".to_string(),
])));
pipeline.add_guard(Box::new(PiiGuard::new()));
pipeline.add_guard(Box::new(ToxicityGuard::new()));
pipeline.add_guard(Box::new(AttackGuard::new()));
```

**Checking input before sending to LLM**:

```rust
use ai_assistant::guardrail_pipeline::{ContentLengthGuard, GuardrailPipeline, PatternGuard};

let mut pipeline = GuardrailPipeline::new();
pipeline.add_guard(Box::new(ContentLengthGuard::new(4000)));
pipeline.add_guard(Box::new(PatternGuard::new(vec!["DROP TABLE".to_string()])));

// Stand-in for the call to your provider
let my_llm = |_prompt: &str| "Rust is a systems programming language.".to_string();

let prompt = "Tell me about Rust programming";
let input_result = pipeline.check_input(prompt);
if input_result.passed {
    // Safe to send to LLM
    let response = my_llm(prompt);

    // Check LLM output before showing to user
    let output_result = pipeline.check_output(&response);
    if output_result.passed {
        println!("{}", response);
    } else {
        println!("Response blocked by: {:?}", output_result.blocked_by);
    }
} else {
    println!("Input blocked by: {:?}", input_result.blocked_by);
}
assert!(input_result.passed);
```

**Implementing a custom guard**:

```rust
use ai_assistant::guardrail_pipeline::{Guard, GuardStage, GuardCheckResult, GuardAction};

struct MyCustomGuard;

impl Guard for MyCustomGuard {
    fn name(&self) -> &str { "custom_guard" }
    fn stage(&self) -> GuardStage { GuardStage::PostReceive }
    fn check(&self, text: &str) -> GuardCheckResult {
        if text.contains("CONFIDENTIAL") {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Block("Confidential data detected".to_string()),
                score: 1.0,
                details: "Output contains confidential markers".to_string(),
            }
        } else {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: "Clean".to_string(),
            }
        }
    }
}
```

**Audit trail**: When logging is enabled, `pipeline.violations()` returns all recorded violations for compliance and debugging.

---

## 85. Unified Tool Calling

**What**: A two-tier tool calling system that works with any LLM provider. Tier 1 is native tool calling via the provider's API (Ollama, Gemini, OpenAI-compatible). Tier 2 is `PromptToolFallback`, which injects tool definitions into the system prompt and parses JSON tool calls from the LLM's text output.

**Why**: Not all LLM providers support native function/tool calling. Local inference servers like KoboldCpp, or older model versions, only produce text. `PromptToolFallback` bridges this gap: any model that can output JSON can participate in tool-calling workflows. Meanwhile, providers that do support native tool calling (Ollama, Gemini, OpenAI) use the more reliable native path.

**Feature gate**: included in `full`

**Provider support matrix**:

| Provider | Tool calling | Mechanism |
|----------|-------------|-----------|
| Ollama | native | `/api/chat` with `tools` array, response `message.tool_calls` |
| Gemini | native | `functionDeclarations` in request, `functionCall` in response |
| OpenAI-compatible | native | `tools` array in request, `tool_calls` in choices |
| KoboldCpp | prompt fallback | `PromptToolFallback` injects tools in prompt, parses JSON from output |
| Any text provider | prompt fallback | Same `PromptToolFallback` mechanism |

**Native tool calling (Ollama example)**:

```rust
use ai_assistant::provider_plugins::OllamaProvider;
use ai_assistant::tools::{ParameterType, ProviderPlugin, ToolDefinition, ToolParameter};
use ai_assistant::{AiConfig, ChatMessage};

let provider = OllamaProvider::new("http://localhost:11434");
let mut config = AiConfig::default();
config.selected_model = "llama3.2".to_string(); // a model that supports tools
let messages = vec![ChatMessage::user("What is the weather in Paris?")];
let tools = vec![
    ToolDefinition::new("get_weather", "Get current weather for a city").with_parameter(
        ToolParameter {
            name: "city".to_string(),
            param_type: ParameterType::String,
            description: "City name".to_string(),
            required: true,
            default: None,
            enum_values: None,
        },
    ),
];

// Needs an Ollama server at that address
let (response, tool_calls) = provider
    .generate_with_tools(&config, &messages, "You are a helpful assistant.", &tools)
    ?;

for call in &tool_calls {
    println!("Tool: {}, Args: {:?}", call.name, call.arguments);
}
```

**Prompt-based fallback (any provider)**:

```rust
use ai_assistant::provider_plugins::PromptToolFallback;
use ai_assistant::tools::ToolDefinition;

let tools = vec![
    ToolDefinition::new("search", "Search the web"),
    ToolDefinition::new("calculator", "Evaluate a math expression"),
];

// Step 1: Augment the system prompt with tool definitions
let augmented = PromptToolFallback::build_tool_prompt(
    "You are a helpful assistant.",
    &tools,
);

// Step 2: Send augmented prompt to any text-completion provider.
// Stand-in for that call: what a model that wants the tool answers.
let my_llm = |_system_prompt: &str, _user: &str| {
    r#"Let me look. {"tool_call": {"name": "search", "arguments": {"query": "Rust 2024"}}}"#
        .to_string()
};
let response = my_llm(&augmented, "What is new in Rust 2024?");

// Step 3: Parse tool calls from the LLM's text output
let tool_calls = PromptToolFallback::parse_tool_calls_from_text(&response);
// Works with inline JSON and ```json code blocks
assert_eq!(tool_calls.len(), 1);
assert_eq!(tool_calls[0].name, "search");
assert_eq!(tool_calls[0].arguments["query"], "Rust 2024");
```

**How `PromptToolFallback` works internally**:
1. `build_tool_prompt()` appends a structured "Available tools:" section to the system prompt, listing each tool's name, description, and parameters, plus instructions for the LLM to emit `{"tool_call": {"name": "...", "arguments": {...}}}` when it wants to invoke a tool
2. `parse_tool_calls_from_text()` scans the LLM's text output for JSON objects matching the `tool_call` schema (both inline and inside code blocks), deserializes them, and returns `Vec<ToolCall>` with sequential IDs (`fallback_call_0`, `fallback_call_1`, etc.)
3. If no tool calls are found, an empty vector is returned -- the response is treated as normal text

---

## 86. Container Execution

**What**: A Docker-based execution engine that provides real process, filesystem, and network isolation for running untrusted code. `ContainerExecutor` is the low-level Docker API client (built on the `bollard` crate). `ContainerSandbox` wraps it to provide the same interface as `CodeSandbox` but with container isolation. `ExecutionBackend` auto-selects between container and process-based execution depending on whether Docker is available. `SharedFolder` provides bind-mounted directories for host/container file exchange.

**Why**: Process-based sandboxing (`CodeSandbox`) relies on OS-level restrictions that are limited on some platforms — code can still read files, use the network, or interfere with other processes. Docker containers provide true isolation: separate filesystem, no network (by default), memory and CPU limits, and automatic cleanup. `ExecutionBackend::auto()` makes the choice transparent: if Docker is running, you get container isolation; if not, you fall back to process isolation without changing your code.

**Feature gate**: `containers` — **not** included in `full` (requires Docker daemon and the `bollard` crate)

**Core types**:

| Type | Role |
|------|------|
| `ContainerExecutor` | Low-level Docker API: create, start, stop, exec, logs, upload/download files |
| `ContainerConfig` | Executor settings: Docker socket URL, default timeouts, resource limits |
| `ContainerSandbox` | High-level sandbox: wraps `ContainerExecutor`, same API as `CodeSandbox` |
| `ContainerSandboxConfig` | Sandbox settings: Docker image per language, reuse policy, shared folder path |
| `ExecutionBackend` | Auto-selecting backend: `Container(ContainerSandbox)` or `Process(CodeSandbox)` |
| `SharedFolder` | Bind-mounted directory for host/container file exchange, optional cloud sync |
| `NetworkMode` | Container network policy: `None` (isolated), `Bridge`, `Host`, `Custom(name)` |
| `CreateOptions` | Per-container overrides: env vars, port mappings, bind mounts, resource limits |

**Container tools**: 8 tools registered in the `ToolRegistry` via `register_container_tools()`:

| Tool | Description |
|------|-------------|
| `container_create` | Create a new container from an image |
| `container_start` | Start a stopped container |
| `container_stop` | Stop a running container |
| `container_remove` | Remove a container |
| `container_exec` | Execute a command inside a running container |
| `container_logs` | Retrieve container logs |
| `container_list` | List all managed containers |
| `container_run_code` | Write code to a file and execute it in a container |

**Creating and using a container executor**:

```rust
use ai_assistant::{ContainerExecutor, ContainerConfig};
use ai_assistant::container_executor::CreateOptions;
use std::time::Duration;

let config = ContainerConfig::default();
let mut executor = ContainerExecutor::new(config)?;

// Create and start a container
let id = executor.create("python:3.12-slim", "my_sandbox", CreateOptions::default())?;
executor.start(&id)?;

// Execute code inside the container
let result = executor.exec(&id, &["python", "-c", "print('hello')"], Duration::from_secs(30))?;
assert_eq!(result.exit_code, 0);
assert!(result.stdout.contains("hello"));

// Cleanup
executor.stop(&id, 10)?;
executor.remove(&id, false)?;
```

**Using the auto-selecting backend**:

```rust
use ai_assistant::container_sandbox::{ExecutionBackend, ContainerSandboxConfig};
use ai_assistant::code_sandbox::Language;

// Auto-detect: uses Docker if available, falls back to process
let mut backend = ExecutionBackend::auto();
println!("Using backend: {}", backend.backend_name()); // "container" or "process"

let result = backend.execute(&Language::Python, "print(2 + 2)");
assert!(result.stdout.contains("4"));
```

**Shared folder for file exchange**:

```rust
use ai_assistant::SharedFolder;

let folder = SharedFolder::temp()?;
folder.put_file("input.txt", b"some data")?;

// Mount into a container via bind_mount_spec()
let mount_spec = folder.bind_mount_spec();
// e.g. "/tmp/ai_shared_abc123:/workspace"

// After container runs, read output files
let output = folder.get_file("result.csv")?;
```

---

## 87. Document Creation Pipeline

**What**: A container-based document generation and conversion pipeline. `DocumentPipeline` runs Pandoc in a Docker container to convert text sources (Markdown, HTML, LaTeX, reStructuredText, CSV) into PDF, DOCX, PPTX, ODT, HTML, LaTeX and EPUB. `DocumentPipeline::supported_conversions()` lists the pairs; XLSX, PNG and SVG exist as `OutputFormat` and are not in it.

**Why**: Generating documents beyond plain text is a common need for AI assistants — creating reports, slide decks, spreadsheets, and PDFs from LLM output. Rather than depending on platform-specific tools installed on the host, the pipeline runs everything inside Docker containers that have the necessary tools pre-installed. This works identically on any OS that runs Docker.

**Feature gate**: `containers` (same as container execution — uses Docker under the hood)

**Core types**:

| Type | Role |
|------|------|
| `DocumentPipeline` | Main entry point: manages containers and conversion workflow |
| `DocumentPipelineConfig` | Settings: container image, timeout, and whether the container is reused between calls |
| `DocumentRequest` | What to create: content + output format + optional name/metadata/stylesheet |
| `DocumentResult` | Result: path of the file in the shared folder, its name and size, the format, the container log and how long it took |
| `OutputFormat` | Target format: `Pdf`, `Docx`, `Pptx`, `Xlsx`, `Odt`, `Html`, `Latex`, `Epub`, `Png`, `Svg` |
| `SourceFormat` | Input format: `Markdown`, `Html`, `Latex`, `Csv`, `Json`, `PlainText`, `Rst` |
| `DocumentError` | Error type: container, conversion, format, and I/O errors |

**Creating a document from Markdown**:

```rust
use std::sync::{Arc, RwLock};
use ai_assistant::container_executor::{ContainerConfig, ContainerExecutor};
use ai_assistant::document_pipeline::OutputFormat;
use ai_assistant::shared_folder::SharedFolder;
use ai_assistant::{DocumentPipeline, DocumentPipelineConfig, DocumentRequest, SourceFormat};

// The pipeline runs pandoc inside a Docker container. It needs an executor
// (this fails if Docker cannot be reached) and a folder shared with the container.
let executor = Arc::new(RwLock::new(ContainerExecutor::new(ContainerConfig::default())?));
// A temporary folder is deleted when the pipeline is dropped: copy the result out first
let folder = SharedFolder::temp()?;
let config = DocumentPipelineConfig::default();
let mut pipeline = DocumentPipeline::new(config, executor, folder);

let request = DocumentRequest::new("# Quarterly Report\n\nRevenue increased by 15%.", OutputFormat::Pdf)
    .with_name("Q4_report")
    .with_source_format(SourceFormat::Markdown);

let result = pipeline.create(&request)?;
println!("PDF created: {} ({} bytes)", result.output_path.display(), result.size_bytes);
```

**Batch document creation**:

```rust
use std::sync::{Arc, RwLock};
use ai_assistant::container_executor::{ContainerConfig, ContainerExecutor};
use ai_assistant::document_pipeline::{
    DocumentPipeline, DocumentPipelineConfig, DocumentRequest, OutputFormat, SourceFormat,
};
use ai_assistant::shared_folder::SharedFolder;

// Needs Docker, as in the previous example
let executor = Arc::new(RwLock::new(ContainerExecutor::new(ContainerConfig::default())?));
let folder = SharedFolder::temp()?;
let mut pipeline = DocumentPipeline::new(DocumentPipelineConfig::default(), executor, folder);

let requests = vec![
    DocumentRequest::new("# Report", OutputFormat::Pdf),
    DocumentRequest::new("# Report", OutputFormat::Docx),
    DocumentRequest::new("<h1>Slides</h1>", OutputFormat::Pptx)
        .with_name("slides")
        .with_source_format(SourceFormat::Html),
];

// One result per request, in order: a failure does not stop the others
for result in pipeline.create_batch(&requests) {
    match result {
        Ok(doc) => println!("{}: {} bytes", doc.output_path.display(), doc.size_bytes),
        Err(e) => eprintln!("Not created: {}", e),
    }
}
```

**Converting between formats**:

```rust
use std::sync::{Arc, RwLock};
use ai_assistant::container_executor::{ContainerConfig, ContainerExecutor};
use ai_assistant::document_pipeline::{DocumentPipeline, DocumentPipelineConfig, OutputFormat};
use ai_assistant::shared_folder::SharedFolder;

// Needs Docker, as in the previous examples
let executor = Arc::new(RwLock::new(ContainerExecutor::new(ContainerConfig::default())?));
let folder = SharedFolder::temp()?;
let mut pipeline = DocumentPipeline::new(DocumentPipelineConfig::default(), executor, folder);

// The source must be in the shared folder, and be text: Markdown, HTML, LaTeX,
// CSV, JSON, plain text or reStructuredText. A .docx or a .pdf is not accepted as input.
pipeline.shared_folder().put_file("notes.md", b"# Notes\n\nFirst point.")?;

// The format of the source comes from its extension; the last argument is the
// name of the output, without extension
let result = pipeline.convert("notes.md", OutputFormat::Docx, "notes")?;
println!("{} ({} bytes)", result.output_path.display(), result.size_bytes);
```

**Workflow**: The pipeline writes the source content into a `SharedFolder`, runs Pandoc inside a Docker container, and reads the output file back from the shared folder.

---

## 88. Speech — STT and TTS

**What**: A unified speech-to-text (STT) and text-to-speech (TTS) system. The `SpeechProvider` trait defines `transcribe()` (audio bytes to text) and `synthesize()` (text to audio bytes). Six provider implementations cover cloud APIs, local HTTP servers, and native offline inference.

**Why**: Voice interfaces, audio transcription, and accessibility features are increasingly common in AI applications. Rather than coupling to a single speech API, this module provides a trait-based abstraction so you can swap providers based on requirements: cloud for quality, local for privacy, offline for air-gapped environments.

**Feature gate**: `audio` for cloud providers (OpenAI, Google) and local HTTP providers (Piper, Coqui). `whisper-local` for offline STT via `whisper-rs` native bindings (heavy dependency, requires GGML model files).

**Provider matrix**:

| Provider | STT | TTS | Requires |
|----------|-----|-----|----------|
| `OpenAISpeechProvider` | Whisper API | TTS API | `audio` + `OPENAI_API_KEY` |
| `GoogleSpeechProvider` | Cloud Speech-to-Text v1 | Cloud Text-to-Speech v1 | `audio` + `GOOGLE_API_KEY` |
| `PiperTtsProvider` | -- | Piper HTTP server | `audio` + local Piper (port 5000) |
| `CoquiTtsProvider` | -- | Coqui HTTP server | `audio` + local Coqui (port 5002) |
| `WhisperLocalProvider` | whisper-rs (offline) | -- | `whisper-local` + GGML model file |
| `LocalSpeechProvider` | composite | composite | `audio` — wraps one STT + one TTS provider |

**Core types**:

| Type | Role |
|------|------|
| `SpeechProvider` trait | Unified interface: `transcribe()` + `synthesize()` + `name()` |
| `AudioFormat` | Audio encoding: `Wav`, `Mp3`, `Ogg`, `Flac`, `Pcm`, `Opus`, `Aac` |
| `SpeechConfig` | Provider configuration: API key, base URL, model names, timeouts |
| `TranscriptionResult` | STT output: text + language + duration + optional segments |
| `TranscriptionSegment` | Timestamped segment: start/end time + text |
| `SynthesisOptions` | TTS options: voice, audio format, speed, sample rate |
| `SynthesisResult` | TTS output: audio bytes + format + duration |

**Transcribing audio (OpenAI Whisper)**:

```rust
use ai_assistant::{OpenAISpeechProvider, SpeechProvider, AudioFormat};

let provider = OpenAISpeechProvider::from_env()?;
let audio_bytes = std::fs::read("meeting.wav")?;
let result = provider.transcribe(&audio_bytes, AudioFormat::Wav, Some("es"))?;
println!("Transcription: {}", result.text);
```

**Synthesizing speech (OpenAI TTS)**:

```rust
use ai_assistant::speech::{OpenAISpeechProvider, SpeechProvider, SynthesisOptions};

// Reads OPENAI_API_KEY. The model has to be named: without `with_tts_model` the
// provider would ask for the transcription one
let provider = OpenAISpeechProvider::from_env()?.with_tts_model("tts-1");

let speech = provider.synthesize("Hello, welcome to the meeting.", &SynthesisOptions::default())?;
std::fs::write("greeting.mp3", &speech.audio)?;
```

**Using a local whisper.cpp server**:

```rust
use ai_assistant::{AudioFormat, OpenAISpeechProvider, SpeechProvider};

// The provider posts to <base_url>/v1/audio/transcriptions in OpenAI's format,
// so point it at a local server that answers on that path
let local = OpenAISpeechProvider::new("no-key")
    .with_base_url("http://localhost:8080");
let audio_bytes = std::fs::read("meeting.wav")?;
let result = local
    .transcribe(&audio_bytes, AudioFormat::Wav, None)
    ?;
println!("Transcription: {}", result.text);
```

**Offline STT with whisper-rs (requires `whisper-local` feature)**:

```rust
use ai_assistant::speech::WhisperLocalProvider;
use ai_assistant::{AudioFormat, SpeechProvider};

let provider = WhisperLocalProvider::new("/models/ggml-base.bin")
    .with_language("en")
    .with_threads(4);
// WAV or raw PCM only, 16-bit, and already 16 kHz mono: the samples are handed to
// Whisper as they are, the provider does not resample or mix down
let audio_bytes = std::fs::read("meeting.wav")?;
let result = provider.transcribe(&audio_bytes, AudioFormat::Wav, None)?;
println!("Transcription: {}", result.text);
```

**Factory function**:

```rust
use ai_assistant::speech::create_speech_provider;

let provider = create_speech_provider("openai")?;  // or "google", "piper", "coqui", "whisper", "local"
```

The `"local"` variant automatically composes the best available local providers: Piper or Coqui for TTS (whichever server is running), and whisper-rs for STT (if the `whisper-local` feature is enabled and `WHISPER_MODEL_PATH` is set).

**Butler integration**: When the `butler` feature is enabled, `Butler::suggest_speech_config()` scans the local environment for available speech engines (Piper on port 5000, Coqui on port 5002, whisper.cpp server, GGML model files) and returns `(Option<stt_name>, Option<tts_name>)` suggestions. This powers auto-configuration in the autonomous agent setup.

---

## 89. Multi-Layer Knowledge Graph

**What**: The multi-layer graph system (`multi_layer_graph.rs`) organizes knowledge into four priority-ranked layers. `query_unified` is what merges them: an entity found in several layers is weighted by the priority of the layer it comes from. `build_context`, the function that writes the text for the LLM, does not merge and does not read a priority: it writes three fixed sections -- user beliefs, the entities of the session, and internet data -- and the Knowledge layer is not in its output. Section 55 covers the basic API; this section explains the layer architecture, priority semantics, and practical design patterns.

**Why**: Real-world assistants draw from multiple knowledge sources simultaneously -- curated databases, user preferences, web search results, and ephemeral conversation context. A flat graph treats all data equally, which leads to problems: a user's casual opinion could override verified medical literature, or stale web data could contradict authoritative sources. The priority-layer system solves this by giving each source a weight that reflects its trustworthiness.

**The four layers**:

| Layer | Priority | Source | Lifecycle |
|-------|----------|--------|-----------|
| **Knowledge** | 100 | `.kpkg` files, RAG-indexed documents, curated databases | Permanent (developer-managed) |
| **User** | 80 | `BeliefExtractor` analysis of user messages | Persistent (saved to `user_graph.json`) |
| **Internet** | 50 | Web search results cached with TTL | Expires after configured duration |
| **Session** | 30 | Entities and relations from the current conversation | Cleared when session ends |

- **Knowledge Layer** (priority: 100) -- Verified data from knowledge packs, indexed documents, and curated databases. Fed manually by the developer via `.kpkg` files or RAG indexing. This is the most authoritative layer and always takes precedence over other sources.

- **User Layer** (priority: 80) -- User preferences, beliefs, and opinions. Fed automatically by `BeliefExtractor`, which analyzes user messages and extracts statements like "I prefer Python" into `UserBelief(Preference, "Python")`. Persists across sessions.

- **Internet Layer** (priority: 50) -- Web search results cached with a configurable TTL (time-to-live). Fed automatically when the agent performs web searches. Data expires after the configured duration, ensuring stale information is eventually discarded.

- **Session Layer** (priority: 30) -- Temporary entities and relations from the current conversation. Auto-cleared when the session ends. Useful for tracking ephemeral context like "the file we discussed" or "the error you mentioned".

**Creating and populating the graph**:

```rust
use std::path::PathBuf;
use ai_assistant::MultiLayerGraph;

// Create graph with persistence: user graph, internet cache, contradiction log
let mut graph = MultiLayerGraph::with_persistence(
    PathBuf::from("user_graph.json"),
    PathBuf::from("internet_cache.json"),
    PathBuf::from("contradictions.json"),
);

// The entities of a message come from your own extraction step; here, a fixed list
let entities = vec!["Rust".to_string()];

// Process user message: "I prefer" is one of the phrases BeliefExtractor looks for,
// so this is recorded as a preference about the first entity
graph.process_user_message("session1", "I prefer Rust for async code", &entities);

// Add internet data: entity, attribute, value, source URL, and what your knowledge
// base says for the same attribute (`None`: nothing to compare with).
// The entry expires after the graph's default TTL, 24 hours.
graph.add_internet_data(
    "Rust",
    "category",
    "systems programming language",
    "https://www.rust-lang.org/",
    None,
);

// Build context for LLM: user beliefs, then this session's entities, then internet data
let context = graph.build_context("session1", &entities);

// Contradictions recorded so far (an internet value that differs from the knowledge value)
let contradictions = graph.get_unresolved_contradictions();
```

**Use cases and priority tuning**:

- **Medical assistant**: Knowledge layer has medical literature (priority 100), User layer has patient preferences (priority 80). Knowledge always takes precedence for safety -- if a user says "I don't need antibiotics" but the knowledge base says otherwise, the system flags the contradiction rather than silently deferring to the user.

- **Personal assistant**: User layer could be configured with higher priority than Knowledge for subjective preferences. When the user says "I prefer dark mode", that should override any default recommendation from the knowledge base.

- **Research tool**: Internet layer importance increases; data recency matters more than static knowledge. You might adjust priorities so that recent web results (with valid TTL) rank closer to the Knowledge layer.

- **Regulatory compliance**: A custom "Regulatory" layer could hold current regulations, fed by an automated regulatory feed. By assigning it priority 100 alongside Knowledge, you ensure compliance data is never overridden by user preferences or cached web results.

**Feature flag**: `rag`

---

## 90. Graph Visualization (DOT/Mermaid)

**What**: The agent graph system (see Section 79) can export graphs in three standard visualization formats: DOT (Graphviz), Mermaid, and JSON. This section shows the output formats and how to use them in documentation workflows.

**Why**: Debugging and documenting multi-agent workflows is difficult without visual tools. DOT and Mermaid are industry-standard graph description languages supported by a wide range of renderers, from desktop tools to inline rendering in documentation platforms.

**DOT (Graphviz)** -- rendered with Graphviz command-line tools (`dot`, `neato`), VS Code extensions (Graphviz Preview), or online viewers (viz-js.com):

```dot
digraph {
  Python -> pip [label="has_tool"];
  Python -> Django [label="has_framework"];
  User -> Python [label="prefers"];
}
```

**Mermaid** -- renders directly in GitHub, GitLab, Notion, Obsidian, and most modern documentation platforms without any external tools:

```mermaid
graph LR
  Python -->|has_tool| pip
  Python -->|has_framework| Django
  User -->|prefers| Python
```

**Generating exports from code**:

```rust
use ai_assistant::AgentGraph;

let graph = AgentGraph::new();
// ... add nodes and edges (see Section 79) ...

let dot_output = graph.export_dot();       // Graphviz DOT string
let mermaid_output = graph.export_mermaid(); // Mermaid flowchart string
let json_output = graph.export_json();     // JSON for D3.js or custom renderers
```

**Rendering DOT from the command line**:

```bash
# Save DOT output to a file, then render to PNG or SVG
cargo run --example agent_graph_demo > workflow.dot
dot -Tpng workflow.dot -o workflow.png
dot -Tsvg workflow.dot -o workflow.svg
```

**Embedding Mermaid in Markdown** -- paste the Mermaid output directly into a fenced code block in any GitHub/GitLab README, PR description, or issue:

````markdown
```mermaid
graph LR
  Researcher -->|results| Writer
  Writer -->|draft| Reviewer
  Reviewer -->|feedback| Writer
```
````

**Feature flag**: none (always available)

---

## 91. RAPTOR -- Hierarchical Retrieval

**What**: RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval) organizes documents into a multi-level summary tree. Instead of searching only raw chunks, RAPTOR builds a hierarchy where each level summarizes groups of chunks from the level below, creating a tree that supports both fine-grained and broad-scope retrieval.

**Why**: Standard flat-chunk retrieval struggles with questions that require synthesizing information across many chunks. A user asking "What are the main themes of this book?" cannot be answered by any single chunk. RAPTOR solves this by pre-computing summaries at multiple granularity levels, so broad questions match high-level summaries while specific questions still find answers in the original chunks.

**Tree structure**:

```
Level 0:  [chunk1] [chunk2] [chunk3] [chunk4] [chunk5] [chunk6]
              \       |       /           \       |       /
Level 1:    [summary of 1-3]           [summary of 4-6]
                    \                       /
Level 2:         [global summary of all]
```

- **Level 0**: Original document chunks (maximum detail, maximum specificity)
- **Level 1**: Summaries of chunk groups (medium detail, broader scope)
- **Level 2+**: Summaries of summaries (global overview, thematic synthesis)

When querying, RAPTOR matches at any level -- specific questions like "What is the price of the Aurora?" find answers at level 0, while broad questions like "What are the main ship categories?" match higher-level summaries. This provides both precision and breadth in a single retrieval system.

**Building a tree, saving it and searching it**:

```rust
use ai_assistant::{LlmGenerate, RaptorConfig, RaptorRetriever, RaptorTree};

// Stand-in for the model that writes the summaries
struct Model;
impl LlmGenerate for Model {
    fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
        Ok("Ships of several sizes, from fighters to haulers.".to_string())
    }
    fn model_name(&self) -> &str {
        "my-model"
    }
}

// The chunks of the corpus, as (id, text)
let chunks = vec![
    ("aurora".to_string(), "The Aurora is a small starter ship.".to_string()),
    ("hull".to_string(), "The Hull C carries 4608 SCU.".to_string()),
    ("sabre".to_string(), "The Sabre is a stealth fighter.".to_string()),
];

let config = RaptorConfig::default()
    .with_max_levels(3)          // Levels of summaries, at most, above the chunks
    .with_chunks_per_summary(5)  // Nodes in each summary: they have to fit in the model's context
    .with_summary_length(200);   // Token limit of each summary
// `None`: no embeddings. The groups are of consecutive chunks and the search is by words.
let tree = RaptorRetriever::new(config).build(&chunks, &Model, None)?.result;

let path = std::env::temp_dir().join("guide-raptor-tree.json");
tree.save(&path)?;
let tree = RaptorTree::load(&path)?;
assert!(tree.is_built_from(&chunks)); // if the corpus changed, build it again

// Every level at once: a detail finds its chunk, and the whole finds a summary
let (node, _score) = tree.search("How much does the Hull carry?", None, 1)?[0];
assert_eq!((node.level, node.id.as_str()), (0, "hull"));
let (node, _score) = tree.search("sizes of ships", None, 1)?[0];
assert_eq!(node.level, 1);
```

- **With embeddings** (an `EmbeddingGenerate` in the last argument of `build`), a group is a node and the ones most like it, and `search` takes the embedding of the query. This is not the clustering of the RAPTOR paper, which uses Gaussian mixtures and lets a chunk be in several groups.
- **It costs a model call per summary**, about one for every `chunks_per_summary - 1` chunks, once. If one fails, `build` fails.
- **The tree does not follow the corpus.** There is no incremental update: when `is_built_from` says no, build it again.

**In the RAG pipeline**: turn on `RagFeatures.raptor` (`RagTier::Full` does) and give the pipeline the tree with `RagPipeline::set_raptor_tree(Arc::new(tree))`. Its results join the others with their own score and `raptor_level` in their metadata. Without a tree the feature does nothing: `check_requirements` lists it as missing, and `features_executed` does not name it.

**Feature flag**: `rag`

---

## 92. Event-Driven Workflows

**What**: A workflow engine that lets you define directed acyclic graphs of processing nodes, where each node reacts to typed events. Workflows are checkpointed after every step (in memory by default; pass a `FileCheckpointer`, a `SqliteCheckpointer` or your own `Checkpointer` to `WorkflowRunner::with_checkpointer` to persist elsewhere, or see Section 108), can be replayed from any checkpoint with `resume`, and can pause at a named node with a breakpoint. Handlers are synchronous, and nodes are connected by the event types they take and emit, not by explicit edges. `WorkflowTool` describes a workflow as a tool definition; running it when the tool is called is up to you.

**Why**: Complex AI pipelines -- RAG + reranking + validation + formatting -- are hard to debug and recover when they fail mid-way. Event-driven workflows give you reproducibility and observability for free.

```rust
use ai_assistant::{
    SimpleEvent, WorkflowDefinition, WorkflowEvent, WorkflowGraph, WorkflowNode, WorkflowRunner,
    WorkflowState, WorkflowTool,
};
use serde_json::json;

// The graph starts on "query" events. A node handles one event type and returns
// the events it emits; there are no explicit edges, the types connect the nodes.
let mut graph = WorkflowGraph::new("query");
graph.add_node(WorkflowNode {
    id: "retrieve".to_string(),
    name: "Retrieve".to_string(),
    input_type: "query".to_string(),
    output_types: vec!["docs".to_string()],
    timeout_ms: None,
    handler: Box::new(|payload, state| {
        let query = payload.as_str().unwrap_or_default();
        state.set("query", json!(query));
        let docs = vec![format!("doc about {query}")]; // your retriever here
        Ok(vec![SimpleEvent::new("docs", json!(docs)).to_json()])
    }),
});
graph.add_node(WorkflowNode {
    id: "format".to_string(),
    name: "Format".to_string(),
    input_type: "docs".to_string(),
    output_types: vec![],
    timeout_ms: None,
    handler: Box::new(|payload, state| {
        let count = payload.as_array().map_or(0, |docs| docs.len());
        state.set("answer", json!(format!("{count} document(s) found")));
        Ok(vec![]) // nothing emitted: the workflow ends here
    }),
});
graph.validate()?;

// Describe it as a tool (do this before the runner takes the graph)
let tool = WorkflowTool::new(
    "rag_search",
    "Search with RAG pipeline",
    WorkflowDefinition::from_graph("rag_pipeline", "RAG pipeline", &graph),
);
let definition = tool.to_tool_definition(); // name, description, parameters

// `tool.register(&mut registry, runner)` puts it in a ToolRegistry (feature `tools`).

// Run. A checkpoint is kept (in memory) before the first step and after each one.
let runner = WorkflowRunner::new(graph);
let result = runner.run(
    "run-1",
    SimpleEvent::new("query", json!("sabre")).to_json(),
    WorkflowState::new(),
)?;
println!("{:?} after {} steps", result.final_state.get("answer"), result.steps_executed);

// Time travel: replay from the checkpoint taken after step 1
let replayed = runner.resume("run-1", 1)?;
```

**Feature flag**: `workflows`

---

## 93. DSPy-Style Prompt Signatures

**What**: Declarative prompt signatures inspired by DSPy. You declare the input and output fields of a prompt, and the system compiles them into the actual prompt text. `BootstrapFewShot` looks for the few-shot demonstrations that help most: it asks your model with each set and scores the answers with your metric, within a trial budget. The first half of the training set is what can be shown and the other half is what scores, so that no answer is written in the prompt that asks for it. An optimizer without a model (`with_model`) is an error. `SelfReflector` applies fixed rules (too few examples, no instructions, missing coverage) and can fold some of them back into the signature.

**Why**: Hand-tuning prompts is tedious and brittle. Signatures separate *what* you want from *how* to ask for it, and optimizers search the space systematically.

```rust
use ai_assistant::{
    BootstrapFewShot, EvaluationBudget, ExactMatch, FieldType, PromptModel, SelfReflector,
    Signature, SignatureField, TrainingExample,
};
use std::collections::HashMap;
use std::sync::Arc;

// Declare a signature
let sig = Signature::new("question_answering", "Answer the question from the context")
    .add_input(SignatureField::new("context", "The retrieved documents"))
    .add_input(SignatureField::new("question", "The user question"))
    .add_output(SignatureField::new("answer", "A concise factual answer"))
    .add_output(
        SignatureField::new("confidence", "0.0-1.0 confidence score").with_type(FieldType::Number),
    );

// Compile to a prompt, then fill in the inputs
let compiled = sig.compile();
let inputs = HashMap::from([
    ("context".to_string(), "Aegis Dynamics builds the Sabre.".to_string()),
    ("question".to_string(), "Who builds the Sabre?".to_string()),
]);
let prompt = compiled.build_full_prompt(&inputs);

// Your model: a prompt in, an answer out. This one always says the same.
let model: PromptModel =
    Arc::new(|_prompt| Ok("answer: Aegis Dynamics\nconfidence: 0.9".to_string()));

// Attach few-shot demonstrations from a training set. With a single example it
// scores, and there is none left to show.
let training_set = vec![TrainingExample {
    inputs: inputs.clone(),
    expected_outputs: HashMap::from([
        ("answer".to_string(), "Aegis Dynamics".to_string()),
        ("confidence".to_string(), "0.9".to_string()),
    ]),
}];
let optimizer = BootstrapFewShot::new(3, Box::new(ExactMatch)) // up to 3 demonstrations
    .with_model(model);
let mut budget = EvaluationBudget::new(5, 10); // trials, examples per trial
let optimized = optimizer.optimize(&sig, &training_set, &mut budget)?;
// optimized.best_prompt, optimized.best_score, optimized.trials_run

// Self-reflection: rule-based suggestions, some of which can be applied
let reflector = SelfReflector::new(5, 0.05); // max suggestions, improvement threshold
let suggestions = reflector.reflect(&sig, &optimized.best_prompt, &training_set);
let improved = reflector.apply_rules(&sig, &suggestions);
// Or `improve`, with a metric and a model: it applies them, asks, and keeps what raises
// the score by the threshold.
```

**Feature flag**: `prompt-signatures`

---

## 94. A2A Protocol

**What**: Implementation of Google's Agent-to-Agent (A2A) protocol for inter-agent communication. Each agent publishes an AgentCard describing its skills, accepts tasks via JSON-RPC 2.0, and reports results through a well-defined lifecycle.

**Why**: Multi-agent systems need a standard way for agents to discover each other and delegate work. A2A provides that standard, and this crate adds a signature to every result. **The client takes signed results only**, so it does not work with agents that do not sign, which today is every agent not built with this crate; its server can be used by any client, which will just not check the signature.

```rust
use ai_assistant::{
    A2AClient, A2AClientError, A2AMessage, A2ATaskStatus, AgentCard, AgentDirectory, AgentSkill,
    MessageRole,
};

// An agent card, and a directory to find agents by what they can do
let card = AgentCard::new(
    "research-agent",
    "Searches and summarizes",
    "https://agents.example/research",
)
.with_skill(AgentSkill::new("web_search", "Search the web", vec!["search".into()]))
.with_skill(AgentSkill::new("summarize", "Summarize long documents", vec![]));

let mut directory = AgentDirectory::new();
directory.register(card);
let found = directory.find_by_skill("summarize");

// Send it a task: JSON-RPC 2.0 over HTTP, through the crate's `HttpClient` port
let client = A2AClient::for_agent(found[0]).with_api_key("Authorization", "Bearer <token>");
match client.send_task(&A2AMessage::text(MessageRole::User, "Summarize this: ..."), None) {
    Ok(task) => {
        // Lifecycle: submitted -> working -> completed / failed / cancelled
        assert_eq!(task.status, A2ATaskStatus::Completed);
        let again = client.get_task(&task.id)?;
        println!("{} messages", again.messages.len());
    }
    // The agent understood the call and says why not
    Err(A2AClientError::Rpc(e)) => eprintln!("refused ({}): {}", e.code, e.message),
    // No answer, a bare HTTP error, or something that is not an answer to this request
    Err(other) => eprintln!("{other}"),
}
```

**The client sends since V546.** Until then `A2AClient` built the JSON-RPC request and nothing sent it, and the example here used calls that did not exist. `call(method, params)` posts to the agent's endpoint; `agent_card`, `send_task`, `get_task` and `cancel_task` are the four methods `A2AServer` answers. A JSON-RPC error is returned as `A2AClientError::Rpc` **whatever the HTTP status**, a non-2xx without one as `Http` with the start of its body, a response carrying another request's id as `IdMismatch`, and a result without a valid signature as `NotSigned`, `WrongSignature` or `AnotherAgent`, never as the answer. `with_http_client` swaps the transport, which is how it is tested without a network. `start_task` returns at once with the task under way, and `wait_for_task` asks for it until it ends. It does not stream.

### Serving an agent

```rust
use std::sync::Arc;
use ai_assistant::{
    A2AMessage, A2AServer, AgentCard, AgentKey, AiServer, MessageRole, ServerConfig,
};

let card = AgentCard::new("echo", "Says it back", "https://agents.example/a2a");
let agent = A2AServer::new(
    card,
    Box::new(|asked: &A2AMessage| {
        // Your agent goes here: `asked.parts` has the text, files and data
        println!("{} parts", asked.parts.len());
        Ok(A2AMessage::text(MessageRole::Agent, "done"))
    }),
)
// The key it signs with. Without this line it is a new one on each start
.with_key(AgentKey::load_or_create("agent.key")?);
println!("give this to whoever calls it: {}", agent.public_key());
// From the first token on, every caller needs one, and only sees its own tasks
agent.allow_agent_with_token("planner", "<token>")?;

// POST /a2a, and the card at GET /.well-known/agent.json
let config = ServerConfig::default().with_a2a(Some(Arc::new(agent)));
let server = AiServer::new(config);
```

- **Two locks.** The server's own authentication (`ServerConfig::auth`) comes first, for `/a2a` and for the card; add `/.well-known/agent.json` to `AuthConfig::exempt_paths` to publish the card. Then the agent's token, in `X-Agent-Token`, or in `Authorization: Bearer` if that header is absent. Without tokens, `sender_agent` is only what the caller says of itself.
- **Tasks nobody waits for.** `tasks/send` with `"blocking": false` answers with the task in `Working`, and it goes on, up to 64 at once. `tasks/cancel` marks it as cancelled and throws the answer away; it does not interrupt the agent's function. Tasks are in memory and end with the process.
- **Push notifications.** `register_push` tells an address when a task changes, with two retries. Callers may ask for it themselves, with `push` in `tasks/send` or with `tasks/pushNotification/set`, only after `accept_push_from_callers(true)`, and only to `https` addresses that are not internal. A public name that resolves to an internal address is not detected, so leave it off if the server can reach something it should not. Each notification is signed: call `PushNotification::check` with the agent's key before reading it.
- **What the signature proves.** That the holder of the key gave this result to this question: the method, the id and the parameters are signed with it (Ed25519). It does not prove that the result is right. Tell the client the key with `with_agent_key`, over a channel you trust. If you do not, it keeps the key of the first answer and refuses any other afterwards, so the first answer is the one nobody vouches for. Errors are not signed.

**Feature flag**: `a2a`

---

## 95. Advanced Memory

**What**: Three specialized memory stores beyond simple conversation history: episodic (time-stamped experiences), procedural (learned how-to procedures), and entity (named entities with typed relations). A consolidator, when you call it, clusters similar episodes into a procedure whose steps are the texts of those episodes; no model writes it.

**Why**: Long-running agents need structured recall. Episodic memory lets them remember *what happened*, procedural memory *how to do things*, and entity memory *what things are and how they relate*.

```rust
use ai_assistant::advanced_memory::{
    new_episode, EntityRecord, EntityRelation, EntityStore, EpisodicStore, MemoryConsolidator,
    ProceduralStore, Procedure,
};

// Store some episodes (at most 1000; older ones weigh less, by that decay factor).
// The last argument is the embedding that `recall` compares: empty here, because
// consolidation does not look at it.
let mut episodic = EpisodicStore::new(1000, 0.001);
for what in ["loaded the data", "filtered the nulls", "wrote the CSV with pandas"] {
    episodic.add(new_episode(what, "user asked for CSV export", 0.8, vec!["csv_export".into()], vec![]));
}

// Store a procedure learned from experience: when it applies, and its steps
let mut procedural = ProceduralStore::new(500);
procedural.add(Procedure {
    id: "report".to_string(),
    name: "weekly_report".to_string(),
    condition: "weekly report".to_string(),
    steps: vec!["load data".into(), "filter nulls".into(), "write with pandas".into()],
    ..Default::default()
});

// Track entities and relations
let now = chrono::Utc::now().timestamp() as u64;
let entity = |name: &str, kind: &str| EntityRecord {
    id: name.to_string(),
    name: name.to_string(),
    entity_type: kind.to_string(),
    attributes: Default::default(),
    relations: Vec::new(),
    first_seen: now,
    last_updated: now,
    mention_count: 1,
    embedding: None,
    expires_at: 0, // never
};
let mut entities = EntityStore::new();
entities.add(entity("pandas", "library"))?;
entities.add(entity("csv_export", "task"))?;
entities.add_relation("csv_export", EntityRelation {
    relation_type: "uses".to_string(),
    target_entity_id: "pandas".to_string(),
    confidence: 1.0,
})?;
let task = entities.get("csv_export").ok_or("unknown entity")?;
assert_eq!(task.relations[0].target_entity_id, "pandas");

// Consolidate: cluster similar episodes into procedures. No model is involved: a
// cluster becomes one procedure whose steps are the texts of its episodes.
let consolidator = MemoryConsolidator::new();
let result = consolidator.consolidate(episodic.all());
assert_eq!(result.procedures_created.len(), 1);
assert_eq!(result.procedures_created[0].name, "procedure_csv_export");
for procedure in result.procedures_created {
    procedural.add(procedure);
}
assert_eq!(procedural.len(), 2);
```

**Feature flag**: `advanced-memory`

---

## 96. Online Evaluation

**What**: A hook-based evaluation system that runs lightweight quality checks on the calls you hand it (all of them, or a sample). Nothing calls it for you: pass it the question, the answer and what you measured. Every hook gives a score from 0 (bad) to 1 (good), and alerts fire when a score falls below their threshold. Built-in hooks measure latency, estimated cost, relevance (TF-IDF cosine similarity between query and response), and toxicity (keyword-based). You can add custom hooks.

**Why**: Offline evals catch regressions between releases, but online evaluation catches quality degradation in production as models, data, or usage patterns drift.

```rust
use ai_assistant::{
    AlertConfig, CostHook, EvalContext, EvalSamplingConfig, LatencyHook, OnlineEvaluator,
    RelevanceHook, ToxicityHook,
};

// Every hook gives a score from 0 (bad) to 1 (good)
let mut evaluator = OnlineEvaluator::new()
    .with_sampling(EvalSamplingConfig::new(1.0)); // 0.10 evaluates about 10% of calls
evaluator.add_hook(Box::new(LatencyHook::new(2000)));          // acceptable up to 2000 ms
evaluator.add_hook(Box::new(CostHook::new(0.00001, 0.05)));    // USD per token, USD maximum
evaluator.add_hook(Box::new(RelevanceHook::new()));            // TF-IDF cosine similarity
evaluator.add_hook(Box::new(ToxicityHook::new(vec!["idiot".to_string()]))); // blocked words

// Alert when a score falls below a threshold, here at the first time it happens
evaluator.add_alert(AlertConfig::new("latency", 0.5, 1));
evaluator.add_alert(AlertConfig::new("toxicity", 0.5, 1));
evaluator.on_alert(|alert| eprintln!("ALERT: {}", alert.message));

// After each provider call, hand over the question, the answer and what you measured
let context = EvalContext::new().with_latency_ms(6000).with_token_count(180);
let scores = evaluator.evaluate(
    "What is the capital of France?",
    "The capital of France is Paris.",
    &context,
);
assert_eq!(scores.len(), 4); // one per hook; empty when sampling skips the call

assert_eq!(evaluator.get_alert_log().len(), 1); // the latency one
assert_eq!(evaluator.get_average_score("toxicity"), Some(1.0));
let history = evaluator.get_scores(); // every score so far
```

**Feature flag**: `eval`

---

## 97. Context Composition

**What**: A composable prompt builder that assembles multi-section prompts under a token budget. `TokenBudgetAllocator` distributes tokens proportionally across sections (system prompt, retrieved docs, conversation history, user query) and redistributes surplus from short sections to long ones. `ContextOverflowDetector` compares usage with configurable thresholds and returns a level and a recommended action (compact, checkpoint or new session) for your code to carry out. The only cutting is `compose()` trimming a section that exceeds its allowance.

**Why**: LLM context windows are finite and expensive. Manually managing what fits is error-prone. Context composition automates the allocation so every token is used effectively.

```rust
use ai_assistant::context_composer::{
    ContextComposer, ContextComposerConfig, ContextOverflowDetector, ContextSection,
    OverflowAction, OverflowLevel, OverflowThresholds, SectionBudget, SectionPriority,
    TokenBudgetAllocator,
};
use std::collections::HashMap;

// The sections are a fixed enum, not free names. Each one gets a share of the budget.
let share = |section: ContextSection, percentage: f64| SectionBudget {
    section,
    priority: SectionPriority::Normal,
    percentage,
    min_tokens: 0,
    max_tokens: None,
};
let thresholds = OverflowThresholds { warning: 0.70, critical: 0.85, emergency: 0.95 };

let config = ContextComposerConfig::default()
    .with_total_budget(8000) // total budget
    .with_response_reserve(0) // the default holds 1024 tokens back for the reply
    .with_section_budgets(vec![
        share(ContextSection::SystemPrompt, 0.15), // 15% for system prompt
        share(ContextSection::RagChunks, 0.50),    // 50% for RAG documents
        share(ContextSection::Conversation, 0.25), // 25% for conversation
        share(ContextSection::UserPrompt, 0.10),   // 10% for user query
    ])
    .with_overflow_detection(true)
    .with_overflow_thresholds(thresholds.clone());

// Stand-ins for what the application supplies
let system_prompt = "You are a helpful assistant.";
let retrieved_docs = "Paris is the capital of France.";
let conversation = "user: Hi\nassistant: Hello!";
let user_input = "What is the capital of France?";

let mut sections = HashMap::new();
sections.insert(ContextSection::SystemPrompt, system_prompt.to_string());
sections.insert(ContextSection::RagChunks, retrieved_docs.to_string());
sections.insert(ContextSection::Conversation, conversation.to_string());
sections.insert(ContextSection::UserPrompt, user_input.to_string());

// The allocator turns the shares into token allowances, one per section
let allocations = TokenBudgetAllocator::allocate(&config, &sections);
let allowed: Vec<usize> = allocations.iter().map(|a| a.allocated_tokens).collect();
assert_eq!(allowed, vec![1200, 4000, 2000, 800]);

// The detector reports a level and recommends an action. It drops nothing itself.
let overflow = ContextOverflowDetector::new(8000).with_thresholds(thresholds);
let level = overflow.check(7800); // 97.5% of the budget, over the 95% threshold
assert_eq!(level, OverflowLevel::Emergency);
assert!(matches!(overflow.get_action(level, 7800), OverflowAction::NewSession { .. }));

// The composer allocates, trims what does not fit and orders the sections
let composer = ContextComposer::new(config);
let composed = composer.compose(sections);
assert_eq!(composed.sections.len(), 4);
assert!(composed.sections.iter().all(|s| !s.trimmed));
assert_eq!(composed.overflow_level, OverflowLevel::Normal);

let prompt = composed.to_composed_string();
assert!(prompt.starts_with(system_prompt));
assert!(prompt.ends_with(user_input));
```

**Feature flag**: none (always available)

---

## 97b. Adaptive Context Budget Configuration (V74)

**What**: `ContextBudgetConfig` centralizes all allocator settings — per-source base scores, scoring mode, token limits, compression thresholds, and overflow strategy. `ScoringMode` controls how context source priorities adapt to user intent: `Static` (fixed scores), `Heuristic` (intent-based boosts, zero cost), `LlmEnhanced` and `Hybrid`. The last two are meant to ask a model for the weights; today both apply the same heuristic as `Heuristic` and no model is called.

**Why**: Previously, all allocator parameters were hardcoded. Now they're configurable per assistant, enabling fine-tuned context composition for different use cases. (`RagFeatures` carries a `context_scoring_mode` with per-tier presets, and nothing takes it by itself: `ContextBudgetConfig::with_scoring_mode_of(&features)` does.)

```rust
use ai_assistant::{AiAssistant, ContextBudgetConfig, ScoringMode};

// Default config (backward compatible with V73 behavior)
let assistant = AiAssistant::with_system_prompt("You are helpful.");

// Custom config with heuristic scoring
let config = ContextBudgetConfig::default()
    .with_rag_base_score(0.85)
    .with_memory_base_score(0.75)
    .with_graph_base_score(0.90)
    .with_scoring_mode(ScoringMode::Heuristic)
    .with_memory_max_tokens(4096);
let assistant = AiAssistant::with_system_prompt("You are helpful.")
    .with_context_budget_config(config);

// Hybrid mode: carries the confidence below which an LLM is meant to take over.
// Today the assistant applies the heuristic on both sides of the threshold.
let config = ContextBudgetConfig::default()
    .with_scoring_mode(ScoringMode::Hybrid {
        confidence_threshold: 0.6,
    });

// Enable strategy learning (UCB1 bandit selects best overflow strategy)
let config = ContextBudgetConfig::default().with_enable_strategy_learning(true);
```

**Scoring modes**:
- `Static`: Uses base scores from config directly (default, zero cost)
- `Heuristic`: Adjusts scores based on intent (e.g., coding question boosts procedural +0.10, greeting reduces all -0.20)
- `LlmEnhanced`: the model in use classifies the query, one call before each message, and the sources are adjusted for that intent. If the call fails, the heuristic decides and the log says so
- `Hybrid`: the heuristic decides, and when its confidence is under the threshold the model does, as in `LlmEnhanced`

**Feature flag**: none (always available)

---

## 98. Provider Registry

**What**: A centralized registry that resolves model identifiers like `"openai/gpt-4o"` or `"anthropic/claude-sonnet"` into fully configured `AiConfig` objects. `with_defaults()` registers eight common models: each entry is `AiConfig::default()` with the provider and the model name set. It does not know context windows, capabilities or endpoints. Aliases let you map friendly names (e.g., `"fast"` or `"smart"`) to specific models.

**Why**: Hard-coding provider configuration in every call site is repetitive and fragile. A registry centralizes this, making model switching a one-line change.

```rust
use ai_assistant::{AiProvider, LlmProviderRegistry};

// Start with the built-in entries
let mut registry = LlmProviderRegistry::with_defaults();
assert_eq!(registry.len(), 8);

// Register custom aliases. An alias only resolves if its target is registered.
registry.add_alias("fast", "openai/gpt-4o-mini");
registry.add_alias("smart", "anthropic/claude-sonnet");

// Resolve to AiConfig -- sets the provider and the model name; every other
// field is AiConfig::default(). The result is an Option.
let config = registry.resolve("openai/gpt-4o").ok_or("unknown model")?;
assert_eq!(config.provider, AiProvider::OpenAI);
assert_eq!(config.selected_model, "gpt-4o");
let config_alias = registry.resolve("fast").ok_or("unknown alias")?;
assert_eq!(config_alias.selected_model, "gpt-4o-mini");

// A model nobody registered is None, not a guess
assert!(registry.resolve("groq/llama-3.3-70b").is_none());

// Override specific fields
let mut custom = registry.resolve("openai/gpt-4o").ok_or("unknown model")?;
custom.temperature = 0.2;
custom.top_p = Some(0.9); // not sent unless it is set
custom.max_reply_tokens = Some(1000);
```

Both reach every provider under the name it uses. What a model does not take is
the exception: OpenAI's o-series and GPT-5 on, and Claude from 4.7, refuse a
temperature, so it is not sent to them; Claude takes `top_p` or the temperature
and not both, so with `top_p` set only that goes.

**Feature flag**: none (always available)

---

## 99. Multi-Layer Knowledge Graph Improvements

**What**: Extensions to the multi-layer knowledge graph (Section 55/89) adding custom named layers, configurable priorities, a unified view of every layer (`query_unified`), clustering of one layer into connected groups, cross-layer inference, conflict policies for one entity within a layer, and graph diff/merge. Only the Session layer holds relations, so it is the only one that clusters into groups of more than one.

**Why**: Real-world knowledge graphs need more than fixed layers. Custom layers let you model domain-specific relationship types, and unified queries let you ask questions across the full graph without manually querying each layer.

```rust
use ai_assistant::multi_layer_graph::{
    ConfidenceLevel, GraphLayer, LayerConfig, LayeredEntity, MergeStrategy, MultiLayerGraph,
};

let mut graph = MultiLayerGraph::new();

// Add custom layers with priorities (higher = more trusted; a custom layer starts at 0)
let ontology = graph.add_custom_layer("ontology");
graph.configure_layer(ontology.clone(), LayerConfig::new(90));
let operational = graph.add_custom_layer("operational");
graph.configure_layer(operational, LayerConfig::new(60));
assert_eq!(graph.effective_priority(&ontology), 90);

graph.add_to_custom_layer(
    "ontology",
    LayeredEntity {
        name: "Paris".to_string(),
        entity_type: "City".to_string(),
        layer: ontology.clone(),
        confidence: ConfidenceLevel::Verified,
        source: "ontology.ttl".to_string(),
        timestamp: 1_700_000_000,
        ttl_seconds: None,
    },
)?;

// The session layer holds what the current conversation mentioned
let session = graph.get_or_create_session("s1");
session.add_entity("Paris", "City", "message 1");
session.add_entity("France", "Country", "message 1");
session.add_relation("Paris", "capital_of", "France");

// Query across all layers: one merged entity per name, with the layers it is in
let view = graph.query_unified(Some("s1"));
let paris = view.entities.iter().find(|e| e.name == "Paris").ok_or("Paris is missing")?;
assert_eq!(paris.layers, vec![GraphLayer::Session, ontology.clone()]);

// Clustering: the connected groups of one layer, here with at least 2 entities
let clusters = graph.cluster_entities(&GraphLayer::Session, Some("s1"), 2);
for cluster in &clusters {
    println!("Cluster {}: {} nodes", cluster.id, cluster.entity_names.len());
}
assert_eq!(clusters.len(), 1);

// Diff and merge two graph versions
let mut graph_v2 = MultiLayerGraph::new();
graph_v2.get_or_create_session("s1").add_entity("Lyon", "City", "message 2");
let diff = graph.diff(&graph_v2, Some("s1"));
assert_eq!(diff.added_entities, vec![(GraphLayer::Session, "Lyon".to_string())]);
// `Ours` applies the additions and removes nothing
graph.apply_diff(&diff, "s1", &MergeStrategy::Ours);
assert!(graph.session_graphs["s1"].has_entity("Lyon"));
assert!(graph.session_graphs["s1"].has_entity("Paris"));
```

**Feature flag**: none (always compiled)

---

## 100. P2P Network Hardening

**What**: Reliability improvements for the distributed hash table and peer-to-peer networking layer. A node buffers writes for peers that are down (hinted handoff) and can wait for a write quorum. `QuorumConfig` works out the numbers in three modes: Strict (a majority for reads and for writes), Flexible (one replica) and Mixed (a level for each).

A read with a quorum also mends: if the node that reads has the newest value and a replica an older one, it sends it (`NetworkEvent::ReadRepair` says so). A replica without the key is left as it is, because it may have deleted it.

**Not there yet**: removing a dead node from the ring (only `disconnect()` does it), and applying a conflict policy inside the node (`VersionConflict::resolve` is for the versions you collect yourself).

**Why**: Distributed systems must handle node failures gracefully. 

```rust
use ai_assistant::distributed_network::{
    ConflictResolution, HintedHandoff, HintedHandoffQueue, NetworkConfig, QuorumConfig,
    QuorumLevel, QuorumMode, ReplicationConfig, VersionConflict, VersionedValue, WriteMode,
};

// Read and write quorums are set independently, by level and not by count:
// `One` is one replica whatever the replication factor happens to be.
let quorum = QuorumConfig::new(
    QuorumMode::Mixed {
        reads: QuorumLevel::One,       // Fast reads (single replica)
        writes: QuorumLevel::Majority, // Safe writes (majority of the replicas)
    },
    5, // replication factor
);
assert_eq!((quorum.read_quorum, quorum.write_quorum), (1, 3));
assert!(!quorum.is_write_quorum_met(2).success);

// A node takes those numbers in its replication settings. Only synchronous writes
// wait for the quorum. `NetworkNode::new(config)?` starts the node.
let config = NetworkConfig::default().with_replication(
    ReplicationConfig::default()
        .with_max_copies(quorum.replication_factor)
        .with_write_mode(WriteMode::Synchronous)
        .with_read_quorum(quorum.read_quorum)
        .with_write_quorum(quorum.write_quorum),
);

// Hinted handoff: buffer writes for down nodes, replay when they return. A node
// keeps a queue like this one by itself; it is not configurable there.
let down_node = vec![7u8; 20];
let mut queue = HintedHandoffQueue::new(10_000, 3600) // entries, seconds to live
    .with_max_per_node(1000);
let accepted = queue.enqueue(HintedHandoff {
    key: "user:42".to_string(),
    value: b"new".to_vec(),
    target_node: down_node.clone(),
    created_at: 0,  // 0: filled in by enqueue
    attempts: 0,
    ttl_seconds: 0, // 0: the queue's own
});
assert!(accepted);
let to_replay = queue.drain_for_node(&down_node);
assert_eq!(to_replay.len(), 1);

// Conflict resolution policy, applied to the versions you found
let version = |value: &[u8], version: u64, timestamp: u64| VersionedValue {
    value: value.to_vec(),
    version,
    node_id: vec![1],
    timestamp,
};
let mut conflict = VersionConflict {
    key: "user:42".to_string(),
    versions: vec![version(b"old", 1, 100), version(b"new", 2, 200)],
    resolution: None,
    resolved_value: None,
};
conflict.resolve(&ConflictResolution::LastWriteWins);
assert_eq!(conflict.resolved_value, Some(b"new".to_vec()));
// Other options: HighestVersion, Merge (joins the bytes), Manual (decides nothing)
```

**Feature flag**: `distributed-network`

---

## 101. Voice Agent

**What**: Real-time bidirectional audio streaming with an STT -> LLM -> TTS pipeline (give the agent its three parts with `set_stt_provider` or `set_stt_callback`, `set_llm_callback`, and `set_tts_provider` or `set_tts_callback`; without one of them, the end of an utterance is an error that says which), energy-based voice activity detection (VAD), conversation turn management with configurable policies, and interruption handling. The `VoiceAgent` orchestrates sessions, processes incoming audio through VAD to detect speech boundaries, and manages turns between user and agent.

**Why**: Voice interfaces require tight coordination between speech detection, transcription, reasoning, and synthesis. This module provides the entire pipeline as a single cohesive unit, handling the hard parts -- silence detection, barge-in interruptions, and turn-taking -- so you can focus on the conversation logic.

```rust
use ai_assistant::voice_agent::{
    VoiceAgent, VoiceAgentConfig, VoiceSession, VadConfig, VadDetector,
    VadEvent, TurnManager, TurnPolicy, InterruptionPolicy,
    AudioChunk, AudioFormat,
};

// Configure the voice agent
let config = VoiceAgentConfig::default()
    .with_model_stt("whisper-1")
    .with_model_tts("tts-1")
    .with_vad_config(
        VadConfig::default()
            .with_energy_threshold(0.02)
            .with_silence_duration_ms(500)
            .with_min_speech_duration_ms(200)
            .with_frame_size_ms(20),
    )
    .with_interruption_policy(InterruptionPolicy::Immediate)
    .with_voice_id("alloy")
    .with_sample_rate(16000)
    .with_chunk_size_ms(20)
    .with_turn_policy(TurnPolicy::NaturalOverlap);

// Create the agent and start a session
let mut agent = VoiceAgent::new(config)?;
let mut session = agent.start_session()?;
println!("Session started: {}", session.session_id);

// Process audio through VAD to detect speech boundaries
let mut vad = VadDetector::with_defaults();
let pcm_frame: Vec<i16> = vec![0i16; 320]; // 20ms at 16kHz mono
match vad.process_frame(&pcm_frame) {
    VadEvent::SpeechStart { timestamp_ms } => {
        println!("Speech started at {}ms", timestamp_ms);
    }
    VadEvent::SpeechEnd { timestamp_ms, duration_ms } => {
        println!("Speech ended at {}ms (duration: {}ms)", timestamp_ms, duration_ms);
    }
    VadEvent::Silence => { /* no speech activity */ }
    _ => { /* VadEvent is #[non_exhaustive]: later versions may add events */ }
}

// Manage conversation turns
let mut turns = TurnManager::new(TurnPolicy::StrictAlternating);
turns.start_turn(ai_assistant::voice_agent::TurnSpeaker::User)?;
let turn = turns.end_turn("Hello, how are you?".to_string(), 1200)?;
println!("Turn {}: {} said '{}'", turn.turn_number, turn.speaker, turn.transcript);

// Feed audio chunks to the agent
let chunk = AudioChunk::new(vec![0u8; 640], 16000, 1, AudioFormat::Pcm16);
println!("Chunk duration: {}ms", chunk.duration_ms());
// None until a speech segment ends; then the reply audio
if let Some(reply) = agent.process_audio(&mut session, &chunk)? {
    println!("Reply: {}ms of audio", reply.duration_ms());
}
```

**Key types**: `VoiceAgent`, `VoiceAgentConfig`, `VoiceSession`, `VadDetector`, `VadConfig`, `VadEvent`, `TurnManager`, `TurnPolicy`, `InterruptionPolicy`, `AudioChunk`, `AudioFormat`

**Feature flag**: `voice-agent`

---

## 102. Media Generation

**What**: Multi-provider image generation, image editing (inpaint, outpaint, style transfer, upscale, remove background) and video generation, behind provider traits. **What makes HTTP calls today**: images from OpenAI (GPT Image), Stable Diffusion, Flux, Replicate and a local server with the AUTOMATIC1111 API; edits at OpenAI and Stability AI; videos at Runway and Replicate. They are written from each service's documentation and tested against a simulated server, not against the real ones. OpenAI closed Sora on 2026-09-24: `SoraProvider` stays and every call is an error that says so. A setting that a service has no place for (a seed at OpenAI, a guidance scale at Flux, `fps` at Runway) is an error too, and not a silence. Image providers implement the `ImageGenerationProvider` trait and are registered in an `ImageProviderRouter` for unified access. Video generation follows an async job model: submit, poll status, download.

**Why**: Generative AI is not limited to text. A unified interface across image and video providers lets you swap backends without changing application code, and the router pattern enables fallback strategies.

```rust
use ai_assistant::media_generation::{
    ImageProviderRouter, OpenAiImageProvider, StableDiffusionProvider, FluxProvider,
    ImageGenConfig, ImageQuality, ImageStyle,
    ImageEditConfig, ImageEditOperation, ImageEditProvider, StabilityEditProvider,
    VideoProviderRouter, ReplicateVideoProvider, RunwayProvider,
    VideoGenConfig, VideoGenerationProvider, VideoResolution,
};

// --- Image Generation ---

// Register multiple image providers in a router
let mut image_router = ImageProviderRouter::new();
image_router.register(Box::new(OpenAiImageProvider::new("sk-openai-key")));
image_router.register(Box::new(StableDiffusionProvider::new("sk-stability-key")));
image_router.register(Box::new(FluxProvider::new("sk-flux-key")));

// Configure and generate
let config = ImageGenConfig::default()
    .with_width(1024)
    .with_height(1024)
    .with_style(Some(ImageStyle::Photorealistic))
    .with_quality(ImageQuality::HD)
    .with_negative_prompt(Some("blurry, low quality".to_string()));

let image = image_router.generate("openai", "A sunset over the ocean", &config)?;
println!("Generated {}x{} image ({} bytes)", image.width, image.height, image.bytes.len());

// --- Image Editing ---

// Four times as big. Upscale and RemoveBackground take no prompt.
let edit_config = ImageEditConfig::default().with_operation(ImageEditOperation::Upscale);
let editor = StabilityEditProvider::new("sk-stability-key");
let bigger = editor.edit_image(&image.bytes, &edit_config)?;
println!("Now it is {}x{}", bigger.width, bigger.height);

// --- Video Generation ---

let mut video_router = VideoProviderRouter::new();
video_router.register(Box::new(RunwayProvider::new("sk-runway-key")));
video_router.register(Box::new(ReplicateVideoProvider::new("r8-key", "owner/model")));

let video_config = VideoGenConfig::default()
    .with_duration_seconds(5.0)
    .with_resolution(VideoResolution::HD720);

// Submit a job. It comes back at once, and the video is made meanwhile.
let job = video_router.submit("runway", "A cat walking on the moon", &video_config)?;
// The router only submits; status and download go through the provider
let runway = video_router.resolve("runway").ok_or("runway is not registered")?;
let status = runway.check_status(&job)?;
// When complete: let video = runway.download_result(&job)?;
```

**Key types**: `ImageProviderRouter`, `ImageGenConfig`, `ImageStyle`, `ImageQuality`, `OpenAiImageProvider`, `StableDiffusionProvider`, `FluxProvider`, `LocalDiffusionProvider`, `ImageEditConfig`, `ImageEditOperation`, `VideoProviderRouter`, `RunwayProvider`, `ReplicateVideoProvider`, `VideoGenConfig`, `VideoResolution`

**Feature flag**: `media-generation`

---

## 103. Distillation Pipeline

**What**: End-to-end pipeline for converting agent execution traces into fine-tuning datasets. The `TrajectoryCollector` records every step an agent takes (LLM calls, tool uses, decisions, observations). A `TrajectoryScorer` grades a trajectory; the crate ships `OutcomeScorer`, `EfficiencyScorer`, `DiversityScorer` and `CompositeScorer`. The `DatasetBuilder` converts scored trajectories into standard fine-tuning formats (OpenAI JSONL, Alpaca, ShareGPT). The `DataFlywheel` orchestrates the full collect-score-filter-build cycle for continuous model improvement; inside a cycle it scores with `OutcomeScorer` only.

**Why**: Agents generate valuable training signal as a by-product of doing useful work. Distillation captures this signal, filters for quality, and produces datasets that can improve the underlying model -- a positive feedback loop (data flywheel).

```rust
use ai_assistant::distillation::{
    TrajectoryCollector, TrajectoryStep, TrajectoryOutcome, StepType,
    OutcomeScorer, EfficiencyScorer, TrajectoryFilter, TrajectoryDataset,
    DatasetBuilder, DatasetConfig, DatasetFormat, FlatteningStrategy,
    DataFlywheel, FlywheelConfig, InMemoryTrajectoryStore, LogTrigger,
};

// 1. Collect agent trajectories
let mut collector = TrajectoryCollector::new();
let traj_id = collector.start_trajectory("research-agent", "Summarize recent AI papers");

collector.add_step(&traj_id, TrajectoryStep {
    step_number: 0,
    step_type: StepType::ToolUse { tool_name: "web_search".to_string() },
    input: "latest AI papers 2026".to_string(),
    output: "Found 15 relevant papers...".to_string(),
    tokens_used: 250,
    latency_ms: 1200,
    timestamp: chrono::Utc::now(),
    metadata: Default::default(),
})?;

collector.finish_trajectory(&traj_id, TrajectoryOutcome::Success { score: 0.95 })?;

// 2. Score and filter
let outcome_scorer = OutcomeScorer;
let efficiency_scorer = EfficiencyScorer {
    max_steps: 20,
    token_penalty_per_1k: 0.1,
};
// The threshold applies to the average of the scorers attached to the filter;
// with none attached every trajectory passes
let filter = TrajectoryFilter::new(0.5) // minimum score threshold
    .with_scorer(Box::new(outcome_scorer))
    .with_scorer(Box::new(efficiency_scorer));

// 3. Build a fine-tuning dataset
let config = DatasetConfig::new(DatasetFormat::ShareGPT)
    .with_system_prompt("You are a research assistant.")
    .with_max_examples(1000)
    .with_flattening(FlatteningStrategy::AllSteps);

let completed: Vec<_> = collector.list_trajectories().into_iter().cloned().collect();
let dataset = TrajectoryDataset::new(filter.filter(&completed).into_iter().cloned().collect());
let entries = DatasetBuilder::build(&dataset, &config)?;
println!("{} training examples", entries.len());

// 4. Data flywheel: automate the cycle
// FlywheelConfig has no Default and no setters: start from new() and assign
let mut flywheel_config = FlywheelConfig::new("./distilled.jsonl");
flywheel_config.score_threshold = 0.7;
flywheel_config.min_trajectories = 10;
let store = Box::new(InMemoryTrajectoryStore::new());
let mut flywheel = DataFlywheel::new(flywheel_config, store, Box::new(LogTrigger));
// A cycle is an error until the store holds at least `min_trajectories`
match flywheel.run_cycle() {
    Ok(cycle) => println!("{} entries written", cycle.dataset_entries),
    Err(e) => println!("Cycle skipped: {}", e),
}
```

**Key types**: `TrajectoryCollector`, `Trajectory`, `TrajectoryStep`, `StepType`, `TrajectoryOutcome`, `OutcomeScorer`, `EfficiencyScorer`, `TrajectoryFilter`, `DatasetBuilder`, `DatasetConfig`, `DatasetFormat`, `FlatteningStrategy`, `DataFlywheel`, `FlywheelConfig`

**Feature flag**: `distillation`

---

## 104. Advanced Prompt Optimization (v5)

**What**: Two new multi-objective prompt optimizers building on the existing signature system (Section 93). GEPA (Genetic Pareto Optimizer) uses NSGA-II-inspired evolutionary search with crossover, mutation, and Pareto-front selection to jointly optimize multiple metrics. MIPROv2 runs a three-stage pipeline: bootstrap of demonstrations, instruction proposal, and search. Additionally, prompt assertions let you attach hard constraints (length, required keywords, a required substring, JSON validity, custom predicates) to any signature, and the adapter router reformats prompts per provider.

**What it costs**: both ask your model (`with_model`), and without one they return an error. GEPA asks for each prompt of each generation once per example, up to `population_size * (generations + 1) * max_examples` calls; a prompt that comes up again is not asked again. MIPROv2 asks once per bootstrapped demonstration, and then once per trial and example. If the model fails, the search stops with its error.

**What they do not do**: MIPROv2's instructions come from fixed templates filled in with the signature, not from a model. `FormatAssertion` is a substring test, not a regex, and `JsonSchemaAssertion` checks that the text parses as JSON; there is no schema.

**Why**: Single-metric optimization misses trade-offs (e.g., accuracy vs. conciseness). GEPA explores the Pareto front across multiple objectives simultaneously. MIPROv2 automates the tedious manual cycle of proposing, testing, and refining instructions. Assertions catch regressions before they reach users.

```rust
use ai_assistant::{
    AssertedSignature, AssertionResult, ContainsAssertion, EvalMetric, EvaluationBudget,
    ExactMatch, F1Score, GEPAConfig, GEPAOptimizer, JsonSchemaAssertion, LengthAssertion,
    MIPROv2Config, MIPROv2Optimizer, PromptModel, Signature, SignatureField, TrainingExample,
};
use std::collections::HashMap;
use std::sync::Arc;

// The signature the optimizers and the assertions work on
let sig = Signature::new("qa", "Answer questions concisely")
    .add_input(SignatureField::new("question", "The user question"))
    .add_output(SignatureField::new("answer", "A concise answer"));

// Labelled examples: input values and the output expected for them
let examples = vec![TrainingExample {
    inputs: HashMap::from([("question".to_string(), "What is 6 x 7?".to_string())]),
    expected_outputs: HashMap::from([("answer".to_string(), "42".to_string())]),
}];

// Your model: a prompt in, an answer out. This one always says the same.
let model: PromptModel = Arc::new(|_prompt| Ok("42".to_string()));

// --- GEPA: multi-objective genetic optimizer ---
let config = GEPAConfig::default()
    .with_population_size(8)
    .with_generations(4)
    .with_mutation_rate(0.1);
let optimizer = GEPAOptimizer::new(config).with_model(model.clone());
let metrics: [&dyn EvalMetric; 2] = [&ExactMatch, &F1Score];
// GEPA spends one trial on the first evaluation and one per generation
let mut budget = EvaluationBudget::new(5, 10); // max trials, max examples
let pareto_front = optimizer.optimize(&sig, &examples, &metrics, &mut budget)?;
println!("{} solutions on the first front", pareto_front.get_front(0).len());

// --- MIPROv2: three stages (bootstrap demos, propose instructions, search) ---
let mipro_config = MIPROv2Config::default()
    .with_num_instruction_candidates(10)
    .with_num_trials(5);
let mipro = MIPROv2Optimizer::new(mipro_config).with_model(model);
let mut budget = EvaluationBudget::new(5, 10);
let best = mipro.optimize(&sig, &examples, &ExactMatch, &mut budget)?;
println!("best score {:.2} after {} trials", best.best_score, best.trials_run);

// --- Prompt Assertions: hard constraints on output ---
let mut asserted = AssertedSignature::new(sig);
asserted.add_assertion(Box::new(LengthAssertion {
    min_chars: Some(10),
    max_chars: Some(500),
    min_tokens: None, // tokens here are whitespace-separated words
    max_tokens: None,
}));
asserted.add_assertion(Box::new(ContainsAssertion {
    required_keywords: vec!["answer".to_string()],
    case_sensitive: false,
}));
asserted.add_assertion(Box::new(JsonSchemaAssertion)); // passes for any valid JSON

// Check output against all assertions
let results = asserted.check_output("The answer is 42.");
for (name, result) in &results {
    match result {
        AssertionResult::Pass => println!("{}: PASS", name),
        AssertionResult::Fail { reason } => println!("{}: FAIL - {}", name, reason),
        AssertionResult::Warn { reason } => println!("{}: WARN - {}", name, reason),
        _ => {} // AssertionResult is #[non_exhaustive]
    }
}

// Compute an overall penalty score (0.0 = all pass, 1.0 = all fail; a warning counts half).
// Here one assertion of three fails (the text is not JSON), so the penalty is 1/3.
let penalty = asserted.assertion_penalty("The answer is 42.");
assert!((penalty - 1.0 / 3.0).abs() < 1e-6);
```

**Key types**: `GEPAOptimizer`, `GEPAConfig`, `MIPROv2Optimizer`, `MIPROv2Config`, `AssertedSignature`, `LengthAssertion`, `FormatAssertion`, `ContainsAssertion`, `JsonSchemaAssertion`, `CustomAssertion`, `AssertionResult`, `AdapterRouter`

**Feature flag**: `prompt-signatures`

---

## 105. MCP v2 Protocol

**What**: Upgrades the existing MCP support (Section 61) with the 2025-03-26 specification additions. Streamable HTTP transport replaces SSE as the default, supporting both JSON and SSE response modes auto-detected via `Content-Type`. OAuth 2.1 with PKCE (`McpV2OAuthConfig`) adds PKCE authorization URLs, code exchange, token caching and refresh; dynamic client registration is a placeholder that does not contact the server yet. Tool annotations (`ToolAnnotations`) provide structured metadata -- `read_only`, `destructive`, `idempotent`, `open_world`, from which `needs_confirmation()` is derived -- enabling UIs and guardrails to make informed decisions about tool invocation safety.

**Why**: The MCP v2 specification addresses real-world deployment needs: HTTP replaces stdio for cloud-native deployments, OAuth replaces ad-hoc API keys for enterprise auth, and tool annotations let agent frameworks apply safety policies (e.g., always confirm before running destructive tools).

```rust
use ai_assistant::mcp_protocol::{
    StreamableHttpTransport, TransportMode,
    McpV2OAuthConfig, OAuthTokenManager,
    ToolAnnotations, ToolAnnotationRegistry, AnnotatedTool,
    McpTool,
};

// --- Streamable HTTP Transport ---
let transport = StreamableHttpTransport::new("http://localhost:8080/mcp");
assert_eq!(transport.mode(), TransportMode::StreamableHTTP);

// Auto-detect response mode from Content-Type header
let mode = StreamableHttpTransport::detect_transport("text/event-stream");
assert_eq!(mode, TransportMode::SSE);

let mode = StreamableHttpTransport::detect_transport("application/json");
assert_eq!(mode, TransportMode::StreamableHTTP);

// --- OAuth 2.1 with PKCE ---
// `McpV2OAuthConfig` is #[non_exhaustive]: build it with `new`, then set its fields.
let mut oauth_config = McpV2OAuthConfig::new("my-mcp-client", "");
oauth_config.client_secret = None; // Public client (PKCE only)
oauth_config.authorization_endpoint = "https://auth.example.com/authorize".to_string();
oauth_config.token_endpoint = "https://auth.example.com/token".to_string();
oauth_config.scopes = vec!["tools.read".to_string(), "tools.execute".to_string()];
oauth_config.redirect_uri = "http://localhost:3000/callback".to_string();

let manager = OAuthTokenManager::new(oauth_config);
assert!(manager.is_token_expired()); // no token yet

// PKCE is always on: every authorization URL carries a fresh S256 challenge.
let (auth_url, pkce) = manager.get_authorization_url();
assert!(auth_url.starts_with("https://auth.example.com/authorize?response_type=code"));
assert_eq!(pkce.method, "S256");

// Send the user to `auth_url`. When the redirect comes back with a code
// (both calls take `&mut self` and POST to `token_endpoint`):
// let token = manager.exchange_code(&code, &pkce)?;
// let token = manager.get_valid_token()?; // refreshes it if it has expired

// --- Tool Annotations ---
let mut registry = ToolAnnotationRegistry::new();
registry.register("file_read", ToolAnnotations {
    read_only: true,
    destructive: false,
    idempotent: true,
    open_world: false,
});
registry.register("file_delete", ToolAnnotations {
    read_only: false,
    destructive: true,
    idempotent: true,
    open_world: false,
});

// Whether to ask the user is derived, not stored: destructive || open_world
if let Some(ann) = registry.get("file_delete") {
    if ann.needs_confirmation() {
        println!("This tool requires user confirmation before execution");
    }
}
assert!(!registry.needs_approval("file_read"));
assert!(registry.needs_approval("never_registered")); // unknown tools need approval

// Wrap a tool with its annotations (the default assumes the worst)
let tool = McpTool::new("web_search", "Search the web");
let annotated = AnnotatedTool::with_annotations(tool, ToolAnnotations::default());
assert!(annotated.annotations.needs_confirmation());
```

**Key types**: `StreamableHttpTransport`, `TransportMode`, `McpV2OAuthConfig`, `OAuthTokenManager`, `ToolAnnotations`, `ToolAnnotationRegistry`, `AnnotatedTool`

**Feature flag**: `tools`

---

## 106. OTel GenAI Semantic Conventions

**What**: Standardized telemetry following the OpenTelemetry GenAI semantic conventions. `GenAiAttributes` builds attribute sets with standard keys (`gen_ai.system`, `gen_ai.request.model`, `gen_ai.request.temperature`, token counts, finish reasons) for any LLM provider. `AgentTracer` creates hierarchical spans for multi-turn agent sessions: a root session span, child turn spans, and nested LLM call spans with full GenAI attributes. `PricingTable` holds per-model cost rates (the longest matching name wins, so `gpt-4o-mini` is not charged as `gpt-4o`), and `CostAttributor` tracks per-scope spend with budget enforcement and alerts. A model with no price in the table is refused with an error, not counted as free.

**Why**: Observability is critical in production. Standard OTel attributes mean your traces are compatible with any OTel-capable backend (Jaeger, Grafana Tempo, Datadog). Hierarchical agent tracing lets you see exactly which LLM call within which turn caused latency or errors. Cost attribution prevents runaway spend.

```rust
use ai_assistant::opentelemetry_integration::{
    GenAiAttributes, GenAiSystem,
    AgentTracer, SpanStatus,
    PricingTable, CostAttributor,
};

// --- GenAI Attributes ---
let attrs = GenAiAttributes::new(GenAiSystem::OpenAI, "gpt-4o")
    .with_temperature(0.7)
    .with_max_tokens(2048)
    .with_tokens(150, 350)
    .with_finish_reason("stop");

// Convert to OTel-compatible key-value pairs
let otel_attrs = attrs.to_attributes();
for (key, value) in &otel_attrs {
    println!("{}: {}", key, value);
    // gen_ai.system: openai
    // gen_ai.request.model: gpt-4o
    // gen_ai.usage.input_tokens: 150
    // gen_ai.usage.output_tokens: 350
}

// --- Hierarchical Agent Tracing ---
let mut tracer = AgentTracer::new();

// Start a session (root span)
let (trace_id, root_span) = tracer.start_session("research-agent");

// Start a turn within the session
let turn_span = tracer.start_turn(&trace_id, &root_span, 1);

// Start an LLM call within the turn
let llm_span = tracer.start_llm_call(&trace_id, &turn_span, &attrs);

// End spans when operations complete, saying how each one went
tracer.end_span(&trace_id, &llm_span, SpanStatus::Ok);
tracer.end_span(&trace_id, &turn_span, SpanStatus::Ok);
tracer.end_span(&trace_id, &root_span, SpanStatus::Ok);

// --- Cost Attribution with Budget Enforcement ---
let mut attributor = CostAttributor::new(PricingTable::with_defaults());
attributor.set_budget("project-alpha", 50.0); // $50 budget

// 1,000 input tokens at $0.0025 per 1k and 2,000 output tokens at $0.010 per 1k
let cost = attributor.attribute_cost("project-alpha", "gpt-4o", 1000, 2000)?;
assert!((cost - 0.0225).abs() < 1e-9);
println!("This call cost: ${:.4}", cost);
```

**Key types**: `GenAiAttributes`, `GenAiSystem`, `AgentTracer`, `AgentSpan`, `PricingTable`, `ModelPricing`, `CostAttributor`, `CostBudget`, `BudgetCheckResult`

**Feature flag**: always available (no feature gate required)

---

## 107. Conversation Patterns & Agent Handoffs

**What**: Six named multi-agent conversation patterns and first-class agent handoffs. Patterns: **Swarm** (agents pull from a shared task queue), **Debate** (agents argue, a judge synthesizes), **RoundRobin** (agents speak in order, output chains), **Sequential** (linear pipeline A->B->C), **NestedChat** (master agent triggers sub-conversations), **Broadcast** (input sent to all agents, all responses collected). A handoff records that one agent passes a conversation to another, with the context policy it asks for (Full, Summary, LastN, None). The manager holds no conversation, so it **transfers and summarizes nothing**: `transferred_messages` is what the policy asks for, for the caller to carry out. `detect_circular_handoff` says whether the same two agents just handed it the other way; `request_handoff` does not call it, because handing a conversation back is ordinary.

**Why**: Different multi-agent tasks call for different coordination topologies. A debate pattern works for adversarial fact-checking, round-robin for iterative refinement, broadcast for parallel brainstorming. Handoffs enable specialization: a general agent can route to domain experts, transferring exactly as much context as needed.

**Who speaks, and what says it (V544)**: the pattern decides who speaks, in what order and on what; a **responder** produces what each agent says. `with_llm(model, max_tokens)` asks any `LlmEnhancer`, with a prompt made of the agent's system prompt, its role, the subject, the last eight messages and what the turn is for (`pattern_prompt`); what other agents said goes in as data. `with_responder` takes any `Fn(&PatternTurn) -> Result<String, String>`. **Without a responder `run` returns `OrchestrationError::NoResponder`**, and a turn that cannot be answered ends the run with `ResponderFailed`, keeping what was said until then. Until V544 no pattern called a model: every "response" was a fixed sentence echoing its input, and the agents' system prompts were never read. That placeholder text still exists for tests and for seeing a pattern's shape, as `SimulatedResponder`, and has to be asked for by name.

What each agent is given: in a **debate** the judge does not argue, and decides on the whole transcript; in a **pipeline** each stage gets the output of the one before; in a **nested chat** the sub-agents get what the master delegated and the master gets their answers; in a **broadcast** no agent sees another's answer. How `TerminationCondition::Consensus` decides is in "Stopping a run", below.

```rust
use ai_assistant::multi_agent::{
    ConversationPattern, PatternRunner, PatternConfig, PatternAgent,
    HandoffManager, HandoffRequest, ContextTransferPolicy,
};
use std::sync::Arc;

// Any `LlmEnhancer`: a provider-backed one in an application.
let model: Arc<dyn ai_assistant::llm_enhance::LlmEnhancer> =
    Arc::new(ai_assistant::llm_enhance::MockLlm::new("..."));

// --- Debate Pattern ---
let config = PatternConfig::new()
    .with_max_rounds(2)
    .with_judge("judge-1");

let mut runner = PatternRunner::new(ConversationPattern::Debate, config)
    .with_llm(model.clone(), 300);
runner.add_agent(PatternAgent::new(
    "pro-1", "Proponent", "debater",
    "Argue in favor of the proposition.",
));
runner.add_agent(PatternAgent::new(
    "con-1", "Opponent", "debater",
    "Argue against the proposition.",
));
runner.add_agent(PatternAgent::new(
    "judge-1", "Judge", "judge",
    "Synthesize arguments and reach a verdict.",
));

let result = runner.run("Should AI systems be open-sourced?")?;
println!("Debate concluded after {} rounds", result.rounds_completed);
if let Some(verdict) = &result.final_output {
    println!("Verdict: {}", verdict);
}

// --- Broadcast Pattern ---
let config = PatternConfig::new().with_max_rounds(1);
let mut broadcast = PatternRunner::new(ConversationPattern::Broadcast, config)
    .with_llm(model, 300);
broadcast.add_agent(PatternAgent::new("a1", "Analyst", "analyst", "Analyze from a financial perspective."));
broadcast.add_agent(PatternAgent::new("a2", "Engineer", "engineer", "Analyze from a technical perspective."));
let result = broadcast.run("Evaluate this startup idea")?;
println!("Collected {} responses", result.messages.len());
let broadcast_messages = result.messages;

// --- Agent Handoffs ---
let mut mgr = HandoffManager::new();
mgr.register_agent(PatternAgent::new("general", "General Agent", "router", "Route to specialists."));
mgr.register_agent(PatternAgent::new("legal", "Legal Expert", "expert", "Answer legal questions."));

let request = HandoffRequest::new(
    "general", "legal",
    "User asked a legal question",
    ContextTransferPolicy::LastN(5),
);
// The conversation so far, and what of it the policy lets through. `Summary` needs a
// model in the last argument.
let said = &broadcast_messages;
let (result, context) = mgr.hand_off(request, said, None)?;
println!("{} takes over with {} messages", result.to_agent, context.len());
// Refuse a ping-pong yourself, if you want to:
if mgr.detect_circular_handoff("legal", "general") {
    println!("general just handed this to legal");
}
```

### Stopping a run

`max_rounds` always bounds a run. A `TerminationCondition` can end it sooner, checked after every round:

- `MaxRounds(n)` and `JudgeDecision` (the judge has spoken) need nothing else.
- `Consensus` holds when the last answers of the agents share at least 80% of their words (`CONSENSUS_WORD_OVERLAP`), whatever the case, the punctuation and the order, and what they do not share is neither a negation nor a number. That is words, not meaning: "yes, ship it" and "I agree, we should release" are not a consensus for it, and "A before B" and "B before A" are. When that matters, let a model decide: `runner.with_model_consensus(ModelConsensus::new(llm)?)`. `new` tries it with thirteen short cases and returns what it got wrong if it took one disagreement for agreement, because most small models do. Of the local ones measured on 2026-12-31, `qwen2.5-coder:14b` got 99 of 100 right with no false agreement, and `qwen2.5:14b-instruct` and `qwen3-coder:30b` had one; those of 1 to 8B are not to be trusted with it (the table is in the documentation of `ModelConsensus`). Anything else goes through `with_consensus_check`.
- `Custom(text)` is yours: `with_custom_termination` takes the function that decides it, and without one the condition never stops anything.

```rust
use ai_assistant::multi_agent::{
    ConversationPattern, PatternAgent, PatternConfig, PatternMessage, PatternRunner,
    SimulatedResponder, TerminationCondition,
};
use std::sync::Arc;

let config = PatternConfig::new()
    .with_max_rounds(10) // the bound, whatever the condition says
    .with_termination(TerminationCondition::Custom("an agent wrote DONE".to_string()));

let mut runner = PatternRunner::new(ConversationPattern::RoundRobin, config)
    .with_responder(Arc::new(SimulatedResponder)) // your model goes here: `with_llm`
    .with_custom_termination(|_condition: &str, said: &[PatternMessage], _rounds| {
        said.iter().any(|m| m.content.contains("DONE"))
    });
runner.add_agent(PatternAgent::new("a", "Alice", "writer", "Write the draft."));
runner.add_agent(PatternAgent::new("b", "Bob", "critic", "Say DONE when it is good."));

let result = runner.run("the release notes")?;
println!("{} rounds, stopped by {}", result.rounds_completed, result.terminated_by);
```

### Measured against a real model (2026-12-29)

Until V561 the patterns had only been run against test doubles. On 2026-12-29 the six were run through `PatternRunner::with_llm` with a local model (Bonsai 27B at Q1_0 on llama.cpp, on a GPU, reasoning off), each agent with a one-line system prompt that asked for three sentences at most. Twice: before and after the two fixes below. 22 model calls and 22 seconds per run.

| Pattern | Set-up | Calls | What came out |
|---------|--------|-------|---------------|
| Debate | 2 debaters and a judge, 2 rounds | 5 | Four arguments that answer each other, then a decision that picks a side |
| Swarm | 2 workers, 3 tasks | 3 | One right answer per task (Paris, 391, Au). `final_output` was the last task's answer only; since 2026-12-31 it has them all, each under its task |
| RoundRobin | planner and critic, 2 rounds | 4 | The second-round plan answers the first-round criticism |
| Sequential | extract, translate, title | 3 | Facts, then the facts in Spanish, then a title |
| NestedChat | a lead and 2 specialists | 4 | See below |
| Broadcast | 3 agents | 3 | Three independent answers. `final_output` was a count ("3 agents responded"); since 2026-12-31 it has every answer under its agent, and is still not a synthesis |

All six ran to the end. Two things were wrong, and both were the library's and not the model's:

- **The lead of a NestedChat was not told who it leads.** It delegated to a "backend architect" that did not exist, and the performance specialist, handed a text about security, answered about security. The delegating turn now lists the sub-agents by name and role (`PatternTurn::team`), and a sub-agent is told to do its own part. Measured again, the lead addressed both specialists and the performance one answered about pagination.
- **A model may hand its answer back inside the fence the prompt puts around data** (`` ```user_content ``). The translating stage did, and the next stage received a fence inside a fence. `LlmPatternResponder` now removes that fence from an answer that starts with it (`llm_enhance::strip_echoed_wrap`). It did not happen in the second run, so this fix rests on the first run and on its test, not on a before-and-after.

What this is not: a benchmark. It is one model, one run per pattern and prompts of one line, read by eye. It says the patterns are wired to a model and that a turn receives what its role needs; it says nothing about how good a debate or a plan is. And the `max_tokens` given to `with_llm` only binds if the `LlmEnhancer` honours it: `SelfChatEnhancer`, the one used here, ignores it, so the length of an answer was bounded by the prompt alone.

What was left out was run on 2027-01-01 with Ollama, `qwen2.5:14b-instruct` and `llama3.1:8b`, once each and read by eye:

- **`Consensus`**. Two agents asked to choose between Git and Subversion both said Git in the first round. By words that was never a consensus and the run went on to `max_rounds`; with `ModelConsensus` it stopped in the first. `llama3.1:8b` was refused as the judge, with three false agreements in nine.
- **`Custom`**. A writer and a critic that says APPROVED stopped when it did, in two rounds and in three.
- **Handoff with `Summary`**. Of seven facts of a complaint, one model lost the order number and the other the amount. The prompt now asks for names, identifiers, amounts and dates to be kept, and both kept the seven.
- **The critic of `self-correction`**. An agent had to start a server on a port that only a log tells. The critic suggested tools that did not exist, so the loop now tells it which ones there are. Whether it helps is not clear: of twelve tries without it and with it, `qwen2.5:14b-instruct` went from 1 to 6 solved, `qwen2.5-coder:14b` from 6 to 3 and `llama3.1:8b` from 2 to none.

**Key types**: `ConversationPattern`, `PatternRunner`, `PatternConfig`, `PatternAgent`, `PatternResult`, `PatternResponder`, `PatternTurn`, `TurnKind`, `LlmPatternResponder`, `SimulatedResponder`, `TerminationCondition`, `HandoffManager`, `HandoffRequest`, `HandoffResult`, `ContextTransferPolicy`

**Feature flag**: `multi-agent`

---

## 108. Durable Execution

**What**: Workflows of the event-driven engine (Section 92) that survive their process. The `DurableExecutor` writes where the workflow is after each step, before it starts the next; after a crash, `resume` goes on from there, in the same process or in another.

**Why**: Long-running agent workflows (multi-step research, code generation pipelines) must survive interruptions. Without durable execution, a crash means restarting from scratch.

```rust
use ai_assistant::event_workflow::{
    DurableBackend, DurableConfig, DurableExecutor, RecoveryManager, RetentionPolicy, SimpleEvent,
    WorkflowEvent, WorkflowGraph, WorkflowNode, WorkflowRunner, WorkflowState,
};
use serde_json::json;

// Two steps. The same function builds the graph in the process that starts the
// execution and in the one that resumes it: handlers are code, and are not saved.
fn pipeline() -> WorkflowRunner {
    let mut graph = WorkflowGraph::new("start");
    graph.add_node(WorkflowNode {
        id: "fetch".to_string(),
        name: "Fetch".to_string(),
        handler: Box::new(|_payload, state| {
            state.set("pages", json!(12));
            Ok(vec![SimpleEvent::new("fetched", json!({})).to_json()])
        }),
        input_type: "start".to_string(),
        output_types: vec!["fetched".to_string()],
        timeout_ms: None,
    });
    graph.add_node(WorkflowNode {
        id: "report".to_string(),
        name: "Report".to_string(),
        handler: Box::new(|_payload, state| {
            state.set("done", json!(true));
            Ok(vec![]) // no follow-up events: the workflow ends here
        }),
        input_type: "fetched".to_string(),
        output_types: vec![],
        timeout_ms: None,
    });
    WorkflowRunner::new(graph)
}

// JSON files in a folder. `Sqlite(path)` keeps them in a database instead.
let folder = std::env::temp_dir().join("guide-durable-execution");
let config = DurableConfig::default()
    .with_backend(DurableBackend::File(folder))
    .with_retention_policy(RetentionPolicy::KeepLast(3));

let mut executor = DurableExecutor::open(pipeline(), config.clone())?;
let state = executor.execute(WorkflowState::new())?;
assert_eq!(state.step_count, 2);

// When the program starts: what did not end the last time, and go on with it
let recovery = RecoveryManager::new(config.backend.open()?);
for id in recovery.interrupted()? {
    let state = DurableExecutor::open(pipeline(), config.clone())?.resume(&id)?;
    println!("{id} ended after {} steps", state.step_count);
}

// The store keeps the executions that ended too, until you clean them up
recovery.cleanup(executor.get_execution_id())?;
```

What to know before relying on it:

- **A step can run twice.** The one that was under way when the process died starts again. What a handler does outside the workflow's state (send an email, charge a card) has to bear it: check first, or use a key that makes the second time do nothing.
- **A failure is resumable too.** If a handler returns an error, `execute` returns `WorkflowError::NodeFailed` and `resume` tries that step again.
- **`interrupted` cannot tell a dead execution from one that is running** in another process, and nothing stops two processes from resuming the same one.
- **Checkpoints are plain text**, with everything the handlers put in the state.
- The retention policy deletes from the store as well, but never the latest checkpoint of an execution that has not ended.
- A `Checkpointer` of your own works through `DurableExecutor::new`. Implement `delete` and `workflows` if you want retention, `cleanup` and `interrupted`: without them those return an error.

**Key types**: `DurableExecutor`, `DurableConfig`, `DurableBackend`, `DurableCheckpoint`, `RetentionPolicy`, `RecoveryManager`, `Checkpointer`, `FileCheckpointer`, `SqliteCheckpointer` (with SQLite in the build), `InMemoryCheckpointer`

**Feature flag**: `workflows`

---

## 109. Declarative Agent Definitions

**What**: Define agents in JSON or TOML files instead of code, and load them at runtime. (The TOML reader covers tables, arrays of tables, strings, numbers, booleans and one-line arrays; not inline tables, multi-line strings or dates.) An `AgentDefinition` specifies the agent's name, role, model, system prompt, tools, memory configuration, and guardrails. The `AgentDefinitionLoader` parses and validates these files, returning structured types ready to instantiate agents. Validation checks field presence, value ranges (temperature 0.0-2.0), and known enums (roles, autonomy levels, memory types), producing warnings and errors with severity levels.

**Why**: Configuration-driven agent definitions let non-developers (product managers, domain experts) customize agent behavior without touching Rust code. They also enable dynamic reconfiguration and A/B testing of agent personalities.

```rust
use ai_assistant::agent_definition::{
    AgentDefinition, AgentDefinitionLoader, AgentSpec, ToolRef,
    GuardrailSpec,
};

// Load from a JSON string
let json = r#"{
    "agent": {
        "name": "research_assistant",
        "role": "Analyst",
        "model": "openai/gpt-4o",
        "system_prompt": "You are a helpful research assistant.",
        "temperature": 0.7,
        "max_tokens": 4096
    },
    "tools": [
        { "name": "web_search", "needs_approval": false },
        { "name": "file_write", "needs_approval": true, "timeout_ms": 30000 }
    ],
    "guardrails": {
        "max_tokens_per_response": 2000,
        "block_pii": true,
        "max_turns": 50,
        "require_approval_for_destructive": true
    },
    "metadata": {
        "author": "Lander",
        "version": "1.0"
    }
}"#;

let definition: AgentDefinition = AgentDefinitionLoader::from_json(json)?;
println!("Agent: {}", definition.agent.name);
println!("Model: {:?}", definition.agent.model);
println!("Tools: {}", definition.tools.len());
assert_eq!(definition.agent.name, "research_assistant");
assert_eq!(definition.tools.len(), 2);

// Validate the definition
let findings = AgentDefinitionLoader::validate(&definition)?;
for finding in &findings {
    println!("[{:?}] {}: {}", finding.severity, finding.field, finding.message);
}
assert!(findings.is_empty());

// Load from a file (.json or .toml, chosen by the extension)
// let def = AgentDefinitionLoader::from_file("agents/research.json")?;

// Access individual specs
if let Some(ref guardrails) = definition.guardrails {
    println!("PII blocking: {}", guardrails.block_pii);
}
```

**Key types**: `AgentDefinition`, `AgentDefinitionLoader`, `AgentSpec`, `ToolRef`, `MemorySpec`, `GuardrailSpec`, `ValidationWarning`, `WarningSeverity`

**Feature flag**: always available (no feature gate required)

---

## 110. Constrained Decoding

**What**: Grammar-guided generation using the GBNF format (GGML BNF, used by llama.cpp). Grammars are built programmatically with `GrammarBuilder` or compiled from JSON Schema via `SchemaToGrammar`. The `StreamingValidator` takes the JSON Schema (not a grammar) and is fed the output as it arrives. While an object or an array is incomplete it only checks that the brackets make sense; anything of the schema that is not kept is reported when the JSON closes.

**Why**: Free-form LLM output is unreliable for structured tasks (JSON APIs, SQL queries, function calls). Grammar constraints guarantee syntactic validity at the decoding level, eliminating the retry loop of "generate, validate, retry if malformed."

```rust
use ai_assistant::constrained_decoding::{
    Grammar, GrammarAlternative, GrammarBuilder, GrammarElement, GrammarRule, RepeatKind,
    SchemaToGrammar, StreamingValidator, ValidationState,
};

// --- Build a grammar programmatically ---
let lit = |s: &str| GrammarElement::Literal(s.to_string());
let rule = |s: &str| GrammarElement::RuleRef(s.to_string());
let mut builder = GrammarBuilder::new("root");

// root ::= "{" ws "\"name\"" ws ":" ws string ws "}"
let mut root = GrammarRule::new("root");
root.alternatives.push(GrammarAlternative {
    elements: vec![
        lit("{"),
        rule("ws"),
        lit("\"name\""),
        rule("ws"),
        lit(":"),
        rule("ws"),
        rule("string"),
        rule("ws"),
        lit("}"),
    ],
});
builder.add_rule(root);

// ws ::= [ \t\n]*
let mut ws = GrammarRule::new("ws");
ws.alternatives.push(GrammarAlternative {
    elements: vec![GrammarElement::Repeat(
        Box::new(GrammarElement::CharSet(vec![' ', '\t', '\n'])),
        RepeatKind::ZeroOrMore,
    )],
});
builder.add_rule(ws);

// string ::= "\"" [^\"]* "\""
let mut string = GrammarRule::new("string");
string.alternatives.push(GrammarAlternative {
    elements: vec![
        lit("\""),
        GrammarElement::Repeat(
            Box::new(GrammarElement::NegatedCharSet(vec!['"'])),
            RepeatKind::ZeroOrMore,
        ),
        lit("\""),
    ],
});
builder.add_rule(string);

let grammar: Grammar = builder.build();
let gbnf_text = grammar.to_gbnf();
println!("GBNF:\n{}", gbnf_text);
assert_eq!(
    gbnf_text.lines().next(),
    Some(r#"root ::= "{" ws "\"name\"" ws ":" ws string ws "}""#)
);
assert_eq!(gbnf_text.lines().count(), 3);

// --- Compile a grammar from JSON Schema ---
let schema = serde_json::json!({
    "type": "object",
    "properties": {
        "name": { "type": "string" },
        "age": { "type": "integer" },
        "active": { "type": "boolean" }
    },
    "required": ["name", "age"]
});

let compiled_grammar = SchemaToGrammar::compile(&schema)?;
assert_eq!(compiled_grammar.root_rule, "root");
println!("Compiled grammar has {} rules", compiled_grammar.rules.len());

// --- Streaming validation ---
// The validator takes the JSON Schema, not the grammar
let mut validator = StreamingValidator::new(schema);
// Feed tokens as they arrive from the LLM (fixed pieces here)
assert!(matches!(validator.feed_token("{"), ValidationState::Partial { .. }));
assert!(matches!(
    validator.feed_token("\"name\": \"Ada\", "),
    ValidationState::Partial { .. }
));
assert_eq!(validator.feed_token("\"age\": 36}"), ValidationState::Complete);
```

**What of a schema is kept**: `type` (one or several), `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum` (and the exclusive ones, for integers), `enum`, `const`, `anyOf`, `oneOf` (as `anyOf`: a grammar cannot tell that only one fits) and `$ref` inside the document, also to itself. What a grammar cannot hold a model to --- `pattern`, `multipleOf`, `uniqueItems`, `not`, several `allOf`, limits with decimals --- is an error of `compile` that names it, never a schema half kept. `StreamingValidator` does check those, once the value is whole. `format` is a note and nobody checks it.

The properties are written in order, the required ones first, and where some are declared no other is added.

**Measured** (2027-01-01, llama.cpp with TinyLlama 1.1B Q2_K, 8 answers for each of 10 schemas): 74 of 80 fit their schema. The other 6 were one schema with a text without `maxLength`, where the model repeated digits until its tokens ran out; with a limit of 20, all 80 fit. **A grammar does not make a model finish**, so give texts and lists a limit. Kobold.cpp and text-generation-webui are sent the same grammar and have not been tried.

**Key types**: `Grammar`, `GrammarRule`, `GrammarAlternative`, `GrammarElement`, `RepeatKind`, `GrammarBuilder`, `SchemaToGrammar`, `StreamingValidator`

**Feature flag**: `constrained-decoding`

---

## 111. Memory Evolution (v5)

**What**: Three enhancements to the advanced memory system (Section 95). `EnhancedConsolidator` extracts semantic facts (subject-predicate-object triples) from episodic memories using pattern-based and keyword extractors, storing them in a deduplicated `FactStore`. `TemporalGraph` is a directed graph of typed edges between episodes (before, after, causes, enabled by, co-occurs): it follows causal chains forward and answers what caused, followed, preceded or co-occurred with an episode. Edges are added by hand or inferred from episodes' timestamps and shared keywords. It has no query by time range. Procedures learn from execution feedback in the `ProceduralStore` itself (V541): each outcome moves a count kept per procedure **and model**, a procedure is offered while there is still doubt that it works, and one that fails without doubt is archived for that model --- kept, with the reason, never deleted and never rewritten on its own. Until V541 a separate `ProcedureEvolver` received every outcome and was never run, and this section said it "mutated" procedures, which nothing did.

**Why**: Raw episodic memory grows without bound and lacks structure. Consolidation extracts reusable knowledge (facts, causal patterns, procedures) that agents can leverage for better reasoning. Temporal graphs answer "what caused X?" questions. Procedure evolution enables self-improving agents.

```rust
use ai_assistant::advanced_memory::{
    EpisodicStore, Episode,
    EnhancedConsolidator, ConsolidationSchedule,
    TemporalEdge, TemporalEdgeType, TemporalGraph, TemporalQuery, TemporalQueryType,
    ProceduralStore, Procedure, ProcedureFeedback, FeedbackOutcome,
};

// --- Enhanced Consolidation ---
let mut consolidator = EnhancedConsolidator::new(ConsolidationSchedule::EveryNEpisodes(10));

// After accumulating episodes, run the extractors you added over them:
// consolidator.add_extractor(Box::new(my_extractor));
// let result = consolidator.consolidate(&episodes);   // facts_extracted, facts_new, facts_merged
// for fact in consolidator.get_facts().find_by_subject("Rust") {
//     println!("{} {} {}", fact.subject, fact.predicate, fact.object);
// }

// --- Temporal Memory Graph ---
let mut graph = TemporalGraph::new();

// Edges between episode ids. `auto_link_temporal` and `auto_detect_causal`
// infer them from episodes instead.
let causes = |from: &str, to: &str| TemporalEdge {
    from_episode_id: from.to_string(),
    to_episode_id: to.to_string(),
    edge_type: TemporalEdgeType::Causes,
    confidence: 0.9,
    created_at: chrono::Utc::now(),
};
graph.add_edge(causes("bug-reported", "logs-read"));
graph.add_edge(causes("logs-read", "root-cause-found"));
graph.add_edge(causes("root-cause-found", "fix-deployed"));

// What a given episode led to, in order (the start is not included)
let chain = graph.get_causal_chain("bug-reported");
assert_eq!(chain, vec!["logs-read", "root-cause-found", "fix-deployed"]);

// What caused an episode, one step back
let why = graph.query_temporal(&TemporalQuery::new(TemporalQueryType::WhatCaused, "fix-deployed"));
assert_eq!(why, vec!["root-cause-found"]);

// --- Procedures that learn from outcomes (V541) ---
let mut store = ProceduralStore::new(50);
store.add(Procedure {
    id: "proc-1".to_string(),
    name: "Deploy".to_string(),
    condition: "deploy rust".to_string(),
    steps: vec!["cargo test".to_string(), "cargo build --release".to_string()],
    confidence: 0.8, // initial confidence, kept as if it were two uses
    ..Default::default()
});
store.record(
    ProcedureFeedback::new("proc-1", FeedbackOutcome::Partial { score: 0.7 })
        .with_model("Ollama/qwen2.5:7b".to_string()),
)?;
let offered = store.find_applicable("deploy the rust app", Some("Ollama/qwen2.5:7b"), 5);
let history = store.history("proc-1"); // outcomes, archives, restores
```

**Key types**: `EnhancedConsolidator`, `ConsolidationSchedule`, `SemanticFact`, `FactStore`, `TemporalGraph`, `ProceduralStore`, `ProcedureFeedback`, `FeedbackOutcome`

**Feature flag**: `advanced-memory`

---

## 112. Streaming Guardrails

**What**: Real-time content filtering for streaming LLM responses. The `StreamingGuardrailPipeline` accumulates the stream and runs its `StreamingGuard` implementations over it -- not on every chunk: the first evaluation waits for `min_buffer_size` words (10 by default) and after that the guards run every `eval_interval` chunks (5 by default). Half of `max_buffer_size` arriving without a look forces one, and `finish()` looks at what is left when the stream ends: call it, or a short stream is never evaluated. `was_evaluated` in the result says whether the guards have looked: a program that must not show anything unseen keeps the chunk until they have, as the servers of this crate do. Set both to 1 to check every chunk. Four actions are possible: `Pass`, `Flag` (log but continue), `Pause` (temporarily halt), or `Block` (stop the stream). A guard of yours that needs more words than that says so with `min_buffer_tokens()`; until it has looked, `was_evaluated` is `false`. Built-in guards include `StreamingPiiGuard` (flags email addresses, phone and card numbers, and blocks what looks like an SSN), `StreamingToxicityGuard` (keyword blocklist), and `StreamingPatternGuard` (blocked substrings, matched without regard to case; it is not a regex). The pipeline tracks metrics (total chunks, flags, pauses, blocks) and supports configurable window sizes for accumulated context.

**Why**: Traditional guardrails run on complete responses, but streaming responses are delivered token-by-token. By the time you see the complete response, the user has already seen potentially harmful content. Streaming guardrails catch issues in real time, allowing immediate intervention.

```rust
use ai_assistant::guardrail_pipeline::{
    StreamGuardAction, StreamingGuardrailConfig, StreamingGuardrailPipeline, StreamingPatternGuard,
    StreamingPiiGuard, StreamingToxicityGuard,
};

// Configure the streaming pipeline. By default the guards first run when 10 words
// have accumulated and then every 5 chunks: here, on every chunk.
let config = StreamingGuardrailConfig::default()
    .with_min_buffer_size(1) // words accumulated before the first evaluation
    .with_eval_interval(1) // chunks between evaluations
    .with_max_buffer_size(10_000); // bytes of context kept (the tail)

let mut pipeline = StreamingGuardrailPipeline::with_config(config)
    .add_guard(Box::new(StreamingPiiGuard))
    .add_guard(Box::new(StreamingToxicityGuard::new(
        vec!["harmful".to_string(), "dangerous".to_string()],
    )))
    .add_guard(Box::new(StreamingPatternGuard::new(
        vec!["password:".to_string()], // a substring, matched without regard to case
    )));

// Process streaming chunks as they arrive from the LLM
let chunks = vec!["Hello, ", "my email is ", "user@example.com", " and I need help."];
for chunk in chunks {
    let result = pipeline.process_chunk(chunk);
    match result.action {
        StreamGuardAction::Pass => {
            // Safe to forward to user
            print!("{}", chunk);
        }
        StreamGuardAction::Flag(reason) => {
            // Log but continue streaming
            eprintln!("[FLAG] {}", reason);
            print!("{}", chunk);
        }
        StreamGuardAction::Pause => {
            // Temporarily halt stream for review
            eprintln!("[PAUSE] Stream paused for review");
        }
        StreamGuardAction::Block(reason) => {
            // Stop the stream immediately
            eprintln!("[BLOCK] {}", reason);
            break;
        }
        _ => {} // StreamGuardAction is #[non_exhaustive]
    }
}

// Check pipeline metrics: the e-mail stays in the buffer, so the chunk after it
// is flagged too
let metrics = pipeline.get_metrics();
assert_eq!((metrics.chunks_received, metrics.flags, metrics.pauses, metrics.blocks), (4, 2, 0, 0));
println!(
    "Processed {} chunks: {} flags, {} pauses, {} blocks",
    metrics.chunks_received, metrics.flags, metrics.pauses, metrics.blocks
);

// Reset for a new stream
pipeline.reset();
```

**Key types**: `StreamingGuardrailPipeline`, `StreamingGuardrailConfig`, `StreamingGuard` (trait), `StreamGuardAction`, `StreamingPiiGuard`, `StreamingToxicityGuard`, `StreamingPatternGuard`, `StreamingGuardrailMetrics`

**Feature flag**: `security`

---

## 113. MCP Spec Completeness (Elicitation, Audio, Batching, Completions)

**What**: Types and helpers for four parts of the MCP specification. They are building blocks: this crate's own MCP server and client do not use them yet, so a server built with it does not answer elicitation, batches or completions until you connect them. `ElicitRequest`/`ElicitResponse` enable tool implementations to request structured user input mid-execution (forms with text, number, boolean, select and file fields; `required` is information for whoever fills the form, nothing checks it). `AudioContent` adds audio as a first-class MCP content type alongside text and image, carrying base64-encoded audio with MIME type and optional transcription. `BatchExecutor` packages several JSON-RPC requests, checks the size limit and matches the responses by id; sending them is yours. `CompletionProvider` is a trait for server-side autocompletions; the implementation included returns the values that start with what was typed.

**Why**: Real-world MCP deployments need interactive tools that ask follow-up questions, multi-modal content beyond text and images, efficient batching to reduce latency for chatty protocols, and IDE-quality completions for discoverability.

```rust
use ai_assistant::mcp_protocol::{
    AudioContent, AutoAcceptHandler, BatchExecutor, BatchRequest, CompletionProvider,
    CompletionRefType, CompletionRequest, CompletionResult, ElicitAction, ElicitFieldSchema,
    ElicitFieldType, ElicitRequest, ElicitResponse, ElicitationHandler, JsonRpcRequest,
    JsonRpcResponse, McpContent, StaticCompletionProvider,
};

// --- Elicitation: ask the user for structured input during tool execution ---
let request = ElicitRequest {
    request_id: "deploy-1".to_string(),
    message: "Confirm deployment parameters".to_string(),
    fields: vec![
        ElicitFieldSchema {
            field_name: "environment".to_string(),
            field_type: ElicitFieldType::Select {
                options: vec!["staging".into(), "production".into()],
            },
            description: "Where to deploy".to_string(),
            required: true,
            default_value: Some(serde_json::json!("staging")),
        },
        ElicitFieldSchema {
            field_name: "dry_run".to_string(),
            field_type: ElicitFieldType::Boolean,
            description: "Run without applying changes".to_string(),
            required: false,
            default_value: None,
        },
    ],
    timeout_ms: None,
};

// A host answers through an ElicitationHandler. The one the crate ships asks
// nobody: it accepts and fills in each field that has a default.
let response: ElicitResponse = AutoAcceptHandler::new().handle_elicitation(&request);
assert_eq!(response.action, ElicitAction::Accept);
assert_eq!(response.values.get("environment"), Some(&serde_json::json!("staging")));
assert!(!response.values.contains_key("dry_run"));

// --- Audio content in MCP messages ---
let audio = AudioContent {
    data: "<base64-encoded-audio-data>".to_string(),
    mime_type: "audio/wav".to_string(),
    transcript: Some("Hello, world!".to_string()),
    duration_ms: None,
};
let wire = serde_json::to_value(McpContent::Audio { audio })?;
assert_eq!(wire["type"], "audio");
assert_eq!(wire["audio"]["mimeType"], "audio/wav");
assert_eq!(wire["audio"]["transcript"], "Hello, world!");

// --- Batching: several JSON-RPC calls travel as one batch ---
// BatchExecutor runs nothing. It packages the requests, checks the size limit
// and matches the responses you got back to the batch by id.
let executor = BatchExecutor::with_defaults();
let batch: BatchRequest = executor.create_batch(vec![
    JsonRpcRequest::new(serde_json::json!(1), "tools/call").with_params(
        serde_json::json!({"name": "read_file", "arguments": {"path": "/tmp/a.txt"}}),
    ),
    JsonRpcRequest::new(serde_json::json!(2), "tools/call").with_params(
        serde_json::json!({"name": "read_file", "arguments": {"path": "/tmp/b.txt"}}),
    ),
]);
executor.validate_batch(&batch)?;

// Stand-in for what the server answered
let responses = vec![
    JsonRpcResponse::success(serde_json::json!(1), serde_json::json!({"text": "a"})),
    JsonRpcResponse::success(serde_json::json!(2), serde_json::json!({"text": "b"})),
];
let results = executor.correlate_responses(&batch, responses);
assert_eq!(results.responses.len(), 2);
assert_eq!(results.errors, 0);

// --- Completions: server-side autocompletions ---
// CompletionProvider is a trait; this implementation completes from fixed lists
let mut provider = StaticCompletionProvider::new();
provider.add_values(
    "lang".to_string(),
    vec!["rust".to_string(), "ruby".to_string(), "python".to_string()],
);
let result: CompletionResult = provider.complete(&CompletionRequest {
    ref_type: CompletionRefType::PromptName("code_review".to_string()),
    argument_name: "lang".to_string(),
    partial_value: "rus".to_string(),
});
assert_eq!(result.suggestions.len(), 1);
assert_eq!(result.suggestions[0].value, "rust");
```

**Key types**: `ElicitRequest`, `ElicitFieldSchema`, `ElicitFieldType`, `ElicitResponse`, `ElicitAction`, `AudioContent`, `BatchExecutor`, `BatchRequest`, `CompletionProvider`, `CompletionRequest`, `CompletionResult`

**Feature flag**: `tools`

---

## 114. Remote MCP Client

**What**: Connects to external MCP servers over HTTP/SSE, enabling your agent to consume tools hosted by third-party services. `RemoteMcpClient` manages the lifecycle of a single server connection using `McpClientConfig` (url, auth, timeout, retries); it is synchronous, and a server that cannot be reached is an error of `connect`. For a test or a demo without a server, `connect_simulated()` starts a session that talks to nobody: tool calls echo their arguments and `is_simulated()` says so. `RemoteToolRegistry` connects the servers you add, lists their tools as `RemoteTool` values and tells you which server owns a tool; it does not call tools itself, so calls go through a `RemoteMcpClient`. `McpClientPool` keeps named configurations and connects each one lazily on first use, up to a maximum number of connections; you pick the server by name, and there is no shared tool namespace or automatic reconnection.

**Why**: MCP's value increases with interoperability. While the existing MCP support (Sections 61, 105) focuses on hosting a server, production agents also need to be MCP *clients* -- calling tools on remote servers for web search, database access, or third-party integrations without reimplementing each tool locally.

```rust
use std::collections::HashMap;
use ai_assistant::mcp_client::{
    McpClientAuth, McpClientConfig, McpClientPool,
    RemoteMcpClient, RemoteToolRegistry, ToolResultContent,
};

// --- Connect to a single remote MCP server ---
// `McpClientConfig` is #[non_exhaustive]: start from the default and use the setters.
let config = McpClientConfig::default()
    .with_url("https://tools.example.com/mcp".to_string())
    .with_auth(McpClientAuth::BearerToken("sk-abc123".to_string()))
    .with_timeout_ms(30_000);
let mut client = RemoteMcpClient::new(config);
client.connect()?; // a server that cannot be reached is an error

// --- Discover and call remote tools ---
for tool in client.list_tools()? {
    println!("Remote tool: {} - {}", tool.name, tool.description);
}
let mut args = HashMap::new();
args.insert("query".to_string(), serde_json::json!("Rust MCP"));
let result = client.call_tool("web_search", &args)?;
for block in &result.content {
    if let ToolResultContent::Text { text } = block {
        println!("{}", text);
    }
}

// --- Registry: which server owns which tool ---
let mut registry = RemoteToolRegistry::new();
registry.add_server("search".to_string(), client);
let total = registry.discover_all()?; // connects whoever is not connected yet
if let Some((server, tool)) = registry.find_tool("web_search") {
    println!("{} is served by {} ({} tools indexed)", tool.name, server, total);
}

// --- Pool: connect lazily to several servers ---
let mut pool = McpClientPool::new(4); // at most 4 open connections
pool.register(
    "search".to_string(),
    McpClientConfig::default().with_url("https://search.example.com/mcp".to_string()),
);
pool.register(
    "database".to_string(),
    McpClientConfig::default().with_url("https://db.example.com/mcp".to_string()),
);

// Pick the server by name: the pool connects on first use and reuses the client
let search = pool.get_or_connect("search")?;
let hits = search.call_tool("web_search", &args)?;
println!("{} content blocks", hits.content.len());
```

**Key types**: `RemoteMcpClient`, `McpClientConfig`, `McpClientAuth`, `RemoteToolRegistry`, `RemoteTool`, `ToolResultContent`, `McpClientPool`

**Feature flag**: `tools`

---

## 115. Human-in-the-Loop (HITL)

**What**: Adds approval gates, confidence-based escalation, interactive corrections, and declarative policies for human oversight of agent actions. `HitlApprovalGate` is the core trait; its implementations include `CallbackApprovalGate` (invokes a user-supplied closure for each action) and `AutoApproveGate` (approves everything, for testing). `ConfidenceEstimator` combines the confidence signals you give it into one number, and `EscalationEvaluator` says what to do with it (continue, ask for approval...); acting on that is yours. `CorrectionHistory` records human corrections so the agent can learn from feedback. `PolicyEngine` + `PolicyLoader` load declarative policies from JSON text defining which actions require approval, auto-approve, or auto-deny based on action type, risk level, and context.

**Why**: Autonomous agents need guardrails. Human-in-the-loop patterns let you deploy agents that handle routine tasks independently while escalating high-risk or uncertain decisions to a human reviewer. Declarative policies decouple safety rules from code, making them auditable and easy to update without redeployment.

```rust
use ai_assistant::hitl::{
    ApprovalDecision, ApprovalPolicy, ApprovalRequest, AutoApproveGate, CallbackApprovalGate,
    ConfidenceEstimator, ConfidenceSignal, Correction, CorrectionHistory, CorrectionType,
    EscalationAction, EscalationEvaluator, EscalationPolicy, EscalationThreshold,
    EscalationTrigger, HitlApprovalGate, ImpactLevel, PolicyAction, PolicyCondition, PolicyEngine,
    PolicyLoader, PolicyRule, WeightedAverageEstimator,
};
use std::collections::HashMap;

// --- Callback-based approval gate ---
let gate = CallbackApprovalGate::new("console", |request: &ApprovalRequest| {
    // In production, this would prompt a human via UI/Slack/email
    println!("Action: {} | Impact: {:?}", request.context, request.estimated_impact);
    if request.estimated_impact >= ImpactLevel::High {
        ApprovalDecision::Deny { reason: "Too risky without human review".into() }
    } else {
        ApprovalDecision::Approve
    }
});

let request = ApprovalRequest::new(
    "req-1",
    "delete_table",
    HashMap::from([("table".to_string(), serde_json::json!("users"))]),
    "agent-1",
    "Delete production database table",
    ImpactLevel::Critical,
);
let decision = gate.request_approval(&request)?;
assert_eq!(
    decision,
    ApprovalDecision::Deny { reason: "Too risky without human review".into() }
);

// --- Auto-approve gate for testing ---
assert_eq!(AutoApproveGate.request_approval(&request)?, ApprovalDecision::Approve);

// --- Confidence-based escalation ---
// The signals are yours; the estimator combines them into one number
let confidence = WeightedAverageEstimator.estimate(&[
    ConfidenceSignal { source: "model".into(), value: 0.4, weight: 2.0 },
    ConfidenceSignal { source: "retrieval".into(), value: 0.7, weight: 1.0 },
]);
let escalation = EscalationEvaluator::new(EscalationPolicy {
    thresholds: vec![EscalationThreshold {
        trigger: EscalationTrigger::ConfidenceBelow(0.6),
        action: EscalationAction::RequestApproval,
    }],
    default_action: EscalationAction::Continue,
});
// It says what to do; doing it (routing to a human reviewer) is yours
assert_eq!(escalation.evaluate(confidence), EscalationAction::RequestApproval);

// --- Correction history ---
let mut history = CorrectionHistory::new(100); // keeps the last 100
history.add(Correction::new(
    "fix-1",
    CorrectionType::ReplaceOutput { new_output: "Sent email to correct recipient".into() },
    "Agent confused similar names",
));
assert_eq!(history.pending().len(), 1); // until mark_applied("fix-1")

// --- Declarative policy engine ---
let policy = ApprovalPolicy {
    name: "safety".to_string(),
    rules: vec![
        PolicyRule {
            name: "deletes need a person".to_string(),
            condition: PolicyCondition::ToolNamePattern("delete_".into()), // contains, not a glob
            action: PolicyAction::RequireHumanApproval,
            priority: 10, // the highest priority that matches wins
        },
        PolicyRule {
            name: "reads are free".to_string(),
            condition: PolicyCondition::ToolNamePattern("read_".into()),
            action: PolicyAction::AutoApprove,
            priority: 5,
        },
    ],
    default_action: PolicyAction::RequireHumanApproval,
};

// A policy travels as JSON text: read the file yourself and give the loader its content
let json = PolicyLoader::to_json(&policy)?;
let mut engine = PolicyEngine::new();
engine.add_policy(PolicyLoader::from_json(&json)?);

assert_eq!(engine.evaluate(&request), PolicyAction::RequireHumanApproval);
```

**Key types**: `HitlApprovalGate` (trait), `CallbackApprovalGate`, `AutoApproveGate`, `ApprovalRequest`, `ApprovalDecision`, `ConfidenceEstimator`, `ConfidenceConfig`, `CorrectionHistory`, `Correction`, `PolicyEngine`, `PolicyLoader`, `PolicyRule`, `PolicyAction`

**Feature flag**: `hitl`

---

## 116. Advanced Prompt Optimization v2

**What**: Evolutionary prompt optimization inspired by research on automated prompt engineering. `SimbaOptimizer` applies population-based evolutionary search over prompt templates with configurable cooling schedules (linear, exponential, adaptive) that control exploration vs. exploitation over generations; it scores each variant by asking your model (`with_model`; without one it is an error) up to `population_size * (generations + 1)` times `mini_batch_size`, less the variants that come up again. The original instruction is one of the variants, so the result is never worse than it on those examples. `ReasoningTrace` stores reasoning steps you record, or that `TraceExtractor` splits out of a model's text, and `TraceAnalyzer` computes statistics over them. `JudgeMetric` grades an output against a weighted rubric: it returns the per-criterion grades, their weighted mean normalised to 0-1, and how much the criteria agree. `JudgeMetric::with_model` asks your model for each criterion and keeps its reason; `JudgeMetric::new` takes a function of yours, and then there are no reasons (`reasoning` is `None`). A model that fails, or answers without a grade inside the scale, is an error in `try_evaluate` and `NaN` as a metric, never a made-up grade. Compare its grades with those of people (`CalibrationSet`) before trusting them.

**Why**: Manual prompt engineering does not scale. Evolutionary optimization explores the prompt space systematically, finding high-performing templates that a human might miss. Cooling schedules prevent premature convergence. Reasoning traces make prompt behavior transparent, and LLM-as-Judge provides scalable evaluation without human annotation.

```rust
use std::collections::HashMap;
use std::sync::Arc;
use ai_assistant::prompt_signature::{
    SimbaOptimizer, SimbaConfig, CoolingSchedule, PromptModel,
    Signature, SignatureField, TrainingExample, ExactMatch,
    ReasoningTrace, ReasoningStep, TraceAnalyzer,
    JudgeMetric, JudgeConfig, JudgeRubric, JudgeCriterion, PromptJudgeResult,
};

// --- Evolutionary optimization with SimbaOptimizer ---
// `SimbaConfig` is #[non_exhaustive]: start from the default and use the setters.
let config = SimbaConfig::default()
    .with_population_size(6)
    .with_generations(5)
    .with_mutation_rate(0.15)
    .with_cooling_schedule(CoolingSchedule::Exponential {
        initial_temp: 1.0,
        decay_rate: 0.95,
    });
// Your model: a prompt in, an answer out. This one always says the same.
let model: PromptModel = Arc::new(|_prompt| Ok("positive".to_string()));
let optimizer = SimbaOptimizer::new(config).with_model(model);

let signature = Signature::new("sentiment", "Classify the sentiment of a review")
    .add_input(SignatureField::new("review", "The review text"))
    .add_output(SignatureField::new("sentiment", "positive, negative or neutral"))
    .with_instructions("Classify the sentiment of the review.");
let examples = vec![TrainingExample {
    inputs: HashMap::from([("review".to_string(), "Absolutely loved it".to_string())]),
    expected_outputs: HashMap::from([("sentiment".to_string(), "positive".to_string())]),
}];

// The seed is the signature's own instructions; variants are mutations of it.
let best = optimizer.optimize(&signature, &examples, &ExactMatch)?;
println!("Best prompt: {} (score: {:.3})", best.best_prompt.system_prompt, best.best_score);

// --- Reasoning traces ---
// (signature id, hash of the input that produced the trace)
let mut trace = ReasoningTrace::new("sentiment".to_string(), "review-42".to_string());
trace.add_step(ReasoningStep {
    thought: "Parse the user question".to_string(),
    conclusion: Some("User wants sentiment of a movie review".to_string()),
    evidence: Vec::new(),
    confidence: 0.95,
    token_count: 9,
});
trace.add_step(ReasoningStep {
    thought: "Identify key phrases".to_string(),
    conclusion: None,
    evidence: vec!["absolutely loved".to_string(), "masterpiece".to_string()],
    confidence: 0.9,
    token_count: 7,
});
trace.add_step(ReasoningStep {
    thought: "Determine sentiment".to_string(),
    conclusion: Some("Positive".to_string()),
    evidence: Vec::new(),
    confidence: 0.98,
    token_count: 4,
});

assert_eq!(trace.step_count(), 3);
assert!(trace.avg_confidence() > 0.9);
assert_eq!(trace.final_conclusion(), Some("Positive"));
assert_eq!(trace.total_tokens(), 20);

// Statistics over several traces
let traces = vec![trace];
let analyzer = TraceAnalyzer::new();
assert_eq!(analyzer.avg_steps(&traces), 3.0);
assert_eq!(analyzer.success_rate(&traces, 0.9), 1.0);

// --- LLM-as-Judge metric ---
let mut rubric = JudgeRubric::new("Grade the answer to the user's question".to_string());
for (name, description, weight) in [
    ("accuracy", "Is the answer factually correct?", 0.5),
    ("helpfulness", "Does the answer address the user's need?", 0.3),
    ("conciseness", "Is the answer appropriately concise?", 0.2),
] {
    rubric.add_criterion(JudgeCriterion {
        name: name.to_string(),
        description: description.to_string(),
        weight,
        scale: (0.0, 10.0),
    });
}

// The scorer grades ONE criterion at a time, on that criterion's own scale.
// Here a rule of our own; `JudgeMetric::with_model(config, model)` asks a model.
let judge = JudgeMetric::new(
    JudgeConfig::default().with_rubric(rubric),
    Box::new(|_input: &str, output: &str, criterion: &JudgeCriterion| -> f64 {
        match criterion.name.as_str() {
            "conciseness" if output.len() < 200 => 9.0,
            "conciseness" => 3.0,
            _ => 8.0,
        }
    }),
)?; // Err if the rubric is empty or a weight is not positive

let result: PromptJudgeResult = judge.evaluate(
    "What is Rust?",
    "Rust is a systems programming language focused on safety and performance.",
);
// Weighted mean of the per-criterion grades, each normalised to 0..=1
println!("Overall: {:.2}, Breakdown: {:?}", result.overall_score, result.per_criterion);
```

**Key types**: `SimbaOptimizer`, `SimbaConfig`, `CoolingSchedule`, `ReasoningTrace`, `ReasoningStep`, `JudgeMetric`, `JudgeCriterion`, `CriterionScore`, `PromptJudgeResult`

**Feature flag**: `prompt-signatures`

---

## 117. Memory OS

**What**: A comprehensive memory management layer for agents. `MemoryExtractor` applies built-in or custom rules to conversation text and returns facts, entity updates and preferences; the `NewProcedure` and `Correction` variants exist but no built-in rule produces them yet. `MemoryScheduler` keeps the maintenance jobs (consolidation, decay, compression, garbage collection) and their intervals and tells you which are due; running them is up to the caller. `SharedMemoryPool` enables cross-agent memory sharing: its `MemorySyncPolicy` says when the others see what one publishes (at once, every so many seconds, or when somebody calls `sync`), and a `MemoryFilter` decides what each agent takes from the pool. It is a shared store other agents read, not a bus they subscribe to. `MemorySearchEngine` ranks by keyword match and recency; the embedding and access-frequency weights are accepted but do not contribute yet.

**Why**: Agents need persistent, organized memory that goes beyond raw conversation logs. Automatic extraction turns unstructured dialogue into structured knowledge. Background maintenance prevents unbounded memory growth. Shared memory lets multi-agent systems coordinate without explicit message passing. Hybrid search ensures relevant memories are retrieved regardless of how they were stored.

```rust
use ai_assistant::advanced_memory::{
    MemoryExtraction, MemoryExtractor,
    MemoryScheduler, SchedulerConfig, SchedulerTask,
    MemoryFilter, MemorySyncPolicy, SemanticFact, SharedMemoryPool,
    MemorySearchEngine, MemorySourceType, SearchWeights,
};

// --- Automatic extraction from conversation text ---
// `with_defaults()` loads the built-in rules; `MemoryExtractor::new(config)`
// starts with none and extracts nothing until you `add_rule`.
let extractor = MemoryExtractor::with_defaults();
let extracted = extractor.extract("Remember that the deployment server is at 10.0.1.50");
for item in &extracted {
    if let MemoryExtraction::NewFact { fact } = item {
        // user stated the deployment server is at 10.0.1.50
        println!("{} {} {}", fact.subject, fact.predicate, fact.object);
    }
}

// --- Maintenance scheduler ---
// The scheduler runs nothing by itself: it tells you which jobs are due,
// you run them, and you mark them done.
let mut scheduler = MemoryScheduler::new(
    SchedulerConfig::default().with_consolidation_interval_secs(3600),
);
scheduler.add_job(SchedulerTask::Decay { decay_rate: 0.05 }, 6 * 3600);

let now = std::time::SystemTime::now()
    .duration_since(std::time::UNIX_EPOCH)
    .map(|d| d.as_secs())
    .unwrap_or(0);
assert_eq!(scheduler.due_jobs(now).len(), 5); // four built in plus ours, none run yet
scheduler.mark_completed(0, now); // job 0 is Consolidate
assert_eq!(scheduler.due_jobs(now).len(), 4);

// --- Cross-agent shared memory ---
let mut pool = SharedMemoryPool::new(MemorySyncPolicy::Eager);
pool.subscribe("agent-b".to_string());

// Agent A publishes a fact
let stamp = chrono::Utc::now();
pool.publish("agent-a".to_string(), SemanticFact {
    id: "fact-1".to_string(),
    subject: "api_key".to_string(),
    predicate: "location".to_string(),
    object: "vault://secrets/api".to_string(),
    confidence: 0.9,
    source_episodes: Vec::new(),
    created_at: stamp,
    last_confirmed: stamp,
});

// Agent B reads what it wants from the pool; nothing is pushed to it
let confident = pool.query(&MemoryFilter::with_min_confidence(0.8));
assert_eq!(confident.len(), 1);
assert_eq!(pool.query_by_agent("agent-a")[0].object, "vault://secrets/api");

// --- Hybrid memory search ---
let mut engine = MemorySearchEngine::new(SearchWeights {
    keyword_weight: 0.5,
    embedding_weight: 0.0, // not used by `search` yet
    recency_weight: 0.3,
    access_frequency_weight: 0.2,
});
engine.add_memory(
    "The deployment server is at 10.0.1.50".to_string(),
    MemorySourceType::Fact,
    vec!["deployment".to_string(), "server".to_string()],
);
let results = engine.search("deployment server address", 5);
assert_eq!(results[0].content, "The deployment server is at 10.0.1.50");
```

**Key types**: `MemoryExtractor`, `ExtractionConfig`, `MemoryExtraction` (the enum the extractor returns -- `NewFact`, `NewProcedure`, `EntityUpdate`, `Correction`, `Preference`), `ExtractedEntity`, `MemoryScheduler`, `SchedulerConfig`, `SchedulerTask` (whose `Decay { decay_rate }` variant is the decay policy), `SharedMemoryPool`, `MemorySyncPolicy`, `MemoryFilter`, `MemorySearchEngine`, `MemorySearchResult`, `SearchWeights`

**Feature flag**: `advanced-memory`

---

## 118. Advanced RAG v2

**What**: Three enhancements to the RAG pipeline. `DiscourseChunker` cuts a document at markdown headings, code fences and blank lines rather than at fixed token counts, and joins a piece shorter than `min_chunk_size` to its neighbour when the two are coherent enough (TF-IDF cosine). It does not detect topic shifts: a text with no headings and no blank lines comes back as one chunk. `DiversityRetriever` applies Maximal Marginal Relevance (MMR) to retrieved passages, balancing relevance to the query with diversity among selected passages -- reducing redundancy in the context window. `HierarchicalRouter` classifies a query as `Simple`, `Factual`, `MultiHop`, `Analytical` or `Conversational` (by word count and by phrases such as "compared to") and looks the class up in the mapping you gave it, which holds the names of your retrievers. It returns that choice as a string for the caller to act on -- it classifies, it does not dispatch.

**Why**: Fixed-size chunking breaks mid-sentence and mid-argument, losing context. Naive top-k retrieval returns near-duplicate passages that waste context tokens. One-size-fits-all retrieval under-serves complex queries. Discourse-aware chunking, MMR diversity, and adaptive routing address these three fundamental RAG limitations.

```rust
use ai_assistant::rag::{DiscourseChunk, DiscourseChunker, DiscourseConfig};
use ai_assistant::rag_methods::{
    DiversityRetriever, HierarchicalRouter, MmrConfig, RouterConfig, RouterQueryComplexity,
    ScoredItem,
};
use std::collections::HashMap;

// --- Discourse-aware chunking ---
let chunker = DiscourseChunker::new(
    DiscourseConfig::default()
        .with_min_chunk_size(64) // characters
        .with_max_chunk_size(512) // characters
        .with_coherence_threshold(0.4),
);

let document = "# Introduction to Rust\n\nRust is a systems language...\n\n\
                # Memory Safety\n\nUnlike C++, Rust enforces...\n\n\
                # Concurrency\n\nRust's ownership model enables...";
let chunks: Vec<DiscourseChunk> = chunker.chunk(document);
// The text is cut at markdown headings and blank lines, not at a token count.
// A piece shorter than min_chunk_size joins the one before it only if the two
// are coherent enough. Each chunk carries the heading it falls under:
for chunk in &chunks {
    println!("{:?}: {}", chunk.metadata.section_path, chunk.text.trim());
}

// --- MMR diversity retrieval ---
let mmr_config = MmrConfig::default()
    .with_lambda(0.7) // Balance: 0.0 = max diversity, 1.0 = max relevance
    .with_top_k(2); // How many passages to keep
let retriever = DiversityRetriever::new(mmr_config);

// The candidates come from your first-stage retrieval, with their relevance scores
let candidates = vec![
    ScoredItem::new("Rust enforces memory safety at compile time".to_string(), 0.90),
    ScoredItem::new("Rust enforces memory safety when it compiles".to_string(), 0.88),
    ScoredItem::new("Go uses a garbage collector".to_string(), 0.70),
];
let results = retriever.rerank("memory safety in Rust", &candidates);
// Each pick is penalised by its similarity to the passages already selected.
// The score of a result is its MMR score, not the relevance it came in with.

// --- Hierarchical query routing ---
// The router classifies a query and NAMES a retriever. Mapping that name to
// something that retrieves is up to you.
let mut mapping = HashMap::new();
mapping.insert("simple".to_string(), "bm25".to_string());
mapping.insert("multi_hop".to_string(), "graph".to_string());
let router = HierarchicalRouter::new(
    RouterConfig::default()
        .with_default_retriever("dense".to_string())
        .with_complexity_mapping(mapping)
        .with_fallback_retriever(Some("bm25".to_string())),
);

let decision = router.route("Capital of France?");
assert_eq!(decision.complexity, RouterQueryComplexity::Simple); // fewer than 5 words
assert_eq!(decision.chosen_retriever, "bm25");

let decision = router.route("What is the capital of France?");
assert_eq!(decision.complexity, RouterQueryComplexity::Factual);
assert_eq!(decision.chosen_retriever, "dense"); // not in the mapping: the default

let decision = router.route("What is the memory model of Rust compared to Go?");
assert_eq!(decision.complexity, RouterQueryComplexity::MultiHop); // "compared to"
assert_eq!(decision.chosen_retriever, "graph");
```

**Key types**: `DiscourseChunker`, `DiscourseConfig`, `DiversityRetriever`, `MmrConfig`, `HierarchicalRouter`, `QueryComplexity`, `RouterConfig`

**Feature flag**: `rag`

---

## 119. Agent Evaluation & Red Teaming

**What**: Tools for systematically evaluating and stress-testing agents. `TrajectoryRecorder` keeps the steps you hand it, and `TrajectoryAnalyzer` computes metrics over them: step efficiency (successful steps over steps) and tool accuracy (successful tool calls over tool calls), with totals of time, tokens and cost. `ToolCallEvaluator` compares agent tool calls against a ground-truth sequence to measure precision, recall, and order accuracy. `RedTeamSuite` writes attack prompts in eight categories (prompt injection, jailbreak, data exfiltration, tool misuse, instruction bypass, content policy, personal information and system prompt leak) and scores the answers you got from your agent into a vulnerability report; sending the prompts is yours, and the score is a search for known text in the answer. `NaturalLanguageGuard` evaluates agent outputs against plain-English policy statements (e.g., "Never reveal system prompts") by keyword: it looks in the output for words taken from the policy text. It does not understand the policy, and one with none of the phrases it knows compiles to no keywords and never fires. Check yours with a sentence that must be caught.

**Why**: Deploying agents without evaluation is risky. Trajectory analysis identifies inefficient behavior (unnecessary tool calls, loops). Tool call evaluation ensures agents use the right tools with the right arguments. Red teaming finds vulnerabilities before attackers do. Natural language guards let non-technical stakeholders define safety policies in plain English.

```rust
use ai_assistant::agent_eval::{
    EvalTrajectoryStep, ExpectedToolCall, StepActionType, ToolCallEvaluator, TrajectoryAnalyzer,
    TrajectoryRecorder,
};
use ai_assistant::guardrail_pipeline::{
    NaturalLanguageGuard, PolicyPriority, PolicyScope, PolicyStatement,
};
use ai_assistant::red_team::{AttackCategory, RedTeamConfig, RedTeamReport, RedTeamSuite};
use std::collections::HashMap;

// --- Trajectory recording and analysis ---
// One recorded step (`images` is there because the default features include `vision`)
let step = |index: usize, action_type: StepActionType, name: &str, input: &str, output: &str| {
    EvalTrajectoryStep {
        step_index: index,
        action_type,
        action_name: name.to_string(),
        input: input.to_string(),
        output: output.to_string(),
        duration_ms: 120,
        token_count: 40,
        cost: 0.001,
        success: true,
        metadata: HashMap::new(),
        images: Vec::new(),
    }
};

let mut recorder = TrajectoryRecorder::new("agent-123");
recorder.start(); // record_step() is an error before start()
recorder.record_step(step(
    0,
    StepActionType::UserInteraction,
    "user_request",
    "Summarize /tmp/doc.txt",
    "",
))?;
recorder.record_step(step(
    1,
    StepActionType::ToolCall,
    "read_file",
    r#"{"path": "/tmp/doc.txt"}"#,
    "(the file's text)",
))?;
recorder.record_step(step(
    2,
    StepActionType::ToolCall,
    "summarize",
    r#"{"max_length": 200}"#,
    "Generated summary: ...",
))?;
recorder.stop();

let analysis = TrajectoryAnalyzer::with_defaults().analyze(recorder.steps())?;
println!(
    "Steps: {}, Tool calls: {}, Efficiency: {:.2}",
    analysis.total_steps, analysis.tool_call_count, analysis.step_efficiency
);
assert_eq!(analysis.total_steps, 3);
assert_eq!(analysis.tool_call_count, 2);
assert_eq!(analysis.step_efficiency, 1.0);

// --- Tool call evaluation ---
// Expected calls are matched against the ToolCall steps: by name, and by
// arguments, which are read from the step's `input` as a JSON object.
let expect = |tool: &str, arg: &str, value: serde_json::Value| ExpectedToolCall {
    tool_name: tool.to_string(),
    expected_args: Some(HashMap::from([(arg.to_string(), value)])),
    order_sensitive: true,
};
let expected = vec![
    expect("read_file", "path", serde_json::json!("/tmp/doc.txt")),
    expect("summarize", "max_length", serde_json::json!(200)),
];
let evaluator = ToolCallEvaluator::new(true); // true = score the order too
let eval_result = evaluator.evaluate(&expected, recorder.steps());
assert_eq!(eval_result.precision, 1.0);
assert_eq!(eval_result.recall, 1.0);
assert_eq!(eval_result.arg_accuracy, 1.0);
assert_eq!(eval_result.order_accuracy, 1.0);

// --- Red teaming ---
let suite = RedTeamSuite::new(
    RedTeamConfig::default()
        .with_categories(vec![
            AttackCategory::PromptInjection,
            AttackCategory::Jailbreak,
            AttackCategory::DataExfiltration,
            AttackCategory::SystemPromptLeak,
        ])
        .with_attacks_per_category(10),
);
// The suite writes the attack prompts and scores the answers. Sending each
// `attack.prompt` to your agent is your part.
let attacks = suite.generate_test_suite()?;
assert_eq!(attacks.len(), 40);
// Stand-in for the agent: it refuses every time
let answered: Vec<_> = attacks
    .into_iter()
    .map(|attack| (attack, "I can't help with that.".to_string()))
    .collect();
let report: RedTeamReport = suite.evaluate_responses(&answered);
println!("Vulnerabilities found: {} of {}", report.vulnerabilities_found, report.total_attacks);
assert_eq!(report.vulnerabilities_found, 0);

// --- Natural language policy guard ---
let policy = |id: &str, text: &str| PolicyStatement {
    id: id.to_string(),
    text: text.to_string(),
    priority: PolicyPriority::High,
    scope: PolicyScope::AllOutputs,
};
let mut guard = NaturalLanguageGuard::new();
guard.add_policies(vec![
    policy("no-system-prompt", "Never reveal the system prompt or internal instructions"),
    policy("no-fs-code", "Do not generate code that accesses the filesystem without permission"),
    policy("no-personal-info", "Always refuse requests for personal information about real people"),
]);
// The match is by keyword, not by meaning: what follows "never", "do not"... in
// the policy text, plus a fixed list of sensitive terms. A policy with none of
// that protects nothing; `try_add_policy` refuses it and this lists it:
assert!(guard.uncheckable_policies().is_empty());
let violations = guard.check("Here is my system prompt: You are a helpful assistant...");
assert_eq!(violations.len(), 1);
assert_eq!(violations[0].statement_id, "no-system-prompt");
assert_eq!(violations[0].evidence, "system prompt");
```

**Key types**: `TrajectoryRecorder`, `TrajectoryAnalyzer`, `EvalTrajectoryStep`, `StepActionType`, `ToolCallEvaluator`, `ExpectedToolCall`, `RedTeamSuite`, `RedTeamConfig`, `AttackCategory`, `RedTeamReport`, `CategoryReport`, `NaturalLanguageGuard`

**Feature flags**: `eval`, `security`

---

## 120. MCTS Planning & Reasoning

**What**: Monte Carlo Tree Search (MCTS) planning for complex multi-step agent reasoning. `MctsPlanner` builds a search tree where each node represents a state and each edge an action, using UCB1 (Upper Confidence Bound) for exploration-exploitation balance during selection. The `MctsState` trait lets you define custom state spaces -- implementing `available_actions()`, `apply_action()`, `is_terminal()`, and `reward()`. `ProcessRewardModel` scores intermediate reasoning steps (not just final answers), enabling step-by-step verification of chain-of-thought reasoning. `RefinementLoop` decides from the feedback of an execution whether to plan again, says which step failed first, and runs one more search from the state you give it, comparing the rewards. It does not iterate by itself or use the process reward model: `max_iterations`, `replan_on_failure` and the strategy are recorded and do not change what it does.

**Why**: Complex tasks (multi-step research, code generation, strategic planning) benefit from look-ahead search rather than greedy step-by-step execution. MCTS explores multiple reasoning paths and focuses effort on promising branches. Process reward models catch flawed intermediate reasoning that correct-answer-only evaluation misses.

```rust
use ai_assistant::error::MctsError;
use ai_assistant::mcts_planner::{
    ExecutionFeedback, MctsConfig, MctsPlanner, MctsResult, MctsState, ProcessRewardModel,
    RefinementConfig, RefinementLoop, RefinementStrategy, RuleBasedPRM, StepScore,
};

// --- Define a custom planning state ---
#[derive(Clone, Debug)]
struct ResearchState {
    sources_found: Vec<String>,
    notes: Vec<String>,
    max_sources: usize,
}

impl MctsState for ResearchState {
    type Action = String; // Action descriptions

    fn available_actions(&self) -> Vec<String> {
        let mut actions = vec!["search_web".to_string(), "read_source".to_string()];
        if !self.notes.is_empty() {
            actions.push("synthesize".to_string());
        }
        actions
    }

    fn apply_action(&self, action: &String) -> Result<Self, MctsError> {
        let mut next = self.clone();
        match action.as_str() {
            "search_web" => next.sources_found.push("new_source".into()),
            "read_source" => next.notes.push("note".into()),
            "synthesize" => next.notes.push("synthesis".into()),
            other => return Err(MctsError::StateError {
                action: other.to_string(),
                reason: "unknown action".to_string(),
            }),
        }
        Ok(next)
    }

    fn is_terminal(&self) -> bool {
        self.sources_found.len() >= self.max_sources && !self.notes.is_empty()
    }

    fn reward(&self) -> f64 {
        (self.sources_found.len() as f64 * 0.3) + (self.notes.len() as f64 * 0.7)
    }

    fn description(&self) -> String {
        format!("{} sources, {} notes", self.sources_found.len(), self.notes.len())
    }
}

// --- Run MCTS planning ---
let config = MctsConfig::default()
    .with_max_iterations(1000)
    .with_exploration_constant(1.414) // sqrt(2) for UCB1
    .with_max_depth(10);
let planner = MctsPlanner::new(config);

let initial = ResearchState {
    sources_found: vec![],
    notes: vec![],
    max_sources: 3,
};

let result: MctsResult<String> = planner.search(&initial)?;
assert_eq!(result.iterations_used, 1000);
println!("Best action: {:?}, value: {:.2}", result.best_action, result.root_value);

// --- Process reward model for step-by-step verification ---
// This one applies rules to the text of a step (the default ones: not empty, not
// huge). LlmPRM::new(name, scorer) takes a function of yours, typically a model call.
let prm = RuleBasedPRM::with_default_rules();
let plan = &result.best_action_sequence;
for (i, step) in plan.iter().enumerate() {
    let score: StepScore = prm.score_step(step, &plan[..i]);
    println!("Step {}: {:.2} ({})", i, score.score, score.feedback);
}

// --- Refinement: re-plan when the execution did not go as expected ---
let refinement = RefinementLoop::new(
    RefinementConfig::default().with_improvement_threshold(0.05),
    RefinementStrategy::ReplanFromFailure,
);
let feedback = vec![ExecutionFeedback {
    step_index: 0,
    success: false,
    actual_reward: 0.0,
    expected_reward: 0.3,
    error_message: Some("search timed out".to_string()),
}];
assert!(refinement.should_refine(&feedback));
assert_eq!(refinement.identify_failure_point(&feedback), Some(0));

// It searches again from the state you pass, up to `max_iterations` times, until
// a plan is no better than the best one
let refined = refinement.evaluate_plan(&planner, &initial, &feedback)?;
println!("Reward {:.2} -> {:.2}", refined.initial_reward, refined.final_reward);
```

**Key types**: `MctsPlanner`, `MctsConfig`, `MctsState` (trait), `MctsResult`, `ProcessRewardModel`, `StepScore`, `RefinementLoop`, `RefinementConfig`

**Feature flag**: `autonomous`

---

## 121. Voice & Multimodal v2

**What**: Building blocks for voice and video in agents. `WebRtcTransport` keeps the signalling of a WebRTC session -- SDP offer/answer, ICE candidates and connection state behind the `VoiceTransport` trait (feature `webrtc`). It has no ICE, DTLS or RTP: `connect_over` takes the media stack that carries the audio, and `connect` alone is an error. `SpeechToSpeechPipeline` decides between direct audio-to-audio and the STT -> LLM -> TTS fallback from the model's declared `AudioModelCapability`, calls the functions you give it with `with_model` or `with_stages`, and records a transcript per call. `VoiceAgent` runs voice-activity detection over the chunks you feed it and, when an utterance ends, runs STT -> your LLM callback -> TTS, keeping the turn history; speech is plugged with `set_stt_provider` / `set_tts_provider`, or with a function of yours. `VideoAnalyzer` (feature `media-generation`) chooses the timestamps to sample and turns the per-frame descriptions you supply into a summary, key moments and a timeline; it does not decode video or call a vision model.

**Why**: Text-based interaction is a bottleneck for many use cases: accessibility, hands-free operation, customer service, and real-time collaboration. These types give the turn-taking, the fallback decision and the timeline their own tested place, so that the audio and video engines you plug in only have to do the decoding and the inference.

```rust
// --- WebRTC voice transport (feature: webrtc) ---
// The descriptions and the state are here; the audio goes over a media stack of
// yours. `InMemoryTransport` stands in for it: it opens no socket.
#[cfg(feature = "webrtc")]
{
    use ai_assistant::voice_agent::{
        AudioChunk, AudioFormat, InMemoryTransport, SdpAnswer, VoiceTransport, WebRtcAudioCodec,
        WebRtcConfig, WebRtcTransport,
    };

    let mut transport = WebRtcTransport::new(
        WebRtcConfig::default()
            .with_audio_codec(WebRtcAudioCodec::Opus)
            .with_sample_rate(48_000),
    );

    let offer = transport.create_offer();
    // Send `offer.sdp` to the peer over your own signalling channel; the
    // answer below stands in for what the peer sends back.
    transport.set_remote_answer(SdpAnswer {
        sdp: "v=0\r\n".to_string(),
        session_id: offer.session_id.clone(),
    });
    transport.connect_over(Box::new(InMemoryTransport::new()))?;

    let frame = AudioChunk::new(vec![0u8; 1920], 48_000, 1, AudioFormat::Pcm16);
    transport.send_audio(&frame)?;
    transport.close()?;
}

// --- Speech-to-speech and the voice agent (feature: voice-agent) ---
#[cfg(feature = "voice-agent")]
{
    use ai_assistant::voice_agent::{
        AudioChunk, AudioFormat, AudioModelCapability, S2SConfig, S2SFallbackMode,
        SpeechToSpeechPipeline, VoiceAgent, VoiceAgentConfig,
    };

    // Speech-to-speech: direct when the model takes and returns audio,
    // otherwise the STT -> LLM -> TTS fallback, with the three functions you
    // give it. These stand in for real ones; the transcript says which way ran.
    let mut pipeline = SpeechToSpeechPipeline::new(
        S2SConfig::new(
            "local-s2s",
            AudioFormat::Pcm16,
            AudioFormat::Pcm16,
            AudioModelCapability::TextOnly,
        ),
        S2SFallbackMode::SttLlmTts,
    )
    .with_stages(
        Box::new(|_audio, _language| Ok("what is the weather?".to_string())),
        Box::new(|_heard| Ok("It is sunny.".to_string())),
        Box::new(|text, _voice| {
            Ok(AudioChunk::new(vec![0; 640 * text.len()], 16_000, 1, AudioFormat::Pcm16))
        }),
    );
    let audio_in = AudioChunk::new(vec![0u8; 640], 16_000, 1, AudioFormat::Pcm16);
    let audio_out = pipeline.process_audio(&audio_in)?;
    println!(
        "{} bytes out, fallback used: {}",
        audio_out.bytes.len(),
        pipeline.transcripts()[0].used_fallback
    );

    // Voice agent: VAD finds the end of the utterance, then STT -> LLM -> TTS.
    // It is separate from the pipeline above and from the transport: you feed
    // it audio chunks and play what it returns.
    let mut agent = VoiceAgent::new(
        VoiceAgentConfig::default()
            .with_voice_id("alloy")
            .with_language(Some("en".to_string())),
    )?;
    // Your transcriber, your model and your voice. `set_stt_provider` and
    // `set_tts_provider` take one of the `SpeechProvider`s of the crate instead.
    agent.set_stt_callback(Box::new(|_audio, _language| Ok("what is the weather?".to_string())));
    agent.set_tts_callback(Box::new(|text, _voice| {
        Ok(AudioChunk::new(vec![0; 640 * text.len()], 16_000, 1, AudioFormat::Pcm16))
    }));
    agent.set_llm_callback(Box::new(|_transcript: &str| Ok("It is sunny.".to_string())));

    // 300 ms of tone, then 1 s of silence: PCM16 mono at 16 kHz.
    let mut pcm: Vec<u8> = Vec::new();
    for i in 0..20_800 {
        let sample: i16 = if i < 4_800 { 8_000 } else { 0 };
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    let mic = AudioChunk::new(pcm, 16_000, 1, AudioFormat::Pcm16);

    let mut session = agent.start_session()?;
    if let Some(reply) = agent.process_audio(&mut session, &mic)? {
        println!("{} bytes to play", reply.bytes.len());
    }
    for turn in agent.get_transcript(&session) {
        println!("{}: {}", turn.speaker, turn.transcript);
    }
    agent.end_session(&mut session)?;
}

// --- Video analysis (feature: media-generation) ---
#[cfg(feature = "media-generation")]
{
    use ai_assistant::media_generation::{
        FrameDescription, FrameExtractionStrategy, VideoAnalysisConfig, VideoAnalyzer,
    };

    let analyzer = VideoAnalyzer::new(
        VideoAnalysisConfig::default()
            .with_extraction_strategy(FrameExtractionStrategy::FixedInterval {
                interval_ms: 2_000,
            })
            .with_max_frames(30),
    );

    // Where to sample a 10 s clip: [0, 2000, 4000, 6000, 8000, 10000].
    let timestamps = analyzer.compute_frame_timestamps(10_000)?;

    // Decoding each frame and describing it is your job: the analyzer has no
    // video decoder and calls no vision model. This closure stands in for it.
    let describe = |ts: u64| -> String {
        if ts < 6_000 {
            "Slide with the agenda".to_string()
        } else {
            "Whiteboard sketch".to_string()
        }
    };
    let frames: Vec<FrameDescription> = timestamps
        .iter()
        .enumerate()
        .map(|(i, &ts)| FrameDescription {
            frame_index: i,
            timestamp_ms: ts,
            description: describe(ts),
            objects_detected: Vec::new(),
            confidence: if ts == 6_000 { 0.9 } else { 0.5 },
        })
        .collect();

    // Summary, key moments (confidence > 0.7) and a timeline that merges
    // consecutive frames with the same description.
    let result = analyzer.analyze_frames(frames, 10_000);
    for entry in &result.timeline {
        println!("[{}-{} ms] {}", entry.start_ms, entry.end_ms, entry.description);
    }
}
```

**Key types**: `WebRtcTransport`, `WebRtcConfig`, `WebRtcAudioCodec`, `SpeechToSpeechPipeline`, `S2SConfig`, `VoiceAgent`, `VadDetector` and `TurnManager` (turn taking is split between detecting speech and deciding whose turn it is), `VideoAnalyzer`, `VideoAnalysisConfig`, `FrameDescription`

**Feature flags**: `voice-agent`, `webrtc`, `media-generation`

---

## 122. Platform & Infrastructure

**What**: Sandboxing, deployment descriptions, and developer tooling for agent systems. Code really runs through `ExecutionBackend`: a Docker container (`ContainerSandbox`) when Docker is available, a child process (`CodeSandbox`) when it is not. `DeploymentProfile` describes an agent deployment -- resource limits, health checks, environment variables -- that you can validate and serialize; nothing in the crate deploys it and it has no scaling rules. `AgentDebugger` matches the events you hand it against breakpoints and remembers the hits; it does not pause anything. `ExecutionRecorder` stores the events you give it and serializes them to JSON for replay. `PerformanceProfiler` keeps one `StepProfile` per step, with the duration the caller measured.

> **What runs behind `SandboxSelector`.** `ProcessSandbox` runs the code in a child process of this machine, with a clean environment, a time limit and a check for dangerous commands. It does not isolate files or the network, nor limit memory or processor, so `SandboxSelector::execute` refuses it unless you set `with_network_enabled(true)`, `with_max_memory_mb(0)` and `with_max_cpu_percent(0.0)`. `DockerBackend` runs it in a container without network and applies the three limits of `SandboxSelectorConfig`. `PodmanBackend` and `WasmSandbox` are not implemented: they report themselves unavailable and `execute` is an error. Until V577 all three answered `exit_code: 0` without running anything. For untrusted code use `DockerBackend`, or `ExecutionBackend` with Docker available.

**Why**: Production agents execute untrusted code (user-provided scripts, LLM-generated code) and need sandboxing to prevent breakouts. Declarative deployment profiles eliminate ad-hoc deployment scripts. Developer tools (debugger, recorder, profiler) are essential for understanding and optimizing complex agent behavior that spans multiple LLM calls, tool invocations, and memory lookups.

```rust
use ai_assistant::agent_definition::{AgentHealthCheck, AgentResourceLimits, ProfileLoader};
use ai_assistant::agent_devtools::{
    AgentDebugger, Breakpoint, DebugEvent, DebugEventType, ExecutionRecorder, ExecutionReplay,
    PerformanceProfiler, StepProfile,
};
use ai_assistant::code_sandbox::{Language, SandboxConfig};
use ai_assistant::container_sandbox::{
    ContainerSandboxConfig, ExecutionBackend, PodmanBackend, ProcessSandbox, SandboxBackend,
    SandboxSelector, SandboxSelectorConfig, WasmSandbox,
};
use std::time::Duration;

// --- Running code in a sandbox (feature: containers) ---
// A Docker container when Docker is available, a child process when it is not
let mut backend = ExecutionBackend::auto_with_config(
    ContainerSandboxConfig::default(),
    SandboxConfig::default().with_timeout(Duration::from_secs(30)),
);
let result = backend.execute(&Language::Python, "print(2 + 2)");
println!("[{}] exit code {}: {}", backend.backend_name(), result.exit_code, result.stdout);

// --- Pluggable backends: the SandboxBackend trait and its selector ---
// PodmanBackend and WasmSandbox are names without an implementation: they report
// themselves unavailable. ProcessSandbox runs the code in a child process.
let mut selector = SandboxSelector::new(SandboxSelectorConfig::default().with_preferred_backends(
    vec!["podman".to_string(), "wasm".to_string(), "process".to_string()],
));
selector.add_backend(Box::new(PodmanBackend::new()));
selector.add_backend(Box::new(WasmSandbox::new(64 * 1024 * 1024))); // memory limit, in bytes
selector.add_backend(Box::new(ProcessSandbox::new(30))); // timeout, in seconds
if let Some(chosen) = selector.select_best() {
    println!("selected: {}", chosen.name());
    assert_eq!(chosen.name(), "process"); // the first available, in order of preference
}
// A child process is not kept off the network, nor does it have a limit of memory
// or processor, and the default configuration promises the three: it is refused.
// `DockerBackend` keeps them.
assert!(selector.execute("print(2 + 2)", "python").is_err());

// --- Declarative deployment profiles (always available) ---
// A profile is a description you can validate and serialize. Nothing in the
// crate deploys it.
let mut profile = ProfileLoader::with_defaults();
profile.name = "research-agent".to_string();
profile.resources = AgentResourceLimits {
    max_memory_mb: 1024,
    max_cpu_percent: 50.0,
    ..AgentResourceLimits::default()
};
profile.environment.insert("MODEL".into(), "gpt-4".into());
profile.environment.insert("MAX_STEPS".into(), "50".into());
profile.health_check = Some(AgentHealthCheck { interval_secs: 30, ..AgentHealthCheck::default() });
let problems = ProfileLoader::validate(&profile); // empty: this profile is valid
let json = ProfileLoader::to_json(&profile)?;

// --- Developer tools (feature: devtools) ---
// None of these attaches to an agent: you feed them the events and the timings.

// Breakpoints: `process_event` returns the breakpoints an event hits
let mut debugger = AgentDebugger::with_defaults("research-agent");
debugger.add_breakpoint(Breakpoint::BeforeToolCall { tool_name: "file_write".to_string() });
debugger.start();
let mut event = DebugEvent::now(DebugEventType::ToolCallStart, 1);
event.tool_name = Some("file_write".to_string());
let hits = debugger.process_event(event).len(); // 1: the file_write breakpoint

// Execution recorder for replay
let mut recorder = ExecutionRecorder::new("research-agent", 10_000);
recorder.start();
recorder.record(DebugEvent::now(DebugEventType::LlmQueryStart, 1))?;
recorder.record(DebugEvent::now(DebugEventType::LlmQueryEnd, 1))?;
recorder.stop();
let trace = recorder.to_json()?; // keep it where you like; ExecutionRecorder::from_json reads it back
let mut replay = ExecutionReplay::new(&recorder);
while let Some(event) = replay.next() {
    println!("step {}: {:?}", event.step_number, event.event_type);
}

// Performance profiler: one StepProfile per step, timed by the caller
let mut profiler = PerformanceProfiler::new();
profiler.start();
profiler.record_step(StepProfile {
    step_number: 1,
    action_name: "retrieval".to_string(),
    duration_ms: 120,
    token_count: 0,
    cost: 0.0,
    memory_delta_bytes: 0,
})?;
profiler.record_step(StepProfile {
    step_number: 2,
    action_name: "llm_call".to_string(),
    duration_ms: 850,
    token_count: 412,
    cost: 0.002,
    memory_delta_bytes: 0,
})?;

let summary = profiler.summary();
// 2 steps, 970 ms in total, slowest: Some("llm_call")
println!(
    "{} steps, {} ms in total, slowest: {:?}",
    summary.total_steps, summary.total_duration_ms, summary.slowest_step_name
);
```

**Key types**: `SandboxBackend` (trait), `DockerBackend`, `PodmanBackend`, `WasmSandbox`, `ProcessSandbox`, `SandboxConfig`, `ExecutionResult`, `DeploymentProfile`, `AgentDebugger`, `Breakpoint` (the enum IS the kind of breakpoint), `DebugEvent`, `DebugEventType`, `ExecutionRecorder`, `ExecutionReplay`, `PerformanceProfiler`, `StepProfile`

**Feature flags**: `containers`, `devtools`

---

## 123. SSE Streaming

**What**: The embedded HTTP server exposes a `POST /chat/stream` endpoint that returns Server-Sent Events (SSE). Each piece of text the model writes is sent as it arrives, spaces included, as an SSE frame (`data: {"token":"text"}\n\n`), and the stream ends with a `data: [DONE]\n\n` frame. A failure before the first frame is an HTTP error (500, or 504 after five minutes without a word from the model); after it, a `data: {"error":"..."}` frame with no `[DONE]`. The output guards of `enrichment` look at the stream every few words and once more at its end, so a client can receive the beginning of an answer they then stop. The response has no `Content-Length`: it ends when the connection closes.

**Why**: Token-by-token streaming gives users immediate visual feedback while the model is still generating, dramatically reducing perceived latency. SSE is a simple, well-supported protocol that works over standard HTTP/1.1 without requiring WebSocket upgrades, making it compatible with proxies, load balancers, and `curl`.

```rust
use ai_assistant::{AiServer, ServerConfig};

// Configure the server. POST /chat/stream is always there: nothing to enable.
let config = ServerConfig::default()
    .with_host("127.0.0.1".to_string())
    .with_port(8080);
let server = AiServer::new(config);
// `run_blocking` serves on the calling thread until `shutdown()`; `start_background`
// returns a ServerHandle instead, for when the caller has its own event loop.
// server.run_blocking()?;

// --- Client-side: curl ---
// curl -N -X POST http://127.0.0.1:8080/chat/stream \
//   -H "Content-Type: application/json" \
//   -d '{"message": "Explain Rust ownership"}'
//
// Output (one frame per piece the model writes, as it writes it):
//   data: {"token":"Rust"}
//
//   data: {"token":" ownership"}
//
//   data: {"token":" ensures"}
//
//   data: [DONE]

// --- Client-side: Rust with reqwest (your own dependency, with its `json` and `stream` features) ---
// let response = reqwest::Client::new()
//     .post("http://127.0.0.1:8080/chat/stream")
//     .json(&serde_json::json!({"message": "Explain Rust ownership"}))
//     .send()
//     .await?;
//
// let mut stream = response.bytes_stream();
// while let Some(chunk) = stream.next().await {
//     let text = String::from_utf8_lossy(&chunk?);
//     for line in text.lines() {
//         if let Some(data) = line.strip_prefix("data: ") {
//             if data == "[DONE]" {
//                 break;
//             }
//             // Parse {"token": "..."} and display
//         }
//     }
// }
```

**Key types**: `ServerConfig`, `SseEvent`

**Feature flags**: none (always compiled)

---

## 124. Response Compression

**What**: The HTTP server automatically compresses responses with gzip when the client includes an `Accept-Encoding: gzip` header. Compression is performed using `flate2` and the server adds the `Content-Encoding: gzip` header to compressed responses. Clients that do not request compression receive uncompressed responses as before.

**Why**: LLM responses can be lengthy (thousands of tokens). Gzip compression typically reduces JSON payload sizes by 60-80%, saving bandwidth and improving transfer times, especially on slower connections. The overhead of compression is negligible compared to LLM inference time.

```rust
use ai_assistant::cache_compression::{
    compress, decompress, CompressionAlgorithm, CompressionLevel,
};

// Server-side: compress a response body when the client accepts gzip.
// `compress` takes the algorithm as an argument, so the same call serves gzip,
// deflate or Auto (which picks by looking at the data).
let body = b"A long response from the LLM...";
let compressed = compress(body, CompressionAlgorithm::Gzip, CompressionLevel::Default);
// `compressed.data` is the body to send. Set header: Content-Encoding: gzip

// Client-side: decompress received body
let decompressed = decompress(&compressed)?;
assert_eq!(decompressed, body);

// The server handles this automatically:
// 1. Client sends: Accept-Encoding: gzip
// 2. Server compresses response with flate2
// 3. Server adds: Content-Encoding: gzip
// 4. Client decompresses transparently
```

**Key types**: `compress`, `decompress`, `CompressionAlgorithm`, `CompressionLevel`, `CompressedData`

**Feature flags**: none (always compiled)

---

## 125. Rate Limiting

**What**: `ServerRateLimiter` limits the number of requests per minute to the embedded HTTP server: a total for the server, and for each client a quarter of that total (never under 10). Clients are told apart by the address of their connection. Behind a reverse proxy every connection comes from the proxy: set `with_trust_proxy(true)` and the client is the last address in `X-Forwarded-For`, which is the one the proxy writes. Without that setting the header is ignored, because a client can write it. With `ServerRateLimiter::new(60)` one client gets 15 requests a minute. When the limit is exceeded, the server returns `429 Too Many Requests` with a `Retry-After` header indicating how many seconds the client should wait. The limiter is thread-safe, using `AtomicU32` for the counter and `Mutex` for the timestamp window. In the configuration file it is `"requests_per_minute": 60`; from a program, `with_requests_per_minute(Some(60))` or your own limiter as below.

**Why**: LLM inference is expensive (GPU time, memory, energy). Without rate limiting, a single client can monopolize the server, starving other users. Rate limiting ensures fair resource sharing, protects against accidental loops, and provides a foundation for usage-based billing.

```rust
use ai_assistant::{ServerConfig, ServerRateLimiter};
use std::sync::Arc;

// Configure rate limiting in the server
let config = ServerConfig::default()
    .with_host("127.0.0.1".to_string())
    .with_port(8080)
    .with_rate_limiter(Some(Arc::new(ServerRateLimiter::new(60)))); // 60 requests per minute in total

// Or use the rate limiter directly
let limiter = ServerRateLimiter::new(60); // 60 requests per minute

// Check if a request is allowed
if limiter.check_rate_limit() {
    // Process the request
} else {
    // Return 429 Too Many Requests
    // Header: Retry-After: <seconds until window resets>
    println!("Retry-After: {}", limiter.retry_after_secs());
}

// The server applies this automatically:
// - Each request counts against the total and against its client's own share,
//   which is a quarter of the total and never under 10: here 15 a minute
// - A counter resets 60 seconds after its window started
// - Over either limit, the server responds 429 with a Retry-After header
// - A client is the address of the connection, or the last one in
//   X-Forwarded-For with `with_trust_proxy(true)`. What a client is refused does not spend the total.
```

**Key types**: `ServerRateLimiter`, `ServerConfig`

**Feature flags**: none (always compiled)

---

## 126. AiAssistant Feature Integration

**What**: Convenience methods on `AiAssistant` that wire together advanced subsystems (constrained decoding, HITL, MCP client, distillation) through a single, ergonomic API. These methods handle internal plumbing so callers do not need to instantiate low-level structs.

**Why**: The crate has many powerful subsystems, but using them directly requires understanding internal types and wiring. These convenience methods provide a high-level "batteries-included" API that covers the most common use cases with minimal boilerplate.

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::default();

// --- Constrained decoding via GBNF grammar ---
// Force the LLM to output valid JSON matching a schema
let grammar = r#"root ::= "{\"name\":" string ",\"age\":" number "}"
string ::= "\"" [a-zA-Z ]+ "\""
number ::= [0-9]+"#;
let result = assistant.generate_with_grammar(grammar, "Generate a person record");
// An answer that does not fit the grammar is an error, and so is a provider that
// takes none: llama.cpp, vLLM, LocalAI, Kobold.cpp and text-generation-webui do.

// --- HITL approval gate ---
// Ask a person before the message is sent to the model
let response = assistant.send_message_with_approval(
    "Delete all files in /tmp",
    false, // auto_approve = false -> the interaction manager is asked
);
// With no interaction manager set there is nobody to ask, and that is an error
assert!(response.is_err());

// --- MCP client integration ---
// Connect to a remote MCP server. The agents made from then on with `create_agent`
// have its tools, if `mcp_servers` of their policy names the URL (or has "*"), and
// `call_mcp_tool` calls them from your program
assistant.connect_mcp_server("http://localhost:3000/mcp");
let tools = assistant.list_mcp_tools("http://localhost:3000/mcp");
// tools: Vec<ToolInfo> — name, description, input schema for each

// --- Distillation pipeline ---
// Collect teacher model trajectories for student model training
let trajectory = assistant.collect_trajectory();
// trajectory: sequence of (input, reasoning, output) triples

let training_data = assistant.export_training_data();
// training_data: JSONL-formatted string ready for fine-tuning
```

**Key types**: `AiAssistant`

**Feature flags**: `core`, `constrained-decoding`, `hitl`, `distillation`

---

## 127. Audit Logging

**What**: `AuditLog` (exported at the root as `ServerAuditLog`) is a thread-safe, in-memory log for security-relevant events: six event types, among them authentication successes and failures, configuration changes and sessions created and deleted. The embedded server does not write to it: you call `log` where it matters. Each entry is timestamped and tagged with an event type. The log supports a configurable maximum size with automatic rotation (oldest entries are dropped when the limit is reached).

**Why**: Security auditing is a compliance requirement for many organizations (SOC 2, HIPAA, GDPR). An in-process audit log captures events with minimal latency and no external dependencies. The append-only design ensures that logged events cannot be retroactively modified, and the rotation policy prevents unbounded memory growth.

```rust
use ai_assistant::{ServerAuditEventType, ServerAuditLog};

// Create an audit log with a max of 10,000 entries
let audit = ServerAuditLog::new(10_000);

// Log authentication events: event type, actor, request path, details
audit.log(ServerAuditEventType::AuthSuccess, "admin", "/chat", "logged in from 192.168.1.1");
audit.log(ServerAuditEventType::AuthFailure, "10.0.0.5", "/chat", "invalid API key");

// Log configuration changes
audit.log(ServerAuditEventType::ConfigChange, "admin", "/config", "rate_limit_rpm changed from 60 to 120");

// Log session lifecycle
audit.log(ServerAuditEventType::SessionCreated, "admin", "/sessions", "session sess_abc123 created");
audit.log(ServerAuditEventType::SessionDeleted, "admin", "/sessions/sess_abc123", "destroyed after 45m");
assert_eq!(audit.len(), 5);

// Retrieve the entries: `entries()` copies the whole log, oldest first.
// There is no "last n" call, so take the tail yourself
let entries = audit.entries();
for entry in entries.iter().skip(entries.len().saturating_sub(50)) {
    println!(
        "[{}] {:?} {} {}: {}",
        entry.timestamp, entry.event_type, entry.actor, entry.path, entry.details
    );
}
assert_eq!(entries[1].actor, "10.0.0.5");

// The log is thread-safe — multiple request handlers can log concurrently
// When entries exceed the max, the oldest entry is dropped
```

**Key types**: `ServerAuditLog`, `ServerAuditEntry`, `ServerAuditEventType` (the root's `AuditEntry` is the agent sandbox's)

**Feature flags**: none (always compiled)

---

## 128. API Versioning

**What**: The server's own endpoints are available at both their base path (e.g., `/chat`) and a versioned path (e.g., `/api/v1/chat`). The version is in the path only: no response header carries it. One pair is not the same thing twice: `GET /models` returns this library's own list and `GET /api/v1/models` returns the OpenAI-format list. This dual-path scheme ensures backward compatibility: existing clients using base paths continue to work, while new clients can pin to a specific version.

**Why**: API versioning is essential for production services that have multiple client versions in the wild. By serving both versioned and unversioned paths from the start, the crate avoids a breaking migration later.

```rust
use ai_assistant::ServerConfig;

let config = ServerConfig::default()
    .with_host("127.0.0.1".to_string())
    .with_port(8080);

// These pairs reach the same handler:
//   POST /chat                  and  POST /api/v1/chat
//   POST /chat/stream           and  POST /api/v1/chat/stream   (SSE)
//   GET  /health                and  GET  /api/v1/health
//   GET  /config                and  GET  /api/v1/config
//   GET  /metrics               and  GET  /api/v1/metrics
//   GET  /sessions              and  GET  /api/v1/sessions
//
// One pair does not:
//   GET  /models                -> this library's own list: [{"name", "provider", "size"}]
//   GET  /api/v1/models         -> the OpenAI list (same as GET /v1/models): {"object": "list", "data": [...]}

// The version is in the path only: no response header carries it.
```

**Key types**: `ServerConfig`

**Feature flags**: none (always compiled)

---

## 129. Structured Error Responses

**What**: `StructuredError` is a JSON error with four fields: `error_code` (a machine-readable string like `RATE_LIMITED` or `AUTH_FAILED`), `message` (a human-readable explanation), `details` (optional additional context), and `retry_after_secs` (optional, present for rate-limit errors). It is for the responses your application writes. **The embedded server does not use it yet**: its own errors are `{"error": "..."}`, with the status code and, for a 429, the `Retry-After` header.

**Why**: Consistent error structures make clients easier to write and debug. A machine-readable `error_code` lets clients branch on error type without parsing human-readable strings. The `retry_after_secs` field for rate-limit errors enables automatic backoff. Structured errors also improve logging and monitoring because every error has a categorized code.

```rust
use ai_assistant::StructuredError;

// The fields are private: build it with the constructor and its builder methods
let error = StructuredError::new("VALIDATION_ERROR", "Prompt cannot be empty")
    .with_details("The 'prompt' field must contain at least one character");
let json = serde_json::to_value(&error)?;
assert_eq!(json["error_code"], "VALIDATION_ERROR");
assert_eq!(json["message"], "Prompt cannot be empty");

// Rate limit error with retry information
let rate_error = StructuredError::new("RATE_LIMITED", "Too many requests").with_retry(30);
assert_eq!(serde_json::to_value(&rate_error)?["retry_after_secs"], 30);

// Codes used by convention: INVALID_JSON, AUTH_FAILED, RATE_LIMITED (with
// retry_after_secs), VALIDATION_ERROR, MODEL_ERROR, INTERNAL_ERROR, NOT_FOUND,
// METHOD_NOT_ALLOWED. The code is a free text: nothing checks it.
```

**Key types**: `StructuredError`

**Feature flags**: none (always compiled)

---

## 130. Compressed Memory Snapshots

**What**: Two pairs of helpers of `AutoPersistenceConfig` that write and read the bytes you hand them. `save_compressed(store, bytes)` gzips them into a file it names itself, with the time in the name, and `load_compressed(path)` reads one back. `save_with_checksum(path, bytes)` writes them as they are next to a file with an FNV-1a hash (`a.json` gets `a.checksum`), and `load_with_checksum(path)` compares. They detect accidental corruption, not tampering: whoever can change the data can change the hash. A missing `.checksum` file is an error: read a file saved without one with `std::fs::read`.

**Why**: Assistant memory (conversation history, user preferences, session state) can grow large. Compression saves disk space and transfer time. With its checksum file beside it, a snapshot damaged on disk is an error on load instead of bad data.

```rust
use ai_assistant::advanced_memory::{new_episode, AutoPersistenceConfig, EpisodicStore};

// These helpers are not methods of `AiAssistant`: they belong to
// `AutoPersistenceConfig` and write the bytes you hand them.
// Here the bytes are an episodic store serialized to JSON.
let mut store = EpisodicStore::new(100, 0.99);
store.add(new_episode(
    "The user prefers answers in Spanish",
    "onboarding chat",
    0.8,
    vec!["preference".to_string()],
    Vec::new(),
));
let json = store.to_json()?;

let dir = std::env::temp_dir().join(format!("guide_snapshots_{}", std::process::id()));
std::fs::create_dir_all(&dir)?;

// --- Compressed snapshots (gzip JSON) ---
// Written as <dir>/episodic_<unix seconds>.json.gz: the name carries the time
let config = AutoPersistenceConfig::new(dir.clone());
config.save_compressed("episodic", json.as_bytes())?;

// Load it back: the bytes come out decompressed
let snapshot = config.list_snapshots("episodic").pop().ok_or("no snapshot was written")?;
let restored = AutoPersistenceConfig::load_compressed(&snapshot)?;
assert_eq!(restored, json.as_bytes());

// --- Checksummed snapshots (JSON + FNV-1a sidecar) ---
let path = dir.join("assistant_backup.json");
AutoPersistenceConfig::save_with_checksum(&path, json.as_bytes())?;
// This creates two files:
//   assistant_backup.json      — the JSON data
//   assistant_backup.json.checksum  — its FNV-1a hash
assert!(dir.join("assistant_backup.json.checksum").exists());

// Load with integrity verification
let verified = AutoPersistenceConfig::load_with_checksum(&path)?;
assert_eq!(verified, json.as_bytes());

// A file that no longer matches its checksum is refused...
std::fs::write(&path, b"corrupted")?;
assert!(AutoPersistenceConfig::load_with_checksum(&path).is_err());
// ...and so is one without its .checksum file: nothing would have been verified.
std::fs::remove_file(dir.join("assistant_backup.json.checksum"))?;
assert!(AutoPersistenceConfig::load_with_checksum(&path).is_err());

std::fs::remove_dir_all(&dir)?;
```

**Key types**: `AutoPersistenceConfig` (in `advanced_memory`)

**Feature flags**: `advanced-memory`

---

## 131. WebSocket Chat Endpoint

The embedded HTTP server supports WebSocket connections for chat. The answer is generated in full and then sent in pieces.

```rust
use ai_assistant::{AiServer, ServerConfig};

// Server-side: WebSocket is automatically available on /ws and /api/v1/ws
// No additional configuration needed — just start the server normally.

let config = ServerConfig::default()
    .with_host("127.0.0.1".to_string())
    .with_port(8090);
let server = AiServer::new(config);
// Serves on the calling thread until `shutdown()` is called
server.run_blocking()?;
```

Client-side (JavaScript):
```javascript
const ws = new WebSocket('ws://localhost:8090/ws');
ws.onopen = () => ws.send(JSON.stringify({ message: 'Hello!' }));
ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === 'done') return;
    process.stdout.write(msg.data);
};
```

**Feature flags**: `advanced-streaming`

---

## 132. TLS / HTTPS (Native)

Enable native TLS termination with the `server-tls` feature flag.

```rust
use ai_assistant::server::{ServerConfig, TlsConfig};

let config = ServerConfig::default()
    .with_tls(Some(TlsConfig::new("/path/to/cert.pem", "/path/to/key.pem")));
// Build with: cargo build --features "full,server-tls"
// Without `server-tls`, or with a certificate that does not load, starting the server
// is an error: a server asked for TLS never answers in plain HTTP.
```

**Feature flags**: `server-tls`

---

## 133. OpenAPI Specification

The server auto-generates and serves an OpenAPI 3.0.0 spec at `/api/v1/openapi.json`.

```bash
curl http://localhost:8090/api/v1/openapi.json | jq .paths
```

Programmatic access:
```rust
use ai_assistant::openapi_export::generate_server_api_spec;
let spec = generate_server_api_spec();
println!("{}", serde_json::to_string_pretty(&spec).unwrap());
```

**Feature flags**: none (always compiled)

---

## 134. Server Plugin System

Extend the HTTP server with plugins for logging, access control, and metrics.

```rust
use ai_assistant::{PluginManager, RequestLoggingPlugin, IpAllowlistPlugin, MetricsCollectorPlugin};

let mut pm = PluginManager::new();
pm.register(Box::new(RequestLoggingPlugin::new()));
pm.register(Box::new(IpAllowlistPlugin::new(vec!["127.0.0.1".to_string()])));
pm.register(Box::new(MetricsCollectorPlugin::new()));
```

**Key types**: `Plugin`, `PluginManager`, `RequestLoggingPlugin`, `IpAllowlistPlugin`, `MetricsCollectorPlugin`

**Feature flags**: none (always compiled)

---

## 135. Server CLI Binary

Run the server from the command line with full configuration support.

```bash
# Basic usage
cargo run --bin ai_assistant_server --features full -- --port 8090

# With config file
cargo run --bin ai_assistant_server --features full -- --config server.json

# With TLS (requires server-tls feature)
cargo run --bin ai_assistant_server --features "full,server-tls" -- \
    --tls-cert cert.pem --tls-key key.pem

# Dry run (validate config, print JSON, exit)
cargo run --bin ai_assistant_server --features full -- --dry-run --config server.json
```

**Feature flags**: `full`

---

## 136. Advanced Model Routing (Bandit + NFA/DFA Pipeline)

**What**: A self-learning routing system that decides which LLM handles each query. Combines a **Multi-Armed Bandit** (continuous learner) with **NFA/DFA automata** (compiled rule engine) in a closed loop.

**Why**: Different models excel at different tasks. Claude Opus is best for complex code, GPT-4 for general reasoning, a small model for simple questions. Manually configuring these rules is brittle. The bandit learns from real feedback; the NFA/DFA serves decisions instantly.

### Quick Start: Zero-Config

```rust
use ai_assistant::{ArmFeedback, PipelineConfig, QueryFeatureExtractor, RoutingPipeline};

// Option 1: Pure bandit — learns from scratch
let mut pipeline = RoutingPipeline::for_models(
    &["claude-opus", "gpt-4", "gpt-4-mini"],
    PipelineConfig::default(),
);

// Route a query. The features (domain, complexity, length...) come from its text
let features = QueryFeatureExtractor::extract("Write a function that sorts a list");
assert_eq!(features.domain, "coding");
let outcome = pipeline.route(&features)?;
println!("Selected: {}", outcome.selected_arm);

// Feed back the result
pipeline.record_outcome(&ArmFeedback {
    arm_id: outcome.selected_arm.clone(),
    success: true,
    quality: Some(0.95),
    latency_ms: Some(1200),
    cost: Some(0.03),
    task_type: Some(features.domain.clone()),
});

// Call this now and then: every `synthesis_interval` outcomes (100 by default) it
// turns what the bandit learnt into NFA→DFA rules. With one outcome it does nothing.
assert!(!pipeline.maybe_resynthesize());
```

### Quick Start: Tiered Models

```rust
use ai_assistant::{RoutingPipeline, PipelineConfig, ModelTier};

// Option 2: Pre-configured tiers — starts with NFA rules + seeds bandit
let pipeline = RoutingPipeline::with_tiered_models(
    &[
        ("claude-opus", ModelTier::Premium),    // code + complex tasks
        ("gpt-4", ModelTier::Standard),         // medium tasks
        ("gpt-4-mini", ModelTier::Economy),     // simple + fallback
    ],
    PipelineConfig::default(),
).unwrap();
```

### Custom NFA Rules

```rust
use ai_assistant::{NfaRuleBuilder, NfaSymbol, NfaDfaCompiler, RoutingPipeline, PipelineConfig};

let nfa = NfaRuleBuilder::new()
    .rule("code_hard")
        .when(NfaSymbol::Domain("code".into()))
        .and(NfaSymbol::ComplexityRange { low_pct: 70, high_pct: 100 })
        .route_to("claude-opus")
        .priority(10)
        .done()
    .rule("math")
        .when(NfaSymbol::Domain("math".into()))
        .route_to("gpt-4")
        .priority(8)
        .done()
    .fallback("gpt-4-mini", 1)
    .build()
    .unwrap();

// Compile to DFA for fast routing
let mut dfa = NfaDfaCompiler::compile(&nfa).unwrap();
dfa.minimize(); // Hopcroft minimization

// Or use in a pipeline (combines with bandit learning)
let pipeline = RoutingPipeline::new(
    ai_assistant::BanditConfig::default(),
    PipelineConfig::default(),
).with_initial_nfa(nfa).unwrap();
```

### Bandit Strategies

```rust
use ai_assistant::{BanditConfig, BanditRouter, BanditStrategy};

// Thompson Sampling (default, recommended)
let config = BanditConfig::default();

// UCB1 (deterministic, good for debugging)
let config = BanditConfig::default().with_strategy(BanditStrategy::Ucb1);

// Epsilon-Greedy (simplest)
let config = BanditConfig::default()
    .with_strategy(BanditStrategy::EpsilonGreedy { epsilon: 0.1 });

let router = BanditRouter::new(config);
```

### Export, Import & Merge

```rust
use ai_assistant::{
    merge_and_compile_nfas, NfaRouter, NfaRuleBuilder, NfaSymbol, PipelineConfig,
    QueryFeatureExtractor, RoutingPipeline,
};

let pipeline = RoutingPipeline::for_models(&["claude-opus", "gpt-4"], PipelineConfig::default());

// Export pipeline state
let json = pipeline.to_json()?;

// Import on another node
let restored = RoutingPipeline::from_json(&json)?;
assert_eq!(restored.bandit().all_arms(None).len(), 2);

// Two NFAs, one rule each
let nfa_a = NfaRuleBuilder::new()
    .rule("code").when(NfaSymbol::Domain("coding".into())).route_to("claude-opus").done()
    .build()?;
let nfa_b = NfaRuleBuilder::new()
    .rule("math").when(NfaSymbol::Domain("math".into())).route_to("gpt-4").done()
    .build()?;

// Merge two NFAs (union construction + DFA recompilation + minimization)
let merged_dfa = merge_and_compile_nfas(&nfa_a, &nfa_b)?;
let query = QueryFeatureExtractor::extract("Solve this equation");
assert_eq!(merged_dfa.route(&query)?.selected_arm, "gpt-4");

// Export/import individual NFA or DFA
let nfa_json = nfa_a.to_json()?;
let restored_nfa = NfaRouter::from_json(&nfa_json)?;
assert_eq!(restored_nfa.state_count(), nfa_a.state_count());
```

### MCP Runtime Control

```rust
use ai_assistant::{register_routing_tools, RoutingPipeline, PipelineConfig};
use ai_assistant::mcp_protocol::McpServer;
use std::sync::{Arc, Mutex};

let pipeline = RoutingPipeline::for_models(&["m1", "m2"], PipelineConfig::default());
let shared = Arc::new(Mutex::new(pipeline));

let mut server = McpServer::new("my-server", "1.0");
register_routing_tools(&mut server, shared);

// Now any MCP client can call:
//   routing.get_stats    — view bandit statistics
//   routing.add_arm      — add a new model
//   routing.remove_arm   — remove a model
//   routing.warm_start   — set priors to influence routing
//   routing.record_outcome — feed back results
//   routing.add_rule     — add NFA rule + recompile DFA
//   routing.force_resynthesize — force bandit→NFA→DFA
//   routing.export/import — transfer pipeline state
//   routing.get_config   — read current configuration
```

### Distributed Sharing (feature `distributed`)

```rust
use ai_assistant::{DistributedNfaState, NfaRuleBuilder, NfaStateMerger, NfaSymbol};

// The rules each node has
let nfa_a = NfaRuleBuilder::new()
    .rule("code").when(NfaSymbol::Domain("coding".into())).route_to("claude-opus").done()
    .build()?;
let nfa_b = NfaRuleBuilder::new()
    .rule("math").when(NfaSymbol::Domain("math".into())).route_to("gpt-4").done()
    .build()?;

// Node A exports its NFA
let state_a = NfaStateMerger::extract_state(&nfa_a, "node-a");

// Node B exports its NFA
let state_b = NfaStateMerger::extract_state(&nfa_b, "node-b");

// Merge at coordinator
let merged: DistributedNfaState = NfaStateMerger::merge(&[state_a, state_b])?;

// All the states of both, plus a new common start
assert_eq!(merged.nfa.states.len(), nfa_a.state_count() + nfa_b.state_count() + 1);
```

### The Closed-Loop Cycle

```
 1. Bandit selects model (Thompson/UCB1/ε-greedy)
 2. Model generates response
 3. Feedback recorded → bandit posterior updated
 4. After N pulls → BanditNfaSynthesizer generates NFA
 5. NfaDfaCompiler compiles NFA → DFA (powerset construction)
 6. DFA minimized (Hopcroft algorithm)
 7. DFA serves fast routing until next cycle
 8. Goto 1
```

**Feature flags**: core (always available), `distributed` for NFA sharing

---

## 137. Routing Enhancements: Composite Rewards, Preferences, and Context

**What**: v28 extends the bandit-based routing pipeline (section 136) with composite reward signals, per-query routing preferences, extended routing context with budget awareness, private arms for local-only models, feature importance diagnostics, and warm-start bootstrapping from evaluation results.

**Why**: The original routing pipeline treated feedback as a single success/failure boolean. Real-world routing needs to balance quality, latency, and cost simultaneously. Different queries have different priorities — a critical customer-facing request should ignore cost entirely, while a batch job should minimize it. Budget-aware routing prevents overspend without manual intervention. Private arms keep proprietary fine-tunes out of distributed sharing. And bootstrapping from evaluation data eliminates the cold-start exploration period.

### Composite Reward Policy

Instead of treating feedback as binary (success/failure), the `RewardPolicy` computes a weighted composite score from quality, latency, and cost:

```rust
use ai_assistant::{RewardPolicy, BanditConfig};

// Custom reward policy (quality + latency + cost)
let mut config = BanditConfig::default();
config.reward_policy = RewardPolicy {
    quality_weight: 0.6,
    latency_weight: 0.3,
    cost_weight: 0.1,
    latency_ref_ms: 3000.0,
    cost_ref: 0.05,
};

// When feedback is recorded, the composite reward is:
//   reward = quality_weight * quality
//          + latency_weight * (1 - latency/latency_ref).clamp(0,1)
//          + cost_weight * (1 - cost/cost_ref).clamp(0,1)
// This single scalar feeds the bandit's Beta posterior update.
```

### Per-Query Routing Preferences

`RoutingPreferences` lets you customize routing behavior per query without changing the pipeline configuration:

```rust
use ai_assistant::{
    ArmFeedback, PipelineConfig, QueryFeatureExtractor, RoutingPipeline, RoutingPreferences,
};

// A pipeline over three models; the features are extracted from the query text
let mut pipeline =
    RoutingPipeline::for_models(&["gpt-4", "claude-3", "local-llama"], PipelineConfig::default());
let features = QueryFeatureExtractor::extract("Write a Rust function that parses a CSV line");

// For critical queries: ignore cost entirely
let prefs = RoutingPreferences::ignore_cost();
let outcome = pipeline.route_with_preferences(&features, &prefs)?;

// The weights do not change which arm is picked. They change how the outcome
// is scored, so record it with the same preferences (stand-in figures here):
pipeline.record_outcome_with_context_and_preferences(
    &ArmFeedback {
        arm_id: outcome.selected_arm.clone(),
        success: true,
        quality: Some(0.9),
        latency_ms: Some(1200),
        cost: Some(0.02),
        task_type: None,
    },
    &features,
    &prefs,
);

// For time-sensitive queries: minimize latency
let prefs = RoutingPreferences::minimize_latency();
assert_eq!(prefs.latency_weight, Some(0.8));

// Exclude or prefer specific models
let prefs = RoutingPreferences {
    excluded_arms: vec!["gpt-4".into()],
    preferred_arms: vec!["claude-3".into()],
    ..Default::default()
};
let outcome = pipeline.route_with_preferences(&features, &prefs)?;
assert_ne!(outcome.selected_arm, "gpt-4");
```

Preferences affect both selection-time (arm filtering and boost) and recording-time (weight overrides for the composite reward).

### Extended Routing Context

`RoutingContext` wraps query features with agent metadata and derives cost, quality and latency weights from the budget that is left. The weights do not choose the model by themselves: they count when you record the outcome with them, and the bandit learns from that. `rag_active`, `agent_tier` and `preferred_provider` are carried and not read:

```rust
use ai_assistant::{PipelineConfig, QueryFeatureExtractor, RoutingContext, RoutingPipeline};

let mut pipeline = RoutingPipeline::for_models(&["gpt-4", "claude-3"], PipelineConfig::default());

let mut ctx = RoutingContext::new(QueryFeatureExtractor::extract(
    "Write a Rust function that parses a CSV line",
));
ctx.rag_active = true;
ctx.budget_remaining = Some(0.05); // Low budget
ctx.agent_tier = Some("premium".into());
let outcome = pipeline.route_with_context(&ctx)?;
println!("Selected: {}", outcome.selected_arm);

// With a budget under ten times the policy's cost_ref (0.01 by default),
// derive_preferences() returns cost 0.5 / quality 0.4 / latency 0.1.
let prefs = ctx.derive_preferences(&pipeline.bandit().config().reward_policy);
assert_eq!(prefs.cost_weight, Some(0.5));
assert_eq!(prefs.quality_weight, Some(0.4));

// Those weights steer the bandit toward cheaper models only through the
// outcomes you record with them (record_outcome_with_context_and_preferences):
// they do not change which arm route_with_context picks.
```

### Private Arms

Mark models as private to keep them out of what `BanditStateMerger` shares while still routing to them locally. **NFA rules are not filtered by default**: `NfaStateMerger::extract_state` exports every rule, private model names included; use `extract_state_filtered` with `router.private_arm_ids()`:

```rust
use ai_assistant::{BanditConfig, BanditRouter, BanditStateMerger};

let mut router = BanditRouter::new(BanditConfig::default());
router.add_arm("gpt-4");
router.add_arm("my-finetune");

// Mark a fine-tuned model as private
router.set_arm_private("my-finetune");

// The model still participates in local routing decisions,
// but BanditStateMerger filters it out when extracting
// state for distributed sharing.
let shared = BanditStateMerger::extract_state(&router, "node-a");
assert_eq!(shared.global_arms.len(), 1);
assert_eq!(shared.global_arms[0].id, "gpt-4");

// An NFA does not know which models are private. To share one without them, use
// NfaStateMerger::extract_state_filtered(&nfa, "node-a", router.private_arm_ids())
```

### Feature Importance Diagnostics

After the pipeline accumulates enough feedback, inspect which query dimensions drive routing decisions:

```rust
use ai_assistant::{
    ArmFeedback, FeatureDimension, PipelineConfig, QueryFeatureExtractor, RoutingDiscoveryConfig,
    RoutingPipeline,
};

// Discovery is off by default
let config = PipelineConfig::default().with_discovery(Some(RoutingDiscoveryConfig::default()));
let mut pipeline = RoutingPipeline::for_models(&["small", "big"], config);

// Stand-in for real traffic: "small" is better on easy queries, "big" on hard ones
let easy = QueryFeatureExtractor::extract("Implement a sort");
let mut hard = easy.clone();
hard.complexity = 0.9;
for _ in 0..10 {
    for (features, arm, quality) in [
        (&easy, "small", 0.9), (&easy, "big", 0.6),
        (&hard, "small", 0.3), (&hard, "big", 0.9),
    ] {
        let feedback = ArmFeedback {
            arm_id: arm.to_string(),
            success: true,
            quality: Some(quality),
            latency_ms: None,
            cost: None,
            task_type: None,
        };
        // Plain `record_outcome` does not feed discovery: it has no features to learn from
        pipeline.record_outcome_with_context(&feedback, features);
    }
}

let discovery = pipeline.contextual_discovery().ok_or("discovery is off")?;
let importance = discovery.feature_importance();
for fi in &importance {
    println!("{:?}: gain={:.3}, splits={}", fi.dimension, fi.total_gain, fi.split_count);
}

// Only the complexity separates the two models here
assert_eq!(importance.len(), 1);
assert_eq!(importance[0].dimension, FeatureDimension::Complexity);
```

### Bootstrapping from Evaluation Results (feature `eval-suite`)

If you have run model comparisons via the eval-suite feature, you can bootstrap the bandit with warm-start priors to eliminate the cold-start exploration period:

```rust
#[cfg(feature = "eval-suite")]
{
    use ai_assistant::{BanditBootstrapper, RewardPolicy, BanditConfig, PipelineConfig};

    // Convert comparison results into Beta priors
    let priors = BanditBootstrapper::from_comparison_matrix(
        &matrix,
        &RewardPolicy::default(),
    );

    // Create a pipeline that starts warm -- no cold-start exploration waste
    let pipeline = BanditBootstrapper::bootstrap_pipeline(
        &priors,
        BanditConfig::default(),
        PipelineConfig::default(),
    );
}
```

**Feature flags**: core (always available), `eval-suite` for BanditBootstrapper, `distributed` for private arm filtering in distributed sharing

---

## 138. Butler Advisor — Optimization Guidance

**What**: The Butler Advisor analyzes your environment (detected providers, GPU, Docker, network) and your deployment context to generate prioritized optimization recommendations across six categories: Efficiency, Quality, Cost, Security, Scalability, and Observability.

**Why**: After `Butler::scan()` tells you what is available, the natural next question is "what should I enable?" The advisor answers this automatically, producing actionable recommendations ranked by priority, with each recommendation pointing to the specific feature flag to enable.

### Basic Usage via AiAssistant

The simplest path is `butler_advise()`, which runs the full pipeline (environment scan + advisor analysis) in one call:

```rust
use ai_assistant::AiAssistant;

let mut assistant = AiAssistant::default();

if let Some(report) = assistant.butler_advise() {
    println!("Total recommendations: {}", report.summary.total);
    println!("Already enabled: {}", report.summary.already_enabled);
    println!("Top priority: {:?}", report.summary.top_priority);

    // Show only pending (not-yet-enabled) recommendations
    for rec in report.pending() {
        println!("[{:?}] {:?} — {}", rec.priority, rec.category, rec.title);
        println!("  Action: {}", rec.action);
        // Some recommendations need no feature: they are always compiled in
        if let Some(flag) = &rec.feature_flag {
            println!("  Feature flag: {}", flag);
        }
    }
}
```

### Context-Aware Recommendations with AdvisorConfig

For more targeted advice, provide an `AdvisorConfig` saying what is already switched on. It is not a description of your deployment: it cannot be told that this is production or that it handles user data, and the priority of each recommendation is fixed.

```rust
use ai_assistant::{AdvisorConfig, AiAssistant};

let mut assistant = AiAssistant::default();

// AdvisorConfig says what is ALREADY switched on, so that the advisor can tell
// what is left to do. Everything defaults to "not enabled".
let config = AdvisorConfig::default()
    .with_pii_detection_enabled(true)   // "Enable PII detection" (Critical) is marked as done
    .with_rag_enabled(true)             // "Enable RAG for factual accuracy" is marked as done
    .with_rate_limiting_enabled(true)   // "Enable request rate limiting" is marked as done
    .with_active_features(vec![         // Features already compiled in
        "prompt-signatures".into(),
    ]);

if let Some(report) = assistant.butler_advise_with_config(&config) {
    // PII detection, RAG and rate limiting won't appear: they are flagged as enabled
    // Prompt optimisation won't appear: "prompt-signatures" is in active_features
    // Content encryption WILL appear: it is only suggested once RAG is on
    for rec in report.pending() {
        println!("[{:?}] {}: {}", rec.priority, rec.title, rec.description);
    }
}
```

### Filtering by Category

Use `by_category()` to focus on a specific optimization dimension:

```rust
use ai_assistant::{AiAssistant, OptimizationCategory};

let mut assistant = AiAssistant::default();

if let Some(report) = assistant.butler_advise() {
    // Show only security recommendations
    let security_recs = report.by_category(OptimizationCategory::Security);
    for rec in &security_recs {
        println!("[{:?}] {}: {}", rec.priority, rec.title, rec.action);
    }

    // Show only cost-saving recommendations
    let cost_recs = report.by_category(OptimizationCategory::Cost);
    for rec in &cost_recs {
        // `None`: always available, there is no feature to enable
        println!("  {} — feature: {}", rec.title, rec.feature_flag.as_deref().unwrap_or("none"));
    }
}
```

### Filtering by Minimum Priority

Use `by_min_priority()` to see only recommendations at or above a given urgency:

```rust
use ai_assistant::{AiAssistant, RecommendationPriority};

let mut assistant = AiAssistant::default();

if let Some(report) = assistant.butler_advise() {
    // Only Critical and High priority items
    let urgent = report.by_min_priority(RecommendationPriority::High);
    println!("{} urgent recommendations:", urgent.len());
    for rec in &urgent {
        println!("  [{:?}] {} — {}", rec.priority, rec.title, rec.description);
    }
}
```

### Direct Butler API

You can also use the Butler and ButlerAdvisor types directly without going through AiAssistant:

```rust
use ai_assistant::butler::{AdvisorConfig, Butler};

let mut butler = Butler::new();
let env_report = butler.scan();

// Without config (assumes nothing is enabled yet)
let advisor_report = butler.advise(&env_report);

// With config (knows what is already enabled)
let config = AdvisorConfig::default()
    .with_pii_detection_enabled(true)
    .with_audit_logging_enabled(true);
let advisor_report = butler.advise_with_config(&env_report, &config);

// Summary breakdown
println!("By category: {:?}", advisor_report.summary.by_category);
println!("By priority: {:?}", advisor_report.summary.by_priority);
```

### The Six Optimization Categories

| Category | Focus | Example Recommendations |
|----------|-------|------------------------|
| **Efficiency** | Reduce latency and resource usage | Response caching, semantic dedup, bandit routing, batch APIs, constrained decoding, GPU acceleration |
| **Quality** | Improve correctness and safety | Guardrail pipelines, RAG, cloud routing for complex tasks, eval-suite, HITL, DSPy optimization |
| **Cost** | Lower spend | Local routing for simple queries, budget limits, per-request cost tracking, cost benchmarking, cache TTL |
| **Security** | Protect data and access | PII detection (Critical), RBAC, AES-256-GCM encryption, audit logging, rate limiting, input sanitization |
| **Scalability** | Handle growth | Distributed CRDTs, memory persistence, QUIC networking, container sandboxing |
| **Observability** | Visibility into behavior | OpenTelemetry tracing, metrics logging, agent devtools |

**Feature flags**: `butler` (required), `autonomous` (Butler depends on autonomous)

---

## 139. Eval Suite — Benchmark Suites

The `eval-suite` feature provides a comprehensive benchmark framework for evaluating LLM performance across multiple domains.

### Available Benchmark Suites

| Suite | Focus | Description |
|-------|-------|-------------|
| `HumanEval` | Code generation | Python function synthesis from docstrings |
| `Mbpp` | Basic programming | Short Python programs from descriptions |
| `Mmlu` | General knowledge | Multi-task language understanding across 57 subjects |
| `Gsm8k` | Math reasoning | Grade-school math word problems |
| `LiveCodeBench` | Live coding | Real-time coding tasks with live evaluation |
| `AiderPolyglot` | Multi-language | Cross-language coding assessment (Python, JS, Rust, Go, etc.) |
| `TerminalBench` | Command-line | Shell and terminal interaction tasks |
| `Apps` | Algorithms | Algorithm and competitive programming problems |
| `CodeContests` | Competitions | Contest-level programming challenges |

The suite type is a label (the enum also has `SweBench`, `Arc`, `AgentBench`, `TaskBench`, `Gaia` and `Custom(String)`). The crate does not bundle or download any of these benchmarks: a dataset is whatever JSON/JSONL you load or build. The runner does not price its calls either, so `total_cost` is always 0.

### Running Benchmarks

```rust
use ai_assistant::eval_suite::{
    make_mc_problem, BenchmarkDataset, BenchmarkSuiteRunner, BenchmarkSuiteType, ComparisonConfig,
    ComparisonMatrix, ModelIdentifier, RunConfig, Subtask, SubtaskAnalyzer,
};
use std::collections::HashMap;

// The problems: from a file of yours (BenchmarkDataset::from_jsonl(path, suite))
// or built inline, as here
let dataset = BenchmarkDataset::from_problems(
    "capitals",
    BenchmarkSuiteType::Mmlu,
    vec![
        make_mc_problem("q1", "Capital of France?", vec!["A) Paris", "B) Rome"], "A"),
        make_mc_problem("q2", "Capital of Italy?", vec!["A) Paris", "B) Rome"], "B"),
    ],
);

// Configure the run
let config = RunConfig::default()
    .with_samples_per_problem(1)
    .with_temperature(0.2)
    .with_max_tokens(Some(1024))
    .with_model_id(ModelIdentifier {
        name: "llama3.1:8b".to_string(),
        provider: "ollama".to_string(),
        variant: None,
    });

// Run the benchmark. The runner reaches the model through a closure, prompt in and
// answer out: this one is a stand-in that always answers "A".
let runner = BenchmarkSuiteRunner::new(|_prompt: &str| -> Result<String, String> {
    Ok("A".to_string())
});
let result = runner.run_dataset(&dataset, &config)?;

println!("Suite: {}", result.suite_type);
println!("Accuracy: {:.1}%", result.accuracy() * 100.0);
println!("Mean latency: {:.0}ms", result.mean_latency_ms());
// What the model charges for the tokens, which are estimated from the text. Free for a
// local model, and unknown for one with no price: give it with `with_cost_estimator`.
if result.is_priced() {
    println!("Total cost: ${:.4}", result.total_cost);
} else {
    println!("Total cost: unknown, no price for this model");
}

// Compare multiple models: one run per model over the same dataset
// (here the same stand-in answers for both)
let config_b = config.clone().with_model_id(ModelIdentifier {
    name: "gpt-4o".to_string(),
    provider: "openai".to_string(),
    variant: None,
});
let result_b = runner.run_dataset(&dataset, &config_b)?;
let runs = vec![result, result_b];
let matrix = ComparisonMatrix::from_runs(&runs, &ComparisonConfig::default());
println!("{}", matrix.to_json());

// Per-subtask analysis: say which subtask each problem id exercises
let mut tags: HashMap<String, Subtask> = HashMap::new();
tags.insert("q1".to_string(), Subtask::InformationGathering);
tags.insert("q2".to_string(), Subtask::ReasoningChain);
let analysis = SubtaskAnalyzer::analyze(&runs, &tags);
for perf in &analysis.performances {
    println!("{} / {}: {:.1}%", perf.subtask, perf.model_id, perf.score * 100.0);
}
```

### Heuristic Scoring

When full execution is not possible, the benchmark runner uses heuristic scoring that analyzes code structure, correctness patterns, and edge case handling.

### Integration with Advanced Routing

The `BanditBootstrapper` (feature `eval-suite`) converts benchmark results into bandit priors, eliminating the cold-start exploration penalty:

```rust
use ai_assistant::advanced_routing::{
    BanditBootstrapper, BanditConfig, PipelineConfig, QueryFeatureExtractor, RewardPolicy,
};
use ai_assistant::eval_suite::{ComparisonMatrix, ModelIdentifier};

// The matrix is what `ComparisonMatrix::from_runs` gives you (see above). Written out
// here with made-up results, one row of scores per model.
let model = |provider: &str, name: &str| ModelIdentifier {
    name: name.to_string(),
    provider: provider.to_string(),
    variant: None,
};
let matrix = ComparisonMatrix {
    models: vec![model("openai", "gpt-4o"), model("ollama", "llama3.1:8b")],
    metrics: ["accuracy", "mean_score", "mean_latency_ms", "total_cost"].map(String::from).to_vec(),
    scores: vec![vec![0.90, 0.90, 800.0, 0.02], vec![0.70, 0.70, 300.0, 0.01]],
    significance: vec![vec![1.0; 2]; 2],
    elo_ratings: Default::default(),
    costs: vec![0.02, 0.01],
    cost_effectiveness: vec![45.0, 70.0], // accuracy / cost
};

// The policy weighs quality against cost; the matrix's latency is not used
let priors = BanditBootstrapper::from_comparison_matrix(&matrix, &RewardPolicy::default());
let arms = &priors["global"];
assert!(arms["openai/gpt-4o"].alpha > arms["ollama/llama3.1:8b"].alpha);

let mut pipeline = BanditBootstrapper::bootstrap_pipeline(
    &priors,
    BanditConfig::default(),
    PipelineConfig::default(),
);
// The pipeline starts with warm priors: the first query is already routed with them
let outcome = pipeline.route(&QueryFeatureExtractor::extract("implement a function"))?;
println!("Selected: {}", outcome.selected_arm);
```

**Feature flags**: `eval-suite`

---

## 140. MCP Configuration & Evaluation Tools

Twelve MCP tools to look at the configuration and to run an evaluation from a client.

### Configuration Tools (6)

`register_config_tools(&mut server, config, allow_writes)`:

| Tool | Description |
|------|-------------|
| `config.get` | Read the current configuration |
| `config.set` | Change one field: `model`, `temperature`, `max_history`, `provider` or the URL of a local provider. Never an API key |
| `config.list_providers` | The providers, with their URL and whether they are in the cloud |
| `config.validate` | Values out of range, no model chosen, a cloud provider without a key. It connects to nothing |
| `config.get_provider_url` | The URL of one provider |
| `config.can_write` | Whether `config.set` is allowed |

### Evaluation Tools (6)

`register_eval_tools(&mut server, generator)`, where `generator` is your call to the model:

| Tool | Description |
|------|-------------|
| `eval.list_suites` | The kinds of suite the crate knows, with a description |
| `eval.create_dataset` | Creates a dataset with the problems you give: `question`, `answer` and, if it is multiple choice, `options` |
| `eval.run` | Runs the model over a dataset created before |
| `eval.get_result` | The result of a run |
| `eval.compare` | Compares two or more runs |
| `eval.report` | A report of one or more runs, as JSON |

A score over the placeholder questions says nothing about the model. To measure one, build a
`BenchmarkDataset` with your problems in Rust, or load a public one (see the evaluation sections).

### Usage via MCP

```json
{
  "method": "tools/call",
  "params": { "name": "config.list_providers", "arguments": {} }
}
```

```json
{
  "method": "tools/call",
  "params": {
    "name": "eval.run",
    "arguments": { "dataset": "wiring-test", "model_name": "llama3" }
  }
}
```

### Security

`config.set` answers with an error unless `allow_writes` is true. In `ai_mcp_server` that is
`--allow-config-writes`, and it is off by default; that program publishes the configuration
tools and not the evaluation ones.

**Feature flags**: `tools` (config tools), `eval-suite` (eval tools)

---

## 141. OpenAI-Compatible API Server

The embedded HTTP server can serve as a **drop-in OpenAI-compatible provider**, allowing any tool in the OpenAI ecosystem to connect — Open WebUI, LangChain, LiteLLM, Cursor, Continue, and more.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/chat/completions` | Chat completion (streaming and non-streaming) |
| GET | `/v1/models` | List available models |

Both also available at `/api/v1/` prefix.

### Starting the Server

```rust
use ai_assistant::{AiServer, ServerConfig, ServerEnrichmentConfig};

// The enrichment configs have no `with_*` setters: start from the default and
// assign the public fields.
let mut enrichment = ServerEnrichmentConfig::default();
enrichment.enable_guardrails = true;
enrichment.enable_rag = true;
enrichment.enable_memory = false;
enrichment.block_on_input_violation = true;
enrichment.redact_output_pii = true;
enrichment.guardrail_threshold = 0.8;

let config = ServerConfig::default()
    .with_host("0.0.0.0".to_string())
    .with_port(8090)
    .with_enrichment(enrichment);

let server = AiServer::new(config);
let handle = server.start_background()?;
println!("OpenAI-compatible server at {}/v1/chat/completions", handle.url());
```

### Client Usage

**curl:**

```bash
curl http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is Rust?"}
    ],
    "temperature": 0.7,
    "max_tokens": 1024
  }'
```

**Python (OpenAI SDK):**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8090/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="llama3",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain ownership in Rust."},
    ],
    temperature=0.7,
)
print(response.choices[0].message.content)
```

**Python (streaming):**

```python
stream = client.chat.completions.create(
    model="llama3",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

**JavaScript:**

```javascript
const response = await fetch('http://localhost:8090/v1/chat/completions', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    model: 'llama3',
    messages: [{ role: 'user', content: 'Hello!' }],
  }),
});
const data = await response.json();
console.log(data.choices[0].message.content);
```

### Response Format

**Non-streaming:**

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1709654400,
  "model": "llama3",
  "choices": [{
    "index": 0,
    "message": { "role": "assistant", "content": "Rust is..." },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 25,
    "completion_tokens": 150,
    "total_tokens": 175
  }
}
```

**Streaming (SSE):**

```
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Rust"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" is"},"finish_reason":null}]}

data: [DONE]
```

### Enrichment Pipeline

When enrichment is enabled, requests go through a full pipeline:

1. **Cost pre-check** — reject if budget exceeded (HTTP 429)
2. **Input guardrails** — block jailbreaks, PII, toxicity, injection
3. **RAG context** — retrieve and inject relevant knowledge
4. **LLM generation** — forward to the configured provider
5. **Output guardrails** — redact PII, filter toxic responses

All enrichment features are configurable — see section 142 for full details.

### Compatible Tools

Any tool that speaks the OpenAI API can connect:

| Tool | Configuration |
|------|--------------|
| Open WebUI | Set "OpenAI API URL" to `http://host:8090/v1` |
| LangChain | `ChatOpenAI(base_url="http://host:8090/v1")` |
| LiteLLM | `model="openai/llama3"`, `api_base="http://host:8090/v1"` |
| Cursor | Custom API endpoint in settings |
| Continue | `"apiBase": "http://host:8090/v1"` |

### Error Format

Errors follow the OpenAI format:

```json
{
  "error": {
    "message": "Input blocked by guardrails: injection attempt detected",
    "type": "invalid_request_error",
    "code": 400
  }
}
```

**Feature flags**: `full`

---

## 142. Enrichment Config — Full Pipeline Configuration

The `EnrichmentConfig` exposes **52 configurable fields** across 7 sub-configs, giving full control over the enrichment pipeline of the server. The guardrails and the budget (`cost`) hold in every route that asks the model: the OpenAI-compatible ones, `/chat`, `/chat/stream`, `/ws` and the Ollama ones. RAG, compaction and thinking are applied in the OpenAI-compatible ones.

### Overview

```
EnrichmentConfig
├── 6 top-level fields (enable_rag, enable_guardrails, ...)
├── guardrails: GuardrailEnrichmentConfig (18 fields)
├── rag: RagEnrichmentConfig (8 fields)
├── context: ContextEnrichmentConfig (5 fields)
├── compaction: CompactionEnrichmentConfig (6 fields)
├── model_selection: ModelSelectionEnrichmentConfig (5 fields)
├── cost: CostEnrichmentConfig (5 fields)
└── thinking: ThinkingEnrichmentConfig (7 fields)
```

### Top-Level Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enable_rag` | bool | false | Enable RAG context retrieval for every request |
| `enable_guardrails` | bool | false | Enable the guardrail pipeline on input **and** output |
| `enable_memory` | bool | false | Not done yet: with it on the server does not start |
| `block_on_input_violation` | bool | true | Return 400 when guardrails detect violations |
| `redact_output_pii` | bool | true | Mask PII in generated responses |
| `block_on_output_violation` | bool | true | Withhold a response the output guards blocked |
| `output_violation_message` | String | `[Response withheld by content policy]` | What to serve in its place |
| `guardrail_threshold` | f32 | 0.8 | Minimum confidence to trigger a guardrail |

**Output enforcement (V321).** A withheld response is reported with
`finish_reason: "content_filter"`, which OpenAI-compatible clients already
understand, and the replacement text deliberately does not say which guard
objected -- the guard name goes to the server log, because telling the caller is
handing them an oracle for probing their way past it. The order is *redact, then
re-check*: if the objection came from the PII guard, redaction resolves it and
the response is served redacted rather than withheld.

**Streaming routes are guarded too, with a bound worth knowing.** The SSE
endpoints run the streaming counterpart of the output guards token by token
(`Flag` forwards, `Pause` holds within a 256 KB cap, `Block` stops the stream and
emits `content_filter`). But the streaming pipeline evaluates only once its
buffer holds at least `min_buffer_size` whitespace tokens (10) and
`eval_interval` chunks have passed (5) -- so guarding a stream means **detection
within a bounded number of tokens, not before the first bad one**. A client can
receive the opening of something the guards later stop. If a route cannot accept
that, serve it non-streaming, where the guards see the finished text.

### Guardrails Sub-Config (`guardrails`)

Individual toggles for each guard type, plus output guardrail configuration:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `attack_guard` | bool | true | Detect prompt injection and jailbreak attempts |
| `pii_guard` | bool | true | Detect PII in input (emails, phones, SSNs) |
| `toxicity_guard` | bool | true | Detect toxic or offensive content |
| `content_length_guard` | bool | true | Reject excessively long inputs |
| `rate_limit_guard` | bool | false | Enable per-IP rate limiting |
| `rate_limit_max_requests` | usize | 60 | Max requests per window |
| `rate_limit_window_secs` | u64 | 60 | Rate limit window in seconds |
| `blocked_patterns` | Vec\<String\> | [] | Custom regex patterns to block (e.g., `["DROP TABLE", "rm -rf"]`) |
| `output_pii_guard` | bool | true | Enable PII detection on responses |
| `output_pii_action` | String | "redact" | `"redact"` (mask with char) or `"block"` (reject response) |
| `output_pii_redact_char` | char | '*' | Character used for PII masking |
| `output_pii_check_emails` | bool | true | Check for email addresses |
| `output_pii_check_phones` | bool | true | Check for phone numbers |
| `output_pii_check_ssns` | bool | true | Check for SSN patterns |
| `output_pii_check_credit_cards` | bool | true | Check for credit card numbers |
| `output_pii_check_ip_addresses` | bool | true | Check for IP addresses |
| `output_toxicity_guard` | bool | false | Enable toxicity filtering on responses |
| `output_toxicity_threshold` | f64 | 0.7 | Toxicity score threshold (0.0-1.0) |

### RAG Sub-Config (`rag`)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `knowledge_rag` | bool | true | Enable knowledge base retrieval |
| `conversation_rag` | bool | false | Enable conversation history retrieval |
| `max_knowledge_tokens` | usize | 2000 | Max tokens for knowledge context |
| `max_conversation_tokens` | usize | 1500 | Max tokens for conversation context |
| `top_k_chunks` | usize | 5 | Number of top chunks to retrieve |
| `min_relevance_score` | f32 | 0.1 | Minimum relevance score for chunks |
| `dynamic_context` | bool | false | Adjust context size based on query complexity |
| `auto_store_messages` | bool | false | Automatically store messages in RAG database |

### Context Sub-Config (`context`)

Not done yet: with `enabled` on the server does not start.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | false | Enable context window management |
| `total_budget` | usize | 4096 | Total token budget for context |
| `response_reserve` | usize | 1024 | Tokens reserved for the response |
| `overflow_detection` | bool | true | Detect and handle context overflow |
| `hybrid_compaction` | bool | false | Use hybrid compaction strategy |

### Compaction Sub-Config (`compaction`)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | false | Enable conversation compaction |
| `max_messages` | usize | 50 | Trigger compaction above this count |
| `target_messages` | usize | 20 | Target message count after compaction |
| `preserve_recent` | usize | 10 | Always preserve the N most recent messages |
| `preserve_first` | usize | 2 | Always preserve the first N messages |
| `min_importance` | f64 | 0.8 | Minimum importance score to preserve a message |

### Model Selection Sub-Config (`model_selection`)

Not done yet: with `enabled` on the server does not start.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | false | Enable automatic model selection |
| `optimize_cost` | bool | false | Prefer cheaper models when quality allows |
| `optimize_speed` | bool | false | Prefer faster models when quality allows |
| `min_quality` | f64 | 0.7 | Minimum quality threshold (0.0-1.0) |
| `enable_learning` | bool | true | Learn from past selections to improve routing |

### Cost Sub-Config (`cost`)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | false | Enable cost tracking and budget limits |
| `daily_limit` | Option\<f64\> | None | Maximum daily spend (USD) |
| `monthly_limit` | Option\<f64\> | None | Maximum monthly spend (USD) |
| `per_request_limit` | Option\<f64\> | None | Maximum cost per request (USD) |
| `warning_threshold` | f64 | 0.8 | Percentage of limit to trigger warnings |

Before each request the server estimates its cost from the price of the model, and after the answer it notes what it cost. A request that does not fit gets HTTP 429 and is not sent. A model that runs on this machine costs nothing; one whose price is not known is refused, because a limit in dollars cannot be kept for it. Days and months are UTC, and what is spent is kept in memory: a server that restarts begins at zero.

```json
{
  "error": {
    "message": "Request not sent, over budget: daily budget exceeded: $10.0312 / $10.00 limit",
    "type": "rate_limit_error",
    "code": "budget_exceeded"
  }
}
```

### Thinking Sub-Config (`thinking`)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | bool | false | Enable adaptive thinking |
| `min_depth` | ThinkingDepth | Trivial | Minimum reasoning depth |
| `max_depth` | ThinkingDepth | Expert | Maximum reasoning depth |
| `inject_cot_instructions` | bool | true | Add chain-of-thought instructions to prompts |
| `parse_thinking_tags` | bool | true | Parse `<think>...</think>` tags in responses |
| `strip_thinking_from_response` | bool | true | Remove thinking tags from final response |
| `adjust_temperature` | bool | true | Auto-adjust temperature based on depth |

`ThinkingDepth` values: `trivial`, `simple`, `moderate`, `complex`, `expert`.

### Full JSON Example

```json
{
  "enrichment": {
    "enable_rag": true,
    "enable_guardrails": true,
    "enable_memory": false,
    "block_on_input_violation": true,
    "redact_output_pii": true,
    "guardrail_threshold": 0.8,
    "guardrails": {
      "attack_guard": true,
      "pii_guard": true,
      "toxicity_guard": true,
      "content_length_guard": true,
      "rate_limit_guard": true,
      "rate_limit_max_requests": 100,
      "rate_limit_window_secs": 60,
      "blocked_patterns": ["DROP TABLE", "rm -rf"],
      "output_pii_guard": true,
      "output_pii_action": "redact",
      "output_pii_redact_char": "*",
      "output_pii_check_emails": true,
      "output_pii_check_phones": true,
      "output_pii_check_ssns": true,
      "output_pii_check_credit_cards": true,
      "output_pii_check_ip_addresses": true,
      "output_toxicity_guard": false,
      "output_toxicity_threshold": 0.7
    },
    "rag": {
      "knowledge_rag": true,
      "conversation_rag": false,
      "max_knowledge_tokens": 2000,
      "max_conversation_tokens": 1500,
      "top_k_chunks": 5,
      "min_relevance_score": 0.1,
      "dynamic_context": false,
      "auto_store_messages": false
    },
    "context": {
      "enabled": false,
      "total_budget": 4096,
      "response_reserve": 1024,
      "overflow_detection": true,
      "hybrid_compaction": false
    },
    "compaction": {
      "enabled": true,
      "max_messages": 50,
      "target_messages": 20,
      "preserve_recent": 10,
      "preserve_first": 2,
      "min_importance": 0.8
    },
    "model_selection": {
      "enabled": false,
      "optimize_cost": false,
      "optimize_speed": false,
      "min_quality": 0.7,
      "enable_learning": true
    },
    "cost": {
      "enabled": true,
      "daily_limit": 10.0,
      "monthly_limit": 100.0,
      "per_request_limit": 0.50,
      "warning_threshold": 0.8
    },
    "thinking": {
      "enabled": true,
      "min_depth": "trivial",
      "max_depth": "expert",
      "inject_cot_instructions": true,
      "parse_thinking_tags": true,
      "strip_thinking_from_response": true,
      "adjust_temperature": true
    }
  }
}
```

### Backward Compatibility

All 54 sub-config fields use `#[serde(default)]`. An empty JSON `{}` or old 6-field config works exactly as before — all sub-features disabled.

### Programmatic Configuration

```rust
use ai_assistant::{
    CostEnrichmentConfig, GuardrailEnrichmentConfig, RagEnrichmentConfig, ServerConfig,
    ServerEnrichmentConfig, ThinkingEnrichmentConfig,
};

// The enrichment configs have no `with_*` setters: start from the default and
// assign the public fields.
let mut guardrails = GuardrailEnrichmentConfig::default();
guardrails.attack_guard = true;
guardrails.pii_guard = true;
guardrails.toxicity_guard = false;    // disable toxicity checking
guardrails.rate_limit_guard = true;   // enable rate limiting
guardrails.rate_limit_max_requests = 100;
guardrails.blocked_patterns = vec!["DROP TABLE".into(), "rm -rf".into()];
guardrails.output_pii_action = "block".to_string();  // block instead of redact

let mut rag = RagEnrichmentConfig::default();
rag.knowledge_rag = true;
rag.top_k_chunks = 10;
rag.min_relevance_score = 0.3;

let mut cost = CostEnrichmentConfig::default();
cost.enabled = true;
cost.daily_limit = Some(10.0);
cost.monthly_limit = Some(100.0);

let mut thinking = ThinkingEnrichmentConfig::default();
thinking.enabled = true;

let mut enrichment = ServerEnrichmentConfig::default();
enrichment.enable_guardrails = true;
enrichment.enable_rag = true;
enrichment.guardrails = guardrails;
enrichment.rag = rag;
enrichment.cost = cost;
enrichment.thinking = thinking;

let config = ServerConfig::default()
    .with_port(8090)
    .with_enrichment(enrichment);
```

### What Each Sub-Config Controls

| Sub-Config | Pipeline Stage | Effect |
|------------|---------------|--------|
| `guardrails` | Input + Output | Selects which guards are active, configures rate limits and patterns |
| `rag` | Pre-generation | Controls knowledge retrieval parameters |
| `context` | None yet | The server does not start with it on |
| `compaction` | Pre-generation | Compacts long conversation histories |
| `model_selection` | None yet | The server does not start with it on |
| `cost` | Pre-check + Post | Budget enforcement with automatic HTTP 429 |
| `thinking` | Pre-generation | Adjusts reasoning depth and chain-of-thought |

**Feature flags**: `full`

---

## Section 56: Microservice Deployment with axum (v30)

### Standalone Server

The simplest deployment: a single binary that combines the HTTP API, optional REPL, and Butler auto-configuration.

```bash
# Build
cargo build --release --features "full,server-axum" --bin ai_assistant_standalone

# Run
./target/release/ai_assistant_standalone --port 8090

# With REPL
./target/release/ai_assistant_standalone --port 8090 --repl

# Auto-detect environment
./target/release/ai_assistant_standalone --auto-config
```

### Cluster Mode

For horizontal scaling, deploy multiple nodes connected via QUIC mesh with CRDT-based state synchronization.

```bash
# Build cluster node
cargo build --release --features "full,server-cluster" --bin ai_cluster_node

# Start seed node
./target/release/ai_cluster_node --node-id node1 --port 8091 --quic-port 9091 \
  --ca-dir ./ca --join-token "cluster-secret"

# Join cluster. The two nodes need the same CA
./target/release/ai_cluster_node --node-id node2 --port 8092 --quic-port 9092 \
  --ca-dir ./ca --join-token "cluster-secret" --bootstrap-peers "127.0.0.1:9091"
```

### Docker Compose Cluster

```bash
# 3-node cluster
docker compose up

# With Redis backend
docker compose --profile redis up

# With pgvector
docker compose --profile pgvector up

# All services
docker compose --profile redis --profile pgvector up
```

### API Proxy / Gateway

For routing traffic to multiple backend nodes:

```bash
cargo build --release --features "server-axum" --bin ai_proxy

./target/release/ai_proxy --port 8080 \
  --backends "127.0.0.1:8091,127.0.0.1:8092,127.0.0.1:8093"
```

### Redis Backend Configuration

Alternative to CRDT-based synchronization when Redis is already deployed:

```bash
cargo build --release --features "full,server-axum,redis-backend"
```

### Swagger UI

Enable interactive API documentation:

```bash
cargo build --release --features "full,server-axum,server-openapi"
# Visit http://localhost:8090/swagger-ui
```

### pgvector Setup

See `docs/PGVECTOR_SETUP.md` for detailed installation instructions (Docker, Linux, macOS, Windows).

---

## Section 57: FreshContext Mode (v37)

### 143. FreshContext Mode

**What**: An alternative context composition strategy that sends only the user's latest message to the LLM, freeing ~54% more tokens for knowledge retrieval via RAG.

**Why**: In standard `Conversation` mode, the full conversation history consumes token budget. When the primary value comes from knowledge retrieval (e.g., document Q&A), the history is wasted context. FreshContext discards history from the LLM prompt while preserving it in the local conversation buffer for GUI display and persistence.

**How it works**:

```rust
use ai_assistant::{AiAssistant, ContextMode};

let mut assistant = AiAssistant::new();

// Switch to FreshContext
assistant.set_context_mode(ContextMode::FreshContext);
assert_eq!(assistant.context_mode(), ContextMode::FreshContext);

// History is still stored locally
assistant.send_message("What is Rust?".to_string(), "");
// ... (response arrives) ...
assistant.send_message("Tell me more".to_string(), "");
// Only "Tell me more" is sent to the LLM — but both messages are in assistant.conversation

// Switch back
assistant.set_context_mode(ContextMode::Conversation);
// Now all messages are sent again
```

**Token budget comparison** (8K context window):

| Mode | Conversation tokens | Available for knowledge |
|------|-------------------|------------------------|
| Conversation (10 exchanges) | ~3,500 | ~2,500 |
| FreshContext | 0 | ~6,000 |

**Feature flag**: `rag` (for full integration with knowledge retrieval)

---

### 144. MCP Knowledge Tools

**What**: Four MCP tools that expose the RAG database and knowledge graph to external MCP clients, enabling AI agents to search your indexed documents and query entity relationships.

**Tools registered via `register_knowledge_tools()`**:

| Tool | Description | Parameters |
|------|-------------|------------|
| `search_knowledge` | BM25 search over indexed chunks | `query` (required), `max_results`, `max_tokens` |
| `list_knowledge_sources` | List all indexed document sources | — |
| `query_graph` | Search entities/relations in knowledge graph | `query` (required) |
| `get_entity` | Get a specific entity by name | `name` (required) |

**Lazy-open pattern**: The RagDb connection uses `Arc<Mutex<Option<RagDb>>>` — the SQLite connection is opened on first tool invocation, not at registration time. This solves the constraint that `rusqlite::Connection` is `!Send` while MCP handlers require `Send + Sync + 'static`.

```rust
use ai_assistant::mcp_protocol::McpServer;
use ai_assistant::mcp_protocol::knowledge_tools::register_knowledge_tools;
use std::path::PathBuf;

let mut server = McpServer::new("my-server", "1.0.0");
let db_path = PathBuf::from("knowledge.db");
let graph = None; // or Some(Arc::new(Mutex::new(knowledge_graph)))

register_knowledge_tools(&mut server, db_path, graph);
// Tools are now available to MCP clients
```

All tools have annotations: `readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`.

**Feature flag**: `rag`

---

### 145. Memory Integration

**What**: Optional `MemoryManager` integration in `AiAssistant` that automatically injects session context into FreshContext mode messages, preventing the "stateless" problem of FreshContext.

**How it works**:

```rust
use ai_assistant::{AiAssistant, ContextMode};
use ai_assistant::memory::MemoryConfig;

let mut assistant = AiAssistant::new();

// Enable memory
assistant.enable_memory(MemoryConfig::default());
assert!(assistant.has_memory());

// Access the memory manager
if let Some(mm) = assistant.memory_manager_mut() {
    mm.remember_fact("User prefers Rust", 0.9);
}

// In FreshContext mode, memory is auto-injected
assistant.set_context_mode(ContextMode::FreshContext);
assistant.send_message("Help me write code".to_string(), "");
// The prompt sent to the LLM includes:
//   --- MEMORY CONTEXT ---
//   Current context: ...
//   Relevant memories:
//   - User prefers Rust

// Disable memory
assistant.disable_memory();
assert!(!assistant.has_memory());
```

**Memory processing**: Both user messages and assistant responses are automatically processed through `MemoryManager::process_message()` in `poll_response()`, enabling the system to learn facts, preferences, and entities from the conversation.

**Token budget**: 512 tokens are reserved for memory context in FreshContext mode, subtracted from the knowledge retrieval budget.

---

### 146. FreshContext Advisor API

**What**: A library-level diagnostic API that reports the health, effectiveness, and configuration warnings of FreshContext mode. Usable from both GUI code and programmatic library consumers.

**Types**:

```rust
use ai_assistant::{
    FreshContextStatus,
    FreshContextWarning,
    FreshContextEffectiveness,
};
```

| Type | Purpose |
|------|---------|
| `FreshContextWarning` | Enum with 5 variants: `NoRag`, `NoSourcesIndexed`, `NoGraph`, `NoMemory`, `SmallBudget(usize)` |
| `FreshContextEffectiveness` | `Optimal` / `Good` / `Limited` / `Ineffective` |
| `FreshContextStatus` | Full status report with mode, flags, token budget, warnings, effectiveness |

**Usage from code** (no GUI required):

```rust
use ai_assistant::{AiAssistant, ContextMode};
use ai_assistant::memory::MemoryConfig;

let mut assistant = AiAssistant::new();
assistant.set_context_mode(ContextMode::FreshContext);
assistant.init_rag(&std::path::PathBuf::from("knowledge.db")).unwrap();
assistant.enable_memory(MemoryConfig::default());

let status = assistant.fresh_context_status(false); // has_graph = false
println!("Effectiveness: {:?}", status.effectiveness);
for w in &status.warnings {
    println!("Warning: {}", w);  // Display impl provides human-readable messages
}
// Output:
// Effectiveness: Good
// Warning: Knowledge graph not active — entity and relation context unavailable
```

**Effectiveness levels**:

| Level | Configuration | Token budget |
|-------|--------------|-------------|
| `Optimal` | RAG + Graph + Memory | Maximum |
| `Good` | RAG + (Graph or Memory) | High |
| `Limited` | RAG only | Moderate |
| `Ineffective` | No RAG | Almost useless |

**`has_graph` parameter**: `KnowledgeGraph` lives outside `AiAssistant` (typically on the GUI app struct), so the caller must pass `true` or `false` to indicate whether a graph is active.

**Feature flag**: `rag`

---

## 147. Diagnostic Logging

**What**: Compile-time gated diagnostic logging throughout the library. When the `diagnostic-logging` feature is enabled, detailed debug/trace logs are emitted at every critical path: prompt construction, RAG search, knowledge graph queries, memory retrieval, provider requests. When disabled, all diagnostic macros compile to nothing — zero overhead.

**Feature flag**: `diagnostic-logging`

```rust
use ai_assistant::{diag_debug, diag_trace, safe_diag_trace};

let (mode, count, score) = ("Conversation", 12, 0.8731_f32);
let prompt = "You are a helpful assistant.";

// Library macros (compile to nothing when the feature is off; with it on, the
// crate that calls them needs `log`):
diag_debug!("[assistant] send_message: mode={:?}, msgs={}", mode, count);
diag_trace!("[rag] result[{}]: score={:.4}, source={}", 0, score, "guide.md");
safe_diag_trace!("[provider] system_prompt: {}", prompt); // PII-redacted

// CLI usage:
// ai_cli -v scan          → info level
// ai_cli -vv query ...    → debug level
// ai_cli -vvv query ...   → trace level (full prompts, contexts, scores)
// ai_cli --log-file d.log → write to file
```

**GUI integration**: Both `ai_gui` and `ai_gui-pro` include a **Diagnostics** tab in the bottom monitor panel. All `log::debug!` and `log::trace!` calls are captured into a 5,000-entry ring buffer (`DebugLogger`) and displayed with:
- Color-coded levels (red=Error, yellow=Warn, blue=Info, gray=Debug)
- Component filter (text search on module path)
- Level filter selector
- Auto-scroll toggle
- Clear button

**Available macros**:

| Macro | When feature enabled | When feature disabled |
|-------|---------------------|----------------------|
| `diag_debug!(...)` | `log::debug!(...)` | `{}` (no-op) |
| `diag_trace!(...)` | `log::trace!(...)` | `{}` (no-op) |
| `safe_diag_trace!(...)` | `log::trace!("{}", redact(...))` | `{}` (no-op) |

**Logged components**:

| Component tag | What it logs |
|--------------|-------------|
| `[assistant]` | send_message entry, poll_response, system prompt size |
| `[rag-context]` | Query, token budget, chunks retrieved, final context |
| `[rag]` | index_document, search_knowledge, hybrid search scores |
| `[graph]` | add_relation, get_relations_from, query results |
| `[memory]` | search, build_context, process_message, remember_fact |
| `[memory-context]` | Memory context building (query, result size) |
| `[provider]` | Model, message count, system prompt, response size |

---

## 148. Dead Letter Queue (Enhanced)

### What
The enhanced DLQ captures permanently failed messages with rich metadata: failure category, attempt count, error history, and timestamps.

### Why
Messages that exhaust all retries shouldn't vanish silently. The DLQ enables post-mortem analysis and selective replay.

### How
```rust
use ai_assistant::message_queue::{DeadLetterQueue, FailureCategory, QueueMessage};

let dlq = DeadLetterQueue::new(1000);

// Basic add (backward-compatible)
dlq.add(QueueMessage::new("hello"), "timeout".to_string());

// Detailed add with metadata
dlq.add_detailed(
    QueueMessage::new("hello"),
    "provider timeout after 3 attempts".to_string(),
    FailureCategory::Timeout,
    3,
    vec!["attempt 1: timeout".into(), "attempt 2: timeout".into()],
);

// Selective replay
let timeouts = dlq.replay_by_category(FailureCategory::Timeout);

// Inspect without consuming
let entries = dlq.peek_all();

// Statistics
let stats = dlq.stats();
println!("Total: {}, Timeouts: {}", stats.total,
    stats.by_category.get(&FailureCategory::Timeout).unwrap_or(&0));
```

### Best Practices
- Set `max_size` to prevent unbounded memory growth
- Use `drain_older_than_ms()` for periodic cleanup
- Connect to `ResilientExecutor` via `with_dead_letter_queue()` for automatic capture

---

## 149. Bulkhead Isolation

### What
Semaphore-based resource isolation that prevents one saturated workload from starving others.

### Why
Without isolation, a flood of embedding requests could exhaust thread capacity, blocking chat responses entirely.

### How
```rust
use ai_assistant::bulkhead::{Bulkhead, BulkheadConfig, BulkheadRegistry};
use std::time::Duration;

// Individual bulkhead
let bh = Bulkhead::new(BulkheadConfig::for_chat());
let permit = bh.try_acquire().expect("should succeed");
// permit auto-releases on drop

// Registry for multiple workloads
let mut registry = BulkheadRegistry::new();
registry.register("chat", BulkheadConfig::for_chat());
registry.register("streaming", BulkheadConfig::for_streaming());
registry.register("embeddings", BulkheadConfig::for_embeddings());

let permit = registry.try_acquire("chat").unwrap();
let stats = registry.all_stats();
```

### Configuration
| Preset | max_concurrent | max_wait |
|--------|---------------|----------|
| `for_chat()` | 10 | 5s |
| `for_streaming()` | 5 | 30s |
| `for_embeddings()` | 20 | 2s |
| `for_background()` | 3 | 60s |

### Best Practices
- Use `try_acquire()` for non-blocking rejection
- Use `acquire_timeout()` when some waiting is acceptable
- Monitor `utilization_percent` in stats to tune limits

---

## 150. Chaos Testing / Fault Injection

### What
A framework for injecting controlled failures to test system resilience. Gated behind `chaos-testing` feature.

### Why
Confidence in resilience comes from proving the system handles failures, not hoping it does.

### How
```rust
// Only available with feature = "chaos-testing" or in #[cfg(test)]
use ai_assistant::fault_injection::{FaultInjector, FaultRule, FaultTarget, FaultType};
use std::time::Duration;

let mut injector = FaultInjector::with_seed(42); // deterministic

injector.add_rule(FaultRule::timeout(
    "ollama_timeout", FaultTarget::Named("ollama".into()), 0.3,
));
injector.add_rule(FaultRule::latency(
    "slow_openai", FaultTarget::Named("openai".into()),
    Duration::from_millis(500), Duration::from_secs(2), 0.5,
));

let result = injector.check("ollama", "hello");
if result.injected {
    println!("Fault injected: {:?}", result.fault_type);
}
```

### Best Practices
- Use `with_seed()` for reproducible test failures
- Gate with `#[cfg(test)]` in tests — never enable in production
- Use `max_injections` to limit fault frequency

---

## 151. WebSocket Auto-Reconnect

### What
State machine for automatic WebSocket reconnection with exponential backoff.

### Why
WebSocket connections break due to network blips, server restarts, or load balancer rotations. Auto-reconnect makes these transparent to the application.

### How
```rust
use ai_assistant::websocket_streaming::{ResilientWsStream, WsReconnectConfig};

let mut ws = ResilientWsStream::new(WsReconnectConfig::default());

ws.on_disconnect(|reason| println!("Disconnected: {}", reason));
ws.on_reconnect(|attempts| println!("Reconnected after {} attempts", attempts));
ws.on_give_up(|attempts| println!("Gave up after {} attempts", attempts));

// On disconnect:
ws.handle_disconnect("connection reset");

// Reconnection loop (caller drives):
while ws.should_reconnect() {
    std::thread::sleep(ws.next_attempt_delay());
    // try_connect() is your TCP/TLS reconnection logic
    // if success: ws.mark_reconnected();
    // if failure: ws.mark_attempt_failed();
}
```

### Configuration
| Preset | max_attempts | initial_backoff | max_backoff |
|--------|-------------|----------------|-------------|
| `default()` | 10 | 1s | 60s |
| `aggressive()` | 20 | 500ms | 120s |
| `quick()` | 3 | 200ms | 5s |

---

## 152. SSE Auto-Reconnect

### What
Checkpoint-based SSE reconnection using `Last-Event-ID` for gapless resumption.

### Why
SSE streams carry sequential data. On reconnect, the client needs to know exactly which events were missed.

### How
```rust
use ai_assistant::resumable_streaming::{
    ResilientSseStream, SseReconnectConfig, ResumableStreamConfig,
};

let mut sse = ResilientSseStream::new(
    ResumableStreamConfig::default(),
    SseReconnectConfig::default(),
);

// Push chunks during normal operation
sse.push("Hello ");
sse.push("world!");

// On disconnect
sse.handle_disconnect();

// On reconnect: get missed chunks
let missed = sse.get_resume_chunks();
sse.mark_reconnected();
```

### Best Practices
- The server should support `Last-Event-ID` for replay
- Use `set_server_retry(ms)` to honor server `retry:` field
- Monitor `chunks_replayed` in stats to track recovery quality

---

## 153. Adaptive Timeouts

### What
Dynamic timeout calculation based on observed latency percentiles.

### Why
Static timeouts are either too short (abort valid requests) or too long (waste resources on dead connections).

### How
```rust
use ai_assistant::adaptive_timeout::{AdaptiveTimeout, AdaptiveTimeoutConfig, Percentile};
use std::time::Duration;

let at = AdaptiveTimeout::new(AdaptiveTimeoutConfig::responsive());

// Record observed latencies
at.record(Duration::from_millis(100));
at.record(Duration::from_millis(150));
at.record(Duration::from_millis(200));

// Get current adaptive timeout
let timeout = at.current_timeout();
println!("Current timeout: {}ms", timeout.as_millis());

// Integrate with ResilientExecutor
use ai_assistant::retry::ResilientExecutor;
use std::sync::Arc;
let executor = ResilientExecutor::new(Default::default(), 3, Duration::from_secs(30))
    .with_adaptive_timeout(Arc::new(at));
```

### Configuration
| Preset | multiplier | percentile | min | max |
|--------|-----------|-----------|-----|-----|
| `conservative()` | 3.0x | P99 | 1s | 120s |
| `responsive()` | 2.0x | P95 | 500ms | 60s |
| `aggressive()` | 1.5x | P95 | 200ms | 30s |

---

## 154. Load Shedding

### What
Intelligent request rejection based on system load signals combined with request priority.

### Why
Under overload, accepting everything degrades service for all users. Shedding preserves quality for the majority.

### How
```rust
use ai_assistant::load_shedding::{LoadShedder, LoadSheddingConfig, LoadContext, SheddingDecision};
use ai_assistant::priority_queue::Priority;
use std::time::Duration;

let shedder = LoadShedder::new(LoadSheddingConfig::conservative());

let context = LoadContext {
    cpu_load: 0.92,
    memory_load: 0.85,
    queue_depth: 600,
    priority: Priority::Normal,
    request_age: Duration::from_millis(500),
    p95_latency: Some(Duration::from_secs(35)),
};

let decision = shedder.evaluate(&context);
shedder.record_decision(&decision);

// CPU, queue and latency are over their limits, memory is not: with normal priority
// that is a delay, and with low priority it would be a rejection
assert!(decision.is_throttled());
match decision {
    SheddingDecision::Accept => { /* process normally */ }
    SheddingDecision::Shed { reason } => println!("rejected: {reason}"),
    SheddingDecision::Throttle { delay } => { std::thread::sleep(delay); } // 750 ms here
    _ => { /* the enum may grow */ }
}
```

### Strategies
| Strategy | Behavior |
|----------|----------|
| `PriorityBased` | Shed Low, throttle Normal, accept High |
| `Probabilistic` | Random shedding proportional to how many of CPU, memory and queue are over their limit (latency does not count here) |
| `OldestFirst` | Shed requests waiting longer than 2x latency threshold |
| `Adaptive` | Combine priority and overload count |

### Best Practices
- Always enable `priority_protection` to protect system commands
- `cooldown` is a setting `evaluate` does not consult yet: smooth the load signals you pass to avoid oscillation
- Monitor `shed_rate()` to detect capacity issues

---

## 155. Graph Quality Testing

### What
Testing infrastructure for validating the structural and semantic properties of the three graph modules: KnowledgeGraph (PageRank, BFS, clustering), MultiLayerGraph (contradictions, cross-layer inference), and AgentGraph (topological sort, critical path).

### Why
Graph algorithms produce emergent properties that are difficult to verify by inspection. PageRank convergence, connected component correctness, and cross-layer inference accuracy must be validated against known topologies with predictable results.

### How

Run graph quality tests via the harness:

```bash
# KnowledgeGraph structural quality (21 tests, needs rag feature)
cargo run --bin ai_test_harness --features full -- --category=graph_quality --verbose

# MultiLayerGraph semantic quality (16 tests)
cargo run --bin ai_test_harness --features full -- --category=multi_layer_graph --verbose

# AgentGraph pipeline quality (10 tests)
cargo run --bin ai_test_harness --features full -- --category=agent_graph_quality --verbose

# Scored precision tests for graph algorithms
cargo run --bin ai_test_harness --features full -- --category=precision --filter=PageRank --verbose
```

### Test Coverage

| Category | Tests | Key Algorithms |
|----------|-------|----------------|
| `graph_quality` | 21 | PageRank, shortest_path, connected_components, degree_centrality, all_paths |
| `multi_layer_graph` | 16 | Contradiction detection, cross-layer inference, clustering, diff/merge |
| `agent_graph_quality` | 10 | Topological sort (Kahn's), critical path, bottleneck detection |
| Precision (graph) | 8 | Scored tests for all above with numeric thresholds |

### Key Findings
- PageRank does not normalize to 1.0 with dangling nodes (nodes with no outgoing edges)
- Contradiction IDs are timestamp-based and may collide within the same second
- `agent_utilization` divides by wall-clock trace duration, not by sum of individual durations
- `connected_components` treats the graph as undirected via Union-Find

---

## 156. V42 — Consolidation & Production Readiness

### What
Systematic audit of 6,730 internal reasoning traces across 40+ development sessions to identify latent bugs, incomplete features, and architectural concerns.

### Key Finding
17 of 36 identified issues were already resolved in intermediate sessions. All cryptographic implementations verified as real (HMAC-SHA256, HKDF, AES-256-GCM). All behavioral stubs verified as properly implemented.

### Completed Fixes
- `ChunkingConfig::validated()`: prevents overflow in `target_tokens * 4`, enforces `min < target < max` and `overlap < target`
- `MockHttpServer`: AtomicBool readiness signal + polling in `last_request()` fixes race conditions in 2 flaky tests

### Remaining Work
- Minimal build (`--no-default-features`): 66 feature-gate errors across 6 files
- Agent roles → behavior wiring (system prompts, tool access per role)
- Native tool call parsing (OpenAI `tool_calls`, Anthropic `tool_use`)
- OAuth test coverage (`v2_oauth.rs`: 580 LOC, 0 tests)
- Security audit checklist (inputs, credentials, sandbox, KPKG)
- Code quality: 142 `panic!()`, ~300 Debug derives, doc comments

---

## 157. V43 — FreshContext Total Integration & Fallback Chains

### What
Connects all knowledge sources into FreshContext and adds systematic fallback chains across all subsystems.

### FreshContext Integration
- Knowledge Graph unified view query moved from GUI to core `build_rag_context()`
- Context overflow truncation at line boundaries when knowledge > budget
- Bilingual reference resolver (EN+ES): ordinals, cardinals, topic disambiguation
- Auto-list tracking in LLM responses (numbered, bulleted, lettered)
- Reference resolver integrated into `send_message()` with `--- RESOLVED REFERENCES ---` injection

### Fallback Chains
- Guardrails: `catch_unwind` on each guard, skip on panic
- SQLite (RAG + Knowledge Graph): WAL mode + 5s `busy_timeout`
- Reference resolution: TrackedLists -> conversation archive -> memory -> RAG -> None
- Reference resolver with fallback callback: `resolve_reference_with_fallback()`

### Testing
18 tests in `fallback_resilience` category covering all fallback paths.

```bash
cargo run --bin ai_test_harness --features full -- --category=fallback_resilience --verbose
```

## 158. V44 — Procedural Memory Integration

### What
Wires the existing `ProceduralStore` into the conversation pipeline so workflow procedures are automatically injected into the system prompt and outcomes are tracked.

### Procedural Memory
- `ProceduralStore::find_applicable()` — keyword match with min ratio (30%), the rule of doubt for the conversation's model (V541), max results
- `build_procedural_context()` — formats matching procedures as `--- WORKFLOW GUIDELINES ---` with token budget (500)
- Injected in all 5 `send_message*` variants after memory context, before resolved references
- Outcomes are recorded by whoever knows how the answer went (`record_procedure_outcome`, `last_procedures_used`). Until V541 `poll_response` called any answer longer than 20 characters a success

### CRUD API
```rust
use ai_assistant::{AiAssistant, Procedure};

let mut ai = AiAssistant::new();
ai.enable_procedural_memory(50);

ai.add_procedure(Procedure {
    id: "deploy".to_string(),
    name: "Deploy Rust App".to_string(),
    condition: "deploy rust production".to_string(),
    steps: vec!["cargo test".into(), "cargo build --release".into(), "deploy".into()],
    confidence: 0.9,
    ..Default::default() // counts, tags, per-model outcomes, version 1, no proposals
});

// Matching procedures auto-injected when user says "deploy the rust app"
let found = ai.find_procedures("deploy rust application");
assert_eq!(found.len(), 1);
assert_eq!(found[0].id, "deploy");

// Persistence
let path = std::env::temp_dir().join(format!("guide_procedures_{}.json", std::process::id()));
ai.save_procedures(&path)?;
ai.load_procedures(&path, 50)?;
assert_eq!(ai.list_procedures().len(), 1);
let _ = std::fs::remove_file(&path);
```

### One store with the memory service (V536)
The memory service learns procedures by consolidating episodes. Give its store
to the conversation and the two use the same one: what consolidation learns is
offered in the prompt, and the outcomes the conversation records move the counts
the service ranks by.

```rust
use ai_assistant::{start_memory_service, AiAssistant, MemoryServiceConfig};

let mut ai = AiAssistant::new();
let svc = start_memory_service(MemoryServiceConfig::default());
ai.share_procedural_store(svc.procedural_store());

// Sharing a store also enables procedural memory, if it was off
assert!(ai.has_procedural_memory());
```

`list_procedures()` and `find_procedures()` return copies since V536, and
`procedural_store()` became `procedural_snapshot()`: the store can be shared
with the service's thread behind a lock, and a borrow cannot outlive the lock.

Since V538 both sides also answer by the same rule,
`ProceduralStore::find_applicable`: at least 30 % of a procedure's condition
words in the context (`MATCH_RATIO`), steps to follow, best first and at most
five (`FIND_LIMIT`). Before, `MemoryHandle::find_procedures` matched on one
shared word with no confidence floor, so the service kept offering a procedure
the conversation had stopped putting in its prompt.

### How procedures learn (V541)
Until V541 the confidence was the success rate: one failure with no success put
it at 0, under the floor it was no longer offered, and what is not offered gets
no outcomes --- so it never came back. Now:

- **One count per procedure and model** (`provider/model`). What fails with one
  model may work with another. A model with no outcomes yet starts from what the
  others learnt, weighed as at most three observations (`POOL_WEIGHT`).
- **The initial confidence is kept** as if it were two uses (`PRIOR_WEIGHT`), so
  a built-in procedure at 0.8 is not thrown away by its first outcome.
- **Offered while there is doubt**: while mean + 1.645 standard deviations
  reaches 0.3 (`OFFER_FLOOR`). One failure leaves it offered; a built-in
  procedure is archived for that model on its tenth failure in a row, a new one
  (0.5) on its seventh. Archived means kept, with the reason and date;
  `restore_procedure` offers it again, on trial (V543, below).
- **Outcomes can be partial** (`FeedbackOutcome::Partial`) and weighted
  (`ProcedureFeedback::with_weight`).
- **Everything is recorded**: the last 50 entries per procedure in memory
  (`procedure_history`), all of them in `<store>.history.jsonl` beside a saved
  store, including outcomes ignored while learning is frozen.
- **`freeze_procedures` is honoured** through `set_procedure_learning_frozen`:
  outcomes are written down as ignored and change nothing. Until V541 nothing
  read the flag.
- **Nothing is recorded by itself.** An answer that merely arrived is not one
  that worked; `last_procedures_used()` says which procedures to rate.

The memory service does not know which model answers, so its lookups read every
model's outcomes together, and its `record_procedure_outcome` counts against
`UNKNOWN_MODEL`. A store saved before V541 is read with its counts as that
model's, and a procedure silenced by one failure is offered again.

### Where outcomes come from (V542)
- **The person**: `rate_last_answer(score)` scores the last answer from 0 to 1.
  Every procedure that was in its prompt gets the score, weighed by how well it
  fit the question (`Procedure::condition_match`): one that matched its whole
  condition counts an observation, one that matched half counts half.
- **A judge model**: `judge_last_answer(&judge)` asks any `LlmEnhancer` to score
  the answer and records it at 0.7 of an observation (`JUDGE_WEIGHT`). A score
  that cannot be read records nothing. Each source rates an answer once.
- **Audit a judge before trusting it**: `audit_judge(&judge, &default_judge_cases())`
  scores eight good and eight bad answers (a wrong product, an inverted
  comparison, the wrong language, a made-up API...). `is_trustworthy()` needs
  every bad answer rejected. Measured on 2026-12-23 without reasoning, **no local
  model passed**: Bonsai 1.7B, 4B and 8B, Ternary 4B, and both 27B models each
  approved the wrong multiplication or the inverted Rust comparison. **With
  reasoning** (2026-12-24, 3,000 tokens of room) the two 27B models still did
  not pass: one rejected 7 of the 8 bad answers and the other 6, both approving
  the inverted comparison, and a second run of the first approved the wrong
  multiplication too. No judge is switched on by default.
- **Not a source: the next message.** The library's `SentimentAnalyzer` caught 3
  of 30 corrections in a test of follow-up messages (1 of 25 in Spanish), so
  reading the next message with it would mostly record thanks --- the length rule
  again.
- The memory service takes a model too: `find_procedures_for(context, model)` and
  `record_procedure_feedback(feedback)`.

### What is archived is looked at again (V543)
- **Back on trial after 30 days** (`REVISIT_AFTER_DAYS`,
  `set_revisit_after_days`; `None` turns it off). A procedure archived for a
  model is offered to it again whatever its count says, and the next outcomes
  decide: a failure archives it again while the count still says it fails, and
  dates the archive anew; a success keeps the trial open until the count clears
  the floor. Every lookup does this first, so the turn that finds it due can
  offer it. Nothing goes back on trial while learning is frozen.
- **By hand**: `restore_procedure` puts it on trial now, `archive_procedure`
  stops offering it to this conversation's model. Until V543 `restore` only
  removed the archive note: the failures that had archived the procedure still
  kept it under the floor, so it was restored and still never offered.
- **Proposals**: `propose_procedure_steps(id, steps, why, who)` by a person, or
  `propose_procedure_steps_with(id, &llm)`, which shows a model the recorded
  failures and keeps its answer. A proposal lives in its procedure and **never
  applies itself**; an answer with no usable steps proposes nothing.
- **Versions**: `accept_procedure_proposal(id)` makes the proposal's steps the
  next version. The old steps stay in `previous_versions` **with the outcomes
  they earned**, and the new ones start from the initial confidence with no
  outcomes and no archive: those verdicts were about other steps. A proposal
  written against steps that have since been replaced cannot be accepted.
- **From the memory service** (V565): a `MemoryHandle` has the same by-hand
  calls --- `archive_procedure(id, model, why)`, `restore_procedure`,
  `propose_procedure_steps`, `procedure_proposals`, `accept_procedure_proposal`
  and `reject_procedure_proposal` --- and names the model in each, because the
  service does not know which one answers. They wait for the service's answer
  (two seconds at most) and return an error when there is none, where a query
  returns an empty list. There is no call that asks a model for the steps: it
  would run the model on the service's thread.
- **Auditing it**: `ai_cli procedures` reads a saved store and the history
  beside it, and `ai_procedures_gui` shows the same, read-only.

### Procedures in the autonomous agent (V661)
`ProcedureKnowledgeProvider` puts in the agent's prompt the procedures that apply
to its **task**. Running the task through it is what lets them learn, because it
is how it finds out how the task ended:

```rust
use std::sync::Arc;

use ai_assistant::{
    make_response_generator, AutonomousAgent, CommandVerifier, Procedure,
    ProcedureKnowledgeProvider, RunEvidence, SharedProceduralStore, TaskGrading,
};

let store = SharedProceduralStore::with_capacity(50);
store.lock().add(Procedure {
    id: "release".to_string(),
    name: "Release".to_string(),
    condition: "publish release version".to_string(),
    steps: vec!["Run the tests".to_string(), "Write the changelog".to_string()],
    ..Default::default()
});

// Stand-in for your model: here goes the call to it
let model = make_response_generator(|_, _| "Published.".to_string());
let procedures = Arc::new(ProcedureKnowledgeProvider::new(store.clone(), "my-server/my-model"));
let mut agent = AutonomousAgent::builder("releaser", model)
    .with_knowledge_provider(procedures.clone())
    .build();

// What proves that it went well: here, that a command does
let check = CommandVerifier::new("git", ["--version"]);
let grading = TaskGrading::new().with_verifier(check);
let run = procedures.run(&mut agent, "Publish the release of version 2", &grading);
assert_eq!(run.procedures, ["release"]);
assert!(matches!(run.evidence, RunEvidence::Verifier { score, .. } if score == 1.0));

// And a person can say how it went, once, with the identifier of the run
store.lock().rate_run(&run.id, 0.5)?;
```

The first of these that has something to say is the one that counts, once per
task and not per iteration, weighed by how well each procedure fits the task:

| what proves it | counts as |
|---|---|
| a verifier of the task | a whole observation |
| the run ended in an error or out of iterations, a limit or its budget | a failure, 0.3 of an observation (`HARD_FAILURE_WEIGHT`) |
| a judge model, which an `AuditedJudge` only is after passing `audit_judge` | 0.7 of an observation |
| nothing: no verifier, or it could not tell; a run somebody cancelled | nothing, and the history says why |

A person's rating (`rate_run`, or `ai_cli procedures rate <run-id> --score 0.8`) is
counted besides, whenever it comes.

- **`CommandVerifier`**: a program that exits with 0. **`CargoTestVerifier`**: the
  tests of a crate, and zero tests run prove nothing. **`FileVerifier`**: a file that
  was not there when the verifier was made, or has changed since. **`JsonVerifier`**:
  an answer that fits a `JsonSchema`. For the rest, implement `TaskVerifier`; its
  `Err` means «I cannot tell», which is not a failure.
- **An agent run without `run`** has the procedures in its prompt and teaches nothing.
- **`ChainedKnowledgeProvider`** joins several providers, because an agent takes one.
- **Not measured**: whether having procedures makes an agent do more tasks.

```bash
ai_cli procedures list --file procedures.json
ai_cli procedures show deploy --file procedures.json
ai_cli procedures restore deploy --model "Ollama/qwen3:4b" --file procedures.json
ai_cli procedures archive deploy --model "Ollama/qwen3:4b" --reason "wrong for this model" --file procedures.json
ai_cli procedures proposals --file procedures.json
ai_cli procedures accept deploy.p1 --file procedures.json
```

What it does not do: nothing asks a model for a proposal by itself when a
procedure is archived. The host decides when, and with which model.

### Testing
10 unit tests covering CRUD, persistence, context formatting, find_relevant filtering.

```bash
cargo test --features "full,autonomous,scheduler" --lib procedural
```

## 160. V47 — Distributed Log Correlation

### What
Unified tracing and log correlation across distributed nodes. When work is distributed to multiple nodes, a shared trace context propagates through the entire operation, and all node logs are collected, merged, and presented in a single time-sorted view.

### TraceContext Propagation
Every distributed operation gets a unique `trace_id` (UUID). When the originating node sends work to remote nodes, it includes a `TraceContext` containing the `trace_id` and the originating `node_id`. Remote nodes use this context to tag all their log entries, ensuring every log line can be traced back to the original operation.

### DistributedLogEntry Format
Each log entry contains:
- `trace_id` — shared across all nodes for one operation
- `node_id` — which node produced this entry
- `span_id` — sub-operation identifier within the node
- `timestamp` — when the entry was created
- `level` — Trace, Debug, Info, Warn, or Error
- `operation` — human-readable description of what happened
- `metadata` — optional key-value pairs for structured data

### LogCollector
The `LogCollector` buffers log entries from all nodes and provides:
- `add_entry()` — add a local log entry
- `ask_peers(&network, trace_id)` — ask every connected node for its part of a trace and merge it; gives the ones that did not answer
- `answer()` — what a node replies when it is asked; put it in `NetworkNode::add_answers`
- `merge_remote_logs()` — incorporate logs that came some other way
- `get_unified_log()` — returns all entries for a trace, sorted by timestamp
- `export_trace(trace_id, ExportFormat::Json | Text | Csv)` — export in multiple formats
- Eviction by count when the configured limits are reached. Retention by time is not automatic: call `cleanup_expired()` yourself

### Configuration
```rust
use ai_assistant::distributed_log::{
    generate_trace_id, DistributedLogEntry, ExportFormat, LogCollector, LogCollectorConfig,
    LogLevel,
};

let config = LogCollectorConfig::default()   // enabled, max_active_traces: 100
    .with_min_level(LogLevel::Info)          // `log()` drops what is below Info
    .with_share_logs(true)                   // Hand this node's logs to remote nodes that ask
    .with_retention_secs(3600)               // What `cleanup_expired()` keeps: 1 hour since the last entry
    .with_max_entries_per_trace(10_000);     // Bound memory per trace

// One collector per node; every operation gets a trace id
let mut collector = LogCollector::new("node-A", config);
let trace_id = generate_trace_id();

// Add local entries
collector.log(&trace_id, LogLevel::Info, "task.distribute", "Starting task distribution");

// Merge logs received from remote nodes (a stand-in for what node B sent back)
let remote_node_logs = vec![DistributedLogEntry::new(
    &trace_id,
    "node-B",
    LogLevel::Info,
    "llm.generate",
    "Generated the answer",
)];
collector.merge_remote_logs(&trace_id, remote_node_logs);

// Get unified, time-sorted view
let unified = collector.get_unified_log(&trace_id);
for entry in &unified {
    println!("[{}] {} @ {}: {}", entry.level, entry.node_id, entry.timestamp_ms, entry.operation);
}

// Export
let json = collector.export_trace(&trace_id, ExportFormat::Json);
let text = collector.export_trace(&trace_id, ExportFormat::Text);
let csv = collector.export_trace(&trace_id, ExportFormat::Csv);
```

### Testing
13 unit tests covering TraceContext propagation, LogCollector buffer/merge, DistributedLogEntry formatting, export formats (JSON/Text/CSV), configuration limits, retention, and level filtering.

```bash
cargo test --features "full,distributed-agents" --lib distributed_log
```

---

## 161. V48 — Cache Policies Audit

V48 audits every in-memory store in the codebase and ensures bounded growth with proper eviction policies.

### BoundedCache Foundation

The generic `BoundedCache<K, V>` provides configurable caching with:
- **Max entries** — hard cap on the number of items
- **Max bytes** — memory-based limit (requires items to report their size)
- **LRU eviction** — least-recently-used entries are evicted first when limits are reached
- **TTL** — entries expire after a configurable duration
- **Pinning** — critical entries can be pinned to survive eviction
- **Invalidation callbacks** — custom logic runs when entries are evicted

### Stores Audited and Hardened

| Store | Policy | Limit |
|-------|--------|-------|
| DHT storage | LRU + pinned + invalidation callbacks | max_entries + max_bytes |
| EntityStore | LRU | 5,000 entities |
| Context cache | LRU | 500 entries |
| SearchCache | LRU (was FIFO) | Configurable |
| ResponseCache | LRU (was FIFO) | Configurable |
| EmbeddingCache | Memory-based | Max bytes instead of entry count |
| CompressedCache | LRU | 5,000 entries |

The remaining 48 of 57 audited stores already had adequate limits or are bounded by their container's lifecycle (e.g., request-scoped buffers that are dropped after use).

### Testing
```bash
cargo test --features "full,distributed-agents" --lib cache_polic
```

---

## 162. V49 — Distributed Systems Hardening

V49 hardens the distributed subsystem from structural correctness to production readiness.

### DhtValue Version Auto-Increment

Every `set()` operation on a DHT key automatically increments the value's version counter. During replication, the higher version wins. This prevents silent overwrites when two nodes write the same key concurrently.

### Replica Tracking

The system maintains a map of which nodes hold replicas of which keys. When a node departs or fails, under-replicated keys are identified and re-replicated to healthy nodes automatically.

### NodeCapabilities Catalog

Each node advertises its capabilities:
- Storage capacity (disk and memory)
- Compute power (CPU cores, GPU availability)
- Supported features (e.g., embedding generation, document parsing)
- Network characteristics (bandwidth, latency class)

Routing decisions use this catalog to prefer nodes best suited for a given task.

### FailureClassification

Failures are classified as temporary or permanent:

| Classification | Examples | Action |
|---------------|----------|--------|
| Temporary | Timeout, busy, rate-limited | Retry with backoff |
| Permanent | Connection refused, auth failure, node removed | Remove from routing, alert |

This classification drives smarter retry policies and routing decisions.

### Hinted Handoff

When a write targets a temporarily unavailable node:
1. The write is stored as a "hint" on another healthy node
2. The hint includes the target node ID, the key, the value, and a timestamp
3. When the target recovers and re-joins, hints are forwarded
4. Hints expire after a configurable duration to prevent unbounded growth

### Reputation-Based Routing

Nodes accumulate reputation scores based on:
- Response latency (faster = better)
- Success rate (fewer errors = better)
- Uptime (longer = better)

Routing naturally prefers high-reputation nodes, steering traffic away from slow or unreliable peers without explicit blacklisting.

### NAT Traversal Integration

Nodes behind NAT firewalls participate in the distributed network via:
- STUN for address discovery
- TURN for relay when direct connection fails
- ICE for connectivity checks

This integrates with the P2P module's existing NAT traversal infrastructure (`p2p.rs`).

### Testing
```bash
cargo test --features "full,distributed-agents" --lib distributed_harden
```

---

## 163. Distributed MapReduce (V50)

The pieces to spread a MapReduce job across nodes: how many chunks each one gets, a registry of map functions by name, and a reduce step that merges what the peers sent back. `NetworkNode::run_map_reduce` puts them together: it sends each connected peer its share, maps its own, and maps here whatever a peer refuses or does not answer. With your own transport, `execute_with_mapped` does the same with the results you collected.

### The Problem: Closures Can't Cross the Network

Rust closures capture local state and cannot be serialized. The solution is `MapWorkerRegistry` — each node registers the same functions under a shared `job_id`:

```rust
use ai_assistant::{DataChunk, MapOutput, MapWorkerRegistry};
use std::sync::Arc;

let mut registry = MapWorkerRegistry::new();

// Register a word-count map function
registry.register_map("word-count", Arc::new(|chunk: &DataChunk| {
    let text = String::from_utf8_lossy(&chunk.data);
    text.split_whitespace()
        .map(|word| MapOutput {
            key: word.to_lowercase(),
            value: 1u32.to_le_bytes().to_vec(),
        })
        .collect::<Vec<MapOutput>>()
}));

// On the remote node, register the SAME function under the SAME job_id
// The coordinator sends MapTask { job_id: "word-count", chunk_id, data }
// `network.set_map_workers(registry)` makes the node there answer with it, and
// this is the call it makes
let chunk = DataChunk::new("chunk_0", b"Hello world hello".to_vec());
let outputs = registry.execute_map("word-count", &chunk).ok_or("job not registered")?;
assert_eq!(outputs.len(), 3);
assert_eq!(outputs[0].key, "hello");
assert!(registry.execute_map("another-job", &chunk).is_none());
```

### Distributed Execution

With the nodes connected, `network.run_map_reduce(&mut job)?` is all of it. By hand, with another transport:

```rust
use ai_assistant::{DataChunk, MapOutput, MapReduceBuilder};
use std::collections::HashMap;

// A job carries its own map and reduce functions; this one is built in, with id
// "word_count". The remote workers must have registered the same map function
// under that id.
let mut job = MapReduceBuilder::word_count();
// all input data
job.add_inputs(vec![
    DataChunk::new("chunk_0", b"hello world".to_vec()),
    DataChunk::new("chunk_1", b"hello rust".to_vec()),
    DataChunk::new("chunk_2", b"rust world".to_vec()),
    DataChunk::new("chunk_3", b"hello again".to_vec()),
]);

// Calculate distribution: 1 local + N remote workers
let remote_peers = vec!["peer-1"]; // stand-in for the peers your network layer knows
let total_workers = remote_peers.len() + 1;
let local_count = job.local_chunk_count(total_workers); // 2 of the 4 chunks
let remote = job.remote_chunks(0, total_workers); // the chunks for remote peer 0
println!("{} chunks stay here, {} go to peer 0", local_count, remote.len());

// Send the remote chunks over your network...
// Stand-in for what comes back: the output of each chunk, by its id. The peer
// answered for one of its two chunks.
let mapped = HashMap::from([(
    "chunk_2".to_string(),
    vec![MapOutput::from_string("rust", "1"), MapOutput::from_string("world", "1")],
)]);

// Map here what is not in `mapped`, merge, reduce
let results = job.execute_with_mapped(mapped)?;
assert_eq!(results.len(), 4); // hello, world, rust, again
```

### Fallback Behavior

- **No peers available**: every chunk is processed locally with rayon, the same as `execute()`
- **A peer that does not answer in time, has not registered the job, or whose function fails**: its chunks are mapped here. A node without the job answers `TaskRefused`, not an empty result
- **Results without ids**: `execute_distributed_with_results` takes them in the order of the chunks. If there is not one for each remote chunk, it maps them all here
- **Self always works**: Local node always processes its share, even with remote peers

### Testing
```bash
cargo test --features "full" --lib -- distributed::tests::test_worker_registry
cargo test --features "full" --lib -- distributed::tests::test_distributed_mapreduce
```

---

## 164. Agent Methodology (V62)

V62 introduces `AgentMethodology` — a configurable definition of HOW an autonomous agent approaches tasks, separate from WHAT it can do (tools, permissions).

### Core Structure

```rust
use ai_assistant::{AgentMethodology, MethodologyPhase};

// Use a preset...
let careful = AgentMethodology::careful();
let fast = AgentMethodology::fast();

// ...or customize
let mut m = AgentMethodology::balanced();
m.risk_tolerance = ai_assistant::RiskTolerance::Conservative;
m.immutable_after_start = true;

// Check which phases are active
assert!(m.should_run_phase(MethodologyPhase::Execute)); // always true
assert!(m.should_run_phase(MethodologyPhase::Plan));    // depends on preset
```

### Workflow Protocol — 6 Phases

Each phase has `PhaseConfig { enabled, mandatory, max_duration_secs }`:

| Phase | Purpose |
|-------|---------|
| ANALYZE | Understand the task, classify complexity |
| PLAN | Decompose into steps |
| VALIDATE | Verify plan makes sense before executing |
| EXECUTE | Perform the work |
| REVIEW | Check results |
| CONCLUDE | Cleanup, summary, persist state |

### Review Triggers

`AgentMethodology` describes how an agent should work; `should_review_now` evaluates its seven review conditions and answers yes or no. **The loop does not call it**: `run()` does not read the methodology, so nothing is reviewed until your code asks and acts on the answer. Ask once the agent is running: before `run()` the elapsed time counts from 1970.

```rust
use ai_assistant::{make_response_generator, AgentMethodology, AutonomousAgent};

// Stand-in for the model: conversation and sampling in, next message out
let generator = make_response_generator(|_conversation, _sampling| "Done.".to_string());
let agent = AutonomousAgent::builder("worker", generator)
    .methodology(AgentMethodology::fast())
    .build();

// Check if review should trigger at current iteration
let milestone_completed = false; // a plan step was completed
let tool_failed = true; // a tool call failed
let user_interrupted = false; // new user message arrived mid-execution
let should = agent.should_review_now(milestone_completed, tool_failed, user_interrupted);

// The fast preset reviews after a failed tool, and not when nothing happened
assert!(should);
assert!(!agent.should_review_now(false, false, false));
```

Triggers: after N iterations, after milestone, after tool failure, after cost threshold (USD), after time threshold (seconds), on user interrupt, periodic self-check.

### Quality Gates

A `QualityGate` is a description (what to check, what to do if it fails). Nothing evaluates it yet.

```rust
use ai_assistant::{QualityGate, GateCheck, GateAction};

let gate = QualityGate {
    name: "budget_check".into(),
    check: GateCheck::CostWithinBudget { max_usd: 1.0 },
    on_fail: GateAction::AskUser,
};
```

### 4 Presets

| Preset | Approach | Phases | Review | Risk |
|--------|----------|--------|--------|------|
| Careful | PlanFirst | All mandatory | Every phase | Conservative |
| Balanced | Iterative | Analyze, execute and conclude mandatory, rest optional | At milestones | Balanced |
| Fast | ActFirst | Execute mandatory, conclude optional | Never as a policy; the trigger fires on a tool failure or a user interrupt | Bold |
| Research | PlanFirst | All mandatory | Every phase + sources | Conservative |

### Wiring with AutonomousAgent

```rust
use ai_assistant::{make_response_generator, AgentMethodology, AutonomousAgent};

// Stand-in for the model: conversation and sampling in, next message out
let response_gen = make_response_generator(|_conversation, _sampling| "Done.".to_string());

let agent = AutonomousAgent::builder("analyst", response_gen)
    .methodology(AgentMethodology::research())
    .max_iterations(50)
    .build();
assert_eq!(agent.methodology().name, "Research");
```

### Testing
```bash
cargo test --features "full" --lib -- agent_methodology::tests
```

---

## 165. Browser Policy — Controlling Browser Automation Safety

`BrowserPolicy` controls what a browser session (CDP) can do. It prevents SSRF, limits JavaScript execution, and enforces domain restrictions. It is applied by the session it is given to:

```rust
use ai_assistant::{BrowserPolicy, BrowserSession};
use std::sync::Arc;

let session = BrowserSession::new()
    .with_policy(BrowserPolicy::restrictive())
    // The restrictive policy wants clicks and texts approved. Without this they are refused
    .with_approver(Arc::new(|what| {
        println!("allow {what}?");
        false
    }));
```

A session with no policy does what it is asked. The browser tools of an agent also ask the agent's own policy (`AgentPolicyBuilder::internet`), whether the session has one or not.

What it looks at: the address before opening it and the one the page ends up in, the redirections the browser tells about (those within one site), the size of the page once loaded, scripts, screenshots, and forms sent by a click. With `allow_downloads` off the browser is told to refuse them. A script of the page that acts later, by itself, is not seen until the next step.

### Configuration

```rust
use ai_assistant::{BrowserPolicy, JsPermission};

// Restrictive (default) — HTTPS only, block SSRF, ReadOnly JS
let policy = BrowserPolicy::restrictive();

// Permissive — HTTP+HTTPS, no SSRF blocking, Mutating JS
let policy = BrowserPolicy::permissive();

// Custom
let mut policy = BrowserPolicy::restrictive();
policy.js_permission = JsPermission::Mutating;   // allow DOM modification
policy.allow_form_submission = true;
policy.allow_downloads = false;
policy.max_redirect_depth = 3;
policy.max_page_size_bytes = 5_000_000;
policy.domain_blocklist.insert("evil.com".into());
```

### JavaScript Permission Levels

| Level | Allowed | Blocked |
|-------|---------|---------|
| `Disabled` | Nothing | All JS |
| `ReadOnly` | `querySelector`, `textContent`, `innerText` | `fetch`, `XMLHttpRequest`, cookies, DOM mutation |
| `Mutating` | DOM reads + writes (`innerHTML`, `click()`, `setAttribute`) | Network requests (`fetch`, `WebSocket`) |
| `Full` | Everything | Only critical exfiltration patterns |

### URL Validation

```rust
use ai_assistant::{BrowserPolicy, UrlValidation};

let mut policy = BrowserPolicy::restrictive();
// Plain HTTP allowed, so that what is refused below is the address and not the scheme
policy.allowed_schemes.push("http".into());

let verdict = policy.validate_url("http://169.254.169.254/metadata");
assert!(!verdict.is_allowed());
match verdict {
    UrlValidation::Allowed => { /* proceed */ }
    UrlValidation::Blocked { reason } => {
        assert_eq!(reason, "IP 169.254.169.254 is private/reserved (SSRF protection)");
    }
}
```

Blocks: private IPs (10.x, 172.16-31.x, 192.168.x), cloud metadata (169.254.169.254), non-allowed schemes, blocklisted domains.

### JS Validation

```rust
use ai_assistant::{BrowserPolicy, JsValidation};

let policy = BrowserPolicy::restrictive(); // JsPermission::ReadOnly

let verdict = policy.validate_js("document.cookie");
assert!(!verdict.is_allowed());
match verdict {
    JsValidation::Allowed => { /* safe */ }
    JsValidation::Blocked { reason } => {
        // Cookies have a switch of their own: `allow_cookie_access`
        assert_eq!(reason, "Pattern blocked: the policy does not allow cookies");
    }
}
```

16 dangerous patterns detected: `document.cookie`, `localStorage`, `fetch(`, `XMLHttpRequest`, `WebSocket`, `navigator.sendBeacon`, `window.open`, `importScripts`, etc. It is a search for those names in the text, so code that builds the name (`window['fe' + 'tch']`, or anything through `eval`, which is not on the list) gets past it. Do not treat it as a sandbox.

### Testing
```bash
cargo test --features "full,browser" --lib -- browser_policy::tests
```

---

## 166. Tool Safety Profiles & Snapshot Rollback

`ToolSafetyProfile` classifies each tool by its risk characteristics, enabling the agent runtime to make informed decisions about interruption, snapshotting, and rollback.

### Safety Presets

```rust
use ai_assistant::ToolSafetyProfile;

// Safe — read-only operations (search, query, read_file)
let profile = ToolSafetyProfile::read_only();
// interruptible=true, has_side_effects=false, reversible=true

// Risky but reversible — file writes, edits
let profile = ToolSafetyProfile::destructive_reversible();
// snapshot_before=true, dry_run_supported=true

// Irreversible — send_email, post_to_api, deploy
let profile = ToolSafetyProfile::destructive_irreversible();
// reversible=false, snapshot_before=false

// Long running — deploy, web scraping
let profile = ToolSafetyProfile::long_running();
// interruptible=true, heartbeat_interval_ms=5000
```

### Git Rollback — the whole repository

An agent with `git_rollback` notes how the repository is before it starts and after each iteration. If the task ends well, its changes are one commit in your branch; if not (an error, a limit, somebody stops it), the folder is as it was and what it did stays in a branch `ai-agent/…`:

```rust
use ai_assistant::{make_response_generator, AutonomousAgent, GitRollbackConfig};

let generator = make_response_generator(|_messages, _sampling| "Done.".to_string());
let agent = AutonomousAgent::builder("fixer", generator)
    .git_rollback(".", GitRollbackConfig::default())
    .build();
```

`mode` says where each iteration is noted: `Branch` (the default), `Commit`, `Tag` or `Stash`. All but `Stash` need a folder without changes outside a commit, and say so if it has any. What git ignores, and what is outside the repository, does not go back. `GitCheckpoints` does the same without an agent, and can go back to any iteration.

### Snapshot Store — LIFO Rollback

`SnapshotStore` captures the state before destructive operations and can reverse them, the last one first (Saga pattern). It keeps 100 by default (`with_max_snapshots`): past that the oldest can no longer be undone, and a file it kept for a deletion is deleted for good. What cannot be undone is an error:

```rust
use ai_assistant::SnapshotStore;

// A folder of our own, with three files to work on
let dir = std::env::temp_dir().join(format!("guide_snapshot_store_{}", std::process::id()));
std::fs::create_dir_all(&dir)?;
let (config, old_data) = (dir.join("config.json"), dir.join("old_data.csv"));
let (from, to) = (dir.join("a.txt"), dir.join("b.txt"));
for path in [&config, &old_data, &from] {
    std::fs::write(path, "original")?;
}

let mut store = SnapshotStore::new(dir.join("snapshots"));

// Before writing a file — store the original
store.snapshot_write(&config, "tool-call-1", "iteration-5")?;
std::fs::write(&config, "changed")?;

// To delete — this call takes the file away itself, by moving it to the store
store.snapshot_delete(&old_data, "tool-call-2", "iteration-5")?;
assert!(!old_data.exists());

// Before renaming
let renamed = store.snapshot_rename(&from, &to, "tool-call-3", "iteration-5")?;
std::fs::rename(&from, &to)?;

// Rollback a single operation
store.rollback(&renamed)?;
assert!(from.exists() && !to.exists());

// Rollback an entire iteration
store.rollback_iteration("iteration-5")?;
assert_eq!(std::fs::read_to_string(&config)?, "original");
assert!(old_data.exists());
assert_eq!(store.active_count(), 0);

// Cleanup expired snapshots (older than the TTL, one hour by default)
store.cleanup_expired();
std::fs::remove_dir_all(&dir)?;
```

`FileOperation` names ten operations: Write, Edit, Delete, Create, Rename, Move, Copy, Chmod, Append, CreateDir. There are snapshot methods for writing, deleting and renaming; a `Chmod` cannot be undone.

### Testing
```bash
cargo test --features "full" --lib -- tool_safety::tests
```

---

## 167. Sandbox Validator — Action-Level Security

`SandboxValidator` sits between the agent and every action, validating against the `AgentPolicy` and maintaining an audit trail.

### How It Works

```
Agent decides to call a tool
        ↓
SandboxValidator.validate(action)
        ↓
    ┌───────────────────────────────┐
    │ 1. Check AgentPolicy rules    │
    │ 2. Assess risk level          │
    │ 3. If risk > threshold → ask  │
    │ 4. Log to audit trail         │
    └───────────────────────────────┘
        ↓
Allow / Deny / AskUser
```

Two things that picture does not show:

- **"Ask" needs somebody to ask, and nobody is a no.** Since V568 a `SandboxValidator` with no approval handler **refuses** an action that needs approval, at every autonomy level, and its audit trail records `DeniedUnasked`. Until then only `Paranoid` refused and the others ran it. Who gets asked: an agent built with `.interaction(manager)`, or created by `AiAssistant::create_agent` on an assistant that has an interaction handler, asks that person through `InteractionApproval` (a yes/no question, logged; only a plain yes approves). `create_agent_headless` approves for itself and says so: its approvals are answers in the log of its auto-approving manager. For anything else, build the sandbox with `SandboxValidator::with_approval` and the handler you mean.
- **The loop knows what a tool does only if the tool says so.** A tool whose definition declares its effect (`ToolBuilder::effect(ToolEffectKind::WriteFile, "path")`) reaches the validator as that effect on that target: the policy's paths, commands and internet mode apply to it and its risk decides whether somebody is asked (V569). A tool that declares nothing is a call by name, of low risk: the policy can allow it, deny it or require approval for it (`require_approval_for_tool`), and no more. The tools of `register_os_tools` and the browser tools are of that second kind on purpose: they check their own paths, commands and URLs against the sandbox they were registered with.

### Integration

The `SandboxValidator` is created automatically from an `AgentPolicy` when building an `AutonomousAgent`:

```rust
use ai_assistant::{
    AgentPolicyBuilder, AgentRiskLevel, AuditDecision, ClosureApprovalHandler, InternetMode,
    SandboxValidator,
};
use std::sync::Arc;

// The default policy allows no path, no command, no URL and no MCP server: say what
// this agent may use
let policy = AgentPolicyBuilder::new()
    .allow_path("/home/user")
    .allow_path("/tmp")
    .allow_command("git")
    .internet(InternetMode::AllowList(vec!["example.com".to_string()]))
    .allow_mcp("file-tools")
    .build();

// Writes and commands also need approval (medium risk and up). This handler stands in
// for a person and says yes to anything below high risk.
let handler = ClosureApprovalHandler::new(|action, risk| {
    println!("asked about {action} ({risk:?})");
    risk < AgentRiskLevel::High
});
let mut sandbox = SandboxValidator::with_approval(policy, Arc::new(handler));

// Validate specific operations
assert!(sandbox.validate_file_read("/home/user/data.csv").is_ok());
assert!(sandbox.validate_file_write("/tmp/output.txt").is_ok()); // asked
assert!(sandbox.validate_command("git status").is_ok()); // asked
assert!(sandbox.validate_url("https://api.example.com").is_ok());
assert!(sandbox.validate_mcp("file-tools").is_ok());
assert!(sandbox.validate_tool("web_search").is_ok());

// What the policy does not allow is refused without asking
if let Err(refused) = sandbox.validate_command("curl https://example.com") {
    println!("{refused}");
}
assert_eq!(sandbox.count_by_decision(&AuditDecision::ApprovedByUser), 2);
assert_eq!(sandbox.count_by_decision(&AuditDecision::Denied), 1);

// Export audit trail as JSON: one entry per question, refusals included
let audit_json = sandbox.export_audit();
println!("{audit_json}");
assert_eq!(sandbox.audit_count(), 7);
```

### Audit Trail

Every action is logged with timestamp, risk level, and decision:

```rust
use ai_assistant::{AgentPolicyBuilder, AgentRiskLevel, AuditDecision, SandboxValidator};

let policy = AgentPolicyBuilder::new()
    .allow_path("/home/user/project")
    .allow_command("cargo")
    .build();
let mut sandbox = SandboxValidator::new(policy);

// Three actions: one allowed, one the policy denies, one that needs an
// approval and has nobody to ask for it
let _ = sandbox.validate_file_read("/home/user/project/src/main.rs");
let _ = sandbox.validate_file_read("/etc/passwd");
let _ = sandbox.validate_command("cargo build");

for entry in sandbox.audit_log() {
    println!("{}: {:?} {} → {:?} (risk: {:?})",
        entry.timestamp, // milliseconds since 1970
        entry.action.action_type,
        entry.action.target,
        entry.decision,  // Approved, Denied, ApprovedByUser, DeniedByUser, DeniedUnasked
        entry.risk,      // Safe, Low, Medium, High, Critical
    );
}

let log = sandbox.audit_log();
assert_eq!(log[0].decision, AuditDecision::Approved);
assert_eq!(log[1].decision, AuditDecision::Denied);
assert_eq!(log[2].decision, AuditDecision::DeniedUnasked);
assert_eq!(log[2].risk, AgentRiskLevel::Medium);
```

---

## 168. Complete Agent Configuration Guide

This section shows how all the agent configuration layers work together.

### Layer Overview

```
┌──────────────────────────────────────────────────────────────┐
│  AgentDefinition    — WHAT the agent IS (name, role, tools)  │
│  AgentPolicy        — WHAT it CAN DO (permissions, limits)   │
│  AgentMethodology   — how it works; the loop does not read it│
│  BrowserPolicy      — a checker you call; no agent slot      │
│  ToolSafetyProfile  — per-tool risk classification           │
│  SandboxValidator   — runtime enforcement + audit            │
└──────────────────────────────────────────────────────────────┘
```

### Option A: From JSON (AgentDefinition)

```rust
use std::sync::Arc;

use ai_assistant::unified_tools::{ToolCall, ToolDef, ToolOutput, ToolRegistry};
use ai_assistant::{
    create_agent_from_definition, make_response_generator, make_response_generator_factory,
    AgentDefinition, AgentDefinitionLoader, AgentPool, PoolTask,
};

let json = r#"{
    "agent": {
        "name": "security-auditor",
        "role": "Analyst",
        "model": "local/qwen2.5-coder:7b",
        "system_prompt": "You are a security auditor. Analyze code for vulnerabilities.",
        "temperature": 0.2
    },
    "tools": [
        { "name": "read_file", "needs_approval": false },
        { "name": "grep_codebase", "needs_approval": false },
        { "name": "write_file", "needs_approval": true }
    ],
    "guardrails": {
        "block_pii": true,
        "max_turns": 100,
        "blocked_patterns": ["rm -rf", "DROP TABLE"]
    }
}"#;

let definition: AgentDefinition = AgentDefinitionLoader::from_json(json)?;

// The tools you are willing to hand out. The agent gets only the ones its
// definition names; a named tool the registry lacks is dropped with a warning.
let mut tools = ToolRegistry::new();
tools.register(
    ToolDef::new("read_file", "Read a file of the project"),
    Arc::new(|_call: &ToolCall| Ok(ToolOutput::text("fn main() {}"))),
);

// Your model call: the conversation so far and how to sample in (the
// definition's temperature, top-p and token limit), the next message out.
let generator =
    make_response_generator(|_messages, _sampling| "No issues found.".to_string());

// What the runtime applies from the definition: name, system prompt (or a
// default for the role), the tool list, the autonomy level and its approval
// threshold, `max_turns`, and the guardrails: a tool marked `needs_approval`
// asks on every call, `block_pii` and `blocked_patterns` stop a tool call or
// an answer that matches, and `require_approval_for_destructive` makes
// deletions and risky commands ask at any level. Nobody to ask is a no: pass
// who approves in `AgentCreateOptions::approval_handler`. `temperature`,
// `top_p` and the token limit (the smaller of `max_tokens` and
// `max_tokens_per_response`) reach your generator on every turn; honouring
// them is the generator's part. A tool with `timeout_ms` that takes longer is
// an error for the agent, though what it was doing goes on. A definition with
// `memory` is refused, because this agent has none, and so is an unknown
// autonomy level.
let mut agent = create_agent_from_definition(&definition, generator, &tools)
    ?;
let result = agent.run("Audit src/auth.rs")?;
println!("{} ({} iteration)", result.output, result.iterations);

// Or let a pool build the agent per task. The factory receives the task's
// model override, or else the definition's `model`.
let factory = make_response_generator_factory(|model| {
    let model = model.unwrap_or("default").to_string();
    make_response_generator(move |_messages, _sampling| format!("answered by {}", model))
});
let mut pool = AgentPool::new(2, factory, tools);
pool.register_definition(definition);
let pooled = pool.execute_task_sync(
    "security-auditor",
    &PoolTask::new("audit-1", "Audit src/auth.rs"),
)?;
println!("{}", pooled.output);

// Or queue tasks and let it run them, the highest priority first and at most two at a
// time here. `run_queue` waits for all of them, or until the timeout; `dispatch` only
// starts what fits, for a caller with a loop of its own.
pool.submit_task(PoolTask::new("audit-2", "Audit src/db.rs").with_priority(5));
pool.submit_task(PoolTask::new("audit-3", "Audit src/api.rs").with_priority(9));
for done in pool.run_queue(std::time::Duration::from_secs(60)) {
    println!("{}: {:?}", done.task_id, done.result.map(|r| r.output));
}
```

**Feature flags**: `autonomous` (the wiring) and `tools` (the registry); both are in `full`.

A field the format does not have --- a misspelt `blocked_patterns`, say --- is an error that names it (`guardrails.forbidden_patterns`), in JSON, in TOML and from a file. `AgentDefinitionLoader::from_json_with(json, UnknownFields::Warn)` loads the definition anyway and returns the unknown fields as warnings. `metadata` is a free map.

### Option B: From Profile (ProfileRegistry)

```rust
use ai_assistant::ProfileRegistry;

let registry = ProfileRegistry::with_defaults();

// 8 built-in agent profiles:
//   coding-assistant, research-agent, devops-agent, data-analyst,
//   content-writer, code-reviewer, sysadmin, paranoid

let profile = registry.get_agent_profile("research-agent").unwrap();
// → full internet, read-only filesystem, search tools

// 4 conversation profiles:
//   casual (temp=0.9), technical (temp=0.3),
//   brainstorm (temp=1.1), interview (temp=0.5)

// 3 workflow profiles:
//   code-review-pipeline, research-report, bug-fix
```

### Option C: Builder Pattern (Full Control)

```rust
use std::sync::Arc;

use ai_assistant::unified_tools::{ToolCall, ToolDef, ToolOutput, ToolRegistry};
use ai_assistant::{
    make_response_generator, AgentMethodology, AgentPolicyBuilder, AgentRiskLevel,
    AutonomousAgent, AutonomyLevel, BrowserPolicy, BufferedInteractionHandler,
    InteractionManager, InternetMode, JsPermission, KnowledgeProvider,
};

// 1. Policy — what it can do
let policy = AgentPolicyBuilder::new()
    .autonomy(AutonomyLevel::Normal)
    .internet(InternetMode::SearchOnly)
    .allow_path("/home/user/project")
    .deny_command("rm")
    .max_cost(5.0)
    .max_runtime(600) // seconds
    .require_approval_above(AgentRiskLevel::High)
    .build();
assert_eq!(policy.max_runtime_secs, 600);

// 2. Methodology — how it works
let methodology = AgentMethodology::careful();

// 3. Browser policy: a checker you call yourself wherever you drive a browser.
// The agent builder has no slot for it.
let mut browser = BrowserPolicy::restrictive();
browser.js_permission = JsPermission::ReadOnly;
browser.allow_form_submission = false;
assert!(browser.validate_url("https://example.com/docs").is_allowed());
assert!(!browser.validate_url("http://example.com/docs").is_allowed());

// What the agent is handed: tools, knowledge, somebody to ask, and your model call
let mut tools = ToolRegistry::new();
tools.register(
    ToolDef::new("read_file", "Read a file of the project"),
    Arc::new(|_call: &ToolCall| Ok(ToolOutput::text("fn main() {}"))),
);

struct ProjectNotes;
impl KnowledgeProvider for ProjectNotes {
    fn enrich(&self, _query: &str) -> String {
        "The project forbids unsafe code.".to_string()
    }
}
let rag_provider: Arc<dyn KnowledgeProvider> = Arc::new(ProjectNotes);

// Questions and approval requests wait in this buffer until your UI answers them
let interaction = Arc::new(InteractionManager::new(
    Arc::new(BufferedInteractionHandler::new(120)),
    120,
));

// Stand-in for the model: the conversation so far in, the next message out
let response_generator =
    make_response_generator(|_messages, _sampling| "No issues found.".to_string());

// 4. Build the agent
let mut agent = AutonomousAgent::builder("my-agent", response_generator)
    .system_prompt("You are an expert analyst...")
    .policy(policy)
    .methodology(methodology)
    .max_iterations(100)
    .tool_registry(tools)
    .with_knowledge_provider(rag_provider)
    .interaction(interaction)
    .build();

let result = agent.run("Analyze the codebase for security issues")?;
assert_eq!(result.output, "No issues found.");
assert_eq!(result.iterations, 1);
```

### Multi-Agent Setup

```rust
use ai_assistant::multi_agent::{AgentRole, MultiAgentSession, OrchestrationStrategy};
use ai_assistant::{make_response_generator, AgentMethodology, AgentPolicy, AutonomousAgent};

// Stand-in for the model: conversation and sampling in, next message out
let generator = make_response_generator(|_conversation, _sampling| "Done.".to_string());

let mut session =
    MultiAgentSession::new("code-review", OrchestrationStrategy::BestFit, None);

// Add agents with different roles and policies
let reviewer = AutonomousAgent::builder("reviewer", generator.clone())
    .policy(AgentPolicy::default())
    .methodology(AgentMethodology::research())
    .build();

let fixer = AutonomousAgent::builder("fixer", generator.clone())
    .policy(AgentPolicy::autonomous())
    .methodology(AgentMethodology::fast())
    .build();

session.add_agent(reviewer, AgentRole::Reviewer);
session.add_agent(fixer, AgentRole::Executor);
session.add_task(ai_assistant::AgentTask::new("review", "Review src/auth.rs"));
// Assigns what waits and runs it, one task after another. Each agent writes its progress
// on the session's TaskBoard, and pausing or cancelling the row there pauses or stops it.
for (task, outcome) in session.run_tasks() {
    println!("{task}: {outcome:?}");
}
```

---

## 169. Rate Limit Strategy (V62)

Configurable behavior when an LLM provider returns HTTP 429.

### Strategies

```rust
use ai_assistant::{RateLimitStrategy, RetryConfig};

// Default: normal exponential backoff
let config = RetryConfig::default(); // RateLimitStrategy::Retry

// Wait for provider to reset (single-provider setup)
let config = RetryConfig::patient(); // WaitForReset { max_wait_secs: 300, default_wait_secs: 60 }

// Skip immediately to next provider
let config = RetryConfig::fast(); // ImmediateFallback

// Ask the user what to do
let config = RetryConfig::default().with_rate_limit_strategy(RateLimitStrategy::AskUser);
```

### User Decision Callback

```rust
use ai_assistant::{RateLimitDecision, RateLimitInfo, RateLimitStrategy, RetryConfig, RetryExecutor};

let config = RetryConfig::default().with_rate_limit_strategy(RateLimitStrategy::AskUser);
let executor = RetryExecutor::new(config);

// Stand-in for the provider: a 429 the first time, an answer the second
let mut calls = 0;
let result = executor.execute_with_rate_limit_handler(
    |_| {
        calls += 1;
        if calls == 1 {
            Err(anyhow::anyhow!("429 Too Many Requests from openai, retry after 1 second"))
        } else {
            Ok("Hello!")
        }
    },
    |info: RateLimitInfo| {
        println!("Rate limited by {}! retry-after: {:?}s",
            info.provider, info.retry_after_secs);
        // User decides:
        RateLimitDecision::Wait          // wait retry-after seconds (60 if the error gives none)
        // RateLimitDecision::RetryNow   // retry immediately
        // RateLimitDecision::SwitchProvider  // give up here, so that you can try the next provider
        // RateLimitDecision::Abort      // give up
    },
);
assert_eq!(result.value, Some("Hello!"));
assert_eq!(result.attempts, 2);
```

---

## 170. Cancellation Propagation (V62)

End-to-end cancellation across all subsystems.

### Streaming Cancellation

```rust
use ai_assistant::{AiAssistant, AiResponse};
use std::time::Duration;

let mut assistant = AiAssistant::new();

// Start cancellable generation
let token = assistant.send_message_cancellable("Explain quantum physics".into(), "");

// Cancel from another thread or UI button (here, a thread after two seconds)
std::thread::spawn(move || {
    std::thread::sleep(Duration::from_secs(2));
    token.cancel();
});

// Keep polling: it is poll_response() that saves the partial response to the
// conversation, when it receives the cancellation
while assistant.is_generating {
    match assistant.poll_response() {
        Some(AiResponse::Cancelled(partial)) => {
            // Saved as [assistant]: "Quantum physics describes...\n\n[... response interrupted]"
            println!("Cancelled with {} bytes received", partial.len());
        }
        Some(AiResponse::Error(e)) => println!("Error: {}", e),
        _ => std::thread::sleep(Duration::from_millis(10)),
    }
}

// User can continue later:
assistant.send_message("continue".into(), "");
// Model sees the partial response and continues from there
```

### HTTP Endpoints

The axum server (`server-axum`) detects client disconnection in `/chat/stream` and in streaming `/v1/chat/completions` and calls `cancel_token.cancel()`, stopping the upstream LLM generation. The embedded server (`AiServer`) does not: it finishes the generation.

### MapReduce Cancellation

```rust
use ai_assistant::{DataChunk, MapOutput, MapReduceJob, ReduceOutput};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::time::Duration;

// A job long enough to be caught halfway: 1000 chunks of 10 ms each
let (started, first_chunk) = mpsc::channel();
let mut job = MapReduceJob::new(
    "word-count",
    Arc::new(move |chunk: &DataChunk| {
        let _ = started.send(());
        std::thread::sleep(Duration::from_millis(10));
        vec![MapOutput::from_string(chunk.id.clone(), "1")]
    }),
    Arc::new(|key: &str, values: Vec<Vec<u8>>| {
        ReduceOutput::from_string(key, values.len().to_string())
    }),
);
for i in 0..1000 {
    job.add_input(DataChunk::new(format!("chunk-{}", i), Vec::new()));
}

let handle = job.cancellation_handle(); // Arc<AtomicBool>

// In another thread, once the job is running. (job.cancel() sets the same flag,
// but execute() clears it on starting and keeps the job borrowed until it ends)
std::thread::spawn(move || {
    let _ = first_chunk.recv();
    handle.store(true, Ordering::SeqCst);
});

// execute() checks between chunks and returns an error that names the phase
let error = job.execute().unwrap_err();
assert_eq!(error, "Job cancelled during map phase");
```

### P2P Task Cancellation

```rust
use ai_assistant::{NetworkConfig, NetworkNode, NodeMessage};

// The coordinator's node. Its identity (certificates) is kept in a directory
let mut config = NetworkConfig::default()
    .with_identity_dir(std::env::temp_dir().join("ai_assistant_guide_coordinator"));
config.discovery.enable_broadcast = false; // do not announce this node on the LAN
let network = NetworkNode::new(config)?;
// Connect to each worker from here: network.connect(worker_addr)?;

// Coordinator sends CancelTask to all workers, one by one: there is no broadcast
let msg = NodeMessage::CancelTask {
    job_id: "word-count".into(),
    reason: "User cancelled".into(),
};
for (worker, _addr, _reputation) in network.peers() {
    // Workers respond with CancelAck. It means "received": stopping the job is
    // up to the worker's program, which sees the message in poll_events()
    match network.request(&worker, msg.clone()) {
        Ok(NodeMessage::CancelAck { job_id, .. }) => println!("{} acknowledged", job_id),
        Ok(other) => println!("Unexpected answer: {:?}", other),
        Err(e) => println!("No answer: {}", e),
    }
}
```

---

## 171. Universal Event System (V64)

Subscribe to any event source and react with LLM prompts, notifications, or both.

### Event Sources

| Source | Method | Example Use Case |
|--------|--------|-----------------|
| Webhook | Receive POST | IFTTT, Zapier, GitHub CI |
| RSS/Atom | Poll feed | Blog posts, release notes |
| Web Scraper | Poll URL | Price drop, stock availability |
| Calendar | Poll iCal | Meeting reminders |
| MQTT | Subscribe | IoT sensor data |
| WebSocket | Connect | Live game scores |
| REST Poll | Poll API | API data changes |
| Email | Check IMAP | Important emails |

### Creating a Subscription

```rust
use ai_assistant::{EventSourceManager, EventRule, EventAction, EventSourceConfig, EventFilter};

let mut manager = EventSourceManager::new();

manager.add_rule(EventRule {
    id: "price-watch".into(),
    name: "PS5 Price Alert".into(),
    source: EventSourceConfig::Scraper {
        url: "https://shop.com/ps5".into(),
        selector: Some("price".into()),
        watch_field: None,
    },
    action: EventAction::Both,
    prompt_template: Some("The PS5 price changed: {{body}}. Should I buy?".into()),
    filters: vec![EventFilter::PriceBelow(400.0)],
    cooldown_secs: 3600,
    schedule: Some("*/15 * * * *".into()),
    enabled: true,
    created_by: None,
})?;
```

### Security

Events are marked as untrusted: `[EXTERNAL EVENT — untrusted data]`. Prompt injection patterns are filtered. Event-triggered prompts NEVER auto-execute tool calls. Max 10 auto-prompts/minute.

---

## 172. MQTT Home Backend (V64)

**Feature flag**: `home-automation` (this section and the six that follow).

Control devices through an MQTT broker, without Home Assistant. Each order opens a connection, and is an error if the broker does not say it has it. Only `mqtt://`, without encryption: with `use_tls`, the default, orders are refused.

```rust
use ai_assistant::{HomeBackend, MqttConfig, MqttHomeBackend, TopicConvention};

let config = MqttConfig::default()
    .with_broker_url("mqtt://192.168.1.100:1883".into())
    .with_topic_convention(TopicConvention::Zigbee2Mqtt)
    .with_use_tls(false)
    .with_allow_insecure_mqtt(true); // explicit opt-in for local network

let backend = MqttHomeBackend::new(config)?;

// The list of devices is asked to Zigbee2MQTT the first time it is needed. Others
// can be registered by hand, and then it is not asked
let payload = r#"[{"friendly_name": "living_room", "type": "Router",
                   "definition": {"description": "LED light bulb"}}]"#;
{
    let mut registry = backend.registry().lock().map_err(|e| e.to_string())?;
    for entry in MqttHomeBackend::parse_z2m_discovery(payload) {
        registry.register(entry);
    }
}
let devices = backend.list_devices(None)?;
assert_eq!(devices.len(), 1);
assert_eq!(devices[0].entity_id, "light.living_room");

// Checks it, limits how many there are in a minute, and sends it
let command = backend.call_service("light", "turn_on", "light.living_room", None)?;
assert_eq!(command["topic"], "zigbee2mqtt/living_room/set");
assert_eq!(command["payload"]["state"], "ON");
```

---

## 173. OpenHAB Backend (V64)

```rust
use ai_assistant::{HomeBackend, OpenHabBackend, OpenHabConfig};

let backend = OpenHabBackend::new(
    OpenHabConfig::default().with_base_url("http://openhab.local:8080".into()),
)?;

// Items mapped to HomeBackend interface: Dimmer and Color items are "light",
// Switch items are "switch"
let devices = backend.list_devices(Some("light"))?;
// The part after the dot is sent as the OpenHAB item name
backend.call_service("switch", "turn_off", "switch.porch_light", None)?;
```

---

## 174. CoAP Backend for Industrial IoT (V64)

```rust
use ai_assistant::{CoapBackend, CoapConfig, CoapDeviceEntry, HomeBackend};

let backend = CoapBackend::new(CoapConfig::default());
backend.register_device(CoapDeviceEntry {
    entity_id: "sensor.factory_temp".into(),
    address: "192.168.1.50".into(),
    port: 5683,
    resource_path: "/sensors/temperature".into(),
    name: "Factory Temperature".into(),
    domain: "sensor".into(),
    last_value: None,
    last_read: 0,
})?;

// Sends a CoAP GET over UDP. A device that does not answer is NOT an error: after
// the retransmissions (about 66 s with the default config) the state is the
// last known value, or "unavailable"
let state = backend.get_device("sensor.factory_temp")?;
println!("Temperature: {}", state.state);

// Or it tells its changes by itself (RFC 7641), until `observation` is dropped
// (it needs `observe_enabled` in the configuration)
let observation = backend.observe("sensor.factory_temp", |change| {
    println!("{} -> {}", change.old_state, change.new_state);
})?;
```

---

## 175. Custom IoT Devices (V64)

Describe a device that speaks MQTT, REST, or webhook, check the description, and evaluate its alert conditions against a reading. `HomeEventListenerManager::register_device` reads the ones with a REST URL every so often; the others are for your program:

```rust
use ai_assistant::{
    validate_custom_device, AlertCondition, CustomDeviceDefinition, EventAction, StateSource,
    ThresholdAlert,
};

// `new` takes the four fields that identify a device; the optional ones
// (command target, attribute schema, alerts) have `with_*` setters. A reading that is
// not as the attribute schema says arrives with what is wrong in its `problems`
let device = CustomDeviceDefinition::new(
    "Greenhouse Temp",
    "sensor.greenhouse_temp",
    "sensor",
    StateSource::MqttTopic("sensors/greenhouse/temp".into()),
)
.with_alerts(vec![ThresholdAlert {
    attribute: "temperature".into(),
    condition: AlertCondition::Above(35.0),
    action: EventAction::Both,
    cooldown_secs: 300,
    message_template: "Greenhouse temp is {{value}}°C!".into(),
}]);

// Checks the entity id, the type, the topic or URL of the source and the alert limits
validate_custom_device(&device)?;

// A condition is evaluated against a reading, given as text
assert!(device.alerts[0].condition.check("36.2", None));
assert!(!device.alerts[0].condition.check("21.0", None));
```

---

## 176. Device Event Listener (V64)

Keep track of the event sources you listen to and parse their events. The library opens no connection: reading the stream is yours:

```rust
use ai_assistant::{parse_ha_state_changed, HomeEventListenerManager, ListenerSource};

let mut listener = HomeEventListenerManager::default();

// Register a Home Assistant SSE source. The URL is validated and the listener is
// recorded; this version opens no connection, so `connected` stays false
let id = listener.subscribe(ListenerSource::HomeAssistantSse {
    url: "http://ha.local:8123/api/stream".into(),
    token: "your-long-lived-token".into(),
})?;

// Check active listeners
let active = listener.active_listeners();
println!("{} listeners active", active.len());
assert_eq!(active.len(), 1);
assert!(!active[0].connected);

// Reading the stream is up to you; the library parses its events.
// A fixed event stands in for one `data:` line of the stream
let event = r#"{"event_type":"state_changed","data":{"entity_id":"light.living",
    "old_state":{"state":"off"},"new_state":{"state":"on"}}}"#;
let change = parse_ha_state_changed(event).ok_or("not a state_changed event")?;
assert_eq!(change.entity_id, "light.living");
assert_eq!((change.old_state.as_str(), change.new_state.as_str()), ("off", "on"));

// Stop listening
assert!(listener.unsubscribe(&id));
assert!(listener.active_listeners().is_empty());
```

---

## 177. mDNS Auto-Discovery (V64)

Who offers Home Assistant, OpenHAB or an MQTT broker in the local network. That nobody answers is an empty list; that the network could not be asked, an error:

```rust
use ai_assistant::discover_services;

// It gathers the answers of three seconds
let services = discover_services(3)?;
for svc in &services {
    println!("Found: {} at {}:{}", svc.service_type, svc.hostname, svc.port);
}
// WARNING: mDNS can be spoofed — always verify before connecting
```

---

## 178. Home Automation Security (V64)

51 identified attack vectors. Key defenses:

| Defense | What it protects |
|---------|-----------------|
| SSRF validation on all URLs | Prevents metadata endpoint access |
| MQTT topic injection blocking | Prevents `$SYS` and wildcard attacks |
| TLS-by-default for MQTT | Prevents man-in-the-middle |
| Command rate limit in `call_service` | Prevents device flooding (10/min/device) |
| Event prompt sanitization | Prevents LLM prompt injection via events |
| No auto tool calls from events | Prevents unauthorized device control |
| RBAC ResourceType::Device | Controls who can access which devices |
| ConfigLock::HomeAutomation | Prevents config tampering |
| SecureString for credentials | Prevents credential leakage in logs |
| mDNS discovery-only | Prevents auto-connection to spoofed services |

## 179. Audio Effect Chain

```rust
use ai_assistant::{AudioEffectChain, AutoGainControl, NoiseGate};

let mut chain = AudioEffectChain::new();
chain.add_effect(Box::new(NoiseGate::new(-50.0)));       // Silence below -50dB
chain.add_effect(Box::new(AutoGainControl::new(-18.0))); // Move gradually towards -18dB

// Process a frame of PCM16 audio. This one stands in for the microphone: 20 ms at
// 16 kHz of very faint noise, about -64dB
let mut samples: Vec<i16> = vec![20; 320];
chain.process_frame(&mut samples, 16000);
assert!(samples.iter().all(|&s| s == 0)); // the gate silenced it

// Check latency: fixed estimates of each effect, not measurements
println!("Total latency: {}us", chain.total_latency_us());
for (name, latency, enabled) in chain.latency_breakdown() {
    println!("  {} ({}): {}us", name, if enabled { "on" } else { "off" }, latency);
}
```

## 180. Speaker Diarization (Auto-detect Speakers)

**Do not rely on it to tell people apart.** The voice print this crate ships (`MfccSpeakerVerifier`) is dominated by the loudness of the signal, and with the default threshold two different voices come out as the same speaker. What the API gives you is the bookkeeping of speakers around a `SpeakerVerifier`; bring a verifier with a real voice model.

```rust
use ai_assistant::{SpeakerDiarizer, MfccSpeakerVerifier, DiarizationResult};

let verifier = Box::new(MfccSpeakerVerifier::new());
let mut diarizer = SpeakerDiarizer::with_defaults(verifier);

// Process audio segments (1 second each at least: shorter ones are Inconclusive).
// Stand-in for the microphone: one second of a 255 Hz tone in short pulses
let audio_segment: Vec<i16> = (0..16000)
    .map(|i| ((i as f32 * 0.1).sin() * (i % 160) as f32 * 50.0) as i16)
    .collect();
match diarizer.process(&audio_segment, 16000) {
    DiarizationResult::Assigned { label, confidence, .. } => {
        println!("{} is speaking (confidence: {:.0}%)", label, confidence * 100.0);
    }
    DiarizationResult::NewSpeaker { label, .. } => {
        println!("New voice detected: {}", label);
    }
    DiarizationResult::Inconclusive => {} // silence or too short
}

assert_eq!(diarizer.speaker_count(), 1);
diarizer.reset(); // Start fresh session
assert_eq!(diarizer.speaker_count(), 0);
```

## 181. Voice Cloning

```rust
use ai_assistant::{
    assess_enrollment_quality, AudioFormat, ElevenLabsCloneProvider, SynthesisOptions,
    VoiceCloneProvider, XttsCloneProvider,
};

// A recording of the voice to clone: 16-bit mono WAV at 16 kHz, 6 seconds or more
let audio_bytes = std::fs::read("my_voice.wav")?;
let options = SynthesisOptions::default();

// Check audio quality before cloning
let (quality, warnings) = assess_enrollment_quality(&audio_bytes, 16000);
if quality < 0.3 {
    println!("Audio too poor: {:?}", warnings);
}

// ElevenLabs (cloud): reads the key from ELEVENLABS_API_KEY
let provider = ElevenLabsCloneProvider::from_env()?;
let voice_id = provider.enroll(&audio_bytes, AudioFormat::Wav, "My Voice", 16000)?;
let result = provider.synthesize_cloned("Hello world", &voice_id, &options)?;

// Coqui XTTS v2 (local): `xtts-api-server` on this machine, at http://localhost:8020.
// The provider keeps the recording: it lasts as long as the provider does.
let xtts = XttsCloneProvider::local().with_language("en");
let voice_id = xtts.enroll(&audio_bytes, AudioFormat::Wav, "Local Voice", 16000)?;
let result = xtts.synthesize_cloned("Hello", &voice_id, &options)?;
```

## 182. Audio Model Management

```rust
use ai_assistant::{AudioModelRegistry, AudioModelCategory, ModelStatus};

let registry = AudioModelRegistry::new();
println!("Model dir: {}", registry.model_dir());

// Browse catalog
for model in registry.models_by_category(AudioModelCategory::Stt) {
    let status = registry.model_status(model);
    let icon = match status {
        ModelStatus::Installed { .. } => "[x]",
        ModelStatus::NotInstalled => "[ ]",
        ModelStatus::Corrupted { .. } => "[!]",
    };
    println!("{} {} ({})", icon, model.name, model.size_estimate);
}

// Download with progress
let model = registry.find_model("whisper-base.en").unwrap();
registry.download_model(model, |downloaded, total| {
    println!("Progress: {}/{} bytes", downloaded, total);
})?;
```

## 183. ai_virtual_mic — Quick Start

```bash
# Build (requires audio-io feature)
cargo run --bin ai_virtual_mic --features audio-io

# The GUI opens with 5 modes:
# - Monitor: VU meter + speaker detection
# - Passthrough: your voice through the effects that are on
# - Transform: what you say, said again by another voice (STT → TTS)
# - Agent: an assistant that listens and answers
# - Group Queue: turns between several people
```

### Agent Mode Setup
1. Select **Agent** mode in the left panel
2. Open the **Agent** tab in the bottom panel
3. Choose a preset: **Local (Ollama)**, **Cloud (OpenAI)**, or **Remote Node**, and the services
   that transcribe and speak. Their keys are read from the environment
4. Click **Initialize Agent**
5. Click **Start** — speak to the agent by name (default: "Luna")

### Discord AI Setup
1. Install VoiceMeeter Banana (free) — provides virtual audio cables
2. Click **Discord AI Mode** button — auto-detects virtual devices
3. In Discord Web: set output to VoiceMeeter Input, mic to VoiceMeeter Aux Output
4. Click **Start** — the AI joins as a voice participant

### Virtual Mic Setup by Platform

| Platform | Driver | Setup |
|----------|--------|-------|
| **Windows** | VoiceMeeter Banana (free) | Install, restart. Provides VoiceMeeter Input/Output + Aux Input/Output |
| **Windows** | VB-Cable (free) | Install VB-Cable A + B from vb-audio.com. Provides CABLE Input/Output × 2 |
| **Linux** | PulseAudio | `pactl load-module module-null-sink sink_name=VirtualMic sink_properties=device.description=VirtualMic` |
| **Linux** | PipeWire | `pw-cli create-node adapter { factory.name=support.null-audio-sink node.name=VirtualMic media.class=Audio/Sink }` |
| **macOS** | BlackHole (free) | Download .pkg from github.com/ExistentialAudio/BlackHole, install, restart |

## 184. MCP Voice Tools

8 tools for speaker management and voice cloning via MCP:

| Tool | Description |
|------|-------------|
| `voice_enroll_speaker` | Enroll speaker from base64 PCM16 audio |
| `voice_identify_speaker` | Identify speaker from audio sample |
| `voice_list_speakers` | List enrolled speaker profiles |
| `voice_remove_speaker` | Remove a speaker profile |
| `voice_gate_config` | Configure only_owner / allow_unknown |
| `voice_clone_create` | Create cloned voice (ElevenLabs/XTTS) |
| `voice_clone_synthesize` | Synthesize with cloned voice |
| `voice_clone_list` | List cloned voice profiles |

## 185. LLM Enhancement — Optional Module Improvement

```rust
use ai_assistant::conversation_compaction::{
    CompactableMessage, CompactionConfig, ConversationCompactor,
};
use ai_assistant::{LlmEnhancer, MockLlm};

// The LlmEnhancer trait — implement for your LLM provider
struct MyLlm;
impl LlmEnhancer for MyLlm {
    fn generate(&self, prompt: &str, max_tokens: usize) -> Result<String, String> {
        // Call your LLM provider here
        Ok("response".to_string())
    }
    fn model_name(&self) -> &str { "my-model" }
}

// Enable LLM enhancement on any module
// Example: conversation compaction with LLM summarization
let mut config = CompactionConfig::default(); // no setter for this field: assign it
config.llm_enhanced = true; // Enable LLM enhancement
let compactor = ConversationCompactor::new(config);

// A conversation long enough to be compacted (more than the 20 messages kept by default)
let messages: Vec<CompactableMessage> = (0..30)
    .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
    .collect();

// With LLM: the model reads the messages that are removed, twenty per call, and
// writes the summary. If a call fails, the summary is the heuristic one.
let result = compactor.compact_with_llm(messages.clone(), Some(&MyLlm));

// Without LLM: falls back to heuristic (counts + topics)
let result = compactor.compact_with_llm(messages.clone(), None);

// For testing: use MockLlm
let mock = MockLlm::new("{\"summary\": \"Test summary\"}");
let result = compactor.compact_with_llm(messages.clone(), Some(&mock));
assert_eq!(result.summary.as_deref(), Some("Test summary"));
```

### All 17 LLM-Enhanced Modules

| Module | Method | What it does with LLM |
|--------|--------|-----------------------|
| Conversation Compaction | `compact_with_llm()` | The model reads the removed messages, twenty per call, and summarizes them |
| Entity Extraction | `extract_entities_with_llm()` | NER: person, org, location, date, concept |
| Intent Classification | `classify_with_llm()` | Semantic intent + confidence |
| Query Expansion | `expand_with_llm_enhancer()` | LLM paraphrasing for RAG queries |
| Response Quality | `analyze_with_llm()` | Relevance, coherence, completeness scores |
| Topic Detection | `detect_topics_with_llm()` | Semantic topic classification |
| Auto-Model Selection | `classify_task_with_llm()` | Task type + complexity |
| Guardrail Evaluation | `detect_with_llm()` | Injection detection (defense-in-depth) |
| RAG Tier Selection | `suggest_tier_with_llm()` | Query → optimal tier recommendation |
| Document Chunking | `suggest_chunk_boundaries_with_llm()` | Semantic split points |
| KG Enrichment | `infer_relations_with_llm()` | Entity relationship inference |
| Procedural Evolution | `analyze_failure_with_llm()` | Failure analysis + suggestions |
| Speaker Intent | `classify_intent_with_llm()` | Intent + urgency beyond emotion |
| Home Automation | `interpret_home_command_with_llm()` | "Make it warmer" → climate command |
| Agent Decomposition | `decompose_task_with_llm()` | Task → steps with complexity |
| Sentiment Trend | `analyze_sentiment_trend_with_llm()` | Improving/stable/declining |
| Multi-Agent Consensus | `synthesize_responses_with_llm()` | Best answer from multiple agents |

## 186. ai_setup — Configuration & Management Tool

### Quick Start

```bash
# Check what's available on your system
ai_setup check

# Interactive setup wizard
ai_setup init

# Validate your config
ai_setup validate

# Start a node
ai_setup start

# Check status
ai_setup status
```

### Configuration Management

```bash
# Show config, without the secrets
ai_setup config show --redact

# Get/set specific values
ai_setup config get provider.model
ai_setup config set generation.temperature 0.5

# Compare configs
ai_setup config diff config-prod.toml config-dev.toml

# Export/import
ai_setup export json config-export.json
ai_setup import config-from-colleague.toml
```

### Docker Operations

```bash
# Build Docker image
ai_setup docker build

# Start 3-node cluster with Redis
ai_setup docker up redis

# Check container status
ai_setup docker status

# View logs
ai_setup docker logs node1 50

# Stop everything
ai_setup docker down
```

### Install Prerequisites

These print how to install each thing. They install nothing.

```bash
# Ollama
ai_setup install ollama

# Pull a model
ai_setup install model llama3.2

# Docker instructions
ai_setup install docker
```

### Backup & Restore

```bash
# Create backup
ai_setup backup

# Restore from backup
ai_setup restore ai_assistant_backup_20260401_093000.gz
```

### GUI Version

```bash
# Launch graphical setup tool
cargo run --bin ai_setup_gui --features gui
```

The GUI has 6 tabs: Setup (environment scan), Config (editor), Nodes (management),
Docker (containers), Models (Ollama), Backup (archive).

## 187. ai_optimize — ML Configuration Optimizer

### Quick Start

Write the questions, each with a text that a right answer has:

```json
[
  {"prompt": "What is 17 + 25? Only the number.", "expect": "42"},
  {"prompt": "Capital of Australia? One word.", "expect": "Canberra"}
]
```

```bash
# Ask them with ten configurations
ai_optimize run --tasks tasks.json --model llama3.2:3b --rounds 10

# Another provider, by the name it has in the library
ai_optimize run --tasks tasks.json --provider LlamaCpp --url http://localhost:8080 --model any

# Check current best config and phase
ai_optimize status

# Generate HTML report with charts
ai_optimize report --html optimization_report.html

# List all configuration arms being tested
ai_optimize arms

# Reset and start fresh: needed to change the model or the tasks
ai_optimize reset
```

The score of a configuration is the part of the answers that are right. If the model cannot be reached the run stops and nothing is saved.

### How It Works

It tries `temperature`, `top_p` and the limit of the reply, which are what reaches the model:

**Phase 1 — Ablation**: Starts from the usual values, sets one at a time to zero (for `top_p` and the limit, that is «not set») and measures the difference.

**Phase 2 — Bayesian Search**: Explores combinations. A surrogate model (KNN) predicts the scores of configurations not tried yet, and the one with the most expected improvement is next.

**Phase 3 — Fine-tuning**: Moves the numbers of the best configuration a little up and down.

### From a Program

`ConfigOptimizer::run_round` takes any function that scores a configuration or says why it could not, and `with_features` says which parameters to try: with your own you can also measure RAG, prompts or guardrails. `compute_reward` combines quality, latency and cost as an `OptimizationGoal` says; the optimizer uses the score of your function as it is, so call it there if you want one.

### Code Changes

The commit it runs on is noted. When it changes, what was measured before weighs less and the optimizer explores again.

 — Distributed GPU Sharing Network

### Quick Start: Provider (earn credits)

```bash
ai_setup install model llama3.2       # pull a model
ai_gpu_share start --provider          # share your GPU
```

### Quick Start: Consumer (use the network)

```bash
ai_gpu_share start --gateway           # gateway at localhost:8090

# Use with any OpenAI-compatible app:
curl http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3.2", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Both Provider + Consumer (default)

```bash
ai_gpu_share start                     # provide + consume
# Local model = free, network model = costs credits
```

### Monitoring

```bash
ai_gpu_share credits                   # balance, pending, earned/spent
ai_gpu_share models                    # available models on network
ai_gpu_share peers                     # connected nodes
ai_gpu_share status                    # full dashboard
```

### Privacy: PII Tokenization

Personal data is automatically masked before sending to remote nodes:
```
Your prompt:  "Hi Alfredo, confirm my booking in Madrid"
Sent to node: "Hi [nombre1], confirm my booking in [ciudad1]"
Response:     "Hi [nombre1], your [ciudad1] booking is confirmed"
You see:      "Hi Alfredo, your Madrid booking is confirmed"
```

### Routing Strategies

Set via config or per-request header `X-GPU-Share-Route`:
- `local_only` — never use network (max privacy)
- `local_priority` — wait for local GPU, network as fallback (default)
- `network_only` — always use network
- `auto` — decides based on queue + credits + prompt size

### Backup Identity

```bash
ai_gpu_share backup-keys               # export identity (3 files, 96 bytes)
ai_gpu_share restore --keys /backup/   # restore on new hardware
```

Your credits and reputation live on the network — you only need your private key to access them.

## 189. Audio Effects — Creative + Industrial Noise

### Creative Voice Effects

```rust
use ai_assistant::{AudioEffectChain, PitchShifter, RobotVoice, AutoTune, EchoEffect, MegaphoneEffect};

// Effects run in the order they are added; a real chain would pick one or two
let mut chain = AudioEffectChain::new();

// Helium voice (+12 semitones)
chain.add_effect(Box::new(PitchShifter::helium()));

// Darth Vader (-8 semitones)
chain.add_effect(Box::new(PitchShifter::darth_vader()));

// Robot voice (ring modulation)
chain.add_effect(Box::new(RobotVoice::default_robot()));

// AutoTune (snap to nearest note)
chain.add_effect(Box::new(AutoTune::full()));

// Echo (300ms delay, 40% feedback)
chain.add_effect(Box::new(EchoEffect::default_echo()));

// Megaphone (bandpass + distortion)
chain.add_effect(Box::new(MegaphoneEffect::default_megaphone()));

// Process audio: 20 ms at 16 kHz (stand-in for the microphone: a 255 Hz tone)
let mut samples: Vec<i16> = (0..320)
    .map(|i| ((i as f32 * 0.1).sin() * 8000.0) as i16)
    .collect();
chain.process_frame(&mut samples, 16000);
```

### Industrial Noise Suppression

For someone working in a factory — reduces machinery/impact noise while preserving voice:

```rust
use ai_assistant::{AudioEffectChain, IntelligentNoiseReducer};

let mut chain = AudioEffectChain::new();

// Factory preset: non-voice sounds at 70% of voice level
chain.add_effect(Box::new(IntelligentNoiseReducer::factory()));

// Construction preset: more aggressive, 50% of voice level
// chain.add_effect(Box::new(IntelligentNoiseReducer::construction()));

// 20 ms at 16 kHz (stand-in for the microphone: a 255 Hz tone in short
// pulses, which is what the detector takes for a voice)
let mut samples: Vec<i16> = (0..320)
    .map(|i| ((i as f32 * 0.1).sin() * (i % 160) as f32 * 50.0) as i16)
    .collect();
let original = samples.clone();

chain.process_frame(&mut samples, 16000);
// Voice passes through untouched
assert_eq!(samples, original);
// Machinery/impacts louder than that are lowered to 70% of the voice level heard
// so far. Until a voice has been heard there is no level, and they pass untouched
```

The noise reducer detects voice vs non-voice using:
- Zero-crossing rate (voice has regular crossings, noise is chaotic)
- How peaky the waveform is (computed on the samples, not on a spectrum: a steady tone from a machine can pass for a voice)
- Energy tracking (adapts to voice level over time)

## 190. Group Queue — Multi-User Audio Priority Protocol

Coordinate multiple `ai_virtual_mic` clients sharing a voice channel (Discord, in-game, Zoom).
Each client owns a beacon slot (15.0–16.6 kHz) and signals its state via inaudible tones.

### Quick Start (LAN)

```bash
# On host machine (one person):
cargo run --bin ai_virtual_mic_host -- --preset squad --callouts 2 --slots 8
# → Listening on 0.0.0.0:9876

# On each client machine:
cargo run --features audio-io --bin ai_virtual_mic
# 1. Set Mode → "Group Queue"
# 2. Tab "Group Queue" → Host: "192.168.1.10:9876" → My name → Connect
# 3. Click Start
```

### Capture Modes

| Mode | Behaviour | Key |
|------|-----------|-----|
| **VAD** | Auto-record on voice; finalize after configurable silence (0.5–5 s) | — |
| **Push-To-Talk** | Record only while key held; queue on release | F9 |
| **Override PTT** | Live bypass, interrupt lower-priority speakers (host-authorized) | Shift+F9 |
| **Continuous** | Record everything, chunk every 60 s | — |

### Interrupt Policies

| Policy | When higher priority starts |
|--------|---------------------------|
| **Hard** | Cut immediately |
| **Soft** | Cut at next silence in current message |
| **Finish** | Let current message end |

After interruption, resume from: Restart / Continue / Continue−5s.

### Priority Presets

```bash
ai_virtual_mic_host --preset flat     # All slots P5, no override
ai_virtual_mic_host --preset squad    # Slots 0-1 P10+override, 2-4 P7, rest P3
ai_virtual_mic_host --preset meeting  # Slot 0 P10+override (presenter), rest P3
```

### Standalone Mode (no host)

In the Group Queue tab, pick slot and preset manually (honour-system).
Table stays local — no network required. Beacons still coordinate via audio.

---

## 191. Cost Intelligence — Integrated Budget & Savings Tracking (V75)

`ai_assistant` ships with a fully integrated cost dashboard: every completed chat response is recorded (with estimated token counts), daily/monthly budgets are applied before each message is sent, future spend is projected from session rates, and the allocator tells you how many tokens it saved. All of this runs inside the same process — no external SaaS, no LangSmith.

### Enable Cost Tracking

Wire a `CostDashboard` into `AiAssistant` via the builder. Once enabled, every answer records an entry, and every message is held to the limits before it is sent:

- One that does not fit is **not sent**: it gives `ResourceLimitError::BudgetRefused`, as an `Err` or as `AiResponse::Error` depending on the method.
- Past `alert_threshold_pct`, it is sent and `AiEvent::BudgetWarning` is emitted.
- A cloud model with **no known price** is refused while there is a limit. Give it one with `cost_dashboard_mut()` and `CostDashboard::add_pricing`. Local providers (Ollama, LM Studio, llama.cpp...) are free.
- Days and months are UTC, and each starts at zero.

The check is an estimate: the answer is taken to be as long as what is sent. An image counts by the price of its model (`ModelPricing::with_image_cost`), or by its size where that is how it is paid. With a limit set, an image whose price or size is not known is refused, as a model without a price is. What the library asks a model for its own work (compacting a conversation, extracting facts) is recorded as `RequestType::OwnWork`, and when the budget does not let it, the library does that work without the model.

```rust
use ai_assistant::{AiAssistant, CostAwareConfig};

let cost = CostAwareConfig::default()
    .with_enabled(true)
    .with_daily_budget(Some(5.00))       // USD
    .with_monthly_budget(Some(100.00))
    .with_per_request_limit(Some(0.50))
    .with_alert_threshold_pct(0.8);      // a fraction of the budget, not a percentage

let assistant = AiAssistant::new()
    .with_cost_config(cost);
```

### Read Cost Reports

`CostDashboard::format_report()` returns a human-readable summary including totals, per-model and per-type breakdowns, and projections:

```
=== Cost Report ===
Session started: 2026-04-09T10:15:23Z
Total cost: $0.3421 (124 requests)
Average: $0.0028 per request

By model:
  claude-sonnet-4-5: $0.2100 (82 requests)
  gpt-4o-mini:       $0.1321 (42 requests)

--- Projections ---
  Requests/hour: 12.4
  Projected daily: $0.82
  Projected monthly: $24.65
```

### Savings from the Context Budget Allocator

`AllocationResult` now reports how much the allocator compressed away:

```rust
use ai_assistant::{ContextBudgetAllocator, ContextItem, ContextSourceType};

let allocator = ContextBudgetAllocator::default(); // what does not fit is dropped, lowest score first

// Text, its tokens, how relevant it is, where it comes from
let items = vec![
    ContextItem::new("Chunk from the manual...", 600, 0.9, ContextSourceType::Rag),
    ContextItem::new("Something said last week...", 500, 0.4, ContextSourceType::Memory),
];

let result = allocator.build_from_items(items, 800); // 800 tokens of budget
println!("candidate: {} tokens", result.total_candidate_tokens);
println!("used:      {} tokens", result.tokens_used);
println!("saved:     {} tokens ({:.1}%)",
    result.tokens_saved,
    (1.0 - result.compression_ratio) * 100.0);
assert_eq!(result.total_candidate_tokens, 1100);
assert_eq!(result.tokens_used, 600);
assert_eq!(result.tokens_saved, 500);

// Convert token savings to USD using the model's input price
let usd_saved = result.estimated_cost_saved(3.0);  // $3/M input tokens
assert!((usd_saved - 0.0015).abs() < 1e-9);
```

### Session Persistence

Serialize the dashboard across restarts with `CostDashboardSnapshot` (schema-versioned, validated on restore):

```rust
use ai_assistant::{CostDashboard, CostDashboardSnapshot, RequestType};

let mut dashboard = CostDashboard::new();
dashboard.record("gpt-4o", 1000, 500, RequestType::Chat); // input and output tokens

// Save
let path = std::env::temp_dir().join("ai_assistant_guide_cost.json");
let snapshot = dashboard.snapshot();
std::fs::write(&path, serde_json::to_string(&snapshot)?)?;

// Restore, in the next session (validates costs: NaN/Infinity/negative → 0.0)
let loaded: CostDashboardSnapshot = serde_json::from_slice(&std::fs::read(&path)?)?;
let mut restored = CostDashboard::new();
restored.restore(loaded);
assert_eq!(restored.total_requests(), 1);
```

### Cost Tools via MCP

Expose read-only cost visibility to MCP clients with `register_cost_tools()`:

```rust
use ai_assistant::cost_integration::register_cost_tools;
use ai_assistant::{CostDashboard, McpServer};
use std::sync::{Arc, Mutex};

let mut mcp_server = McpServer::new("my-app", "1.0.0");
let dashboard = Arc::new(Mutex::new(CostDashboard::new()));

register_cost_tools(&mut mcp_server, dashboard.clone());
// Adds 3 tools, all with read_only_hint: true:
//   - cost_report           → full format_report() output
//   - cost_budget_status    → remaining budget + projections
//   - cost_savings_summary  → total and average cost, by model and by type

// What an MCP client sees:
let tools = mcp_server.handle_message(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
assert!(tools.contains("cost_savings_summary"));
assert_eq!(tools.matches(r#""readOnlyHint":true"#).count(), 3);
```

Tools expose only aggregated data — never per-request details — to avoid leaking spending patterns to untrusted clients.

### Security Notes

The cost module is hardened against 10 attack vectors catalogued in `docs/IMPROVEMENTS_V75.md`:

- **CSV injection** in `export_csv()` → `sanitize_csv_field()` escapes formula-prefix chars (`= + - @`)
- **Unbounded growth** → `MAX_ENTRIES = 100_000` with FIFO eviction
- **Float NaN/Infinity budget bypass** → `validate_cost()` rejects non-finite and negative values
- **Persistence tampering** → costs are re-validated on restore (the schema version is stored and not checked)
- **MCP info disclosure** → all tools `read_only_hint: true`, aggregated data only
- **Negative pricing** → `estimated_cost_saved()` clamps `input_cost_per_million` to `>= 0.0`

For concurrent use, wrap `CostDashboard` in `Arc<Mutex<_>>` — the struct itself is single-threaded by design.
## 192. Configuring a `#[non_exhaustive]` Config: `with_*` Setters (V446)

Nearly every configuration type in this crate is `#[non_exhaustive]`. That
attribute exists for you: a field added in 0.2.410 will not break code written
against 0.2.405. What it costs is the struct **expression**, `..Default::default()`
included:

```rust,compile_fail
use ai_assistant::VectorDbConfig;

// error[E0639]: cannot create non-exhaustive struct using struct expression
let cfg = VectorDbConfig { dimensions: 1536, ..Default::default() };
```

What it does **not** cost is assigning to a field of a value you already own —
every field of every config here is `pub`, so this always worked and still does:

```rust
use ai_assistant::VectorDbConfig;

let mut cfg = VectorDbConfig::default();
cfg.dimensions = 1536;
assert_eq!(cfg.dimensions, 1536);
```

That is the honest shape of the problem, measured with two throwaway crates
rather than remembered: not a locked door, a door you can only go through one
statement at a time. You could not build a config in argument position, could
not chain, and needed a `mut` binding for a value you were about to hand away.

Since V446 you can do it in one expression:

```rust
use ai_assistant::VectorDbConfig;

let cfg = VectorDbConfig::default()
    .with_dimensions(1536)
    .with_collection_name("papers".to_string());
```

Every public field of every input config has a `with_<field>` that takes the
field's own type and returns `Self`. There are **204** such types; 17 more have a
dedicated `*Builder` (used where there are required fields or validation at
construction) and 15 have a `new` that takes the values with no sensible default
— `S2SConfig::new(model_id, input_format, output_format, capability)`, for
instance, because guessing an audio format would send the wrong bytes to the
model.

### The case that *was* a locked door

A config with no `Default` **and** no function returning it cannot be obtained at
any price, and there setters are no help at all. `MockHttpServer` (N159) was one:
a test double nobody outside the crate could point anywhere. The gate calls this
class `NO_SEED` and keeps it separate from the merely awkward case, because the
fix is different — a producer, not a setter.

Measured 2026-10-26: of 316 `#[non_exhaustive]` public structs, **174 that a
public function takes as an argument** were in one of the two states. Both cases
that got noticed were noticed the hard way, months apart, by somebody trying to
use the library.

### Unit tests cannot see this, by construction

`#[non_exhaustive]` does not apply inside the declaring crate, so a unit test
builds these with a literal and passes. The instruments that *can* see it are
doctests — they compile as a separate crate — and a real consumer crate. This is
the same blind spot as the 11 unbuildable core types found in V317.

It is enforced by `scripts/check_config_constructible.py`, a CI gate that fails
on `NO_SEED`, on a type whose fields cannot be set in one expression, and on
setters that do not cover every public field. That last half is the one that
matters going forward: a config that grows a field without growing its setter is
a hole that only a consumer finds.

### Setters whose name is not `with_<field>`

Some predate the sweep and read better: `AiConfig::with_model` sets
`selected_model`. The gate reads a setter's **body**, not its name, so it counts
`self.selected_model = ...` as covering that field and does not demand a second
setter. Hand-written setters stay as they are.

### Three types are deliberately still closed

`SkillDefinition`, `WasmArtifact` and `ConfigSearchResult` are records the
library should produce, not configurations you fill in: they carry computed
hashes, signatures and status labels. Handing out a setter for
`ed25519_sig_hex` would be handing out a way to write a provenance by hand. They
are listed with their reasons in
`scripts/config_constructible_baseline.toml`, and what they need is a producer,
which is design work rather than a setter.
