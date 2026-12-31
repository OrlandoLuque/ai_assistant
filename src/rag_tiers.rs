//! RAG Tier System - Configurable retrieval augmented generation with cost/quality tradeoffs
//!
//! This module provides a comprehensive tier system for RAG (Retrieval-Augmented Generation)
//! that allows applications to choose between different levels of sophistication,
//! from simple keyword search to full agentic retrieval.
//!
//! # Tiers Overview
//!
//! | Tier | Extra LLM Calls | Description |
//! |------|-----------------|-------------|
//! | Disabled | 0 | No RAG, only conversation context |
//! | Fast | 0 | FTS5 keyword search only |
//! | Semantic | 0 | FTS5 + embeddings + hybrid search |
//! | Enhanced | 1-2 | + Query expansion + reranking |
//! | Thorough | 3-5 | + Multi-query + compression + self-reflection |
//! | Agentic | N | Iterative agent that searches until satisfied |
//! | Graph | N+ | + Knowledge graph traversal |
//! | Full | N+ | All features enabled |
//!
//! # Usage
//!
//! ```rust
//! use ai_assistant::rag_tiers::{RagTierConfig, RagTier, RagFeatures};
//!
//! // Simple: use a predefined tier
//! let config = RagTierConfig::with_tier(RagTier::Enhanced);
//!
//! // Advanced: customize specific features
//! let mut config = RagTierConfig::with_tier(RagTier::Enhanced);
//! config.features.contextual_compression = true;  // Add from higher tier
//! config.features.reranking = false;  // Disable from current tier
//! config.use_custom_features = true;  // Use custom instead of tier defaults
//!
//! // Check requirements
//! let reqs = config.check_requirements();
//! for req in reqs {
//!     println!("Required: {:?}", req);
//! }
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ============================================================================
// RAG Features - Fine-grained control over individual capabilities
// ============================================================================

/// Individual RAG features that can be enabled/disabled
///
/// Each feature has associated costs (LLM calls, compute time) and requirements
/// (embedding models, databases, etc.)
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct RagFeatures {
    // === Retrieval Methods ===
    /// FTS5 full-text search (keyword matching via BM25)
    /// Cost: None | Requires: SQLite FTS5
    pub fts_search: bool,

    /// Semantic search using embedding vectors
    /// Cost: Embedding computation | Requires: Embedding model
    pub semantic_search: bool,

    /// Hybrid search: combine FTS + semantic with score fusion
    /// Cost: Both FTS and semantic | Requires: Both enabled
    pub hybrid_search: bool,

    /// Discourse-aware chunking for better segment boundaries
    /// Cost: None (preprocessing) | Requires: Discourse boundary data
    pub discourse_chunking: bool,

    // === Query Enhancement ===
    /// Expand query with synonyms and related terms (no LLM)
    /// Cost: None | Requires: Synonym dictionary
    pub synonym_expansion: bool,

    /// LLM-based query expansion (generate query variants)
    /// Cost: 1 LLM call | Requires: None
    pub query_expansion: bool,

    /// Decompose complex queries into multiple sub-queries
    /// Cost: 1 LLM call | Requires: None
    pub multi_query: bool,

    /// Generate hypothetical document to search (HyDE)
    /// Cost: 1 LLM call + embedding | Requires: Embedding model
    pub hyde: bool,

    // === Result Processing ===
    /// Rerank results using LLM scoring
    /// Cost: 1 LLM call | Requires: None
    pub reranking: bool,

    /// Use cross-encoder model for more accurate reranking
    /// Cost: Inference | Requires: Cross-encoder model
    pub cross_encoder_rerank: bool,

    /// Combine multiple result sets with Reciprocal Rank Fusion
    /// Cost: None | Requires: Multiple retrieval methods
    pub fusion_rrf: bool,

    /// Extract only relevant parts from retrieved chunks
    /// Cost: 1 LLM call per chunk | Requires: None
    pub contextual_compression: bool,

    /// Include surrounding context for matched sentences
    /// Cost: None | Requires: Stored sentence boundaries
    pub sentence_window: bool,

    /// Return parent document when child chunk matches
    /// Cost: None | Requires: Parent-child relationships stored
    pub parent_document: bool,

    /// Remove duplicate/near-duplicate chunks from results
    /// Cost: None (compute) | Requires: None
    pub deduplication: bool,

    /// Maximal Marginal Relevance for diverse results
    /// Cost: None (compute) | Requires: Multiple results
    pub diversity_mmr: bool,

    /// Multi-stage reranking pipeline (coarse → fine)
    /// Cost: 2+ model calls | Requires: Multiple reranker models
    pub cascade_reranking: bool,

    // === Self-Improvement ===
    /// Self-evaluate if more context is needed
    /// Cost: 1-2 LLM calls | Requires: None
    pub self_reflection: bool,

    /// Evaluate retrieval quality and retry if poor (CRAG)
    /// Cost: 1-2 LLM calls | Requires: None
    pub corrective_rag: bool,

    /// Dynamically choose retrieval strategy based on query
    /// Cost: 1 LLM call | Requires: None
    pub adaptive_strategy: bool,

    /// Augment retrieval with live web search
    /// Cost: 1+ API calls | Requires: Web search provider
    pub web_search_augmentation: bool,

    /// Search advanced memory (episodic/semantic/procedural)
    /// Cost: 0-1 LLM calls | Requires: Advanced memory system
    pub memory_augmented: bool,

    // === Advanced (Tier 5+) ===
    /// Iterative agent that searches until satisfied
    /// Cost: N LLM calls (unbounded) | Requires: None
    pub agentic_mode: bool,

    /// Build and query knowledge graph
    /// Cost: Entity extraction + graph ops | Requires: Graph database
    pub graph_rag: bool,

    /// Extract entities for graph enrichment during retrieval
    /// Cost: 1 LLM call | Requires: None
    pub entity_extraction: bool,

    /// Multi-layer knowledge graph (user/session/internet/inferred)
    /// Cost: Graph ops | Requires: Multi-layer graph setup
    pub multi_layer_graph: bool,

    /// Hierarchical corpus summarization (RAPTOR)
    /// Cost: Pre-processing | Requires: Pre-built summary tree
    pub raptor: bool,

    /// Multi-modal retrieval (images, tables)
    /// Cost: Vision model | Requires: Vision-capable model
    pub multimodal: bool,

    // === Context & Distribution (V62+) ===
    /// Semantic deduplication with LLM fusion — merges similar chunks
    /// into a single fused chunk preserving nuances from all originals.
    /// More expensive than basic `deduplication` but higher quality.
    /// Cost: 1 LLM call per similar group | Requires: Embeddings + LLM
    pub semantic_dedup_fusion: bool,

    /// Distributed RAG — search shared chunks across DHT network peers.
    /// Cost: Network latency | Requires: distributed-network feature + peers
    pub distributed_search: bool,

    /// Adaptive context budget allocation — score-based token distribution
    /// across RAG, memory, procedural, graph, and reference sources.
    /// Uses ContextBudgetAllocator instead of hardcoded injection order.
    /// Cost: None (allocation logic) | Requires: None
    pub context_budget_allocation: bool,

    /// FreshContext mode — discard conversation history to maximize
    /// token budget for knowledge context (RAG + graph + memory).
    /// Cost: None | Requires: RAG or graph or memory sources
    pub fresh_context: bool,

    /// Emotion-aware retrieval — detect user emotion and bias results
    /// toward empathetic or tone-appropriate content.
    /// Cost: 0-1 LLM calls | Requires: EmotionDetector
    pub emotion_aware: bool,

    // === Relevance Hardening (V66+) ===
    /// Lightweight topic matching — Jaccard keyword overlap penalizes
    /// keyword-relevant but topic-irrelevant chunks.
    /// Cost: None (pure Rust) | Requires: None
    pub topic_matching: bool,

    /// Autocut — detect natural gap in score distribution and discard
    /// everything below the elbow.
    /// Cost: None (pure math) | Requires: None
    pub autocut: bool,

    /// LLM-assisted topic classification — classifies ambiguous chunks
    /// as ON_TOPIC/PARTIAL/OFF_TOPIC. Only processes Jaccard "Partial" chunks.
    /// Cost: 1 LLM call per batch of ~10 chunks | Requires: LLM provider
    pub topic_matching_llm: bool,

    /// Self-Query filter extraction — LLM extracts section/date/keyword
    /// filters from the query before searching.
    /// Cost: 1 LLM call | Requires: LLM provider
    pub self_query_filter: bool,

    /// Sub-chunk granular scoring (ChunkRAG-style) — evaluates relevance
    /// at sentence level within each chunk, extracts only relevant sentences.
    /// Cost: 1 LLM call per batch of ~5 chunks | Requires: LLM provider
    pub chunk_granular_scoring: bool,

    // === Context Scoring (V74+) ===
    /// The context scoring mode this tier asks for. The caller hands it over
    /// with `ContextBudgetConfig::with_scoring_mode_of`; `None` leaves the one
    /// that was there.
    /// Cost: depends on mode (Static=0, Heuristic=0, LlmEnhanced=1 call)
    pub context_scoring_mode: Option<crate::context_budget::ScoringMode>,

    // === Anti-Hallucination (V81+) ===
    /// Calibrated abstention — refuse to answer when model confidence is
    /// below a configurable threshold. Prevents low-quality hallucinated responses.
    /// Cost: None (post-generation check) | Requires: None
    pub calibrated_abstention: bool,

    /// Mandatory attribution — require that all factual claims in the response
    /// are traced back to a retrieved source. Ungrounded claims are marked,
    /// annotated, or omitted according to the configured strategy.
    /// Cost: None (post-generation check) | Requires: None
    pub mandatory_attribution: bool,

    /// Auto-temperature — automatically lower generation temperature for
    /// queries detected as factual/objective, reducing hallucination risk.
    /// Cost: None (heuristic classification) | Requires: None
    pub auto_temperature: bool,

    // === Faithfulness & Grounding (V82+) ===
    /// Faithfulness scoring — evaluate whether response claims are supported
    /// by retrieved context using NLI (word overlap or LLM-based).
    /// Cost: 0-1 LLM calls | Requires: Context/RAG results
    pub faithfulness_scoring: bool,

    /// Grounded generation — anchor every response sentence to a source chunk.
    /// Unanchored sentences are marked, omitted, or warned per strategy.
    /// Cost: None (post-generation check) | Requires: Source chunks
    pub grounded_generation: bool,

    // === Verification Pipeline (V83+) ===
    /// Chain-of-Verification — extract claims from response, verify each
    /// against sources (RAG/web), then correct or annotate the response.
    /// Cost: 1-N LLM calls (capped by max_claims_to_verify) | Requires: Context
    pub chain_of_verification: bool,

    /// Fact-check with search — verify factual claims using web search or RAG
    /// as evidence sources. Integrates with fact_verification module.
    /// Cost: 1+ API/LLM calls | Requires: Search provider or RAG DB
    pub fact_check_search: bool,
}

impl RagFeatures {
    /// Create with all features disabled
    pub fn none() -> Self {
        Self::default()
    }

    /// Create with all features enabled
    pub fn all() -> Self {
        Self {
            fts_search: true,
            semantic_search: true,
            hybrid_search: true,
            discourse_chunking: true,
            synonym_expansion: true,
            query_expansion: true,
            multi_query: true,
            hyde: true,
            reranking: true,
            cross_encoder_rerank: true,
            fusion_rrf: true,
            contextual_compression: true,
            sentence_window: true,
            parent_document: true,
            deduplication: true,
            diversity_mmr: true,
            cascade_reranking: true,
            self_reflection: true,
            corrective_rag: true,
            adaptive_strategy: true,
            web_search_augmentation: true,
            memory_augmented: true,
            agentic_mode: true,
            graph_rag: true,
            entity_extraction: true,
            multi_layer_graph: true,
            raptor: true,
            multimodal: true,
            semantic_dedup_fusion: true,
            distributed_search: true,
            context_budget_allocation: true,
            fresh_context: true,
            emotion_aware: true,
            topic_matching: true,
            autocut: true,
            topic_matching_llm: true,
            self_query_filter: true,
            chunk_granular_scoring: true,
            context_scoring_mode: Some(crate::context_budget::ScoringMode::Heuristic),
            calibrated_abstention: true,
            mandatory_attribution: true,
            auto_temperature: true,
            faithfulness_scoring: true,
            grounded_generation: true,
            chain_of_verification: true,
            fact_check_search: true,
        }
    }

    /// Enable verification mode: anti-hallucination + faithfulness + quality gates.
    pub fn enable_verification_mode(&mut self) {
        self.calibrated_abstention = true;
        self.mandatory_attribution = true;
        self.auto_temperature = true;
        self.faithfulness_scoring = true;
        self.grounded_generation = true;
        self.chain_of_verification = true;
        self.fact_check_search = true;
    }

    /// Enable research mode: web search + attribution (academic providers are separate).
    pub fn enable_research_mode(&mut self) {
        self.mandatory_attribution = true;
        self.auto_temperature = true;
        self.reranking = true;
        self.cross_encoder_rerank = true;
    }

    /// Enable academic mode: research + verification combined.
    pub fn enable_academic_mode(&mut self) {
        self.enable_research_mode();
        self.enable_verification_mode();
    }

    /// Count enabled features
    pub fn enabled_count(&self) -> usize {
        let mut count = 0;
        if self.fts_search {
            count += 1;
        }
        if self.semantic_search {
            count += 1;
        }
        if self.hybrid_search {
            count += 1;
        }
        if self.discourse_chunking {
            count += 1;
        }
        if self.synonym_expansion {
            count += 1;
        }
        if self.query_expansion {
            count += 1;
        }
        if self.multi_query {
            count += 1;
        }
        if self.hyde {
            count += 1;
        }
        if self.reranking {
            count += 1;
        }
        if self.cross_encoder_rerank {
            count += 1;
        }
        if self.fusion_rrf {
            count += 1;
        }
        if self.contextual_compression {
            count += 1;
        }
        if self.sentence_window {
            count += 1;
        }
        if self.parent_document {
            count += 1;
        }
        if self.deduplication {
            count += 1;
        }
        if self.diversity_mmr {
            count += 1;
        }
        if self.cascade_reranking {
            count += 1;
        }
        if self.self_reflection {
            count += 1;
        }
        if self.corrective_rag {
            count += 1;
        }
        if self.adaptive_strategy {
            count += 1;
        }
        if self.web_search_augmentation {
            count += 1;
        }
        if self.memory_augmented {
            count += 1;
        }
        if self.agentic_mode {
            count += 1;
        }
        if self.graph_rag {
            count += 1;
        }
        if self.entity_extraction {
            count += 1;
        }
        if self.multi_layer_graph {
            count += 1;
        }
        if self.raptor {
            count += 1;
        }
        if self.multimodal {
            count += 1;
        }
        if self.semantic_dedup_fusion {
            count += 1;
        }
        if self.distributed_search {
            count += 1;
        }
        if self.context_budget_allocation {
            count += 1;
        }
        if self.fresh_context {
            count += 1;
        }
        if self.emotion_aware {
            count += 1;
        }
        if self.topic_matching {
            count += 1;
        }
        if self.autocut {
            count += 1;
        }
        if self.topic_matching_llm {
            count += 1;
        }
        if self.self_query_filter {
            count += 1;
        }
        if self.chunk_granular_scoring {
            count += 1;
        }
        if self.calibrated_abstention {
            count += 1;
        }
        if self.mandatory_attribution {
            count += 1;
        }
        if self.auto_temperature {
            count += 1;
        }
        if self.faithfulness_scoring {
            count += 1;
        }
        if self.grounded_generation {
            count += 1;
        }
        if self.chain_of_verification {
            count += 1;
        }
        if self.fact_check_search {
            count += 1;
        }
        count
    }

    /// Get list of enabled feature names
    pub fn enabled_features(&self) -> Vec<&'static str> {
        let mut features = Vec::new();
        if self.fts_search {
            features.push("fts_search");
        }
        if self.semantic_search {
            features.push("semantic_search");
        }
        if self.hybrid_search {
            features.push("hybrid_search");
        }
        if self.discourse_chunking {
            features.push("discourse_chunking");
        }
        if self.synonym_expansion {
            features.push("synonym_expansion");
        }
        if self.query_expansion {
            features.push("query_expansion");
        }
        if self.multi_query {
            features.push("multi_query");
        }
        if self.hyde {
            features.push("hyde");
        }
        if self.reranking {
            features.push("reranking");
        }
        if self.cross_encoder_rerank {
            features.push("cross_encoder_rerank");
        }
        if self.fusion_rrf {
            features.push("fusion_rrf");
        }
        if self.contextual_compression {
            features.push("contextual_compression");
        }
        if self.sentence_window {
            features.push("sentence_window");
        }
        if self.parent_document {
            features.push("parent_document");
        }
        if self.deduplication {
            features.push("deduplication");
        }
        if self.diversity_mmr {
            features.push("diversity_mmr");
        }
        if self.cascade_reranking {
            features.push("cascade_reranking");
        }
        if self.self_reflection {
            features.push("self_reflection");
        }
        if self.corrective_rag {
            features.push("corrective_rag");
        }
        if self.adaptive_strategy {
            features.push("adaptive_strategy");
        }
        if self.web_search_augmentation {
            features.push("web_search_augmentation");
        }
        if self.memory_augmented {
            features.push("memory_augmented");
        }
        if self.agentic_mode {
            features.push("agentic_mode");
        }
        if self.graph_rag {
            features.push("graph_rag");
        }
        if self.entity_extraction {
            features.push("entity_extraction");
        }
        if self.multi_layer_graph {
            features.push("multi_layer_graph");
        }
        if self.raptor {
            features.push("raptor");
        }
        if self.multimodal {
            features.push("multimodal");
        }
        if self.semantic_dedup_fusion {
            features.push("semantic_dedup_fusion");
        }
        if self.distributed_search {
            features.push("distributed_search");
        }
        if self.context_budget_allocation {
            features.push("context_budget_allocation");
        }
        if self.fresh_context {
            features.push("fresh_context");
        }
        if self.emotion_aware {
            features.push("emotion_aware");
        }
        if self.topic_matching {
            features.push("topic_matching");
        }
        if self.autocut {
            features.push("autocut");
        }
        if self.topic_matching_llm {
            features.push("topic_matching_llm");
        }
        if self.self_query_filter {
            features.push("self_query_filter");
        }
        if self.chunk_granular_scoring {
            features.push("chunk_granular_scoring");
        }
        if self.calibrated_abstention {
            features.push("calibrated_abstention");
        }
        if self.mandatory_attribution {
            features.push("mandatory_attribution");
        }
        if self.auto_temperature {
            features.push("auto_temperature");
        }
        if self.faithfulness_scoring {
            features.push("faithfulness_scoring");
        }
        if self.grounded_generation {
            features.push("grounded_generation");
        }
        if self.chain_of_verification {
            features.push("chain_of_verification");
        }
        if self.fact_check_search {
            features.push("fact_check_search");
        }
        features
    }
}

// ============================================================================
// RAG Tiers - Predefined feature sets for common use cases
// ============================================================================

/// Predefined RAG tiers with increasing sophistication and cost
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RagTier {
    /// No RAG - only uses conversation context
    Disabled,

    /// Fast: FTS5 keyword search only (0 extra LLM calls)
    /// Best for: Low latency, simple queries
    Fast,

    /// Semantic: FTS5 + embeddings + hybrid search (0 extra LLM calls)
    /// Best for: Better recall without latency cost
    /// Requires: Embedding model
    Semantic,

    /// Enhanced: + Query expansion + reranking + sentence window (1-2 LLM calls)
    /// Best for: Balanced quality/cost for most applications
    Enhanced,

    /// Thorough: + Multi-query + compression + self-reflection (3-5 LLM calls)
    /// Best for: High-stakes queries where accuracy matters
    Thorough,

    /// Agentic: Iterative agent that searches until satisfied (N LLM calls)
    /// Best for: Complex queries requiring multiple retrieval rounds
    /// Warning: Can use many LLM calls
    Agentic,

    /// Graph: + Knowledge graph traversal (N+ LLM calls)
    /// Best for: Queries requiring relationship understanding
    /// Requires: Graph database setup
    Graph,

    /// Full: All features enabled
    /// Best for: Maximum capability regardless of cost
    /// Warning: Highest latency and cost
    Full,

    /// Custom: User-defined feature selection
    /// Use RagTierConfig.features to specify exactly which features to enable
    Custom,
}

impl Default for RagTier {
    fn default() -> Self {
        RagTier::Fast
    }
}

impl RagTier {
    /// Get the display name for this tier
    pub fn display_name(&self) -> &'static str {
        match self {
            RagTier::Disabled => "Disabled",
            RagTier::Fast => "Fast",
            RagTier::Semantic => "Semantic",
            RagTier::Enhanced => "Enhanced",
            RagTier::Thorough => "Thorough",
            RagTier::Agentic => "Agentic",
            RagTier::Graph => "Graph",
            RagTier::Full => "Full",
            RagTier::Custom => "Custom",
        }
    }

    /// Get a description of this tier
    pub fn description(&self) -> &'static str {
        match self {
            RagTier::Disabled => "No retrieval, only conversation context",
            RagTier::Fast => "Keyword search only, minimal latency",
            RagTier::Semantic => "Keyword + semantic search, better recall",
            RagTier::Enhanced => "Adds query expansion and reranking",
            RagTier::Thorough => "Multi-query with self-reflection",
            RagTier::Agentic => "Iterative agent-based retrieval",
            RagTier::Graph => "Knowledge graph traversal",
            RagTier::Full => "All features enabled",
            RagTier::Custom => "User-defined feature selection",
        }
    }

    /// Convert tier to default feature flags
    pub fn to_features(&self) -> RagFeatures {
        match self {
            RagTier::Disabled => RagFeatures::none(),

            RagTier::Fast => RagFeatures {
                fts_search: true,
                ..Default::default()
            },

            RagTier::Semantic => RagFeatures {
                fts_search: true,
                semantic_search: true,
                hybrid_search: true,
                discourse_chunking: true,
                fusion_rrf: true,
                deduplication: true,
                topic_matching: true,
                autocut: true,
                ..Default::default()
            },

            RagTier::Enhanced => RagFeatures {
                fts_search: true,
                semantic_search: true,
                hybrid_search: true,
                discourse_chunking: true,
                synonym_expansion: true,
                query_expansion: true,
                reranking: true,
                fusion_rrf: true,
                sentence_window: true,
                deduplication: true,
                diversity_mmr: true,
                memory_augmented: true,
                context_budget_allocation: true,
                fresh_context: true,
                topic_matching: true,
                autocut: true,
                context_scoring_mode: Some(crate::context_budget::ScoringMode::Heuristic),
                mandatory_attribution: true,
                auto_temperature: true,
                ..Default::default()
            },

            RagTier::Thorough => RagFeatures {
                fts_search: true,
                semantic_search: true,
                hybrid_search: true,
                discourse_chunking: true,
                synonym_expansion: true,
                multi_query: true,
                reranking: true,
                fusion_rrf: true,
                contextual_compression: true,
                sentence_window: true,
                deduplication: true,
                diversity_mmr: true,
                cascade_reranking: true,
                self_reflection: true,
                corrective_rag: true,
                web_search_augmentation: true,
                memory_augmented: true,
                semantic_dedup_fusion: true,
                context_budget_allocation: true,
                fresh_context: true,
                emotion_aware: true,
                topic_matching: true,
                autocut: true,
                topic_matching_llm: true,
                self_query_filter: true,
                context_scoring_mode: Some(crate::context_budget::ScoringMode::Hybrid {
                    confidence_threshold: 0.6,
                }),
                calibrated_abstention: true,
                mandatory_attribution: true,
                auto_temperature: true,
                faithfulness_scoring: true,
                grounded_generation: true,
                ..Default::default()
            },

            RagTier::Agentic => RagFeatures {
                fts_search: true,
                semantic_search: true,
                hybrid_search: true,
                discourse_chunking: true,
                synonym_expansion: true,
                multi_query: true,
                reranking: true,
                fusion_rrf: true,
                contextual_compression: true,
                sentence_window: true,
                deduplication: true,
                diversity_mmr: true,
                cascade_reranking: true,
                self_reflection: true,
                corrective_rag: true,
                adaptive_strategy: true,
                web_search_augmentation: true,
                memory_augmented: true,
                agentic_mode: true,
                semantic_dedup_fusion: true,
                context_budget_allocation: true,
                fresh_context: true,
                emotion_aware: true,
                topic_matching: true,
                autocut: true,
                topic_matching_llm: true,
                self_query_filter: true,
                chunk_granular_scoring: true,
                context_scoring_mode: Some(crate::context_budget::ScoringMode::Hybrid {
                    confidence_threshold: 0.6,
                }),
                calibrated_abstention: true,
                mandatory_attribution: true,
                auto_temperature: true,
                faithfulness_scoring: true,
                grounded_generation: true,
                chain_of_verification: true,
                fact_check_search: true,
                ..Default::default()
            },

            RagTier::Graph => RagFeatures {
                fts_search: true,
                semantic_search: true,
                hybrid_search: true,
                discourse_chunking: true,
                synonym_expansion: true,
                multi_query: true,
                reranking: true,
                fusion_rrf: true,
                contextual_compression: true,
                sentence_window: true,
                parent_document: true,
                deduplication: true,
                diversity_mmr: true,
                cascade_reranking: true,
                self_reflection: true,
                corrective_rag: true,
                adaptive_strategy: true,
                web_search_augmentation: true,
                memory_augmented: true,
                agentic_mode: true,
                graph_rag: true,
                entity_extraction: true,
                multi_layer_graph: true,
                semantic_dedup_fusion: true,
                distributed_search: true,
                context_budget_allocation: true,
                fresh_context: true,
                emotion_aware: true,
                topic_matching: true,
                autocut: true,
                topic_matching_llm: true,
                self_query_filter: true,
                chunk_granular_scoring: true,
                context_scoring_mode: Some(crate::context_budget::ScoringMode::Hybrid {
                    confidence_threshold: 0.6,
                }),
                calibrated_abstention: true,
                mandatory_attribution: true,
                auto_temperature: true,
                faithfulness_scoring: true,
                grounded_generation: true,
                chain_of_verification: true,
                fact_check_search: true,
                ..Default::default()
            },

            RagTier::Full => RagFeatures::all(),

            RagTier::Custom => RagFeatures::none(), // User fills in
        }
    }

    /// Estimated range of extra LLM calls for this tier
    /// Returns (minimum, maximum) where None means unbounded
    pub fn estimated_extra_calls(&self) -> (usize, Option<usize>) {
        match self {
            RagTier::Disabled => (0, Some(0)),
            RagTier::Fast => (0, Some(0)),
            RagTier::Semantic => (0, Some(0)),
            RagTier::Enhanced => (1, Some(2)),
            RagTier::Thorough => (3, Some(5)),
            RagTier::Agentic => (2, None), // Unbounded
            RagTier::Graph => (3, None),   // Unbounded
            RagTier::Full => (5, None),    // Unbounded
            RagTier::Custom => (0, None),  // Depends on features
        }
    }

    /// Whether this tier requires an embedding model
    pub fn requires_embeddings(&self) -> bool {
        matches!(
            self,
            RagTier::Semantic
                | RagTier::Enhanced
                | RagTier::Thorough
                | RagTier::Agentic
                | RagTier::Graph
                | RagTier::Full
        )
    }

    /// All tiers in order of increasing sophistication
    pub fn all_tiers() -> &'static [RagTier] {
        &[
            RagTier::Disabled,
            RagTier::Fast,
            RagTier::Semantic,
            RagTier::Enhanced,
            RagTier::Thorough,
            RagTier::Agentic,
            RagTier::Graph,
            RagTier::Full,
            RagTier::Custom,
        ]
    }

    /// Standard tiers excluding Custom (useful for UI selectors)
    ///
    /// Returns tiers that have predefined feature sets, ordered by complexity.
    pub fn standard_tiers() -> &'static [RagTier] {
        &[
            RagTier::Disabled,
            RagTier::Fast,
            RagTier::Semantic,
            RagTier::Enhanced,
            RagTier::Thorough,
            RagTier::Agentic,
            RagTier::Graph,
            RagTier::Full,
        ]
    }

    /// Convert to snake_case string representation
    ///
    /// Useful for serialization, config files, API responses, and logging.
    /// ```
    /// use ai_assistant::RagTier;
    /// assert_eq!(RagTier::Enhanced.as_str(), "enhanced");
    /// assert_eq!(RagTier::Graph.as_str(), "graph");
    /// ```
    pub fn as_str(&self) -> &'static str {
        match self {
            RagTier::Disabled => "disabled",
            RagTier::Fast => "fast",
            RagTier::Semantic => "semantic",
            RagTier::Enhanced => "enhanced",
            RagTier::Thorough => "thorough",
            RagTier::Agentic => "agentic",
            RagTier::Graph => "graph",
            RagTier::Full => "full",
            RagTier::Custom => "custom",
        }
    }

    /// Parse from string (case-insensitive)
    ///
    /// Returns `None` if the string doesn't match any tier.
    /// ```
    /// use ai_assistant::RagTier;
    /// assert_eq!(RagTier::from_str("enhanced"), Some(RagTier::Enhanced));
    /// assert_eq!(RagTier::from_str("SEMANTIC"), Some(RagTier::Semantic));
    /// assert_eq!(RagTier::from_str("invalid"), None);
    /// ```
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "disabled" | "none" | "off" => Some(RagTier::Disabled),
            "fast" | "basic" | "keyword" => Some(RagTier::Fast),
            "semantic" | "vector" | "embedding" => Some(RagTier::Semantic),
            "enhanced" | "standard" => Some(RagTier::Enhanced),
            "thorough" | "deep" => Some(RagTier::Thorough),
            "agentic" | "agent" | "iterative" => Some(RagTier::Agentic),
            "graph" | "knowledge_graph" | "kg" => Some(RagTier::Graph),
            "full" | "max" | "maximum" | "all" => Some(RagTier::Full),
            "custom" => Some(RagTier::Custom),
            _ => None,
        }
    }

    /// Get the numeric complexity level (0-8)
    ///
    /// Higher values indicate more sophisticated (and costly) retrieval.
    /// ```
    /// use ai_assistant::RagTier;
    /// assert_eq!(RagTier::Disabled.complexity_level(), 0);
    /// assert_eq!(RagTier::Fast.complexity_level(), 1);
    /// assert_eq!(RagTier::Full.complexity_level(), 7);
    /// ```
    pub fn complexity_level(&self) -> u8 {
        match self {
            RagTier::Disabled => 0,
            RagTier::Fast => 1,
            RagTier::Semantic => 2,
            RagTier::Enhanced => 3,
            RagTier::Thorough => 4,
            RagTier::Agentic => 5,
            RagTier::Graph => 6,
            RagTier::Full => 7,
            RagTier::Custom => 8, // Custom is considered highest as it can include anything
        }
    }

    /// Check if RAG is enabled at all for this tier
    ///
    /// ```
    /// use ai_assistant::RagTier;
    /// assert!(!RagTier::Disabled.is_enabled());
    /// assert!(RagTier::Fast.is_enabled());
    /// ```
    pub fn is_enabled(&self) -> bool {
        !matches!(self, RagTier::Disabled)
    }

    /// Check if this tier uses LLM calls for retrieval enhancement
    ///
    /// Tiers from Enhanced and above use LLM calls for query expansion,
    /// reranking, self-reflection, etc.
    /// ```
    /// use ai_assistant::RagTier;
    /// assert!(!RagTier::Fast.uses_llm_for_retrieval());
    /// assert!(!RagTier::Semantic.uses_llm_for_retrieval());
    /// assert!(RagTier::Enhanced.uses_llm_for_retrieval());
    /// ```
    pub fn uses_llm_for_retrieval(&self) -> bool {
        matches!(
            self,
            RagTier::Enhanced
                | RagTier::Thorough
                | RagTier::Agentic
                | RagTier::Graph
                | RagTier::Full
        )
    }

    /// Check if this tier has unbounded LLM call potential
    ///
    /// Agentic, Graph, and Full tiers can make unlimited LLM calls
    /// as they iterate until satisfied.
    pub fn is_unbounded(&self) -> bool {
        matches!(self, RagTier::Agentic | RagTier::Graph | RagTier::Full)
    }

    /// Get the previous (simpler) tier, if any
    ///
    /// Returns None for Disabled and Custom tiers.
    /// ```
    /// use ai_assistant::RagTier;
    /// assert_eq!(RagTier::Enhanced.previous(), Some(RagTier::Semantic));
    /// assert_eq!(RagTier::Fast.previous(), Some(RagTier::Disabled));
    /// assert_eq!(RagTier::Disabled.previous(), None);
    /// ```
    pub fn previous(&self) -> Option<Self> {
        match self {
            RagTier::Disabled => None,
            RagTier::Fast => Some(RagTier::Disabled),
            RagTier::Semantic => Some(RagTier::Fast),
            RagTier::Enhanced => Some(RagTier::Semantic),
            RagTier::Thorough => Some(RagTier::Enhanced),
            RagTier::Agentic => Some(RagTier::Thorough),
            RagTier::Graph => Some(RagTier::Agentic),
            RagTier::Full => Some(RagTier::Graph),
            RagTier::Custom => None, // Custom has no ordering
        }
    }

    /// Get the next (more sophisticated) tier, if any
    ///
    /// Returns None for Full and Custom tiers.
    /// ```
    /// use ai_assistant::RagTier;
    /// assert_eq!(RagTier::Enhanced.next(), Some(RagTier::Thorough));
    /// assert_eq!(RagTier::Full.next(), None);
    /// ```
    pub fn next(&self) -> Option<Self> {
        match self {
            RagTier::Disabled => Some(RagTier::Fast),
            RagTier::Fast => Some(RagTier::Semantic),
            RagTier::Semantic => Some(RagTier::Enhanced),
            RagTier::Enhanced => Some(RagTier::Thorough),
            RagTier::Thorough => Some(RagTier::Agentic),
            RagTier::Agentic => Some(RagTier::Graph),
            RagTier::Graph => Some(RagTier::Full),
            RagTier::Full => None,
            RagTier::Custom => None, // Custom has no ordering
        }
    }

    /// Upgrade to the next tier if possible
    ///
    /// Returns the current tier if already at maximum or Custom.
    pub fn upgrade(&self) -> Self {
        self.next().unwrap_or(*self)
    }

    /// Downgrade to the previous tier if possible
    ///
    /// Returns the current tier if already at minimum or Custom.
    pub fn downgrade(&self) -> Self {
        self.previous().unwrap_or(*self)
    }

    /// Get emoji indicator for the tier (useful for UI)
    pub fn emoji(&self) -> &'static str {
        match self {
            RagTier::Disabled => "⭕",
            RagTier::Fast => "⚡",
            RagTier::Semantic => "🔍",
            RagTier::Enhanced => "✨",
            RagTier::Thorough => "🔬",
            RagTier::Agentic => "🤖",
            RagTier::Graph => "🕸️",
            RagTier::Full => "🌟",
            RagTier::Custom => "⚙️",
        }
    }

    /// Get a short label suitable for compact UI (e.g., buttons)
    pub fn short_label(&self) -> &'static str {
        match self {
            RagTier::Disabled => "Off",
            RagTier::Fast => "Fast",
            RagTier::Semantic => "Sem",
            RagTier::Enhanced => "Enh",
            RagTier::Thorough => "Thor",
            RagTier::Agentic => "Agent",
            RagTier::Graph => "Graph",
            RagTier::Full => "Full",
            RagTier::Custom => "Cust",
        }
    }

    /// Check if this tier is at least as sophisticated as another
    ///
    /// ```
    /// use ai_assistant::RagTier;
    /// assert!(RagTier::Enhanced.is_at_least(RagTier::Semantic));
    /// assert!(RagTier::Enhanced.is_at_least(RagTier::Enhanced));
    /// assert!(!RagTier::Fast.is_at_least(RagTier::Semantic));
    /// ```
    pub fn is_at_least(&self, other: RagTier) -> bool {
        // Custom is special - it's only >= itself
        if *self == RagTier::Custom || other == RagTier::Custom {
            return *self == other;
        }
        self.complexity_level() >= other.complexity_level()
    }

    /// Create a tier from complexity level
    ///
    /// Clamps to valid range (0-7 for standard tiers).
    pub fn from_level(level: u8) -> Self {
        match level {
            0 => RagTier::Disabled,
            1 => RagTier::Fast,
            2 => RagTier::Semantic,
            3 => RagTier::Enhanced,
            4 => RagTier::Thorough,
            5 => RagTier::Agentic,
            6 => RagTier::Graph,
            _ => RagTier::Full, // 7+
        }
    }

    /// Get recommended tier for a given latency budget (in milliseconds)
    ///
    /// Suggests the most sophisticated tier that should fit within the budget.
    /// This is a heuristic based on typical LLM response times.
    pub fn for_latency_budget(budget_ms: u64) -> Self {
        match budget_ms {
            0..=500 => RagTier::Fast,         // Sub-second: keyword only
            501..=1500 => RagTier::Semantic,  // 1-1.5s: add embeddings
            1501..=3000 => RagTier::Enhanced, // 1.5-3s: add 1-2 LLM calls
            3001..=6000 => RagTier::Thorough, // 3-6s: add more LLM calls
            _ => RagTier::Agentic,            // 6s+: allow agentic
        }
    }

    /// Get recommended tier for a given cost budget (in API call equivalents)
    ///
    /// Suggests the most sophisticated tier that fits within N extra LLM calls.
    pub fn for_call_budget(max_calls: usize) -> Self {
        match max_calls {
            0 => RagTier::Semantic,     // 0 extra calls: keyword + embeddings
            1..=2 => RagTier::Enhanced, // 1-2 calls: add expansion + rerank
            3..=5 => RagTier::Thorough, // 3-5 calls: full enhancement
            _ => RagTier::Agentic,      // 5+: allow iteration
        }
    }
}

// ============================================================================
// RAG Requirements - What each feature needs to function
// ============================================================================

/// Requirements that must be met for certain RAG features
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RagRequirement {
    /// Needs an embedding model (local or API)
    EmbeddingModel,

    /// Needs a cross-encoder model for accurate reranking
    CrossEncoderModel,

    /// Needs a graph database (e.g., Neo4j, petgraph)
    GraphDatabase,

    /// Needs pre-processed corpus with summary hierarchy
    PreprocessedCorpus,

    /// Needs a vision-capable model
    VisionModel,

    /// Needs synonym dictionary
    SynonymDictionary,

    /// Needs parent-child document relationships stored
    DocumentHierarchy,

    /// Needs sentence boundary storage
    SentenceBoundaries,

    /// Needs discourse boundary data from chunking
    DiscourseBoundaries,

    /// Needs a web search provider (DuckDuckGo, Brave, SearXNG, etc.)
    WebSearchProvider,

    /// Needs multiple reranker models for cascade pipeline
    MultipleRerankerModels,

    /// Needs advanced memory system (episodic/semantic/procedural)
    AdvancedMemorySystem,

    /// Needs multi-layer graph setup (user/session/internet/inferred)
    MultiLayerGraphSetup,
}

impl RagRequirement {
    /// Get display name
    pub fn display_name(&self) -> &'static str {
        match self {
            RagRequirement::EmbeddingModel => "Embedding Model",
            RagRequirement::CrossEncoderModel => "Cross-Encoder Model",
            RagRequirement::GraphDatabase => "Graph Database",
            RagRequirement::PreprocessedCorpus => "Pre-processed Corpus",
            RagRequirement::VisionModel => "Vision Model",
            RagRequirement::SynonymDictionary => "Synonym Dictionary",
            RagRequirement::DocumentHierarchy => "Document Hierarchy",
            RagRequirement::SentenceBoundaries => "Sentence Boundaries",
            RagRequirement::DiscourseBoundaries => "Discourse Boundaries",
            RagRequirement::WebSearchProvider => "Web Search Provider",
            RagRequirement::MultipleRerankerModels => "Multiple Reranker Models",
            RagRequirement::AdvancedMemorySystem => "Advanced Memory System",
            RagRequirement::MultiLayerGraphSetup => "Multi-Layer Graph Setup",
        }
    }

    /// Get description of what's needed
    pub fn description(&self) -> &'static str {
        match self {
            RagRequirement::EmbeddingModel => {
                "A model that converts text to vectors (e.g., text-embedding-ada-002, nomic-embed)"
            }
            RagRequirement::CrossEncoderModel => {
                "A model that scores query-document pairs (e.g., ms-marco-MiniLM)"
            }
            RagRequirement::GraphDatabase => "A graph database like Neo4j or in-memory petgraph",
            RagRequirement::PreprocessedCorpus => {
                "Run RAPTOR preprocessing to build summary hierarchy"
            }
            RagRequirement::VisionModel => "A vision-capable model like LLaVA or GPT-4V",
            RagRequirement::SynonymDictionary => "Built-in or custom synonym mappings",
            RagRequirement::DocumentHierarchy => "Store parent-child relationships during indexing",
            RagRequirement::SentenceBoundaries => "Store sentence offsets during chunking",
            RagRequirement::DiscourseBoundaries => {
                "Run discourse analysis during chunking to detect segment boundaries"
            }
            RagRequirement::WebSearchProvider => {
                "Configure a web search provider (DuckDuckGo, Brave, SearXNG)"
            }
            RagRequirement::MultipleRerankerModels => {
                "Multiple reranker models for cascade pipeline (coarse + fine)"
            }
            RagRequirement::AdvancedMemorySystem => {
                "Advanced memory system with episodic, semantic, and procedural stores"
            }
            RagRequirement::MultiLayerGraphSetup => {
                "Multi-layer graph with user, session, internet, and inferred layers"
            }
        }
    }
}

// ============================================================================
// RAG Configuration - Main configuration struct
// ============================================================================

/// Main RAG configuration combining tier selection with custom features
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RagTierConfig {
    /// Selected tier (use Custom for manual feature selection)
    pub tier: RagTier,

    /// Feature flags (when tier = Custom, or to override tier defaults)
    pub features: RagFeatures,

    /// Whether to use custom features (true) or tier defaults (false)
    pub use_custom_features: bool,

    // === Limits ===
    /// Maximum extra LLM calls allowed per query (hard cap)
    pub max_extra_llm_calls: usize,

    /// Maximum chunks to retrieve
    pub max_chunks: usize,

    /// Maximum tokens for knowledge context
    pub max_knowledge_tokens: usize,

    /// Use dynamic context sizing (fill up to model's limit)
    pub dynamic_context: bool,

    /// Minimum relevance score for chunks (0.0 to 1.0)
    pub min_relevance_score: f32,

    // === Model Config ===
    /// Embedding model name (if different from chat model)
    pub embedding_model: Option<String>,

    /// Cross-encoder model name (for cross_encoder_rerank): the pipeline asks a local
    /// `llama-server --rerank` for it. For another service, `RagPipeline::set_reranker`.
    pub rerank_model: Option<String>,

    // === Behavior ===
    /// Enable debug logging for RAG operations
    pub debug_enabled: bool,

    /// Path for debug log files (if enabled)
    pub debug_log_path: Option<String>,

    /// Whether each step is a line of the log, and not only the start and the end of a
    /// query. The files of `debug_log_path` always have them.
    pub log_retrieval_steps: bool,

    /// Whether each call to the model is one of the steps
    pub log_llm_calls: bool,

    // === Advanced ===
    /// For agentic mode: max iterations before giving up
    pub agentic_max_iterations: usize,

    /// For self-reflection: threshold to trigger re-retrieval
    pub self_reflection_threshold: f32,

    /// For CRAG: threshold for "retrieval is bad"
    pub crag_quality_threshold: f32,

    /// Weights for hybrid search fusion
    pub hybrid_weights: HybridWeights,
}

with_setters!(RagTierConfig {
    with_agentic_max_iterations -> agentic_max_iterations: usize,
    with_crag_quality_threshold -> crag_quality_threshold: f32,
    with_dynamic_context -> dynamic_context: bool,
    with_hybrid_weights -> hybrid_weights: HybridWeights,
    with_max_knowledge_tokens -> max_knowledge_tokens: usize,
    with_min_relevance_score -> min_relevance_score: f32,
    with_rerank_model -> rerank_model: Option<String>,
    with_self_reflection_threshold -> self_reflection_threshold: f32,
});

impl Default for RagTierConfig {
    fn default() -> Self {
        Self {
            tier: RagTier::Fast,
            features: RagFeatures::none(),
            use_custom_features: false,
            max_extra_llm_calls: 5,
            max_chunks: 10,
            max_knowledge_tokens: 4000,
            dynamic_context: true,
            min_relevance_score: 0.1,
            embedding_model: None,
            rerank_model: None,
            debug_enabled: false,
            debug_log_path: None,
            log_retrieval_steps: false,
            log_llm_calls: false,
            agentic_max_iterations: 5,
            self_reflection_threshold: 0.5,
            crag_quality_threshold: 0.3,
            hybrid_weights: HybridWeights::default(),
        }
    }
}

impl RagTierConfig {
    /// Create with a specific tier
    pub fn with_tier(tier: RagTier) -> Self {
        Self {
            tier,
            features: tier.to_features(),
            use_custom_features: false,
            ..Default::default()
        }
    }

    /// Create with custom features
    pub fn with_features(features: RagFeatures) -> Self {
        Self {
            tier: RagTier::Custom,
            features,
            use_custom_features: true,
            ..Default::default()
        }
    }

    /// Get the effective features (resolves tier vs custom)
    pub fn effective_features(&self) -> RagFeatures {
        if self.use_custom_features {
            self.features.clone()
        } else {
            self.tier.to_features()
        }
    }

    /// Estimate extra LLM calls needed for current config
    pub fn estimate_extra_calls(&self) -> (usize, Option<usize>) {
        let f = self.effective_features();
        let mut min = 0;
        let mut max = 0;
        let mut unbounded = false;

        if f.query_expansion {
            min += 1;
            max += 1;
        }
        if f.multi_query {
            min += 1;
            max += 1;
        }
        if f.hyde {
            min += 1;
            max += 1;
        }
        if f.reranking {
            min += 1;
            max += 1;
        }
        if f.contextual_compression {
            min += 1;
            max += 3; // Per-chunk
        }
        if f.self_reflection {
            min += 1;
            max += 2;
        }
        if f.corrective_rag {
            min += 1;
            max += 2;
        }
        if f.adaptive_strategy {
            min += 1;
            max += 1;
        }
        if f.agentic_mode {
            unbounded = true;
            min += 2;
        }
        if f.graph_rag {
            unbounded = true;
            min += 1;
        }
        if f.cascade_reranking {
            min += 2;
            max += 3; // 2-3 reranking passes
        }
        if f.web_search_augmentation {
            min += 1;
            max += 2; // Web search + synthesis
        }
        if f.entity_extraction {
            min += 1;
            max += 1;
        }
        if f.memory_augmented {
            max += 1; // 0-1 LLM calls
        }

        // Anti-hallucination features (V81-V83)
        if f.calibrated_abstention {
            min += 1;
            max += 1; // Confidence estimation
        }
        if f.mandatory_attribution {
            max += 1; // Attribution check
        }
        if f.auto_temperature {
            // No extra LLM calls — adjusts temperature pre-generation
        }
        if f.faithfulness_scoring {
            min += 1;
            max += 2; // NLI decomposition + scoring
        }
        if f.grounded_generation {
            max += 1; // Anchoring check
        }
        if f.chain_of_verification {
            min += 1;
            max += 3; // Verify + correct + re-check
        }
        if f.fact_check_search {
            min += 1;
            max += 2; // Search + verify
        }

        // Apply hard cap
        max = max.min(self.max_extra_llm_calls);

        if unbounded {
            (min.min(self.max_extra_llm_calls), None)
        } else {
            (min, Some(max))
        }
    }

    /// Check what requirements are needed for current config
    pub fn check_requirements(&self) -> Vec<RagRequirement> {
        let f = self.effective_features();
        let mut reqs = Vec::new();

        if f.semantic_search || f.hybrid_search || f.hyde {
            reqs.push(RagRequirement::EmbeddingModel);
        }
        if f.cross_encoder_rerank {
            reqs.push(RagRequirement::CrossEncoderModel);
        }
        if f.graph_rag {
            reqs.push(RagRequirement::GraphDatabase);
        }
        if f.raptor {
            reqs.push(RagRequirement::PreprocessedCorpus);
        }
        if f.multimodal {
            reqs.push(RagRequirement::VisionModel);
        }
        if f.synonym_expansion {
            reqs.push(RagRequirement::SynonymDictionary);
        }
        if f.parent_document {
            reqs.push(RagRequirement::DocumentHierarchy);
        }
        if f.sentence_window {
            reqs.push(RagRequirement::SentenceBoundaries);
        }
        if f.discourse_chunking {
            reqs.push(RagRequirement::DiscourseBoundaries);
        }
        if f.web_search_augmentation {
            reqs.push(RagRequirement::WebSearchProvider);
        }
        if f.cascade_reranking {
            reqs.push(RagRequirement::MultipleRerankerModels);
        }
        if f.memory_augmented {
            reqs.push(RagRequirement::AdvancedMemorySystem);
        }
        if f.multi_layer_graph {
            reqs.push(RagRequirement::MultiLayerGraphSetup);
        }

        // Deduplicate
        reqs.sort_by_key(|r| format!("{:?}", r));
        reqs.dedup();
        reqs
    }

    /// Check if a specific feature is enabled
    pub fn is_feature_enabled(&self, feature: &str) -> bool {
        let f = self.effective_features();
        match feature {
            "fts_search" => f.fts_search,
            "semantic_search" => f.semantic_search,
            "hybrid_search" => f.hybrid_search,
            "discourse_chunking" => f.discourse_chunking,
            "synonym_expansion" => f.synonym_expansion,
            "query_expansion" => f.query_expansion,
            "multi_query" => f.multi_query,
            "hyde" => f.hyde,
            "reranking" => f.reranking,
            "cross_encoder_rerank" => f.cross_encoder_rerank,
            "fusion_rrf" => f.fusion_rrf,
            "contextual_compression" => f.contextual_compression,
            "sentence_window" => f.sentence_window,
            "parent_document" => f.parent_document,
            "deduplication" => f.deduplication,
            "diversity_mmr" => f.diversity_mmr,
            "cascade_reranking" => f.cascade_reranking,
            "self_reflection" => f.self_reflection,
            "corrective_rag" => f.corrective_rag,
            "adaptive_strategy" => f.adaptive_strategy,
            "web_search_augmentation" => f.web_search_augmentation,
            "memory_augmented" => f.memory_augmented,
            "agentic_mode" => f.agentic_mode,
            "graph_rag" => f.graph_rag,
            "entity_extraction" => f.entity_extraction,
            "multi_layer_graph" => f.multi_layer_graph,
            "raptor" => f.raptor,
            "multimodal" => f.multimodal,
            "semantic_dedup_fusion" => f.semantic_dedup_fusion,
            "distributed_search" => f.distributed_search,
            "context_budget_allocation" => f.context_budget_allocation,
            "fresh_context" => f.fresh_context,
            "emotion_aware" => f.emotion_aware,
            "topic_matching" => f.topic_matching,
            "autocut" => f.autocut,
            "topic_matching_llm" => f.topic_matching_llm,
            "self_query_filter" => f.self_query_filter,
            "chunk_granular_scoring" => f.chunk_granular_scoring,
            "calibrated_abstention" => f.calibrated_abstention,
            "mandatory_attribution" => f.mandatory_attribution,
            "auto_temperature" => f.auto_temperature,
            "faithfulness_scoring" => f.faithfulness_scoring,
            "grounded_generation" => f.grounded_generation,
            "chain_of_verification" => f.chain_of_verification,
            "fact_check_search" => f.fact_check_search,
            _ => false,
        }
    }

    /// Enable debug logging with a specific path
    pub fn with_debug(mut self, path: impl Into<String>) -> Self {
        self.debug_enabled = true;
        self.debug_log_path = Some(path.into());
        self.log_retrieval_steps = true;
        self.log_llm_calls = true;
        self
    }

    /// Set max LLM calls
    pub fn with_max_calls(mut self, max: usize) -> Self {
        self.max_extra_llm_calls = max;
        self
    }

    /// Set max chunks
    pub fn with_max_chunks(mut self, max: usize) -> Self {
        self.max_chunks = max;
        self
    }

    /// Set embedding model
    pub fn with_embedding_model(mut self, model: impl Into<String>) -> Self {
        self.embedding_model = Some(model.into());
        self
    }

    /// Get a summary of the configuration
    pub fn summary(&self) -> String {
        let f = self.effective_features();
        let (min_calls, max_calls) = self.estimate_extra_calls();
        let max_str = max_calls.map(|m| m.to_string()).unwrap_or("∞".to_string());

        format!(
            "RAG Config: {} tier, {} features enabled, {}-{} LLM calls",
            self.tier.display_name(),
            f.enabled_count(),
            min_calls,
            max_str
        )
    }
}

// ============================================================================
// Hybrid Search Weights
// ============================================================================

/// Weights for combining different search methods in hybrid search
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HybridWeights {
    /// Weight for keyword/BM25/FTS score (0.0 to 1.0)
    pub keyword: f32,
    /// Weight for semantic/embedding score (0.0 to 1.0)
    pub semantic: f32,
    /// Weight for recency (0.0 to 1.0)
    pub recency: f32,
    /// Weight for source priority (0.0 to 1.0)
    pub priority: f32,
}

impl Default for HybridWeights {
    fn default() -> Self {
        Self {
            keyword: 0.4,
            semantic: 0.5,
            recency: 0.05,
            priority: 0.05,
        }
    }
}

impl HybridWeights {
    /// Create balanced weights
    pub fn balanced() -> Self {
        Self {
            keyword: 0.5,
            semantic: 0.5,
            recency: 0.0,
            priority: 0.0,
        }
    }

    /// Favor keyword matching
    pub fn keyword_heavy() -> Self {
        Self {
            keyword: 0.7,
            semantic: 0.3,
            recency: 0.0,
            priority: 0.0,
        }
    }

    /// Favor semantic matching
    pub fn semantic_heavy() -> Self {
        Self {
            keyword: 0.3,
            semantic: 0.7,
            recency: 0.0,
            priority: 0.0,
        }
    }

    /// Normalize weights to sum to 1.0
    pub fn normalize(&mut self) {
        let total = self.keyword + self.semantic + self.recency + self.priority;
        if total > 0.0 {
            self.keyword /= total;
            self.semantic /= total;
            self.recency /= total;
            self.priority /= total;
        }
    }
}

// ============================================================================
// RAG Statistics
// ============================================================================

/// Statistics about RAG operations
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RagStats {
    /// Total queries processed
    pub queries_processed: usize,
    /// Total LLM calls made by RAG
    pub llm_calls: usize,
    /// Total chunks retrieved
    pub chunks_retrieved: usize,
    /// Total chunks after filtering
    pub chunks_used: usize,
    /// Average relevance score
    pub avg_relevance: f32,
    /// Cache hits (if caching enabled)
    pub cache_hits: usize,
    /// Cache misses
    pub cache_misses: usize,
    /// Feature usage counts
    pub feature_usage: HashMap<String, usize>,
    /// Time spent in retrieval (ms)
    pub retrieval_time_ms: u64,
    /// Time spent in LLM calls (ms)
    pub llm_time_ms: u64,
}

impl RagStats {
    /// Record a query
    pub fn record_query(&mut self) {
        self.queries_processed += 1;
    }

    /// Record LLM calls
    pub fn record_llm_calls(&mut self, count: usize, time_ms: u64) {
        self.llm_calls += count;
        self.llm_time_ms += time_ms;
    }

    /// Record chunk retrieval
    pub fn record_retrieval(&mut self, retrieved: usize, used: usize, time_ms: u64) {
        self.chunks_retrieved += retrieved;
        self.chunks_used += used;
        self.retrieval_time_ms += time_ms;
    }

    /// Record feature usage
    pub fn record_feature(&mut self, feature: &str) {
        *self.feature_usage.entry(feature.to_string()).or_insert(0) += 1;
    }

    /// Calculate cache hit rate
    pub fn cache_hit_rate(&self) -> f32 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f32 / total as f32
        }
    }

    /// Get average LLM calls per query
    pub fn avg_llm_calls_per_query(&self) -> f32 {
        if self.queries_processed == 0 {
            0.0
        } else {
            self.llm_calls as f32 / self.queries_processed as f32
        }
    }

    /// Generate summary report
    pub fn summary(&self) -> String {
        format!(
            "RAG Stats: {} queries, {} LLM calls ({:.1}/query), {} chunks retrieved, {:.0}% cache hit rate",
            self.queries_processed,
            self.llm_calls,
            self.avg_llm_calls_per_query(),
            self.chunks_retrieved,
            self.cache_hit_rate() * 100.0
        )
    }
}

// ============================================================================
// Auto-Selection Helper
// ============================================================================

/// Hints about the current environment for auto-selecting tier
#[derive(Clone, Debug, Default)]
pub struct TierSelectionHints {
    /// Estimated model speed (tokens/second)
    pub model_speed: Option<f32>,
    /// Whether embeddings are available
    pub has_embeddings: bool,
    /// Whether graph database is available
    pub has_graph_db: bool,
    /// User preference for speed vs quality
    pub preference: UserPreference,
    /// Query complexity (simple keyword, question, complex reasoning)
    pub query_complexity: QueryComplexity,
    /// Whether a web search provider is available
    pub has_web_search: bool,
    /// Whether the advanced memory system is available
    pub has_memory_system: bool,
}

/// User preference for speed vs quality tradeoff
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum UserPreference {
    /// Prefer fast responses
    Speed,
    #[default]
    /// Balance speed and quality
    Balanced,
    /// Prefer high quality
    Quality,
    /// Maximum quality regardless of cost
    MaxQuality,
}

/// Estimated query complexity
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueryComplexity {
    /// Simple keyword lookup
    Simple,
    #[default]
    /// Standard question
    Standard,
    /// Complex multi-part question
    Complex,
    /// Requires reasoning or multi-step retrieval
    Reasoning,
}

/// The tier for a question that adaptive thinking looked at.
///
/// `strategy` says how complex the question is, and `hints` the rest: what there
/// is and what is preferred. `chosen` is the tier the user set, if they did, and
/// `rag_tier_priority` decides between the two. With `adjust_rag_tier` off, the
/// question does not count.
pub fn tier_for_thinking(
    config: &crate::adaptive_thinking::AdaptiveThinkingConfig,
    strategy: &crate::adaptive_thinking::ThinkingStrategy,
    hints: &TierSelectionHints,
    chosen: Option<RagTier>,
) -> RagTier {
    use crate::adaptive_thinking::RagTierPriority;
    if !config.adjust_rag_tier {
        return chosen.unwrap_or_else(|| auto_select_tier(hints));
    }
    let query_complexity = match strategy.rag_complexity_hint.as_str() {
        "simple" => QueryComplexity::Simple,
        "complex" => QueryComplexity::Complex,
        "reasoning" => QueryComplexity::Reasoning,
        _ => QueryComplexity::Standard,
    };
    let suggested = auto_select_tier(&TierSelectionHints {
        query_complexity,
        ..hints.clone()
    });
    // How much each one does. What a custom one does is not known: the user knows.
    let rank = |tier| match tier {
        RagTier::Disabled => 0,
        RagTier::Fast => 1,
        RagTier::Semantic => 2,
        RagTier::Enhanced => 3,
        RagTier::Thorough => 4,
        RagTier::Agentic => 5,
        RagTier::Graph => 6,
        RagTier::Full => 7,
        RagTier::Custom => 8,
    };
    match (config.rag_tier_priority, chosen) {
        (_, None) | (RagTierPriority::Adaptive, _) => suggested,
        (RagTierPriority::Explicit, Some(chosen)) => chosen,
        (RagTierPriority::Highest, Some(chosen)) if rank(chosen) >= rank(suggested) => chosen,
        (RagTierPriority::Highest, Some(_)) => suggested,
    }
}

/// Auto-select appropriate tier based on hints
pub fn auto_select_tier(hints: &TierSelectionHints) -> RagTier {
    // Start with preference-based baseline
    let baseline = match hints.preference {
        UserPreference::Speed => RagTier::Fast,
        UserPreference::Balanced => RagTier::Semantic,
        UserPreference::Quality => RagTier::Enhanced,
        UserPreference::MaxQuality => RagTier::Thorough,
    };

    // Adjust based on query complexity
    let adjusted = match hints.query_complexity {
        QueryComplexity::Simple => {
            // Keep as-is or downgrade
            baseline
        }
        QueryComplexity::Standard => baseline,
        QueryComplexity::Complex => {
            // Upgrade one tier if not already high
            match baseline {
                RagTier::Fast => RagTier::Semantic,
                RagTier::Semantic => RagTier::Enhanced,
                RagTier::Enhanced => RagTier::Thorough,
                other => other,
            }
        }
        QueryComplexity::Reasoning => {
            // Use at least Thorough
            match baseline {
                RagTier::Fast | RagTier::Semantic | RagTier::Enhanced => RagTier::Thorough,
                other => other,
            }
        }
    };

    // Check if embeddings are available for semantic tiers
    if !hints.has_embeddings
        && matches!(
            adjusted,
            RagTier::Semantic | RagTier::Enhanced | RagTier::Thorough
        )
    {
        return RagTier::Fast; // Fall back to keyword-only
    }

    // Check if graph is available for graph tier
    if !hints.has_graph_db && matches!(adjusted, RagTier::Graph) {
        return RagTier::Agentic; // Fall back to agentic without graph
    }

    adjusted
}

// ============================================================================
// Shareable Tier Definitions
// ============================================================================

/// A serializable, shareable RAG tier definition.
///
/// Unlike the `RagTier` enum (which is code), `RagTierDefinition` is data —
/// it can be saved to JSON/TOML, shared between users, imported/exported.
///
/// The builtin tiers (Fast, Enhanced, etc.) are loaded as defaults.
/// Users can create custom tiers and share them as files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagTierDefinition {
    /// Tier name (unique identifier within a store).
    pub name: String,
    /// Human-readable description.
    pub description: String,
    /// Author (for shared tiers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// Version string.
    #[serde(default = "default_version")]
    pub version: String,
    /// The feature flags for this tier.
    pub features: RagFeatures,
    /// Optional context budget strategy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overflow_strategy: Option<String>,
    /// Whether this is a builtin tier (not removable).
    #[serde(default)]
    pub builtin: bool,
}

fn default_version() -> String {
    "1.0".to_string()
}

impl RagTierDefinition {
    /// Create a definition from a builtin tier.
    pub fn from_builtin(tier: RagTier) -> Self {
        let config = RagTierConfig::with_tier(tier);
        Self {
            name: tier.display_name().to_string(),
            description: tier.description().to_string(),
            author: None,
            version: "1.0".to_string(),
            features: config.effective_features().clone(),
            overflow_strategy: None,
            builtin: true,
        }
    }

    /// Convert this definition into a usable RagTierConfig.
    pub fn to_config(&self) -> RagTierConfig {
        let mut config = RagTierConfig::with_tier(RagTier::Custom);
        config.features = self.features.clone();
        config.use_custom_features = true;
        config
    }
}

/// Store for RAG tier definitions with import/export support.
pub struct RagTierStore {
    tiers: HashMap<String, RagTierDefinition>,
}

impl RagTierStore {
    /// Create a new store pre-loaded with all builtin tiers.
    pub fn new() -> Self {
        let mut store = Self {
            tiers: HashMap::new(),
        };
        // Load builtins
        for tier in &[
            RagTier::Disabled,
            RagTier::Fast,
            RagTier::Semantic,
            RagTier::Enhanced,
            RagTier::Thorough,
            RagTier::Agentic,
            RagTier::Graph,
            RagTier::Full,
        ] {
            let def = RagTierDefinition::from_builtin(*tier);
            store.tiers.insert(def.name.clone(), def);
        }
        store
    }

    /// Register a custom tier definition.
    pub fn register(&mut self, def: RagTierDefinition) {
        self.tiers.insert(def.name.clone(), def);
    }

    /// Get a tier by name.
    pub fn get(&self, name: &str) -> Option<&RagTierDefinition> {
        self.tiers.get(name)
    }

    /// Remove a tier by name. Builtins cannot be removed.
    pub fn remove(&mut self, name: &str) -> Option<RagTierDefinition> {
        if self.tiers.get(name).map(|d| d.builtin).unwrap_or(false) {
            return None; // Cannot remove builtins
        }
        self.tiers.remove(name)
    }

    /// List all tiers (builtins first, then custom sorted by name).
    pub fn list(&self) -> Vec<&RagTierDefinition> {
        let mut builtins: Vec<&RagTierDefinition> =
            self.tiers.values().filter(|d| d.builtin).collect();
        let mut custom: Vec<&RagTierDefinition> =
            self.tiers.values().filter(|d| !d.builtin).collect();
        builtins.sort_by_key(|d| &d.name);
        custom.sort_by_key(|d| &d.name);
        builtins.extend(custom);
        builtins
    }

    /// Export custom (non-builtin) tiers as JSON.
    pub fn export_custom(&self) -> Result<String, String> {
        let custom: Vec<&RagTierDefinition> = self.tiers.values().filter(|d| !d.builtin).collect();
        serde_json::to_string_pretty(&custom).map_err(|e| format!("Serialize error: {}", e))
    }

    /// Import tier definitions from JSON. Skips builtins, adds/replaces custom.
    /// Returns the number of tiers imported.
    pub fn import(&mut self, json: &str) -> Result<usize, String> {
        let defs: Vec<RagTierDefinition> =
            serde_json::from_str(json).map_err(|e| format!("Deserialize error: {}", e))?;
        let mut count = 0;
        for mut def in defs {
            def.builtin = false; // Imported tiers are never builtin
            self.tiers.insert(def.name.clone(), def);
            count += 1;
        }
        Ok(count)
    }
}

impl Default for RagTierStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RagTierStore {
    /// Save custom tiers to a StorageContext.
    pub fn save(&self, ctx: &crate::storage_context::StorageContext) -> Result<(), String> {
        let custom: Vec<&RagTierDefinition> = self.tiers.values().filter(|d| !d.builtin).collect();
        ctx.save_json("rag_tiers_custom", &custom)
    }

    /// Load custom tiers from a StorageContext (adds to builtin tiers).
    pub fn load_custom(
        &mut self,
        ctx: &crate::storage_context::StorageContext,
    ) -> Result<usize, String> {
        if !ctx.exists("rag_tiers_custom") {
            return Ok(0);
        }
        let defs: Vec<RagTierDefinition> = ctx.load_json("rag_tiers_custom")?;
        let count = defs.len();
        for mut def in defs {
            def.builtin = false;
            self.tiers.insert(def.name.clone(), def);
        }
        Ok(count)
    }
}

// ============================================================================
// LLM Enhancement: RAG Tier Auto-Selection (V68)
// ============================================================================

/// Result of LLM-enhanced RAG tier suggestion.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LlmTierSuggestion {
    /// Suggested tier name.
    pub tier: String,
    /// Reason for the suggestion.
    pub reason: String,
}

/// Build a prompt for LLM-based RAG tier suggestion.
pub fn build_tier_suggestion_prompt(query: &str) -> String {
    format!(
        "Given this query, recommend the optimal RAG tier. \
         Return JSON: {{\"tier\":\"fast|semantic|enhanced|thorough\",\"reason\":\"...\"}}\n\n\
         Query: {}",
        crate::llm_enhance::prompt_wrap(query)
    )
}

/// Parse LLM response for tier suggestion.
pub fn parse_tier_suggestion_response(response: &str) -> Option<LlmTierSuggestion> {
    if let Some(json_str) = crate::llm_enhance::extract_json(response) {
        if let Ok(result) = serde_json::from_str::<LlmTierSuggestion>(json_str) {
            return Some(result);
        }
    }
    None
}

/// Map LLM tier string to RagTier enum.
fn tier_from_llm_str(s: &str) -> RagTier {
    match s.to_lowercase().as_str() {
        "disabled" | "none" => RagTier::Disabled,
        "fast" | "keyword" => RagTier::Fast,
        "semantic" | "vector" => RagTier::Semantic,
        "enhanced" | "balanced" => RagTier::Enhanced,
        "thorough" | "deep" => RagTier::Thorough,
        "agentic" | "agent" => RagTier::Agentic,
        "graph" | "knowledge_graph" => RagTier::Graph,
        "full" | "all" => RagTier::Full,
        _ => RagTier::Fast,
    }
}

/// Heuristic tier suggestion based on query characteristics.
fn suggest_tier_heuristic(query: &str) -> RagTier {
    let lower = query.to_lowercase();
    let word_count = query.split_whitespace().count();

    // Complex queries -> thorough
    if word_count > 30
        || lower.contains("compare")
        || lower.contains("analyze in detail")
        || lower.contains("comprehensive")
    {
        return RagTier::Thorough;
    }

    // Relationship queries -> enhanced
    if lower.contains("how does")
        || lower.contains("relationship")
        || lower.contains("explain")
        || lower.contains("why")
    {
        return RagTier::Enhanced;
    }

    // Semantic queries
    if word_count > 8 || lower.contains("similar to") || lower.contains("like") {
        return RagTier::Semantic;
    }

    // Simple keyword queries
    RagTier::Fast
}

/// Suggest optimal RAG tier with optional LLM enhancement.
///
/// When `llm_enhanced` is true, consults the LLM for a more nuanced
/// tier recommendation. Falls back to heuristic if LLM fails.
pub fn suggest_tier_with_llm(
    query: &str,
    llm_enhanced: bool,
    llm: Option<&dyn crate::llm_enhance::LlmEnhancer>,
) -> (RagTier, Option<LlmTierSuggestion>) {
    let heuristic = suggest_tier_heuristic(query);

    if !llm_enhanced {
        return (heuristic, None);
    }

    if let Some(enhancer) = llm {
        if enhancer.is_available() {
            let prompt = build_tier_suggestion_prompt(query);
            if let Ok(response) = enhancer.generate(&prompt, 200) {
                if let Some(suggestion) = parse_tier_suggestion_response(&response) {
                    let tier = tier_from_llm_str(&suggestion.tier);
                    return (tier, Some(suggestion));
                }
            }
        }
    }

    (heuristic, None)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tier_to_features() {
        let fast = RagTier::Fast.to_features();
        assert!(fast.fts_search);
        assert!(!fast.semantic_search);

        let semantic = RagTier::Semantic.to_features();
        assert!(semantic.fts_search);
        assert!(semantic.semantic_search);
        assert!(semantic.hybrid_search);

        let full = RagTier::Full.to_features();
        assert_eq!(full.enabled_count(), 45); // All features (38 base + 5 anti-hallucination + 2 verification)
    }

    #[test]
    fn test_config_with_tier() {
        let config = RagTierConfig::with_tier(RagTier::Enhanced);
        assert_eq!(config.tier, RagTier::Enhanced);
        assert!(!config.use_custom_features);

        let features = config.effective_features();
        assert!(features.reranking);
        assert!(features.query_expansion);
    }

    #[test]
    fn test_custom_features() {
        let mut features = RagFeatures::none();
        features.fts_search = true;
        features.reranking = true;

        let config = RagTierConfig::with_features(features);
        assert_eq!(config.tier, RagTier::Custom);
        assert!(config.use_custom_features);

        let effective = config.effective_features();
        assert!(effective.fts_search);
        assert!(effective.reranking);
        assert!(!effective.semantic_search);
    }

    #[test]
    fn test_estimate_calls() {
        let fast = RagTierConfig::with_tier(RagTier::Fast);
        assert_eq!(fast.estimate_extra_calls(), (0, Some(0)));

        let enhanced = RagTierConfig::with_tier(RagTier::Enhanced);
        let (min, max) = enhanced.estimate_extra_calls();
        assert!(min >= 1);
        assert!(max.is_some() && max.unwrap() >= min);

        let agentic = RagTierConfig::with_tier(RagTier::Agentic);
        let (_, max) = agentic.estimate_extra_calls();
        assert!(max.is_none()); // Unbounded
    }

    #[test]
    fn test_requirements() {
        let fast = RagTierConfig::with_tier(RagTier::Fast);
        let reqs = fast.check_requirements();
        assert!(reqs.is_empty()); // No special requirements

        let semantic = RagTierConfig::with_tier(RagTier::Semantic);
        let reqs = semantic.check_requirements();
        assert!(reqs.contains(&RagRequirement::EmbeddingModel));

        let graph = RagTierConfig::with_tier(RagTier::Graph);
        let reqs = graph.check_requirements();
        assert!(reqs.contains(&RagRequirement::GraphDatabase));
    }

    #[test]
    fn test_auto_select() {
        let speed_hints = TierSelectionHints {
            preference: UserPreference::Speed,
            has_embeddings: true,
            ..Default::default()
        };
        assert_eq!(auto_select_tier(&speed_hints), RagTier::Fast);

        let quality_hints = TierSelectionHints {
            preference: UserPreference::Quality,
            has_embeddings: true,
            ..Default::default()
        };
        assert_eq!(auto_select_tier(&quality_hints), RagTier::Enhanced);

        // No embeddings should fall back
        let no_embed_hints = TierSelectionHints {
            preference: UserPreference::Quality,
            has_embeddings: false,
            ..Default::default()
        };
        assert_eq!(auto_select_tier(&no_embed_hints), RagTier::Fast);
    }

    #[test]
    fn test_hybrid_weights() {
        let mut weights = HybridWeights::default();
        let _total_before = weights.keyword + weights.semantic + weights.recency + weights.priority;
        weights.normalize();
        let total_after = weights.keyword + weights.semantic + weights.recency + weights.priority;
        assert!((total_after - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_rag_stats() {
        let mut stats = RagStats::default();
        stats.record_query();
        stats.record_llm_calls(2, 500);
        stats.record_retrieval(10, 5, 100);
        stats.cache_hits = 3;
        stats.cache_misses = 7;

        assert_eq!(stats.queries_processed, 1);
        assert_eq!(stats.llm_calls, 2);
        assert!((stats.cache_hit_rate() - 0.3).abs() < 0.001);
        assert!((stats.avg_llm_calls_per_query() - 2.0).abs() < 0.001);
    }

    // ========================================================================
    // New tests: comprehensive public API coverage
    // ========================================================================

    #[test]
    fn test_all_tier_display_names() {
        for tier in RagTier::all_tiers() {
            let name = tier.display_name();
            assert!(
                !name.is_empty(),
                "display_name() must be non-empty for {:?}",
                tier
            );
        }
    }

    #[test]
    fn test_all_tier_descriptions() {
        for tier in RagTier::all_tiers() {
            let desc = tier.description();
            assert!(
                !desc.is_empty(),
                "description() must be non-empty for {:?}",
                tier
            );
        }
    }

    #[test]
    fn test_tier_to_features_disabled() {
        let features = RagTier::Disabled.to_features();
        assert_eq!(
            features.enabled_count(),
            0,
            "Disabled tier must have zero features enabled"
        );
    }

    #[test]
    fn test_tier_to_features_full() {
        let features = RagTier::Full.to_features();
        assert_eq!(
            features.enabled_count(),
            45,
            "Full tier must have all 45 features enabled (38 base + 5 anti-hallucination + 2 verification)"
        );
        assert!(features.fts_search);
        assert!(features.semantic_search);
        assert!(features.agentic_mode);
        assert!(features.graph_rag);
        assert!(features.raptor);
        assert!(features.multimodal);
        assert!(features.discourse_chunking);
        assert!(features.deduplication);
        assert!(features.diversity_mmr);
        assert!(features.cascade_reranking);
        assert!(features.web_search_augmentation);
        assert!(features.memory_augmented);
        assert!(features.entity_extraction);
        assert!(features.multi_layer_graph);
    }

    #[test]
    fn test_rag_features_none() {
        let features = RagFeatures::none();
        assert_eq!(
            features.enabled_count(),
            0,
            "none() must produce zero enabled features"
        );
        assert!(!features.fts_search);
        assert!(!features.semantic_search);
        assert!(!features.reranking);
    }

    #[test]
    fn test_rag_features_all() {
        let features = RagFeatures::all();
        assert_eq!(
            features.enabled_count(),
            45,
            "all() must produce exactly 45 features (38 base + 5 anti-hallucination + 2 verification)"
        );
    }

    #[test]
    fn test_rag_features_enabled_count() {
        let mut features = RagFeatures::none();
        assert_eq!(features.enabled_count(), 0);

        features.fts_search = true;
        features.reranking = true;
        features.graph_rag = true;
        assert_eq!(
            features.enabled_count(),
            3,
            "Exactly 3 features were enabled"
        );
    }

    #[test]
    fn test_config_effective_features_custom() {
        let mut custom_features = RagFeatures::none();
        custom_features.fts_search = true;
        custom_features.semantic_search = true;
        custom_features.contextual_compression = true;

        let config = RagTierConfig::with_features(custom_features.clone());
        assert!(config.use_custom_features);
        assert_eq!(config.tier, RagTier::Custom);

        let effective = config.effective_features();
        assert!(effective.fts_search);
        assert!(effective.semantic_search);
        assert!(effective.contextual_compression);
        assert!(!effective.reranking, "reranking was not enabled in custom");
        assert_eq!(effective.enabled_count(), 3);
    }

    #[test]
    fn test_config_estimate_calls_varies_by_tier() {
        let disabled = RagTierConfig::with_tier(RagTier::Disabled);
        let fast = RagTierConfig::with_tier(RagTier::Fast);
        let enhanced = RagTierConfig::with_tier(RagTier::Enhanced);
        let thorough = RagTierConfig::with_tier(RagTier::Thorough);

        let (d_min, d_max) = disabled.estimate_extra_calls();
        let (f_min, f_max) = fast.estimate_extra_calls();
        let (e_min, e_max) = enhanced.estimate_extra_calls();
        let (t_min, _t_max) = thorough.estimate_extra_calls();

        // Disabled and Fast should have zero calls
        assert_eq!(d_min, 0);
        assert_eq!(d_max, Some(0));
        assert_eq!(f_min, 0);
        assert_eq!(f_max, Some(0));

        // Enhanced should have more than Fast
        assert!(e_min > f_min, "Enhanced min calls should exceed Fast");
        assert!(e_max.unwrap() > 0);

        // Thorough should have more than Enhanced
        assert!(t_min > e_min, "Thorough min calls should exceed Enhanced");
    }

    #[test]
    fn test_config_check_requirements_basic() {
        let fast_config = RagTierConfig::with_tier(RagTier::Fast);
        let reqs = fast_config.check_requirements();
        // Fast tier only uses FTS, no special requirements other than SQLite
        assert!(
            !reqs.contains(&RagRequirement::EmbeddingModel),
            "Fast tier should not require embedding model"
        );
        assert!(
            !reqs.contains(&RagRequirement::GraphDatabase),
            "Fast tier should not require graph database"
        );
    }

    #[test]
    fn test_config_check_requirements_graph() {
        let graph_config = RagTierConfig::with_tier(RagTier::Graph);
        let reqs = graph_config.check_requirements();
        assert!(
            reqs.contains(&RagRequirement::GraphDatabase),
            "Graph tier must require GraphDatabase"
        );
        assert!(
            reqs.contains(&RagRequirement::EmbeddingModel),
            "Graph tier must require EmbeddingModel (has semantic_search)"
        );
    }

    #[test]
    fn test_hybrid_weights_balanced() {
        let w = HybridWeights::balanced();
        let sum = w.keyword + w.semantic + w.recency + w.priority;
        assert!(
            (sum - 1.0).abs() < 0.001,
            "balanced() weights must sum to ~1.0, got {}",
            sum
        );
        assert!(
            (w.keyword - w.semantic).abs() < 0.001,
            "balanced() should have equal keyword and semantic"
        );
    }

    #[test]
    fn test_hybrid_weights_keyword_heavy() {
        let w = HybridWeights::keyword_heavy();
        assert!(
            w.keyword > w.semantic,
            "keyword_heavy: keyword ({}) must dominate semantic ({})",
            w.keyword,
            w.semantic
        );
        let sum = w.keyword + w.semantic + w.recency + w.priority;
        assert!(
            (sum - 1.0).abs() < 0.001,
            "keyword_heavy() weights must sum to ~1.0, got {}",
            sum
        );
    }

    #[test]
    fn test_hybrid_weights_semantic_heavy() {
        let w = HybridWeights::semantic_heavy();
        assert!(
            w.semantic > w.keyword,
            "semantic_heavy: semantic ({}) must dominate keyword ({})",
            w.semantic,
            w.keyword
        );
        let sum = w.keyword + w.semantic + w.recency + w.priority;
        assert!(
            (sum - 1.0).abs() < 0.001,
            "semantic_heavy() weights must sum to ~1.0, got {}",
            sum
        );
    }

    #[test]
    fn test_hybrid_weights_normalize() {
        let mut w = HybridWeights {
            keyword: 3.0,
            semantic: 5.0,
            recency: 1.0,
            priority: 1.0,
        };
        w.normalize();
        let sum = w.keyword + w.semantic + w.recency + w.priority;
        assert!(
            (sum - 1.0).abs() < 0.001,
            "After normalize(), sum must be ~1.0, got {}",
            sum
        );
        // Semantic should still be the largest
        assert!(w.semantic > w.keyword);
        assert!(w.keyword > w.recency);
    }

    #[test]
    fn test_rag_stats_summary() {
        let mut stats = RagStats::default();
        stats.record_query();
        stats.record_llm_calls(3, 1000);
        stats.record_retrieval(15, 8, 200);

        let summary = stats.summary();
        assert!(
            !summary.is_empty(),
            "summary() must return a non-empty string"
        );
        assert!(
            summary.contains("1 queries"),
            "summary should mention query count"
        );
        assert!(
            summary.contains("3 LLM calls"),
            "summary should mention LLM call count"
        );
    }

    #[test]
    fn test_rag_stats_feature_usage() {
        let mut stats = RagStats::default();
        stats.record_feature("reranking");
        stats.record_feature("reranking");
        stats.record_feature("query_expansion");

        assert_eq!(
            stats.feature_usage.get("reranking"),
            Some(&2),
            "reranking should have been recorded twice"
        );
        assert_eq!(
            stats.feature_usage.get("query_expansion"),
            Some(&1),
            "query_expansion should have been recorded once"
        );
        assert_eq!(
            stats.feature_usage.get("hyde"),
            None,
            "hyde was never recorded"
        );
    }

    #[test]
    fn test_requirement_display_names() {
        let all_requirements = [
            RagRequirement::EmbeddingModel,
            RagRequirement::CrossEncoderModel,
            RagRequirement::GraphDatabase,
            RagRequirement::PreprocessedCorpus,
            RagRequirement::VisionModel,
            RagRequirement::SynonymDictionary,
            RagRequirement::DocumentHierarchy,
            RagRequirement::SentenceBoundaries,
        ];

        for req in &all_requirements {
            let name = req.display_name();
            assert!(
                !name.is_empty(),
                "display_name() must be non-empty for {:?}",
                req
            );
            let desc = req.description();
            assert!(
                !desc.is_empty(),
                "description() must be non-empty for {:?}",
                req
            );
        }
    }

    #[test]
    fn test_auto_select_speed_preference() {
        let hints = TierSelectionHints {
            preference: UserPreference::Speed,
            has_embeddings: true,
            ..Default::default()
        };
        let tier = auto_select_tier(&hints);
        assert_eq!(
            tier,
            RagTier::Fast,
            "Speed preference should select Fast tier"
        );
    }

    #[test]
    fn test_auto_select_quality_preference() {
        // MaxQuality with embeddings available should select Thorough
        let hints = TierSelectionHints {
            preference: UserPreference::MaxQuality,
            has_embeddings: true,
            ..Default::default()
        };
        let tier = auto_select_tier(&hints);
        assert_eq!(
            tier,
            RagTier::Thorough,
            "MaxQuality preference with embeddings should select Thorough tier"
        );
    }

    // ========================================================================
    // New tests: v28 expanded RAG features (20 → 28)
    // ========================================================================

    #[test]
    fn test_new_features_in_semantic_tier() {
        let f = RagTier::Semantic.to_features();
        assert!(f.deduplication, "Semantic tier should enable deduplication");
        assert!(
            f.discourse_chunking,
            "Semantic tier should enable discourse_chunking"
        );
        // Should NOT have higher-tier features
        assert!(!f.diversity_mmr);
        assert!(!f.memory_augmented);
        assert!(!f.web_search_augmentation);
    }

    #[test]
    fn test_new_features_in_enhanced_tier() {
        let f = RagTier::Enhanced.to_features();
        // Inherited from Semantic
        assert!(f.deduplication);
        assert!(f.discourse_chunking);
        // New at Enhanced
        assert!(f.diversity_mmr, "Enhanced tier should enable diversity_mmr");
        assert!(
            f.memory_augmented,
            "Enhanced tier should enable memory_augmented"
        );
        // Should NOT have higher-tier features
        assert!(!f.web_search_augmentation);
        assert!(!f.cascade_reranking);
    }

    #[test]
    fn test_new_features_in_thorough_tier() {
        let f = RagTier::Thorough.to_features();
        // Inherited
        assert!(f.deduplication);
        assert!(f.discourse_chunking);
        assert!(f.diversity_mmr);
        assert!(f.memory_augmented);
        // New at Thorough
        assert!(
            f.web_search_augmentation,
            "Thorough tier should enable web_search_augmentation"
        );
        assert!(
            f.cascade_reranking,
            "Thorough tier should enable cascade_reranking"
        );
        // Should NOT have graph-tier features
        assert!(!f.entity_extraction);
        assert!(!f.multi_layer_graph);
    }

    #[test]
    fn test_new_features_in_graph_tier() {
        let f = RagTier::Graph.to_features();
        // All lower-tier new features
        assert!(f.deduplication);
        assert!(f.discourse_chunking);
        assert!(f.diversity_mmr);
        assert!(f.memory_augmented);
        assert!(f.web_search_augmentation);
        assert!(f.cascade_reranking);
        // New at Graph
        assert!(
            f.entity_extraction,
            "Graph tier should enable entity_extraction"
        );
        assert!(
            f.multi_layer_graph,
            "Graph tier should enable multi_layer_graph"
        );
    }

    #[test]
    fn test_new_features_not_in_fast() {
        let f = RagTier::Fast.to_features();
        assert!(!f.discourse_chunking);
        assert!(!f.deduplication);
        assert!(!f.diversity_mmr);
        assert!(!f.cascade_reranking);
        assert!(!f.web_search_augmentation);
        assert!(!f.memory_augmented);
        assert!(!f.entity_extraction);
        assert!(!f.multi_layer_graph);
    }

    #[test]
    fn test_requirement_web_search() {
        let mut features = RagFeatures::none();
        features.web_search_augmentation = true;
        let config = RagTierConfig::with_features(features);
        let reqs = config.check_requirements();
        assert!(
            reqs.contains(&RagRequirement::WebSearchProvider),
            "web_search_augmentation should require WebSearchProvider"
        );
    }

    #[test]
    fn test_requirement_cascade_reranking() {
        let mut features = RagFeatures::none();
        features.cascade_reranking = true;
        let config = RagTierConfig::with_features(features);
        let reqs = config.check_requirements();
        assert!(
            reqs.contains(&RagRequirement::MultipleRerankerModels),
            "cascade_reranking should require MultipleRerankerModels"
        );
    }

    #[test]
    fn test_requirement_memory_augmented() {
        let mut features = RagFeatures::none();
        features.memory_augmented = true;
        let config = RagTierConfig::with_features(features);
        let reqs = config.check_requirements();
        assert!(
            reqs.contains(&RagRequirement::AdvancedMemorySystem),
            "memory_augmented should require AdvancedMemorySystem"
        );
    }

    #[test]
    fn test_requirement_discourse() {
        let mut features = RagFeatures::none();
        features.discourse_chunking = true;
        let config = RagTierConfig::with_features(features);
        let reqs = config.check_requirements();
        assert!(
            reqs.contains(&RagRequirement::DiscourseBoundaries),
            "discourse_chunking should require DiscourseBoundaries"
        );
    }

    #[test]
    fn test_requirement_multi_layer_graph() {
        let mut features = RagFeatures::none();
        features.multi_layer_graph = true;
        let config = RagTierConfig::with_features(features);
        let reqs = config.check_requirements();
        assert!(
            reqs.contains(&RagRequirement::MultiLayerGraphSetup),
            "multi_layer_graph should require MultiLayerGraphSetup"
        );
    }

    #[test]
    fn test_estimate_calls_with_new_features() {
        // Cascade reranking adds 2-3 calls, web search adds 1-2
        let mut features = RagFeatures::none();
        features.cascade_reranking = true;
        features.web_search_augmentation = true;
        let config = RagTierConfig::with_features(features);
        let (min, max) = config.estimate_extra_calls();
        assert!(
            min >= 3,
            "cascade(2)+web(1) should give min >= 3, got {}",
            min
        );
        assert!(max.is_some());
        assert!(
            max.unwrap() >= 5,
            "cascade(3)+web(2) should give max >= 5, got {}",
            max.unwrap()
        );
    }

    #[test]
    fn test_is_feature_enabled_new_fields() {
        let config = RagTierConfig::with_tier(RagTier::Full);
        assert!(config.is_feature_enabled("discourse_chunking"));
        assert!(config.is_feature_enabled("deduplication"));
        assert!(config.is_feature_enabled("diversity_mmr"));
        assert!(config.is_feature_enabled("cascade_reranking"));
        assert!(config.is_feature_enabled("web_search_augmentation"));
        assert!(config.is_feature_enabled("memory_augmented"));
        assert!(config.is_feature_enabled("entity_extraction"));
        assert!(config.is_feature_enabled("multi_layer_graph"));

        let fast_config = RagTierConfig::with_tier(RagTier::Fast);
        assert!(!fast_config.is_feature_enabled("discourse_chunking"));
        assert!(!fast_config.is_feature_enabled("deduplication"));
    }

    // ── RagTierDefinition tests ──

    #[test]
    fn test_tier_definition_from_builtin() {
        let def = RagTierDefinition::from_builtin(RagTier::Enhanced);
        assert_eq!(def.name, "Enhanced");
        assert!(def.features.query_expansion);
        assert!(def.features.reranking);
        assert!(!def.features.agentic_mode);
    }

    #[test]
    fn test_tier_definition_serialization_roundtrip() {
        let def = RagTierDefinition::from_builtin(RagTier::Thorough);
        let json = serde_json::to_string_pretty(&def).unwrap();
        let restored: RagTierDefinition = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.name, def.name);
        assert_eq!(restored.features, def.features);
    }

    #[test]
    fn test_tier_definition_to_config() {
        let def = RagTierDefinition::from_builtin(RagTier::Graph);
        let config = def.to_config();
        assert_eq!(config.tier, RagTier::Custom);
        assert!(config.use_custom_features);
        assert!(config.features.graph_rag);
    }

    #[test]
    fn test_tier_store_crud() {
        let mut store = RagTierStore::new();
        // Builtins should be loaded
        assert!(store.get("Fast").is_some());
        assert!(store.get("Enhanced").is_some());

        // Add custom
        let mut custom = RagTierDefinition::from_builtin(RagTier::Enhanced);
        custom.name = "Budget-Friendly".to_string();
        custom.description = "Low cost high quality".to_string();
        custom.author = Some("Lander".to_string());
        custom.features.reranking = false; // save cost
        custom.builtin = false; // user-created, removable
        store.register(custom);

        assert!(store.get("Budget-Friendly").is_some());
        assert!(store.list().len() > 8); // builtins + custom

        // Remove custom
        assert!(store.remove("Budget-Friendly").is_some());
        assert!(store.get("Budget-Friendly").is_none());
    }

    #[test]
    fn test_tier_store_export_import() {
        let mut store = RagTierStore::new();
        let mut custom = RagTierDefinition::from_builtin(RagTier::Fast);
        custom.name = "MyTier".to_string();
        custom.author = Some("TestUser".to_string());
        custom.builtin = false;
        store.register(custom);

        let json = store.export_custom().unwrap();
        assert!(json.contains("MyTier"));

        let mut store2 = RagTierStore::new();
        let imported = store2.import(&json).unwrap();
        assert_eq!(imported, 1);
        assert!(store2.get("MyTier").is_some());
    }

    // ── V68: LLM Enhancement tests for RAG Tier Suggestion ──────────

    #[test]
    fn test_suggest_tier_with_llm_mock() {
        let mock = crate::llm_enhance::MockLlm::new(
            r#"{"tier":"thorough","reason":"Complex multi-faceted query"}"#,
        );
        let (tier, suggestion) =
            suggest_tier_with_llm("Compare and contrast X and Y in detail", true, Some(&mock));
        assert_eq!(tier, RagTier::Thorough);
        assert!(suggestion.is_some());
        assert_eq!(suggestion.unwrap().tier, "thorough");
    }

    #[test]
    fn test_suggest_tier_with_llm_fallback() {
        let failing = crate::llm_enhance::FailingMockLlm;
        let (tier, suggestion) = suggest_tier_with_llm("What is Rust?", true, Some(&failing));
        // Should fall back to heuristic
        assert!(suggestion.is_none());
        // Heuristic should return something reasonable
        let _ = tier;
    }

    #[test]
    fn test_suggest_tier_with_llm_disabled() {
        let mock = crate::llm_enhance::MockLlm::new(r#"{"tier":"full","reason":"Use everything"}"#);
        let (tier, suggestion) = suggest_tier_with_llm("hello", false, Some(&mock));
        // Should use heuristic, not LLM
        assert!(suggestion.is_none());
        assert_ne!(tier, RagTier::Full); // Heuristic would not suggest Full for "hello"
    }

    // == Anti-Hallucination fields (V81) ==

    #[test]
    fn test_anti_hallucination_fields_disabled_by_default() {
        let features = RagFeatures::none();
        assert!(!features.calibrated_abstention);
        assert!(!features.mandatory_attribution);
        assert!(!features.auto_temperature);
    }

    #[test]
    fn test_anti_hallucination_fields_all_enabled() {
        let features = RagFeatures::all();
        assert!(features.calibrated_abstention);
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
    }

    #[test]
    fn test_enhanced_tier_has_attribution_and_auto_temp() {
        let features = RagTier::Enhanced.to_features();
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
        assert!(
            !features.calibrated_abstention,
            "Enhanced should NOT have calibrated_abstention"
        );
    }

    #[test]
    fn test_thorough_tier_has_all_anti_hallucination() {
        let features = RagTier::Thorough.to_features();
        assert!(features.calibrated_abstention);
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
    }

    #[test]
    fn test_agentic_tier_has_all_anti_hallucination() {
        let features = RagTier::Agentic.to_features();
        assert!(features.calibrated_abstention);
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
    }

    #[test]
    fn test_graph_tier_has_all_anti_hallucination() {
        let features = RagTier::Graph.to_features();
        assert!(features.calibrated_abstention);
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
    }

    #[test]
    fn test_fast_tier_no_anti_hallucination() {
        let features = RagTier::Fast.to_features();
        assert!(!features.calibrated_abstention);
        assert!(!features.mandatory_attribution);
        assert!(!features.auto_temperature);
    }

    #[test]
    fn test_anti_hallucination_in_enabled_features() {
        let mut features = RagFeatures::none();
        features.calibrated_abstention = true;
        features.mandatory_attribution = true;
        features.auto_temperature = true;
        let names = features.enabled_features();
        assert!(names.contains(&"calibrated_abstention"));
        assert!(names.contains(&"mandatory_attribution"));
        assert!(names.contains(&"auto_temperature"));
        assert_eq!(features.enabled_count(), 3);
    }

    #[test]
    fn test_anti_hallucination_fields_in_count() {
        let mut features = RagFeatures::none();
        assert_eq!(features.enabled_count(), 0);
        features.calibrated_abstention = true;
        assert_eq!(features.enabled_count(), 1);
        features.mandatory_attribution = true;
        assert_eq!(features.enabled_count(), 2);
        features.auto_temperature = true;
        assert_eq!(features.enabled_count(), 3);
    }

    // == Faithfulness & Grounding fields (V82) ==

    #[test]
    fn test_faithfulness_fields_disabled_by_default() {
        let features = RagFeatures::none();
        assert!(!features.faithfulness_scoring);
        assert!(!features.grounded_generation);
    }

    #[test]
    fn test_faithfulness_fields_in_all() {
        let features = RagFeatures::all();
        assert!(features.faithfulness_scoring);
        assert!(features.grounded_generation);
    }

    #[test]
    fn test_thorough_tier_has_faithfulness() {
        let features = RagTier::Thorough.to_features();
        assert!(features.faithfulness_scoring);
        assert!(features.grounded_generation);
    }

    #[test]
    fn test_enhanced_tier_no_faithfulness() {
        let features = RagTier::Enhanced.to_features();
        assert!(!features.faithfulness_scoring);
        assert!(!features.grounded_generation);
    }

    #[test]
    fn test_faithfulness_in_enabled_features() {
        let mut features = RagFeatures::none();
        features.faithfulness_scoring = true;
        features.grounded_generation = true;
        let names = features.enabled_features();
        assert!(names.contains(&"faithfulness_scoring"));
        assert!(names.contains(&"grounded_generation"));
        assert_eq!(features.enabled_count(), 2);
    }

    // == Verification Pipeline fields (V83) ==

    #[test]
    fn test_verification_fields_disabled_by_default() {
        let features = RagFeatures::none();
        assert!(!features.chain_of_verification);
        assert!(!features.fact_check_search);
    }

    #[test]
    fn test_verification_fields_in_all() {
        let features = RagFeatures::all();
        assert!(features.chain_of_verification);
        assert!(features.fact_check_search);
    }

    #[test]
    fn test_agentic_tier_has_verification() {
        let features = RagTier::Agentic.to_features();
        assert!(features.chain_of_verification);
        assert!(features.fact_check_search);
    }

    #[test]
    fn test_graph_tier_has_verification() {
        let features = RagTier::Graph.to_features();
        assert!(features.chain_of_verification);
        assert!(features.fact_check_search);
    }

    #[test]
    fn test_thorough_tier_no_verification() {
        let features = RagTier::Thorough.to_features();
        assert!(!features.chain_of_verification);
        assert!(!features.fact_check_search);
    }

    #[test]
    fn test_verification_in_enabled_features() {
        let mut features = RagFeatures::none();
        features.chain_of_verification = true;
        features.fact_check_search = true;
        let names = features.enabled_features();
        assert!(names.contains(&"chain_of_verification"));
        assert!(names.contains(&"fact_check_search"));
        assert_eq!(features.enabled_count(), 2);
    }

    #[test]
    fn test_enable_verification_mode() {
        let mut features = RagFeatures::none();
        features.enable_verification_mode();
        assert!(features.calibrated_abstention);
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
        assert!(features.faithfulness_scoring);
        assert!(features.grounded_generation);
        assert!(features.chain_of_verification);
        assert!(features.fact_check_search);
        assert_eq!(features.enabled_count(), 7);
    }

    #[test]
    fn test_enable_research_mode() {
        let mut features = RagFeatures::none();
        features.enable_research_mode();
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
        assert!(features.reranking);
        assert!(features.cross_encoder_rerank);
        assert_eq!(features.enabled_count(), 4);
    }

    #[test]
    fn test_enable_academic_mode() {
        let mut features = RagFeatures::none();
        features.enable_academic_mode();
        // Should have both research + verification features
        assert!(features.mandatory_attribution);
        assert!(features.auto_temperature);
        assert!(features.reranking);
        assert!(features.cross_encoder_rerank);
        assert!(features.calibrated_abstention);
        assert!(features.faithfulness_scoring);
        assert!(features.chain_of_verification);
        assert!(features.fact_check_search);
        // Some overlap, so count won't be simple sum
        assert!(features.enabled_count() >= 8);
    }

    #[test]
    fn test_enable_modes_idempotent() {
        let mut features = RagFeatures::none();
        features.enable_verification_mode();
        let count1 = features.enabled_count();
        features.enable_verification_mode(); // second call
        let count2 = features.enabled_count();
        assert_eq!(count1, count2);
    }
}

/// Which of these flags actually govern anything.
///
/// # Why this test exists
///
/// [`RagFeatures`] reads as a control panel: 46 booleans, each documented, each
/// declared `true` by one tier or another. `RagTier::Enhanced` alone claims
/// seventeen of them.
///
/// Measured on 2026-09-23, **sixteen** are consulted by `RagPipeline` and
/// **thirty** are not. Of those thirty, twenty-six are declared `true` by at
/// least one tier, and eleven reach a checkbox in the interface that toggles a
/// value nothing reads.
///
/// That is not the same as "those capabilities do not exist". Several do, and
/// run elsewhere — deduplication runs on every query, ungated by its own flag;
/// memory injection happens through `MemoryManager`. What is false is the
/// promise that picking a tier turns them on.
///
/// The cost of this being invisible is already on the record: `features.
/// reranking` was declared by four tiers before anything read it, and nobody
/// noticed until somebody went looking. This test makes the next one loud.
///
/// # What it enforces
///
/// The inert list may **shrink**, never grow. Wiring a flag is progress, so the
/// test tells you to delete it from the baseline. Un-wiring one — or adding a
/// new flag that gates nothing — fails, which is the whole point: a field that
/// exists only to be documented is a promise the code does not keep.
#[cfg(test)]
mod flags_that_govern_nothing {
    /// Flags `RagPipeline` does not consult, as of 2026-09-23.
    ///
    /// Shrink this when you wire one. Do not extend it.
    const INERT: &[&str] = &[
        "adaptive_strategy",
        "auto_temperature",
        "autocut",
        "calibrated_abstention",
        "cascade_reranking",
        "chain_of_verification",
        "chunk_granular_scoring",
        "context_budget_allocation",
        "context_scoring_mode",
        "deduplication",
        "discourse_chunking",
        "distributed_search",
        "diversity_mmr",
        "emotion_aware",
        "entity_extraction",
        "fact_check_search",
        "faithfulness_scoring",
        "fresh_context",
        "grounded_generation",
        "mandatory_attribution",
        "memory_augmented",
        "multi_layer_graph",
        "multimodal",
        "self_query_filter",
        "semantic_dedup_fusion",
        "topic_matching",
        "topic_matching_llm",
        "web_search_augmentation",
    ];

    /// Every `pub` field of `RagFeatures`, read from this file.
    fn every_flag(source: &str) -> Vec<String> {
        let start = match source.find("pub struct RagFeatures") {
            Some(i) => i,
            None => return Vec::new(),
        };
        let end = match source[start..].find("\n}") {
            Some(i) => start + i,
            None => return Vec::new(),
        };
        source[start..end]
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                let rest = line.strip_prefix("pub ")?;
                let name = rest.split(':').next()?.trim();
                (!name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
                .then(|| name.to_string())
            })
            .collect()
    }

    fn read(relative: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
        std::fs::read_to_string(path).unwrap_or_default()
    }

    #[test]
    fn the_list_of_flags_that_gate_nothing_only_gets_shorter() {
        let tiers = read("src/rag_tiers.rs");
        let pipeline = read("src/rag_pipeline.rs");
        assert!(
            !tiers.is_empty() && !pipeline.is_empty(),
            "the sources could not be read, so this checked nothing"
        );

        let flags = every_flag(&tiers);
        assert!(
            flags.len() > 30,
            "only {} flags were found; the struct moved or the parse broke",
            flags.len()
        );

        let gates = |flag: &str| pipeline.contains(&format!("features.{flag}"));

        // A flag that used to gate something and no longer does.
        let newly_inert: Vec<&String> = flags
            .iter()
            .filter(|f| !gates(f) && !INERT.contains(&f.as_str()))
            .collect();
        assert!(
            newly_inert.is_empty(),
            "these flags gate nothing in RagPipeline and are not in the baseline. \
             A tier that declares one is promising something no query will do:\n  {newly_inert:?}"
        );

        // And the good news, which must also be acted on: the baseline is stale.
        let now_wired: Vec<&&str> = INERT
            .iter()
            .filter(|f| flags.iter().any(|k| k == *f) && gates(f))
            .collect();
        assert!(
            now_wired.is_empty(),
            "these are wired now -- delete them from INERT so the count keeps \
             meaning something:\n  {now_wired:?}"
        );
    }

    #[test]
    fn the_check_can_tell_a_wired_flag_from_an_inert_one() {
        // Proving the instrument. A `gates` that answered the same for
        // everything would pass the test above on any codebase.
        let pipeline = read("src/rag_pipeline.rs");
        assert!(
            pipeline.contains("features.reranking"),
            "the flag used as the known-wired example is gone; pick another"
        );
        assert!(
            !pipeline.contains("features.autocut"),
            "autocut is wired now -- good, but this test's premise needs updating"
        );
    }

    #[test]
    fn every_inert_flag_is_a_real_field() {
        // A baseline entry that matches nothing silently shrinks the check.
        let flags = every_flag(&read("src/rag_tiers.rs"));
        let ghosts: Vec<&&str> = INERT
            .iter()
            .filter(|f| !flags.iter().any(|k| k == *f))
            .collect();
        assert!(
            ghosts.is_empty(),
            "the baseline names fields that do not exist: {ghosts:?}"
        );
    }

    #[test]
    fn who_decides_the_tier_is_what_the_priority_says() {
        use super::{tier_for_thinking, RagTier, TierSelectionHints};
        use crate::adaptive_thinking::{AdaptiveThinkingConfig, QueryClassifier, RagTierPriority};
        let config = AdaptiveThinkingConfig::default().with_enabled(true);
        let mut strategy = QueryClassifier::new(config.clone()).classify("hi");
        let hints = TierSelectionHints {
            has_embeddings: true,
            ..Default::default()
        };
        let mut tier = |priority, hint: &str, chosen| {
            strategy.rag_complexity_hint = hint.to_string();
            let config = config.clone().with_rag_tier_priority(priority);
            tier_for_thinking(&config, &strategy, &hints, chosen)
        };
        let (fast, full) = (Some(RagTier::Fast), Some(RagTier::Full));
        use RagTierPriority::*;
        assert_eq!(tier(Adaptive, "complex", fast), RagTier::Enhanced);
        assert_eq!(tier(Adaptive, "reasoning", full), RagTier::Thorough);
        assert_eq!(tier(Explicit, "complex", fast), RagTier::Fast);
        assert_eq!(tier(Explicit, "standard", None), RagTier::Semantic);
        assert_eq!(tier(Highest, "complex", fast), RagTier::Enhanced);
        assert_eq!(tier(Highest, "complex", full), RagTier::Full);
        let off = config.clone().with_adjust_rag_tier(false);
        let ignored = tier_for_thinking(&off, &strategy, &hints, None);
        assert_eq!(ignored, RagTier::Semantic);
    }
}
