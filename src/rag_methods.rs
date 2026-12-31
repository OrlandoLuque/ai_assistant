//! Advanced RAG Methods - Standalone implementations of RAG techniques
//!
//! This module provides standalone, reusable implementations of advanced RAG
//! (Retrieval-Augmented Generation) methods. Each technique can be used
//! independently or composed together.
//!
//! # Available Methods
//!
//! ## Query Enhancement
//! - `AdvancedQueryExpander`: LLM-based query expansion
//! - `MultiQueryDecomposer`: Break complex queries into sub-queries
//! - `HydeGenerator`: Hypothetical Document Embeddings
//!
//! ## Retrieval Enhancement
//! - `HybridSearcher`: Combine keyword and semantic search
//! - `SentenceWindowRetriever`: Expand matched sentences with context
//! - `ParentDocumentRetriever`: Return parent documents for child matches
//!
//! ## Result Processing
//! - `LlmReranker`: LLM-based result reranking
//! - `CrossEncoderReranker`: Cross-encoder model reranking
//! - `RrfFusion`: Reciprocal Rank Fusion for combining result sets
//! - `ContextualCompressor`: Extract only relevant parts from chunks
//!
//! ## Self-Improvement
//! - `SelfRagEvaluator`: Self-reflection on retrieval quality
//! - `CragEvaluator`: Corrective RAG with quality assessment
//! - `AdaptiveStrategySelector`: Dynamic retrieval strategy selection
//!
//! ## Advanced
//! - `AgenticRetriever`: Iterative agent-based retrieval
//! - `GraphRagRetriever`: Knowledge graph-based retrieval
//! - `RaptorRetriever`: Hierarchical summarization retrieval
//!
//! # Usage
//!
//! ```rust
//! use ai_assistant::rag_methods::{
//!     AdvancedQueryExpander, LlmGenerate, LlmReranker, RrfFusion, ScoredItem,
//! };
//!
//! // These methods call an LLM through this trait; wire it to your provider.
//! struct Llm;
//! impl LlmGenerate for Llm {
//!     fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
//!         Ok(["1. Aurora MR specifications", "2. Aurora MR cargo"].join("\n"))
//!     }
//!     fn model_name(&self) -> &str { "stub" }
//! }
//! let llm = Llm;
//!
//! // Expand query
//! let expander = AdvancedQueryExpander::new();
//! let variants = expander.expand("What is the Aurora MR?", &llm).expect("expand");
//! println!("{} variants in {}ms", variants.result.len(), variants.duration_ms);
//!
//! // Rerank results
//! let chunks = vec![
//!     ScoredItem::new("the Aurora MR carries 3 SCU", 0.4),
//!     ScoredItem::new("unrelated passage", 0.9),
//! ];
//! let reranker = LlmReranker::new();
//! let _reranked = reranker.rerank("cargo capacity", chunks, &llm).expect("rerank");
//!
//! // Fuse results from multiple sources. `fuse` needs an id function: two lists
//! // agreeing on an item is the whole point of RRF, so it has to be told what
//! // makes two entries the same one.
//! let keyword_results = vec![ScoredItem::new("a", 0.9), ScoredItem::new("b", 0.5)];
//! let semantic_results = vec![ScoredItem::new("b", 0.8), ScoredItem::new("c", 0.3)];
//! let fusion = RrfFusion::new();
//! let fused = fusion.fuse(vec![keyword_results, semantic_results], |t| t.to_string());
//! assert_eq!(fused.result[0].item, "b", "the item both lists ranked wins");
//! ```

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

// ============================================================================
// Shared Types
// ============================================================================

/// A scored item (generic)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScoredItem<T> {
    pub item: T,
    pub score: f32,
    pub metadata: HashMap<String, String>,
}

impl<T> ScoredItem<T> {
    pub fn new(item: T, score: f32) -> Self {
        Self {
            item,
            score,
            metadata: HashMap::new(),
        }
    }

    pub fn with_metadata(item: T, score: f32, metadata: HashMap<String, String>) -> Self {
        Self {
            item,
            score,
            metadata,
        }
    }
}

/// Result of a method execution with timing
#[derive(Clone, Debug)]
pub struct MethodResult<T> {
    pub result: T,
    pub duration_ms: u64,
    pub details: HashMap<String, String>,
}

impl<T> MethodResult<T> {
    pub fn new(result: T, duration: std::time::Duration) -> Self {
        Self {
            result,
            duration_ms: duration.as_millis() as u64,
            details: HashMap::new(),
        }
    }

    pub fn with_details(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.details.insert(key.into(), value.into());
        self
    }
}

/// Trait for LLM generation
pub trait LlmGenerate {
    fn generate(&self, prompt: &str, max_tokens: usize) -> Result<String, String>;
    fn model_name(&self) -> &str;
}

/// Trait for embedding generation
pub trait EmbeddingGenerate {
    fn embed(&self, text: &str) -> Result<Vec<f32>, String>;
    fn dimension(&self) -> usize;
}

// ============================================================================
// QUERY ENHANCEMENT METHODS
// ============================================================================

// ----------------------------------------------------------------------------
// Query Expander
// ----------------------------------------------------------------------------

/// Configuration for query expansion
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct QueryExpanderConfig {
    /// Maximum number of expanded queries to generate
    pub max_expansions: usize,
    /// Include synonym-based expansion
    pub use_synonyms: bool,
    /// Custom prompt template (use {query} placeholder)
    pub prompt_template: Option<String>,
}

with_setters!(QueryExpanderConfig {
    with_max_expansions -> max_expansions: usize,
    with_use_synonyms -> use_synonyms: bool,
    with_prompt_template -> prompt_template: Option<String>,
});

impl Default for QueryExpanderConfig {
    fn default() -> Self {
        Self {
            max_expansions: 5,
            use_synonyms: true,
            prompt_template: None,
        }
    }
}

/// LLM-based query expansion
///
/// Generates alternative phrasings of a query to improve recall.
#[derive(Debug)]
pub struct AdvancedQueryExpander {
    config: QueryExpanderConfig,
}

impl AdvancedQueryExpander {
    pub fn new() -> Self {
        Self::with_config(QueryExpanderConfig::default())
    }

    pub fn with_config(config: QueryExpanderConfig) -> Self {
        Self { config }
    }

    /// Expand a query using LLM
    pub fn expand(
        &self,
        query: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<Vec<String>>, String> {
        let start = Instant::now();

        let prompt = self
            .config
            .prompt_template
            .clone()
            .unwrap_or_else(|| {
                format!(
                    "Generate {} alternative ways to phrase this search query. \
                 Focus on different aspects and synonyms. \
                 Return ONLY the alternatives, one per line, no numbering or bullets:\n\n\
                 Query: {}\n\n\
                 Alternatives:",
                    self.config.max_expansions, "{query}"
                )
            })
            .replace("{query}", query);

        let response = llm.generate(&prompt, 300)?;

        let expansions: Vec<String> = response
            .lines()
            .map(|l| {
                l.trim().trim_start_matches(|c: char| {
                    c.is_numeric() || c == '.' || c == '-' || c == '*'
                })
            })
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && l.len() > 3)
            .take(self.config.max_expansions)
            .map(|s| s.to_string())
            .collect();

        // Optionally add synonym-based expansions
        let mut all_expansions = expansions;
        if self.config.use_synonyms {
            all_expansions.extend(self.synonym_expand(query));
        }

        // Deduplicate
        let unique: Vec<String> = all_expansions
            .into_iter()
            .collect::<HashSet<_>>()
            .into_iter()
            .take(self.config.max_expansions)
            .collect();

        Ok(MethodResult::new(unique, start.elapsed())
            .with_details("method", "llm_expansion")
            .with_details("model", llm.model_name()))
    }

    /// Simple synonym-based expansion (no LLM)
    pub fn synonym_expand(&self, query: &str) -> Vec<String> {
        let synonyms: HashMap<&str, &[&str]> = [
            ("ship", &["vessel", "spacecraft", "craft", "starship"][..]),
            ("fast", &["quick", "speedy", "rapid"][..]),
            ("price", &["cost", "value", "pricing"][..]),
            ("weapon", &["gun", "armament", "turret"][..]),
            ("cargo", &["storage", "hold", "freight"][..]),
            ("speed", &["velocity", "performance"][..]),
            ("size", &["dimensions", "length", "mass"][..]),
            ("buy", &["purchase", "acquire", "get"][..]),
            ("best", &["top", "optimal", "recommended"][..]),
        ]
        .into_iter()
        .collect();

        let lower = query.to_lowercase();
        let mut expanded = Vec::new();

        for (word, syns) in synonyms {
            if lower.contains(word) {
                for syn in syns.iter().take(2) {
                    expanded.push(lower.replace(word, syn));
                }
            }
        }

        expanded.into_iter().take(3).collect()
    }
}

impl Default for AdvancedQueryExpander {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------------------------------------------------------
// Multi-Query Decomposer
// ----------------------------------------------------------------------------

/// Configuration for multi-query decomposition
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MultiQueryConfig {
    /// Maximum sub-queries to generate
    pub max_sub_queries: usize,
    /// Minimum complexity to trigger decomposition
    pub min_complexity_threshold: f32,
    /// Custom prompt template
    pub prompt_template: Option<String>,
}

with_setters!(MultiQueryConfig {
    with_max_sub_queries -> max_sub_queries: usize,
    with_min_complexity_threshold -> min_complexity_threshold: f32,
    with_prompt_template -> prompt_template: Option<String>,
});

impl Default for MultiQueryConfig {
    fn default() -> Self {
        Self {
            max_sub_queries: 4,
            min_complexity_threshold: 0.3,
            prompt_template: None,
        }
    }
}

/// Decompose complex queries into simpler sub-queries
#[derive(Debug)]
pub struct MultiQueryDecomposer {
    config: MultiQueryConfig,
}

impl MultiQueryDecomposer {
    pub fn new() -> Self {
        Self::with_config(MultiQueryConfig::default())
    }

    pub fn with_config(config: MultiQueryConfig) -> Self {
        Self { config }
    }

    /// Estimate query complexity (0.0 to 1.0)
    pub fn estimate_complexity(&self, query: &str) -> f32 {
        let mut score: f32 = 0.0;

        // Multiple question marks
        if query.matches('?').count() > 1 {
            score += 0.3;
        }

        // Conjunctions suggest multiple parts
        let conjunctions = ["and", "or", "but", "also", "as well as", "both"];
        for conj in conjunctions {
            if query.to_lowercase().contains(conj) {
                score += 0.15;
            }
        }

        // Long queries are often complex
        let word_count = query.split_whitespace().count();
        if word_count > 15 {
            score += 0.2;
        }

        // Comparison words
        let comparisons = ["compare", "versus", "vs", "difference", "better"];
        for comp in comparisons {
            if query.to_lowercase().contains(comp) {
                score += 0.2;
            }
        }

        score.min(1.0)
    }

    /// Decompose a complex query into sub-queries
    pub fn decompose(
        &self,
        query: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<Vec<String>>, String> {
        let start = Instant::now();

        // Check complexity first
        let complexity = self.estimate_complexity(query);
        if complexity < self.config.min_complexity_threshold {
            return Ok(MethodResult::new(vec![query.to_string()], start.elapsed())
                .with_details("skipped", "complexity_below_threshold")
                .with_details("complexity", format!("{:.2}", complexity)));
        }

        let prompt = self
            .config
            .prompt_template
            .clone()
            .unwrap_or_else(|| {
                format!(
                    "Break down this complex question into {} simpler, independent sub-questions. \
                 Each sub-question should be answerable on its own.\n\
                 Return ONLY the sub-questions, one per line, no numbering:\n\n\
                 Question: {}\n\n\
                 Sub-questions:",
                    self.config.max_sub_queries, "{query}"
                )
            })
            .replace("{query}", query);

        let response = llm.generate(&prompt, 400)?;

        let sub_queries: Vec<String> = response
            .lines()
            .map(|l| {
                l.trim()
                    .trim_start_matches(|c: char| c.is_numeric() || c == '.' || c == '-')
            })
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && l.len() > 5)
            .take(self.config.max_sub_queries)
            .map(|s| s.to_string())
            .collect();

        // Always include original query
        let mut all_queries = vec![query.to_string()];
        all_queries.extend(sub_queries);

        let sub_count = all_queries.len() - 1;
        Ok(MethodResult::new(all_queries, start.elapsed())
            .with_details("complexity", format!("{:.2}", complexity))
            .with_details("sub_queries_generated", sub_count.to_string()))
    }
}

impl Default for MultiQueryDecomposer {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------------------------------------------------------
// HyDE (Hypothetical Document Embeddings)
// ----------------------------------------------------------------------------

/// Configuration for HyDE
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HydeConfig {
    /// Target length for hypothetical document (tokens)
    pub target_length: usize,
    /// Number of hypothetical documents to generate
    pub num_hypotheticals: usize,
    /// Custom prompt template
    pub prompt_template: Option<String>,
}

with_setters!(HydeConfig {
    with_target_length -> target_length: usize,
    with_num_hypotheticals -> num_hypotheticals: usize,
    with_prompt_template -> prompt_template: Option<String>,
});

impl Default for HydeConfig {
    fn default() -> Self {
        Self {
            target_length: 200,
            num_hypotheticals: 1,
            prompt_template: None,
        }
    }
}

/// Hypothetical Document Embeddings generator
///
/// Generates a hypothetical answer document, then uses its embedding
/// for semantic search instead of the original query.
#[derive(Debug)]
pub struct HydeGenerator {
    config: HydeConfig,
}

impl HydeGenerator {
    pub fn new() -> Self {
        Self::with_config(HydeConfig::default())
    }

    pub fn with_config(config: HydeConfig) -> Self {
        Self { config }
    }

    /// Generate hypothetical document(s) for a query
    pub fn generate(
        &self,
        query: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<Vec<String>>, String> {
        let start = Instant::now();

        let prompt = self
            .config
            .prompt_template
            .clone()
            .unwrap_or_else(|| {
                "Write a detailed paragraph that would answer this question. \
             Write as if you're an expert providing factual, specific information. \
             Include relevant details, numbers, and specifications if applicable.\n\n\
             Question: {query}\n\n\
             Answer:"
                    .to_string()
            })
            .replace("{query}", query);

        let mut hypotheticals = Vec::new();

        for _ in 0..self.config.num_hypotheticals {
            let response = llm.generate(&prompt, self.config.target_length)?;
            hypotheticals.push(response.trim().to_string());
        }

        Ok(MethodResult::new(hypotheticals, start.elapsed())
            .with_details("num_generated", self.config.num_hypotheticals.to_string()))
    }

    /// Generate hypothetical document and its embedding
    pub fn generate_with_embedding(
        &self,
        query: &str,
        llm: &dyn LlmGenerate,
        embedder: &dyn EmbeddingGenerate,
    ) -> Result<MethodResult<(String, Vec<f32>)>, String> {
        let start = Instant::now();

        let doc_result = self.generate(query, llm)?;
        let doc = doc_result
            .result
            .first()
            .ok_or_else(|| "No hypothetical document generated".to_string())?
            .clone();

        let embedding = embedder.embed(&doc)?;
        let doc_len = doc.len();

        Ok(MethodResult::new((doc, embedding), start.elapsed())
            .with_details("doc_length", doc_len.to_string()))
    }
}

impl Default for HydeGenerator {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// RESULT PROCESSING METHODS
// ============================================================================

// ----------------------------------------------------------------------------
// LLM Reranker
// ----------------------------------------------------------------------------

/// Configuration for LLM reranking
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LlmRerankerConfig {
    /// Maximum chunks to include in prompt
    pub max_chunks: usize,
    /// Preview length for each chunk
    pub chunk_preview_length: usize,
    /// Custom prompt template.
    ///
    /// Replaces the instruction that precedes the passages. `{query}` is
    /// substituted; the numbered passages and the trailing "Ranking:" are
    /// appended regardless, because without them there is nothing to rank.
    pub prompt_template: Option<String>,
}

with_setters!(LlmRerankerConfig {
    with_max_chunks -> max_chunks: usize,
    with_chunk_preview_length -> chunk_preview_length: usize,
    with_prompt_template -> prompt_template: Option<String>,
});

impl Default for LlmRerankerConfig {
    fn default() -> Self {
        Self {
            max_chunks: 10,
            chunk_preview_length: 300,
            prompt_template: None,
        }
    }
}

/// LLM-based result reranking
#[derive(Debug)]
pub struct LlmReranker {
    config: LlmRerankerConfig,
}

impl LlmReranker {
    pub fn new() -> Self {
        Self::with_config(LlmRerankerConfig::default())
    }

    pub fn with_config(config: LlmRerankerConfig) -> Self {
        Self { config }
    }

    /// Reorder items by asking a model, keeping the scores retrieval computed.
    ///
    /// # It reorders. It does not re-score, and it does not drop anything.
    ///
    /// Three things this used to do, each of which failed without saying so —
    /// the same three as the pipeline's own copy, fixed the same way:
    ///
    /// 1. **It overwrote every score with `1.0 - rank / n`.** Position dressed
    ///    up as relevance. Whatever the keyword search, the semantic search and
    ///    the fusion had worked out was gone, and any scale defect upstream
    ///    became invisible to every caller that reranks.
    /// 2. **An answer with no usable numbers flattened everything.** Nothing
    ///    matched, so every item fell into the "not ranked" branch and was
    ///    given `0.1` — a value that happens to be exactly this library's
    ///    default relevance floor. It returned `Ok`, indistinguishable from
    ///    having worked.
    /// 3. **Items past `max_chunks` were discarded.** Not deprioritised:
    ///    dropped from the returned list, by a method called "rerank", with no
    ///    mention of it anywhere in the result.
    ///
    /// Now: the head of the list is put to the model, the model's order is
    /// applied to it, everything else keeps its place after it, and every item
    /// keeps the score it arrived with. [`MethodResult::details`] says how many
    /// the model actually placed and whether the answer was usable at all.
    pub fn rerank<T: Clone + AsRef<str>>(
        &self,
        query: &str,
        items: Vec<ScoredItem<T>>,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<Vec<ScoredItem<T>>>, String> {
        let start = Instant::now();

        if items.is_empty() {
            return Ok(MethodResult::new(vec![], start.elapsed()));
        }

        let to_rank = items.len().min(self.config.max_chunks);

        // `prompt_template` replaces the instruction; the numbered passages are
        // appended either way, since a ranking of nothing is not a ranking.
        //
        // It used to be declared and never read -- the only config in this file
        // that ignored its own template, while `AdvancedQueryExpander`, `Hyde`
        // and the compressor all honour theirs. A public field that does
        // nothing is a promise the caller cannot test.
        let mut prompt = match &self.config.prompt_template {
            Some(template) => format!("{}\n\n", template.replace("{query}", query)),
            None => format!(
                "Given this question: \"{}\"\n\n\
                 Rank these text passages by relevance (most relevant first).\n\
                 Return ONLY the passage numbers in order, comma-separated (e.g., \"3,1,5,2,4\"):\n\n",
                query
            ),
        };
        for (i, item) in items.iter().take(to_rank).enumerate() {
            let preview = truncate(item.item.as_ref(), self.config.chunk_preview_length);
            prompt.push_str(&format!("{}. {}\n\n", i + 1, preview));
        }
        prompt.push_str("Ranking (most relevant first): ");

        // Sized to the answer asked for. A flat 100 tokens was enough for ten
        // passages and silently short for more, which turned the tail of a long
        // list into "not ranked".
        let answer_budget = (to_rank * 6 + 16).clamp(64, 512);
        let response = llm.generate(&prompt, answer_budget)?;

        let mut order: Vec<usize> = Vec::with_capacity(to_rank);
        let mut seen = HashSet::new();
        for number in response
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0 && n <= to_rank)
        {
            let index = number - 1;
            if seen.insert(index) {
                order.push(index);
            }
        }

        if order.is_empty() {
            // Unusable. The order that arrived is a real answer; replacing it
            // with a flattened one was strictly worse than doing nothing.
            return Ok(MethodResult::new(items, start.elapsed())
                .with_details("items_ranked", "0".to_string())
                .with_details(
                    "note",
                    "the model's answer held no usable ranking; order left as it was".to_string(),
                ));
        }

        let mut reranked: Vec<ScoredItem<T>> = order.iter().map(|&i| items[i].clone()).collect();
        // Everything the model did not place, in the order it already had, with
        // the scores it already had.
        reranked.extend(
            items
                .iter()
                .enumerate()
                .filter(|(i, _)| !seen.contains(i))
                .map(|(_, item)| item.clone()),
        );

        let ranked = order.len();
        let mut result = MethodResult::new(reranked, start.elapsed())
            .with_details("items_ranked", ranked.to_string());
        if ranked < items.len() {
            result = result.with_details(
                "note",
                format!(
                    "the model placed {ranked} of {}; the rest kept their order",
                    items.len()
                ),
            );
        }
        Ok(result)
    }
}

impl Default for LlmReranker {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------------------------------------------------------
// Cross-Encoder Reranker
// ----------------------------------------------------------------------------

/// Trait for cross-encoder models
pub trait CrossEncoderScore {
    /// Score a query-document pair (0.0 to 1.0)
    fn score_pair(&self, query: &str, document: &str) -> Result<f32, String>;

    /// Score multiple pairs at once
    fn score_pairs(&self, query: &str, documents: &[&str]) -> Result<Vec<f32>, String> {
        documents
            .iter()
            .map(|d| self.score_pair(query, d))
            .collect()
    }
}

/// Cross-encoder based reranking
#[derive(Debug)]
pub struct CrossEncoderReranker {
    top_k: usize,
}

impl CrossEncoderReranker {
    pub fn new(top_k: usize) -> Self {
        Self { top_k }
    }

    /// Rerank items using cross-encoder
    pub fn rerank<T: Clone + AsRef<str>>(
        &self,
        query: &str,
        items: Vec<ScoredItem<T>>,
        encoder: &dyn CrossEncoderScore,
    ) -> Result<MethodResult<Vec<ScoredItem<T>>>, String> {
        let start = Instant::now();

        if items.is_empty() {
            return Ok(MethodResult::new(vec![], start.elapsed()));
        }

        // Score all items
        let documents: Vec<&str> = items.iter().map(|i| i.item.as_ref()).collect();
        let scores = encoder.score_pairs(query, &documents)?;

        // Apply new scores
        let mut reranked: Vec<ScoredItem<T>> = items
            .into_iter()
            .zip(scores)
            .map(|(mut item, score)| {
                item.score = score;
                item
            })
            .collect();

        // Sort by score
        reranked.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Take top-k
        reranked.truncate(self.top_k);

        Ok(MethodResult::new(reranked, start.elapsed()))
    }
}

// ----------------------------------------------------------------------------
// Reciprocal Rank Fusion (RRF)
// ----------------------------------------------------------------------------

/// Configuration for RRF
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RrfConfig {
    /// RRF constant k (default: 60)
    pub k: f32,
    /// Maximum results to return
    pub max_results: usize,
}

with_setters!(RrfConfig {
    with_k -> k: f32,
    with_max_results -> max_results: usize,
});

impl Default for RrfConfig {
    fn default() -> Self {
        Self {
            k: 60.0,
            max_results: 20,
        }
    }
}

/// Reciprocal Rank Fusion for combining multiple ranked lists
#[derive(Debug)]
pub struct RrfFusion {
    config: RrfConfig,
}

impl RrfFusion {
    pub fn new() -> Self {
        Self::with_config(RrfConfig::default())
    }

    pub fn with_config(config: RrfConfig) -> Self {
        Self { config }
    }

    /// Fuse multiple ranked lists using RRF
    ///
    /// Each inner Vec should be sorted by relevance (best first).
    ///
    /// The arithmetic lives in [`crate::rank_fusion`]; this is the adapter that
    /// knows how to get an identity out of a `T` and how to put the fused score
    /// back. Scores come out **normalised to 0-1** — see that module for why
    /// raw RRF values fall under this library's relevance floor and what that
    /// cost the `Semantic` tier.
    pub fn fuse<T: Clone + Eq + std::hash::Hash>(
        &self,
        ranked_lists: Vec<Vec<ScoredItem<T>>>,
        get_id: impl Fn(&T) -> String,
    ) -> MethodResult<Vec<ScoredItem<T>>> {
        let start = Instant::now();

        // One pass to build the id lists for the fusion, keeping a way back to
        // the items themselves.
        let mut by_id: HashMap<String, ScoredItem<T>> = HashMap::new();
        let mut id_lists: Vec<Vec<String>> = Vec::with_capacity(ranked_lists.len());
        for list in ranked_lists {
            let mut ids = Vec::with_capacity(list.len());
            for item in list {
                let id = get_id(&item.item);
                by_id.entry(id.clone()).or_insert(item);
                ids.push(id);
            }
            id_lists.push(ids);
        }

        let fused_scores = crate::rank_fusion::fuse_ranked_ids(
            &id_lists,
            &crate::rank_fusion::RrfOptions::with_k(self.config.k),
        );

        let mut fused: Vec<ScoredItem<T>> = fused_scores
            .into_iter()
            .filter_map(|(id, score)| {
                by_id.remove(&id).map(|mut item| {
                    item.score = score;
                    item
                })
            })
            .collect();
        fused.truncate(self.config.max_results);

        MethodResult::new(fused, start.elapsed())
    }

    /// Fuse string items (using content as ID)
    pub fn fuse_strings(
        &self,
        ranked_lists: Vec<Vec<ScoredItem<String>>>,
    ) -> MethodResult<Vec<ScoredItem<String>>> {
        self.fuse(ranked_lists, |s: &String| s.clone())
    }
}

impl Default for RrfFusion {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------------------------------------------------------
// Contextual Compression
// ----------------------------------------------------------------------------

/// Configuration for contextual compression
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompressionConfig {
    /// Target tokens per compressed chunk
    pub target_tokens: usize,
    /// Minimum output length (to avoid over-compression)
    pub min_tokens: usize,
    /// Custom prompt template
    pub prompt_template: Option<String>,
}

with_setters!(CompressionConfig {
    with_target_tokens -> target_tokens: usize,
    with_min_tokens -> min_tokens: usize,
    with_prompt_template -> prompt_template: Option<String>,
});

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            target_tokens: 150,
            min_tokens: 30,
            prompt_template: None,
        }
    }
}

/// Contextual compression - extracts only query-relevant parts
#[derive(Debug)]
pub struct ContextualCompressor {
    config: CompressionConfig,
}

impl ContextualCompressor {
    pub fn new() -> Self {
        Self::with_config(CompressionConfig::default())
    }

    pub fn with_config(config: CompressionConfig) -> Self {
        Self { config }
    }

    /// Compress a single chunk
    pub fn compress(
        &self,
        query: &str,
        content: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<String>, String> {
        let start = Instant::now();

        let prompt = self
            .config
            .prompt_template
            .clone()
            .unwrap_or_else(|| {
                "Extract only the parts relevant to answering this question.\n\
             Keep specific facts, numbers, and details. Remove unrelated content.\n\n\
             Question: {query}\n\n\
             Text: {content}\n\n\
             Relevant extract:"
                    .to_string()
            })
            .replace("{query}", query)
            .replace("{content}", content);

        let compressed = llm.generate(&prompt, self.config.target_tokens)?;
        let compressed = compressed.trim().to_string();

        // Check minimum length
        let token_estimate = compressed.len() / 4;
        if token_estimate < self.config.min_tokens {
            // Return original if compression is too aggressive
            return Ok(MethodResult::new(content.to_string(), start.elapsed())
                .with_details("compression_skipped", "output_too_short"));
        }

        let ratio = content.len() as f32 / compressed.len().max(1) as f32;

        Ok(MethodResult::new(compressed, start.elapsed())
            .with_details("compression_ratio", format!("{:.2}x", ratio)))
    }

    /// Compress multiple chunks
    pub fn compress_batch(
        &self,
        query: &str,
        contents: &[String],
        llm: &dyn LlmGenerate,
    ) -> Result<Vec<MethodResult<String>>, String> {
        contents
            .iter()
            .map(|c| self.compress(query, c, llm))
            .collect()
    }
}

impl Default for ContextualCompressor {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// SELF-IMPROVEMENT METHODS
// ============================================================================

// ----------------------------------------------------------------------------
// Self-RAG Evaluator
// ----------------------------------------------------------------------------

/// Self-reflection evaluation result
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelfReflectionResult {
    pub is_sufficient: bool,
    pub confidence: f32,
    pub reason: Option<String>,
    pub suggested_action: SelfReflectionAction,
}

/// Actions suggested by self-reflection
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SelfReflectionAction {
    UseAsIs,
    RefineQuery,
    ExpandSearch,
    SeekMoreContext,
}

/// Configuration for self-RAG evaluation
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SelfRagConfig {
    /// Confidence threshold to trigger action
    pub confidence_threshold: f32,
    /// Maximum context preview length
    pub context_preview_length: usize,
}

with_setters!(SelfRagConfig {
    with_confidence_threshold -> confidence_threshold: f32,
    with_context_preview_length -> context_preview_length: usize,
});

impl Default for SelfRagConfig {
    fn default() -> Self {
        Self {
            confidence_threshold: 0.6,
            context_preview_length: 1000,
        }
    }
}

/// Self-RAG evaluator for retrieval quality assessment
#[derive(Debug)]
pub struct SelfRagEvaluator {
    config: SelfRagConfig,
}

impl SelfRagEvaluator {
    pub fn new() -> Self {
        Self::with_config(SelfRagConfig::default())
    }

    pub fn with_config(config: SelfRagConfig) -> Self {
        Self { config }
    }

    /// Evaluate if retrieved context is sufficient
    pub fn evaluate(
        &self,
        query: &str,
        context: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<SelfReflectionResult>, String> {
        let start = Instant::now();

        let context_preview = truncate(context, self.config.context_preview_length);

        let prompt = format!(
            "Question: {}\n\n\
             Available context:\n{}\n\n\
             Can this context sufficiently answer the question?\n\
             Reply with: YES/NO | confidence (0-100) | brief reason\n\
             Example: YES|85|Contains specific ship specifications",
            query, context_preview
        );

        let response = llm.generate(&prompt, 100)?;

        // Parse response
        let parts: Vec<&str> = response.split('|').collect();

        let is_sufficient = parts
            .first()
            .map(|s| s.trim().to_uppercase().starts_with("YES"))
            .unwrap_or(false);

        let confidence = parts
            .get(1)
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|c| c / 100.0)
            .unwrap_or(0.5);

        let reason = parts.get(2).map(|s| s.trim().to_string());

        let suggested_action = if is_sufficient && confidence >= self.config.confidence_threshold {
            SelfReflectionAction::UseAsIs
        } else if confidence < 0.3 {
            SelfReflectionAction::ExpandSearch
        } else if confidence < self.config.confidence_threshold {
            SelfReflectionAction::SeekMoreContext
        } else {
            SelfReflectionAction::RefineQuery
        };

        let result = SelfReflectionResult {
            is_sufficient,
            confidence,
            reason,
            suggested_action,
        };

        Ok(MethodResult::new(result, start.elapsed()))
    }
}

impl Default for SelfRagEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------------------------------------------------------
// CRAG Evaluator
// ----------------------------------------------------------------------------

/// CRAG evaluation result
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CragResult {
    pub quality_score: f32,
    pub action: CragAction,
    pub reason: Option<String>,
}

/// Actions from CRAG evaluation
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CragAction {
    /// Retrieved documents are good, use them
    Correct,
    /// Documents are somewhat relevant, need refinement
    Ambiguous,
    /// Documents are not relevant, need to retry or use web
    Incorrect,
}

/// Configuration for CRAG
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CragConfig {
    /// Threshold for "correct" classification
    pub correct_threshold: f32,
    /// Threshold for "ambiguous" (below is "incorrect")
    pub ambiguous_threshold: f32,
}

with_setters!(CragConfig {
    with_correct_threshold -> correct_threshold: f32,
    with_ambiguous_threshold -> ambiguous_threshold: f32,
});

impl Default for CragConfig {
    fn default() -> Self {
        Self {
            correct_threshold: 0.7,
            ambiguous_threshold: 0.4,
        }
    }
}

/// Corrective RAG evaluator
#[derive(Debug)]
pub struct CragEvaluator {
    config: CragConfig,
}

impl CragEvaluator {
    pub fn new() -> Self {
        Self::with_config(CragConfig::default())
    }

    pub fn with_config(config: CragConfig) -> Self {
        Self { config }
    }

    /// Evaluate retrieval quality
    pub fn evaluate(
        &self,
        query: &str,
        documents: &[&str],
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<CragResult>, String> {
        let start = Instant::now();

        let docs_preview: String = documents
            .iter()
            .take(5)
            .enumerate()
            .map(|(i, d)| format!("{}. {}", i + 1, truncate(d, 200)))
            .collect::<Vec<_>>()
            .join("\n\n");

        let prompt = format!(
            "Question: {}\n\n\
             Retrieved documents:\n{}\n\n\
             Rate the overall relevance of these documents for answering the question.\n\
             Reply with: score (0-100) | brief assessment\n\
             Example: 75|Documents contain relevant information but lack specifics",
            query, docs_preview
        );

        let response = llm.generate(&prompt, 100)?;

        let parts: Vec<&str> = response.split('|').collect();

        let quality_score = parts
            .first()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .map(|s| s / 100.0)
            .unwrap_or(0.5);

        let reason = parts.get(1).map(|s| s.trim().to_string());

        let action = if quality_score >= self.config.correct_threshold {
            CragAction::Correct
        } else if quality_score >= self.config.ambiguous_threshold {
            CragAction::Ambiguous
        } else {
            CragAction::Incorrect
        };

        let result = CragResult {
            quality_score,
            action,
            reason,
        };

        Ok(MethodResult::new(result, start.elapsed()))
    }
}

impl Default for CragEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

// ----------------------------------------------------------------------------
// Adaptive Strategy Selector
// ----------------------------------------------------------------------------

/// Available retrieval strategies
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetrievalStrategy {
    KeywordOnly,
    SemanticOnly,
    HybridBalanced,
    HybridKeywordHeavy,
    HybridSemanticHeavy,
    MultiQuery,
    AgenticIterative,
}

/// Configuration for adaptive strategy
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AdaptiveStrategyConfig {
    /// Whether to use LLM for strategy selection
    pub use_llm: bool,
}

with_setters!(AdaptiveStrategyConfig {
    with_use_llm -> use_llm: bool,
});

impl Default for AdaptiveStrategyConfig {
    fn default() -> Self {
        Self { use_llm: true }
    }
}

/// Adaptive strategy selector
#[derive(Debug)]
pub struct AdaptiveStrategySelector {
    config: AdaptiveStrategyConfig,
}

impl AdaptiveStrategySelector {
    pub fn new() -> Self {
        Self::with_config(AdaptiveStrategyConfig::default())
    }

    pub fn with_config(config: AdaptiveStrategyConfig) -> Self {
        Self { config }
    }

    /// Select strategy based on query characteristics
    pub fn select_heuristic(&self, query: &str) -> RetrievalStrategy {
        let lower = query.to_lowercase();

        // Check for specific patterns
        let has_technical_terms = lower.contains("specification")
            || lower.contains("stats")
            || lower.contains("numbers")
            || lower.contains("exact");

        let is_conceptual = lower.contains("explain")
            || lower.contains("how does")
            || lower.contains("what is")
            || lower.contains("why");

        let is_comparison = lower.contains("compare")
            || lower.contains("versus")
            || lower.contains("difference")
            || lower.contains("better");

        let is_complex = query.len() > 100
            || query.matches('?').count() > 1
            || (lower.contains(" and ") && lower.contains(" or "));

        if is_complex {
            RetrievalStrategy::MultiQuery
        } else if is_comparison {
            RetrievalStrategy::AgenticIterative
        } else if has_technical_terms {
            RetrievalStrategy::HybridKeywordHeavy
        } else if is_conceptual {
            RetrievalStrategy::HybridSemanticHeavy
        } else {
            RetrievalStrategy::HybridBalanced
        }
    }

    /// Select strategy using LLM
    pub fn select_with_llm(
        &self,
        query: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<RetrievalStrategy>, String> {
        let start = Instant::now();

        if !self.config.use_llm {
            return Ok(
                MethodResult::new(self.select_heuristic(query), start.elapsed())
                    .with_details("method", "heuristic"),
            );
        }

        let prompt = format!(
            "Classify this query to select the best retrieval strategy:\n\n\
             Query: \"{}\"\n\n\
             Options:\n\
             1. KEYWORD - Best for exact terms, names, codes\n\
             2. SEMANTIC - Best for conceptual understanding\n\
             3. HYBRID - Best for general questions\n\
             4. MULTIQUERY - Best for complex multi-part questions\n\
             5. AGENTIC - Best for comparisons or research tasks\n\n\
             Reply with just the strategy name (e.g., HYBRID):",
            query
        );

        let response = llm.generate(&prompt, 20)?;
        let response_upper = response.to_uppercase();

        let strategy = if response_upper.contains("KEYWORD") {
            RetrievalStrategy::KeywordOnly
        } else if response_upper.contains("SEMANTIC") {
            RetrievalStrategy::SemanticOnly
        } else if response_upper.contains("MULTI") {
            RetrievalStrategy::MultiQuery
        } else if response_upper.contains("AGENT") {
            RetrievalStrategy::AgenticIterative
        } else {
            RetrievalStrategy::HybridBalanced
        };

        Ok(MethodResult::new(strategy, start.elapsed()).with_details("method", "llm"))
    }
}

impl Default for AdaptiveStrategySelector {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// ADVANCED METHODS
// ============================================================================

// ----------------------------------------------------------------------------
// Graph RAG Types (skeleton for integration)
// ----------------------------------------------------------------------------

/// An entity extracted from text
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphEntity {
    pub name: String,
    pub entity_type: String,
    pub mentions: Vec<EntityMention>,
}

/// A mention of an entity in text
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EntityMention {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub confidence: f32,
}

/// A relationship between entities
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Relationship {
    pub from_entity: String,
    pub to_entity: String,
    pub relation_type: String,
    pub weight: f32,
    pub source_chunk: Option<String>,
}

/// Configuration for Graph RAG
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphRagConfig {
    /// Maximum traversal depth
    pub max_depth: usize,
    /// Maximum entities to extract per query
    pub max_entities: usize,
    /// Entity types to extract
    pub entity_types: Vec<String>,
}

with_setters!(GraphRagConfig {
    with_max_depth -> max_depth: usize,
    with_max_entities -> max_entities: usize,
    with_entity_types -> entity_types: Vec<String>,
});

/// Trait for graph database operations
pub trait GraphDatabase {
    /// Add entity to graph
    fn add_entity(&mut self, entity: &GraphEntity) -> Result<(), String>;

    /// Add relationship to graph
    fn add_relationship(&mut self, relationship: &Relationship) -> Result<(), String>;

    /// Find entities matching text
    fn find_entities(&self, text: &str) -> Result<Vec<GraphEntity>, String>;

    /// Get relationships for an entity
    fn get_relationships(
        &self,
        entity: &str,
        max_depth: usize,
    ) -> Result<Vec<Relationship>, String>;

    /// Get related entities
    fn get_related_entities(
        &self,
        entity: &str,
        max_depth: usize,
    ) -> Result<Vec<GraphEntity>, String>;
}

/// Graph RAG retriever (skeleton)
#[derive(Debug)]
pub struct GraphRagRetriever {
    config: GraphRagConfig,
}

impl GraphRagRetriever {
    pub fn new(config: GraphRagConfig) -> Self {
        Self { config }
    }

    /// Extract entities from text using LLM
    pub fn extract_entities(
        &self,
        text: &str,
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<Vec<GraphEntity>>, String> {
        let start = Instant::now();

        let entity_types = if self.config.entity_types.is_empty() {
            "person, organization, location, product, concept".to_string()
        } else {
            self.config.entity_types.join(", ")
        };

        let prompt = format!(
            "Extract named entities from this text.\n\
             Entity types to find: {}\n\n\
             Text: {}\n\n\
             List entities as: TYPE: name\n\
             Example: PRODUCT: Aurora MR",
            entity_types,
            truncate(text, 1000)
        );

        let response = llm.generate(&prompt, 300)?;

        let entities: Vec<GraphEntity> = response
            .lines()
            .filter_map(|line| {
                let parts: Vec<&str> = line.splitn(2, ':').collect();
                if parts.len() == 2 {
                    Some(GraphEntity {
                        name: parts[1].trim().to_string(),
                        entity_type: parts[0].trim().to_uppercase(),
                        mentions: vec![],
                    })
                } else {
                    None
                }
            })
            .take(self.config.max_entities)
            .collect();

        Ok(MethodResult::new(entities, start.elapsed()))
    }
}

// ----------------------------------------------------------------------------
// RAPTOR
// ----------------------------------------------------------------------------

/// A node of a [`RaptorTree`]: a chunk, or a summary of other nodes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RaptorNode {
    pub id: String,
    /// 0 for a chunk; for a summary, one more than the highest it summarises.
    pub level: usize,
    pub content: String,
    pub children: Vec<String>,
    pub embedding: Option<Vec<f32>>,
}

/// Configuration for RAPTOR
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RaptorConfig {
    /// Levels of summaries to build, at most, above the chunks.
    pub max_levels: usize,
    /// How many nodes go in each summary: at least two. The model reads them
    /// whole, so together they have to fit in its context.
    pub chunks_per_summary: usize,
    /// Summary length in tokens
    pub summary_length: usize,
}

with_setters!(RaptorConfig {
    with_max_levels -> max_levels: usize,
    with_chunks_per_summary -> chunks_per_summary: usize,
    with_summary_length -> summary_length: usize,
});

impl Default for RaptorConfig {
    fn default() -> Self {
        Self {
            max_levels: 3,
            chunks_per_summary: 5,
            summary_length: 200,
        }
    }
}

/// The chunks of a corpus, the summaries of groups of them, the summaries of
/// groups of those, and so on. Built with [`RaptorRetriever::build`].
///
/// It is searched at all levels at once, so that a question about a detail
/// finds the chunk and one about the whole finds a summary.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RaptorTree {
    nodes: Vec<RaptorNode>,
}

impl RaptorTree {
    /// All the nodes, the chunks first and each level after the one below.
    pub fn nodes(&self) -> &[RaptorNode] {
        &self.nodes
    }

    /// The highest level it has: 0 if it has no summaries.
    pub fn height(&self) -> usize {
        self.nodes.iter().map(|n| n.level).max().unwrap_or(0)
    }

    /// A node by its id.
    pub fn node(&self, id: &str) -> Option<&RaptorNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Whether these are the chunks it was built from, in any order. The tree
    /// does not follow the corpus: when this is false, build another.
    pub fn is_built_from(&self, chunks: &[(String, String)]) -> bool {
        let chunks: HashSet<(&str, &str)> = chunks
            .iter()
            .map(|(id, content)| (id.as_str(), content.as_str()))
            .collect();
        let leaves: HashSet<(&str, &str)> = self
            .nodes
            .iter()
            .filter(|n| n.level == 0)
            .map(|n| (n.id.as_str(), n.content.as_str()))
            .collect();
        chunks == leaves
    }

    /// Write it to a file as JSON, with its texts and its embeddings.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        let path = path.as_ref();
        let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let body = serde_json::to_vec(self).map_err(|e| failed(&e))?;
        // Whole or not at all: building it again costs a call per summary.
        let mut partial = path.as_os_str().to_owned();
        partial.push(format!(".{}.partial", uuid::Uuid::new_v4()));
        std::fs::write(&partial, body)
            .and_then(|()| std::fs::rename(&partial, path))
            .map_err(|e| {
                let _ = std::fs::remove_file(&partial);
                failed(&e)
            })
    }

    /// Read one that [`save`](Self::save) wrote.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let body = std::fs::read(path).map_err(|e| failed(&e))?;
        serde_json::from_slice(&body).map_err(|e| failed(&e))
    }

    /// The nodes that answer `query` best, of any level, with a score from 0
    /// to 1. Between equals, the most specific.
    ///
    /// With the embedding of the query the score is the cosine, and it is an
    /// error if the tree was built without embeddings or with another model's.
    /// Without it, it is how much of the query the node mentions, where a word
    /// counts for more the fewer nodes have it.
    pub fn search(
        &self,
        query: &str,
        embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<(&RaptorNode, f32)>, String> {
        let mut scored: Vec<(&RaptorNode, f32)> = match embedding {
            Some(asked) => self
                .nodes
                .iter()
                .map(|node| match &node.embedding {
                    Some(own) if own.len() == asked.len() => Ok((node, cosine(own, asked))),
                    Some(own) => Err(format!(
                        "the tree has embeddings of {} dimensions and the query of {}",
                        own.len(),
                        asked.len()
                    )),
                    None => Err("the tree was built without embeddings".to_string()),
                })
                .collect::<Result<_, _>>()?,
            None => self.by_words(query),
        };
        scored.retain(|(_, score)| *score > 0.0);
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.level.cmp(&b.0.level)));
        scored.truncate(limit);
        Ok(scored)
    }

    fn by_words(&self, query: &str) -> Vec<(&RaptorNode, f32)> {
        let nodes: Vec<(&RaptorNode, HashSet<String>)> =
            self.nodes.iter().map(|n| (n, words(&n.content))).collect();
        let weights: Vec<(String, f32)> = words(query)
            .into_iter()
            .map(|word| {
                let with = nodes.iter().filter(|(_, own)| own.contains(&word)).count();
                let weight = (1.0 + nodes.len() as f32 / (1.0 + with as f32)).ln();
                (word, weight)
            })
            .collect();
        let total: f32 = weights.iter().map(|(_, weight)| weight).sum();
        nodes
            .into_iter()
            .map(|(node, own)| {
                let found = weights.iter().filter(|(word, _)| own.contains(word));
                let found: f32 = found.map(|(_, weight)| weight).sum();
                (node, if total > 0.0 { found / total } else { 0.0 })
            })
            .collect()
    }
}

/// The different words of a text, in lowercase.
fn words(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norms = norm(a) * norm(b);
    if norms > 0.0 {
        (dot / norms).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Builds a [`RaptorTree`], asking a model for the summaries.
#[derive(Debug)]
pub struct RaptorRetriever {
    config: RaptorConfig,
}

impl RaptorRetriever {
    pub fn new(config: RaptorConfig) -> Self {
        Self { config }
    }

    /// Build the tree of some chunks, given as (id, text).
    ///
    /// Each level puts the nodes of the one below in groups of
    /// `chunks_per_summary` and asks `llm` for a summary of each, until there
    /// is one node or `max_levels` levels: about `n / (chunks_per_summary - 1)`
    /// calls for `n` chunks. With `embeddings`, a group is a node and the ones
    /// most like it, wherever they are; without, the ones that come next, which
    /// is right when the order is that of a document. A node left alone goes up
    /// to the next level as it is, without a summary of its own.
    ///
    /// This is not the clustering of the RAPTOR paper (Gaussian mixtures, where
    /// a chunk may be in several groups): here each node is in one.
    ///
    /// If a summary fails, so does this: a tree with a piece missing would
    /// answer as if the corpus did not have it.
    pub fn build(
        &self,
        chunks: &[(String, String)],
        llm: &dyn LlmGenerate,
        embeddings: Option<&dyn EmbeddingGenerate>,
    ) -> Result<MethodResult<RaptorTree>, String> {
        let start = Instant::now();
        let size = self.config.chunks_per_summary;
        if size < 2 {
            return Err(format!(
                "chunks_per_summary is {size}, and has to be 2 or more"
            ));
        }
        let embed = |text: &str| embeddings.map(|e| e.embed(text)).transpose();

        let mut seen = HashSet::new();
        let mut nodes = Vec::new();
        for (id, content) in chunks {
            if !seen.insert(id) {
                return Err(format!("there are two chunks called '{id}'"));
            }
            nodes.push(RaptorNode {
                id: id.clone(),
                level: 0,
                content: content.clone(),
                children: Vec::new(),
                embedding: embed(content)?,
            });
        }

        // The nodes to summarise next, by their position.
        let mut top: Vec<usize> = (0..nodes.len()).collect();
        for level in 1..=self.config.max_levels {
            if top.len() < 2 {
                break;
            }
            let mut above = Vec::new();
            for group in groups(&nodes, &top, size) {
                if let [alone] = group[..] {
                    above.push(alone);
                    continue;
                }
                let texts: Vec<&str> = group.iter().map(|&n| nodes[n].content.as_str()).collect();
                let summary = self.summarize_group(&texts, llm)?.result;
                let mut id = format!("raptor-{level}-{}", above.len());
                while seen.contains(&id) {
                    id.push('+');
                }
                above.push(nodes.len());
                nodes.push(RaptorNode {
                    id,
                    level,
                    children: group.iter().map(|&n| nodes[n].id.clone()).collect(),
                    embedding: embed(&summary)?,
                    content: summary,
                });
            }
            top = above;
        }
        Ok(MethodResult::new(RaptorTree { nodes }, start.elapsed()))
    }

    /// Build a summary for a group of chunks. The model is shown all of them,
    /// whole. An empty answer is an error.
    pub fn summarize_group(
        &self,
        chunks: &[&str],
        llm: &dyn LlmGenerate,
    ) -> Result<MethodResult<String>, String> {
        let start = Instant::now();

        let combined = chunks.join("\n\n---\n\n");

        let prompt = format!(
            "Summarize the following text passages, preserving key facts and details:\n\n\
             {}\n\n\
             Summary:",
            combined
        );

        let summary = llm.generate(&prompt, self.config.summary_length)?;
        if summary.trim().is_empty() {
            return Err("the model wrote an empty summary".to_string());
        }

        Ok(MethodResult::new(
            summary.trim().to_string(),
            start.elapsed(),
        ))
    }
}

/// Split `top`, positions in `nodes`, in groups of up to `size`.
fn groups(nodes: &[RaptorNode], top: &[usize], size: usize) -> Vec<Vec<usize>> {
    let mut left = top.to_vec();
    let mut groups = Vec::new();
    while !left.is_empty() {
        let first = left[0];
        if let Some(own) = &nodes[first].embedding {
            let near = |n: &usize| nodes[*n].embedding.as_ref().map_or(0.0, |e| cosine(own, e));
            // Stable: between equals, the one that comes first.
            left[1..].sort_by(|a, b| near(b).total_cmp(&near(a)));
        }
        let rest = left.split_off(size.min(left.len()));
        groups.push(std::mem::replace(&mut left, rest));
        left.sort_unstable();
    }
    groups
}

// ============================================================================
// Helper Functions
// ============================================================================

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!(
            "{}...",
            crate::text_util::truncate_str(s, max_len.saturating_sub(3))
        )
    }
}

// ============================================================================
// Diversity-Aware Retrieval — MMR (v6 Phase 6.2)
// ============================================================================

/// Similarity metric for diversity computation
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DiversityMetric {
    /// TF-IDF cosine similarity
    Cosine,
    /// Jaccard similarity (set intersection / union)
    Jaccard,
    /// Overlap coefficient (intersection / min set size)
    Overlap,
}

/// Configuration for Maximal Marginal Relevance (MMR) reranking
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MmrConfig {
    /// Tradeoff between relevance and diversity (0=max diversity, 1=pure relevance)
    pub lambda: f64,
    /// Number of items to select
    pub top_k: usize,
    /// Which similarity metric to use for diversity
    pub diversity_metric: DiversityMetric,
}

with_setters!(MmrConfig {
    with_lambda -> lambda: f64,
    with_top_k -> top_k: usize,
    with_diversity_metric -> diversity_metric: DiversityMetric,
});

impl Default for MmrConfig {
    fn default() -> Self {
        Self {
            lambda: 0.7,
            top_k: 10,
            diversity_metric: DiversityMetric::Cosine,
        }
    }
}

/// Scorer for MMR-based diversity-aware retrieval
#[derive(Debug)]
pub struct MmrScorer;

impl MmrScorer {
    pub fn new() -> Self {
        Self
    }

    /// Tokenize text into lowercase word set
    fn tokenize_set(text: &str) -> HashSet<String> {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect()
    }

    /// Tokenize text into lowercase word vector
    fn tokenize_vec(text: &str) -> Vec<String> {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect()
    }

    /// Compute similarity between two texts using the specified metric
    pub fn similarity(a: &str, b: &str, metric: &DiversityMetric) -> f64 {
        match metric {
            DiversityMetric::Cosine => Self::cosine_similarity(a, b),
            DiversityMetric::Jaccard => Self::jaccard_similarity(a, b),
            DiversityMetric::Overlap => Self::overlap_similarity(a, b),
        }
    }

    /// TF-IDF cosine similarity
    fn cosine_similarity(a: &str, b: &str) -> f64 {
        let tokens_a = Self::tokenize_vec(a);
        let tokens_b = Self::tokenize_vec(b);

        if tokens_a.is_empty() || tokens_b.is_empty() {
            return 0.0;
        }

        // Compute TF
        let mut tf_a: HashMap<String, f64> = HashMap::new();
        let total_a = tokens_a.len() as f64;
        for t in &tokens_a {
            *tf_a.entry(t.clone()).or_insert(0.0) += 1.0;
        }
        for v in tf_a.values_mut() {
            *v /= total_a;
        }

        let mut tf_b: HashMap<String, f64> = HashMap::new();
        let total_b = tokens_b.len() as f64;
        for t in &tokens_b {
            *tf_b.entry(t.clone()).or_insert(0.0) += 1.0;
        }
        for v in tf_b.values_mut() {
            *v /= total_b;
        }

        // All terms
        let mut all_terms: HashSet<String> = HashSet::new();
        for k in tf_a.keys() {
            all_terms.insert(k.clone());
        }
        for k in tf_b.keys() {
            all_terms.insert(k.clone());
        }

        // IDF over 2 documents
        let num_docs = 2.0_f64;
        let mut idf: HashMap<String, f64> = HashMap::new();
        for term in &all_terms {
            let mut doc_count = 0.0;
            if tf_a.contains_key(term) {
                doc_count += 1.0;
            }
            if tf_b.contains_key(term) {
                doc_count += 1.0;
            }
            idf.insert(term.clone(), (num_docs / doc_count).ln() + 1.0);
        }

        // Cosine similarity
        let mut dot = 0.0;
        let mut norm_a = 0.0;
        let mut norm_b = 0.0;

        for term in &all_terms {
            let wa = tf_a.get(term).unwrap_or(&0.0) * idf.get(term).unwrap_or(&1.0);
            let wb = tf_b.get(term).unwrap_or(&0.0) * idf.get(term).unwrap_or(&1.0);
            dot += wa * wb;
            norm_a += wa * wa;
            norm_b += wb * wb;
        }

        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom == 0.0 {
            0.0
        } else {
            dot / denom
        }
    }

    /// Jaccard similarity: |intersection| / |union|
    fn jaccard_similarity(a: &str, b: &str) -> f64 {
        let set_a = Self::tokenize_set(a);
        let set_b = Self::tokenize_set(b);

        if set_a.is_empty() && set_b.is_empty() {
            return 0.0;
        }

        let intersection = set_a.intersection(&set_b).count() as f64;
        let union = set_a.union(&set_b).count() as f64;

        if union == 0.0 {
            0.0
        } else {
            intersection / union
        }
    }

    /// Overlap coefficient: |intersection| / min(|a|, |b|)
    fn overlap_similarity(a: &str, b: &str) -> f64 {
        let set_a = Self::tokenize_set(a);
        let set_b = Self::tokenize_set(b);

        if set_a.is_empty() || set_b.is_empty() {
            return 0.0;
        }

        let intersection = set_a.intersection(&set_b).count() as f64;
        let min_size = set_a.len().min(set_b.len()) as f64;

        if min_size == 0.0 {
            0.0
        } else {
            intersection / min_size
        }
    }

    /// Compute MMR score: lambda * relevance - (1 - lambda) * max_sim_to_selected
    pub fn mmr_score(relevance: f64, max_sim_to_selected: f64, lambda: f64) -> f64 {
        lambda * relevance - (1.0 - lambda) * max_sim_to_selected
    }
}

/// Diversity-aware retriever using Maximal Marginal Relevance
#[derive(Debug)]
pub struct DiversityRetriever {
    config: MmrConfig,
}

impl DiversityRetriever {
    pub fn new(config: MmrConfig) -> Self {
        Self { config }
    }

    pub fn with_defaults() -> Self {
        Self::new(MmrConfig::default())
    }

    pub fn config(&self) -> &MmrConfig {
        &self.config
    }

    /// Rerank candidates using MMR to balance relevance and diversity
    pub fn rerank(
        &self,
        _query: &str,
        candidates: &[ScoredItem<String>],
    ) -> Vec<ScoredItem<String>> {
        if candidates.is_empty() {
            return Vec::new();
        }

        let top_k = self.config.top_k.min(candidates.len());
        let mut selected: Vec<usize> = Vec::new();
        let mut unselected: HashSet<usize> = (0..candidates.len()).collect();
        let mut result: Vec<ScoredItem<String>> = Vec::new();

        for _ in 0..top_k {
            let mut best_idx = None;
            let mut best_mmr = f64::NEG_INFINITY;

            for &idx in &unselected {
                let relevance = candidates[idx].score as f64;

                // Compute max similarity to any already-selected item
                let max_sim = if selected.is_empty() {
                    0.0
                } else {
                    selected
                        .iter()
                        .map(|&sel_idx| {
                            MmrScorer::similarity(
                                &candidates[idx].item,
                                &candidates[sel_idx].item,
                                &self.config.diversity_metric,
                            )
                        })
                        .fold(f64::NEG_INFINITY, f64::max)
                };

                let mmr = MmrScorer::mmr_score(relevance, max_sim, self.config.lambda);

                if mmr > best_mmr {
                    best_mmr = mmr;
                    best_idx = Some(idx);
                }
            }

            if let Some(idx) = best_idx {
                selected.push(idx);
                unselected.remove(&idx);
                result.push(ScoredItem::new(
                    candidates[idx].item.clone(),
                    best_mmr as f32,
                ));
            }
        }

        result
    }
}

// ============================================================================
// Hierarchical RAG Router (v6 Phase 6.3)
// ============================================================================

/// Query complexity classification for routing
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RouterQueryComplexity {
    Simple,
    Factual,
    MultiHop,
    Analytical,
    Conversational,
}

impl std::fmt::Display for RouterQueryComplexity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RouterQueryComplexity::Simple => write!(f, "simple"),
            RouterQueryComplexity::Factual => write!(f, "factual"),
            RouterQueryComplexity::MultiHop => write!(f, "multi_hop"),
            RouterQueryComplexity::Analytical => write!(f, "analytical"),
            RouterQueryComplexity::Conversational => write!(f, "conversational"),
        }
    }
}

/// Configuration for the hierarchical RAG router
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RouterConfig {
    /// Default retriever to use when no mapping matches
    pub default_retriever: String,
    /// Mapping from complexity name to retriever name
    pub complexity_mapping: HashMap<String, String>,
    /// Fallback retriever when confidence is low
    pub fallback_retriever: Option<String>,
}

with_setters!(RouterConfig {
    with_default_retriever -> default_retriever: String,
    with_complexity_mapping -> complexity_mapping: HashMap<String, String>,
    with_fallback_retriever -> fallback_retriever: Option<String>,
});

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            default_retriever: String::new(),
            complexity_mapping: HashMap::new(),
            fallback_retriever: None,
        }
    }
}

/// A routing decision made by the hierarchical router
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagRoutingDecision {
    /// The original query
    pub query: String,
    /// Classified complexity
    pub complexity: RouterQueryComplexity,
    /// The chosen retriever name
    pub chosen_retriever: String,
    /// Confidence in the classification
    pub confidence: f64,
    /// Fallback retriever if primary fails
    pub fallback: Option<String>,
}

/// Classifies query complexity using heuristics
#[derive(Debug)]
pub struct QueryClassifier;

impl QueryClassifier {
    pub fn new() -> Self {
        Self
    }

    /// Classify a query into a complexity level with confidence
    pub fn classify(&self, query: &str) -> (RouterQueryComplexity, f64) {
        let lower = query.to_lowercase();
        let word_count = query.split_whitespace().count();

        // Conversational: references to prior conversation
        if lower.contains("you said")
            || lower.contains("earlier")
            || lower.contains("remember")
            || lower.contains("we discussed")
            || lower.contains("you mentioned")
        {
            return (RouterQueryComplexity::Conversational, 0.85);
        }

        // Analytical: analysis/evaluation requests
        if lower.contains("analyze")
            || lower.contains("explain why")
            || lower.contains("evaluate")
            || lower.contains("reasoning")
            || lower.contains("implications")
            || lower.contains("assessment")
        {
            return (RouterQueryComplexity::Analytical, 0.80);
        }

        // MultiHop: queries requiring multiple information sources
        if lower.contains("and also")
            || lower.contains("in addition")
            || lower.contains("compared to")
            || lower.contains("relationship between")
            || lower.contains("how does") && lower.contains("relate to")
        {
            return (RouterQueryComplexity::MultiHop, 0.75);
        }

        // Simple: very short queries
        if word_count < 5 {
            return (RouterQueryComplexity::Simple, 0.80);
        }

        // Factual: direct questions
        if lower.contains("how many")
            || lower.contains("what is")
            || lower.contains("when did")
            || lower.contains("when was")
            || lower.contains("where is")
            || lower.contains("who is")
            || lower.contains("which")
            || lower.starts_with("what ")
            || lower.starts_with("when ")
        {
            return (RouterQueryComplexity::Factual, 0.75);
        }

        // Default: Factual with lower confidence
        (RouterQueryComplexity::Factual, 0.50)
    }
}

/// Classifies a query and **names** the retriever that suits it.
///
/// It does not dispatch. [`Self::route`] returns a [`RagRoutingDecision`] whose
/// `chosen_retriever` is a string — `"bm25"`, `"dense"`, `"graph"`, `"raptor"` —
/// and it is the caller who maps that name to something that retrieves. The doc
/// comment here used to say it "directs queries to appropriate retrievers",
/// which described a dispatch that never happened.
///
/// For `"dense"` the crate now ships a retriever to point at:
/// [`crate::rag_pipeline::VectorDbRetrieval`] (feature `rag`), which answers a
/// query embedding from any [`crate::vector_db::VectorDb`] backend.
#[derive(Debug)]
pub struct HierarchicalRouter {
    config: RouterConfig,
    classifier: QueryClassifier,
}

impl HierarchicalRouter {
    pub fn new(config: RouterConfig) -> Self {
        Self {
            config,
            classifier: QueryClassifier::new(),
        }
    }

    /// Create a router with default mappings:
    /// Simple→"bm25", Factual→"dense", MultiHop→"graph", Analytical→"raptor", Conversational→"dense"
    pub fn with_defaults() -> Self {
        let mut mapping = HashMap::new();
        mapping.insert("simple".to_string(), "bm25".to_string());
        mapping.insert("factual".to_string(), "dense".to_string());
        mapping.insert("multi_hop".to_string(), "graph".to_string());
        mapping.insert("analytical".to_string(), "raptor".to_string());
        mapping.insert("conversational".to_string(), "dense".to_string());

        let config = RouterConfig {
            default_retriever: "dense".to_string(),
            complexity_mapping: mapping,
            fallback_retriever: Some("bm25".to_string()),
        };

        Self::new(config)
    }

    pub fn config(&self) -> &RouterConfig {
        &self.config
    }

    /// Route a query to the appropriate retriever
    pub fn route(&self, query: &str) -> RagRoutingDecision {
        let (complexity, confidence) = self.classifier.classify(query);

        let complexity_key = complexity.to_string();

        let chosen_retriever = self
            .config
            .complexity_mapping
            .get(&complexity_key)
            .cloned()
            .unwrap_or_else(|| self.config.default_retriever.clone());

        RagRoutingDecision {
            query: query.to_string(),
            complexity,
            chosen_retriever,
            confidence,
            fallback: self.config.fallback_retriever.clone(),
        }
    }

    /// Update the mapping for a specific complexity level
    pub fn update_mapping(&mut self, complexity: &str, retriever: String) {
        self.config
            .complexity_mapping
            .insert(complexity.to_string(), retriever);
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct MockLlm;
    impl LlmGenerate for MockLlm {
        fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
            Ok("Mock response".to_string())
        }
        fn model_name(&self) -> &str {
            "mock"
        }
    }

    #[test]
    fn test_query_expander_synonyms() {
        let expander = AdvancedQueryExpander::new();
        let synonyms = expander.synonym_expand("What is the ship price?");
        assert!(!synonyms.is_empty());
        assert!(synonyms
            .iter()
            .any(|s| s.contains("cost") || s.contains("vessel")));
    }

    #[test]
    fn test_multi_query_complexity() {
        let decomposer = MultiQueryDecomposer::new();

        let simple = "What is the Aurora?";
        let complex =
            "Compare the Aurora and the Mustang, and tell me which is better for cargo and combat?";

        assert!(decomposer.estimate_complexity(simple) < decomposer.estimate_complexity(complex));
    }

    #[test]
    fn test_rrf_fusion() {
        let fusion = RrfFusion::new();

        let list1 = vec![
            ScoredItem::new("doc1".to_string(), 0.9),
            ScoredItem::new("doc2".to_string(), 0.8),
        ];
        let list2 = vec![
            ScoredItem::new("doc2".to_string(), 0.95),
            ScoredItem::new("doc3".to_string(), 0.7),
        ];

        let result = fusion.fuse_strings(vec![list1, list2]);
        assert!(!result.result.is_empty());

        // doc2 appears in both lists, should have higher combined score
        let doc2 = result.result.iter().find(|i| i.item == "doc2");
        let doc1 = result.result.iter().find(|i| i.item == "doc1");
        assert!(doc2.is_some());
        assert!(doc1.is_some());
    }

    #[test]
    fn test_adaptive_strategy() {
        let selector = AdaptiveStrategySelector::new();

        let keyword_query = "Aurora MR specifications stats";
        let conceptual_query = "How does the quantum drive work?";
        let comparison_query = "Compare Aurora versus Mustang";

        assert_eq!(
            selector.select_heuristic(keyword_query),
            RetrievalStrategy::HybridKeywordHeavy
        );
        assert_eq!(
            selector.select_heuristic(conceptual_query),
            RetrievalStrategy::HybridSemanticHeavy
        );
        assert_eq!(
            selector.select_heuristic(comparison_query),
            RetrievalStrategy::AgenticIterative
        );
    }

    #[test]
    fn test_scored_item() {
        let item = ScoredItem::new("test".to_string(), 0.5);
        assert_eq!(item.score, 0.5);
        assert!(item.metadata.is_empty());

        let mut meta = HashMap::new();
        meta.insert("source".to_string(), "test.md".to_string());
        let item_with_meta = ScoredItem::with_metadata("test".to_string(), 0.5, meta);
        assert_eq!(
            item_with_meta.metadata.get("source"),
            Some(&"test.md".to_string())
        );
    }

    // ========================================================================
    // Diversity-Aware Retrieval (MMR) Tests (v6 Phase 6.2)
    // ========================================================================

    #[test]
    fn test_mmr_config_defaults() {
        let config = MmrConfig::default();
        assert!((config.lambda - 0.7).abs() < f64::EPSILON);
        assert_eq!(config.top_k, 10);
        // Verify it's Cosine
        matches!(config.diversity_metric, DiversityMetric::Cosine);
    }

    #[test]
    fn test_mmr_scorer_cosine_identical() {
        let text = "The quick brown fox jumps over the lazy dog";
        let score = MmrScorer::similarity(text, text, &DiversityMetric::Cosine);
        assert!(
            (score - 1.0).abs() < 0.01,
            "Identical texts should have cosine similarity ~1.0, got {}",
            score
        );
    }

    #[test]
    fn test_mmr_scorer_cosine_different() {
        let a = "Machine learning algorithms process training data";
        let b = "The recipe requires flour sugar and eggs";
        let score = MmrScorer::similarity(a, b, &DiversityMetric::Cosine);
        assert!(
            score < 1.0,
            "Different texts should have cosine similarity < 1.0, got {}",
            score
        );
    }

    #[test]
    fn test_mmr_scorer_jaccard() {
        let a = "the cat sat on the mat";
        let b = "the cat lay on the bed";
        let score = MmrScorer::similarity(a, b, &DiversityMetric::Jaccard);
        // Shared: {the, cat, on} = 3, Union: {the, cat, sat, on, mat, lay, bed} = 7
        assert!(
            score > 0.0 && score < 1.0,
            "Jaccard similarity should be between 0 and 1, got {}",
            score
        );
    }

    #[test]
    fn test_mmr_scorer_overlap() {
        let a = "the cat sat";
        let b = "the cat sat on the mat";
        let score = MmrScorer::similarity(a, b, &DiversityMetric::Overlap);
        // set_a = {the, cat, sat}, set_b = {the, cat, sat, on, mat}
        // intersection = 3, min(3, 5) = 3 => overlap = 1.0
        assert!(
            (score - 1.0).abs() < 0.01,
            "All words of smaller set are in larger set, overlap should be ~1.0, got {}",
            score
        );
    }

    #[test]
    fn test_mmr_score_computation() {
        // lambda * relevance - (1 - lambda) * max_sim
        let score = MmrScorer::mmr_score(0.9, 0.5, 0.7);
        let expected = 0.7 * 0.9 - 0.3 * 0.5;
        assert!(
            (score - expected).abs() < f64::EPSILON,
            "MMR score should be {}, got {}",
            expected,
            score
        );
    }

    #[test]
    fn test_diversity_retriever_rerank_selects_diverse() {
        let retriever = DiversityRetriever::with_defaults();
        let candidates = vec![
            ScoredItem::new("Rust is a systems programming language".to_string(), 0.9),
            ScoredItem::new("Rust provides memory safety guarantees".to_string(), 0.85),
            ScoredItem::new("Python is great for data science".to_string(), 0.8),
            ScoredItem::new("Rust compiles to native code".to_string(), 0.75),
        ];
        let result = retriever.rerank("programming languages", &candidates);
        assert!(!result.is_empty(), "Should return reranked results");
        // The diverse item (Python) should appear somewhere in the results
        let has_python = result.iter().any(|r| r.item.contains("Python"));
        assert!(has_python, "Diverse item should be included in results");
    }

    #[test]
    fn test_diversity_retriever_respects_top_k() {
        let mut config = MmrConfig::default();
        config.top_k = 2;
        let retriever = DiversityRetriever::new(config);
        let candidates = vec![
            ScoredItem::new("doc1".to_string(), 0.9),
            ScoredItem::new("doc2".to_string(), 0.8),
            ScoredItem::new("doc3".to_string(), 0.7),
            ScoredItem::new("doc4".to_string(), 0.6),
        ];
        let result = retriever.rerank("query", &candidates);
        assert_eq!(result.len(), 2, "Should return exactly top_k items");
    }

    #[test]
    fn test_diversity_retriever_lambda_one_pure_relevance() {
        let mut config = MmrConfig::default();
        config.lambda = 1.0;
        config.top_k = 3;
        let retriever = DiversityRetriever::new(config);
        let candidates = vec![
            ScoredItem::new("highest relevance".to_string(), 0.95),
            ScoredItem::new("medium relevance".to_string(), 0.80),
            ScoredItem::new("lower relevance".to_string(), 0.65),
        ];
        let result = retriever.rerank("query", &candidates);
        assert_eq!(result.len(), 3);
        // With lambda=1.0, first item should be the most relevant
        assert!(
            result[0].item.contains("highest"),
            "Lambda=1.0 should select by pure relevance first"
        );
    }

    #[test]
    fn test_diversity_retriever_lambda_zero_max_diversity() {
        let mut config = MmrConfig::default();
        config.lambda = 0.0;
        config.top_k = 3;
        let retriever = DiversityRetriever::new(config);
        let candidates = vec![
            ScoredItem::new("Rust programming language systems".to_string(), 0.9),
            ScoredItem::new("Rust programming language safety".to_string(), 0.85),
            ScoredItem::new("Python data science machine learning".to_string(), 0.5),
        ];
        let result = retriever.rerank("programming", &candidates);
        assert_eq!(result.len(), 3);
        // With lambda=0.0, diversity is maximized — the dissimilar Python item
        // should appear early (second position) since it's most diverse from any Rust item
    }

    #[test]
    fn test_diversity_metric_all_variants() {
        let variants = [
            DiversityMetric::Cosine,
            DiversityMetric::Jaccard,
            DiversityMetric::Overlap,
        ];
        assert_eq!(variants.len(), 3, "Should have 3 diversity metric variants");
    }

    // ========================================================================
    // Hierarchical RAG Router Tests (v6 Phase 6.3)
    // ========================================================================

    #[test]
    fn test_router_query_complexity_all_variants() {
        let variants = [
            RouterQueryComplexity::Simple,
            RouterQueryComplexity::Factual,
            RouterQueryComplexity::MultiHop,
            RouterQueryComplexity::Analytical,
            RouterQueryComplexity::Conversational,
        ];
        assert_eq!(variants.len(), 5, "Should have 5 complexity variants");
        assert_eq!(RouterQueryComplexity::Simple, RouterQueryComplexity::Simple);
        assert_ne!(
            RouterQueryComplexity::Simple,
            RouterQueryComplexity::Factual
        );
    }

    #[test]
    fn test_query_classifier_simple() {
        let classifier = QueryClassifier::new();
        let (complexity, confidence) = classifier.classify("hello world");
        assert_eq!(complexity, RouterQueryComplexity::Simple);
        assert!(confidence > 0.5);
    }

    #[test]
    fn test_query_classifier_factual() {
        let classifier = QueryClassifier::new();
        let (complexity, _confidence) =
            classifier.classify("What is the capital of France and its population?");
        assert_eq!(complexity, RouterQueryComplexity::Factual);
    }

    #[test]
    fn test_query_classifier_multi_hop() {
        let classifier = QueryClassifier::new();
        let (complexity, _confidence) =
            classifier.classify("How does the economic model compared to the political system");
        assert_eq!(complexity, RouterQueryComplexity::MultiHop);
    }

    #[test]
    fn test_query_classifier_analytical() {
        let classifier = QueryClassifier::new();
        let (complexity, _confidence) =
            classifier.classify("Analyze the implications of this policy change");
        assert_eq!(complexity, RouterQueryComplexity::Analytical);
    }

    #[test]
    fn test_query_classifier_conversational() {
        let classifier = QueryClassifier::new();
        let (complexity, _confidence) =
            classifier.classify("You said earlier that the system was fast");
        assert_eq!(complexity, RouterQueryComplexity::Conversational);
    }

    #[test]
    fn test_hierarchical_router_with_defaults() {
        let router = HierarchicalRouter::with_defaults();
        let config = router.config();
        assert_eq!(config.default_retriever, "dense");
        assert!(config.complexity_mapping.contains_key("simple"));
        assert!(config.complexity_mapping.contains_key("factual"));
        assert!(config.complexity_mapping.contains_key("multi_hop"));
        assert!(config.complexity_mapping.contains_key("analytical"));
        assert!(config.complexity_mapping.contains_key("conversational"));
        assert_eq!(config.fallback_retriever, Some("bm25".to_string()));
    }

    #[test]
    fn test_hierarchical_router_route_simple() {
        let router = HierarchicalRouter::with_defaults();
        let decision = router.route("ship price");
        assert_eq!(decision.complexity, RouterQueryComplexity::Simple);
        assert_eq!(decision.chosen_retriever, "bm25");
    }

    #[test]
    fn test_hierarchical_router_route_analytical() {
        let router = HierarchicalRouter::with_defaults();
        let decision = router
            .route("Analyze the performance characteristics and explain why the system degrades");
        assert_eq!(decision.complexity, RouterQueryComplexity::Analytical);
        assert_eq!(decision.chosen_retriever, "raptor");
    }

    #[test]
    fn test_rag_routing_decision_construction() {
        let decision = RagRoutingDecision {
            query: "test query".to_string(),
            complexity: RouterQueryComplexity::Factual,
            chosen_retriever: "dense".to_string(),
            confidence: 0.85,
            fallback: Some("bm25".to_string()),
        };
        assert_eq!(decision.query, "test query");
        assert_eq!(decision.complexity, RouterQueryComplexity::Factual);
        assert_eq!(decision.chosen_retriever, "dense");
        assert!((decision.confidence - 0.85).abs() < f64::EPSILON);
        assert_eq!(decision.fallback, Some("bm25".to_string()));
    }

    #[test]
    fn test_router_config_construction() {
        let mut mapping = HashMap::new();
        mapping.insert("simple".to_string(), "keyword".to_string());
        let config = RouterConfig {
            default_retriever: "dense".to_string(),
            complexity_mapping: mapping,
            fallback_retriever: None,
        };
        assert_eq!(config.default_retriever, "dense");
        assert!(config.complexity_mapping.contains_key("simple"));
        assert!(config.fallback_retriever.is_none());
    }

    #[test]
    fn test_hierarchical_router_update_mapping() {
        let mut router = HierarchicalRouter::with_defaults();
        router.update_mapping("simple", "custom_retriever".to_string());
        let config = router.config();
        assert_eq!(
            config.complexity_mapping.get("simple"),
            Some(&"custom_retriever".to_string())
        );
    }

    #[test]
    fn test_diversity_retriever_empty_candidates() {
        let retriever = DiversityRetriever::with_defaults();
        let result = retriever.rerank("query", &[]);
        assert!(
            result.is_empty(),
            "Empty candidates should return empty results"
        );
    }

    // ========================================================================
    // v8 Phase 4.2 — Extended rag_methods test coverage
    // ========================================================================

    // --- Configurable Mock LLM for controlling responses ---

    struct ConfigurableMockLlm {
        response: String,
    }

    impl ConfigurableMockLlm {
        fn new(response: &str) -> Self {
            Self {
                response: response.to_string(),
            }
        }
    }

    impl LlmGenerate for ConfigurableMockLlm {
        fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
            Ok(self.response.clone())
        }
        fn model_name(&self) -> &str {
            "configurable-mock"
        }
    }

    // --- Mock LLM that returns an error ---

    struct ErrorMockLlm;

    impl LlmGenerate for ErrorMockLlm {
        fn generate(&self, _prompt: &str, _max_tokens: usize) -> Result<String, String> {
            Err("LLM unavailable".to_string())
        }
        fn model_name(&self) -> &str {
            "error-mock"
        }
    }

    // --- Mock embedding generator ---

    struct MockEmbedder {
        dim: usize,
    }

    impl MockEmbedder {
        fn new(dim: usize) -> Self {
            Self { dim }
        }
    }

    impl EmbeddingGenerate for MockEmbedder {
        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            // Deterministic embedding based on text length
            let base = text.len() as f32 / 100.0;
            Ok((0..self.dim).map(|i| base + i as f32 * 0.01).collect())
        }
        fn dimension(&self) -> usize {
            self.dim
        }
    }

    // --- Mock cross-encoder ---

    struct MockCrossEncoder;

    impl CrossEncoderScore for MockCrossEncoder {
        fn score_pair(&self, _query: &str, document: &str) -> Result<f32, String> {
            // Score based on document length (longer = higher for test determinism)
            Ok((document.len() as f32 / 100.0).min(1.0))
        }
    }

    // --- HydeGenerator tests ---

    #[test]
    fn test_hyde_generator_default_config() {
        let hyde = HydeGenerator::new();
        assert_eq!(hyde.config.target_length, 200);
        assert_eq!(hyde.config.num_hypotheticals, 1);
        assert!(hyde.config.prompt_template.is_none());
    }

    #[test]
    fn test_hyde_generator_custom_config() {
        let config = HydeConfig {
            target_length: 500,
            num_hypotheticals: 3,
            prompt_template: Some("Custom: {query}".to_string()),
        };
        let hyde = HydeGenerator::with_config(config);
        assert_eq!(hyde.config.target_length, 500);
        assert_eq!(hyde.config.num_hypotheticals, 3);
        assert!(hyde.config.prompt_template.is_some());
    }

    #[test]
    fn test_hyde_generate_single_hypothetical() {
        let hyde = HydeGenerator::new();
        let llm = ConfigurableMockLlm::new(
            "The Aurora MR is a single-seat starter ship manufactured by RSI.",
        );
        let result = hyde.generate("What is the Aurora MR?", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("generate should succeed");
        assert_eq!(method_result.result.len(), 1);
        assert!(method_result.result[0].contains("Aurora MR"));
        assert_eq!(
            method_result.details.get("num_generated"),
            Some(&"1".to_string())
        );
    }

    #[test]
    fn test_hyde_generate_multiple_hypotheticals() {
        let config = HydeConfig {
            target_length: 100,
            num_hypotheticals: 3,
            prompt_template: None,
        };
        let hyde = HydeGenerator::with_config(config);
        let llm = ConfigurableMockLlm::new("A hypothetical answer document.");
        let result = hyde.generate("test query", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("generate should succeed");
        assert_eq!(method_result.result.len(), 3);
    }

    #[test]
    fn test_hyde_generate_with_embedding() {
        let hyde = HydeGenerator::new();
        let llm = ConfigurableMockLlm::new("The Aurora MR has a top speed of 210 m/s.");
        let embedder = MockEmbedder::new(128);
        let result = hyde.generate_with_embedding("Aurora MR speed", &llm, &embedder);
        assert!(result.is_ok());
        let method_result = result.expect("generate_with_embedding should succeed");
        let (doc, embedding) = &method_result.result;
        assert!(doc.contains("Aurora MR"));
        assert_eq!(embedding.len(), 128);
        assert!(method_result.details.contains_key("doc_length"));
    }

    #[test]
    fn test_hyde_generate_error_propagation() {
        let hyde = HydeGenerator::new();
        let llm = ErrorMockLlm;
        let result = hyde.generate("test query", &llm);
        assert!(result.is_err());
        assert_eq!(result.err(), Some("LLM unavailable".to_string()));
    }

    /// Answers with a fixed ranking and remembers the prompt it was given.
    #[derive(Default)]
    struct RecordingLlm {
        prompts: std::sync::Mutex<Vec<String>>,
    }
    impl RecordingLlm {
        fn last_prompt(&self) -> String {
            self.prompts
                .lock()
                .ok()
                .and_then(|p| p.last().cloned())
                .unwrap_or_default()
        }
    }
    impl LlmGenerate for RecordingLlm {
        fn generate(&self, prompt: &str, _max_tokens: usize) -> Result<String, String> {
            if let Ok(mut p) = self.prompts.lock() {
                p.push(prompt.to_string());
            }
            Ok("1".to_string())
        }
        fn model_name(&self) -> &str {
            "recording"
        }
    }
    // --- LlmReranker tests ---

    #[test]
    fn test_llm_reranker_default_config() {
        let reranker = LlmReranker::new();
        assert_eq!(reranker.config.max_chunks, 10);
        assert_eq!(reranker.config.chunk_preview_length, 300);
        assert!(reranker.config.prompt_template.is_none());
    }

    #[test]
    fn test_llm_reranker_empty_items() {
        let reranker = LlmReranker::new();
        let llm = MockLlm;
        let result = reranker.rerank("query", Vec::<ScoredItem<String>>::new(), &llm);
        assert!(result.is_ok());
        let method_result = result.expect("rerank should succeed");
        assert!(method_result.result.is_empty());
    }

    #[test]
    fn test_llm_reranker_reorders_by_llm_ranking() {
        let reranker = LlmReranker::new();
        // LLM returns "3,1,2" — item 3 is most relevant, then 1, then 2
        let llm = ConfigurableMockLlm::new("3, 1, 2");
        let items = vec![
            ScoredItem::new("First document about Rust".to_string(), 0.9),
            ScoredItem::new("Second document about Python".to_string(), 0.8),
            ScoredItem::new("Third document about Aurora MR".to_string(), 0.7),
        ];
        let result = reranker.rerank("Aurora MR", items, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("rerank should succeed");
        assert_eq!(method_result.result.len(), 3);
        // First item should be the one ranked #3 originally (Aurora MR)
        assert!(method_result.result[0].item.contains("Aurora MR"));

        // It used to assert `result[0].score > result[1].score` -- which was
        // only true because the score WAS the position. That assertion pinned
        // the defect: relevance overwritten by rank, so anything the retrieval
        // stages had worked out, and any scale error among them, vanished here.
        //
        // The property now is the opposite: the order is the model's, the
        // scores are still retrieval's.
        assert!(
            (method_result.result[0].score - 0.7).abs() < f32::EPSILON,
            "the third document kept its own relevance, got {}",
            method_result.result[0].score
        );
        assert!(
            (method_result.result[1].score - 0.9).abs() < f32::EPSILON,
            "the first document kept its own relevance, got {}",
            method_result.result[1].score
        );
    }

    #[test]
    fn test_llm_reranker_handles_invalid_ranking() {
        let reranker = LlmReranker::new();
        // LLM returns gibberish — no valid rankings
        let llm = ConfigurableMockLlm::new("I cannot rank these documents");
        let items = vec![
            ScoredItem::new("doc A".to_string(), 0.9),
            ScoredItem::new("doc B".to_string(), 0.8),
        ];
        let result = reranker.rerank("query", items, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("rerank should succeed even with bad ranking");
        assert_eq!(method_result.result.len(), 2);

        // This used to assert that every score had become 0.1 -- the sentinel,
        // which is also this library's default `min_relevance_score`. So the
        // test certified that an unusable answer flattened the whole list onto
        // the exact edge of the filter that runs next. Nudge that floor up and
        // a garbled reply empties the context.
        //
        // Nothing was ranked, so nothing should have changed.
        assert!(
            (method_result.result[0].score - 0.9).abs() < f32::EPSILON,
            "score was rewritten by a ranking that never happened: {}",
            method_result.result[0].score
        );
        assert!((method_result.result[1].score - 0.8).abs() < f32::EPSILON);
        assert_eq!(method_result.result[0].item, "doc A", "order was disturbed");

        // And it has to SAY it did nothing, or the caller cannot tell this
        // apart from a successful rerank.
        assert!(
            method_result
                .details
                .get("note")
                .is_some_and(|n| n.contains("no usable ranking")),
            "an unusable answer passed as success: {:?}",
            method_result.details
        );
    }

    #[test]
    fn a_custom_prompt_template_reaches_the_model() {
        // It was the only config in this file that declared a template and
        // never read it, while its three siblings all honour theirs. A public
        // field that does nothing is a promise the caller cannot test.
        let reranker = LlmReranker::with_config(LlmRerankerConfig {
            prompt_template: Some("Order these for: {query}".to_string()),
            ..LlmRerankerConfig::default()
        });
        let llm = RecordingLlm::default();
        let items = vec![ScoredItem::new("doc".to_string(), 0.5)];
        reranker
            .rerank("boat engines", items, &llm)
            .expect("rerank should succeed");

        let prompt = llm.last_prompt();
        assert!(
            prompt.contains("Order these for: boat engines"),
            "the template never reached the model: {prompt}"
        );
        assert!(
            !prompt.contains("Rank these text passages"),
            "the default instruction was sent as well: {prompt}"
        );
        // The passages still have to be there, or there is nothing to rank.
        assert!(
            prompt.contains("1. doc"),
            "no passages in the prompt: {prompt}"
        );
    }

    #[test]
    fn a_list_longer_than_the_prompt_cap_is_reordered_not_trimmed() {
        // The third defect of this method, and the one no test covered: it
        // built its answer from `items.iter().take(max_chunks)` only, so a
        // caller who passed 30 items to a method called "rerank" got 10 back.
        // Not deprioritised -- gone, with nothing in the result saying so.
        let reranker = LlmReranker::new();
        assert_eq!(
            LlmRerankerConfig::default().max_chunks,
            10,
            "this test is written against a cap of 10"
        );
        let llm = ConfigurableMockLlm::new("2,1");
        let items: Vec<ScoredItem<String>> = (0..30)
            .map(|i| ScoredItem::new(format!("doc {i}"), 0.9 - (i as f32) * 0.01))
            .collect();

        let out = reranker
            .rerank("query", items.clone(), &llm)
            .expect("rerank should succeed");

        assert_eq!(out.result.len(), 30, "twenty items were thrown away");
        // The two the model placed come first, in its order.
        assert_eq!(out.result[0].item, "doc 1");
        assert_eq!(out.result[1].item, "doc 0");
        // And everything else keeps its own order and its own score.
        assert_eq!(out.result[2].item, "doc 2");
        assert!(
            (out.result[29].score - items[29].score).abs() < f32::EPSILON,
            "the tail was rescored"
        );
        // Said out loud, because a partial ranking is not a full one.
        assert!(
            out.details.get("note").is_some(),
            "placed 2 of 30 and reported nothing: {:?}",
            out.details
        );
    }

    #[test]
    fn test_llm_reranker_error_propagation() {
        let reranker = LlmReranker::new();
        let llm = ErrorMockLlm;
        let items = vec![ScoredItem::new("doc".to_string(), 0.5)];
        let result = reranker.rerank("query", items, &llm);
        assert!(result.is_err());
    }

    // --- ContextualCompressor tests ---

    #[test]
    fn test_contextual_compressor_default_config() {
        let compressor = ContextualCompressor::new();
        assert_eq!(compressor.config.target_tokens, 150);
        assert_eq!(compressor.config.min_tokens, 30);
        assert!(compressor.config.prompt_template.is_none());
    }

    #[test]
    fn test_contextual_compressor_compress() {
        let compressor = ContextualCompressor::new();
        // Return a compressed version that's still long enough (> min_tokens * 4 chars)
        let compressed_text = "The Aurora MR is manufactured by RSI and has a top speed of 210 m/s with a cargo capacity of 3 SCU. It features twin laser cannons for defense.";
        let llm = ConfigurableMockLlm::new(compressed_text);
        let original = "The Aurora MR is a versatile single-seat spacecraft manufactured by Roberts Space Industries. It was designed as an introductory ship. The Aurora MR has a top speed of 210 m/s and a cargo capacity of 3 SCU. It features twin laser cannons. Additional irrelevant text about unrelated topics goes here to pad the original.";
        let result = compressor.compress("Aurora MR specs", original, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("compress should succeed");
        assert!(method_result.result.contains("Aurora MR"));
        assert!(method_result.details.contains_key("compression_ratio"));
    }

    #[test]
    fn test_contextual_compressor_too_short_returns_original() {
        let compressor = ContextualCompressor::new();
        // Return a very short response (< min_tokens * 4 chars = 30 * 4 = 120 chars)
        let llm = ConfigurableMockLlm::new("Short");
        let original = "This is the original long document content that should be returned when compression is too aggressive.";
        let result = compressor.compress("query", original, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("compress should succeed");
        // Should return original because compressed output is too short
        assert_eq!(method_result.result, original);
        assert_eq!(
            method_result.details.get("compression_skipped"),
            Some(&"output_too_short".to_string())
        );
    }

    #[test]
    fn test_contextual_compressor_batch() {
        let compressor = ContextualCompressor::new();
        let llm = ConfigurableMockLlm::new(
            "Compressed content that is long enough to pass the minimum token threshold for this test case scenario.",
        );
        let contents = vec![
            "First document about Rust programming language with lots of details.".to_string(),
            "Second document about Python scripting with extensive information.".to_string(),
        ];
        let result = compressor.compress_batch("programming languages", &contents, &llm);
        assert!(result.is_ok());
        let batch_results = result.expect("batch compress should succeed");
        assert_eq!(batch_results.len(), 2);
    }

    // --- SelfRagEvaluator tests ---

    #[test]
    fn test_self_rag_evaluator_default_config() {
        let evaluator = SelfRagEvaluator::new();
        assert!((evaluator.config.confidence_threshold - 0.6).abs() < f32::EPSILON);
        assert_eq!(evaluator.config.context_preview_length, 1000);
    }

    #[test]
    fn test_self_rag_evaluator_accept_action() {
        let evaluator = SelfRagEvaluator::new();
        // YES with high confidence => UseAsIs
        let llm = ConfigurableMockLlm::new("YES|85|Contains specific ship specifications");
        let result = evaluator.evaluate(
            "Aurora MR speed?",
            "The Aurora MR has a top speed of 210 m/s.",
            &llm,
        );
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(method_result.result.is_sufficient);
        assert!((method_result.result.confidence - 0.85).abs() < f32::EPSILON);
        assert!(matches!(
            method_result.result.suggested_action,
            SelfReflectionAction::UseAsIs
        ));
        assert!(method_result.result.reason.is_some());
    }

    #[test]
    fn test_self_rag_evaluator_expand_search_action() {
        let evaluator = SelfRagEvaluator::new();
        // NO with very low confidence => ExpandSearch
        let llm = ConfigurableMockLlm::new("NO|15|No relevant information found");
        let result = evaluator.evaluate(
            "quantum drive theory?",
            "Unrelated text about cooking.",
            &llm,
        );
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(!method_result.result.is_sufficient);
        assert!((method_result.result.confidence - 0.15).abs() < f32::EPSILON);
        assert!(matches!(
            method_result.result.suggested_action,
            SelfReflectionAction::ExpandSearch
        ));
    }

    #[test]
    fn test_self_rag_evaluator_seek_more_context_action() {
        let evaluator = SelfRagEvaluator::new();
        // NO with moderate confidence (0.3 <= c < 0.6) => SeekMoreContext
        let llm = ConfigurableMockLlm::new("NO|45|Partial information available");
        let result = evaluator.evaluate("Aurora MR cargo?", "The Aurora is a ship by RSI.", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(!method_result.result.is_sufficient);
        assert!(matches!(
            method_result.result.suggested_action,
            SelfReflectionAction::SeekMoreContext
        ));
    }

    #[test]
    fn test_self_rag_evaluator_refine_query_action() {
        let evaluator = SelfRagEvaluator::new();
        // NO with high confidence (>= threshold 0.6) => RefineQuery (else branch)
        let llm = ConfigurableMockLlm::new("NO|65|Context is related but query needs refinement");
        let result = evaluator.evaluate("query", "some context", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(!method_result.result.is_sufficient);
        assert!(matches!(
            method_result.result.suggested_action,
            SelfReflectionAction::RefineQuery
        ));
    }

    // --- CragEvaluator tests ---

    #[test]
    fn test_crag_evaluator_default_config() {
        let evaluator = CragEvaluator::new();
        assert!((evaluator.config.correct_threshold - 0.7).abs() < f32::EPSILON);
        assert!((evaluator.config.ambiguous_threshold - 0.4).abs() < f32::EPSILON);
    }

    #[test]
    fn test_crag_evaluator_correct_action() {
        let evaluator = CragEvaluator::new();
        // High score => Correct
        let llm =
            ConfigurableMockLlm::new("85|Documents contain comprehensive relevant information");
        let docs = vec!["The Aurora MR has a top speed of 210 m/s."];
        let result = evaluator.evaluate("Aurora MR speed?", &docs, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(method_result.result.quality_score >= 0.7);
        assert!(matches!(method_result.result.action, CragAction::Correct));
        assert!(method_result.result.reason.is_some());
    }

    #[test]
    fn test_crag_evaluator_ambiguous_action() {
        let evaluator = CragEvaluator::new();
        // Medium score (0.4 <= s < 0.7) => Ambiguous
        let llm = ConfigurableMockLlm::new("55|Partially relevant but missing key details");
        let docs = vec!["The Aurora is a ship."];
        let result = evaluator.evaluate("Aurora MR cargo capacity?", &docs, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(matches!(method_result.result.action, CragAction::Ambiguous));
    }

    #[test]
    fn test_crag_evaluator_incorrect_action() {
        let evaluator = CragEvaluator::new();
        // Low score (< 0.4) => Incorrect
        let llm = ConfigurableMockLlm::new("20|Documents are completely unrelated");
        let docs = vec!["Recipe for chocolate cake."];
        let result = evaluator.evaluate("Aurora MR weapons?", &docs, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        assert!(method_result.result.quality_score < 0.4);
        assert!(matches!(method_result.result.action, CragAction::Incorrect));
    }

    #[test]
    fn test_crag_evaluator_unparseable_response() {
        let evaluator = CragEvaluator::new();
        // Response that cannot be parsed as a number => defaults to 0.5
        let llm = ConfigurableMockLlm::new("I cannot assess this");
        let docs = vec!["Some document."];
        let result = evaluator.evaluate("query", &docs, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("evaluate should succeed");
        // Default quality_score is 0.5, which falls in Ambiguous range (0.4..0.7)
        assert!((method_result.result.quality_score - 0.5).abs() < f32::EPSILON);
        assert!(matches!(method_result.result.action, CragAction::Ambiguous));
    }

    // --- GraphRagRetriever tests ---

    #[test]
    fn test_graph_rag_retriever_extract_entities() {
        let config = GraphRagConfig {
            max_depth: 2,
            max_entities: 10,
            entity_types: vec!["PRODUCT".to_string(), "ORGANIZATION".to_string()],
        };
        let retriever = GraphRagRetriever::new(config);
        let llm = ConfigurableMockLlm::new(
            "PRODUCT: Aurora MR\nORGANIZATION: Roberts Space Industries\nPRODUCT: Mustang Alpha",
        );
        let result = retriever.extract_entities(
            "The Aurora MR by RSI competes with the Mustang Alpha.",
            &llm,
        );
        assert!(result.is_ok());
        let method_result = result.expect("extract_entities should succeed");
        assert_eq!(method_result.result.len(), 3);
        assert_eq!(method_result.result[0].name, "Aurora MR");
        assert_eq!(method_result.result[0].entity_type, "PRODUCT");
        assert_eq!(method_result.result[1].name, "Roberts Space Industries");
        assert_eq!(method_result.result[1].entity_type, "ORGANIZATION");
    }

    #[test]
    fn test_graph_rag_retriever_empty_entity_types_uses_defaults() {
        let config = GraphRagConfig {
            max_depth: 1,
            max_entities: 5,
            entity_types: vec![],
        };
        let retriever = GraphRagRetriever::new(config);
        let llm = ConfigurableMockLlm::new("PERSON: John Doe");
        let result = retriever.extract_entities("John Doe works at Acme Corp.", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("extract_entities should succeed");
        assert_eq!(method_result.result.len(), 1);
        assert_eq!(method_result.result[0].entity_type, "PERSON");
    }

    #[test]
    fn test_graph_rag_retriever_max_entities_limit() {
        let config = GraphRagConfig {
            max_depth: 1,
            max_entities: 2,
            entity_types: vec![],
        };
        let retriever = GraphRagRetriever::new(config);
        let llm =
            ConfigurableMockLlm::new("PERSON: Alice\nPERSON: Bob\nPERSON: Charlie\nPERSON: Dave");
        let result = retriever.extract_entities("Alice, Bob, Charlie, Dave met.", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("extract_entities should succeed");
        // Should be limited to max_entities = 2
        assert_eq!(method_result.result.len(), 2);
    }

    #[test]
    fn test_graph_rag_retriever_malformed_response() {
        let config = GraphRagConfig {
            max_depth: 1,
            max_entities: 10,
            entity_types: vec![],
        };
        let retriever = GraphRagRetriever::new(config);
        // Response without colon separators — should yield no entities
        let llm = ConfigurableMockLlm::new("No entities found in this text");
        let result = retriever.extract_entities("some text", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("extract_entities should succeed");
        // "No entities found in this text" has no colon-separated TYPE: name pattern
        // Actually: "No entities found in this text" -> split on ':' yields ["No entities found in this text"]
        // which is len 1, so the filter_map returns None. Good.
        assert!(method_result.result.is_empty());
    }

    // --- RaptorRetriever tests ---

    #[test]
    fn test_raptor_retriever_default_config() {
        let config = RaptorConfig::default();
        assert_eq!(config.max_levels, 3);
        assert_eq!(config.chunks_per_summary, 5);
        assert_eq!(config.summary_length, 200);
    }

    #[test]
    fn test_raptor_retriever_summarize_group() {
        let config = RaptorConfig::default();
        let retriever = RaptorRetriever::new(config);
        let llm = ConfigurableMockLlm::new(
            "The Aurora MR is an entry-level ship by RSI with basic combat and cargo capabilities.",
        );
        let chunks = vec![
            "The Aurora MR is manufactured by RSI.",
            "It has a top speed of 210 m/s.",
            "Cargo capacity is 3 SCU.",
        ];
        let result = retriever.summarize_group(&chunks, &llm);
        assert!(result.is_ok());
        let method_result = result.expect("summarize_group should succeed");
        assert!(method_result.result.contains("Aurora MR"));
    }

    /// Writes, as the summary, the first word of each passage it is shown.
    struct FirstWords;
    impl LlmGenerate for FirstWords {
        fn generate(&self, prompt: &str, _: usize) -> Result<String, String> {
            let passages = prompt.split("\n\n").filter(|p| p.starts_with('#'));
            let firsts = passages.filter_map(|p| p.split_whitespace().next());
            Ok(firsts.collect::<Vec<_>>().join(""))
        }
        fn model_name(&self) -> &str {
            "first-words"
        }
    }

    /// One dimension per letter that matters.
    struct Letters;
    impl EmbeddingGenerate for Letters {
        fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let count = |c: char| text.matches(c).count() as f32;
            Ok(vec![count('x'), count('y'), count('#')])
        }
        fn dimension(&self) -> usize {
            3
        }
    }

    fn corpus(texts: &[&str]) -> Vec<(String, String)> {
        let numbered = texts.iter().enumerate();
        numbered
            .map(|(i, t)| (format!("c{i}"), t.to_string()))
            .collect()
    }

    fn pairs(max_levels: usize) -> RaptorRetriever {
        RaptorRetriever::new(RaptorConfig {
            max_levels,
            chunks_per_summary: 2,
            summary_length: 50,
        })
    }

    #[test]
    fn a_raptor_tree_reaches_one_root_that_covers_every_chunk() {
        let chunks = corpus(&["#a one", "#b two", "#c three", "#d four", "#e five"]);
        let tree = pairs(9).build(&chunks, &FirstWords, None).unwrap().result;
        let shape: Vec<(usize, &str)> = tree.nodes()[5..]
            .iter()
            .map(|n| (n.level, n.content.as_str()))
            .collect();
        // The fifth chunk is alone twice, and goes up as it is.
        assert_eq!(
            shape,
            [(1, "#a#b"), (1, "#c#d"), (2, "#a#b#c#d"), (3, "#a#b#c#d#e")]
        );
        assert_eq!(tree.height(), 3);
        let root = tree.nodes().last().unwrap();
        assert_eq!(root.children[1], "c4");
        assert_eq!(tree.node(&root.children[0]).unwrap().level, 2);

        let low = pairs(1).build(&chunks, &FirstWords, None).unwrap().result;
        assert_eq!(low.height(), 1);
        assert!(tree.is_built_from(&chunks) && !tree.is_built_from(&chunks[1..]));
    }

    #[test]
    fn a_raptor_group_is_of_the_alike_when_there_are_embeddings() {
        let chunks = corpus(&["#1 xx", "#2 yy", "#3 xx", "#4 yy"]);
        let tree = pairs(1)
            .build(&chunks, &FirstWords, Some(&Letters))
            .unwrap()
            .result;
        assert_eq!(tree.nodes()[4].children, ["c0", "c2"]);
        assert_eq!(tree.nodes()[5].children, ["c1", "c3"]);
        assert!(
            tree.search("", Some(&[1.0, 0.0]), 1).is_err(),
            "another model"
        );
        let best = tree.search("", Some(&[0.0, 1.0, 0.0]), 1).unwrap();
        assert_eq!(best[0].0.id, "c1");
    }

    #[test]
    fn a_raptor_tree_is_searched_at_every_level() {
        let chunks = corpus(&["#red the apple", "#green the pear", "#blue the sky"]);
        let retriever = pairs(9);
        let tree = retriever.build(&chunks, &FirstWords, None).unwrap().result;
        let best = |query: &str| {
            let found = tree.search(query, None, 1).unwrap();
            found.first().map(|(n, score)| (n.level, *score))
        };
        assert_eq!(best("apple"), Some((0, 1.0)));
        assert_eq!(best("red green blue"), Some((2, 1.0)));
        assert_eq!(best("nothing"), None);
        assert!(tree.search("x", Some(&[1.0]), 1).is_err(), "no embeddings");

        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("tree.json");
        tree.save(&path).unwrap();
        let again = RaptorTree::load(&path).unwrap();
        assert_eq!(again.nodes().len(), tree.nodes().len());
        assert!(again.is_built_from(&chunks));
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_raptor_tree_is_whole_or_it_is_not() {
        let chunks = corpus(&["#a", "#b"]);
        let mute = ConfigurableMockLlm::new("  ");
        assert!(pairs(1).build(&chunks, &mute, None).is_err());
        let twice = vec![chunks[0].clone(), chunks[0].clone()];
        assert!(pairs(1).build(&twice, &FirstWords, None).is_err());
        let config = RaptorConfig::default().with_chunks_per_summary(1);
        let alone = RaptorRetriever::new(config);
        assert!(alone.build(&chunks, &FirstWords, None).is_err());
        // The model sees the end of a long group too.
        let long = corpus(&[&format!("#a {}", "z".repeat(5000)), "#b"]);
        let tree = pairs(1).build(&long, &FirstWords, None).unwrap().result;
        assert_eq!(tree.nodes()[2].content, "#a#b");
    }

    #[test]
    fn test_raptor_retriever_summarize_single_chunk() {
        let config = RaptorConfig {
            max_levels: 2,
            chunks_per_summary: 3,
            summary_length: 100,
        };
        let retriever = RaptorRetriever::new(config);
        let llm = ConfigurableMockLlm::new("Summary of single chunk.");
        let chunks = vec!["Only one chunk of text here."];
        let result = retriever.summarize_group(&chunks, &llm);
        assert!(result.is_ok());
    }

    // --- AdaptiveStrategySelector with LLM tests ---

    #[test]
    fn test_adaptive_strategy_select_with_llm_disabled() {
        let config = AdaptiveStrategyConfig { use_llm: false };
        let selector = AdaptiveStrategySelector::with_config(config);
        let llm = MockLlm;
        let result = selector.select_with_llm("Aurora MR specifications stats", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("select should succeed");
        // Should use heuristic fallback since use_llm is false
        assert_eq!(method_result.result, RetrievalStrategy::HybridKeywordHeavy);
        assert_eq!(
            method_result.details.get("method"),
            Some(&"heuristic".to_string())
        );
    }

    #[test]
    fn test_adaptive_strategy_select_with_llm_keyword() {
        let selector = AdaptiveStrategySelector::new();
        let llm = ConfigurableMockLlm::new("KEYWORD");
        let result = selector.select_with_llm("test query", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("select should succeed");
        assert_eq!(method_result.result, RetrievalStrategy::KeywordOnly);
    }

    #[test]
    fn test_adaptive_strategy_select_with_llm_semantic() {
        let selector = AdaptiveStrategySelector::new();
        let llm = ConfigurableMockLlm::new("SEMANTIC");
        let result = selector.select_with_llm("test query", &llm);
        assert!(result.is_ok());
        assert_eq!(
            result.expect("select should succeed").result,
            RetrievalStrategy::SemanticOnly
        );
    }

    #[test]
    fn test_adaptive_strategy_select_with_llm_multiquery() {
        let selector = AdaptiveStrategySelector::new();
        let llm = ConfigurableMockLlm::new("MULTIQUERY");
        let result = selector.select_with_llm("test query", &llm);
        assert!(result.is_ok());
        assert_eq!(
            result.expect("select should succeed").result,
            RetrievalStrategy::MultiQuery
        );
    }

    #[test]
    fn test_adaptive_strategy_select_with_llm_agentic() {
        let selector = AdaptiveStrategySelector::new();
        let llm = ConfigurableMockLlm::new("AGENTIC");
        let result = selector.select_with_llm("test query", &llm);
        assert!(result.is_ok());
        assert_eq!(
            result.expect("select should succeed").result,
            RetrievalStrategy::AgenticIterative
        );
    }

    #[test]
    fn test_adaptive_strategy_select_with_llm_default_fallback() {
        let selector = AdaptiveStrategySelector::new();
        // Unrecognized response falls back to HybridBalanced
        let llm = ConfigurableMockLlm::new("something unrecognizable");
        let result = selector.select_with_llm("test query", &llm);
        assert!(result.is_ok());
        assert_eq!(
            result.expect("select should succeed").result,
            RetrievalStrategy::HybridBalanced
        );
    }

    // --- CrossEncoderReranker tests ---

    #[test]
    fn test_cross_encoder_reranker_empty_items() {
        let reranker = CrossEncoderReranker::new(5);
        let encoder = MockCrossEncoder;
        let result = reranker.rerank("query", Vec::<ScoredItem<String>>::new(), &encoder);
        assert!(result.is_ok());
        assert!(result.expect("rerank should succeed").result.is_empty());
    }

    #[test]
    fn test_cross_encoder_reranker_sorts_by_score() {
        let reranker = CrossEncoderReranker::new(3);
        let encoder = MockCrossEncoder;
        let items = vec![
            ScoredItem::new("short".to_string(), 0.9),
            ScoredItem::new(
                "a much longer document text here for testing purposes".to_string(),
                0.5,
            ),
            ScoredItem::new("medium length document".to_string(), 0.7),
        ];
        let result = reranker.rerank("query", items, &encoder);
        assert!(result.is_ok());
        let method_result = result.expect("rerank should succeed");
        // MockCrossEncoder scores by length, so longer doc should be first
        assert!(method_result.result[0].score >= method_result.result[1].score);
        assert!(method_result.result[1].score >= method_result.result[2].score);
    }

    #[test]
    fn test_cross_encoder_reranker_top_k_truncation() {
        let reranker = CrossEncoderReranker::new(2);
        let encoder = MockCrossEncoder;
        let items = vec![
            ScoredItem::new("doc1".to_string(), 0.9),
            ScoredItem::new("doc2".to_string(), 0.8),
            ScoredItem::new("doc3".to_string(), 0.7),
            ScoredItem::new("doc4".to_string(), 0.6),
        ];
        let result = reranker.rerank("query", items, &encoder);
        assert!(result.is_ok());
        assert_eq!(
            result.expect("rerank should succeed").result.len(),
            2,
            "Should truncate to top_k=2"
        );
    }

    // --- MethodResult tests ---

    #[test]
    fn test_method_result_construction() {
        let result = MethodResult::new("hello".to_string(), std::time::Duration::from_millis(42));
        assert_eq!(result.result, "hello");
        assert_eq!(result.duration_ms, 42);
        assert!(result.details.is_empty());
    }

    #[test]
    fn test_method_result_with_details_chaining() {
        let result = MethodResult::new(42, std::time::Duration::from_millis(10))
            .with_details("key1", "value1")
            .with_details("key2", "value2");
        assert_eq!(result.details.get("key1"), Some(&"value1".to_string()));
        assert_eq!(result.details.get("key2"), Some(&"value2".to_string()));
        assert_eq!(result.details.len(), 2);
    }

    // --- AdvancedQueryExpander with LLM tests ---

    #[test]
    fn test_query_expander_expand_with_llm() {
        let config = QueryExpanderConfig {
            max_expansions: 3,
            use_synonyms: false,
            prompt_template: None,
        };
        let expander = AdvancedQueryExpander::with_config(config);
        let llm = ConfigurableMockLlm::new(
            "What are the specifications of the Aurora MR?\nTell me about Aurora MR features\nAurora MR ship details",
        );
        let result = expander.expand("Aurora MR specs", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("expand should succeed");
        assert!(!method_result.result.is_empty());
        assert!(method_result.result.len() <= 3);
    }

    #[test]
    fn test_query_expander_expand_filters_short_lines() {
        let config = QueryExpanderConfig {
            max_expansions: 5,
            use_synonyms: false,
            prompt_template: None,
        };
        let expander = AdvancedQueryExpander::with_config(config);
        // Some lines are too short (<=3 chars) and should be filtered
        let llm = ConfigurableMockLlm::new(
            "OK\n\nA valid query expansion here\nno\nAnother valid expansion line",
        );
        let result = expander.expand("test", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("expand should succeed");
        // "OK" (2 chars) and "no" (2 chars) should be filtered out
        for item in &method_result.result {
            assert!(item.len() > 3, "Short lines should be filtered: {}", item);
        }
    }

    #[test]
    fn test_query_expander_synonym_expand_no_matches() {
        let expander = AdvancedQueryExpander::new();
        let synonyms = expander.synonym_expand("quantum entanglement theory");
        assert!(
            synonyms.is_empty(),
            "No synonym matches should return empty"
        );
    }

    // --- MultiQueryDecomposer with LLM tests ---

    #[test]
    fn test_multi_query_decomposer_below_threshold() {
        let decomposer = MultiQueryDecomposer::new();
        let llm = MockLlm;
        // Simple query below complexity threshold
        let result = decomposer.decompose("What is the Aurora?", &llm);
        assert!(result.is_ok());
        let method_result = result.expect("decompose should succeed");
        // Should return just the original query (complexity below threshold)
        assert_eq!(method_result.result.len(), 1);
        assert_eq!(method_result.result[0], "What is the Aurora?");
        assert_eq!(
            method_result.details.get("skipped"),
            Some(&"complexity_below_threshold".to_string())
        );
    }

    // --- Edge cases: boundary and empty inputs ---

    #[test]
    fn test_mmr_scorer_empty_texts() {
        let score = MmrScorer::similarity("", "", &DiversityMetric::Cosine);
        assert!(
            (score - 0.0).abs() < f64::EPSILON,
            "Empty texts should have 0 similarity"
        );
        let score = MmrScorer::similarity("", "", &DiversityMetric::Jaccard);
        assert!((score - 0.0).abs() < f64::EPSILON);
        let score = MmrScorer::similarity("", "", &DiversityMetric::Overlap);
        assert!((score - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_mmr_scorer_one_empty_text() {
        let score = MmrScorer::similarity("hello world", "", &DiversityMetric::Cosine);
        assert!((score - 0.0).abs() < f64::EPSILON);
        let score = MmrScorer::similarity("", "hello world", &DiversityMetric::Overlap);
        assert!((score - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_rrf_fusion_empty_lists() {
        let fusion = RrfFusion::new();
        let result = fusion.fuse_strings(vec![]);
        assert!(result.result.is_empty());
    }

    #[test]
    fn test_rrf_fusion_single_item_list() {
        let fusion = RrfFusion::new();
        let list = vec![vec![ScoredItem::new("only_doc".to_string(), 0.9)]];
        let result = fusion.fuse_strings(list);
        assert_eq!(result.result.len(), 1);
        assert_eq!(result.result[0].item, "only_doc");
        // It used to assert the raw `1/61`. That is RRF's internal scale, not a
        // fact about the answer, and asserting it is what kept this copy from
        // ever noticing that every value it produced sat under the 0-1
        // relevance floor the rest of the library filters on — the V316 defect,
        // which had been fixed in exactly one of the three copies.
        //
        // The property: the best (here, only) document comes out at the top of
        // the scale.
        assert!(
            (result.result[0].score - 1.0).abs() < 1e-6,
            "the only document should score 1.0 after normalising, got {}",
            result.result[0].score
        );
    }

    #[test]
    fn test_scored_item_zero_score() {
        let item = ScoredItem::new("zero score doc".to_string(), 0.0);
        assert!((item.score - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_entity_and_relationship_construction() {
        let entity = GraphEntity {
            name: "Aurora MR".to_string(),
            entity_type: "PRODUCT".to_string(),
            mentions: vec![EntityMention {
                text: "Aurora MR".to_string(),
                start: 4,
                end: 13,
                confidence: 0.95,
            }],
        };
        assert_eq!(entity.name, "Aurora MR");
        assert_eq!(entity.mentions.len(), 1);
        assert!((entity.mentions[0].confidence - 0.95).abs() < f32::EPSILON);

        let relationship = Relationship {
            from_entity: "Aurora MR".to_string(),
            to_entity: "RSI".to_string(),
            relation_type: "manufactured_by".to_string(),
            weight: 0.9,
            source_chunk: Some("chunk_1".to_string()),
        };
        assert_eq!(relationship.from_entity, "Aurora MR");
        assert_eq!(relationship.to_entity, "RSI");
        assert!(relationship.source_chunk.is_some());
    }

    #[test]
    fn test_raptor_node_construction() {
        let node = RaptorNode {
            id: "node_1".to_string(),
            level: 2,
            content: "Summary of cluster".to_string(),
            children: vec!["child_1".to_string(), "child_2".to_string()],
            embedding: Some(vec![0.1, 0.2, 0.3]),
        };
        assert_eq!(node.id, "node_1");
        assert_eq!(node.level, 2);
        assert_eq!(node.children.len(), 2);
        assert!(node.embedding.is_some());
        assert_eq!(node.embedding.as_ref().map(|e| e.len()), Some(3));
    }

    #[test]
    fn test_router_query_complexity_display() {
        assert_eq!(format!("{}", RouterQueryComplexity::Simple), "simple");
        assert_eq!(format!("{}", RouterQueryComplexity::Factual), "factual");
        assert_eq!(format!("{}", RouterQueryComplexity::MultiHop), "multi_hop");
        assert_eq!(
            format!("{}", RouterQueryComplexity::Analytical),
            "analytical"
        );
        assert_eq!(
            format!("{}", RouterQueryComplexity::Conversational),
            "conversational"
        );
    }

    #[test]
    fn test_adaptive_strategy_complex_query() {
        let selector = AdaptiveStrategySelector::new();
        // Complex query: >100 chars or multiple question marks or "and" + "or"
        let complex_query = "Tell me about the Aurora and the Mustang or the Gladius and compare their speeds and also their weapons and cargo capacity and armor ratings?";
        let result = selector.select_heuristic(complex_query);
        assert_eq!(result, RetrievalStrategy::MultiQuery);
    }

    #[test]
    fn test_adaptive_strategy_balanced_default() {
        let selector = AdaptiveStrategySelector::new();
        // A query that doesn't match any specific pattern
        let generic_query = "Tell me about the latest update";
        let result = selector.select_heuristic(generic_query);
        assert_eq!(result, RetrievalStrategy::HybridBalanced);
    }
}
