//! Advanced RAG features: intelligent chunking, deduplication, re-ranking

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

// ============================================================================
// Intelligent Chunking
// ============================================================================

/// Strategy for splitting documents into chunks
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ChunkingStrategy {
    /// Fixed size chunks (character count)
    FixedSize,
    /// Split by sentences
    Sentence,
    /// Split by paragraphs
    Paragraph,
    /// Split by markdown sections (headers)
    MarkdownSection,
    /// Semantic boundaries (tries to keep related content together)
    Semantic,
    /// Hybrid: uses multiple strategies and picks best
    Adaptive,
}

impl Default for ChunkingStrategy {
    fn default() -> Self {
        Self::Adaptive
    }
}

/// Configuration for intelligent chunking
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ChunkingConfig {
    /// Chunking strategy
    pub strategy: ChunkingStrategy,
    /// Target chunk size in tokens (approximate)
    pub target_tokens: usize,
    /// Minimum chunk size
    pub min_tokens: usize,
    /// Maximum chunk size
    pub max_tokens: usize,
    /// Overlap between chunks (in tokens), of the `FixedSize` strategy
    pub overlap_tokens: usize,
    /// Whether `Adaptive` divides a document that has markdown headings by them
    pub preserve_markdown: bool,
    /// Never divide a block between two lines of three backticks, even if its chunk
    /// is larger than `max_tokens`
    pub preserve_code_blocks: bool,
}

with_setters!(ChunkingConfig {
    with_strategy -> strategy: ChunkingStrategy,
    with_target_tokens -> target_tokens: usize,
    with_min_tokens -> min_tokens: usize,
    with_max_tokens -> max_tokens: usize,
    with_overlap_tokens -> overlap_tokens: usize,
    with_preserve_markdown -> preserve_markdown: bool,
    with_preserve_code_blocks -> preserve_code_blocks: bool,
});

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            strategy: ChunkingStrategy::Adaptive,
            target_tokens: 300,
            min_tokens: 50,
            max_tokens: 500,
            overlap_tokens: 30,
            preserve_markdown: true,
            preserve_code_blocks: true,
        }
    }
}

/// A chunk with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartChunk {
    /// Chunk content
    pub content: String,
    /// Estimated token count
    pub tokens: usize,
    /// Start position in original document
    pub start_offset: usize,
    /// End position in original document
    pub end_offset: usize,
    /// Chunk index
    pub index: usize,
    /// Section header (if applicable)
    pub section: Option<String>,
    /// Is code block
    pub is_code: bool,
    /// Detected language (for code)
    pub language: Option<String>,
}

/// Type alias for an embedding function callback.
///
/// Takes a text string and returns a vector of f32 embeddings.
pub type EmbeddingFn = Arc<dyn Fn(&str) -> Vec<f32> + Send + Sync>;

/// Intelligent document chunker
pub struct SmartChunker {
    config: ChunkingConfig,
    /// Optional embedding function for semantic chunking.
    embedding_fn: Option<EmbeddingFn>,
}

impl ChunkingConfig {
    /// Validate and clamp configuration values to safe ranges.
    /// Prevents overflow in `target_tokens * 4` and ensures logical consistency.
    pub fn validated(mut self) -> Self {
        // Prevent overflow: target_tokens * 4 must fit in usize
        const MAX_TOKENS: usize = usize::MAX / 8;
        self.target_tokens = self.target_tokens.min(MAX_TOKENS);
        self.max_tokens = self.max_tokens.min(MAX_TOKENS);
        self.min_tokens = self.min_tokens.min(MAX_TOKENS);
        self.overlap_tokens = self.overlap_tokens.min(MAX_TOKENS);

        // Logical consistency
        if self.min_tokens > self.max_tokens {
            self.min_tokens = self.max_tokens;
        }
        if self.target_tokens > self.max_tokens {
            self.target_tokens = self.max_tokens;
        }
        if self.target_tokens < self.min_tokens {
            self.target_tokens = self.min_tokens;
        }
        if self.overlap_tokens >= self.target_tokens {
            self.overlap_tokens = self.target_tokens / 4;
        }
        self
    }
}

impl SmartChunker {
    pub fn new(config: ChunkingConfig) -> Self {
        Self {
            config: config.validated(),
            embedding_fn: None,
        }
    }

    /// Set an embedding function for embedding-based semantic chunking.
    ///
    /// When set, the `Semantic` strategy uses cosine similarity of embeddings
    /// to detect topic boundaries rather than keyword overlap (Jaccard).
    pub fn with_embedding_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(&str) -> Vec<f32> + Send + Sync + 'static,
    {
        self.embedding_fn = Some(Arc::new(f));
        self
    }

    /// Estimate tokens in text — delegates to canonical implementation.
    fn estimate_tokens(text: &str) -> usize {
        crate::context::estimate_tokens(text)
    }

    /// Chunk a document
    pub fn chunk(&self, document: &str) -> Vec<SmartChunk> {
        match self.config.strategy {
            ChunkingStrategy::FixedSize => self.chunk_fixed_size(document),
            ChunkingStrategy::Sentence => self.chunk_by_sentences(document),
            ChunkingStrategy::Paragraph => self.chunk_by_paragraphs(document),
            ChunkingStrategy::MarkdownSection => self.chunk_by_markdown(document),
            ChunkingStrategy::Semantic => self.chunk_semantic(document),
            ChunkingStrategy::Adaptive => self.chunk_adaptive(document),
        }
    }

    /// The chunk that goes from `start` to `end`, if there is something in it.
    fn push(
        chunks: &mut Vec<SmartChunk>,
        document: &str,
        (start, end): (usize, usize),
        section: Option<String>,
    ) {
        let content = document[start..end].trim();
        if content.is_empty() {
            return;
        }
        let mut fences = content
            .lines()
            .filter_map(|l| l.trim_start().strip_prefix("```"));
        let fence = fences.next();
        let language = fence.map(str::trim).filter(|l| !l.is_empty());
        chunks.push(SmartChunk {
            content: content.to_string(),
            tokens: Self::estimate_tokens(content),
            start_offset: start,
            end_offset: end,
            index: chunks.len(),
            section,
            is_code: fence.is_some(),
            language: language.map(str::to_string),
        });
    }

    /// Where the code blocks that cannot be divided start and end.
    fn whole_blocks(&self, document: &str) -> Vec<(usize, usize)> {
        let mut blocks = Vec::new();
        if !self.config.preserve_code_blocks {
            return blocks;
        }
        let mut open = None;
        let mut offset = 0;
        for line in document.split_inclusive('\n') {
            let next = offset + line.len();
            if line.trim_start().starts_with("```") {
                match open.take() {
                    Some(start) => blocks.push((start, next)),
                    None => open = Some(offset),
                }
            }
            offset = next;
        }
        // One that nobody closes goes to the end
        blocks.extend(open.map(|start| (start, document.len())));
        blocks
    }

    /// The pieces of a document that end at each of `cuts`, without the cuts that
    /// divide a code block.
    fn units(&self, document: &str, cuts: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
        let blocks = self.whole_blocks(document);
        let mut units = Vec::new();
        let mut start = 0;
        for cut in cuts.chain([document.len()]) {
            let inside = blocks.iter().any(|(from, to)| *from < cut && cut < *to);
            if cut > start && !inside {
                units.push((start, cut));
                start = cut;
            }
        }
        units
    }

    /// The end of each sentence: a sign that has a space after it.
    fn sentence_ends(document: &str) -> impl Iterator<Item = usize> + '_ {
        let mut chars = document.char_indices().peekable();
        std::iter::from_fn(move || loop {
            let (at, c) = chars.next()?;
            let ends = chars.peek().map_or(true, |(_, next)| next.is_whitespace());
            if matches!(c, '.' | '!' | '?') && ends {
                return Some(at + c.len_utf8());
            }
        })
    }

    /// The end of each paragraph, with its empty line.
    fn paragraph_ends(document: &str) -> impl Iterator<Item = usize> + '_ {
        let mut offset = 0;
        document.split_inclusive('\n').filter_map(move |line| {
            offset += line.len();
            line.trim().is_empty().then_some(offset)
        })
    }

    /// Fixed size chunking
    fn chunk_fixed_size(&self, document: &str) -> Vec<SmartChunk> {
        let target = self.config.target_tokens.max(1) * 4;
        let overlap = self.config.overlap_tokens * 4;
        let blocks = self.whole_blocks(document);
        let mut chunks = Vec::new();
        let mut start = 0;

        while start < document.len() {
            // A number of bytes can fall inside a character
            let mut end = crate::text_util::floor_char_boundary(
                document,
                start.saturating_add(target).min(document.len()),
            );
            if end < document.len() {
                let space = document[start..end].rfind(char::is_whitespace);
                end = space.filter(|p| *p > 0).map_or(end, |p| start + p);
            }
            if end <= start {
                let first = document[start..].chars().next();
                end = start + first.map_or(1, char::len_utf8);
            }
            if let Some((from, to)) = blocks.iter().find(|(from, to)| *from < end && end < *to) {
                end = if *from > start { *from } else { *to };
            }
            Self::push(&mut chunks, document, (start, end), None);
            if end >= document.len() {
                break;
            }

            // It always goes on: the overlap is never the whole chunk
            let back = crate::text_util::floor_char_boundary(document, end.saturating_sub(overlap));
            let inside = blocks.iter().any(|(from, to)| *from < back && back < *to);
            start = if back > start && !inside { back } else { end };
        }

        chunks
    }

    /// Chunk by sentences
    fn chunk_by_sentences(&self, document: &str) -> Vec<SmartChunk> {
        let units = self.units(document, Self::sentence_ends(document));
        self.pack(document, units)
    }

    /// Put as many units in each chunk as `target_tokens` lets, not `max_tokens`:
    /// that one is the limit of a unit that cannot be divided.
    fn pack(&self, document: &str, units: Vec<(usize, usize)>) -> Vec<SmartChunk> {
        let mut chunks = Vec::new();
        let mut start = units.first().map_or(0, |unit| unit.0);
        let mut last = start;
        for (from, to) in units {
            let tokens = Self::estimate_tokens(document[start..to].trim());
            if tokens > self.config.target_tokens && from > start {
                Self::push(&mut chunks, document, (start, from), None);
                start = from;
            }
            last = to;
        }
        Self::push(&mut chunks, document, (start, last), None);
        chunks
    }

    /// Chunk by paragraphs
    fn chunk_by_paragraphs(&self, document: &str) -> Vec<SmartChunk> {
        let sentences = self.units(document, Self::sentence_ends(document));
        let mut units = Vec::new();
        for (from, to) in self.units(document, Self::paragraph_ends(document)) {
            let tokens = Self::estimate_tokens(document[from..to].trim());
            if tokens <= self.config.max_tokens {
                units.push((from, to));
                continue;
            }
            // One that is too large goes by sentences
            let inside = sentences.iter().filter(|(a, b)| *b > from && *a < to);
            units.extend(inside.map(|(a, b)| ((*a).max(from), (*b).min(to))));
        }
        self.pack(document, units)
    }

    /// Chunk by markdown sections
    fn chunk_by_markdown(&self, document: &str) -> Vec<SmartChunk> {
        let mut chunks = Vec::new();
        let mut section: Option<String> = None;
        let mut start = 0;
        let mut offset = 0;
        let mut in_code = false;

        for line in document.split_inclusive('\n') {
            let next = offset + line.len();
            if line.trim_start().starts_with("```") {
                in_code = !in_code;
            } else if !in_code && line.starts_with('#') {
                let before = document[start..offset].trim();
                if !before.is_empty() && Self::estimate_tokens(before) >= self.config.min_tokens {
                    Self::push(&mut chunks, document, (start, offset), section.clone());
                    start = offset;
                }
                section = Some(line.trim_start_matches('#').trim().to_string());
            }
            offset = next;

            let too_large = Self::estimate_tokens(&document[start..next]) > self.config.max_tokens;
            if too_large && !(in_code && self.config.preserve_code_blocks) {
                Self::push(&mut chunks, document, (start, next), section.clone());
                start = next;
            }
        }
        Self::push(&mut chunks, document, (start, document.len()), section);
        chunks
    }

    /// Semantic chunking (keeps related content together)
    fn chunk_semantic(&self, document: &str) -> Vec<SmartChunk> {
        // If we have an embedding function, use embedding-based semantic chunking.
        if let Some(ref embed_fn) = self.embedding_fn {
            return self.chunk_semantic_embedding(document, embed_fn);
        }

        // Fallback: keyword-based (Jaccard) semantic chunking.
        self.chunk_semantic_keyword(document)
    }

    /// Embedding-based semantic chunking.
    ///
    /// Algorithm:
    /// 1. Split into sentences
    /// 2. Embed each sentence
    /// 3. Compute cosine similarity between consecutive sentences
    /// 4. Split where similarity drops below threshold (0.5)
    fn chunk_semantic_embedding(&self, document: &str, embed_fn: &EmbeddingFn) -> Vec<SmartChunk> {
        let units = self.units(document, Self::sentence_ends(document));
        let texts = units.iter().map(|(from, to)| document[*from..*to].trim());
        let embeddings: Vec<Vec<f32>> = texts.map(|text| embed_fn(text)).collect();
        let threshold = 0.5;
        let mut chunks = Vec::new();
        let mut start = 0;
        for (i, (_, end)) in units.iter().enumerate() {
            let another_topic = embeddings
                .get(i + 1)
                .is_some_and(|next| Self::cosine_similarity(&embeddings[i], next) < threshold);
            let tokens = Self::estimate_tokens(document[start..*end].trim());
            let too_large = tokens > self.config.target_tokens;
            if (another_topic || too_large) && tokens >= self.config.min_tokens {
                Self::push(&mut chunks, document, (start, *end), None);
                start = *end;
            }
        }
        Self::push(&mut chunks, document, (start, document.len()), None);
        chunks
    }

    /// Keyword-based (Jaccard) semantic chunking — the original fallback.
    fn chunk_semantic_keyword(&self, document: &str) -> Vec<SmartChunk> {
        let mut chunks = Vec::new();
        let mut start = 0;
        let mut known: HashSet<String> = HashSet::new();

        for (from, to) in self.units(document, Self::paragraph_ends(document)) {
            let paragraph = document[from..to].trim();
            if paragraph.is_empty() {
                continue;
            }
            let keywords = self.extract_keywords(paragraph);
            let similarity = self.keyword_similarity(&known, &keywords);
            let before = document[start..from].trim();
            let tokens = Self::estimate_tokens(before);

            // It is too large, or another topic starts, or a list or a block of code
            let structural = ["```", "- ", "* ", "1. "]
                .iter()
                .any(|s| paragraph.starts_with(s));
            let should_split = tokens > self.config.target_tokens
                || (similarity < 0.2 && tokens > self.config.min_tokens)
                || structural;
            if should_split && !before.is_empty() {
                Self::push(&mut chunks, document, (start, from), None);
                start = from;
                known.clear();
            }
            known.extend(keywords);
        }

        Self::push(&mut chunks, document, (start, document.len()), None);
        chunks
    }

    /// Cosine similarity between two f32 vectors.
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }

    /// Adaptive chunking (chooses best strategy based on content)
    fn chunk_adaptive(&self, document: &str) -> Vec<SmartChunk> {
        // Detect document type
        let has_markdown_headers = document.lines().any(|l| l.starts_with('#'));
        let has_code_blocks = document.contains("```");
        let paragraph_count = document.split("\n\n").count();

        if has_markdown_headers && self.config.preserve_markdown {
            self.chunk_by_markdown(document)
        } else if has_code_blocks || paragraph_count < 3 {
            self.chunk_semantic(document)
        } else if paragraph_count > 10 {
            self.chunk_by_paragraphs(document)
        } else {
            self.chunk_by_sentences(document)
        }
    }

    fn extract_keywords(&self, text: &str) -> HashSet<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 3)
            .map(|s| s.to_string())
            .collect()
    }

    fn keyword_similarity(&self, set1: &HashSet<String>, set2: &HashSet<String>) -> f32 {
        if set1.is_empty() || set2.is_empty() {
            return 0.0;
        }
        let intersection = set1.intersection(set2).count();
        let union = set1.union(set2).count();
        intersection as f32 / union as f32
    }
}

// ============================================================================
// Chunk Deduplication
// ============================================================================

/// Result of deduplication
#[derive(Debug, Clone)]
pub struct DeduplicationResult {
    /// Number of chunks before deduplication
    pub original_count: usize,
    /// Number of chunks after deduplication
    pub deduplicated_count: usize,
    /// Duplicate pairs found (indices)
    pub duplicates_found: Vec<(usize, usize)>,
}

/// Deduplicator for removing similar chunks
pub struct ChunkDeduplicator {
    /// Similarity threshold (0.0 to 1.0)
    threshold: f32,
}

impl Default for ChunkDeduplicator {
    fn default() -> Self {
        Self::new(0.85)
    }
}

impl ChunkDeduplicator {
    pub fn new(threshold: f32) -> Self {
        Self { threshold }
    }

    /// Calculate similarity between two texts using Jaccard similarity
    pub fn text_similarity(&self, text1: &str, text2: &str) -> f32 {
        let text1_lower = text1.to_lowercase();
        let text2_lower = text2.to_lowercase();

        let words1: HashSet<&str> = text1_lower.split_whitespace().collect();
        let words2: HashSet<&str> = text2_lower.split_whitespace().collect();

        if words1.is_empty() && words2.is_empty() {
            return 1.0;
        }
        if words1.is_empty() || words2.is_empty() {
            return 0.0;
        }

        let intersection = words1.intersection(&words2).count();
        let union = words1.union(&words2).count();

        intersection as f32 / union as f32
    }

    /// Calculate n-gram based similarity (more accurate for longer texts)
    pub fn ngram_similarity(&self, text1: &str, text2: &str, n: usize) -> f32 {
        let ngrams1: HashSet<String> = self.extract_ngrams(text1, n);
        let ngrams2: HashSet<String> = self.extract_ngrams(text2, n);

        if ngrams1.is_empty() && ngrams2.is_empty() {
            return 1.0;
        }
        if ngrams1.is_empty() || ngrams2.is_empty() {
            return 0.0;
        }

        let intersection = ngrams1.intersection(&ngrams2).count();
        let union = ngrams1.union(&ngrams2).count();

        intersection as f32 / union as f32
    }

    fn extract_ngrams(&self, text: &str, n: usize) -> HashSet<String> {
        let text_lower = text.to_lowercase();
        let words: Vec<&str> = text_lower.split_whitespace().collect();

        if words.len() < n {
            return HashSet::new();
        }

        words.windows(n).map(|w| w.join(" ")).collect()
    }

    /// Deduplicate a list of chunks
    pub fn deduplicate(&self, chunks: Vec<SmartChunk>) -> (Vec<SmartChunk>, DeduplicationResult) {
        let original_count = chunks.len();
        let mut duplicates_found = Vec::new();
        let mut keep_indices: HashSet<usize> = (0..chunks.len()).collect();

        // Compare each pair
        for i in 0..chunks.len() {
            if !keep_indices.contains(&i) {
                continue;
            }

            for j in (i + 1)..chunks.len() {
                if !keep_indices.contains(&j) {
                    continue;
                }

                let sim = self.ngram_similarity(&chunks[i].content, &chunks[j].content, 3);
                if sim >= self.threshold {
                    // Keep the longer one (more content)
                    if chunks[i].content.len() >= chunks[j].content.len() {
                        keep_indices.remove(&j);
                    } else {
                        keep_indices.remove(&i);
                    }
                    duplicates_found.push((i, j));
                }
            }
        }

        let deduplicated: Vec<SmartChunk> = chunks
            .into_iter()
            .enumerate()
            .filter(|(i, _)| keep_indices.contains(i))
            .map(|(_, c)| c)
            .collect();

        let result = DeduplicationResult {
            original_count,
            deduplicated_count: deduplicated.len(),
            duplicates_found,
        };

        (deduplicated, result)
    }
}

// ============================================================================
// Re-ranking
// ============================================================================

/// Configuration for re-ranking
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RerankConfig {
    /// Weight for BM25/keyword score
    pub keyword_weight: f32,
    /// Weight for recency
    pub recency_weight: f32,
    /// Weight for source priority
    pub priority_weight: f32,
    /// Weight for section relevance
    pub section_weight: f32,
    /// Boost for exact phrase matches
    pub exact_match_boost: f32,
    /// Penalty for very long chunks
    pub length_penalty: f32,
}

with_setters!(RerankConfig {
    with_keyword_weight -> keyword_weight: f32,
    with_recency_weight -> recency_weight: f32,
    with_priority_weight -> priority_weight: f32,
    with_section_weight -> section_weight: f32,
    with_exact_match_boost -> exact_match_boost: f32,
    with_length_penalty -> length_penalty: f32,
});

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            keyword_weight: 0.4,
            recency_weight: 0.1,
            priority_weight: 0.2,
            section_weight: 0.15,
            exact_match_boost: 0.15,
            length_penalty: 0.1,
        }
    }
}

/// A chunk with re-ranking score
#[derive(Debug, Clone)]
pub struct RankedChunk<T: Clone> {
    pub chunk: T,
    pub original_score: f32,
    pub reranked_score: f32,
    pub score_breakdown: HashMap<String, f32>,
}

/// Re-ranker for improving search results
pub struct ChunkReranker {
    config: RerankConfig,
}

impl ChunkReranker {
    pub fn new(config: RerankConfig) -> Self {
        Self { config }
    }

    /// Re-rank chunks based on query relevance
    pub fn rerank<T: Clone + AsRef<str>>(
        &self,
        query: &str,
        chunks: Vec<(T, f32)>, // (chunk, original_score)
        get_metadata: impl Fn(&T) -> ChunkMetadata,
    ) -> Vec<RankedChunk<T>> {
        let query_lower = query.to_lowercase();
        let query_words: HashSet<&str> = query_lower.split_whitespace().collect();

        let mut ranked: Vec<RankedChunk<T>> = chunks
            .into_iter()
            .map(|(chunk, original_score)| {
                let content = chunk.as_ref();
                let content_lower = content.to_lowercase();
                let metadata = get_metadata(&chunk);
                let mut breakdown = HashMap::new();

                // 1. Keyword score (normalized original score)
                let keyword_score = original_score.min(1.0);
                breakdown.insert("keyword".to_string(), keyword_score);

                // 2. Exact phrase match boost
                let exact_boost = if content_lower.contains(&query_lower) {
                    self.config.exact_match_boost
                } else {
                    0.0
                };
                breakdown.insert("exact_match".to_string(), exact_boost);

                // 3. Priority score
                let priority_score = (metadata.priority as f32 / 10.0).min(1.0);
                breakdown.insert("priority".to_string(), priority_score);

                // 4. Section relevance (if query matches section title)
                let section_score = metadata
                    .section
                    .map(|s| {
                        let s_lower = s.to_lowercase();
                        let matches = query_words.iter().filter(|w| s_lower.contains(*w)).count();
                        (matches as f32 / query_words.len().max(1) as f32).min(1.0)
                    })
                    .unwrap_or(0.0);
                breakdown.insert("section".to_string(), section_score);

                // 5. Length penalty (very long chunks may be less focused)
                let token_estimate = content.len() / 4;
                let length_penalty = if token_estimate > 400 {
                    self.config.length_penalty * ((token_estimate - 400) as f32 / 400.0).min(1.0)
                } else {
                    0.0
                };
                breakdown.insert("length_penalty".to_string(), -length_penalty);

                // Calculate final score
                let reranked_score = keyword_score * self.config.keyword_weight
                    + exact_boost
                    + priority_score * self.config.priority_weight
                    + section_score * self.config.section_weight
                    - length_penalty;

                RankedChunk {
                    chunk,
                    original_score,
                    reranked_score: reranked_score.max(0.0),
                    score_breakdown: breakdown,
                }
            })
            .collect();

        // Sort by reranked score (descending)
        ranked.sort_by(|a, b| {
            b.reranked_score
                .partial_cmp(&a.reranked_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        ranked
    }

    /// Simple re-ranking for string chunks
    pub fn rerank_simple(
        &self,
        query: &str,
        chunks: Vec<(String, f32)>,
    ) -> Vec<RankedChunk<String>> {
        self.rerank(query, chunks, |_| ChunkMetadata::default())
    }
}

/// Metadata for re-ranking
#[derive(Debug, Clone, Default)]
pub struct ChunkMetadata {
    pub priority: i32,
    pub section: Option<String>,
    pub source: Option<String>,
    pub indexed_at: Option<chrono::DateTime<chrono::Utc>>,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_size_chunk_multibyte_no_panic() {
        // Regression: FixedSize chunking sliced the document at a byte budget
        // (target_tokens * 4) that can fall inside a multi-byte UTF-8 char.
        let config = ChunkingConfig {
            strategy: ChunkingStrategy::FixedSize,
            target_tokens: 50,
            min_tokens: 50,
            max_tokens: 500,
            overlap_tokens: 0,
            preserve_markdown: false,
            preserve_code_blocks: false,
        };
        let chunker = SmartChunker::new(config);
        let doc = "日".repeat(200); // 600 bytes; byte 200 is mid-char
        let chunks = chunker.chunk(&doc);
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_smart_chunker() {
        let config = ChunkingConfig {
            target_tokens: 50,
            max_tokens: 100,
            ..Default::default()
        };
        let chunker = SmartChunker::new(config);

        let document =
            "# Introduction\n\nThis is the first paragraph.\n\n## Details\n\nThis is more content.";
        let chunks = chunker.chunk(document);

        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_deduplicator() {
        let dedup = ChunkDeduplicator::new(0.8);

        let text1 = "The quick brown fox jumps over the lazy dog";
        let text2 = "The quick brown fox jumps over a lazy dog";
        let text3 = "Something completely different here";

        let sim12 = dedup.text_similarity(text1, text2);
        let sim13 = dedup.text_similarity(text1, text3);

        assert!(sim12 > 0.7); // Very similar
        assert!(sim13 < 0.3); // Not similar
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((SmartChunker::cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);

        let c = vec![0.0, 1.0, 0.0];
        assert!(SmartChunker::cosine_similarity(&a, &c).abs() < 1e-6);

        let d = vec![-1.0, 0.0, 0.0];
        assert!((SmartChunker::cosine_similarity(&a, &d) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_sentence_ends_at_a_sign_with_a_space() {
        let text = "Pi is 3.14. Really? Yes! And more";
        let ends: Vec<usize> = SmartChunker::sentence_ends(text).collect();
        let mut start = 0;
        let sentences = ends
            .iter()
            .map(|end| text[std::mem::replace(&mut start, *end)..*end].trim());
        assert_eq!(
            sentences.collect::<Vec<_>>(),
            ["Pi is 3.14.", "Really?", "Yes!"]
        );
    }

    #[test]
    fn test_semantic_chunking_with_embeddings() {
        // Mock embedding: map each word to a distinct dimension
        let embed_fn = |text: &str| -> Vec<f32> {
            let words: Vec<&str> = text.split_whitespace().collect();
            let mut vec = vec![0.0f32; 10];
            for word in words {
                let idx = match word.to_lowercase().chars().next().unwrap_or('a') {
                    'a'..='c' => 0,
                    'd'..='f' => 1,
                    'g'..='i' => 2,
                    'j'..='l' => 3,
                    'm'..='o' => 4,
                    'p'..='r' => 5,
                    's'..='u' => 6,
                    'v'..='x' => 7,
                    _ => 8,
                };
                vec[idx] += 1.0;
            }
            vec
        };

        let config = ChunkingConfig {
            strategy: ChunkingStrategy::Semantic,
            target_tokens: 50,
            min_tokens: 5,
            max_tokens: 100,
            ..Default::default()
        };
        let chunker = SmartChunker::new(config).with_embedding_fn(embed_fn);

        let document =
            "Apple banana cherry. Date elderberry fig. Grape hibiscus iris. Jackfruit kiwi lemon.";
        let chunks = chunker.chunk(document);
        assert!(!chunks.is_empty());
        // All text should be accounted for
        let all_text: String = chunks
            .iter()
            .map(|c| c.content.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(all_text.contains("Apple"));
        assert!(all_text.contains("lemon"));
    }

    #[test]
    fn test_semantic_chunking_fallback_without_embeddings() {
        let config = ChunkingConfig {
            strategy: ChunkingStrategy::Semantic,
            target_tokens: 20,
            min_tokens: 5,
            max_tokens: 50,
            ..Default::default()
        };
        let chunker = SmartChunker::new(config);

        let document = "Cats are great pets.\n\nDogs are loyal companions.\n\nFish need aquariums.\n\nBirds can fly high.";
        let chunks = chunker.chunk(document);
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_embedding_boundary_detection() {
        // Embeddings that are similar for first 3 sentences, then very different
        let call_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cc = call_count.clone();
        let embed_fn = move |_text: &str| -> Vec<f32> {
            let n = cc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n < 3 {
                // Similar embeddings (topic A)
                vec![1.0, 0.0, 0.0]
            } else {
                // Very different (topic B)
                vec![0.0, 0.0, 1.0]
            }
        };

        let config = ChunkingConfig {
            strategy: ChunkingStrategy::Semantic,
            target_tokens: 200,
            min_tokens: 1,
            max_tokens: 400,
            ..Default::default()
        };
        let chunker = SmartChunker::new(config).with_embedding_fn(embed_fn);

        let document = "Sent one. Sent two. Sent three. Different topic. Another different.";
        let chunks = chunker.chunk(document);
        // Should have at least 2 chunks because of the topic shift
        assert!(
            chunks.len() >= 2,
            "Expected >=2 chunks, got {}",
            chunks.len()
        );
    }

    #[test]
    fn test_cosine_empty_vectors() {
        assert_eq!(SmartChunker::cosine_similarity(&[], &[]), 0.0);
        assert_eq!(SmartChunker::cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn test_cosine_zero_vector() {
        let zero = vec![0.0, 0.0, 0.0];
        let nonzero = vec![1.0, 2.0, 3.0];
        assert_eq!(SmartChunker::cosine_similarity(&zero, &nonzero), 0.0);
    }

    #[test]
    fn test_reranker() {
        let reranker = ChunkReranker::new(RerankConfig::default());

        let chunks = vec![
            ("This is about dogs and cats".to_string(), 0.5),
            ("Dogs are great pets".to_string(), 0.6),
            ("Weather is nice today".to_string(), 0.3),
        ];

        let ranked = reranker.rerank_simple("tell me about dogs", chunks);

        assert!(!ranked.is_empty());
        // "Dogs are great pets" should rank higher
        assert!(ranked[0].chunk.contains("dogs") || ranked[0].chunk.contains("Dogs"));
    }

    const EVERY_STRATEGY: [ChunkingStrategy; 6] = [
        ChunkingStrategy::FixedSize,
        ChunkingStrategy::Sentence,
        ChunkingStrategy::Paragraph,
        ChunkingStrategy::MarkdownSection,
        ChunkingStrategy::Semantic,
        ChunkingStrategy::Adaptive,
    ];

    fn small(strategy: ChunkingStrategy) -> ChunkingConfig {
        ChunkingConfig::default()
            .with_strategy(strategy)
            .with_min_tokens(1)
            .with_target_tokens(12)
            .with_max_tokens(20)
    }

    #[test]
    fn a_chunk_is_what_the_document_says_there() {
        let text =
            "# T\u{ed}tulo\r\n\r\n\u{bf}Qu\u{e9} pasa? \u{a1}Nada! Son 3.14 euros. ".repeat(12);
        for strategy in EVERY_STRATEGY {
            for overlap in [0, 3] {
                let config = small(strategy).with_overlap_tokens(overlap);
                let chunks = SmartChunker::new(config).chunk(&text);
                assert!(chunks.len() > 3, "{strategy:?}");
                for (i, chunk) in chunks.iter().enumerate() {
                    assert_eq!(chunk.index, i);
                    let there = &text[chunk.start_offset..chunk.end_offset];
                    assert_eq!(chunk.content, there.trim(), "{strategy:?}");
                }
                let words = |t: &str| t.split_whitespace().count();
                let all: usize = chunks.iter().map(|c| words(&c.content)).sum();
                let repeats = overlap > 0 && strategy == ChunkingStrategy::FixedSize;
                assert_eq!(all > words(&text), repeats, "{strategy:?} {overlap}");
                assert!(all >= words(&text), "{strategy:?}");
            }
        }
    }

    #[test]
    fn a_block_of_code_is_divided_only_if_the_configuration_lets_it() {
        let code = format!("```rust\n{}```", "let a = f(1). Then. x;\n\n".repeat(12));
        let text = format!("Some words before it. More words.\n\n{code}\n\nThe end of it. Bye.");
        for strategy in EVERY_STRATEGY {
            for whole in [true, false] {
                let config = small(strategy).with_preserve_code_blocks(whole);
                let chunks = SmartChunker::new(config).chunk(&text);
                let has_it = chunks.iter().find(|c| c.content.contains(&code));
                assert_eq!(has_it.is_some(), whole, "{strategy:?}");
                if let Some(chunk) = has_it {
                    assert!(chunk.is_code && chunk.language.as_deref() == Some("rust"));
                }
            }
        }
    }

    #[test]
    fn the_headings_count_only_if_the_markdown_is_preserved() {
        let text = "# One\nSome words here.\n# Two\nOther words there.";
        let sections = |preserve: bool| {
            let config = small(ChunkingStrategy::Adaptive).with_preserve_markdown(preserve);
            let chunks = SmartChunker::new(config).chunk(text);
            chunks.iter().filter(|c| c.section.is_some()).count()
        };
        assert_eq!((sections(true), sections(false)), (2, 0));
    }
}
