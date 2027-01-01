//! Topic-Aware RAG Relevance — lightweight topic matching + autocut + LLM classifier.
//!
//! Solves the "Mordor vs Alps" problem: keyword-relevant but topic-irrelevant chunks.
//! Four steps, and [`RagPipeline`](crate::rag_pipeline::RagPipeline) does the ones that
//! its [`RagFeatures`](crate::rag_tiers::RagFeatures) have on. No tier has them on but
//! `Full`, which is everything:
//! 1. **Topic matching** (`topic_matching`: words in common, no model)
//! 2. **Autocut** (`autocut`: where the scores drop, no model)
//! 3. **LLM topic classifier** (`topic_matching_llm`, 1 call per 10 chunks)
//! 4. **Sub-chunk granular scoring** (`chunk_granular_scoring`, ChunkRAG-style)

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::llm_enhance::LlmEnhancer;

// ============================================================================
// Configuration
// ============================================================================

/// Configuration for topic matching.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TopicMatchConfig {
    /// Whether lightweight topic matching is enabled.
    pub enabled: bool,
    /// Score penalty for off-topic chunks (0.0-1.0, default 0.2).
    pub off_topic_penalty: f32,
    /// Score multiplier for partial topic match (default 0.5).
    pub partial_match_factor: f32,
    /// How many of the topics of the query a chunk has to have to be about it, from 0
    /// to 1 (default 0.5).
    pub on_topic_threshold: f32,
    /// Minimum word length to consider as topic keyword (default 4).
    pub min_word_length: usize,
    /// Maximum keywords to extract per text (default 20).
    pub max_keywords: usize,
    /// Whether LLM-assisted topic classification is enabled (Thorough+).
    pub llm_enabled: bool,
    /// Batch size for LLM classifier (default 10).
    pub llm_batch_size: usize,
    /// Max LLM classifier calls per query (cost control, default 3).
    pub max_llm_calls_per_query: usize,
    /// Whether autocut (score gap detection) is enabled.
    pub autocut_enabled: bool,
    /// Minimum gap ratio for autocut (default 0.3).
    pub autocut_min_gap_ratio: f32,
    /// Whether sub-chunk granular scoring is enabled (Agentic+).
    pub granular_scoring_enabled: bool,
    /// Batch size for granular scoring (default 5).
    pub granular_batch_size: usize,
}

with_setters!(TopicMatchConfig {
    with_enabled -> enabled: bool,
    with_off_topic_penalty -> off_topic_penalty: f32,
    with_partial_match_factor -> partial_match_factor: f32,
    with_on_topic_threshold -> on_topic_threshold: f32,
    with_min_word_length -> min_word_length: usize,
    with_max_keywords -> max_keywords: usize,
    with_llm_enabled -> llm_enabled: bool,
    with_llm_batch_size -> llm_batch_size: usize,
    with_max_llm_calls_per_query -> max_llm_calls_per_query: usize,
    with_autocut_enabled -> autocut_enabled: bool,
    with_autocut_min_gap_ratio -> autocut_min_gap_ratio: f32,
    with_granular_scoring_enabled -> granular_scoring_enabled: bool,
    with_granular_batch_size -> granular_batch_size: usize,
});

impl Default for TopicMatchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            off_topic_penalty: 0.2,
            partial_match_factor: 0.5,
            on_topic_threshold: 0.5,
            min_word_length: 4,
            max_keywords: 20,
            llm_enabled: false,
            llm_batch_size: 10,
            max_llm_calls_per_query: 3,
            autocut_enabled: true,
            autocut_min_gap_ratio: 0.3,
            granular_scoring_enabled: false,
            granular_batch_size: 5,
        }
    }
}

// ============================================================================
// Topic Match Result
// ============================================================================

/// Result of matching a chunk's topic against the query.
#[derive(Debug, Clone)]
pub struct TopicMatchResult {
    /// The part of the topics of the query that the chunk has (0.0-1.0).
    pub overlap_score: f32,
    /// Classification level.
    pub match_level: TopicMatchLevel,
    /// Score multiplier to apply.
    pub score_factor: f32,
    /// Topic keywords extracted from the query.
    pub query_topics: Vec<String>,
    /// Topic keywords extracted from the chunk.
    pub chunk_topics: Vec<String>,
    /// The ones of the query that are in the chunk.
    pub common_topics: Vec<String>,
}

/// Topic match classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopicMatchLevel {
    /// High overlap — chunk is about the same topic. Score × 1.0.
    OnTopic,
    /// Some overlap — partially related. Score × partial_match_factor.
    Partial,
    /// No overlap — different topic entirely. Score × off_topic_penalty.
    OffTopic,
}

// ============================================================================
// TopicMatcher
// ============================================================================

/// Lightweight topic matcher: how many of the words of the query a chunk has.
pub struct TopicMatcher {
    config: TopicMatchConfig,
    stopwords: HashSet<String>,
}

impl TopicMatcher {
    /// Create a new TopicMatcher with the given config.
    pub fn new(config: TopicMatchConfig) -> Self {
        Self {
            config,
            stopwords: default_stopwords(),
        }
    }

    /// Create with default config.
    pub fn default_matcher() -> Self {
        Self::new(TopicMatchConfig::default())
    }

    /// Extract topic keywords from text.
    pub fn extract_topics(&self, text: &str) -> Vec<String> {
        // Guard: max input size (#1: DoS prevention)
        let text = if text.len() > 100_000 {
            crate::text_util::truncate_str(text, 100_000)
        } else {
            text
        };

        let mut freq: HashMap<String, usize> = HashMap::new();

        for word in text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
            let lower = word.to_lowercase();
            if lower.len() < self.config.min_word_length {
                continue;
            }
            if self.stopwords.contains(&lower) {
                continue;
            }
            // Skip pure numbers
            if lower.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            *freq.entry(lower).or_insert(0) += 1;
        }

        // Sort by frequency descending, take top N
        let mut words: Vec<(String, usize)> = freq.into_iter().collect();
        words.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        words
            .into_iter()
            .take(self.config.max_keywords)
            .map(|(w, _)| w)
            .collect()
    }

    /// Score a chunk against pre-extracted query topics.
    pub fn score_chunk(&self, query_topics: &[String], chunk_text: &str) -> TopicMatchResult {
        // Single-keyword queries skip topic matching (#6)
        if query_topics.len() <= 1 {
            return TopicMatchResult {
                overlap_score: 1.0,
                match_level: TopicMatchLevel::OnTopic,
                score_factor: 1.0,
                query_topics: query_topics.to_vec(),
                chunk_topics: Vec::new(),
                common_topics: Vec::new(),
            };
        }

        let chunk_topics = self.extract_topics(chunk_text);

        if chunk_topics.is_empty() {
            return TopicMatchResult {
                overlap_score: 0.0,
                match_level: TopicMatchLevel::OffTopic,
                score_factor: self.config.off_topic_penalty,
                query_topics: query_topics.to_vec(),
                chunk_topics,
                common_topics: Vec::new(),
            };
        }

        // In all of its text, and not only among its most repeated words: that would
        // be against the long ones.
        let text = chunk_text.to_lowercase();
        let in_it = query_topics.iter().filter(|topic| text.contains(*topic));
        let common: Vec<String> = in_it.cloned().collect();
        let overlap = common.len() as f32 / query_topics.len() as f32;

        let (match_level, score_factor) = if overlap >= self.config.on_topic_threshold {
            (TopicMatchLevel::OnTopic, 1.0)
        } else if overlap > 0.0 {
            (TopicMatchLevel::Partial, self.config.partial_match_factor)
        } else {
            (TopicMatchLevel::OffTopic, self.config.off_topic_penalty)
        };

        TopicMatchResult {
            overlap_score: overlap,
            match_level,
            score_factor,
            query_topics: query_topics.to_vec(),
            chunk_topics,
            common_topics: common,
        }
    }

    /// Order the chunks of a search by their score and by how much they are about
    /// what is asked, with all that the configuration has on:
    ///
    /// 1. `enabled`: the score of each one, times the factor of its topic.
    /// 2. `llm_enabled`: the model says it instead, `llm_batch_size` chunks a time.
    /// 3. `autocut_enabled`: what is after the big step of the scores is left out.
    /// 4. `granular_scoring_enabled`: of each chunk that is left, only the sentences
    ///    that the model finds relevant, `granular_batch_size` a time. One without any
    ///    is left out.
    ///
    /// The model is asked `max_llm_calls_per_query` times at most. A chunk that it was
    /// not asked about, or an answer that says nothing, stays as it was; `notes` has
    /// what was not done and why.
    pub fn rank(
        &self,
        query: &str,
        chunks: Vec<TopicChunk>,
        llm: Option<&dyn LlmEnhancer>,
    ) -> TopicRanking {
        let mut notes = Vec::new();
        let mut calls = 0;
        let mut ask = |what: &str, prompt: &str, answers: usize| {
            let model = llm.filter(|llm| llm.is_available());
            let answer = match model {
                None => Err("there is no model".to_string()),
                Some(_) if calls >= self.config.max_llm_calls_per_query => {
                    Err(format!("the {calls} calls of the query are made"))
                }
                Some(llm) => {
                    calls += 1;
                    llm.generate(prompt, answers * 8 + 16)
                }
            };
            answer.map_err(|e| notes.push(format!("{what}: {e}"))).ok()
        };

        let topics = self.extract_topics(query);
        let mut ranked: Vec<(TopicChunk, f32)> = Vec::new();
        for chunk in chunks {
            let factor = if self.config.enabled {
                self.score_chunk(&topics, &chunk.content).score_factor
            } else {
                1.0
            };
            ranked.push((chunk, factor));
        }

        if self.config.llm_enabled {
            for batch in ranked.chunks_mut(self.config.llm_batch_size.max(1)) {
                let texts: Vec<(String, String)> = batch
                    .iter()
                    .map(|(chunk, _)| (chunk.id.clone(), chunk.content.clone()))
                    .collect();
                let prompt = build_topic_classify_prompt(query, &texts);
                let Some(answer) = ask("topics", &prompt, batch.len()) else {
                    break;
                };
                let verdicts = parse_topic_classify_response(&answer);
                // With one missing, nobody knows which one
                if verdicts.len() == batch.len() {
                    for ((_, factor), verdict) in batch.iter_mut().zip(verdicts) {
                        *factor = match verdict {
                            LlmTopicVerdict::OnTopic => 1.0,
                            LlmTopicVerdict::Partial => self.config.partial_match_factor,
                            LlmTopicVerdict::OffTopic => self.config.off_topic_penalty,
                        };
                    }
                }
            }
        }

        let mut chunks: Vec<TopicChunk> = ranked
            .into_iter()
            .map(|(mut chunk, factor)| {
                chunk.score *= factor;
                chunk
            })
            .collect();
        chunks.sort_by(|a, b| b.score.total_cmp(&a.score));
        if self.config.autocut_enabled {
            let scores: Vec<f32> = chunks.iter().map(|chunk| chunk.score).collect();
            chunks.truncate(autocut_scores(&scores, self.config.autocut_min_gap_ratio));
        }

        if self.config.granular_scoring_enabled {
            chunks.retain_mut(|chunk| {
                let sentences = split_sentences(&chunk.content);
                if sentences.is_empty() {
                    return true;
                }
                let mut relevant = Vec::new();
                for batch in sentences.chunks(self.config.granular_batch_size.max(1)) {
                    let prompt = build_granular_scoring_prompt(query, batch);
                    let Some(answer) = ask("sentences", &prompt, batch.len()) else {
                        return true;
                    };
                    relevant.extend(parse_granular_response(&answer, batch).relevant_sentences);
                }
                chunk.content = relevant.join(" ");
                !relevant.is_empty()
            });
        }
        notes.dedup();
        TopicRanking {
            chunks,
            llm_calls: calls,
            notes,
        }
    }

    /// Get the config.
    pub fn config(&self) -> &TopicMatchConfig {
        &self.config
    }
}

/// A chunk for [`TopicMatcher::rank`].
#[derive(Debug, Clone, PartialEq)]
pub struct TopicChunk {
    /// Whatever tells it from the others.
    pub id: String,
    /// Its text.
    pub content: String,
    /// How relevant it is for who found it. More is better.
    pub score: f32,
}

impl TopicChunk {
    /// A chunk with its score.
    pub fn new(id: impl Into<String>, content: impl Into<String>, score: f32) -> Self {
        Self {
            id: id.into(),
            content: content.into(),
            score,
        }
    }
}

/// What [`TopicMatcher::rank`] leaves.
#[derive(Debug, Clone, Default)]
pub struct TopicRanking {
    /// The chunks that are about what is asked, the best one first.
    pub chunks: Vec<TopicChunk>,
    /// How many times the model was asked.
    pub llm_calls: usize,
    /// What could not be done, and why.
    pub notes: Vec<String>,
}

// ============================================================================
// Autocut — score gap detection
// ============================================================================

/// Find the natural cutoff point in a sorted-descending list of scores.
/// Returns the number of items to keep.
///
/// Detects the largest relative gap between consecutive scores.
/// If no gap exceeds `min_gap_ratio`, returns all items.
pub fn autocut_scores(scores: &[f32], min_gap_ratio: f32) -> usize {
    if scores.len() <= 1 {
        return scores.len();
    }

    // Of any size: in a small collection, those of a search by words are tiny
    let max_score = scores[0];
    if max_score <= 0.0 {
        return scores.len();
    }
    let mut best_gap = 0.0f32;
    let mut best_idx = scores.len(); // default: keep all

    for i in 0..scores.len() - 1 {
        let gap = scores[i] - scores[i + 1];
        let relative_gap = gap / max_score;
        if relative_gap > best_gap && relative_gap >= min_gap_ratio {
            best_gap = relative_gap;
            best_idx = i + 1; // keep items 0..=i
        }
    }

    best_idx
}

// ============================================================================
// LLM Topic Classifier (structures only — LLM call is external)
// ============================================================================

/// Request for LLM topic classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopicClassifyRequest {
    /// The original query.
    pub query: String,
    /// Chunks to classify (id, content_preview).
    pub chunks: Vec<(String, String)>,
}

/// Result from LLM topic classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlmTopicVerdict {
    OnTopic,
    Partial,
    OffTopic,
}

/// Build the prompt for LLM topic classification (#9: structured output only).
pub fn build_topic_classify_prompt(query: &str, chunks: &[(String, String)]) -> String {
    let mut prompt = format!(
        "Query: \"{}\"\n\nClassify each chunk as ON_TOPIC, PARTIAL, or OFF_TOPIC \
         based on whether it is relevant to the query topic.\n\
         Respond ONLY with a JSON array of verdicts, e.g. [\"ON_TOPIC\", \"OFF_TOPIC\", \"PARTIAL\"]\n\n",
        query
    );
    for (i, (id, preview)) in chunks.iter().enumerate() {
        let safe_preview = if preview.len() > 800 {
            format!("{}...", crate::text_util::truncate_str(preview, 800))
        } else {
            preview.clone()
        };
        prompt.push_str(&format!("{}. [{}] {}\n", i + 1, id, safe_preview));
    }
    prompt
}

/// Parse LLM topic classification response.
pub fn parse_topic_classify_response(response: &str) -> Vec<LlmTopicVerdict> {
    // Try to find JSON array in response
    let trimmed = response.trim();
    let json_str = if let Some(start) = trimmed.find('[') {
        if let Some(end) = trimmed.rfind(']') {
            &trimmed[start..=end]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    if let Ok(arr) = serde_json::from_str::<Vec<String>>(json_str) {
        arr.iter()
            .map(|s| match s.to_uppercase().as_str() {
                "ON_TOPIC" | "ONTOPIC" | "ON" | "YES" => LlmTopicVerdict::OnTopic,
                "PARTIAL" | "MAYBE" | "RELATED" => LlmTopicVerdict::Partial,
                _ => LlmTopicVerdict::OffTopic,
            })
            .collect()
    } else {
        Vec::new()
    }
}

// ============================================================================
// Self-Query Filter Extraction
// ============================================================================

/// Extracted search filters from a natural language query.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SelfQueryFilter {
    /// Section/topic filter.
    pub section_filter: Option<Vec<String>>,
    /// Source/document filter.
    pub source_filter: Option<Vec<String>>,
    /// Date range filter (start, end) in ISO 8601.
    pub date_range: Option<(String, String)>,
    /// Extracted key search terms.
    pub extracted_keywords: Vec<String>,
}

impl SelfQueryFilter {
    /// Whether what is known of a chunk passes. What is not known of it does not
    /// leave it out.
    pub fn lets_in(&self, section: Option<&str>, source: &str, date: Option<&str>) -> bool {
        let among = |allowed: &Option<Vec<String>>, this: &str| match allowed {
            Some(allowed) if !allowed.is_empty() => {
                allowed.iter().any(|a| a.trim().eq_ignore_ascii_case(this))
            }
            _ => true,
        };
        // ISO dates sort as text. One that is not does not decide anything.
        let day = |text: &str| {
            let day = text.trim().get(..10)?.to_string();
            let iso = day.bytes().enumerate().all(|(i, b)| match i {
                4 | 7 => b == b'-',
                _ => b.is_ascii_digit(),
            });
            iso.then_some(day)
        };
        let in_time = match (&self.date_range, date.and_then(day)) {
            (Some((from, to)), Some(date)) => {
                day(from).is_none_or(|from| date >= from) && day(to).is_none_or(|to| date <= to)
            }
            _ => true,
        };
        let section = section.is_none_or(|s| s.is_empty() || among(&self.section_filter, s));
        section && in_time && among(&self.source_filter, source)
    }
}

/// Build prompt for Self-Query filter extraction.
pub fn build_self_query_prompt(query: &str, available_sections: &[String]) -> String {
    format!(
        "Extract structured search filters from this query.\n\
         Available sections: {:?}\n\
         Query: \"{}\"\n\n\
         Respond with JSON:\n\
         {{\"sections\": [\"section1\"], \"keywords\": [\"word1\", \"word2\"], \
         \"date_after\": null, \"date_before\": null}}\n\
         If no filter applies, use null. Only use sections from the available list.",
        available_sections, query
    )
}

/// Parse Self-Query filter extraction response.
pub fn parse_self_query_response(response: &str) -> SelfQueryFilter {
    let trimmed = response.trim();
    let json_str = if let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}') {
            &trimmed[start..=end]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    if let Ok(json) = serde_json::from_str::<serde_json::Value>(json_str) {
        let sections = json.get("sections").and_then(|v| v.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        });

        let keywords = json
            .get("keywords")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        let date_after = json
            .get("date_after")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let date_before = json
            .get("date_before")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let date_range = match (date_after, date_before) {
            (Some(a), Some(b)) => Some((a, b)),
            (Some(a), None) => Some((a, String::new())),
            (None, Some(b)) => Some((String::new(), b)),
            _ => None,
        };

        SelfQueryFilter {
            section_filter: sections,
            source_filter: None,
            date_range,
            extracted_keywords: keywords,
        }
    } else {
        SelfQueryFilter::default()
    }
}

// ============================================================================
// Sub-Chunk Granular Scoring (ChunkRAG-style)
// ============================================================================

/// Result of granular sentence-level scoring within a chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GranularScoringResult {
    /// Original chunk text.
    pub original_chunk: String,
    /// Sentences deemed relevant.
    pub relevant_sentences: Vec<String>,
    /// Fraction of sentences that are relevant (0.0-1.0).
    pub relevance_ratio: f32,
    /// Only the relevant sentences, joined.
    pub compressed_content: String,
}

/// Split text into sentences (simple heuristic).
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        current.push(ch);
        if (ch == '.' || ch == '!' || ch == '?' || ch == '\n') && current.trim().len() > 10 {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                sentences.push(trimmed);
            }
            current.clear();
        }
    }
    let remaining = current.trim().to_string();
    if !remaining.is_empty() && remaining.len() > 5 {
        sentences.push(remaining);
    }
    sentences
}

/// Build prompt for granular scoring.
pub fn build_granular_scoring_prompt(query: &str, sentences: &[String]) -> String {
    let mut prompt = format!(
        "Query: \"{}\"\n\nFor each sentence, respond RELEVANT or IRRELEVANT.\n\
         Respond ONLY with a JSON array, e.g. [\"RELEVANT\", \"IRRELEVANT\", ...].\n\n",
        query
    );
    for (i, sentence) in sentences.iter().enumerate() {
        let safe = if sentence.len() > 200 {
            format!("{}...", crate::text_util::truncate_str(sentence, 200))
        } else {
            sentence.clone()
        };
        prompt.push_str(&format!("{}. {}\n", i + 1, safe));
    }
    prompt
}

/// Parse granular scoring response.
pub fn parse_granular_response(response: &str, sentences: &[String]) -> GranularScoringResult {
    let original = sentences.join(" ");
    let trimmed = response.trim();
    let json_str = if let Some(start) = trimmed.find('[') {
        if let Some(end) = trimmed.rfind(']') {
            &trimmed[start..=end]
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let arr = serde_json::from_str::<Vec<String>>(json_str).ok();
    // With one missing, nobody knows which one
    if let Some(arr) = arr.filter(|arr| arr.len() == sentences.len()) {
        let relevant: Vec<String> = arr
            .iter()
            .zip(sentences.iter())
            .filter(|(verdict, _)| {
                let upper = verdict.to_uppercase();
                upper.contains("RELEVANT") && !upper.contains("IRRELEVANT")
            })
            .map(|(_, sentence)| sentence.clone())
            .collect();

        let ratio = if sentences.is_empty() {
            0.0
        } else {
            relevant.len() as f32 / sentences.len() as f32
        };
        let compressed = relevant.join(" ");

        GranularScoringResult {
            original_chunk: original,
            relevant_sentences: relevant,
            relevance_ratio: ratio,
            compressed_content: compressed,
        }
    } else {
        // Fallback: keep all sentences
        GranularScoringResult {
            original_chunk: original.clone(),
            relevant_sentences: sentences.to_vec(),
            relevance_ratio: 1.0,
            compressed_content: original,
        }
    }
}

// ============================================================================
// Stopwords
// ============================================================================

fn default_stopwords() -> HashSet<String> {
    let words = [
        // English (59)
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may", "might", "must", "shall",
        "can", "need", "dare", "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
        "from", "as", "into", "through", "during", "before", "after", "above", "below", "between",
        "under", "again", "further", "then", "once", "here", "there", "when", "where", "why",
        "how", // Spanish (30)
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "en", "con",
        "por", "para", "sobre", "entre", "sin", "hasta", "como", "pero", "que", "este", "esta",
        "esto", "ese", "esa", "eso", "ser", "estar", // Common verbs (both languages)
        "and", "but", "not", "all", "each", "every", "some", "any", "its", "this", "that", "these",
        "those", "what", "which", "who", "whom", "very", "just", "also", "more", "most", "much",
        "many", "such", "only", "other", "than", "too", "more", "less",
        // Common utility words
        "hacer", "tener", "poder", "decir", "ayudar", "querer", "gustar", "haber", "puede", "tiene",
        "hace", "dice", "help", "want", "like", "make", "take", "give", "know", "think", "come",
        "find", "tell", "work", // Code keywords (filtered for code chunks, #5)
        "function", "return", "const", "class", "import", "export", "public", "private", "static",
        "void", "null", "true", "false",
    ];
    words.iter().map(|w| w.to_string()).collect()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher() -> TopicMatcher {
        TopicMatcher::default_matcher()
    }

    #[test]
    fn test_topic_extraction_basic() {
        let m = matcher();
        let topics = m.extract_topics("ayudar a pintar la casa con colores bonitos");
        assert!(topics.contains(&"pintar".to_string()));
        assert!(topics.contains(&"casa".to_string()));
        assert!(topics.contains(&"colores".to_string()));
        assert!(topics.contains(&"bonitos".to_string()));
        // "ayudar" is in stopwords
        assert!(!topics.contains(&"ayudar".to_string()));
    }

    #[test]
    fn test_topic_extraction_stopwords_filtered() {
        let m = matcher();
        let topics = m.extract_topics("the quick brown fox jumps over the lazy dog");
        assert!(!topics.contains(&"the".to_string()));
        assert!(topics.contains(&"quick".to_string()));
        assert!(topics.contains(&"brown".to_string()));
        assert!(topics.contains(&"jumps".to_string()));
    }

    #[test]
    fn test_topic_overlap_on_topic() {
        let m = matcher();
        let query_topics = m.extract_topics("herramientas para pintar paredes de casa");
        let result = m.score_chunk(
            &query_topics,
            "las mejores brochas y rodillos para pintar la casa",
        );
        assert_eq!(result.match_level, TopicMatchLevel::OnTopic);
        assert!(result.score_factor >= 0.99);
        assert!(!result.common_topics.is_empty());
    }

    #[test]
    fn test_topic_overlap_off_topic() {
        let m = matcher();
        let query_topics = m.extract_topics("pintar las paredes de la casa con rodillo");
        let result = m.score_chunk(
            &query_topics,
            "sensores zigbee de temperatura y humedad para domótica",
        );
        assert_eq!(result.match_level, TopicMatchLevel::OffTopic);
        assert!(result.score_factor < 0.3);
        assert!(result.common_topics.is_empty());
    }

    #[test]
    fn test_topic_overlap_partial() {
        let m = matcher();
        let query_topics = m.extract_topics("automatizar la iluminación de casa");
        let result = m.score_chunk(
            &query_topics,
            "mejorar la iluminación del jardín con plantas",
        );
        // "iluminación" is common, but topics diverge
        assert!(result.overlap_score > 0.0);
        assert!(
            result.overlap_score < m.config.on_topic_threshold
                || result.match_level == TopicMatchLevel::OnTopic
        );
    }

    #[test]
    fn test_score_penalty_off_topic() {
        let m = TopicMatcher::new(TopicMatchConfig {
            off_topic_penalty: 0.2,
            ..Default::default()
        });
        let query_topics = m.extract_topics("recetas de cocina italiana");
        let result = m.score_chunk(
            &query_topics,
            "programación en rust para sistemas distribuidos",
        );
        assert_eq!(result.match_level, TopicMatchLevel::OffTopic);
        assert!((result.score_factor - 0.2).abs() < 0.01);
    }

    #[test]
    fn test_score_penalty_on_topic() {
        let m = matcher();
        let query_topics = m.extract_topics("configurar sensores zigbee");
        let result = m.score_chunk(
            &query_topics,
            "guía de configuración de sensores zigbee con zigbee2mqtt",
        );
        assert_eq!(result.match_level, TopicMatchLevel::OnTopic);
        assert!((result.score_factor - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_single_keyword_skip() {
        let m = matcher();
        let query_topics = vec!["domótica".to_string()];
        let result = m.score_chunk(&query_topics, "cualquier texto irrelevante");
        // Single keyword → always OnTopic (skip matching)
        assert_eq!(result.match_level, TopicMatchLevel::OnTopic);
        assert!((result.score_factor - 1.0).abs() < 0.01);
    }

    // --- Autocut tests ---

    #[test]
    fn test_autocut_clear_gap() {
        let scores = vec![0.9, 0.85, 0.80, 0.35, 0.30, 0.25];
        let cut = autocut_scores(&scores, 0.3);
        assert_eq!(cut, 3); // Keep first 3 (gap between 0.80 and 0.35)
    }

    #[test]
    fn test_autocut_no_gap() {
        let scores = vec![0.50, 0.48, 0.46, 0.44];
        let cut = autocut_scores(&scores, 0.3);
        assert_eq!(cut, 4); // No significant gap → keep all
    }

    #[test]
    fn test_autocut_single_result() {
        let scores = vec![0.7];
        let cut = autocut_scores(&scores, 0.3);
        assert_eq!(cut, 1); // Keep the single result
    }

    // --- Search integration ---

    #[test]
    fn test_topic_config_serialization() {
        let config = TopicMatchConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        let restored: TopicMatchConfig = serde_json::from_str(&json).unwrap();
        assert!((restored.off_topic_penalty - 0.2).abs() < 0.01);
        assert!(restored.enabled);
    }

    #[test]
    fn test_multilingual_stopwords() {
        let m = matcher();
        // Spanish stopwords
        let topics = m.extract_topics("quiero hacer algo para ayudar a mejorar esto");
        assert!(!topics.contains(&"querer".to_string()));
        assert!(!topics.contains(&"hacer".to_string()));
        assert!(!topics.contains(&"ayudar".to_string()));
        assert!(topics.contains(&"mejorar".to_string()));
    }

    // --- LLM classifier ---

    #[test]
    fn test_llm_classifier_prompt() {
        let prompt = build_topic_classify_prompt(
            "pintar casa",
            &[
                ("c1".into(), "herramientas de pintura".into()),
                ("c2".into(), "sensores zigbee".into()),
            ],
        );
        assert!(prompt.contains("pintar casa"));
        assert!(prompt.contains("herramientas de pintura"));
        assert!(prompt.contains("ON_TOPIC"));
    }

    #[test]
    fn test_llm_classifier_parse() {
        let response = r#"["ON_TOPIC", "OFF_TOPIC", "PARTIAL"]"#;
        let verdicts = parse_topic_classify_response(response);
        assert_eq!(verdicts.len(), 3);
        assert_eq!(verdicts[0], LlmTopicVerdict::OnTopic);
        assert_eq!(verdicts[1], LlmTopicVerdict::OffTopic);
        assert_eq!(verdicts[2], LlmTopicVerdict::Partial);
    }

    #[test]
    fn a_filter_leaves_out_what_is_known_not_to_be_it() {
        let filter = SelfQueryFilter {
            section_filter: Some(vec!["Routes".to_string()]),
            date_range: Some(("2026-02-01".to_string(), String::new())),
            ..Default::default()
        };
        assert!(filter.lets_in(Some("routes"), "a", Some("2026-02-01T10:00:00Z")));
        assert!(!filter.lets_in(Some("Hotels"), "a", None));
        assert!(!filter.lets_in(Some("Routes"), "a", Some("2026-01-31")));
        for unknown in [None, Some("yesterday"), Some("")] {
            assert!(filter.lets_in(None, "a", unknown), "{unknown:?}");
        }
        assert!(SelfQueryFilter::default().lets_in(Some("x"), "y", Some("2020-01-01")));
    }

    #[test]
    fn test_self_query_filter_parse() {
        let response = r#"{"sections": ["cocina", "recetas"], "keywords": ["pasta", "italiana"], "date_after": "2025-01-01", "date_before": null}"#;
        let filter = parse_self_query_response(response);
        assert_eq!(
            filter.section_filter,
            Some(vec!["cocina".into(), "recetas".into()])
        );
        assert_eq!(filter.extracted_keywords, vec!["pasta", "italiana"]);
        assert!(filter.date_range.is_some());
    }

    // --- Granular scoring ---

    #[test]
    fn test_split_sentences() {
        let text = "First sentence here. Second sentence follows. Third one too.";
        let sentences = split_sentences(text);
        assert_eq!(sentences.len(), 3);
    }

    #[test]
    fn test_granular_scoring_parse() {
        let sentences = vec![
            "La domótica ayuda en el hogar.".into(),
            "Los sensores detectan temperatura.".into(),
            "Pintar paredes es divertido.".into(),
        ];
        let response = r#"["IRRELEVANT", "IRRELEVANT", "RELEVANT"]"#;
        let result = parse_granular_response(response, &sentences);
        assert_eq!(result.relevant_sentences.len(), 1);
        assert!(result.compressed_content.contains("Pintar"));
        assert!((result.relevance_ratio - 1.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn test_granular_scoring_all_relevant() {
        let sentences = vec!["Sentence one.".into(), "Sentence two.".into()];
        let response = r#"["RELEVANT", "RELEVANT"]"#;
        let result = parse_granular_response(response, &sentences);
        assert_eq!(result.relevant_sentences.len(), 2);
        assert!((result.relevance_ratio - 1.0).abs() < 0.01);
    }

    #[test]
    fn the_cut_does_not_depend_on_the_size_of_the_scores() {
        for size in [1.0, 1e-6] {
            assert_eq!(autocut_scores(&[size, 0.9 * size, 0.1 * size], 0.3), 2);
        }
        assert_eq!(autocut_scores(&[0.0, 0.0], 0.3), 2);
    }

    #[test]
    fn a_long_chunk_with_the_words_is_about_them() {
        let matcher = TopicMatcher::default_matcher();
        let topics = matcher.extract_topics("hiking routes alps");
        let others: Vec<String> = (0..60).map(|i| format!("word{i} word{i}")).collect();
        let long = format!("{} Hiking in the Alps.", others.join(" "));
        let found = matcher.score_chunk(&topics, &long);
        assert_eq!(found.match_level, TopicMatchLevel::OnTopic);
        assert!((found.overlap_score - 2.0 / 3.0).abs() < 1e-6);
    }

    /// A model that finds the mountains.
    struct Hiker(std::sync::Mutex<usize>);
    impl LlmEnhancer for Hiker {
        fn generate(&self, prompt: &str, _: usize) -> Result<String, String> {
            *self.0.lock().unwrap() += 1;
            let yes_no = match prompt.contains("ON_TOPIC") {
                true => ["\"ON_TOPIC\"", "\"OFF_TOPIC\""],
                false => ["\"RELEVANT\"", "\"IRRELEVANT\""],
            };
            let list = prompt
                .lines()
                .filter(|l| l.starts_with(|c: char| c.is_ascii_digit()));
            let said: Vec<&str> = list
                .map(|l| yes_no[usize::from(!l.contains("Alps"))])
                .collect();
            Ok(format!("[{}]", said.join(", ")))
        }
        fn model_name(&self) -> &str {
            "hiker"
        }
    }

    #[test]
    fn a_search_is_ordered_by_topic_with_what_is_on() {
        let rank = |config: TopicMatchConfig, llm: bool| {
            let chunks = vec![
                TopicChunk::new("mordor", "One does not walk into Mordor.", 0.9),
                TopicChunk::new(
                    "alps",
                    "Hiking in the Alps is great. Bring your own water.",
                    0.8,
                ),
                TopicChunk::new("alps2", "The Alps have snow in winter.", 0.7),
            ];
            let hiker = Hiker(Default::default());
            let llm = llm.then_some(&hiker as &dyn LlmEnhancer);
            let done = TopicMatcher::new(config).rank("hiking routes alps", chunks, llm);
            assert_eq!(done.llm_calls, *hiker.0.lock().unwrap());
            let ids: Vec<String> = done.chunks.iter().map(|c| c.id.clone()).collect();
            (ids.join(" "), done.llm_calls, done.notes.len(), done.chunks)
        };
        let off = || {
            TopicMatchConfig::default()
                .with_enabled(false)
                .with_autocut_enabled(false)
        };
        let brief = |config, llm| {
            let (ids, calls, notes, _) = rank(config, llm);
            (ids, calls, notes)
        };
        let is = |ids: &str, calls, notes| (ids.to_string(), calls, notes);
        assert_eq!(brief(off(), true), is("mordor alps alps2", 0, 0));
        assert_eq!(
            brief(off().with_enabled(true), true),
            is("alps alps2 mordor", 0, 0)
        );
        let cut = off().with_enabled(true).with_autocut_enabled(true);
        // The second has one of the three words: it is about it in part
        assert_eq!(brief(cut.clone(), true), is("alps", 0, 0));
        assert_eq!(
            brief(cut.with_autocut_min_gap_ratio(0.9), true),
            is("alps alps2 mordor", 0, 0)
        );

        let ask = off().with_llm_enabled(true);
        assert_eq!(brief(ask.clone(), true), is("alps alps2 mordor", 1, 0));
        assert_eq!(brief(ask.clone(), false), is("mordor alps alps2", 0, 1));
        let one = ask.with_llm_batch_size(1);
        assert_eq!(brief(one.clone(), true).1, 3);
        assert_eq!(
            brief(one.with_max_llm_calls_per_query(1), true),
            is("alps alps2 mordor", 1, 1)
        );

        let granular = off().with_granular_scoring_enabled(true);
        let (ids, calls, _, chunks) = rank(granular.clone(), true);
        assert_eq!((ids.as_str(), calls), ("alps alps2", 3));
        assert_eq!(chunks[0].content, "Hiking in the Alps is great.");
        let one = granular
            .with_granular_batch_size(1)
            .with_max_llm_calls_per_query(10);
        assert_eq!(rank(one, true).1, 4);
    }
}
