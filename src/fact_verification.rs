//! Fact verification
//!
//! Verify facts against known sources.

use std::collections::HashMap;

/// Verification result
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerificationStatus {
    /// Fact is verified true
    Verified,
    /// Fact is verified false
    Contradicted,
    /// Unable to verify
    Unverified,
    /// Partially supported
    PartiallySupported,
    /// Fact is outdated
    Outdated,
}

/// Verified fact
#[derive(Debug, Clone)]
pub struct VerifiedFact {
    pub claim: String,
    pub status: VerificationStatus,
    pub confidence: f64,
    pub sources: Vec<FactSource>,
    pub explanation: Option<String>,
    pub alternatives: Vec<String>,
}

/// Source for fact verification
#[derive(Debug, Clone)]
pub struct FactSource {
    pub id: String,
    pub name: String,
    pub content: String,
    pub reliability: f64,
    pub date: Option<String>,
}

impl FactSource {
    pub fn new(id: &str, name: &str, content: &str) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            content: content.to_string(),
            reliability: 0.8,
            date: None,
        }
    }

    pub fn with_reliability(mut self, reliability: f64) -> Self {
        self.reliability = reliability.clamp(0.0, 1.0);
        self
    }

    pub fn with_date(mut self, date: &str) -> Self {
        self.date = Some(date.to_string());
        self
    }
}

/// Fact verification configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct VerificationConfig {
    /// Minimum confidence for verification
    pub min_confidence: f64,
    /// Minimum sources for verification
    pub min_sources: usize,
    /// Weight for source reliability
    pub reliability_weight: f64,
    /// Whether a source whose date is older than `max_age_days` stops counting. If
    /// only those support a claim, it is `Outdated`. A source without a date, or with
    /// one that is not `YYYY-MM-DD`, counts.
    pub check_freshness: bool,
    /// Maximum age in days for fresh data
    pub max_age_days: u64,
}

with_setters!(VerificationConfig {
    with_min_confidence -> min_confidence: f64,
    with_min_sources -> min_sources: usize,
    with_reliability_weight -> reliability_weight: f64,
    with_check_freshness -> check_freshness: bool,
    with_max_age_days -> max_age_days: u64,
});

impl Default for VerificationConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.7,
            min_sources: 1,
            reliability_weight: 0.3,
            check_freshness: true,
            max_age_days: 365,
        }
    }
}

/// Fact verifier
pub struct FactVerifier {
    config: VerificationConfig,
    knowledge_base: HashMap<String, Vec<FactSource>>,
}

impl FactVerifier {
    pub fn new(config: VerificationConfig) -> Self {
        Self {
            config,
            knowledge_base: HashMap::new(),
        }
    }

    /// Add a source to the knowledge base
    pub fn add_source(&mut self, topic: &str, source: FactSource) {
        self.knowledge_base
            .entry(topic.to_lowercase())
            .or_default()
            .push(source);
    }

    /// Add multiple sources for a topic
    pub fn add_sources(&mut self, topic: &str, sources: Vec<FactSource>) {
        for source in sources {
            self.add_source(topic, source);
        }
    }

    /// Verify a claim
    pub fn verify(&self, claim: &str) -> VerifiedFact {
        let claim_lower = claim.to_lowercase();
        let keywords = self.extract_keywords(&claim_lower);

        // Find relevant sources
        let mut relevant_sources: Vec<&FactSource> = Vec::new();

        for (topic, sources) in &self.knowledge_base {
            if keywords
                .iter()
                .any(|k| topic.contains(k) || k.contains(topic))
            {
                relevant_sources.extend(sources.iter());
            }
        }

        if relevant_sources.is_empty() {
            return VerifiedFact {
                claim: claim.to_string(),
                status: VerificationStatus::Unverified,
                confidence: 0.0,
                sources: Vec::new(),
                explanation: Some("No relevant sources found".to_string()),
                alternatives: Vec::new(),
            };
        }

        // What is too old is only looked at if nothing newer says anything
        let (mut old, relevant_sources): (Vec<_>, Vec<_>) = relevant_sources
            .into_iter()
            .partition(|source| self.config.check_freshness && self.is_old(source));

        // Check each source
        let mut supports = 0;
        let mut contradicts = 0;
        let mut total_reliability = 0.0;
        let mut supporting_sources = Vec::new();

        for source in &relevant_sources {
            let (matches, contradicts_claim) = self.check_source(&claim_lower, source);

            if matches {
                supports += 1;
                total_reliability += source.reliability;
                supporting_sources.push((*source).clone());
            } else if contradicts_claim {
                contradicts += 1;
            }
        }

        if supports + contradicts == 0 {
            old.retain(|source| self.check_source(&claim_lower, source).0);
            if !old.is_empty() {
                let days = self.config.max_age_days;
                let n = old.len();
                return VerifiedFact {
                    claim: claim.to_string(),
                    status: VerificationStatus::Outdated,
                    confidence: 0.0,
                    sources: old.into_iter().cloned().collect(),
                    explanation: Some(format!(
                        "Supported by {n} sources, all of them more than {days} days old"
                    )),
                    alternatives: Vec::new(),
                };
            }
        }

        // Determine status
        let (status, confidence) = self.determine_status(
            supports,
            contradicts,
            relevant_sources.len(),
            total_reliability,
        );

        let explanation =
            self.generate_explanation(status, supports, contradicts, relevant_sources.len());

        VerifiedFact {
            claim: claim.to_string(),
            status,
            confidence,
            sources: supporting_sources,
            explanation: Some(explanation),
            alternatives: Vec::new(),
        }
    }

    /// Verify multiple claims
    pub fn verify_all(&self, claims: &[&str]) -> Vec<VerifiedFact> {
        claims.iter().map(|c| self.verify(c)).collect()
    }

    /// Extract claims from text
    pub fn extract_claims(&self, text: &str) -> Vec<String> {
        let mut claims = Vec::new();

        // Split into sentences
        for sentence in text.split(|c| c == '.' || c == '!' || c == '?') {
            let trimmed = sentence.trim();
            if trimmed.len() > 10 && self.is_factual_claim(trimmed) {
                claims.push(trimmed.to_string());
            }
        }

        claims
    }

    fn extract_keywords(&self, text: &str) -> Vec<String> {
        text.split_whitespace()
            .filter(|w| w.len() > 3)
            .filter(|w| !["the", "and", "that", "this", "with", "from", "have", "been"].contains(w))
            .map(|w| w.to_string())
            .collect()
    }

    /// Whether the date of a source is older than the configuration allows.
    fn is_old(&self, source: &FactSource) -> bool {
        let day = source.date.as_deref().and_then(|date| date.get(..10));
        let day = day.and_then(|day| chrono::NaiveDate::parse_from_str(day, "%Y-%m-%d").ok());
        day.is_some_and(|day| {
            let age = chrono::Utc::now().date_naive() - day;
            age.num_days() > i64::try_from(self.config.max_age_days).unwrap_or(i64::MAX)
        })
    }

    fn check_source(&self, claim: &str, source: &FactSource) -> (bool, bool) {
        let source_lower = source.content.to_lowercase();
        let claim_words: Vec<_> = claim.split_whitespace().collect();
        let source_words: Vec<_> = source_lower.split_whitespace().collect();

        // Count word overlap
        let overlap = claim_words
            .iter()
            .filter(|w| w.len() > 3)
            .filter(|w| {
                source_words
                    .iter()
                    .any(|sw| sw.contains(*w) || w.contains(sw))
            })
            .count();

        let overlap_ratio = overlap as f64 / claim_words.len().max(1) as f64;

        // Check for negation patterns
        let has_negation = source_lower.contains("not ")
            || source_lower.contains("never ")
            || source_lower.contains("false")
            || source_lower.contains("incorrect");

        let claim_has_negation = claim.contains("not ") || claim.contains("never ");

        // If both or neither have negation, they might agree
        let contradicts =
            (has_negation && !claim_has_negation) || (!has_negation && claim_has_negation);

        let matches = overlap_ratio > 0.3 && !contradicts;
        let contradicts_claim = overlap_ratio > 0.3 && contradicts;

        (matches, contradicts_claim)
    }

    fn determine_status(
        &self,
        supports: usize,
        contradicts: usize,
        total: usize,
        total_reliability: f64,
    ) -> (VerificationStatus, f64) {
        if supports == 0 && contradicts == 0 {
            return (VerificationStatus::Unverified, 0.0);
        }

        let support_ratio = supports as f64 / total as f64;
        let contradict_ratio = contradicts as f64 / total as f64;
        let avg_reliability = if supports > 0 {
            total_reliability / supports as f64
        } else {
            0.0
        };

        let confidence = (support_ratio * (1.0 - self.config.reliability_weight)
            + avg_reliability * self.config.reliability_weight)
            .clamp(0.0, 1.0);

        if supports >= self.config.min_sources && confidence >= self.config.min_confidence {
            if contradict_ratio > 0.3 {
                (VerificationStatus::PartiallySupported, confidence * 0.7)
            } else {
                (VerificationStatus::Verified, confidence)
            }
        } else if contradicts > supports {
            (VerificationStatus::Contradicted, contradict_ratio)
        } else if supports > 0 {
            (VerificationStatus::PartiallySupported, confidence * 0.5)
        } else {
            (VerificationStatus::Unverified, 0.0)
        }
    }

    fn generate_explanation(
        &self,
        status: VerificationStatus,
        supports: usize,
        contradicts: usize,
        total: usize,
    ) -> String {
        match status {
            VerificationStatus::Verified => {
                format!("Verified by {} of {} sources", supports, total)
            }
            VerificationStatus::Contradicted => {
                format!("Contradicted by {} of {} sources", contradicts, total)
            }
            VerificationStatus::PartiallySupported => {
                format!(
                    "Partially supported: {} support, {} contradict",
                    supports, contradicts
                )
            }
            VerificationStatus::Unverified => "Unable to verify - no matching sources".to_string(),
            VerificationStatus::Outdated => "Information may be outdated".to_string(),
        }
    }

    fn is_factual_claim(&self, text: &str) -> bool {
        let lower = text.to_lowercase();

        // Skip questions
        if text.ends_with('?') {
            return false;
        }

        // Skip opinions
        let opinion_markers = ["i think", "i believe", "in my opinion", "probably", "maybe"];
        if opinion_markers.iter().any(|m| lower.contains(m)) {
            return false;
        }

        // Check for factual indicators
        let factual_patterns = [
            "is ", "are ", "was ", "were ", "has ", "have ", "can ", "will ", "the ", "there ",
        ];

        factual_patterns.iter().any(|p| lower.contains(p))
    }
}

impl Default for FactVerifier {
    fn default() -> Self {
        Self::new(VerificationConfig::default())
    }
}

/// Builder for fact verifier
pub struct FactVerifierBuilder {
    config: VerificationConfig,
    sources: Vec<(String, FactSource)>,
}

impl FactVerifierBuilder {
    pub fn new() -> Self {
        Self {
            config: VerificationConfig::default(),
            sources: Vec::new(),
        }
    }

    pub fn min_confidence(mut self, confidence: f64) -> Self {
        self.config.min_confidence = confidence;
        self
    }

    pub fn min_sources(mut self, count: usize) -> Self {
        self.config.min_sources = count;
        self
    }

    pub fn add_source(mut self, topic: &str, source: FactSource) -> Self {
        self.sources.push((topic.to_string(), source));
        self
    }

    pub fn build(self) -> FactVerifier {
        let mut verifier = FactVerifier::new(self.config);
        for (topic, source) in self.sources {
            verifier.add_source(&topic, source);
        }
        verifier
    }
}

impl Default for FactVerifierBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Search-integrated verification (V83)
// =============================================================================

/// Result of search-based verification with source provenance.
#[derive(Debug, Clone)]
pub struct SearchVerifiedFact {
    /// The original fact verification result
    pub fact: VerifiedFact,
    /// Search results used for verification
    pub search_sources: Vec<SearchFactSource>,
    /// Total number of search results consulted
    pub results_consulted: usize,
}

/// A search result used as a verification source.
#[derive(Debug, Clone)]
pub struct SearchFactSource {
    /// Source label (e.g., "Web: example.com", "RAG: chunk #3")
    pub source: String,
    /// The text snippet from the search result
    pub snippet: String,
    /// Relevance to the claim (0.0-1.0)
    pub relevance: f64,
    /// Whether this source supports the claim
    pub supports: bool,
}

impl FactVerifier {
    /// Verify a claim using web search results.
    ///
    /// `claim` — the factual claim to verify.
    /// `search_results` — snippets from web search (title, source, snippet).
    pub fn verify_with_search(
        &self,
        claim: &str,
        search_results: &[(&str, &str, &str)], // (title, source, snippet)
    ) -> SearchVerifiedFact {
        let claim_lower = claim.to_lowercase();
        let claim_words: Vec<&str> = claim_lower.split_whitespace().collect();

        let mut supports = 0;
        let mut contradicts = 0;
        let mut search_sources = Vec::new();
        let mut supporting_facts = Vec::new();

        for (title, source, snippet) in search_results {
            let snippet_lower = snippet.to_lowercase();
            let snippet_words: Vec<&str> = snippet_lower.split_whitespace().collect();

            // Compute word overlap
            let overlap = claim_words
                .iter()
                .filter(|w| w.len() > 3)
                .filter(|w| {
                    snippet_words
                        .iter()
                        .any(|sw| sw.contains(*w) || w.contains(sw))
                })
                .count();

            let overlap_ratio = overlap as f64 / claim_words.len().max(1) as f64;

            if overlap_ratio > 0.2 {
                // Check for negation mismatch
                let has_neg_claim = claim_lower.contains("not ") || claim_lower.contains("never ");
                let has_neg_source = snippet_lower.contains("not ")
                    || snippet_lower.contains("never ")
                    || snippet_lower.contains("false")
                    || snippet_lower.contains("incorrect");

                let source_supports = has_neg_claim == has_neg_source;

                if source_supports {
                    supports += 1;
                    supporting_facts.push(FactSource::new(source, title, snippet));
                } else {
                    contradicts += 1;
                }

                search_sources.push(SearchFactSource {
                    source: format!("Web: {}", source),
                    snippet: snippet.to_string(),
                    relevance: overlap_ratio,
                    supports: source_supports,
                });
            }
        }

        // Determine status
        let (status, confidence) = if supports > 0 && contradicts == 0 {
            (
                VerificationStatus::Verified,
                (supports as f64 / search_results.len().max(1) as f64).min(1.0),
            )
        } else if contradicts > supports {
            (
                VerificationStatus::Contradicted,
                contradicts as f64 / search_results.len().max(1) as f64,
            )
        } else if supports > 0 {
            (
                VerificationStatus::PartiallySupported,
                (supports as f64 / (supports + contradicts) as f64) * 0.7,
            )
        } else {
            (VerificationStatus::Unverified, 0.0)
        };

        let fact = VerifiedFact {
            claim: claim.to_string(),
            status,
            confidence,
            sources: supporting_facts,
            explanation: Some(format!(
                "Web search: {} supporting, {} contradicting out of {} consulted",
                supports,
                contradicts,
                search_results.len()
            )),
            alternatives: Vec::new(),
        };

        SearchVerifiedFact {
            fact,
            search_sources,
            results_consulted: search_results.len(),
        }
    }

    /// Verify a claim using RAG chunks as evidence.
    ///
    /// `claim` — the factual claim to verify.
    /// `rag_chunks` — retrieved chunks from knowledge base (chunk_id, content).
    pub fn verify_with_rag(
        &self,
        claim: &str,
        rag_chunks: &[(&str, &str)], // (chunk_id, content)
    ) -> SearchVerifiedFact {
        let claim_lower = claim.to_lowercase();
        let claim_words: Vec<&str> = claim_lower.split_whitespace().collect();

        let mut supports = 0;
        let mut contradicts = 0;
        let mut search_sources = Vec::new();
        let mut supporting_facts = Vec::new();

        for (chunk_id, content) in rag_chunks {
            let content_lower = content.to_lowercase();
            let content_words: Vec<&str> = content_lower.split_whitespace().collect();

            let overlap = claim_words
                .iter()
                .filter(|w| w.len() > 3)
                .filter(|w| {
                    content_words
                        .iter()
                        .any(|cw| cw.contains(*w) || w.contains(cw))
                })
                .count();

            let overlap_ratio = overlap as f64 / claim_words.len().max(1) as f64;

            if overlap_ratio > 0.2 {
                let has_neg_claim = claim_lower.contains("not ") || claim_lower.contains("never ");
                let has_neg_content = content_lower.contains("not ")
                    || content_lower.contains("never ")
                    || content_lower.contains("false")
                    || content_lower.contains("incorrect");

                let source_supports = has_neg_claim == has_neg_content;

                if source_supports {
                    supports += 1;
                    supporting_facts.push(FactSource::new(
                        chunk_id,
                        &format!("RAG chunk {}", chunk_id),
                        content,
                    ));
                } else {
                    contradicts += 1;
                }

                search_sources.push(SearchFactSource {
                    source: format!("RAG: {}", chunk_id),
                    snippet: content.to_string(),
                    relevance: overlap_ratio,
                    supports: source_supports,
                });
            }
        }

        let (status, confidence) = if supports > 0 && contradicts == 0 {
            (
                VerificationStatus::Verified,
                (supports as f64 / rag_chunks.len().max(1) as f64).min(1.0),
            )
        } else if contradicts > supports {
            (
                VerificationStatus::Contradicted,
                contradicts as f64 / rag_chunks.len().max(1) as f64,
            )
        } else if supports > 0 {
            (
                VerificationStatus::PartiallySupported,
                (supports as f64 / (supports + contradicts) as f64) * 0.7,
            )
        } else {
            (VerificationStatus::Unverified, 0.0)
        };

        let fact = VerifiedFact {
            claim: claim.to_string(),
            status,
            confidence,
            sources: supporting_facts,
            explanation: Some(format!(
                "RAG verification: {} supporting, {} contradicting out of {} chunks",
                supports,
                contradicts,
                rag_chunks.len()
            )),
            alternatives: Vec::new(),
        };

        SearchVerifiedFact {
            fact,
            search_sources,
            results_consulted: rag_chunks.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verification() {
        let mut verifier = FactVerifier::default();

        verifier.add_source(
            "python",
            FactSource::new(
                "wiki",
                "Wikipedia",
                "Python is a high-level programming language created by Guido van Rossum.",
            ),
        );

        let result = verifier.verify("Python is a programming language");
        assert_eq!(result.status, VerificationStatus::Verified);
    }

    #[test]
    fn test_unverified() {
        let verifier = FactVerifier::default();

        let result = verifier.verify("Unknown random fact");
        assert_eq!(result.status, VerificationStatus::Unverified);
    }

    #[test]
    fn test_claim_extraction() {
        let verifier = FactVerifier::default();

        let text = "Python is a programming language. It was created in 1991. Do you like it?";
        let claims = verifier.extract_claims(text);

        assert!(claims.len() >= 2);
        assert!(claims.iter().any(|c| c.contains("programming")));
    }

    #[test]
    fn test_multiple_sources() {
        let mut verifier = FactVerifier::default();
        verifier.add_sources(
            "rust",
            vec![
                FactSource::new("s1", "Doc1", "Rust is a systems programming language"),
                FactSource::new(
                    "s2",
                    "Doc2",
                    "Rust is a programming language focused on safety",
                ),
            ],
        );
        let result = verifier.verify("Rust is a programming language");
        assert_eq!(result.status, VerificationStatus::Verified);
        assert!(result.confidence > 0.0);
    }

    #[test]
    fn test_verify_all() {
        let mut verifier = FactVerifier::default();
        verifier.add_source(
            "python",
            FactSource::new("w", "Wiki", "Python is a programming language"),
        );
        let results = verifier.verify_all(&["Python is a language", "Unknown fact xyz"]);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_verification_config_defaults() {
        let config = VerificationConfig::default();
        assert!((config.min_confidence - 0.7).abs() < f64::EPSILON);
        assert_eq!(config.min_sources, 1);
        assert!(config.check_freshness);
        assert_eq!(config.max_age_days, 365);
    }

    #[test]
    fn test_source_builder() {
        let src = FactSource::new("id1", "Name", "Content")
            .with_reliability(0.95)
            .with_date("2026-01-01");
        assert!((src.reliability - 0.95).abs() < f64::EPSILON);
        assert_eq!(src.date.as_deref(), Some("2026-01-01"));

        // Clamp test
        let clamped = FactSource::new("id2", "N", "C").with_reliability(1.5);
        assert!((clamped.reliability - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_extract_claims_filters_opinions() {
        let verifier = FactVerifier::default();
        let text =
            "I think AI is great. Python is a programming language. Maybe it rains tomorrow.";
        let claims = verifier.extract_claims(text);
        // "I think..." and "Maybe..." should be filtered out
        for claim in &claims {
            assert!(!claim.to_lowercase().contains("i think"));
            assert!(!claim.to_lowercase().contains("maybe"));
        }
    }

    #[test]
    fn test_builder_defaults() {
        let verifier = FactVerifierBuilder::default().build();
        let result = verifier.verify("anything");
        assert_eq!(result.status, VerificationStatus::Unverified);
    }

    #[test]
    fn test_builder() {
        let verifier = FactVerifierBuilder::new()
            .min_confidence(0.8)
            .min_sources(2)
            .add_source("test", FactSource::new("s1", "Source", "Test content"))
            .build();

        assert_eq!(verifier.config.min_confidence, 0.8);
    }

    // === V83: verify_with_search / verify_with_rag ===

    #[test]
    fn test_verify_with_search_supported() {
        let verifier = FactVerifier::default();
        let results = vec![
            (
                "Python Wikipedia",
                "wikipedia.org",
                "Python is a programming language",
            ),
            (
                "Python docs",
                "python.org",
                "Python is a high-level language",
            ),
        ];
        let sv = verifier.verify_with_search("Python is a programming language", &results);
        assert_eq!(sv.fact.status, VerificationStatus::Verified);
        assert!(sv.fact.confidence > 0.0);
        assert_eq!(sv.results_consulted, 2);
    }

    #[test]
    fn test_verify_with_search_contradicted() {
        let verifier = FactVerifier::default();
        let results = vec![(
            "Fact check",
            "factcheck.org",
            "It is not true and incorrect that the earth is flat",
        )];
        let sv = verifier.verify_with_search("The earth is flat", &results);
        assert_eq!(sv.fact.status, VerificationStatus::Contradicted);
    }

    #[test]
    fn test_verify_with_search_unverified() {
        let verifier = FactVerifier::default();
        let results: Vec<(&str, &str, &str)> = Vec::new();
        let sv = verifier.verify_with_search("Some obscure claim", &results);
        assert_eq!(sv.fact.status, VerificationStatus::Unverified);
        assert_eq!(sv.results_consulted, 0);
    }

    #[test]
    fn test_verify_with_rag_supported() {
        let verifier = FactVerifier::default();
        let chunks = vec![
            (
                "chunk1",
                "Rust is a systems programming language focused on safety",
            ),
            ("chunk2", "Rust was first released in 2015"),
        ];
        let sv = verifier.verify_with_rag("Rust is a systems programming language", &chunks);
        assert_eq!(sv.fact.status, VerificationStatus::Verified);
        assert!(!sv.search_sources.is_empty());
        assert!(sv.search_sources[0].source.starts_with("RAG:"));
    }

    #[test]
    fn test_verify_with_rag_unverified() {
        let verifier = FactVerifier::default();
        let chunks = vec![("chunk1", "Completely unrelated content about cooking")];
        let sv = verifier.verify_with_rag("Quantum computing uses qubits", &chunks);
        assert_eq!(sv.fact.status, VerificationStatus::Unverified);
    }

    #[test]
    fn an_old_source_does_not_verify_anything() {
        let day = |days: i64| {
            let day = chrono::Utc::now().date_naive() - chrono::Duration::days(days);
            day.format("%Y-%m-%d").to_string()
        };
        let verify = |config: VerificationConfig, dates: &[Option<String>]| {
            let mut verifier = FactVerifier::new(config);
            for date in dates {
                let mut source = FactSource::new("w", "Wiki", "python is a language");
                source.date = date.clone();
                verifier.add_source("python", source);
            }
            let fact = verifier.verify("python is a language");
            (fact.status, fact.sources.len())
        };
        let config = VerificationConfig::default;
        let old = Some(day(400));
        let new = Some(format!("{}T10:00:00Z", day(300)));
        let verified = |n| (VerificationStatus::Verified, n);
        assert_eq!(verify(config(), std::slice::from_ref(&new)), verified(1));
        assert_eq!(
            verify(config(), &[None, Some("last year".to_string())]),
            verified(2)
        );
        assert_eq!(
            verify(config(), std::slice::from_ref(&old)),
            (VerificationStatus::Outdated, 1)
        );
        assert_eq!(verify(config(), &[old.clone(), new]), verified(1));
        assert_eq!(
            verify(config().with_max_age_days(500), std::slice::from_ref(&old)),
            verified(1)
        );
        assert_eq!(
            verify(config().with_check_freshness(false), &[old]),
            verified(1)
        );
    }
}
