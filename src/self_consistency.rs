//! Self-consistency via multi-sampling
//!
//! This module provides self-consistency checking by running the same
//! query multiple times and taking the consensus answer.
//!
//! # Features
//!
//! - **Multi-sampling**: Generate multiple responses
//! - **Consensus finding**: Find the most consistent answer
//! - **Confidence scoring**: Rate confidence based on agreement
//! - **Parallel execution**: Sample in parallel for speed

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Configuration for self-consistency
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ConsistencyConfig {
    /// Number of samples to generate
    pub num_samples: usize,
    /// Temperature for sampling (higher = more diverse)
    pub temperature: f32,
    /// Minimum agreement ratio for consensus
    pub min_consensus: f64,
    /// Whether [`ConsistencyChecker::check_parallel`] asks for all the samples at once
    pub parallel: bool,
    /// Longest that a sample may take. One that takes longer does not count: it is not
    /// interrupted, because the function that asks the model is yours.
    pub sample_timeout: Duration,
    /// Similarity threshold for grouping answers
    pub similarity_threshold: f64,
}

impl Default for ConsistencyConfig {
    fn default() -> Self {
        Self {
            num_samples: 5,
            temperature: 0.7,
            min_consensus: 0.6,
            parallel: true,
            sample_timeout: Duration::from_secs(60),
            similarity_threshold: 0.85,
        }
    }
}

/// A single sample response
#[derive(Debug, Clone)]
pub struct Sample {
    /// Sample index
    pub index: usize,
    /// The response text
    pub response: String,
    /// Time taken to generate
    pub duration: Duration,
    /// Whether it was successful
    pub success: bool,
    /// Error if failed
    pub error: Option<String>,
}

/// A group of similar answers
#[derive(Debug, Clone)]
pub struct AnswerGroup {
    /// Representative answer for this group
    pub representative: String,
    /// All answers in this group
    pub answers: Vec<String>,
    /// Count of answers in this group
    pub count: usize,
    /// Ratio of total samples
    pub ratio: f64,
}

/// Result of self-consistency check
#[derive(Debug, Clone)]
pub struct ConsistencyResult {
    /// The prompt used
    pub prompt: String,
    /// All samples collected
    pub samples: Vec<Sample>,
    /// Groups of similar answers
    pub groups: Vec<AnswerGroup>,
    /// The consensus answer (if found)
    pub consensus: Option<String>,
    /// Confidence score (0.0-1.0)
    pub confidence: f64,
    /// Total time taken
    pub total_duration: Duration,
    /// Number of successful samples
    pub successful_samples: usize,
    /// Whether consensus was reached
    pub has_consensus: bool,
}

/// Self-consistency checker
#[derive(Debug)]
pub struct ConsistencyChecker {
    config: ConsistencyConfig,
}

impl ConsistencyConfig {
    /// Ask for the sample `index`.
    fn sample(&self, index: usize, ask: impl FnOnce(f32) -> Result<String, String>) -> Sample {
        let start = Instant::now();
        let mut result = ask(self.temperature);
        let duration = start.elapsed();
        if duration > self.sample_timeout {
            let limit = self.sample_timeout;
            result = Err(format!(
                "the sample took {duration:?}, and it may take {limit:?}"
            ));
        }
        Sample {
            index,
            duration,
            success: result.is_ok(),
            error: result.as_ref().err().cloned(),
            response: result.unwrap_or_default(),
        }
    }
}

impl ConsistencyChecker {
    /// Create a new consistency checker
    pub fn new(config: ConsistencyConfig) -> Self {
        Self { config }
    }

    /// Check self-consistency of a prompt
    pub fn check<F>(&self, prompt: &str, model: &str, generate: F) -> ConsistencyResult
    where
        F: Fn(&str, &str, f32) -> Result<String, String>,
    {
        let start = Instant::now();
        let samples = (0..self.config.num_samples)
            .map(|i| {
                self.config
                    .sample(i, |temperature| generate(prompt, model, temperature))
            })
            .collect();
        self.judge(prompt, samples, start)
    }

    /// Check self-consistency of a prompt with a function that can be called from
    /// several threads: with `parallel`, all the samples are asked for at once.
    pub fn check_parallel<F>(&self, prompt: &str, model: &str, generate: F) -> ConsistencyResult
    where
        F: Fn(&str, &str, f32) -> Result<String, String> + Sync,
    {
        if !self.config.parallel {
            return self.check(prompt, model, generate);
        }
        let start = Instant::now();
        let ask = |temperature: f32| generate(prompt, model, temperature);
        let samples = std::thread::scope(|scope| {
            let ask = &ask;
            let running: Vec<_> = (0..self.config.num_samples)
                .map(|i| scope.spawn(move || self.config.sample(i, ask)))
                .collect();
            let done = running.into_iter().enumerate();
            done.map(|(index, sample)| {
                sample.join().unwrap_or_else(|_| Sample {
                    index,
                    duration: start.elapsed(),
                    success: false,
                    error: Some("the function that asks the model panicked".to_string()),
                    response: String::new(),
                })
            })
            .collect()
        });
        self.judge(prompt, samples, start)
    }

    /// What a group of samples agree on.
    fn judge(&self, prompt: &str, samples: Vec<Sample>, start: Instant) -> ConsistencyResult {
        // Group similar answers
        let successful_count = samples.iter().filter(|s| s.success).count();
        let successful_refs: Vec<_> = samples.iter().filter(|s| s.success).collect();
        let groups = self.group_answers(&successful_refs);

        // Find consensus
        let (consensus, confidence) = self.find_consensus(&groups);
        let has_consensus = consensus.is_some() && confidence >= self.config.min_consensus;
        let total_duration = start.elapsed();

        ConsistencyResult {
            prompt: prompt.to_string(),
            samples,
            groups: groups.clone(),
            consensus: consensus.clone(),
            confidence,
            total_duration,
            successful_samples: successful_count,
            has_consensus,
        }
    }

    /// Group similar answers together
    fn group_answers(&self, samples: &[&Sample]) -> Vec<AnswerGroup> {
        if samples.is_empty() {
            return Vec::new();
        }

        let mut groups: Vec<AnswerGroup> = Vec::new();

        for sample in samples {
            let mut found_group = false;

            // Try to add to existing group
            for group in &mut groups {
                if self.are_similar(&sample.response, &group.representative) {
                    group.answers.push(sample.response.clone());
                    group.count += 1;
                    found_group = true;
                    break;
                }
            }

            // Create new group if no match
            if !found_group {
                groups.push(AnswerGroup {
                    representative: sample.response.clone(),
                    answers: vec![sample.response.clone()],
                    count: 1,
                    ratio: 0.0,
                });
            }
        }

        // Calculate ratios
        let total = samples.len() as f64;
        for group in &mut groups {
            group.ratio = group.count as f64 / total;
        }

        // Sort by count (descending)
        groups.sort_by_key(|e| std::cmp::Reverse(e.count));

        groups
    }

    /// Find consensus answer from groups
    fn find_consensus(&self, groups: &[AnswerGroup]) -> (Option<String>, f64) {
        if groups.is_empty() {
            return (None, 0.0);
        }

        let top_group = &groups[0];

        if top_group.ratio >= self.config.min_consensus {
            (Some(top_group.representative.clone()), top_group.ratio)
        } else {
            // Still return top answer but with lower confidence
            (Some(top_group.representative.clone()), top_group.ratio)
        }
    }

    /// Check if two answers are similar
    fn are_similar(&self, a: &str, b: &str) -> bool {
        if a == b {
            return true;
        }

        // Normalize and compare
        let a_norm = normalize_answer(a);
        let b_norm = normalize_answer(b);

        if a_norm == b_norm {
            return true;
        }

        // Check Jaccard similarity
        let similarity = jaccard_similarity(&a_norm, &b_norm);
        similarity >= self.config.similarity_threshold
    }
}

impl Default for ConsistencyChecker {
    fn default() -> Self {
        Self::new(ConsistencyConfig::default())
    }
}

/// Normalize an answer for comparison
fn normalize_answer(answer: &str) -> String {
    answer
        .to_lowercase()
        .trim()
        .lines()
        .map(|l| l.trim())
        .collect::<Vec<_>>()
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Calculate Jaccard similarity between two strings
fn jaccard_similarity(a: &str, b: &str) -> f64 {
    let words_a: std::collections::HashSet<_> = a.split_whitespace().collect();
    let words_b: std::collections::HashSet<_> = b.split_whitespace().collect();

    if words_a.is_empty() && words_b.is_empty() {
        return 1.0;
    }

    let intersection = words_a.intersection(&words_b).count();
    let union = words_a.union(&words_b).count();

    if union == 0 {
        return 0.0;
    }

    intersection as f64 / union as f64
}

/// Voting-based consistency for categorical answers
#[derive(Debug)]
pub struct VotingConsistency {
    config: ConsistencyConfig,
}

impl VotingConsistency {
    /// Create a new voting consistency checker
    pub fn new(config: ConsistencyConfig) -> Self {
        Self { config }
    }

    /// Run voting-based consistency check
    pub fn vote<F>(&self, prompt: &str, model: &str, generate: F) -> VotingResult
    where
        F: Fn(&str, &str, f32) -> Result<String, String>,
    {
        let start = Instant::now();
        let mut votes: HashMap<String, usize> = HashMap::new();
        let mut samples = Vec::new();

        for i in 0..self.config.num_samples {
            let ask = |temperature: f32| generate(prompt, model, temperature);
            let sample = self.config.sample(i, ask);
            if sample.success {
                // Extract the answer (first word or line)
                let answer = extract_categorical_answer(&sample.response);
                *votes.entry(answer).or_insert(0) += 1;
            }
            samples.push(sample);
        }

        // Find winner
        let total_votes: usize = votes.values().sum();
        let winner = votes
            .iter()
            .max_by_key(|(_, v)| *v)
            .map(|(k, v)| (k.clone(), *v));

        let (answer, vote_count) = winner.unwrap_or((String::new(), 0));
        let confidence = if total_votes > 0 {
            vote_count as f64 / total_votes as f64
        } else {
            0.0
        };

        VotingResult {
            prompt: prompt.to_string(),
            samples,
            votes,
            winner: if confidence >= self.config.min_consensus {
                Some(answer.clone())
            } else {
                None
            },
            winner_votes: vote_count,
            total_votes,
            confidence,
            total_duration: start.elapsed(),
        }
    }
}

/// Result of voting-based consistency
#[derive(Debug, Clone)]
pub struct VotingResult {
    /// The prompt used
    pub prompt: String,
    /// All samples
    pub samples: Vec<Sample>,
    /// Vote counts per answer
    pub votes: HashMap<String, usize>,
    /// Winning answer (if consensus reached)
    pub winner: Option<String>,
    /// Votes for winner
    pub winner_votes: usize,
    /// Total votes cast
    pub total_votes: usize,
    /// Confidence (winner votes / total)
    pub confidence: f64,
    /// Total time
    pub total_duration: Duration,
}

/// Extract categorical answer from response
fn extract_categorical_answer(response: &str) -> String {
    // Try to extract first word or letter as category
    let trimmed = response.trim();

    // Handle "(A)" pattern first
    if trimmed.starts_with('(') {
        if let Some(second_char) = trimmed.chars().nth(1) {
            if second_char.is_ascii_alphabetic() {
                if let Some(third_char) = trimmed.chars().nth(2) {
                    if third_char == ')' {
                        return second_char.to_string().to_uppercase();
                    }
                }
            }
        }
    }

    // Common patterns for categorical answers
    // "A)" or "A:" or "(A)" or just "A"
    if let Some(first_char) = trimmed.chars().next() {
        if first_char.is_ascii_alphabetic() {
            let second = trimmed.chars().nth(1);
            match second {
                Some(')') | Some(':') | Some('.') | Some(' ') | None => {
                    return first_char.to_string().to_uppercase();
                }
                _ => {}
            }
        }
    }

    // Try first word
    trimmed
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_uppercase()
}

/// Builder for consistency configuration
#[derive(Debug)]
#[non_exhaustive]
pub struct ConsistencyConfigBuilder {
    config: ConsistencyConfig,
}

impl ConsistencyConfigBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            config: ConsistencyConfig::default(),
        }
    }

    /// Set number of samples
    pub fn samples(mut self, n: usize) -> Self {
        self.config.num_samples = n;
        self
    }

    /// Set temperature
    pub fn temperature(mut self, temp: f32) -> Self {
        self.config.temperature = temp;
        self
    }

    /// Set minimum consensus ratio
    pub fn min_consensus(mut self, ratio: f64) -> Self {
        self.config.min_consensus = ratio;
        self
    }

    /// Set similarity threshold
    pub fn similarity_threshold(mut self, threshold: f64) -> Self {
        self.config.similarity_threshold = threshold;
        self
    }

    /// Enable/disable parallel sampling
    pub fn parallel(mut self, enabled: bool) -> Self {
        self.config.parallel = enabled;
        self
    }

    /// Set sample timeout
    pub fn timeout(mut self, duration: Duration) -> Self {
        self.config.sample_timeout = duration;
        self
    }

    /// Build the configuration
    pub fn build(self) -> ConsistencyConfig {
        self.config
    }
}

impl Default for ConsistencyConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Aggregator for combining multiple consistency results
#[derive(Debug)]
pub struct ConsistencyAggregator {
    results: Vec<ConsistencyResult>,
}

impl ConsistencyAggregator {
    /// Create a new aggregator
    pub fn new() -> Self {
        Self {
            results: Vec::new(),
        }
    }

    /// Add a result
    pub fn add(&mut self, result: ConsistencyResult) {
        self.results.push(result);
    }

    /// Get overall statistics
    pub fn stats(&self) -> AggregatedStats {
        let total = self.results.len();
        let with_consensus = self.results.iter().filter(|r| r.has_consensus).count();
        let avg_confidence = if total > 0 {
            self.results.iter().map(|r| r.confidence).sum::<f64>() / total as f64
        } else {
            0.0
        };

        let avg_duration = if total > 0 {
            let total_duration: Duration = self.results.iter().map(|r| r.total_duration).sum();
            total_duration / total as u32
        } else {
            Duration::ZERO
        };

        AggregatedStats {
            total_checks: total,
            checks_with_consensus: with_consensus,
            consensus_rate: if total > 0 {
                with_consensus as f64 / total as f64
            } else {
                0.0
            },
            average_confidence: avg_confidence,
            average_duration: avg_duration,
        }
    }
}

impl Default for ConsistencyAggregator {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Divergence Metrics (V83)
// =============================================================================

/// Recommendation based on divergence analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConsistencyRecommendation {
    /// High consistency — safe to use the consensus answer
    High,
    /// Medium consistency — usable but consider caveats
    Medium,
    /// Low consistency — treat answer with caution
    Low,
    /// Abstain — too much divergence, do not use
    Abstain,
}

impl ConsistencyRecommendation {
    /// Human-readable label for the recommendation.
    pub fn label(&self) -> &'static str {
        match self {
            Self::High => "High consistency — safe to use",
            Self::Medium => "Medium consistency — usable with caveats",
            Self::Low => "Low consistency — treat with caution",
            Self::Abstain => "Abstain — too much divergence",
        }
    }
}

/// Divergence metrics for self-consistency results.
///
/// Quantifies how much the sampled answers diverge from each other,
/// providing richer signal than a simple consensus boolean.
#[derive(Debug, Clone)]
pub struct DivergenceMetrics {
    /// Shannon entropy of the answer distribution (0 = all identical, higher = more diverse).
    pub entropy: f64,
    /// Maximum group ratio (fraction of samples in the largest group).
    pub max_group_ratio: f64,
    /// Number of distinct answer groups.
    pub distinct_groups: usize,
    /// Overall recommendation based on the metrics.
    pub recommendation: ConsistencyRecommendation,
    /// Effective number of distinct answers (2^entropy).
    pub effective_distinct: f64,
}

impl ConsistencyResult {
    /// Compute divergence metrics from the consistency result.
    ///
    /// Uses the answer groups to compute entropy and derive a recommendation.
    pub fn measure_divergence(&self) -> DivergenceMetrics {
        let total = self.successful_samples;
        let distinct_groups = self.groups.len();

        if total == 0 || distinct_groups == 0 {
            return DivergenceMetrics {
                entropy: 0.0,
                max_group_ratio: 0.0,
                distinct_groups: 0,
                recommendation: ConsistencyRecommendation::Abstain,
                effective_distinct: 1.0,
            };
        }

        // Shannon entropy: H = -sum(p_i * log2(p_i))
        let mut entropy = 0.0_f64;
        for group in &self.groups {
            let p = group.count as f64 / total as f64;
            if p > 0.0 {
                entropy -= p * p.log2();
            }
        }

        let max_group_ratio = self.groups.iter().map(|g| g.ratio).fold(0.0_f64, f64::max);

        let effective_distinct = 2.0_f64.powf(entropy);

        // Derive recommendation
        let recommendation = if max_group_ratio >= 0.8 && entropy < 1.0 {
            ConsistencyRecommendation::High
        } else if max_group_ratio >= 0.5 && entropy < 1.5 {
            ConsistencyRecommendation::Medium
        } else if max_group_ratio >= 0.3 {
            ConsistencyRecommendation::Low
        } else {
            ConsistencyRecommendation::Abstain
        };

        DivergenceMetrics {
            entropy,
            max_group_ratio,
            distinct_groups,
            recommendation,
            effective_distinct,
        }
    }
}

/// Aggregated statistics
#[derive(Debug, Clone)]
pub struct AggregatedStats {
    /// Total consistency checks performed
    pub total_checks: usize,
    /// Checks that reached consensus
    pub checks_with_consensus: usize,
    /// Rate of reaching consensus
    pub consensus_rate: f64,
    /// Average confidence score
    pub average_confidence: f64,
    /// Average time per check
    pub average_duration: Duration,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_consistency_checker_creation() {
        let checker = ConsistencyChecker::default();
        assert_eq!(checker.config.num_samples, 5);
    }

    #[test]
    fn test_normalize_answer() {
        let answer = "  Hello   World\n  Test  ";
        let normalized = normalize_answer(answer);
        assert_eq!(normalized, "hello world test");
    }

    #[test]
    fn test_jaccard_similarity() {
        let a = "hello world test";
        let b = "hello world";
        let similarity = jaccard_similarity(a, b);
        assert!(similarity > 0.5 && similarity < 1.0);

        let c = "hello world test";
        let d = "hello world test";
        assert!((jaccard_similarity(c, d) - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_consistency_check() {
        let checker = ConsistencyChecker::default();

        let result = checker.check("What is 2+2?", "model", |_, _, _| Ok("4".to_string()));

        assert!(result.successful_samples > 0);
        assert!(result.has_consensus);
        assert!(result.confidence >= 0.8); // All same answer
    }

    #[test]
    fn test_voting_consistency() {
        let voting = VotingConsistency::new(ConsistencyConfig::default());

        let result = voting.vote("Choose A, B, or C", "model", |_, _, _| Ok("A".to_string()));

        assert_eq!(result.winner, Some("A".to_string()));
        assert!((result.confidence - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_extract_categorical() {
        assert_eq!(extract_categorical_answer("A) This is option A"), "A");
        assert_eq!(extract_categorical_answer("B: Second option"), "B");
        assert_eq!(extract_categorical_answer("(C) Third"), "C");
        assert_eq!(extract_categorical_answer("D"), "D");
    }

    #[test]
    fn test_config_builder() {
        let config = ConsistencyConfigBuilder::new()
            .samples(10)
            .temperature(0.9)
            .min_consensus(0.7)
            .similarity_threshold(0.9)
            .build();

        assert_eq!(config.num_samples, 10);
        assert!((config.temperature - 0.9).abs() < 0.001);
    }

    #[test]
    fn test_aggregator() {
        let mut aggregator = ConsistencyAggregator::new();

        aggregator.add(ConsistencyResult {
            prompt: "test".to_string(),
            samples: Vec::new(),
            groups: Vec::new(),
            consensus: Some("answer".to_string()),
            confidence: 0.8,
            total_duration: Duration::from_secs(1),
            successful_samples: 5,
            has_consensus: true,
        });

        let stats = aggregator.stats();
        assert_eq!(stats.total_checks, 1);
        assert_eq!(stats.checks_with_consensus, 1);
    }

    #[test]
    fn test_consistency_with_mixed_success_and_failure() {
        let config = ConsistencyConfig {
            num_samples: 5,
            min_consensus: 0.5,
            ..Default::default()
        };
        let checker = ConsistencyChecker::new(config);

        let result = checker.check("test prompt", "model", |_, _, _| {
            Ok("The answer is 42".to_string())
        });

        // Verify: all 5 should succeed with same answer
        assert_eq!(result.successful_samples, 5);
        assert!(result.has_consensus);
        assert!((result.confidence - 1.0).abs() < f64::EPSILON);
        assert_eq!(result.groups.len(), 1);
        assert_eq!(result.groups[0].count, 5);

        // Now test with actual failures
        let checker2 = ConsistencyChecker::new(ConsistencyConfig {
            num_samples: 4,
            min_consensus: 0.5,
            ..Default::default()
        });
        let counter = std::cell::Cell::new(0u32);
        let result2 = checker2.check("fail test", "model", |_, _, _| {
            let n = counter.get();
            counter.set(n + 1);
            if n % 2 == 0 {
                Ok("success".to_string())
            } else {
                Err("simulated failure".to_string())
            }
        });

        assert_eq!(result2.samples.len(), 4);
        assert_eq!(result2.successful_samples, 2);
        // Failed samples should have error set
        let failed: Vec<_> = result2.samples.iter().filter(|s| !s.success).collect();
        assert_eq!(failed.len(), 2);
        assert!(failed[0].error.is_some());
    }

    // === V83: Divergence Metrics ===

    #[test]
    fn test_divergence_all_identical() {
        let checker = ConsistencyChecker::default();
        let result = checker.check("What is 2+2?", "model", |_, _, _| Ok("4".to_string()));

        let metrics = result.measure_divergence();
        assert!((metrics.entropy - 0.0).abs() < f64::EPSILON);
        assert!((metrics.max_group_ratio - 1.0).abs() < f64::EPSILON);
        assert_eq!(metrics.distinct_groups, 1);
        assert_eq!(metrics.recommendation, ConsistencyRecommendation::High);
        assert!((metrics.effective_distinct - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_divergence_all_different() {
        let config = ConsistencyConfig {
            num_samples: 5,
            min_consensus: 0.8,
            similarity_threshold: 0.95,
            ..Default::default()
        };
        let checker = ConsistencyChecker::new(config);
        let counter = std::cell::Cell::new(0u32);
        let result = checker.check("divergent", "model", |_, _, _| {
            let n = counter.get();
            counter.set(n + 1);
            Ok(format!("completely unique answer number {}", n))
        });

        let metrics = result.measure_divergence();
        // With 5 unique answers: H = log2(5) ≈ 2.32
        assert!(metrics.entropy > 2.0);
        assert!((metrics.max_group_ratio - 0.2).abs() < f64::EPSILON);
        assert_eq!(metrics.distinct_groups, 5);
        assert_eq!(metrics.recommendation, ConsistencyRecommendation::Abstain);
    }

    #[test]
    fn test_divergence_majority() {
        let config = ConsistencyConfig {
            num_samples: 5,
            min_consensus: 0.5,
            similarity_threshold: 0.95,
            ..Default::default()
        };
        let checker = ConsistencyChecker::new(config);
        let counter = std::cell::Cell::new(0u32);
        let result = checker.check("majority", "model", |_, _, _| {
            let n = counter.get();
            counter.set(n + 1);
            if n < 3 {
                Ok("consensus answer here".to_string())
            } else {
                Ok(format!("minority answer number {}", n))
            }
        });

        let metrics = result.measure_divergence();
        // 3/5 = 0.6 for main group
        assert!(metrics.max_group_ratio >= 0.5);
        assert!(metrics.entropy > 0.0 && metrics.entropy < 2.0);
        assert!(
            metrics.recommendation == ConsistencyRecommendation::Medium
                || metrics.recommendation == ConsistencyRecommendation::High
        );
    }

    #[test]
    fn test_divergence_empty() {
        let result = ConsistencyResult {
            prompt: "empty".to_string(),
            samples: Vec::new(),
            groups: Vec::new(),
            consensus: None,
            confidence: 0.0,
            total_duration: Duration::from_secs(0),
            successful_samples: 0,
            has_consensus: false,
        };

        let metrics = result.measure_divergence();
        assert_eq!(metrics.recommendation, ConsistencyRecommendation::Abstain);
        assert_eq!(metrics.distinct_groups, 0);
    }

    #[test]
    fn test_recommendation_labels() {
        assert!(ConsistencyRecommendation::High.label().contains("safe"));
        assert!(ConsistencyRecommendation::Medium
            .label()
            .contains("caveats"));
        assert!(ConsistencyRecommendation::Low.label().contains("caution"));
        assert!(ConsistencyRecommendation::Abstain
            .label()
            .contains("divergence"));
    }

    #[test]
    fn test_no_consensus_with_divergent_answers() {
        let config = ConsistencyConfig {
            num_samples: 5,
            min_consensus: 0.8,         // Require 80% agreement
            similarity_threshold: 0.95, // Very strict similarity
            ..Default::default()
        };
        let checker = ConsistencyChecker::new(config);

        let counter = std::cell::Cell::new(0u32);
        let result = checker.check("divergent", "model", |_, _, _| {
            let n = counter.get();
            counter.set(n + 1);
            // Each answer is completely different
            Ok(format!("completely unique answer number {}", n))
        });

        assert_eq!(result.successful_samples, 5);
        // With 5 unique answers, each group has 1 member = 0.2 ratio < 0.8 min_consensus
        assert!(
            !result.has_consensus,
            "Should not reach consensus with all different answers"
        );
        assert!(
            result.confidence < 0.8,
            "Confidence ({}) should be below 0.8 threshold",
            result.confidence
        );
        // Each answer should form its own group
        assert!(
            result.groups.len() > 1,
            "Should have multiple groups for divergent answers"
        );
    }

    #[test]
    fn a_sample_that_takes_too_long_does_not_count() {
        let config = ConsistencyConfigBuilder::new()
            .samples(2)
            .timeout(Duration::from_millis(5))
            .build();
        let slow = |_: &str, _: &str, _: f32| {
            std::thread::sleep(Duration::from_millis(20));
            Ok("yes".to_string())
        };
        let checked = ConsistencyChecker::new(config.clone()).check("p", "m", slow);
        assert_eq!((checked.samples.len(), checked.successful_samples), (2, 0));
        let voted = VotingConsistency::new(config).vote("p", "m", slow);
        assert!(voted.samples.iter().all(|s| !s.success));
    }

    #[test]
    fn the_samples_are_asked_for_at_once_if_the_configuration_says_so() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for parallel in [true, false] {
            let config = ConsistencyConfigBuilder::new()
                .samples(3)
                .parallel(parallel);
            let (now, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let checker = ConsistencyChecker::new(config.build());
            let result = checker.check_parallel("p", "m", |_, _, _| {
                let there = now.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(there, Ordering::SeqCst);
                // The three meet here, or time passes
                for _ in 0..if parallel { 10_000 } else { 5 } {
                    if most.load(Ordering::SeqCst) == 3 {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                now.fetch_sub(1, Ordering::SeqCst);
                Ok("yes".to_string())
            });
            assert_eq!(result.successful_samples, 3);
            assert_eq!(most.into_inner(), if parallel { 3 } else { 1 });
        }
    }
}
