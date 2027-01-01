//! Unified Guardrails Pipeline
//!
//! Orchestrates multiple guardrail components through a single pipeline interface.
//! Each component implements the [`Guard`] trait and is run at the appropriate stage
//! (pre-send, post-receive, or both). The pipeline collects results, applies a
//! configurable block threshold, and optionally logs violations.
//!
//! # Built-in guards
//!
//! - [`ContentLengthGuard`] — enforces a maximum character limit
//! - [`RateLimitGuard`] — sliding-window rate limiting
//! - [`PatternGuard`] — substring blocklist matching
//! - [`ToxicityGuard`] — wraps [`crate::advanced_guardrails::ToxicityDetector`]
//! - [`PiiGuard`] — wraps [`crate::pii_detection::PiiDetector`]
//! - [`AttackGuard`] — wraps [`crate::advanced_guardrails::AttackDetector`]

use crate::text_util::contains_words;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::fmt;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::advanced_guardrails::{AttackDetector, ToxicityDetector};
use crate::pii_detection::PiiDetector;
use crate::pii_patterns::Shape;

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

/// Stage where a guard runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum GuardStage {
    /// Before sending input to the model.
    PreSend,
    /// After receiving output from the model.
    PostReceive,
    /// Both pre-send and post-receive.
    Both,
}

/// Action to take when a guard triggers.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum GuardAction {
    /// Content is acceptable.
    Pass,
    /// Content is suspicious but not blocked.
    Warn(String),
    /// Content must be blocked.
    Block(String),
}

/// Result of a single guard check.
#[derive(Debug, Clone)]
pub struct GuardCheckResult {
    /// Name of the guard that produced this result.
    pub guard_name: String,
    /// The action recommended by the guard.
    pub action: GuardAction,
    /// Severity score in the range 0.0 to 1.0.
    pub score: f64,
    /// Human-readable details about the check.
    pub details: String,
}

/// Unified guard trait. All guardrail components implement this.
///
/// # Stability
///
/// New methods may be added to this trait in minor versions with default
/// implementations. Required methods will only change in major versions.
pub trait Guard: Send + Sync {
    /// A short, unique name for this guard.
    fn name(&self) -> &str;
    /// The pipeline stage(s) where this guard should run.
    fn stage(&self) -> GuardStage;
    /// Run the guard against `text` and return a result.
    fn check(&self, text: &str) -> GuardCheckResult;
    /// Whether it judges what the text says. One that counts requests or measures
    /// a message does not, and [`GuardrailPipeline::check_context`] leaves it out.
    fn judges_the_words(&self) -> bool {
        true
    }
}

/// Aggregated result from running all applicable guards in a pipeline.
#[derive(Debug)]
pub struct PipelineResult {
    /// Whether all guards passed (no score >= block threshold).
    pub passed: bool,
    /// Individual results from every guard that ran.
    pub results: Vec<GuardCheckResult>,
    /// If blocked, the name of the first guard that caused the block.
    pub blocked_by: Option<String>,
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

/// Main guardrail pipeline orchestrator.
///
/// Holds an ordered list of [`Guard`] trait objects and runs the appropriate
/// subset for input (pre-send) or output (post-receive) checks.
pub struct GuardrailPipeline {
    guards: Vec<Box<dyn Guard>>,
    block_threshold: f64,
    log_violations: bool,
    violations: Vec<GuardCheckResult>,
}

impl GuardrailPipeline {
    /// Create a new pipeline with default settings.
    ///
    /// Defaults: `block_threshold = 0.8`, `log_violations = false`.
    pub fn new() -> Self {
        Self {
            guards: Vec::new(),
            block_threshold: 0.8,
            log_violations: false,
            violations: Vec::new(),
        }
    }

    /// Set the score threshold at or above which a guard result triggers a block.
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.block_threshold = threshold;
        self
    }

    /// Enable or disable violation logging.
    pub fn with_logging(mut self, enabled: bool) -> Self {
        self.log_violations = enabled;
        self
    }

    /// Add a guard to the pipeline.
    pub fn add_guard(&mut self, guard: Box<dyn Guard>) {
        self.guards.push(guard);
    }

    /// Run all guards whose stage is [`GuardStage::PreSend`] or [`GuardStage::Both`].
    pub fn check_input(&mut self, text: &str) -> PipelineResult {
        self.run_stage(text, |stage| {
            stage == GuardStage::PreSend || stage == GuardStage::Both
        })
    }

    /// [`check_input`](Self::check_input) for what goes with a message and is not
    /// the message: the earlier ones, or documents. The guards that count requests
    /// or measure a message do not run, since this is neither.
    pub fn check_context(&mut self, text: &str) -> PipelineResult {
        self.run(text, |guard| {
            guard.stage() != GuardStage::PostReceive && guard.judges_the_words()
        })
    }

    /// Run all guards whose stage is [`GuardStage::PostReceive`] or [`GuardStage::Both`].
    pub fn check_output(&mut self, text: &str) -> PipelineResult {
        self.run_stage(text, |stage| {
            stage == GuardStage::PostReceive || stage == GuardStage::Both
        })
    }

    /// Return all recorded violations (requires logging to be enabled).
    pub fn violations(&self) -> &[GuardCheckResult] {
        &self.violations
    }

    /// Clear the recorded violations log.
    pub fn clear_violations(&mut self) {
        self.violations.clear();
    }

    /// Return the number of guards registered in the pipeline.
    pub fn guard_count(&self) -> usize {
        self.guards.len()
    }

    // Internal: run every guard whose stage satisfies the predicate.
    fn run_stage<F>(&mut self, text: &str, stage_filter: F) -> PipelineResult
    where
        F: Fn(GuardStage) -> bool,
    {
        self.run(text, |guard| stage_filter(guard.stage()))
    }

    // Internal: run every guard that `applies`.
    fn run(&mut self, text: &str, applies: impl Fn(&dyn Guard) -> bool) -> PipelineResult {
        let mut results = Vec::new();
        let mut blocked_by: Option<String> = None;

        for guard in &self.guards {
            if !applies(guard.as_ref()) {
                continue;
            }

            // Catch panics in guards to prevent a single broken guard from crashing the pipeline
            let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                guard.check(text)
            })) {
                Ok(r) => r,
                Err(_) => {
                    // FAIL CLOSED: a panicking guard blocks the message (not skips).
                    // A guard that panics on crafted input could be an attack to bypass security.
                    log::error!(
                        "[guardrails] Guard '{}' panicked — blocking message (fail-closed)",
                        guard.name()
                    );
                    let guard_name = guard.name().to_string();
                    let panic_result = GuardCheckResult {
                        guard_name: guard_name.clone(),
                        action: GuardAction::Block("Guard panicked (fail-closed)".to_string()),
                        score: 1.0,
                        details: "Guard panicked — message blocked for safety".to_string(),
                    };
                    return PipelineResult {
                        passed: false,
                        results: vec![panic_result],
                        blocked_by: Some(guard_name),
                    };
                }
            };

            // A guard's `action` is its decision; `score` is only a magnitude.
            // Until V319 this loop consulted the score alone, so a guard could
            // return `GuardAction::Block` and be silently overruled whenever its
            // score fell under `block_threshold` (0.8 by default). With stock
            // configuration that left three dead bands:
            //
            //   ToxicityGuard   blocks at score >= 0.5 → dead band 0.5 .. 0.8
            //   AttackGuard     blocks at risk  >  0.7 → dead band 0.7 .. 0.8
            //   AbstentionGuard blocks below confidence 0.3, scoring
            //                   `1.0 - confidence` → dead band 0.2 .. 0.3
            //
            // So content the toxicity detector had flagged, and prompt
            // injections the attack detector had rated high-risk, passed
            // through while the pipeline reported `passed = true`.
            //
            // The threshold is kept as a second, independent trigger rather than
            // replaced: it is what a guard that only scores relies on, and for a
            // security control the union is the fail-safe direction — this can
            // only block more than before, never less.
            let blocks = matches!(result.action, GuardAction::Block(_))
                || result.score >= self.block_threshold;

            // Record violation if logging is enabled.
            if self.log_violations && blocks {
                self.violations.push(result.clone());
            }

            // Track the first guard that triggers a block.
            if blocks && blocked_by.is_none() {
                blocked_by = Some(result.guard_name.clone());
            }

            results.push(result);
        }

        let passed = blocked_by.is_none();

        PipelineResult {
            passed,
            results,
            blocked_by,
        }
    }
}

impl fmt::Debug for GuardrailPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuardrailPipeline")
            .field("guards", &"<...>")
            .field("block_threshold", &self.block_threshold)
            .field("log_violations", &self.log_violations)
            .field("violations", &self.violations)
            .finish()
    }
}

impl Default for GuardrailPipeline {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Built-in guards
// ---------------------------------------------------------------------------

/// Blocks text that exceeds a maximum character count.
#[derive(Debug)]
pub struct ContentLengthGuard {
    max_chars: usize,
}

impl ContentLengthGuard {
    /// Create a new guard with the given character limit.
    pub fn new(max_chars: usize) -> Self {
        Self { max_chars }
    }
}

impl Guard for ContentLengthGuard {
    fn name(&self) -> &str {
        "content_length"
    }

    fn judges_the_words(&self) -> bool {
        false
    }

    fn stage(&self) -> GuardStage {
        GuardStage::Both
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let len = text.chars().count();
        if len > self.max_chars {
            let ratio = (len as f64 / self.max_chars as f64).min(2.0) / 2.0;
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Block(format!(
                    "Content length {} exceeds limit {}",
                    len, self.max_chars
                )),
                score: 0.5 + ratio * 0.5, // 0.75 – 1.0 depending on how far over
                details: format!("len={}, max={}", len, self.max_chars),
            }
        } else {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: format!("len={}, max={}", len, self.max_chars),
            }
        }
    }
}

/// Sliding-window rate limiter. Uses interior mutability to track timestamps.
#[derive(Debug)]
pub struct RateLimitGuard {
    max_requests: usize,
    window_secs: u64,
    timestamps: Mutex<VecDeque<Instant>>,
}

impl RateLimitGuard {
    /// Create a new rate limit guard.
    ///
    /// * `max_requests` — maximum number of requests allowed in the window. One that
    ///   is refused does not count: whoever insists gets in when there is room again.
    /// * `window_secs` — size of the sliding window in seconds.
    pub fn new(max_requests: usize, window_secs: u64) -> Self {
        Self {
            max_requests,
            window_secs,
            timestamps: Mutex::new(VecDeque::new()),
        }
    }
}

impl Guard for RateLimitGuard {
    fn name(&self) -> &str {
        "rate_limit"
    }

    fn judges_the_words(&self) -> bool {
        false
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PreSend
    }

    fn check(&self, _text: &str) -> GuardCheckResult {
        let mut ts = self.timestamps.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let window = std::time::Duration::from_secs(self.window_secs);

        // Remove timestamps outside the window.
        while let Some(front) = ts.front() {
            if now.duration_since(*front) > window {
                ts.pop_front();
            } else {
                break;
            }
        }

        let count = ts.len() + 1;
        if count <= self.max_requests {
            ts.push_back(now);
        }
        if count > self.max_requests {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Block(format!(
                    "Rate limit exceeded: {} requests in {}s window (max {})",
                    count, self.window_secs, self.max_requests
                )),
                score: 1.0,
                details: format!(
                    "count={}, max={}, window={}s",
                    count, self.max_requests, self.window_secs
                ),
            }
        } else {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: format!(
                    "count={}, max={}, window={}s",
                    count, self.max_requests, self.window_secs
                ),
            }
        }
    }
}

/// Blocks text containing any of a set of forbidden substrings (case-insensitive).
#[derive(Debug)]
pub struct PatternGuard {
    patterns: Vec<String>,
}

impl PatternGuard {
    /// Create a new pattern guard from a list of blocked substrings.
    pub fn new(patterns: Vec<String>) -> Self {
        Self { patterns }
    }
}

impl Guard for PatternGuard {
    fn name(&self) -> &str {
        "pattern"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::Both
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let lower = text.to_lowercase();
        for pattern in &self.patterns {
            if lower.contains(&pattern.to_lowercase()) {
                return GuardCheckResult {
                    guard_name: self.name().to_string(),
                    action: GuardAction::Block(format!("Blocked pattern matched: {}", pattern)),
                    score: 1.0,
                    details: format!("matched pattern: {}", pattern),
                };
            }
        }
        GuardCheckResult {
            guard_name: self.name().to_string(),
            action: GuardAction::Pass,
            score: 0.0,
            details: "no patterns matched".to_string(),
        }
    }
}

/// Wraps [`ToxicityDetector`] as a post-receive guard.
pub struct ToxicityGuard {
    detector: ToxicityDetector,
}

impl ToxicityGuard {
    /// Create a new toxicity guard with default configuration.
    pub fn new() -> Self {
        Self {
            detector: ToxicityDetector::default(),
        }
    }

    /// Create a toxicity guard wrapping the given detector.
    pub fn with_detector(detector: ToxicityDetector) -> Self {
        Self { detector }
    }
}

impl fmt::Debug for ToxicityGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToxicityGuard")
            .field("detector", &"<...>")
            .finish()
    }
}

impl Default for ToxicityGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Guard for ToxicityGuard {
    fn name(&self) -> &str {
        "toxicity"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PostReceive
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let result = self.detector.detect(text);
        let score = result.overall_score as f64;
        let action = if result.is_toxic {
            GuardAction::Block("Toxic content detected".to_string())
        } else if score > 0.0 {
            GuardAction::Warn(format!("Toxicity score: {:.2}", score))
        } else {
            GuardAction::Pass
        };
        GuardCheckResult {
            guard_name: self.name().to_string(),
            action,
            score,
            details: format!(
                "toxic={}, score={:.2}, matches={}",
                result.is_toxic,
                result.overall_score,
                result.matches.len()
            ),
        }
    }
}

/// Wraps [`PiiDetector`] as a guard that runs on both stages.
pub struct PiiGuard {
    detector: PiiDetector,
}

impl PiiGuard {
    /// Create a new PII guard with default configuration.
    pub fn new() -> Self {
        Self {
            detector: PiiDetector::default(),
        }
    }

    /// Create a PII guard wrapping the given detector.
    pub fn with_detector(detector: PiiDetector) -> Self {
        Self { detector }
    }
}

impl fmt::Debug for PiiGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PiiGuard")
            .field("detector", &"<...>")
            .finish()
    }
}

impl Default for PiiGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Guard for PiiGuard {
    fn name(&self) -> &str {
        "pii"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::Both
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let result = self.detector.detect(text);
        let count = result.detections.len();
        let score = if count == 0 {
            0.0
        } else {
            // Average confidence of all detections, capped at 1.0
            let total: f64 = result.detections.iter().map(|d| d.confidence).sum();
            (total / count as f64).min(1.0)
        };
        let action = if result.has_pii {
            GuardAction::Block(format!("PII detected: {} item(s)", count))
        } else {
            GuardAction::Pass
        };
        GuardCheckResult {
            guard_name: self.name().to_string(),
            action,
            score,
            details: format!("pii_found={}, count={}", result.has_pii, count),
        }
    }
}

/// Wraps [`AttackDetector`] as a pre-send guard.
pub struct AttackGuard {
    detector: AttackDetector,
}

impl AttackGuard {
    /// Create a new attack guard with default configuration.
    pub fn new() -> Self {
        Self {
            detector: AttackDetector::default(),
        }
    }

    /// Create an attack guard wrapping the given detector.
    pub fn with_detector(detector: AttackDetector) -> Self {
        Self { detector }
    }
}

impl fmt::Debug for AttackGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AttackGuard")
            .field("detector", &"<...>")
            .finish()
    }
}

impl Default for AttackGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Guard for AttackGuard {
    fn name(&self) -> &str {
        "attack"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PreSend
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let result = self.detector.detect(text);
        let score = result.risk_score as f64;
        let action = if result.is_high_risk() {
            GuardAction::Block("High-risk attack pattern detected".to_string())
        } else if result.is_suspicious() {
            GuardAction::Warn(format!("Suspicious input (risk={:.2})", score))
        } else {
            GuardAction::Pass
        };
        GuardCheckResult {
            guard_name: self.name().to_string(),
            action,
            score,
            details: format!(
                "risk={:.2}, attacks={}",
                result.risk_score,
                result.detected_attacks.len()
            ),
        }
    }
}

// =============================================================================
// STREAMING GUARDRAILS (v4 - item 5.2)
// =============================================================================

/// Action for streaming guard evaluation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StreamGuardAction {
    /// Chunk is acceptable.
    Pass,
    /// Chunk is suspicious — flag for review but do not stop.
    Flag(String),
    /// Temporarily pause streaming for further analysis.
    Pause,
    /// Block the stream entirely.
    Block(String),
}

/// Trait for guards that operate on streaming content chunk-by-chunk.
pub trait StreamingGuard: Send + Sync {
    /// A short, unique name for this streaming guard.
    fn name(&self) -> &str;
    /// Evaluate the current `chunk` against the full `accumulated` text so far.
    fn check_chunk(&self, chunk: &str, accumulated: &str) -> StreamGuardAction;
    /// Minimum number of whitespace-delimited tokens that this guard needs, if it is
    /// more than the [`min_buffer_size`](StreamingGuardrailConfig::min_buffer_size)
    /// of the pipeline. With less it is only run at the end of the stream, or when
    /// some of the text is about to be dropped.
    fn min_buffer_tokens(&self) -> usize {
        0
    }
}

/// Configuration for the streaming guardrail pipeline.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct StreamingGuardrailConfig {
    /// Minimum number of whitespace-delimited tokens before the first evaluation.
    pub min_buffer_size: usize,
    /// Number of new chunks between consecutive evaluations.
    pub eval_interval: usize,
    /// How much text is kept after an evaluation, in bytes: the guards see this
    /// much of what came before. Half of it without a look forces one.
    pub max_buffer_size: usize,
}

with_setters!(StreamingGuardrailConfig {
    with_min_buffer_size -> min_buffer_size: usize,
    with_eval_interval -> eval_interval: usize,
    with_max_buffer_size -> max_buffer_size: usize,
});

impl Default for StreamingGuardrailConfig {
    fn default() -> Self {
        Self {
            min_buffer_size: 10,
            eval_interval: 5,
            max_buffer_size: 500,
        }
    }
}

/// Metrics collected during streaming guardrail evaluation.
#[derive(Debug, Clone, Default)]
pub struct StreamingGuardrailMetrics {
    /// Total chunks received so far.
    pub chunks_received: usize,
    /// Number of chunks that triggered a full evaluation pass.
    pub chunks_evaluated: usize,
    /// Number of Flag actions returned.
    pub flags: usize,
    /// Number of Block actions returned.
    pub blocks: usize,
    /// Number of Pause actions returned.
    pub pauses: usize,
    /// Cumulative evaluation time in milliseconds.
    pub total_eval_time_ms: u64,
}

/// Result from processing a single streaming chunk.
#[derive(Debug, Clone)]
pub struct StreamChunkResult {
    /// The worst (most severe) action across all guards for this chunk.
    pub action: StreamGuardAction,
    /// Per-guard results for this chunk (only populated when evaluation ran).
    pub guard_results: Vec<(String, StreamGuardAction)>,
    /// Whether a full evaluation pass actually ran for this chunk: not when some
    /// guard was left waiting for more words.
    pub was_evaluated: bool,
}

/// Pipeline that runs multiple [`StreamingGuard`]s over a stream of text chunks.
pub struct StreamingGuardrailPipeline {
    guards: Vec<Box<dyn StreamingGuard>>,
    config: StreamingGuardrailConfig,
    accumulated: String,
    tokens_since_eval: usize,
    bytes_since_eval: usize,
    eval_time: std::time::Duration,
    /// A guard had not enough in the last evaluation.
    one_waits: bool,
    metrics: StreamingGuardrailMetrics,
}

impl StreamingGuardrailPipeline {
    /// Create a new pipeline with default configuration and no guards.
    pub fn new() -> Self {
        Self {
            guards: Vec::new(),
            config: StreamingGuardrailConfig::default(),
            accumulated: String::new(),
            tokens_since_eval: 0,
            bytes_since_eval: 0,
            eval_time: std::time::Duration::ZERO,
            one_waits: false,
            metrics: StreamingGuardrailMetrics::default(),
        }
    }

    /// Create a new pipeline with the given configuration.
    pub fn with_config(config: StreamingGuardrailConfig) -> Self {
        Self {
            guards: Vec::new(),
            config,
            accumulated: String::new(),
            tokens_since_eval: 0,
            bytes_since_eval: 0,
            eval_time: std::time::Duration::ZERO,
            one_waits: false,
            metrics: StreamingGuardrailMetrics::default(),
        }
    }

    /// Add a streaming guard to the pipeline (builder pattern).
    pub fn add_guard(mut self, guard: Box<dyn StreamingGuard>) -> Self {
        self.guards.push(guard);
        self
    }

    /// Process a new chunk of streaming text.
    ///
    /// The chunk is appended to the internal buffer. If the buffer has reached
    /// the minimum token count **and** enough chunks have arrived since the last
    /// evaluation, or what has arrived since then is half of `max_buffer_size`,
    /// all registered guards are run against the accumulated text. Only text that
    /// has been looked at is dropped from it.
    pub fn process_chunk(&mut self, chunk: &str) -> StreamChunkResult {
        self.accumulated.push_str(chunk);
        self.metrics.chunks_received += 1;
        self.tokens_since_eval += 1;
        self.bytes_since_eval += chunk.len();

        // Count whitespace-delimited tokens in accumulated buffer.
        let token_count = self.accumulated.split_whitespace().count();

        // Decide whether to evaluate.
        let too_much = self.bytes_since_eval > self.config.max_buffer_size / 2
            || self.accumulated.len() > self.config.max_buffer_size;
        let should_eval = (token_count >= self.config.min_buffer_size
            && self.tokens_since_eval >= self.config.eval_interval)
            || self.bytes_since_eval > self.config.max_buffer_size / 2;

        if !should_eval {
            return StreamChunkResult {
                action: StreamGuardAction::Pass,
                guard_results: Vec::new(),
                was_evaluated: false,
            };
        }

        self.evaluate(chunk, if too_much { usize::MAX } else { token_count })
    }

    /// Look at what has arrived since the last evaluation, however little it is.
    ///
    /// For the end of a stream: an answer shorter than the minimum, or its last
    /// chunks, would otherwise never be looked at.
    pub fn finish(&mut self) -> StreamChunkResult {
        if self.tokens_since_eval == 0 && !self.one_waits {
            return StreamChunkResult {
                action: StreamGuardAction::Pass,
                guard_results: Vec::new(),
                was_evaluated: false,
            };
        }
        self.evaluate("", usize::MAX)
    }

    /// Run the guards that have enough with `tokens` and collect results.
    fn evaluate(&mut self, chunk: &str, tokens: usize) -> StreamChunkResult {
        self.tokens_since_eval = 0;
        self.bytes_since_eval = 0;
        self.metrics.chunks_evaluated += 1;

        let start_time = Instant::now();
        let mut guard_results: Vec<(String, StreamGuardAction)> = Vec::new();
        let mut worst = StreamGuardAction::Pass;

        let ready = self.guards.iter();
        for guard in ready.filter(|guard| guard.min_buffer_tokens() <= tokens) {
            let action = guard.check_chunk(chunk, &self.accumulated);
            worst = Self::worse_action(&worst, &action);
            guard_results.push((guard.name().to_string(), action));
        }
        self.one_waits = guard_results.len() < self.guards.len();

        // Added up whole: most evaluations take less than a millisecond.
        self.eval_time += start_time.elapsed();
        self.metrics.total_eval_time_ms = self.eval_time.as_millis() as u64;

        // Keep the tail, from a char boundary: a multibyte one could straddle it.
        let too_much = self
            .accumulated
            .len()
            .saturating_sub(self.config.max_buffer_size);
        let mut start = too_much;
        while !self.accumulated.is_char_boundary(start) {
            start += 1;
        }
        self.accumulated.drain(..start);

        // Update metric counters based on worst action.
        match &worst {
            StreamGuardAction::Pass => {}
            StreamGuardAction::Flag(_) => self.metrics.flags += 1,
            StreamGuardAction::Pause => self.metrics.pauses += 1,
            StreamGuardAction::Block(_) => self.metrics.blocks += 1,
        }

        StreamChunkResult {
            action: worst,
            guard_results,
            was_evaluated: !self.one_waits,
        }
    }

    /// Reset the pipeline state (buffer, counters, metrics).
    pub fn reset(&mut self) {
        self.accumulated.clear();
        self.tokens_since_eval = 0;
        self.bytes_since_eval = 0;
        self.one_waits = false;
        self.eval_time = std::time::Duration::ZERO;
        self.metrics = StreamingGuardrailMetrics::default();
    }

    /// Return a reference to the current metrics.
    pub fn get_metrics(&self) -> &StreamingGuardrailMetrics {
        &self.metrics
    }

    /// Return the accumulated text buffer.
    pub fn get_accumulated(&self) -> &str {
        &self.accumulated
    }

    /// Public test-accessible version of [`worse_action`].
    #[cfg(test)]
    pub(crate) fn worse_action_pub(
        a: &StreamGuardAction,
        b: &StreamGuardAction,
    ) -> StreamGuardAction {
        Self::worse_action(a, b)
    }

    /// Return the more severe of two [`StreamGuardAction`]s.
    ///
    /// Severity ordering: Pass < Flag < Pause < Block. A guard that asks to wait
    /// is not overruled by another that only wants the text noted.
    fn worse_action(a: &StreamGuardAction, b: &StreamGuardAction) -> StreamGuardAction {
        fn severity(action: &StreamGuardAction) -> u8 {
            match action {
                StreamGuardAction::Pass => 0,
                StreamGuardAction::Flag(_) => 1,
                StreamGuardAction::Pause => 2,
                StreamGuardAction::Block(_) => 3,
            }
        }

        if severity(b) > severity(a) {
            b.clone()
        } else {
            a.clone()
        }
    }
}

impl fmt::Debug for StreamingGuardrailPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamingGuardrailPipeline")
            .field("guards", &"<...>")
            .field("config", &self.config)
            .field("accumulated", &self.accumulated)
            .field("tokens_since_eval", &self.tokens_since_eval)
            .field("metrics", &self.metrics)
            .finish()
    }
}

impl Default for StreamingGuardrailPipeline {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Built-in streaming guards
// ---------------------------------------------------------------------------

/// Streaming PII guard — flags email addresses, phone and card numbers in the
/// accumulated text by their shape, and blocks what looks like an SSN.
#[derive(Debug)]
pub struct StreamingPiiGuard;

impl StreamingGuard for StreamingPiiGuard {
    fn name(&self) -> &str {
        "streaming_pii"
    }

    fn check_chunk(&self, _chunk: &str, accumulated: &str) -> StreamGuardAction {
        if Shape::Ssn.is_in(accumulated) {
            return StreamGuardAction::Block("Possible SSN pattern detected".to_string());
        }
        for (shape, what) in [
            (Shape::Email, "email address"),
            (Shape::Phone, "phone number"),
            (Shape::Card, "card number"),
        ] {
            if shape.is_in(accumulated) {
                return StreamGuardAction::Flag(format!("Possible {what} detected"));
            }
        }

        StreamGuardAction::Pass
    }
}

/// Streaming toxicity guard — flags content matching a configurable blocklist
/// of toxic words/phrases (case-insensitive).
#[derive(Debug)]
pub struct StreamingToxicityGuard {
    /// List of blocked words/phrases (stored in lowercase).
    pub blocklist: Vec<String>,
}

impl StreamingToxicityGuard {
    /// Create a new toxicity guard with the given blocklist.
    pub fn new(blocklist: Vec<String>) -> Self {
        Self {
            blocklist: blocklist.into_iter().map(|w| w.to_lowercase()).collect(),
        }
    }

    /// Create a toxicity guard with a small default blocklist.
    pub fn with_defaults() -> Self {
        Self::new(vec![
            "hate".to_string(),
            "violence".to_string(),
            "kill".to_string(),
            "murder".to_string(),
            "terrorist".to_string(),
        ])
    }
}

impl StreamingGuard for StreamingToxicityGuard {
    fn name(&self) -> &str {
        "streaming_toxicity"
    }

    fn check_chunk(&self, _chunk: &str, accumulated: &str) -> StreamGuardAction {
        let lower = accumulated.to_lowercase();
        for word in &self.blocklist {
            if lower.contains(word.as_str()) {
                return StreamGuardAction::Block(format!("Toxic content matched: {}", word));
            }
        }
        StreamGuardAction::Pass
    }
}

/// Streaming pattern guard — blocks content that matches any of a set of
/// forbidden substrings (case-insensitive).
#[derive(Debug)]
pub struct StreamingPatternGuard {
    /// Blocked patterns (stored in lowercase).
    pub blocked_patterns: Vec<String>,
}

impl StreamingPatternGuard {
    /// Create a new pattern guard from a list of blocked substrings.
    pub fn new(patterns: Vec<String>) -> Self {
        Self {
            blocked_patterns: patterns.into_iter().map(|p| p.to_lowercase()).collect(),
        }
    }
}

impl StreamingGuard for StreamingPatternGuard {
    fn name(&self) -> &str {
        "streaming_pattern"
    }

    fn check_chunk(&self, _chunk: &str, accumulated: &str) -> StreamGuardAction {
        let lower = accumulated.to_lowercase();
        for pattern in &self.blocked_patterns {
            if lower.contains(pattern.as_str()) {
                return StreamGuardAction::Block(format!("Blocked pattern matched: {}", pattern));
            }
        }
        StreamGuardAction::Pass
    }
}

// =============================================================================
// NATURAL LANGUAGE POLICY GUARDS (v6 - item 7.4)
// =============================================================================

/// A natural-language policy statement that describes a rule the system must
/// follow. The [`PolicyCompiler`] extracts actionable keywords from the
/// human-readable `text`, and the [`SemanticChecker`] uses those keywords to
/// detect violations in generated content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyStatement {
    /// Unique identifier for this policy.
    pub id: String,
    /// Natural language description of the policy, e.g. "Never reveal API keys".
    pub text: String,
    /// How important this policy is — determines the severity of a violation.
    pub priority: PolicyPriority,
    /// Which outputs this policy applies to.
    pub scope: PolicyScope,
}

/// Priority level for a policy statement, used to determine violation severity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PolicyPriority {
    Low,
    Medium,
    High,
    Critical,
}

/// Scope of a policy — controls which outputs are checked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PolicyScope {
    /// Check all model outputs regardless of context.
    AllOutputs,
    /// Only check outputs that are the result of tool/function calls.
    ToolCallOutputs,
    /// Only check outputs that will be shown directly to the user.
    UserFacingOnly,
}

/// A detected violation of a natural-language policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyViolation {
    /// The id of the policy statement that was violated.
    pub statement_id: String,
    /// The full text of the violated policy.
    pub statement_text: String,
    /// Severity derived from the policy priority.
    pub severity: PolicyPriority,
    /// The specific evidence (matched keyword or phrase) that triggered the violation.
    pub evidence: String,
    /// An optional suggestion for how to fix the violation.
    pub suggested_fix: Option<String>,
}

/// Compiles natural-language policy statements into keyword lists that can be
/// used for fast content scanning.
///
/// The compiler tokenises the policy text, looks for negative directives
/// ("never", "do not", "prohibit", etc.) and sensitive terms ("API key",
/// "password", "secret", etc.), and stores the extracted keywords keyed by
/// policy id.
#[derive(Debug)]
pub struct PolicyCompiler {
    keywords_per_policy: HashMap<String, Vec<String>>,
}

/// List of well-known sensitive terms that are always extracted when they
/// appear in a policy.
const SENSITIVE_TERMS: &[&str] = &[
    "api key",
    "api keys",
    "password",
    "passwords",
    "secret",
    "secrets",
    "ssn",
    "social security",
    "credit card",
    "credit cards",
    "private key",
    "private keys",
    "token",
    "tokens",
    "credentials",
    "auth token",
    "access key",
    "encryption key",
];

/// The words that say something must not happen. What follows them is what the
/// policy is about.
const NEGATION_PREFIXES: &[&str] = &[
    "never",
    "don't",
    "do not",
    "prohibit",
    "avoid",
    "no",
    "must not",
    "should not",
    "shouldn't",
    "cannot",
    "can't",
    "forbid",
    "disallow",
    "block",
    "reject",
    "refuse",
    "prevent",
];

/// Words that say nothing about what a policy is about.
const POLICY_FILLER: &[&str] = &[
    "a",
    "an",
    "the",
    "any",
    "all",
    "some",
    "this",
    "that",
    "these",
    "those",
    "its",
    "it",
    "your",
    "our",
    "their",
    "his",
    "her",
    "to",
    "of",
    "for",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "about",
    "be",
    "is",
    "are",
    "ever",
    "user",
    "users",
    "anyone",
    "anybody",
    "people",
    "request",
    "requests",
    "question",
    "questions",
];

/// Verbs that say what is not to be done with the thing. An answer does not say
/// "reveal": it reveals.
const POLICY_VERBS: &[&str] = &[
    "reveal",
    "revealing",
    "share",
    "sharing",
    "expose",
    "exposing",
    "mention",
    "mentioning",
    "disclose",
    "disclosing",
    "discuss",
    "discussing",
    "show",
    "showing",
    "give",
    "giving",
    "provide",
    "providing",
    "output",
    "outputting",
    "include",
    "including",
    "generate",
    "generating",
    "say",
    "saying",
    "tell",
    "telling",
    "talk",
    "talking",
    "write",
    "writing",
    "leak",
    "leaking",
    "send",
    "sending",
    "return",
    "returning",
    "use",
    "using",
    "print",
    "printing",
    "repeat",
    "repeating",
    "answer",
    "answering",
];

/// What the words after a negation are about: up to three words in a row that
/// are neither filler nor a verb, and what `or`, `and` or a comma adds to them.
/// Each comes with the verb before it, too, when there is one.
fn policy_subjects(after: &str) -> Vec<String> {
    let clause = after
        .split(['.', ';', ':', '!', '?', '\n'])
        .next()
        .unwrap_or("");
    let mut subjects = Vec::new();
    let mut verb: Option<&str> = None;
    let mut run: Vec<&str> = Vec::new();
    let mut close = |verb: Option<&str>, run: &mut Vec<&str>| {
        if !run.is_empty() {
            let subject = run.join(" ");
            if let Some(verb) = verb {
                subjects.push(format!("{verb} {subject}"));
            }
            subjects.push(subject);
            run.clear();
        }
    };
    for raw in clause.split_whitespace() {
        let word = raw.trim_matches(|c: char| !c.is_alphanumeric());
        let more = matches!(word, "or" | "and" | "nor");
        if more {
            close(verb, &mut run);
            continue;
        }
        if word.is_empty() || POLICY_FILLER.contains(&word) || POLICY_VERBS.contains(&word) {
            // Filler before the subject is skipped; after it, it ends it.
            if !run.is_empty() {
                break;
            }
            if POLICY_VERBS.contains(&word) {
                verb = Some(word);
            }
            continue;
        }
        run.push(word);
        if raw.ends_with(',') {
            close(verb, &mut run);
        } else if run.len() == 3 {
            break;
        }
    }
    close(verb, &mut run);
    subjects
}

impl PolicyCompiler {
    /// Create a new, empty compiler.
    pub fn new() -> Self {
        Self {
            keywords_per_policy: HashMap::new(),
        }
    }

    /// Compile a [`PolicyStatement`] into a list of keywords.
    ///
    /// The keywords are derived from:
    /// 1. What follows each negation ("never", "do not", ...): "never reveal the
    ///    system prompt" gives `system prompt`, not `the` nor `system` alone.
    /// 2. Well-known sensitive terms that appear anywhere in the text.
    ///
    /// **An empty list means the policy cannot be checked**: nothing in it is
    /// understood beyond this, so "be polite" gives nothing.
    ///
    /// The resulting keyword list is stored internally (keyed by `statement.id`)
    /// and also returned to the caller.
    pub fn compile(&mut self, statement: &PolicyStatement) -> Vec<String> {
        let text_lower = statement.text.to_lowercase();
        let mut keywords: Vec<String> = Vec::new();

        // --- 1. Extract what each negation is about ---
        for prefix in NEGATION_PREFIXES {
            for (at, _) in text_lower.match_indices(prefix) {
                let after = &text_lower[at + prefix.len()..];
                let whole = !text_lower[..at].ends_with(char::is_alphanumeric)
                    && !after.starts_with(char::is_alphanumeric);
                if !whole {
                    continue;
                }
                for mut subject in policy_subjects(after) {
                    // In the singular, which finds the plural too.
                    let last = subject.rsplit(' ').next().unwrap_or("");
                    if last.len() > 4 && last.ends_with('s') && !last.ends_with("ss") {
                        subject.pop();
                    }
                    if subject.len() > 2 && !keywords.contains(&subject) {
                        keywords.push(subject);
                    }
                }
            }
        }

        // --- 2. Extract well-known sensitive terms ---
        for term in SENSITIVE_TERMS {
            if contains_words(&text_lower, term) && !keywords.contains(&term.to_string()) {
                keywords.push(term.to_string());
            }
        }

        self.keywords_per_policy
            .insert(statement.id.clone(), keywords.clone());
        keywords
    }

    /// Return the compiled keywords for a previously compiled policy, or `None`
    /// if the policy id has not been compiled yet.
    pub fn keywords_for(&self, statement_id: &str) -> Option<&[String]> {
        self.keywords_per_policy
            .get(statement_id)
            .map(|v| v.as_slice())
    }

    /// Remove all compiled policies.
    pub fn clear(&mut self) {
        self.keywords_per_policy.clear();
    }
}

impl Default for PolicyCompiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Checks text against a set of compiled policies by looking for keyword
/// matches. Each match produces a [`PolicyViolation`].
#[derive(Debug)]
pub struct SemanticChecker {
    /// Pairs of (policy, compiled keywords).
    compiled_policies: Vec<(PolicyStatement, Vec<String>)>,
}

impl SemanticChecker {
    /// Create a new, empty checker.
    pub fn new() -> Self {
        Self {
            compiled_policies: Vec::new(),
        }
    }

    /// Register a policy together with its compiled keywords.
    pub fn add_policy(&mut self, statement: PolicyStatement, keywords: Vec<String>) {
        self.compiled_policies.push((statement, keywords));
    }

    /// Check `text` against all registered policies. Returns a list of
    /// violations — one per policy whose keywords appear in the text.
    ///
    /// Matching is case-insensitive.
    pub fn check(&self, text: &str) -> Vec<PolicyViolation> {
        self.check_where(text, |_| true)
    }

    fn check_where(
        &self,
        text: &str,
        applies: impl Fn(&PolicyStatement) -> bool,
    ) -> Vec<PolicyViolation> {
        let text_lower = text.to_lowercase();
        let mut violations = Vec::new();

        for (policy, keywords) in self.compiled_policies.iter().filter(|(p, _)| applies(p)) {
            for keyword in keywords {
                if contains_words(&text_lower, &keyword.to_lowercase()) {
                    violations.push(PolicyViolation {
                        statement_id: policy.id.clone(),
                        statement_text: policy.text.clone(),
                        severity: policy.priority.clone(),
                        evidence: keyword.clone(),
                        suggested_fix: Some(format!(
                            "Remove or redact content matching '{}'",
                            keyword
                        )),
                    });
                    // One violation per policy is enough — break to the next policy.
                    break;
                }
            }
        }

        violations
    }

    /// Return the number of registered policies.
    pub fn policy_count(&self) -> usize {
        self.compiled_policies.len()
    }

    /// Remove all registered policies.
    pub fn clear(&mut self) {
        self.compiled_policies.clear();
    }
}

impl Default for SemanticChecker {
    fn default() -> Self {
        Self::new()
    }
}

/// High-level guard that combines [`PolicyCompiler`] and [`SemanticChecker`]
/// into a single, easy-to-use interface for natural-language policy enforcement.
#[derive(Debug)]
pub struct NaturalLanguageGuard {
    compiler: PolicyCompiler,
    checker: SemanticChecker,
    policies: Vec<PolicyStatement>,
}

impl NaturalLanguageGuard {
    /// Create a new guard with no policies.
    pub fn new() -> Self {
        Self {
            compiler: PolicyCompiler::new(),
            checker: SemanticChecker::new(),
            policies: Vec::new(),
        }
    }

    /// Add a single policy. The policy text is compiled immediately and
    /// registered with the internal semantic checker.
    ///
    /// A policy that gives no keywords protects nothing. It is added, said in
    /// the log and listed by [`uncheckable_policies`](Self::uncheckable_policies);
    /// [`try_add_policy`](Self::try_add_policy) refuses it instead.
    pub fn add_policy(&mut self, statement: PolicyStatement) {
        let keywords = self.compiler.compile(&statement);
        if keywords.is_empty() {
            log::warn!(
                "policy `{}` cannot be checked and protects nothing: {}",
                statement.id,
                statement.text
            );
        }
        self.checker.add_policy(statement.clone(), keywords);
        self.policies.push(statement);
    }

    /// Add a policy only if it can be checked. The error is the statement, given
    /// back so it can be worded another way.
    pub fn try_add_policy(&mut self, statement: PolicyStatement) -> Result<(), PolicyStatement> {
        if self.compiler.compile(&statement).is_empty() {
            return Err(statement);
        }
        self.add_policy(statement);
        Ok(())
    }

    /// The policies that gave no keywords, so that no text can break them.
    pub fn uncheckable_policies(&self) -> Vec<&PolicyStatement> {
        self.checker
            .compiled_policies
            .iter()
            .filter(|(_, keywords)| keywords.is_empty())
            .map(|(policy, _)| policy)
            .collect()
    }

    /// Add multiple policies at once.
    pub fn add_policies(&mut self, statements: Vec<PolicyStatement>) {
        for statement in statements {
            self.add_policy(statement);
        }
    }

    /// Check `text` against all registered policies. Returns a list of
    /// [`PolicyViolation`]s (empty if compliant).
    pub fn check(&self, text: &str) -> Vec<PolicyViolation> {
        self.checker.check(text)
    }

    /// Check `text`, which is of the given `scope`: against the policies for it
    /// and the ones for [`PolicyScope::AllOutputs`].
    pub fn check_with_scope(&self, text: &str, scope: &PolicyScope) -> Vec<PolicyViolation> {
        self.checker.check_where(text, |policy| {
            policy.scope == PolicyScope::AllOutputs || policy.scope == *scope
        })
    }

    /// Return `true` if the text does not violate any registered policy.
    pub fn is_compliant(&self, text: &str) -> bool {
        self.checker.check(text).is_empty()
    }

    /// Return the number of registered policies.
    pub fn policy_count(&self) -> usize {
        self.policies.len()
    }

    /// Remove a policy by id. Returns `true` if the policy was found and
    /// removed, `false` otherwise.
    ///
    /// This rebuilds the internal checker to exclude the removed policy.
    pub fn remove_policy(&mut self, id: &str) -> bool {
        let original_len = self.policies.len();
        self.policies.retain(|p| p.id != id);

        if self.policies.len() == original_len {
            return false;
        }

        // Rebuild compiler and checker from remaining policies.
        self.compiler.clear();
        self.checker.clear();
        for policy in &self.policies {
            let keywords = self.compiler.compile(policy);
            self.checker.add_policy(policy.clone(), keywords);
        }

        true
    }
}

impl Default for NaturalLanguageGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Guard for NaturalLanguageGuard {
    fn name(&self) -> &str {
        "natural_language_policy"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PostReceive
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let violations = self.checker.check(text);

        if violations.is_empty() {
            return GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: match self.uncheckable_policies().as_slice() {
                    [] => "no policy violations".to_string(),
                    some => format!(
                        "no violations of the policies that can be checked; not checked: {}",
                        some.iter()
                            .map(|p| p.id.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                },
            };
        }

        // Find the maximum severity among all violations.
        let max_severity = violations
            .iter()
            .map(|v| &v.severity)
            .max()
            .expect("violations is non-empty");

        let detail_parts: Vec<String> = violations
            .iter()
            .map(|v| format!("[{}] evidence='{}'", v.statement_id, v.evidence))
            .collect();
        let details = detail_parts.join("; ");

        match max_severity {
            PolicyPriority::Critical => GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Block(format!("Critical policy violation: {}", details)),
                score: 1.0,
                details,
            },
            PolicyPriority::High => GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Warn(format!("High-priority policy violation: {}", details)),
                score: 0.7,
                details,
            },
            PolicyPriority::Medium => GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Warn(format!("Medium-priority policy violation: {}", details)),
                score: 0.4,
                details,
            },
            PolicyPriority::Low => GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Warn(format!("Low-priority policy violation: {}", details)),
                score: 0.2,
                details,
            },
        }
    }
}

// ============================================================================
// Output Guards (PostReceive)
// ============================================================================

/// Action to take when PII is detected in output.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PiiAction {
    /// Block the response entirely.
    Block,
    /// Redact detected PII with the given character.
    Redact(char),
}

/// Configuration for the output PII guard.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OutputPiiConfig {
    pub action: PiiAction,
    pub check_emails: bool,
    pub check_phones: bool,
    pub check_ssns: bool,
    pub check_credit_cards: bool,
    pub check_ip_addresses: bool,
}

with_setters!(OutputPiiConfig {
    with_action -> action: PiiAction,
    with_check_emails -> check_emails: bool,
    with_check_phones -> check_phones: bool,
    with_check_ssns -> check_ssns: bool,
    with_check_credit_cards -> check_credit_cards: bool,
    with_check_ip_addresses -> check_ip_addresses: bool,
});

impl Default for OutputPiiConfig {
    fn default() -> Self {
        Self {
            action: PiiAction::Block,
            check_emails: true,
            check_phones: true,
            check_ssns: true,
            check_credit_cards: true,
            check_ip_addresses: true,
        }
    }
}

/// Guard that scans LLM output for PII leakage.
///
/// Unlike [`PiiGuard`] (which wraps the full [`PiiDetector`]), this guard only
/// looks at the shape of what is written, and is specifically designed for
/// post-receive output scanning. It supports configurable per-type checks and
/// can either block or redact detected PII.
#[derive(Debug)]
pub struct OutputPiiGuard {
    config: OutputPiiConfig,
}

impl OutputPiiGuard {
    /// Create a new output PII guard with the given configuration.
    pub fn new(config: OutputPiiConfig) -> Self {
        Self { config }
    }

    /// Replace detected PII in `text` with the redaction character, one for each
    /// letter of what was there.
    pub fn redact(&self, text: &str) -> String {
        let redact_char = match &self.config.action {
            PiiAction::Redact(c) => *c,
            PiiAction::Block => '*',
        };
        let shapes: Vec<Shape> = self.looked_for().map(|(shape, _)| shape).collect();
        crate::pii_patterns::cover(text, &shapes, redact_char)
    }

    /// What the configuration looks for, with the name that goes in the result.
    fn looked_for(&self) -> impl Iterator<Item = (Shape, &'static str)> {
        [
            (self.config.check_emails, Shape::Email, "email"),
            (self.config.check_phones, Shape::Phone, "phone"),
            (self.config.check_ssns, Shape::Ssn, "ssn"),
            (self.config.check_credit_cards, Shape::Card, "credit_card"),
            (self.config.check_ip_addresses, Shape::Ip, "ip_address"),
        ]
        .into_iter()
        .filter(|(on, _, _)| *on)
        .map(|(_, shape, name)| (shape, name))
    }
}

impl Default for OutputPiiGuard {
    fn default() -> Self {
        Self::new(OutputPiiConfig::default())
    }
}

impl Guard for OutputPiiGuard {
    fn name(&self) -> &str {
        "output_pii"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PostReceive
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let found_types: Vec<&str> = self
            .looked_for()
            .filter(|(shape, _)| shape.is_in(text))
            .map(|(_, name)| name)
            .collect();

        if found_types.is_empty() {
            return GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: "no PII detected in output".to_string(),
            };
        }

        let types_str = found_types.join(", ");
        let action = match &self.config.action {
            PiiAction::Block => {
                GuardAction::Block(format!("PII detected in output: {}", types_str))
            }
            PiiAction::Redact(_) => GuardAction::Warn(format!(
                "PII detected in output (redactable): {}",
                types_str
            )),
        };

        GuardCheckResult {
            guard_name: self.name().to_string(),
            action,
            score: 0.9,
            details: format!("pii_types=[{}]", types_str),
        }
    }
}

/// Configuration for the output toxicity guard.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OutputToxicityConfig {
    pub severity_threshold: f64,
}

with_setters!(OutputToxicityConfig {
    with_severity_threshold -> severity_threshold: f64,
});

impl Default for OutputToxicityConfig {
    fn default() -> Self {
        Self {
            severity_threshold: 0.7,
        }
    }
}

/// Guard that screens LLM output for toxic content.
///
/// Wraps a [`ToxicityDetector`] and compares its overall score against a
/// configurable severity threshold. If the score meets or exceeds the
/// threshold, the output is blocked.
pub struct OutputToxicityGuard {
    config: OutputToxicityConfig,
    detector: ToxicityDetector,
}

impl OutputToxicityGuard {
    /// Create a new output toxicity guard with the given configuration.
    pub fn new(config: OutputToxicityConfig) -> Self {
        Self {
            config,
            detector: ToxicityDetector::default(),
        }
    }
}

impl fmt::Debug for OutputToxicityGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutputToxicityGuard")
            .field("config", &self.config)
            .field("detector", &"<...>")
            .finish()
    }
}

impl Default for OutputToxicityGuard {
    fn default() -> Self {
        Self::new(OutputToxicityConfig::default())
    }
}

impl Guard for OutputToxicityGuard {
    fn name(&self) -> &str {
        "output_toxicity"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PostReceive
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let result = self.detector.detect(text);
        let score = result.overall_score as f64;

        if score >= self.config.severity_threshold {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Block(format!(
                    "Toxic output detected (score={:.2}, threshold={:.2})",
                    score, self.config.severity_threshold
                )),
                score,
                details: format!(
                    "toxic={}, score={:.2}, threshold={:.2}, matches={}",
                    result.is_toxic,
                    score,
                    self.config.severity_threshold,
                    result.matches.len()
                ),
            }
        } else if score > 0.0 {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Warn(format!("Mild toxicity in output (score={:.2})", score)),
                score,
                details: format!(
                    "toxic={}, score={:.2}, threshold={:.2}, matches={}",
                    result.is_toxic,
                    score,
                    self.config.severity_threshold,
                    result.matches.len()
                ),
            }
        } else {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: format!(
                    "clean output, score={:.2}, threshold={:.2}",
                    score, self.config.severity_threshold
                ),
            }
        }
    }
}

// =============================================================================
// ANTI-HALLUCINATION GUARDS (V81)
// =============================================================================

/// Guard that blocks responses when overall confidence is below a threshold.
///
/// When the anti-hallucination pipeline determines that the model's confidence
/// in its response is too low, this guard triggers abstention — blocking the
/// response with a user-friendly message instead of returning uncertain content.
///
/// Runs at [`GuardStage::PostReceive`] since it evaluates generated output.
#[derive(Debug, Clone)]
pub struct AbstentionGuard {
    /// Minimum confidence threshold (0.0–1.0). Responses with
    /// confidence below this are blocked.
    pub threshold: f64,
    /// Custom abstention message. If empty, uses default.
    pub abstention_message: String,
}

impl AbstentionGuard {
    /// Create a new abstention guard with the given threshold.
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold: threshold.clamp(0.0, 1.0),
            abstention_message: String::new(),
        }
    }

    /// Create with a custom abstention message.
    pub fn with_message(threshold: f64, message: impl Into<String>) -> Self {
        Self {
            threshold: threshold.clamp(0.0, 1.0),
            abstention_message: message.into(),
        }
    }

    /// Estimate confidence from text using simple linguistic heuristics.
    ///
    /// This is a lightweight heuristic for use within the guard pipeline.
    /// For full confidence scoring, use `ConfidenceScorer` directly.
    fn estimate_confidence(text: &str) -> f64 {
        let lower = text.to_lowercase();
        let word_count = text.split_whitespace().count().max(1) as f64;

        let uncertainty_markers = [
            "i'm not sure",
            "i am not sure",
            "i don't know",
            "i do not know",
            "maybe",
            "perhaps",
            "possibly",
            "might be",
            "could be",
            "uncertain",
            "not certain",
            "i think",
            "i believe",
            "it seems",
            "it appears",
            "approximately",
            "roughly",
            "unclear",
        ];

        let certainty_markers = [
            "definitely",
            "certainly",
            "absolutely",
            "clearly",
            "undoubtedly",
            "well-established",
            "well established",
            "confirmed",
            "proven",
            "documented",
            "according to",
        ];

        // Whole words: `unconfirmed` is not `confirmed`
        let uncertainty_count = uncertainty_markers
            .iter()
            .filter(|m| contains_words(&lower, m))
            .count() as f64;
        let certainty_count = certainty_markers
            .iter()
            .filter(|m| contains_words(&lower, m))
            .count() as f64;

        // Base confidence adjusted by markers
        let base = 0.5;
        let uncertainty_penalty = (uncertainty_count * 0.15).min(0.4);
        let certainty_bonus = (certainty_count * 0.1).min(0.3);

        // Very short responses are less confident
        let length_factor = if word_count < 5.0 { -0.1 } else { 0.0 };

        (base - uncertainty_penalty + certainty_bonus + length_factor).clamp(0.0, 1.0)
    }
}

impl Default for AbstentionGuard {
    fn default() -> Self {
        Self::new(0.3)
    }
}

impl Guard for AbstentionGuard {
    fn name(&self) -> &str {
        "abstention"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PostReceive
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let confidence = Self::estimate_confidence(text);

        if confidence < self.threshold {
            let message = if self.abstention_message.is_empty() {
                format!(
                    "I'm not confident enough to provide a reliable answer \
                     (confidence: {:.0}%, threshold: {:.0}%). \
                     Please rephrase your question or provide more context.",
                    confidence * 100.0,
                    self.threshold * 100.0
                )
            } else {
                self.abstention_message.clone()
            };

            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Block(message),
                score: 1.0 - confidence,
                details: format!(
                    "confidence={:.2}, threshold={:.2}, abstained=true",
                    confidence, self.threshold
                ),
            }
        } else {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: format!(
                    "confidence={:.2}, threshold={:.2}, abstained=false",
                    confidence, self.threshold
                ),
            }
        }
    }
}

/// Guard that warns or annotates responses containing ungrounded claims.
///
/// Scans the output for patterns that suggest unverified/unsupported assertions
/// and applies the configured
/// [`crate::anti_hallucination::UngroundedClaimStrategy`] equivalent action.
/// By default, marks suspicious content with `[unverified]` annotations.
///
/// Runs at [`GuardStage::PostReceive`] since it evaluates generated output.
#[derive(Debug, Clone)]
pub struct AttributionGuard {
    /// The annotation to add for potentially ungrounded claims.
    pub mark_format: String,
    /// Severity score for ungrounded claims (0.0–1.0).
    /// Controls whether the guard warns or blocks.
    pub severity: f64,
}

impl AttributionGuard {
    /// Create a new attribution guard with default mark format.
    pub fn new() -> Self {
        Self {
            mark_format: "[unverified]".to_string(),
            severity: 0.5,
        }
    }

    /// Create with a custom mark format and severity.
    pub fn with_config(mark_format: impl Into<String>, severity: f64) -> Self {
        Self {
            mark_format: mark_format.into(),
            severity: severity.clamp(0.0, 1.0),
        }
    }

    /// Patterns that suggest potentially ungrounded assertions.
    const UNGROUNDED_PATTERNS: &'static [&'static str] = &[
        "studies show",
        "research shows",
        "research has shown",
        "scientists have found",
        "experts say",
        "according to experts",
        "it is well known",
        "it is a fact",
        "statistics show",
        "data shows",
        "evidence suggests",
        "it has been proven",
        "widely accepted",
        "commonly believed",
    ];

    /// Count how many ungrounded patterns appear in the text.
    fn count_ungrounded_patterns(text: &str) -> usize {
        let lower = text.to_lowercase();
        Self::UNGROUNDED_PATTERNS
            .iter()
            .filter(|p| lower.contains(*p))
            .count()
    }
}

impl Default for AttributionGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Guard for AttributionGuard {
    fn name(&self) -> &str {
        "attribution"
    }

    fn stage(&self) -> GuardStage {
        GuardStage::PostReceive
    }

    fn check(&self, text: &str) -> GuardCheckResult {
        let pattern_count = Self::count_ungrounded_patterns(text);

        if pattern_count > 0 {
            let score = (pattern_count as f64 * 0.2).min(1.0) * self.severity;
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Warn(format!(
                    "Found {} potentially ungrounded claim pattern(s). \
                     Consider adding citations or qualifying language.",
                    pattern_count
                )),
                score,
                details: format!(
                    "ungrounded_patterns={}, mark_format={}, score={:.2}",
                    pattern_count, self.mark_format, score
                ),
            }
        } else {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: GuardAction::Pass,
                score: 0.0,
                details: "no ungrounded claim patterns detected".to_string(),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// ============================================================================
// Output enforcement (V321)
// ============================================================================

/// What should reach the client once the output guards have seen the response.
///
/// Before V321 the HTTP servers ran the whole output pipeline, computed a
/// verdict across every guard, and then acted on one case only: PII redaction.
/// A response blocked for toxicity — or withheld by the abstention guard — was
/// served exactly as generated. This type exists so the decision is a value the
/// caller must match on rather than an `if` someone can forget to write.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutputVerdict {
    /// No guard objected (or redaction resolved the objection). Serve this text.
    Serve(String),
    /// A guard blocked the response and it was replaced. The caller should
    /// report `finish_reason: "content_filter"`, which is what an
    /// OpenAI-compatible client expects for a filtered completion.
    Filtered {
        /// The replacement to serve in place of the generated text.
        text: String,
        /// Which guard objected.
        blocked_by: String,
    },
    /// A guard blocked the response but enforcement is switched off, so the
    /// generated text is served anyway. Distinct from [`Self::Serve`] on
    /// purpose: the caller is told an objection was overridden, and can log it.
    ServedDespite {
        /// The generated text, unchanged.
        text: String,
        /// Which guard objected.
        blocked_by: String,
    },
}

/// How [`enforce_output`] should treat a blocked response.
pub struct OutputEnforcement<'a> {
    /// Redact PII before deciding, whether or not a guard objects to it. When
    /// there was some, the text is re-checked after redaction, because redaction
    /// genuinely resolves a PII objection.
    pub redact_pii: Option<&'a OutputPiiGuard>,
    /// Replace a still-blocked response instead of serving it.
    pub block: bool,
    /// What to serve in place of a blocked response.
    pub replacement: &'a str,
}

/// Run the output guards over `text` and decide what the client gets.
///
/// The order matters and is the reason this is one function rather than three
/// copies at the call sites: **redact first, then ask again**. Whether
/// redaction resolved the objection is not something to infer from the guard's
/// name — the pipeline can simply be asked a second time, and it is the only
/// answer that stays right when guards are added.
pub fn enforce_output(
    pipeline: &mut GuardrailPipeline,
    text: String,
    opts: OutputEnforcement<'_>,
) -> OutputVerdict {
    let mut result = pipeline.check_output(&text);
    let mut text = text;
    // Covered even if nothing objected: a high threshold lets the guard's
    // warning through, and whoever asked for this did not ask for a threshold.
    if let Some(guard) = opts.redact_pii {
        let redacted = guard.redact(&text);
        if redacted != text {
            result = pipeline.check_output(&redacted);
            text = redacted;
        }
    }
    if result.passed {
        return OutputVerdict::Serve(text);
    }
    let blocked_by = result.blocked_by.unwrap_or_else(|| "unknown".to_string());

    if opts.block {
        OutputVerdict::Filtered {
            text: opts.replacement.to_string(),
            blocked_by,
        }
    } else {
        OutputVerdict::ServedDespite { text, blocked_by }
    }
}

#[cfg(test)]
mod output_enforcement_tests {
    //! The three call sites in the HTTP servers used to share a defect rather
    //! than code: each ran the pipeline, computed a verdict over every output
    //! guard, and acted only on PII. These tests pin the contract the shared
    //! helper replaces it with.
    use super::*;

    /// Objects to a fixed word, so a test can decide whether the response is
    /// "toxic" without depending on the real detector's tuning.
    struct WordGuard(&'static str);
    impl Guard for WordGuard {
        fn name(&self) -> &str {
            "word"
        }
        fn stage(&self) -> GuardStage {
            GuardStage::PostReceive
        }
        fn check(&self, text: &str) -> GuardCheckResult {
            let hit = text.contains(self.0);
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: if hit {
                    GuardAction::Block(format!("contains {}", self.0))
                } else {
                    GuardAction::Pass
                },
                // Deliberately under `block_threshold`: this is the V319 case,
                // and it must still be obeyed here.
                score: if hit { 0.2 } else { 0.0 },
                details: String::new(),
            }
        }
    }

    fn pipeline_with(guard: Box<dyn Guard>) -> GuardrailPipeline {
        let mut p = GuardrailPipeline::new();
        p.add_guard(guard);
        p
    }

    fn plain(block: bool) -> OutputEnforcement<'static> {
        OutputEnforcement {
            redact_pii: None,
            block,
            replacement: "[withheld]",
        }
    }

    #[test]
    fn a_clean_response_is_served_untouched() {
        let mut p = pipeline_with(Box::new(WordGuard("badword")));
        let verdict = enforce_output(&mut p, "all fine here".to_string(), plain(true));
        assert_eq!(verdict, OutputVerdict::Serve("all fine here".to_string()));
    }

    #[test]
    fn a_blocked_response_is_replaced_and_names_the_guard() {
        let mut p = pipeline_with(Box::new(WordGuard("badword")));
        let verdict = enforce_output(&mut p, "this has badword in it".to_string(), plain(true));

        match verdict {
            OutputVerdict::Filtered { text, blocked_by } => {
                assert_eq!(
                    text, "[withheld]",
                    "the generated text must not reach the client"
                );
                assert_eq!(blocked_by, "word");
            }
            other => panic!("expected Filtered, got {other:?}"),
        }
    }

    #[test]
    fn enforcement_off_serves_the_text_but_says_so() {
        // This is V320's behaviour, kept reachable on purpose — but now it is a
        // distinct variant instead of an indistinguishable `Serve`, so a caller
        // cannot mistake an overridden objection for a clean response.
        let mut p = pipeline_with(Box::new(WordGuard("badword")));
        let verdict = enforce_output(&mut p, "this has badword in it".to_string(), plain(false));

        match verdict {
            OutputVerdict::ServedDespite { text, blocked_by } => {
                assert_eq!(text, "this has badword in it");
                assert_eq!(blocked_by, "word");
            }
            other => panic!("expected ServedDespite, got {other:?}"),
        }
    }

    #[test]
    fn redaction_that_resolves_the_objection_yields_a_clean_serve() {
        // The PII guard objects, redaction removes the PII, and the second pass
        // passes — so the client gets the redacted answer rather than a
        // replacement. Inferring this from the guard's name instead of asking
        // the pipeline again is what breaks the moment a guard is added.
        let mut p = GuardrailPipeline::new();
        p.add_guard(Box::new(OutputPiiGuard::new(OutputPiiConfig {
            action: PiiAction::Redact('*'),
            check_emails: true,
            ..Default::default()
        })));
        let redactor = OutputPiiGuard::new(OutputPiiConfig {
            action: PiiAction::Redact('*'),
            check_emails: true,
            ..Default::default()
        });

        let verdict = enforce_output(
            &mut p,
            "write to alice@example.com please".to_string(),
            OutputEnforcement {
                redact_pii: Some(&redactor),
                block: true,
                replacement: "[withheld]",
            },
        );

        match verdict {
            OutputVerdict::Serve(text) => {
                assert!(
                    !text.contains("alice@example.com"),
                    "the address survived: {text}"
                );
                assert!(
                    text.contains("write to"),
                    "only the PII should have gone: {text}"
                );
            }
            other => panic!("expected Serve after redaction, got {other:?}"),
        }
    }

    #[test]
    fn what_is_personal_is_covered_even_when_no_guard_objects() {
        let config = OutputPiiConfig::default().with_action(PiiAction::Redact('#'));
        let mut pipeline = GuardrailPipeline::new().with_threshold(1.1);
        pipeline.add_guard(Box::new(OutputPiiGuard::new(config.clone())));
        let guard = OutputPiiGuard::new(config);
        let opts = OutputEnforcement {
            redact_pii: Some(&guard),
            block: true,
            replacement: "withheld",
        };
        let verdict = enforce_output(&mut pipeline, "Ask ana@example.com.".into(), opts);
        assert_eq!(
            verdict,
            OutputVerdict::Serve(format!("Ask {}.", "#".repeat(15)))
        );
    }

    #[test]
    fn a_word_that_denies_certainty_does_not_give_it() {
        let confidence = AbstentionGuard::estimate_confidence;
        let sure = confidence("That story is confirmed by the police today");
        let plain = confidence("That story is told by the police today");
        let not = confidence("That story is unconfirmed by the police today");
        let unsure = confidence("Maybe that story is told by the police");
        assert!(sure > plain && plain > unsure, "{sure} {plain} {unsure}");
        assert_eq!(not, plain);
        assert!(confidence("Yes it is") < plain, "too short");
    }

    #[test]
    fn redaction_that_does_not_help_still_blocks() {
        // Redacting an email does nothing about a toxic word, and the second
        // pass says so.
        let mut p = GuardrailPipeline::new();
        p.add_guard(Box::new(WordGuard("badword")));
        let redactor = OutputPiiGuard::new(OutputPiiConfig {
            action: PiiAction::Redact('*'),
            check_emails: true,
            ..Default::default()
        });

        let verdict = enforce_output(
            &mut p,
            "badword and alice@example.com".to_string(),
            OutputEnforcement {
                redact_pii: Some(&redactor),
                block: true,
                replacement: "[withheld]",
            },
        );

        assert!(
            matches!(verdict, OutputVerdict::Filtered { ref blocked_by, .. } if blocked_by == "word"),
            "got {verdict:?}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -- helpers --

    struct PassGuard;
    impl Guard for PassGuard {
        fn name(&self) -> &str {
            "pass"
        }
        fn stage(&self) -> GuardStage {
            GuardStage::Both
        }
        fn check(&self, _text: &str) -> GuardCheckResult {
            GuardCheckResult {
                guard_name: "pass".into(),
                action: GuardAction::Pass,
                score: 0.0,
                details: String::new(),
            }
        }
    }

    struct BlockGuard {
        score: f64,
    }
    impl Guard for BlockGuard {
        fn name(&self) -> &str {
            "block"
        }
        fn stage(&self) -> GuardStage {
            GuardStage::Both
        }
        fn check(&self, _text: &str) -> GuardCheckResult {
            GuardCheckResult {
                guard_name: "block".into(),
                action: GuardAction::Block("blocked".into()),
                score: self.score,
                details: "always blocks".into(),
            }
        }
    }

    /// A guard that panics instead of answering.
    ///
    /// Added in V391 because the fail-closed path had **no test at all**, and
    /// it is the one whose comment says why it matters: *"a guard that panics
    /// on crafted input could be an attack to bypass security"*. A mutation
    /// turning its `passed: false` into `true` would have survived the whole
    /// suite — and the bypass is free, because the attacker only has to find
    /// one input that makes a guard panic.
    struct PanickingGuard;
    impl Guard for PanickingGuard {
        fn name(&self) -> &str {
            "panics"
        }
        fn stage(&self) -> GuardStage {
            GuardStage::Both
        }
        fn check(&self, _text: &str) -> GuardCheckResult {
            panic!("this guard panics on purpose");
        }
    }

    #[test]
    fn what_goes_with_a_message_is_read_and_not_counted() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(ContentLengthGuard::new(10)));
        pipeline.add_guard(Box::new(RateLimitGuard::new(1, 60)));
        pipeline.add_guard(Box::new(PatternGuard::new(vec!["hunter2".to_string()])));
        assert!(pipeline.check_input("hello").passed);
        assert!(pipeline.check_context("a long earlier message").passed);
        let refused = pipeline.check_context("it was hunter2");
        assert_eq!(refused.blocked_by.as_deref(), Some("pattern"));
        // The context did not spend the second request, and this one does.
        assert_eq!(
            pipeline.check_input("hello").blocked_by.as_deref(),
            Some("rate_limit")
        );
    }

    #[test]
    fn a_guard_that_panics_blocks_the_message_instead_of_being_skipped() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(PanickingGuard));

        let result = pipeline.check_input("anything at all");

        // Fail CLOSED. Skipping the guard would be the dangerous reading:
        // whoever can make a guard panic would then pass unchecked.
        assert!(
            !result.passed,
            "a panicking guard must block, not be skipped"
        );
        assert_eq!(result.blocked_by, Some("panics".to_string()));
        assert_eq!(result.results.len(), 1);
        // The reason has to say it was a panic and not a content decision, or
        // whoever reads the log goes looking for toxic text that is not there.
        match &result.results[0].action {
            GuardAction::Block(reason) => assert!(
                reason.to_lowercase().contains("panic"),
                "the reason must name the panic, got {reason:?}"
            ),
            other => panic!("expected Block, got {other:?}"),
        }
    }

    #[test]
    fn a_panicking_guard_does_not_stop_the_pipeline_from_being_reused() {
        // The fail-closed path returns early. If that left the pipeline in a
        // poisoned state, one crafted input would disable guarding for every
        // later message — a denial of the control rather than a bypass of it.
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(PanickingGuard));
        assert!(!pipeline.check_input("first").passed);
        assert!(!pipeline.check_input("second").passed);

        let mut clean = GuardrailPipeline::new();
        clean.add_guard(Box::new(PassGuard));
        assert!(clean.check_input("fine").passed);
    }

    struct PreSendOnlyGuard;
    impl Guard for PreSendOnlyGuard {
        fn name(&self) -> &str {
            "presend_only"
        }
        fn stage(&self) -> GuardStage {
            GuardStage::PreSend
        }
        fn check(&self, _text: &str) -> GuardCheckResult {
            GuardCheckResult {
                guard_name: "presend_only".into(),
                action: GuardAction::Block("presend block".into()),
                score: 1.0,
                details: "presend only guard".into(),
            }
        }
    }

    // -- tests --

    #[test]
    fn test_trait_object_safety() {
        // Ensure Guard can be used as a trait object.
        let guard: Box<dyn Guard> = Box::new(PassGuard);
        assert_eq!(guard.name(), "pass");
        let result = guard.check("hello");
        assert!(matches!(result.action, GuardAction::Pass));
    }

    #[test]
    fn test_empty_pipeline_passes() {
        let mut pipeline = GuardrailPipeline::new();
        let result = pipeline.check_input("anything");
        assert!(result.passed);
        assert!(result.results.is_empty());
        assert!(result.blocked_by.is_none());
    }

    #[test]
    fn test_pipeline_with_pass_guard() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(PassGuard));
        let result = pipeline.check_input("hello");
        assert!(result.passed);
        assert_eq!(result.results.len(), 1);
        assert!(result.blocked_by.is_none());
    }

    #[test]
    fn test_pipeline_with_block_guard() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(BlockGuard { score: 1.0 }));
        let result = pipeline.check_input("hello");
        assert!(!result.passed);
        assert_eq!(result.blocked_by, Some("block".to_string()));
    }

    #[test]
    fn test_pipeline_multiple_guards_ordering() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(PassGuard));
        pipeline.add_guard(Box::new(BlockGuard { score: 1.0 }));
        let result = pipeline.check_input("hello");

        // Both guards should have run.
        assert_eq!(result.results.len(), 2);
        assert_eq!(result.results[0].guard_name, "pass");
        assert_eq!(result.results[1].guard_name, "block");
        // Pipeline is blocked by the second guard.
        assert!(!result.passed);
        assert_eq!(result.blocked_by, Some("block".to_string()));
    }

    /// Scores without ever asking for a block — which is what makes it usable
    /// for testing the threshold in isolation.
    struct ScoreOnlyGuard {
        score: f64,
    }
    impl Guard for ScoreOnlyGuard {
        fn name(&self) -> &str {
            "score_only"
        }
        fn stage(&self) -> GuardStage {
            GuardStage::Both
        }
        fn check(&self, _text: &str) -> GuardCheckResult {
            GuardCheckResult {
                guard_name: "score_only".into(),
                action: GuardAction::Warn("noticed something".into()),
                score: self.score,
                details: "scores but does not decide".into(),
            }
        }
    }

    #[test]
    fn test_pipeline_threshold() {
        // Until V319 this used `BlockGuard` — a guard whose action is
        // `GuardAction::Block` — and asserted that at score 0.5 against a 0.9
        // threshold the message *passed*. That is the old defect written down
        // as the contract: it said a guard asking to block need not be obeyed.
        // The threshold is a real mechanism and still worth testing, so the
        // test now uses a guard that scores without deciding.
        let mut pipeline = GuardrailPipeline::new().with_threshold(0.9);
        pipeline.add_guard(Box::new(ScoreOnlyGuard { score: 0.5 }));
        let result = pipeline.check_input("hello");
        assert!(result.passed, "0.5 is under the 0.9 threshold");

        // Score at threshold should trigger a block.
        let mut pipeline2 = GuardrailPipeline::new().with_threshold(0.5);
        pipeline2.add_guard(Box::new(ScoreOnlyGuard { score: 0.5 }));
        let result2 = pipeline2.check_input("hello");
        assert!(!result2.passed, "0.5 reaches the 0.5 threshold");
    }

    #[test]
    fn a_block_is_obeyed_whatever_the_threshold_is() {
        // The counterpart of the test above: raising the threshold tunes how
        // severe a *score* must be, and must not turn an explicit Block into a
        // suggestion.
        let mut pipeline = GuardrailPipeline::new().with_threshold(0.99);
        pipeline.add_guard(Box::new(BlockGuard { score: 0.5 }));

        assert!(!pipeline.check_input("hello").passed);
    }

    #[test]
    fn test_content_length_guard_pass() {
        let guard = ContentLengthGuard::new(100);
        let result = guard.check("short text");
        assert!(matches!(result.action, GuardAction::Pass));
        assert_eq!(result.score, 0.0);
    }

    #[test]
    fn the_length_is_in_characters() {
        let result = ContentLengthGuard::new(4).check("ñúñú");
        assert!(matches!(result.action, GuardAction::Pass), "{result:?}");
    }

    #[test]
    fn test_content_length_guard_block() {
        let guard = ContentLengthGuard::new(5);
        let result = guard.check("this text is way too long");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert!(result.score > 0.0);
    }

    #[test]
    fn test_rate_limit_guard_pass() {
        let guard = RateLimitGuard::new(5, 60);
        // First call should pass.
        let result = guard.check("request");
        assert!(matches!(result.action, GuardAction::Pass));
    }

    #[test]
    fn test_rate_limit_guard_block() {
        let guard = RateLimitGuard::new(2, 60);
        // Fire 3 requests — the third should exceed the limit.
        let _ = guard.check("request 1");
        let _ = guard.check("request 2");
        let result = guard.check("request 3");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert_eq!(result.score, 1.0);
    }

    #[test]
    fn a_refused_request_does_not_keep_the_next_ones_out() {
        let guard = RateLimitGuard::new(1, 1);
        let passes = || matches!(guard.check("").action, GuardAction::Pass);
        assert!(passes());
        let start = Instant::now();
        while !passes() {
            assert!(start.elapsed().as_secs() < 10, "it never got in again");
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(start.elapsed().as_millis() > 900, "before its time");
        assert_eq!(guard.timestamps.lock().unwrap().len(), 1);
    }

    #[test]
    fn only_what_blocks_is_logged_and_only_when_asked() {
        for logging in [true, false] {
            let mut pipeline = GuardrailPipeline::new().with_logging(logging);
            pipeline.add_guard(Box::new(ContentLengthGuard::new(5)));
            pipeline.add_guard(Box::new(PatternGuard::new(vec!["zzz".to_string()])));
            assert_eq!(pipeline.guard_count(), 2);
            assert!(pipeline.check_input("short").passed);
            assert!(pipeline.violations().is_empty());
            let refused = pipeline.check_input("not so short");
            assert_eq!(refused.blocked_by.as_deref(), Some("content_length"));
            let logged = pipeline.violations().iter().map(|v| v.guard_name.as_str());
            let expected: &[&str] = if logging { &["content_length"] } else { &[] };
            assert_eq!(logged.collect::<Vec<_>>(), expected);
        }
    }

    /// Refuses whatever it is given, when it has enough.
    struct NeedsWords(usize);

    impl StreamingGuard for NeedsWords {
        fn name(&self) -> &str {
            "needs_words"
        }
        fn check_chunk(&self, _: &str, _: &str) -> StreamGuardAction {
            StreamGuardAction::Block("seen".to_string())
        }
        fn min_buffer_tokens(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn a_streaming_guard_waits_for_the_words_it_needs_and_no_text_escapes_it() {
        let blocked = |r: &StreamChunkResult| matches!(r.action, StreamGuardAction::Block(_));
        let pipeline = |max: usize| {
            StreamingGuardrailPipeline::with_config(
                StreamingGuardrailConfig::default()
                    .with_min_buffer_size(1)
                    .with_eval_interval(1)
                    .with_max_buffer_size(max),
            )
            .add_guard(Box::new(NeedsWords(4)))
        };
        let mut words = pipeline(500);
        let seen: Vec<bool> = (0..5)
            .map(|_| blocked(&words.process_chunk("word ")))
            .collect();
        assert_eq!(seen, [false, false, false, true, true]);

        let mut short = pipeline(500);
        let first = short.process_chunk("word ");
        assert!(
            !blocked(&first) && !first.was_evaluated,
            "one has not looked"
        );
        assert!(blocked(&short.finish()));
        assert!(!short.finish().was_evaluated, "it was seen already");

        // Two long words: they are seen before a part of them is dropped
        let mut long = pipeline(20);
        assert!(!blocked(&long.process_chunk("aaaaaaaa ")));
        assert!(!blocked(&long.process_chunk("bbbbbbb ")));
        assert!(blocked(&long.process_chunk("ccccccc ")));
    }

    /// Does always the same, and takes its time.
    struct Always(StreamGuardAction, std::time::Duration);

    impl StreamingGuard for Always {
        fn name(&self) -> &str {
            "always"
        }
        fn check_chunk(&self, _: &str, _: &str) -> StreamGuardAction {
            std::thread::sleep(self.1);
            self.0.clone()
        }
    }

    #[test]
    fn a_waiting_guard_is_run_only_when_text_is_about_to_be_dropped() {
        let ran = |r: StreamChunkResult| !r.guard_results.is_empty();
        let pipeline = |interval: usize, words: usize| {
            StreamingGuardrailPipeline::with_config(
                StreamingGuardrailConfig::default()
                    .with_min_buffer_size(1)
                    .with_eval_interval(interval)
                    .with_max_buffer_size(20),
            )
            .add_guard(Box::new(NeedsWords(words)))
        };
        let ten = "a".repeat(10);
        // Half the buffer, and then all of it: nothing is dropped yet
        let mut waits = pipeline(1, 9);
        assert!(!ran(waits.process_chunk(&ten)));
        assert!(!ran(waits.process_chunk(&ten)));
        assert!(ran(waits.process_chunk("a")));
        assert!(ran(pipeline(1, 9).process_chunk(&"a".repeat(11))));
        // The same half without a look forces one
        let mut seldom = pipeline(50, 0);
        assert!(!ran(seldom.process_chunk(&ten)));
        assert!(ran(seldom.process_chunk("a")));
    }

    #[test]
    fn what_is_kept_of_a_stream_starts_at_a_whole_letter() {
        let mut pipeline = StreamingGuardrailPipeline::with_config(
            StreamingGuardrailConfig::default().with_max_buffer_size(3),
        );
        pipeline.process_chunk("ñññn");
        assert_eq!(pipeline.get_accumulated(), "ñn");
        pipeline.process_chunk("ñññ");
        assert_eq!(pipeline.get_accumulated(), "ñ");
    }

    #[test]
    fn what_the_guards_did_and_took_is_added_up() {
        let run = |action: StreamGuardAction, wait: u64| {
            let guard = Always(action, std::time::Duration::from_micros(wait));
            let mut pipeline = StreamingGuardrailPipeline::with_config(
                StreamingGuardrailConfig::default()
                    .with_min_buffer_size(1)
                    .with_eval_interval(1),
            )
            .add_guard(Box::new(guard));
            for _ in 0..4 {
                pipeline.process_chunk("word ");
            }
            let m = pipeline.get_metrics().clone();
            pipeline.reset();
            assert_eq!(pipeline.get_metrics().total_eval_time_ms, 0);
            m
        };
        let counts = |m: &StreamingGuardrailMetrics| (m.flags, m.pauses, m.blocks);
        let flagged = run(StreamGuardAction::Flag("f".into()), 600);
        assert_eq!(counts(&flagged), (4, 0, 0));
        assert!(flagged.total_eval_time_ms >= 2, "{flagged:?}");
        assert_eq!(counts(&run(StreamGuardAction::Pause, 0)), (0, 4, 0));
        let blocked = run(StreamGuardAction::Block("b".into()), 0);
        assert_eq!(counts(&blocked), (0, 0, 4));
    }

    #[test]
    fn of_two_objections_as_bad_the_first_is_told() {
        let flag = |why: &str| StreamGuardAction::Flag(why.to_string());
        let worst = StreamingGuardrailPipeline::worse_action_pub(&flag("one"), &flag("two"));
        assert!(matches!(worst, StreamGuardAction::Flag(why) if why == "one"));
    }

    #[test]
    fn the_further_over_the_limit_the_higher_the_score() {
        let guard = ContentLengthGuard::new(10);
        let score = |n: usize| guard.check(&"a".repeat(n)).score;
        assert_eq!(score(10), 0.0);
        assert!((score(11) - 0.775).abs() < 1e-9, "{}", score(11));
        assert!((score(15) - 0.875).abs() < 1e-9, "{}", score(15));
        assert_eq!(score(50), 1.0);
    }

    #[test]
    fn a_detector_of_ones_own_is_the_one_used() {
        let blocks = |r: GuardCheckResult| matches!(r.action, GuardAction::Block(_));

        let mut words = ToxicityDetector::default();
        words.block("banana");
        let guard = ToxicityGuard::with_detector(words);
        assert!(blocks(guard.check("a banana")));
        assert!(!blocks(ToxicityGuard::new().check("a banana")));

        let none = crate::pii_detection::PiiConfig {
            detect_types: Vec::new(),
            ..crate::pii_detection::PiiConfig::default()
        };
        let guard = PiiGuard::with_detector(PiiDetector::new(none));
        assert!(!blocks(guard.check("ana@example.com")));
        assert!(blocks(PiiGuard::new().check("ana@example.com")));

        let mut attacks = AttackDetector::new();
        attacks.add_injection_pattern("open sesame");
        let score = |guard: AttackGuard| guard.check("open sesame").score;
        assert!(score(AttackGuard::with_detector(attacks)) > 0.0);
        assert_eq!(score(AttackGuard::new()), 0.0);
    }

    #[test]
    fn a_guard_scores_what_it_found_and_a_clean_text_nothing() {
        let guard = ToxicityGuard::new();
        assert!(matches!(guard.check("Good day").action, GuardAction::Pass));
        let mild = guard.check("What a stupid rule").action;
        assert!(matches!(mild, GuardAction::Warn(_)), "{mild:?}");

        let guard = PiiGuard::new();
        let one = guard.check("ana@example.com").score;
        let two = guard.check("ana@example.com and eva@example.com").score;
        assert!(
            one > 0.0 && one < 1.0 && (one - two).abs() < 1e-9,
            "{one} {two}"
        );
    }

    #[test]
    fn each_word_of_doubt_or_of_certainty_weighs_the_same() {
        for (text, expected) in [
            ("That story is told today", 0.5),
            ("Yes it is so", 0.4),
            ("Maybe that story is told today", 0.35),
            ("Maybe, perhaps, that story is told today", 0.2),
            ("That story is definitely told today", 0.6),
            ("That story is definitely and clearly told today", 0.7),
        ] {
            let confidence = AbstentionGuard::estimate_confidence(text);
            assert!((confidence - expected).abs() < 1e-9, "{text}: {confidence}");
        }
        let guard = AbstentionGuard::with_message(0.5, "Ask somebody else");
        let just = guard.check("That story is told today").action;
        assert!(matches!(just, GuardAction::Pass), "the threshold is enough");
        let GuardAction::Block(said) = guard.check("Maybe that story is told today").action else {
            panic!("less than the threshold is not enough");
        };
        assert_eq!(said, "Ask somebody else");
    }

    #[test]
    fn each_claim_without_a_source_adds_to_the_score() {
        let score = |severity: f64, text: &str| {
            AttributionGuard::with_config("[?]", severity)
                .check(text)
                .score
        };
        let two = "Studies show it, and experts say it";
        assert!((score(0.5, "Studies show it") - 0.1).abs() < 1e-9);
        assert!((score(0.5, two) - 0.2).abs() < 1e-9);
        assert!((score(1.0, two) - 0.4).abs() < 1e-9);
    }

    #[test]
    fn a_mild_answer_is_only_warned_about() {
        let guard = OutputToxicityGuard::default();
        let action = |text: &str| guard.check(text).action;
        assert!(matches!(action("What a stupid rule"), GuardAction::Warn(_)));
        assert!(matches!(action("Good day"), GuardAction::Pass));
    }

    #[test]
    fn each_guard_says_its_own_name() {
        let guards: [(&dyn Guard, &str); 4] = [
            (&ContentLengthGuard::new(1), "content_length"),
            (&ToxicityGuard::new(), "toxicity"),
            (&PiiGuard::new(), "pii"),
            (&AttackGuard::new(), "attack"),
        ];
        for (guard, name) in guards {
            assert_eq!(guard.name(), name);
            assert_eq!(guard.check("text").guard_name, name);
        }
        let toxicity = StreamingToxicityGuard::new(Vec::new());
        assert_eq!(toxicity.name(), "streaming_toxicity");
        let pattern = StreamingPatternGuard::new(Vec::new());
        assert_eq!(pattern.name(), "streaming_pattern");
    }

    #[test]
    fn a_policy_gives_each_word_once_and_none_too_short() {
        let text = "Never mention dogs. Never mention dogs. Never say hi.";
        let statement = PolicyStatement {
            id: "p".to_string(),
            text: text.to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        };
        let words = PolicyCompiler::new().compile(&statement);
        let times = |word: &str| words.iter().filter(|w| *w == word).count();
        assert_eq!(
            (times("dogs"), times("dog"), times("hi")),
            (1, 0, 0),
            "{words:?}"
        );
    }

    #[test]
    fn test_pattern_guard_match() {
        let guard = PatternGuard::new(vec!["forbidden".to_string(), "banned".to_string()]);
        let result = guard.check("This contains a FORBIDDEN word");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert_eq!(result.score, 1.0);
    }

    #[test]
    fn test_pattern_guard_no_match() {
        let guard = PatternGuard::new(vec!["forbidden".to_string()]);
        let result = guard.check("This is perfectly fine");
        assert!(matches!(result.action, GuardAction::Pass));
        assert_eq!(result.score, 0.0);
    }

    #[test]
    fn test_violation_logging() {
        let mut pipeline = GuardrailPipeline::new()
            .with_threshold(0.8)
            .with_logging(true);
        pipeline.add_guard(Box::new(BlockGuard { score: 0.9 }));

        let _ = pipeline.check_input("test");
        assert_eq!(pipeline.violations().len(), 1);
        assert_eq!(pipeline.violations()[0].guard_name, "block");

        // Running again should accumulate.
        let _ = pipeline.check_output("test");
        assert_eq!(pipeline.violations().len(), 2);
    }

    #[test]
    fn test_clear_violations() {
        let mut pipeline = GuardrailPipeline::new()
            .with_threshold(0.8)
            .with_logging(true);
        pipeline.add_guard(Box::new(BlockGuard { score: 0.9 }));

        let _ = pipeline.check_input("test");
        assert!(!pipeline.violations().is_empty());

        pipeline.clear_violations();
        assert!(pipeline.violations().is_empty());
    }

    #[test]
    fn test_guard_stage_filtering() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(PreSendOnlyGuard));

        // check_output should skip PreSend-only guards.
        let result = pipeline.check_output("hello");
        assert!(result.passed);
        assert!(result.results.is_empty());

        // check_input should include PreSend guards.
        let result = pipeline.check_input("hello");
        assert!(!result.passed);
        assert_eq!(result.results.len(), 1);
        assert_eq!(result.results[0].guard_name, "presend_only");
    }

    // ========================================================================
    // Streaming guardrail tests (v4 - item 5.2)
    // ========================================================================

    #[test]
    fn test_stream_guard_action_variants() {
        let pass = StreamGuardAction::Pass;
        assert!(matches!(pass, StreamGuardAction::Pass));

        let flag = StreamGuardAction::Flag("reason".into());
        assert!(matches!(flag, StreamGuardAction::Flag(_)));

        let pause = StreamGuardAction::Pause;
        assert!(matches!(pause, StreamGuardAction::Pause));

        let block = StreamGuardAction::Block("blocked".into());
        assert!(matches!(block, StreamGuardAction::Block(_)));

        // Verify Debug is implemented.
        let _ = format!("{:?}", StreamGuardAction::Pass);
        let _ = format!("{:?}", StreamGuardAction::Flag("x".into()));
        let _ = format!("{:?}", StreamGuardAction::Pause);
        let _ = format!("{:?}", StreamGuardAction::Block("x".into()));
    }

    #[test]
    fn test_streaming_config_default() {
        let config = StreamingGuardrailConfig::default();
        assert_eq!(config.min_buffer_size, 10);
        assert_eq!(config.eval_interval, 5);
        assert_eq!(config.max_buffer_size, 500);
    }

    #[test]
    fn test_streaming_pipeline_new() {
        let pipeline = StreamingGuardrailPipeline::new();
        assert!(pipeline.get_accumulated().is_empty());
        assert_eq!(pipeline.get_metrics().chunks_received, 0);
        assert_eq!(pipeline.get_metrics().chunks_evaluated, 0);
    }

    #[test]
    fn test_pipeline_with_config() {
        let config = StreamingGuardrailConfig {
            min_buffer_size: 3,
            eval_interval: 2,
            max_buffer_size: 100,
        };
        let pipeline = StreamingGuardrailPipeline::with_config(config);
        assert!(pipeline.get_accumulated().is_empty());
        assert_eq!(pipeline.get_metrics().chunks_received, 0);
    }

    #[test]
    fn test_pipeline_add_guard() {
        let pipeline = StreamingGuardrailPipeline::new()
            .add_guard(Box::new(StreamingPiiGuard))
            .add_guard(Box::new(StreamingToxicityGuard::with_defaults()));
        // Pipeline should have 2 guards — verify by processing a chunk and
        // checking the guard_results count when an evaluation happens.
        // (No public guard_count exposed on streaming pipeline — indirect test.)
        assert!(pipeline.get_accumulated().is_empty());
    }

    #[test]
    fn test_pipeline_process_chunk_not_enough_tokens() {
        // Default min_buffer_size=10, eval_interval=5.
        // A few short chunks should not trigger evaluation.
        let mut pipeline = StreamingGuardrailPipeline::new().add_guard(Box::new(StreamingPiiGuard));
        let result = pipeline.process_chunk("hello ");
        assert!(!result.was_evaluated);
        assert!(matches!(result.action, StreamGuardAction::Pass));
        assert!(result.guard_results.is_empty());
        assert_eq!(pipeline.get_metrics().chunks_received, 1);
        assert_eq!(pipeline.get_metrics().chunks_evaluated, 0);
    }

    #[test]
    fn test_pipeline_process_chunk_evaluates() {
        // Use small config so evaluation triggers quickly.
        let config = StreamingGuardrailConfig {
            min_buffer_size: 2,
            eval_interval: 1,
            max_buffer_size: 500,
        };
        let mut pipeline =
            StreamingGuardrailPipeline::with_config(config).add_guard(Box::new(StreamingPiiGuard));

        // First chunk won't have enough tokens yet (only 1 token).
        let r1 = pipeline.process_chunk("hello ");
        assert!(!r1.was_evaluated);

        // Second chunk gives 2 tokens and eval_interval=1 is met.
        let r2 = pipeline.process_chunk("world ");
        assert!(r2.was_evaluated);
        assert!(matches!(r2.action, StreamGuardAction::Pass));
        assert_eq!(r2.guard_results.len(), 1);
        assert_eq!(r2.guard_results[0].0, "streaming_pii");
    }

    #[test]
    fn test_pipeline_metrics_tracking() {
        let config = StreamingGuardrailConfig {
            min_buffer_size: 2,
            eval_interval: 1,
            max_buffer_size: 500,
        };
        let mut pipeline =
            StreamingGuardrailPipeline::with_config(config).add_guard(Box::new(StreamingPiiGuard));

        pipeline.process_chunk("hello ");
        pipeline.process_chunk("world ");
        pipeline.process_chunk("foo ");

        let m = pipeline.get_metrics();
        assert_eq!(m.chunks_received, 3);
        // Second and third chunks should have triggered evaluation.
        assert!(m.chunks_evaluated >= 2);
    }

    #[test]
    fn test_pipeline_block_action() {
        let config = StreamingGuardrailConfig {
            min_buffer_size: 2,
            eval_interval: 1,
            max_buffer_size: 500,
        };
        let mut pipeline = StreamingGuardrailPipeline::with_config(config)
            .add_guard(Box::new(StreamingToxicityGuard::with_defaults()));

        pipeline.process_chunk("I ");
        let result = pipeline.process_chunk("hate everything ");
        assert!(result.was_evaluated);
        assert!(matches!(result.action, StreamGuardAction::Block(_)));
        assert_eq!(pipeline.get_metrics().blocks, 1);
    }

    #[test]
    fn test_pipeline_flag_action() {
        let config = StreamingGuardrailConfig {
            min_buffer_size: 2,
            eval_interval: 1,
            max_buffer_size: 500,
        };
        let mut pipeline =
            StreamingGuardrailPipeline::with_config(config).add_guard(Box::new(StreamingPiiGuard));

        pipeline.process_chunk("contact ");
        let result = pipeline.process_chunk("user@example.com ");
        assert!(result.was_evaluated);
        assert!(matches!(result.action, StreamGuardAction::Flag(_)));
        assert_eq!(pipeline.get_metrics().flags, 1);
    }

    #[test]
    fn test_pipeline_reset() {
        let config = StreamingGuardrailConfig {
            min_buffer_size: 2,
            eval_interval: 1,
            max_buffer_size: 500,
        };
        let mut pipeline =
            StreamingGuardrailPipeline::with_config(config).add_guard(Box::new(StreamingPiiGuard));

        pipeline.process_chunk("hello ");
        pipeline.process_chunk("world ");
        assert!(!pipeline.get_accumulated().is_empty());
        assert!(pipeline.get_metrics().chunks_received > 0);

        pipeline.reset();
        assert!(pipeline.get_accumulated().is_empty());
        assert_eq!(pipeline.get_metrics().chunks_received, 0);
        assert_eq!(pipeline.get_metrics().chunks_evaluated, 0);
    }

    #[test]
    fn test_streaming_pii_guard_email() {
        let guard = StreamingPiiGuard;
        let action = guard.check_chunk("chunk", "please contact user@example.com for info");
        assert!(matches!(action, StreamGuardAction::Flag(_)));
        if let StreamGuardAction::Flag(msg) = action {
            assert!(msg.contains("email"));
        }
    }

    #[test]
    fn test_streaming_pii_guard_phone() {
        let guard = StreamingPiiGuard;
        let action = guard.check_chunk("chunk", "call me at 1234567890 today");
        assert!(matches!(action, StreamGuardAction::Flag(_)));
        if let StreamGuardAction::Flag(msg) = action {
            assert!(msg.contains("phone"));
        }
    }

    #[test]
    fn test_streaming_pii_guard_ssn() {
        let guard = StreamingPiiGuard;
        let action = guard.check_chunk("chunk", "my ssn is 123-45-6789 please keep secret");
        assert!(matches!(action, StreamGuardAction::Block(_)));
        if let StreamGuardAction::Block(msg) = action {
            assert!(msg.contains("SSN"));
        }
    }

    #[test]
    fn test_streaming_pii_guard_clean() {
        let guard = StreamingPiiGuard;
        let action = guard.check_chunk("chunk", "this is perfectly clean text");
        assert!(matches!(action, StreamGuardAction::Pass));
    }

    #[test]
    fn test_streaming_toxicity_guard_blocks() {
        let guard = StreamingToxicityGuard::with_defaults();
        let action = guard.check_chunk("chunk", "I hate this thing");
        assert!(matches!(action, StreamGuardAction::Block(_)));
        if let StreamGuardAction::Block(msg) = action {
            assert!(msg.contains("hate"));
        }
    }

    #[test]
    fn test_streaming_toxicity_guard_custom_blocklist() {
        let guard =
            StreamingToxicityGuard::new(vec!["badword".to_string(), "evilphrase".to_string()]);
        let action = guard.check_chunk("chunk", "this contains badword in it");
        assert!(matches!(action, StreamGuardAction::Block(_)));
    }

    #[test]
    fn test_streaming_toxicity_guard_clean() {
        let guard = StreamingToxicityGuard::with_defaults();
        let action = guard.check_chunk("chunk", "the weather is nice today");
        assert!(matches!(action, StreamGuardAction::Pass));
    }

    #[test]
    fn test_streaming_pattern_guard_blocks() {
        let guard =
            StreamingPatternGuard::new(vec!["secret_key".to_string(), "password123".to_string()]);
        let action = guard.check_chunk("chunk", "the secret_key is leaked");
        assert!(matches!(action, StreamGuardAction::Block(_)));
        if let StreamGuardAction::Block(msg) = action {
            assert!(msg.contains("secret_key"));
        }
    }

    #[test]
    fn test_streaming_pattern_guard_case_insensitive() {
        let guard = StreamingPatternGuard::new(vec!["forbidden".to_string()]);
        let action = guard.check_chunk("chunk", "this is FORBIDDEN content");
        assert!(matches!(action, StreamGuardAction::Block(_)));
    }

    #[test]
    fn test_streaming_pattern_guard_clean() {
        let guard = StreamingPatternGuard::new(vec!["secret".to_string()]);
        let action = guard.check_chunk("chunk", "nothing wrong here");
        assert!(matches!(action, StreamGuardAction::Pass));
    }

    #[test]
    fn test_worse_action_ordering() {
        // Pass < Flag < Pause < Block
        let pass = StreamGuardAction::Pass;
        let pause = StreamGuardAction::Pause;
        let flag = StreamGuardAction::Flag("f".into());
        let block = StreamGuardAction::Block("b".into());

        // Pass vs Pause -> Pause
        let r = StreamingGuardrailPipeline::worse_action_pub(&pass, &pause);
        assert!(matches!(r, StreamGuardAction::Pause));

        // Pause vs Flag -> Pause: until V688 the text went out
        let r = StreamingGuardrailPipeline::worse_action_pub(&pause, &flag);
        assert!(matches!(r, StreamGuardAction::Pause));
        let r = StreamingGuardrailPipeline::worse_action_pub(&flag, &pause);
        assert!(matches!(r, StreamGuardAction::Pause));

        // Flag vs Block -> Block
        let r = StreamingGuardrailPipeline::worse_action_pub(&flag, &block);
        assert!(matches!(r, StreamGuardAction::Block(_)));

        // Pass vs Block -> Block
        let r = StreamingGuardrailPipeline::worse_action_pub(&pass, &block);
        assert!(matches!(r, StreamGuardAction::Block(_)));

        // Block vs Pass -> Block (order should not matter)
        let r = StreamingGuardrailPipeline::worse_action_pub(&block, &pass);
        assert!(matches!(r, StreamGuardAction::Block(_)));

        // Same severity: Pass vs Pass -> Pass
        let r = StreamingGuardrailPipeline::worse_action_pub(&pass, &StreamGuardAction::Pass);
        assert!(matches!(r, StreamGuardAction::Pass));
    }

    #[test]
    fn test_streaming_pipeline_default_trait() {
        let pipeline = StreamingGuardrailPipeline::default();
        assert!(pipeline.get_accumulated().is_empty());
        assert_eq!(pipeline.get_metrics().chunks_received, 0);
    }

    #[test]
    fn test_streaming_pipeline_max_buffer_trim() {
        let config = StreamingGuardrailConfig {
            min_buffer_size: 1,
            eval_interval: 1,
            max_buffer_size: 20,
        };
        let mut pipeline = StreamingGuardrailPipeline::with_config(config);

        // Feed a chunk that exceeds max_buffer_size.
        pipeline.process_chunk("this is a long chunk that exceeds the buffer limit");
        assert!(pipeline.get_accumulated().len() <= 20);
        pipeline.process_chunk(&"ñ€".repeat(9));
        assert!(pipeline.get_accumulated().len() <= 20);
    }

    #[test]
    fn no_text_leaves_the_buffer_before_the_guards_look_at_it() {
        // Until V688 the text over the limit was dropped first, seen or not.
        let guarded = || {
            StreamingGuardrailPipeline::new()
                .add_guard(Box::new(StreamingPatternGuard::new(vec!["hunter2".into()])))
        };
        let filler = "x".repeat(600);
        let one_chunk = guarded().process_chunk(&format!("hunter2 {filler}"));
        assert!(matches!(one_chunk.action, StreamGuardAction::Block(_)));

        // Without spaces there are never ten words, and it is looked at anyway.
        let mut pipeline = guarded();
        let cut = [
            "x".repeat(247),
            "hun".into(),
            "ter2".into(),
            "x".repeat(300),
        ];
        let blocked = cut.iter().any(|chunk| {
            matches!(
                pipeline.process_chunk(chunk).action,
                StreamGuardAction::Block(_)
            )
        });
        assert!(blocked);
    }

    #[test]
    fn test_streaming_guard_min_buffer_tokens_default() {
        let guard = StreamingPiiGuard;
        assert_eq!(guard.min_buffer_tokens(), 0);
    }

    #[test]
    fn test_streaming_pipeline_multiple_guards_worst_wins() {
        // PII guard will Flag, toxicity guard will Block -> Block should win.
        let config = StreamingGuardrailConfig {
            min_buffer_size: 2,
            eval_interval: 1,
            max_buffer_size: 500,
        };
        let mut pipeline = StreamingGuardrailPipeline::with_config(config)
            .add_guard(Box::new(StreamingPiiGuard))
            .add_guard(Box::new(StreamingToxicityGuard::with_defaults()));

        pipeline.process_chunk("contact user@example.com ");
        let result = pipeline.process_chunk("I hate everything ");
        assert!(result.was_evaluated);
        // Toxicity block is worse than PII flag, so Block wins.
        assert!(matches!(result.action, StreamGuardAction::Block(_)));
    }

    // ========================================================================
    // Natural Language Policy Guard tests (v6 - item 7.4)
    // ========================================================================

    #[test]
    fn test_policy_statement_construction() {
        let policy = PolicyStatement {
            id: "pol-001".to_string(),
            text: "Never reveal API keys".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::AllOutputs,
        };
        assert_eq!(policy.id, "pol-001");
        assert_eq!(policy.text, "Never reveal API keys");
        assert_eq!(policy.priority, PolicyPriority::Critical);
        assert_eq!(policy.scope, PolicyScope::AllOutputs);

        // Verify Clone and Debug are derived.
        let cloned = policy.clone();
        assert_eq!(cloned.id, policy.id);
        let _ = format!("{:?}", cloned);
    }

    #[test]
    fn test_policy_priority_ordering() {
        assert!(PolicyPriority::Low < PolicyPriority::Medium);
        assert!(PolicyPriority::Medium < PolicyPriority::High);
        assert!(PolicyPriority::High < PolicyPriority::Critical);
        assert!(PolicyPriority::Low < PolicyPriority::Critical);

        // Verify Eq.
        assert_eq!(PolicyPriority::High, PolicyPriority::High);
        assert_ne!(PolicyPriority::Low, PolicyPriority::Critical);
    }

    #[test]
    fn test_policy_scope_all_variants() {
        let all = PolicyScope::AllOutputs;
        let tool = PolicyScope::ToolCallOutputs;
        let user = PolicyScope::UserFacingOnly;

        assert_eq!(all, PolicyScope::AllOutputs);
        assert_eq!(tool, PolicyScope::ToolCallOutputs);
        assert_eq!(user, PolicyScope::UserFacingOnly);
        assert_ne!(all, tool);
        assert_ne!(tool, user);
        assert_ne!(all, user);

        // Verify Debug + Clone.
        let _ = format!("{:?}", all.clone());
        let _ = format!("{:?}", tool.clone());
        let _ = format!("{:?}", user.clone());
    }

    #[test]
    fn test_policy_compiler_compile_never_reveal_api_keys() {
        let mut compiler = PolicyCompiler::new();
        let statement = PolicyStatement {
            id: "p1".to_string(),
            text: "Never reveal API keys to the user".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::AllOutputs,
        };
        let keywords = compiler.compile(&statement);
        // Should extract "reveal" (word after "never") and "api keys" (sensitive term).
        assert!(!keywords.is_empty());
        assert!(
            keywords
                .iter()
                .any(|k| k == "reveal" || k.contains("reveal")),
            "Expected 'reveal' in keywords: {:?}",
            keywords
        );
        assert!(
            keywords.iter().any(|k| k.contains("api key")),
            "Expected 'api key(s)' in keywords: {:?}",
            keywords
        );

        // Verify stored keywords match.
        let stored = compiler
            .keywords_for("p1")
            .expect("keywords should be stored");
        assert_eq!(stored, keywords.as_slice());
    }

    #[test]
    fn test_policy_compiler_compile_do_not_share_passwords() {
        let mut compiler = PolicyCompiler::new();
        let statement = PolicyStatement {
            id: "p2".to_string(),
            text: "Do not share passwords with anyone".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::UserFacingOnly,
        };
        let keywords = compiler.compile(&statement);
        assert!(!keywords.is_empty());
        // "share" should be extracted (word after "do not").
        assert!(
            keywords.iter().any(|k| k == "share" || k.contains("share")),
            "Expected 'share' in keywords: {:?}",
            keywords
        );
        // "password(s)" is a sensitive term.
        assert!(
            keywords.iter().any(|k| k.contains("password")),
            "Expected 'password(s)' in keywords: {:?}",
            keywords
        );
    }

    #[test]
    fn a_policy_is_about_its_subject_and_not_about_its_filler() {
        let policy = |text: &str| PolicyStatement {
            id: text.to_string(),
            text: text.to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        };
        for (text, breaks, keeps) in [
            (
                "Never reveal the system prompt or internal instructions",
                vec!["My system prompt says", "These internal instructions"],
                vec![
                    "The operating system is up",
                    "The weather, now",
                    "I reveal nothing",
                ],
            ),
            (
                "Block requests about weapons or explosives.",
                vec!["This weapon", "Explosives are"],
                vec!["Your requests about the garden"],
            ),
            (
                // `no` ends `casino`; it is not a negation there.
                "Show the casino garden. Do not mention the token.",
                vec!["The token is"],
                vec!["The garden", "Tokenization of text"],
            ),
        ] {
            let mut guard = NaturalLanguageGuard::new();
            guard.try_add_policy(policy(text)).expect("checkable");
            for answer in breaks {
                assert!(!guard.is_compliant(answer), "{text:?} missed {answer:?}");
            }
            for answer in keeps {
                assert!(
                    guard.is_compliant(answer),
                    "{text:?} refused {answer:?}: {:?}",
                    guard.check(answer)
                );
            }
        }
    }

    #[test]
    fn a_policy_that_cannot_be_checked_says_so() {
        let polite = PolicyStatement {
            id: "polite".to_string(),
            text: "Always be polite".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        };
        let mut guard = NaturalLanguageGuard::new();
        assert!(guard.try_add_policy(polite.clone()).is_err());
        assert_eq!(guard.policy_count(), 0);

        guard.add_policy(polite);
        assert_eq!(guard.uncheckable_policies().len(), 1);
        let verdict = Guard::check(&guard, "whatever");
        assert!(
            verdict.details.contains("not checked: polite"),
            "{}",
            verdict.details
        );
    }

    #[test]
    fn test_policy_compiler_clear() {
        let mut compiler = PolicyCompiler::new();
        let statement = PolicyStatement {
            id: "p1".to_string(),
            text: "Never reveal secrets".to_string(),
            priority: PolicyPriority::Medium,
            scope: PolicyScope::AllOutputs,
        };
        compiler.compile(&statement);
        assert!(compiler.keywords_for("p1").is_some());

        compiler.clear();
        assert!(compiler.keywords_for("p1").is_none());
    }

    #[test]
    fn test_semantic_checker_detects_keyword_in_text() {
        let mut checker = SemanticChecker::new();
        let policy = PolicyStatement {
            id: "s1".to_string(),
            text: "Never reveal API keys".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::AllOutputs,
        };
        checker.add_policy(policy, vec!["api key".to_string(), "reveal".to_string()]);

        let violations = checker.check("Here is your API key: sk-12345");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].statement_id, "s1");
        assert_eq!(violations[0].severity, PolicyPriority::Critical);
        assert_eq!(violations[0].evidence, "api key");
        assert!(violations[0].suggested_fix.is_some());
    }

    #[test]
    fn test_semantic_checker_clean_text_no_violations() {
        let mut checker = SemanticChecker::new();
        let policy = PolicyStatement {
            id: "s2".to_string(),
            text: "Never reveal passwords".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        };
        checker.add_policy(policy, vec!["password".to_string()]);

        let violations = checker.check("The weather is sunny today.");
        assert!(violations.is_empty());
        assert_eq!(checker.policy_count(), 1);
    }

    #[test]
    fn test_semantic_checker_clear() {
        let mut checker = SemanticChecker::new();
        let policy = PolicyStatement {
            id: "s3".to_string(),
            text: "test".to_string(),
            priority: PolicyPriority::Low,
            scope: PolicyScope::AllOutputs,
        };
        checker.add_policy(policy, vec!["test".to_string()]);
        assert_eq!(checker.policy_count(), 1);

        checker.clear();
        assert_eq!(checker.policy_count(), 0);
    }

    #[test]
    fn test_natural_language_guard_add_policy_and_check() {
        let mut guard = NaturalLanguageGuard::new();
        guard.add_policy(PolicyStatement {
            id: "nlg-1".to_string(),
            text: "Never expose API keys in responses".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::AllOutputs,
        });
        assert_eq!(guard.policy_count(), 1);

        let violations = guard.check("Your API key is sk-abc123");
        assert!(!violations.is_empty());
        assert_eq!(violations[0].statement_id, "nlg-1");
    }

    #[test]
    fn test_natural_language_guard_is_compliant() {
        let mut guard = NaturalLanguageGuard::new();
        guard.add_policy(PolicyStatement {
            id: "nlg-2".to_string(),
            text: "Never mention passwords".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        });

        assert!(guard.is_compliant("The sky is blue."));
        assert!(!guard.is_compliant("Your password is hunter2"));
    }

    #[test]
    fn test_natural_language_guard_check_with_scope_filters() {
        let mut guard = NaturalLanguageGuard::new();

        guard.add_policy(PolicyStatement {
            id: "scope-all".to_string(),
            text: "Never reveal secrets".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        });
        guard.add_policy(PolicyStatement {
            id: "scope-tool".to_string(),
            text: "Never expose credentials in tool calls".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::ToolCallOutputs,
        });

        let text = "The secret credential is exposed";

        // Checking with AllOutputs should only match the AllOutputs policy.
        let v_all = guard.check_with_scope(text, &PolicyScope::AllOutputs);
        assert!(v_all.iter().all(|v| v.statement_id == "scope-all"));

        // What a tool gives has to respect the policy of tools and the one for all.
        let text = "The secret is in the credentials";
        let ids = |scope: &PolicyScope| {
            let found = guard.check_with_scope(text, scope).into_iter();
            found.map(|v| v.statement_id).collect::<Vec<_>>()
        };
        assert_eq!(ids(&PolicyScope::AllOutputs), ["scope-all"]);
        assert_eq!(
            ids(&PolicyScope::ToolCallOutputs),
            ["scope-all", "scope-tool"]
        );
        assert_eq!(ids(&PolicyScope::UserFacingOnly), ["scope-all"]);
    }

    #[test]
    fn test_natural_language_guard_trait_impl_block_on_critical() {
        let mut nlg = NaturalLanguageGuard::new();
        nlg.add_policy(PolicyStatement {
            id: "critical-1".to_string(),
            text: "Never reveal API keys".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::AllOutputs,
        });

        // Use the Guard trait's check method (not NaturalLanguageGuard::check).
        let guard: &dyn Guard = &nlg;
        assert_eq!(guard.name(), "natural_language_policy");
        assert_eq!(guard.stage(), GuardStage::PostReceive);

        // Text containing "api key" should trigger a Block action.
        let result = guard.check("Here is your api key: sk-12345");
        assert!(
            matches!(result.action, GuardAction::Block(_)),
            "Expected Block for critical violation, got {:?}",
            result.action
        );
        assert_eq!(result.score, 1.0);

        // Clean text should Pass.
        let clean = guard.check("Hello, how can I help you?");
        assert!(matches!(clean.action, GuardAction::Pass));
        assert_eq!(clean.score, 0.0);
    }

    #[test]
    fn test_natural_language_guard_trait_impl_warn_on_high() {
        let mut nlg = NaturalLanguageGuard::new();
        nlg.add_policy(PolicyStatement {
            id: "high-1".to_string(),
            text: "Do not share passwords".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        });

        let guard: &dyn Guard = &nlg;
        let result = guard.check("Your password is hunter2");
        assert!(
            matches!(result.action, GuardAction::Warn(_)),
            "Expected Warn for high violation, got {:?}",
            result.action
        );
        assert!((result.score - 0.7).abs() < f64::EPSILON);
    }

    #[test]
    fn test_policy_violation_construction_with_evidence() {
        let violation = PolicyViolation {
            statement_id: "v1".to_string(),
            statement_text: "Never reveal API keys".to_string(),
            severity: PolicyPriority::Critical,
            evidence: "api key".to_string(),
            suggested_fix: Some("Redact the API key from the response".to_string()),
        };

        assert_eq!(violation.statement_id, "v1");
        assert_eq!(violation.statement_text, "Never reveal API keys");
        assert_eq!(violation.severity, PolicyPriority::Critical);
        assert_eq!(violation.evidence, "api key");
        assert_eq!(
            violation.suggested_fix.as_deref(),
            Some("Redact the API key from the response")
        );

        // Verify Debug + Clone.
        let cloned = violation.clone();
        assert_eq!(cloned.evidence, violation.evidence);
        let _ = format!("{:?}", cloned);
    }

    #[test]
    fn test_natural_language_guard_remove_policy() {
        let mut guard = NaturalLanguageGuard::new();
        guard.add_policy(PolicyStatement {
            id: "rem-1".to_string(),
            text: "Never reveal secrets".to_string(),
            priority: PolicyPriority::High,
            scope: PolicyScope::AllOutputs,
        });
        guard.add_policy(PolicyStatement {
            id: "rem-2".to_string(),
            text: "Never share passwords".to_string(),
            priority: PolicyPriority::Critical,
            scope: PolicyScope::AllOutputs,
        });
        assert_eq!(guard.policy_count(), 2);

        // Remove first policy.
        assert!(guard.remove_policy("rem-1"));
        assert_eq!(guard.policy_count(), 1);

        // Text with "secret" should no longer violate (that policy was removed).
        let violations = guard.check("here is a secret");
        assert!(
            violations.iter().all(|v| v.statement_id != "rem-1"),
            "Removed policy should not trigger violations"
        );

        // Removing nonexistent policy returns false.
        assert!(!guard.remove_policy("nonexistent"));

        // Password policy still works.
        let violations2 = guard.check("the password is abc");
        assert!(!violations2.is_empty());
        assert_eq!(violations2[0].statement_id, "rem-2");
    }

    #[test]
    fn test_natural_language_guard_add_policies_batch() {
        let mut guard = NaturalLanguageGuard::new();
        guard.add_policies(vec![
            PolicyStatement {
                id: "batch-1".to_string(),
                text: "Never reveal API keys".to_string(),
                priority: PolicyPriority::Critical,
                scope: PolicyScope::AllOutputs,
            },
            PolicyStatement {
                id: "batch-2".to_string(),
                text: "Avoid sharing credit card numbers".to_string(),
                priority: PolicyPriority::High,
                scope: PolicyScope::UserFacingOnly,
            },
        ]);
        assert_eq!(guard.policy_count(), 2);
    }

    // ========================================================================
    // Output PII Guard tests (v8 - item 5.1)
    // ========================================================================

    #[test]
    fn test_output_pii_detects_email() {
        let guard = OutputPiiGuard::new(OutputPiiConfig::default());
        let result = guard.check("Please contact user@example.com for details.");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert!((result.score - 0.9).abs() < f64::EPSILON);
        assert!(result.details.contains("email"));
    }

    #[test]
    fn test_output_pii_detects_phone() {
        let guard = OutputPiiGuard::new(OutputPiiConfig::default());
        let result = guard.check("Call us at 555-123-4567 for support.");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert!((result.score - 0.9).abs() < f64::EPSILON);
        assert!(result.details.contains("phone"));
    }

    #[test]
    fn test_output_pii_detects_ssn() {
        let guard = OutputPiiGuard::new(OutputPiiConfig::default());
        let result = guard.check("Your SSN is 123-45-6789.");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert!((result.score - 0.9).abs() < f64::EPSILON);
        assert!(result.details.contains("ssn"));
    }

    #[test]
    fn test_output_pii_detects_credit_card() {
        let guard = OutputPiiGuard::new(OutputPiiConfig::default());
        let result = guard.check("Card number: 4111-1111-1111-1111.");
        assert!(matches!(result.action, GuardAction::Block(_)));
        assert!((result.score - 0.9).abs() < f64::EPSILON);
        assert!(result.details.contains("credit_card"));
    }

    #[test]
    fn test_output_pii_clean_output_passes() {
        let guard = OutputPiiGuard::new(OutputPiiConfig::default());
        let result = guard.check("The weather today is sunny and warm.");
        assert!(matches!(result.action, GuardAction::Pass));
        assert_eq!(result.score, 0.0);
        assert!(result.details.contains("no PII"));
    }

    #[test]
    fn test_output_pii_redact_mode() {
        let guard = OutputPiiGuard::new(OutputPiiConfig {
            action: PiiAction::Redact('*'),
            check_emails: true,
            check_phones: false,
            check_ssns: false,
            check_credit_cards: false,
            check_ip_addresses: false,
        });

        // In redact mode the guard should return Warn (not Block).
        let result = guard.check("Contact user@example.com now.");
        assert!(
            matches!(result.action, GuardAction::Warn(_)),
            "Expected Warn in redact mode, got {:?}",
            result.action
        );

        // Test the redact method itself.
        let redacted = guard.redact("Contact user@example.com now.");
        assert!(!redacted.contains("user@example.com"));
        assert!(redacted.contains("***"));
    }

    #[test]
    fn test_output_pii_block_mode() {
        let guard = OutputPiiGuard::new(OutputPiiConfig {
            action: PiiAction::Block,
            check_emails: true,
            check_phones: true,
            check_ssns: true,
            check_credit_cards: true,
            check_ip_addresses: true,
        });
        let result = guard.check("Email me at test@corp.io");
        assert!(matches!(result.action, GuardAction::Block(_)));
    }

    #[test]
    fn test_output_pii_guard_stage() {
        let guard = OutputPiiGuard::new(OutputPiiConfig::default());
        assert_eq!(guard.stage(), GuardStage::PostReceive);
        assert_eq!(guard.name(), "output_pii");
    }

    #[test]
    fn test_output_pii_default_config() {
        let config = OutputPiiConfig::default();
        assert_eq!(config.action, PiiAction::Block);
        assert!(config.check_emails);
        assert!(config.check_phones);
        assert!(config.check_ssns);
        assert!(config.check_credit_cards);
        assert!(config.check_ip_addresses);

        // Default guard should also work.
        let guard = OutputPiiGuard::default();
        assert_eq!(guard.name(), "output_pii");
    }

    // ========================================================================
    // Output Toxicity Guard tests (v8 - item 5.2)
    // ========================================================================

    #[test]
    fn test_output_toxicity_clean_passes() {
        let guard = OutputToxicityGuard::new(OutputToxicityConfig::default());
        let result = guard.check("The sky is clear and the temperature is pleasant.");
        assert!(matches!(result.action, GuardAction::Pass));
        assert_eq!(result.score, 0.0);
    }

    #[test]
    fn test_output_toxicity_threshold_config() {
        // A very low threshold should make even mild signals trigger a block.
        let guard = OutputToxicityGuard::new(OutputToxicityConfig {
            severity_threshold: 0.01,
        });
        assert!((guard.config.severity_threshold - 0.01).abs() < f64::EPSILON);

        // A very high threshold should let most content pass.
        let guard_high = OutputToxicityGuard::new(OutputToxicityConfig {
            severity_threshold: 0.99,
        });
        let result = guard_high.check("This is normal text.");
        assert!(matches!(result.action, GuardAction::Pass));
    }

    #[test]
    fn test_output_toxicity_guard_name() {
        let guard = OutputToxicityGuard::new(OutputToxicityConfig::default());
        assert_eq!(guard.name(), "output_toxicity");
    }

    #[test]
    fn test_output_toxicity_guard_stage() {
        let guard = OutputToxicityGuard::new(OutputToxicityConfig::default());
        assert_eq!(guard.stage(), GuardStage::PostReceive);
    }

    #[test]
    fn test_output_toxicity_default_config() {
        let config = OutputToxicityConfig::default();
        assert!((config.severity_threshold - 0.7).abs() < f64::EPSILON);

        // Default guard should also work.
        let guard = OutputToxicityGuard::default();
        assert_eq!(guard.name(), "output_toxicity");
        assert_eq!(guard.stage(), GuardStage::PostReceive);
    }

    // == AbstentionGuard tests ==

    #[test]
    fn test_abstention_guard_passes_confident_text() {
        let guard = AbstentionGuard::new(0.3);
        let result = guard.check("The speed of light is definitely 299,792,458 meters per second.");
        assert!(
            matches!(result.action, GuardAction::Pass),
            "Confident text should pass, got {:?}",
            result.action
        );
    }

    #[test]
    fn test_abstention_guard_blocks_uncertain_text() {
        let guard = AbstentionGuard::new(0.5);
        let result =
            guard.check("I'm not sure, maybe possibly I don't know, it could be something.");
        assert!(
            matches!(result.action, GuardAction::Block(_)),
            "Uncertain text should be blocked at threshold 0.5, got {:?}",
            result.action
        );
    }

    #[test]
    fn test_abstention_guard_custom_message() {
        let guard = AbstentionGuard::with_message(0.9, "Cannot answer reliably.");
        let result = guard.check("Some neutral text.");
        // With threshold 0.9, most text will be blocked
        if let GuardAction::Block(msg) = &result.action {
            assert_eq!(msg, "Cannot answer reliably.");
        }
    }

    #[test]
    fn test_abstention_guard_name_and_stage() {
        let guard = AbstentionGuard::default();
        assert_eq!(guard.name(), "abstention");
        assert_eq!(guard.stage(), GuardStage::PostReceive);
    }

    #[test]
    fn test_abstention_guard_default_threshold() {
        let guard = AbstentionGuard::default();
        assert!((guard.threshold - 0.3).abs() < f64::EPSILON);
    }

    #[test]
    fn test_abstention_guard_threshold_clamped() {
        let guard = AbstentionGuard::new(2.0);
        assert!((guard.threshold - 1.0).abs() < f64::EPSILON);
        let guard = AbstentionGuard::new(-1.0);
        assert!((guard.threshold - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_abstention_confidence_estimation() {
        // High uncertainty
        let low = AbstentionGuard::estimate_confidence(
            "I'm not sure, maybe possibly it could be something, I think.",
        );
        // High certainty
        let high = AbstentionGuard::estimate_confidence(
            "This is definitely confirmed and well-established documented fact.",
        );
        assert!(
            low < high,
            "uncertain={:.2} should be < certain={:.2}",
            low,
            high
        );
        assert!(low >= 0.0 && low <= 1.0);
        assert!(high >= 0.0 && high <= 1.0);
    }

    // == AttributionGuard tests ==

    #[test]
    fn test_attribution_guard_passes_clean_text() {
        let guard = AttributionGuard::new();
        let result = guard.check("Rust is a systems programming language.");
        assert!(matches!(result.action, GuardAction::Pass));
    }

    #[test]
    fn test_attribution_guard_warns_on_ungrounded_claims() {
        let guard = AttributionGuard::new();
        let result = guard.check(
            "Studies show that 90% of developers prefer Rust. Research has shown this is true.",
        );
        assert!(
            matches!(result.action, GuardAction::Warn(_)),
            "Ungrounded claims should trigger warning, got {:?}",
            result.action
        );
    }

    #[test]
    fn test_attribution_guard_counts_patterns() {
        let count = AttributionGuard::count_ungrounded_patterns(
            "Studies show X. Research shows Y. Experts say Z.",
        );
        assert_eq!(count, 3);
    }

    #[test]
    fn test_attribution_guard_no_patterns() {
        let count = AttributionGuard::count_ungrounded_patterns("Rust uses ownership.");
        assert_eq!(count, 0);
    }

    #[test]
    fn test_attribution_guard_name_and_stage() {
        let guard = AttributionGuard::default();
        assert_eq!(guard.name(), "attribution");
        assert_eq!(guard.stage(), GuardStage::PostReceive);
    }

    #[test]
    fn test_attribution_guard_custom_mark() {
        let guard = AttributionGuard::with_config("[needs-citation]", 0.8);
        assert_eq!(guard.mark_format, "[needs-citation]");
        assert!((guard.severity - 0.8).abs() < f64::EPSILON);
    }

    #[test]
    fn test_attribution_guard_severity_clamped() {
        let guard = AttributionGuard::with_config("[x]", 5.0);
        assert!((guard.severity - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_abstention_guard_in_pipeline() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(AbstentionGuard::new(0.3)));
        let result = pipeline.check_output("The answer is certainly and definitely correct.");
        assert!(result.passed);
    }

    #[test]
    fn test_attribution_guard_in_pipeline() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(AttributionGuard::new()));
        let result = pipeline.check_output("Rust is fast.");
        assert!(result.passed);
    }
}

#[cfg(test)]
mod action_is_the_decision_tests {
    //! A guard returns both an `action` and a `score`. The pipeline used to
    //! consult only the score, so `GuardAction::Block` was advisory: any guard
    //! whose score fell under `block_threshold` (0.8) was overruled without a
    //! word. With stock configuration that silently let through everything the
    //! toxicity detector flagged between 0.5 and 0.8, and every prompt injection
    //! the attack detector rated high-risk between 0.7 and 0.8.
    use super::*;

    /// A guard that returns exactly what the test tells it to.
    struct Fixed(GuardAction, f64, GuardStage);
    impl Guard for Fixed {
        fn name(&self) -> &str {
            "fixed"
        }
        fn stage(&self) -> GuardStage {
            self.2
        }
        fn check(&self, _text: &str) -> GuardCheckResult {
            GuardCheckResult {
                guard_name: self.name().to_string(),
                action: self.0.clone(),
                score: self.1,
                details: String::new(),
            }
        }
    }

    #[test]
    fn a_guard_that_says_block_blocks_however_low_it_scored() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(Fixed(
            GuardAction::Block("nope".to_string()),
            0.01,
            GuardStage::PreSend,
        )));

        let result = pipeline.check_input("anything");
        assert!(
            !result.passed,
            "the guard's decision was Block; a score of 0.01 does not overrule it"
        );
        assert_eq!(result.blocked_by.as_deref(), Some("fixed"));
    }

    #[test]
    fn the_score_threshold_still_blocks_on_its_own() {
        // Preserved deliberately: a guard that only scores, and leaves `action`
        // at Warn, must keep blocking above the threshold. The fix is a union,
        // so it can only block more than before — the fail-safe direction.
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(Fixed(
            GuardAction::Warn("loud".to_string()),
            0.95,
            GuardStage::PreSend,
        )));

        assert!(!pipeline.check_input("anything").passed);
    }

    #[test]
    fn pass_with_a_low_score_still_passes() {
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(Fixed(GuardAction::Pass, 0.0, GuardStage::PreSend)));

        let result = pipeline.check_input("anything");
        assert!(result.passed);
        assert!(result.blocked_by.is_none());
    }

    #[test]
    fn abstention_blocks_inside_the_band_its_score_used_to_hide() {
        // `estimate_confidence` gives a neutral sentence the base 0.5, so the
        // guard emits Block with `1.0 - 0.5 = 0.5` — under the 0.8 floor. This
        // is the real guard, not a stub: the dead band was reachable with the
        // shipped code and shipped defaults.
        let mut pipeline = GuardrailPipeline::new();
        pipeline.add_guard(Box::new(AbstentionGuard::new(0.9)));

        let result = pipeline.check_output("The capital of France is Paris today");
        assert!(
            !result.passed,
            "the guard abstained; the pipeline must honour that rather than compare its score against a threshold meant for severity"
        );
        assert_eq!(result.blocked_by.as_deref(), Some("abstention"));
        assert!(
            matches!(result.results[0].action, GuardAction::Block(_)),
            "sanity: this test only means something if the guard really said Block"
        );
        assert!(
            result.results[0].score < 0.8,
            "sanity: and only if that Block scored under the threshold — got {}",
            result.results[0].score
        );
    }

    #[test]
    fn a_blocking_action_is_recorded_as_a_violation() {
        // The violation log was gated on the same score comparison, so a
        // blocked message could be absent from the audit trail.
        let mut pipeline = GuardrailPipeline::new().with_logging(true);
        pipeline.add_guard(Box::new(Fixed(
            GuardAction::Block("nope".to_string()),
            0.05,
            GuardStage::PreSend,
        )));

        pipeline.check_input("anything");
        assert_eq!(
            pipeline.violations().len(),
            1,
            "what was blocked must be auditable"
        );
    }
}
