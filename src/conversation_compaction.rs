//! Conversation compaction
//!
//! Intelligent compaction of long conversations to preserve context.

use std::collections::HashMap;

/// Compaction configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CompactionConfig {
    /// Maximum messages before compaction
    pub max_messages: usize,
    /// Target messages after compaction
    pub target_messages: usize,
    /// Preserve recent messages count
    pub preserve_recent: usize,
    /// Preserve first messages count
    pub preserve_first: usize,
    /// Minimum importance score to preserve
    pub min_importance: f64,
    /// Use LLM to generate abstractive summary of removed messages.
    /// When false (default), uses heuristic summary (message counts + topics).
    pub llm_enhanced: bool,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            max_messages: 50,
            target_messages: 20,
            preserve_recent: 10,
            preserve_first: 2,
            min_importance: 0.8,
            llm_enhanced: false,
        }
    }
}

/// Message for compaction
#[derive(Debug, Clone)]
pub struct CompactableMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    pub timestamp: u64,
    pub importance: f64,
    pub topics: Vec<String>,
    pub entities: Vec<String>,
    #[cfg(feature = "vision")]
    pub images: Vec<crate::vision::ImageRef>,
}

impl CompactableMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            role: role.to_string(),
            content: content.to_string(),
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            importance: 0.5,
            topics: Vec::new(),
            entities: Vec::new(),
            #[cfg(feature = "vision")]
            images: Vec::new(),
        }
    }

    pub fn with_importance(mut self, importance: f64) -> Self {
        self.importance = importance;
        self
    }

    pub fn with_topics(mut self, topics: Vec<String>) -> Self {
        self.topics = topics;
        self
    }
}

/// Compaction result
#[derive(Debug, Clone)]
pub struct CompactionResult {
    /// Compacted messages
    pub messages: Vec<CompactableMessage>,
    /// Summary of removed messages
    pub summary: Option<String>,
    /// Number of messages removed
    pub removed_count: usize,
    /// Topics preserved
    pub preserved_topics: Vec<String>,
    /// Entities preserved
    pub preserved_entities: Vec<String>,
}

/// Conversation compactor
pub struct ConversationCompactor {
    config: CompactionConfig,
}

impl ConversationCompactor {
    pub fn new(config: CompactionConfig) -> Self {
        Self { config }
    }

    /// Check if compaction is needed
    pub fn needs_compaction(&self, message_count: usize) -> bool {
        message_count > self.config.max_messages
    }

    /// Compact a conversation
    pub fn compact(&self, messages: Vec<CompactableMessage>) -> CompactionResult {
        self.split(messages).0
    }

    /// What stays, and the messages that go, in the order they were said.
    fn split(
        &self,
        messages: Vec<CompactableMessage>,
    ) -> (CompactionResult, Vec<CompactableMessage>) {
        if messages.len() <= self.config.target_messages {
            let untouched = CompactionResult {
                messages,
                summary: None,
                removed_count: 0,
                preserved_topics: Vec::new(),
                preserved_entities: Vec::new(),
            };
            return (untouched, Vec::new());
        }
        let order: HashMap<String, usize> = messages
            .iter()
            .enumerate()
            .map(|(i, m)| (m.id.clone(), i))
            .collect();

        let mut preserved = Vec::new();
        let mut removed = Vec::new();
        let len = messages.len();

        // Collect all topics and entities first
        let mut all_topics: HashMap<String, usize> = HashMap::new();
        let mut all_entities: HashMap<String, usize> = HashMap::new();

        for msg in &messages {
            for topic in &msg.topics {
                *all_topics.entry(topic.clone()).or_insert(0) += 1;
            }
            for entity in &msg.entities {
                *all_entities.entry(entity.clone()).or_insert(0) += 1;
            }
        }

        for (i, msg) in messages.into_iter().enumerate() {
            let should_preserve =
                // Preserve first N messages
                i < self.config.preserve_first ||
                // Preserve last N messages
                i >= len.saturating_sub(self.config.preserve_recent) ||
                // Preserve high importance messages
                msg.importance >= self.config.min_importance ||
                // Preserve messages with unique important topics
                self.has_unique_important_topic(&msg, &all_topics);

            if should_preserve {
                preserved.push(msg);
            } else {
                removed.push(msg);
            }
        }

        // If still too many, remove lowest importance from middle
        while preserved.len() > self.config.target_messages {
            let mid_start = self.config.preserve_first;
            let mid_end = preserved.len().saturating_sub(self.config.preserve_recent);

            if mid_start >= mid_end {
                break;
            }

            // Find lowest importance in middle section
            let min_idx = preserved[mid_start..mid_end]
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.importance
                        .partial_cmp(&b.importance)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i + mid_start);

            if let Some(idx) = min_idx {
                removed.push(preserved.remove(idx));
            } else {
                break;
            }
        }

        // Those of the second pass come after the rest, whenever they were said.
        removed.sort_by_key(|m| order.get(&m.id).copied());

        // Generate summary of removed messages
        let summary = self.generate_summary(&removed);

        // Collect preserved topics and entities
        let preserved_topics: Vec<String> = all_topics
            .into_iter()
            .filter(|(_, count)| *count > 1)
            .map(|(topic, _)| topic)
            .collect();

        let preserved_entities: Vec<String> = all_entities
            .into_iter()
            .filter(|(_, count)| *count > 1)
            .map(|(entity, _)| entity)
            .collect();

        let result = CompactionResult {
            messages: preserved,
            summary: Some(summary),
            removed_count: removed.len(),
            preserved_topics,
            preserved_entities,
        };
        (result, removed)
    }

    fn has_unique_important_topic(
        &self,
        msg: &CompactableMessage,
        all_topics: &HashMap<String, usize>,
    ) -> bool {
        // Check if message contains a topic that only appears once or twice
        for topic in &msg.topics {
            if let Some(&count) = all_topics.get(topic) {
                if count <= 2 {
                    return true;
                }
            }
        }
        false
    }

    fn generate_summary(&self, removed: &[CompactableMessage]) -> String {
        if removed.is_empty() {
            return String::new();
        }

        let mut summary_parts = Vec::new();

        // Group by role
        let user_count = removed.iter().filter(|m| m.role == "user").count();
        let assistant_count = removed.iter().filter(|m| m.role == "assistant").count();

        if user_count > 0 {
            summary_parts.push(format!("{} user messages", user_count));
        }
        if assistant_count > 0 {
            summary_parts.push(format!("{} assistant responses", assistant_count));
        }

        // Collect unique topics
        let topics: Vec<_> = removed
            .iter()
            .flat_map(|m| m.topics.iter())
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .take(5)
            .collect();

        if !topics.is_empty() {
            summary_parts.push(format!(
                "discussing: {}",
                topics.into_iter().cloned().collect::<Vec<_>>().join(", ")
            ));
        }

        format!("[Earlier conversation: {}]", summary_parts.join(", "))
    }

    /// Create a summary message from compaction
    pub fn create_summary_message(&self, result: &CompactionResult) -> Option<CompactableMessage> {
        result
            .summary
            .as_ref()
            .map(|summary| CompactableMessage::new("system", summary).with_importance(0.7))
    }
}

impl Default for ConversationCompactor {
    fn default() -> Self {
        Self::new(CompactionConfig::default())
    }
}

/// Builder for compaction config
#[non_exhaustive]
pub struct CompactionConfigBuilder {
    config: CompactionConfig,
}

impl CompactionConfigBuilder {
    pub fn new() -> Self {
        Self {
            config: CompactionConfig::default(),
        }
    }

    pub fn max_messages(mut self, count: usize) -> Self {
        self.config.max_messages = count;
        self
    }

    pub fn target_messages(mut self, count: usize) -> Self {
        self.config.target_messages = count;
        self
    }

    pub fn preserve_recent(mut self, count: usize) -> Self {
        self.config.preserve_recent = count;
        self
    }

    pub fn preserve_first(mut self, count: usize) -> Self {
        self.config.preserve_first = count;
        self
    }

    pub fn min_importance(mut self, importance: f64) -> Self {
        self.config.min_importance = importance;
        self
    }

    pub fn build(self) -> ConversationCompactor {
        ConversationCompactor::new(self.config)
    }
}

impl Default for CompactionConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// LLM Enhancement: Abstractive Summarization (V68)
// ============================================================================

impl ConversationCompactor {
    /// Build a prompt for LLM-based abstractive summarization of removed messages.
    ///
    /// Returns None if LLM enhancement is disabled. With more than 20 messages it
    /// says how many it leaves out; `compact_with_llm` never gives it more.
    pub fn build_summary_prompt(&self, removed: &[CompactableMessage]) -> Option<String> {
        if !self.config.llm_enhanced || removed.is_empty() {
            return None;
        }

        let mut prompt = String::from(
            "Summarize the following conversation messages into a concise paragraph. \
             Preserve key facts, decisions, and context. Output JSON: {\"summary\": \"...\"}.\n\n\
             Examples:\n\
             Input: 1. [user] What time is the meeting? 2. [assistant] The meeting is at 3pm in room 204.\n\
             Output: {\"summary\": \"User asked about meeting time; it is scheduled for 3pm in room 204.\"}\n\n\
             Input: 1. [user] I want to switch to the Pro plan. 2. [assistant] Done, your plan is now Pro. 3. [user] Thanks!\n\
             Output: {\"summary\": \"User upgraded to the Pro plan and confirmed the change.\"}\n\n\
             Now summarize this:\n",
        );

        for (i, msg) in removed.iter().enumerate().take(SUMMARY_BATCH) {
            prompt.push_str(&format!(
                "{}. [{}] {}\n",
                i + 1,
                msg.role,
                crate::llm_enhance::prompt_wrap(&msg.content)
            ));
        }

        if removed.len() > SUMMARY_BATCH {
            prompt.push_str(&format!(
                "... and {} more messages.\n",
                removed.len() - SUMMARY_BATCH
            ));
        }

        Some(prompt)
    }

    /// Parse LLM response for summary extraction.
    pub fn parse_summary_response(response: &str) -> Option<String> {
        if let Some(json_str) = crate::llm_enhance::extract_json(response) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
                return val
                    .get("summary")
                    .and_then(|s| s.as_str())
                    .map(String::from);
            }
        }
        // Fallback: use raw response if it looks like a summary
        let trimmed = response.trim();
        if !trimmed.is_empty() && trimmed.len() < 2000 {
            Some(trimmed.to_string())
        } else {
            None
        }
    }

    /// Compact with optional LLM-enhanced summarization.
    ///
    /// If `llm` is Some and config.llm_enhanced is true, the model summarizes the
    /// removed messages: it sees all of them, twenty per call, and each call after
    /// the first also gets the summary so far. If any call fails, the summary is
    /// the heuristic one, and not one of half the messages.
    pub fn compact_with_llm(
        &self,
        messages: Vec<CompactableMessage>,
        llm: Option<&dyn crate::llm_enhance::LlmEnhancer>,
    ) -> CompactionResult {
        let (mut result, removed) = self.split(messages);
        if let Some(llm) = llm.filter(|llm| self.config.llm_enhanced && llm.is_available()) {
            match self.summarize_with(llm, &removed) {
                Ok(Some(summary)) => result.summary = Some(summary),
                Ok(None) => {}
                Err(e) => log::warn!("the model did not summarize the removed messages: {e}"),
            }
        }
        result
    }

    fn summarize_with(
        &self,
        llm: &dyn crate::llm_enhance::LlmEnhancer,
        removed: &[CompactableMessage],
    ) -> Result<Option<String>, String> {
        let mut summary: Option<String> = None;
        for batch in removed.chunks(SUMMARY_BATCH) {
            let Some(mut prompt) = self.build_summary_prompt(batch) else {
                return Ok(None);
            };
            if let Some(so_far) = &summary {
                prompt.push_str(&format!(
                    "\nThey come after this, which goes in the same summary: {}\n",
                    crate::llm_enhance::prompt_wrap(so_far)
                ));
            }
            let answer = llm.generate(&prompt, 300)?;
            let read = Self::parse_summary_response(&answer).filter(|s| !s.trim().is_empty());
            summary = Some(read.ok_or("its answer has no summary")?);
        }
        Ok(summary)
    }
}

/// How many removed messages a model is shown in one call.
const SUMMARY_BATCH: usize = 20;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_compaction_needed() {
        let compactor = ConversationCompactor::default();
        let messages: Vec<_> = (0..10)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();

        let result = compactor.compact(messages);
        assert_eq!(result.removed_count, 0);
    }

    #[test]
    fn test_compaction() {
        let config = CompactionConfig {
            max_messages: 10,
            target_messages: 5,
            preserve_recent: 2,
            preserve_first: 1,
            min_importance: 0.9,
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config);

        let messages: Vec<_> = (0..20)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();

        let result = compactor.compact(messages);
        assert!(result.messages.len() <= 5);
        assert!(result.removed_count > 0);
    }

    #[test]
    fn test_preserve_important() {
        let config = CompactionConfig {
            max_messages: 5,
            target_messages: 3,
            preserve_recent: 1,
            preserve_first: 1,
            min_importance: 0.8,
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config);

        let mut messages: Vec<_> = (0..10)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();

        // Mark one as important
        messages[5] = messages[5].clone().with_importance(0.9);

        let result = compactor.compact(messages);

        // Important message should be preserved
        assert!(result.messages.iter().any(|m| m.importance >= 0.8));
    }

    #[test]
    fn test_needs_compaction_threshold() {
        let config = CompactionConfig {
            max_messages: 30,
            target_messages: 15,
            preserve_recent: 5,
            preserve_first: 2,
            min_importance: 0.8,
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config);

        // Exactly at threshold: should NOT need compaction (> not >=)
        assert!(!compactor.needs_compaction(30));
        // Below threshold
        assert!(!compactor.needs_compaction(10));
        // Above threshold
        assert!(compactor.needs_compaction(31));
        assert!(compactor.needs_compaction(100));
    }

    #[test]
    fn test_preserve_first_and_last() {
        let config = CompactionConfig {
            max_messages: 5,
            target_messages: 5,
            preserve_recent: 2,
            preserve_first: 2,
            min_importance: 1.0, // very high so only position-based preservation kicks in
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config);

        let messages: Vec<_> = (0..15)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();

        let first_content = messages[0].content.clone();
        let second_content = messages[1].content.clone();
        let second_to_last_content = messages[13].content.clone();
        let last_content = messages[14].content.clone();

        let result = compactor.compact(messages);

        // First two messages must be preserved (preserve_first = 2)
        assert!(
            result.messages.iter().any(|m| m.content == first_content),
            "First message should be preserved"
        );
        assert!(
            result.messages.iter().any(|m| m.content == second_content),
            "Second message should be preserved"
        );
        // Last two messages must be preserved (preserve_recent = 2)
        assert!(
            result
                .messages
                .iter()
                .any(|m| m.content == second_to_last_content),
            "Second-to-last message should be preserved"
        );
        assert!(
            result.messages.iter().any(|m| m.content == last_content),
            "Last message should be preserved"
        );
    }

    #[test]
    fn test_summary_message_format() {
        let config = CompactionConfig {
            max_messages: 5,
            target_messages: 4,
            preserve_recent: 1,
            preserve_first: 1,
            min_importance: 1.0,
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config);

        let mut messages = Vec::new();
        for i in 0..10 {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            messages.push(CompactableMessage::new(role, &format!("Message {}", i)));
        }

        let result = compactor.compact(messages);

        // There should be a summary since messages were removed
        assert!(result.removed_count > 0);
        let summary_msg = compactor
            .create_summary_message(&result)
            .expect("Should create a summary message");

        // Summary message should have role "system"
        assert_eq!(summary_msg.role, "system");
        // Summary should have the bracket-wrapped format
        assert!(
            summary_msg.content.starts_with("[Earlier conversation:"),
            "Summary should start with '[Earlier conversation:', got: {}",
            summary_msg.content
        );
        assert!(
            summary_msg.content.ends_with(']'),
            "Summary should end with ']'"
        );
        // Summary message importance should be 0.7
        assert!(
            (summary_msg.importance - 0.7).abs() < f64::EPSILON,
            "Summary message importance should be 0.7"
        );
    }

    #[test]
    fn test_compaction_reduces_count() {
        let config = CompactionConfig {
            max_messages: 5,
            target_messages: 8,
            preserve_recent: 2,
            preserve_first: 2,
            min_importance: 1.0,
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config.clone());

        let original_count = 25;
        let messages: Vec<_> = (0..original_count)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();

        let result = compactor.compact(messages);

        assert!(
            result.messages.len() < original_count,
            "Compacted count ({}) should be less than original ({})",
            result.messages.len(),
            original_count
        );
        assert!(
            result.messages.len() <= config.target_messages,
            "Compacted count ({}) should be <= target ({})",
            result.messages.len(),
            config.target_messages
        );
        assert_eq!(
            result.messages.len() + result.removed_count,
            original_count,
            "Preserved + removed should equal original count"
        );
    }

    #[test]
    fn test_empty_conversation() {
        let compactor = ConversationCompactor::default();
        let messages: Vec<CompactableMessage> = Vec::new();

        let result = compactor.compact(messages);

        assert!(result.messages.is_empty());
        assert_eq!(result.removed_count, 0);
        assert!(result.summary.is_none());
        assert!(result.preserved_topics.is_empty());
        assert!(result.preserved_entities.is_empty());
    }

    #[test]
    fn test_config_builder() {
        let compactor = CompactionConfigBuilder::new()
            .max_messages(100)
            .target_messages(40)
            .preserve_recent(15)
            .preserve_first(5)
            .min_importance(0.6)
            .build();

        // Verify the builder correctly sets config values by testing behavior
        // With max_messages=100, 99 messages should NOT need compaction
        assert!(!compactor.needs_compaction(99));
        assert!(!compactor.needs_compaction(100));
        assert!(compactor.needs_compaction(101));

        // Verify target_messages by compacting a large set
        let messages: Vec<_> = (0..60)
            .map(|i| CompactableMessage::new("user", &format!("Msg {}", i)))
            .collect();
        let result = compactor.compact(messages);
        assert!(
            result.messages.len() <= 40,
            "Compacted to {} messages, expected <= 40",
            result.messages.len()
        );
    }

    #[test]
    fn test_unique_topic_preserves_message() {
        let config = CompactionConfig {
            max_messages: 5,
            target_messages: 5,
            preserve_recent: 1,
            preserve_first: 1,
            min_importance: 1.0, // Very high so only topic/position-based preservation kicks in
            llm_enhanced: false,
        };
        let compactor = ConversationCompactor::new(config);

        let mut messages: Vec<_> = (0..15)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();

        // Give a middle message a unique topic (count <= 2 triggers preservation)
        messages[7] = messages[7]
            .clone()
            .with_topics(vec!["rare_topic".to_string()]);

        let result = compactor.compact(messages);

        // The message with the rare topic should be preserved even though it has low importance
        assert!(
            result
                .messages
                .iter()
                .any(|m| m.topics.contains(&"rare_topic".to_string())),
            "Message with unique topic should be preserved"
        );
    }

    // ── V68: LLM Enhancement tests ──────────────────────────────────

    #[test]
    fn test_compact_heuristic_without_llm() {
        let config = CompactionConfig {
            llm_enhanced: false,
            ..Default::default()
        };
        let compactor = ConversationCompactor::new(config);
        let messages: Vec<_> = (0..60)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();
        let result = compactor.compact_with_llm(messages, None);
        assert!(result.summary.is_some());
        assert!(result.removed_count > 0);
    }

    #[test]
    fn test_compact_with_mock_llm() {
        let config = CompactionConfig {
            llm_enhanced: true,
            ..Default::default()
        };
        let compactor = ConversationCompactor::new(config);
        let mock = crate::llm_enhance::MockLlm::new(
            "{\"summary\": \"LLM-generated summary of the conversation.\"}",
        );
        let messages: Vec<_> = (0..60)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();
        let result = compactor.compact_with_llm(messages, Some(&mock));
        assert!(result.summary.is_some());
        let summary = result.summary.unwrap();
        assert!(
            summary.contains("LLM-generated"),
            "Expected LLM summary, got: {}",
            summary
        );
    }

    /// Keeps what it is asked, and answers "summary 1", "summary 2"...
    struct Recording(std::sync::Mutex<Vec<String>>);

    impl crate::llm_enhance::LlmEnhancer for Recording {
        fn generate(&self, prompt: &str, _max_tokens: usize) -> Result<String, String> {
            let mut asked = self.0.lock().unwrap();
            asked.push(prompt.to_string());
            Ok(format!("{{\"summary\": \"summary {}\"}}", asked.len()))
        }
        fn model_name(&self) -> &str {
            "recording"
        }
    }

    #[test]
    fn the_model_sees_every_message_that_is_removed_and_in_order() {
        let config = CompactionConfig {
            llm_enhanced: true,
            ..Default::default()
        };
        let llm = Recording(std::sync::Mutex::new(Vec::new()));
        let messages: Vec<_> = (0..70)
            .map(|i| {
                let mut said = CompactableMessage::new("user", &format!("<fact {i}>"));
                // The important ones that do not fit go after the rest.
                said.importance = if i < 30 { 0.9 } else { 0.1 };
                said
            })
            .collect();
        let result = ConversationCompactor::new(config).compact_with_llm(messages, Some(&llm));
        let kept: Vec<&str> = result.messages.iter().map(|m| m.content.as_str()).collect();
        let asked = llm.0.lock().unwrap().join("\n");
        let mut last = 0;
        for i in 0..70 {
            let fact = format!("<fact {i}>");
            match asked.find(&fact) {
                Some(at) => {
                    assert!(
                        !kept.contains(&fact.as_str()),
                        "{fact} stays: nothing to sum up"
                    );
                    assert!(at > last, "{fact} is out of order");
                    last = at;
                }
                None => assert!(kept.contains(&fact.as_str()), "{fact} is lost"),
            }
        }
        assert_eq!(result.removed_count, 50);
        assert_eq!(llm.0.lock().unwrap().len(), 3, "50 messages, 20 at a time");
        assert!(llm.0.lock().unwrap()[2].contains("summary 2"));
        assert_eq!(result.summary.as_deref(), Some("summary 3"));
    }

    #[test]
    fn test_compact_llm_fallback_on_failure() {
        let config = CompactionConfig {
            llm_enhanced: true,
            ..Default::default()
        };
        let compactor = ConversationCompactor::new(config);
        let failing = crate::llm_enhance::FailingMockLlm;
        let messages: Vec<_> = (0..60)
            .map(|i| CompactableMessage::new("user", &format!("Message {}", i)))
            .collect();
        let result = compactor.compact_with_llm(messages, Some(&failing));
        // Should fall back to heuristic summary (not crash)
        assert!(result.summary.is_some());
        assert!(result.removed_count > 0);
    }

    #[test]
    fn test_build_summary_prompt() {
        let config = CompactionConfig {
            llm_enhanced: true,
            ..Default::default()
        };
        let compactor = ConversationCompactor::new(config);
        let messages = vec![
            CompactableMessage::new("user", "What's the weather?"),
            CompactableMessage::new("assistant", "It's sunny today."),
        ];
        let prompt = compactor.build_summary_prompt(&messages);
        assert!(prompt.is_some());
        assert!(prompt.unwrap().contains("Summarize"));
    }

    #[test]
    fn test_build_summary_prompt_disabled() {
        let config = CompactionConfig {
            llm_enhanced: false,
            ..Default::default()
        };
        let compactor = ConversationCompactor::new(config);
        let messages = vec![CompactableMessage::new("user", "Hello")];
        assert!(compactor.build_summary_prompt(&messages).is_none());
    }

    #[test]
    fn test_parse_summary_response_json() {
        let response = "{\"summary\": \"Users discussed weather and travel plans.\"}";
        let result = ConversationCompactor::parse_summary_response(response);
        assert_eq!(
            result,
            Some("Users discussed weather and travel plans.".to_string())
        );
    }

    #[test]
    fn test_parse_summary_response_raw_text() {
        let response = "The conversation covered project deadlines and team coordination.";
        let result = ConversationCompactor::parse_summary_response(response);
        assert!(result.is_some());
    }
}
