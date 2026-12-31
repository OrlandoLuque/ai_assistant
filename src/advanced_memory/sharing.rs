//! Cross-session memory sharing: shared memory pools with sync policies and filters.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::consolidation::SemanticFact;
use super::episodic::Episode;

/// When what an agent publishes in a [`SharedMemoryPool`] reaches the others.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MemorySyncPolicy {
    /// As soon as it is published.
    Eager,
    /// When somebody queries. In one pool in memory that is as soon as it is
    /// published, the same as `Eager`.
    Lazy,
    /// All together, every `interval_secs` since the pool was made.
    Periodic { interval_secs: u64 },
    /// When somebody calls [`SharedMemoryPool::sync`].
    Manual,
}

/// A filter for selecting a subset of memories when querying a shared pool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryFilter {
    /// Minimum confidence threshold (only facts at or above this are returned).
    pub min_confidence: Option<f64>,
    /// If non-empty, only facts whose predicate matches one of these categories
    /// are returned.
    pub categories: Vec<String>,
    /// If non-empty, only facts whose subject matches one of these entity names
    /// are returned.
    pub entity_names: Vec<String>,
    /// Maximum age in seconds; facts older than this are excluded.
    pub max_age_secs: Option<u64>,
}

impl MemoryFilter {
    /// Create a new empty filter that matches all memories.
    pub fn new() -> Self {
        Self {
            min_confidence: None,
            categories: Vec::new(),
            entity_names: Vec::new(),
            max_age_secs: None,
        }
    }

    /// Create a filter that only accepts facts at or above the given confidence.
    pub fn with_min_confidence(confidence: f64) -> Self {
        Self {
            min_confidence: Some(confidence),
            categories: Vec::new(),
            entity_names: Vec::new(),
            max_age_secs: None,
        }
    }

    /// Create a filter that only accepts facts whose predicate matches one of
    /// the given categories.
    pub fn with_categories(categories: Vec<String>) -> Self {
        Self {
            min_confidence: None,
            categories,
            entity_names: Vec::new(),
            max_age_secs: None,
        }
    }

    /// Check whether a semantic fact passes this filter.
    pub fn matches_fact(&self, fact: &SemanticFact) -> bool {
        if let Some(min_conf) = self.min_confidence {
            if fact.confidence < min_conf {
                return false;
            }
        }
        if !self.categories.is_empty() {
            let pred_lower = fact.predicate.to_lowercase();
            if !self
                .categories
                .iter()
                .any(|c| c.to_lowercase() == pred_lower)
            {
                return false;
            }
        }
        if !self.entity_names.is_empty() {
            let subj_lower = fact.subject.to_lowercase();
            if !self
                .entity_names
                .iter()
                .any(|n| n.to_lowercase() == subj_lower)
            {
                return false;
            }
        }
        true
    }

    /// Check whether an episode passes this filter.
    ///
    /// For episodes, `max_age_secs` is checked against the episode's timestamp,
    /// and `categories` is matched against the episode's tags.
    pub fn matches_episode(&self, episode: &Episode) -> bool {
        if let Some(max_age) = self.max_age_secs {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let age = now.saturating_sub(episode.timestamp);
            if age > max_age {
                return false;
            }
        }
        if !self.categories.is_empty() {
            let has_matching_tag = episode.tags.iter().any(|tag| {
                let tag_lower = tag.to_lowercase();
                self.categories
                    .iter()
                    .any(|c| c.to_lowercase() == tag_lower)
            });
            if !has_matching_tag {
                return false;
            }
        }
        true
    }
}

/// A shared memory pool for cross-session and cross-agent memory sharing.
pub struct SharedMemoryPool {
    facts: Vec<(String, SemanticFact)>,
    /// When each of `facts` was published.
    published: Vec<Instant>,
    /// How many of `facts` the last `sync` let through.
    synced: usize,
    since: Instant,
    sync_policy: MemorySyncPolicy,
    subscribers: Vec<String>,
}

impl SharedMemoryPool {
    /// Create a new shared pool with the given synchronization policy.
    pub fn new(sync_policy: MemorySyncPolicy) -> Self {
        Self {
            facts: Vec::new(),
            published: Vec::new(),
            synced: 0,
            since: Instant::now(),
            sync_policy,
            subscribers: Vec::new(),
        }
    }

    /// Publish a fact from a specific agent into the shared pool.
    /// The policy says when [`query`](Self::query) starts to find it.
    pub fn publish(&mut self, agent_id: String, fact: SemanticFact) {
        self.facts.push((agent_id, fact));
        self.published.push(Instant::now());
    }

    /// Let everybody see everything published so far, whatever the policy.
    pub fn sync(&mut self) {
        self.synced = self.facts.len();
    }

    /// How many facts wait for the policy to let the others see them.
    pub fn pending_count(&self) -> usize {
        self.facts.len() - self.visible(Instant::now())
    }

    /// How many facts, from the first one, everybody can see at `now`.
    fn visible(&self, now: Instant) -> usize {
        let by_policy = match self.sync_policy {
            MemorySyncPolicy::Eager | MemorySyncPolicy::Lazy => self.facts.len(),
            MemorySyncPolicy::Manual => 0,
            MemorySyncPolicy::Periodic { interval_secs } => {
                // Which interval a moment is in: a fact is seen from the next.
                let round = |at: Instant| {
                    at.saturating_duration_since(self.since).as_secs() / interval_secs.max(1)
                };
                let current = round(now);
                self.published.partition_point(|at| round(*at) < current)
            }
        };
        by_policy.max(self.synced)
    }

    /// Subscribe an agent to the shared pool.
    pub fn subscribe(&mut self, agent_id: String) {
        if !self.subscribers.contains(&agent_id) {
            self.subscribers.push(agent_id);
        }
    }

    /// Unsubscribe an agent from the shared pool. Returns `true` if the agent
    /// was previously subscribed.
    pub fn unsubscribe(&mut self, agent_id: &str) -> bool {
        let before = self.subscribers.len();
        self.subscribers.retain(|id| id != agent_id);
        self.subscribers.len() < before
    }

    /// Query the pool for facts matching the given filter, among those the
    /// policy lets everybody see.
    pub fn query(&self, filter: &MemoryFilter) -> Vec<&SemanticFact> {
        self.facts[..self.visible(Instant::now())]
            .iter()
            .map(|(_, fact)| fact)
            .filter(|fact| filter.matches_fact(fact))
            .collect()
    }

    /// Query the pool for all facts published by a specific agent.
    pub fn query_by_agent(&self, agent_id: &str) -> Vec<&SemanticFact> {
        self.facts
            .iter()
            .filter(|(aid, _)| aid == agent_id)
            .map(|(_, fact)| fact)
            .collect()
    }

    /// Return the total number of facts in the pool.
    pub fn fact_count(&self) -> usize {
        self.facts.len()
    }

    /// Return the number of subscribed agents.
    /// Subscribing is a list the caller reads: the pool calls nobody.
    pub fn subscriber_count(&self) -> usize {
        self.subscribers.len()
    }

    /// Remove all facts and subscribers from the pool.
    pub fn clear(&mut self) {
        self.facts.clear();
        self.published.clear();
        self.synced = 0;
        self.subscribers.clear();
    }

    /// Get a reference to the synchronization policy.
    pub fn sync_policy(&self) -> &MemorySyncPolicy {
        &self.sync_policy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn pool(policy: MemorySyncPolicy) -> SharedMemoryPool {
        let mut pool = SharedMemoryPool::new(policy);
        publish(&mut pool);
        pool
    }

    fn publish(pool: &mut SharedMemoryPool) {
        let now = chrono::Utc::now();
        let fact = SemanticFact {
            id: "f".to_string(),
            subject: "X".to_string(),
            predicate: "is".to_string(),
            object: "Y".to_string(),
            confidence: 0.9,
            source_episodes: Vec::new(),
            created_at: now,
            last_confirmed: now,
        };
        pool.publish("a".to_string(), fact);
    }

    #[test]
    fn a_manual_pool_shows_nothing_until_it_is_told_to() {
        let mut pool = pool(MemorySyncPolicy::Manual);
        let all = MemoryFilter::new();
        assert_eq!((pool.query(&all).len(), pool.pending_count()), (0, 1));
        assert_eq!(pool.query_by_agent("a").len(), 1, "its own, it does see");
        pool.sync();
        publish(&mut pool);
        assert_eq!((pool.query(&all).len(), pool.pending_count()), (1, 1));
        pool.clear();
        publish(&mut pool);
        assert_eq!(pool.query(&all).len(), 0, "clear forgets the sync too");
    }

    #[test]
    fn eager_and_lazy_pools_show_it_at_once() {
        for policy in [MemorySyncPolicy::Eager, MemorySyncPolicy::Lazy] {
            assert_eq!(pool(policy).query(&MemoryFilter::new()).len(), 1);
        }
    }

    #[test]
    fn a_periodic_pool_shows_it_from_the_next_interval() {
        let mut pool = pool(MemorySyncPolicy::Periodic { interval_secs: 60 });
        let at = |secs| pool.since + Duration::from_secs(secs);
        let moments = [at(59), at(60), at(119), at(120)];
        pool.published = vec![at(10), at(70)];
        pool.facts.push(pool.facts[0].clone());
        assert_eq!(moments.map(|now| pool.visible(now)), [0, 1, 1, 2]);
    }
}
