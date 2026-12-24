//! Unified manager that owns all three memory stores plus the consolidator.

use super::consolidation::{ConsolidationResult, MemoryConsolidator};
use super::entity::{EntityRecord, EntityStore};
use super::episodic::{Episode, EpisodicStore};
use super::procedural::{ProceduralStore, Procedure, SharedProceduralStore};
use crate::error::AiError;

/// Unified manager that owns all three memory stores plus the consolidator.
pub struct AdvancedMemoryManager {
    pub episodic: EpisodicStore,
    /// Shared since V536 (it was a plain `ProceduralStore`), so that a
    /// conversation can consult and teach the same store consolidation
    /// writes to. Replacing it with another handle is how a manager is made
    /// to use a store that already exists.
    pub procedural: SharedProceduralStore,
    pub entities: EntityStore,
    pub consolidator: MemoryConsolidator,
}

impl AdvancedMemoryManager {
    /// Create a manager with sensible defaults (1000 episodes, 500 procedures,
    /// 0.001 decay).
    pub fn new() -> Self {
        Self {
            episodic: EpisodicStore::new(1000, 0.001),
            procedural: SharedProceduralStore::with_capacity(500),
            entities: EntityStore::new(),
            consolidator: MemoryConsolidator::new(),
        }
    }

    /// Create a manager with custom capacity and decay configuration.
    pub fn with_config(episodic_max: usize, procedural_max: usize, decay: f64) -> Self {
        Self {
            episodic: EpisodicStore::new(episodic_max, decay),
            procedural: SharedProceduralStore::with_capacity(procedural_max),
            entities: EntityStore::new(),
            consolidator: MemoryConsolidator::new(),
        }
    }

    /// Add an episode to the episodic store.
    pub fn add_episode(&mut self, episode: Episode) {
        self.episodic.add(episode);

        #[cfg(feature = "analytics")]
        crate::scalability_monitor::check_scalability(
            crate::scalability_monitor::Subsystem::EpisodicMemory,
            self.episodic.len(),
        );
    }

    /// Add a procedure to the procedural store.
    pub fn add_procedure(&mut self, procedure: Procedure) {
        self.procedural.lock().add(procedure);
    }

    /// Add an entity record.
    pub fn add_entity(&mut self, record: EntityRecord) -> Result<(), AiError> {
        let result = self.entities.add(record);

        #[cfg(feature = "analytics")]
        crate::scalability_monitor::check_scalability(
            crate::scalability_monitor::Subsystem::EntityStore,
            self.entities.len(),
        );

        result
    }

    /// Run consolidation on all current episodes and add resulting procedures
    /// to the procedural store.
    pub fn consolidate(&mut self) -> ConsolidationResult {
        let episodes = self.episodic.all().to_vec();
        let result = self.consolidator.consolidate(&episodes);
        let mut procedural = self.procedural.lock();
        for proc in &result.procedures_created {
            procedural.add(proc.clone());
        }
        result
    }

    /// Recall episodes by embedding similarity.
    pub fn recall_episodes(&mut self, query_embedding: &[f32], top_k: usize) -> Vec<Episode> {
        self.episodic.recall(query_embedding, top_k)
    }

    /// The procedures that apply to `context`, by
    /// [`ProceduralStore::find_applicable`]: the same rule, and the same
    /// limit, as the conversation's own lookup (V538). With no model named,
    /// because the manager does not know which one will answer: every model's
    /// outcomes are read together (V541).
    ///
    /// Copies since V536: the store is shared behind a lock, and a reference
    /// cannot outlive the lock.
    pub fn find_procedures(&self, context: &str) -> Vec<Procedure> {
        self.find_procedures_for(context, None)
    }

    /// [`find_procedures`](Self::find_procedures) for the model that will
    /// answer (V542); `None` reads every model's outcomes together.
    pub fn find_procedures_for(&self, context: &str, model: Option<&str>) -> Vec<Procedure> {
        let mut store = self.procedural.lock();
        // What was archived long enough ago goes back on trial first (V543).
        store.revisit_archived(chrono::Utc::now());
        store
            .find_applicable(context, model, ProceduralStore::FIND_LIMIT)
            .into_iter()
            .cloned()
            .collect()
    }

    /// Find an entity by name.
    pub fn find_entity(&self, name: &str) -> Option<&EntityRecord> {
        self.entities.find_by_name(name)
    }
}
