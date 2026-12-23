//! Procedural-memory state for the assistant facade.
//!
//! The second cluster pulled out of the god-struct in Phase 5 of
//! `ai_assistant_plans/HEXAGONAL_PLAN.md`, after `KnowledgeStore` (V459). All
//! three fields were **private**, so unlike the RAG cluster this one costs no
//! API break: the facade's public methods keep their names and signatures and
//! simply delegate.
//!
//! Until V541 "procedural memory is on" meant two fields `Some` together: the
//! store and a `ProcedureEvolver` beside it, which received every outcome and
//! was never run. V541 folded what the evolver had (partial outcomes, a
//! history, failure analysis) into the store itself, so there is one thing
//! that learns and it is the store.
//!
//! Since V536 the store is a [`SharedProceduralStore`], so it can be the very
//! store a memory service consolidates into (see [`share`](ProceduralMemory::share)).

use crate::advanced_memory::{ProceduralStore, SharedProceduralStore};

/// Procedures the assistant injects into the system prompt.
///
/// Fields are `pub(crate)` because the methods that read them are
/// `impl AiAssistant` blocks in sibling modules; see `KnowledgeStore` for the
/// same reasoning.
pub(crate) struct ProceduralMemory {
    /// Workflow procedures, checklists and methodologies, and what they have
    /// learnt. `Some` means procedural memory is enabled. Possibly shared with
    /// a memory service or another conversation (V536).
    pub(crate) store: Option<SharedProceduralStore>,
    /// IDs of the procedures injected for the last answer, so whoever knows
    /// how it went can say so. Replaced at each prompt, cleared on `disable`.
    pub(crate) active_ids: Vec<String>,
    /// The message those procedures were chosen for: what a judge reads, and
    /// what each procedure's credit is measured against (V542).
    pub(crate) last_question: String,
    /// Who has already rated the last answer, so one source cannot count it
    /// twice (V542). Emptied when a new prompt picks procedures.
    pub(crate) rated_by: Vec<crate::advanced_memory::OutcomeSource>,
}

impl Default for ProceduralMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl ProceduralMemory {
    /// Disabled: no store, nothing injected.
    pub(crate) fn new() -> Self {
        Self {
            store: None,
            active_ids: Vec::new(),
            last_question: String::new(),
            rated_by: Vec::new(),
        }
    }

    /// Enable with a fresh, empty store of the given capacity, of this
    /// conversation alone. A store it was sharing is let go, not emptied.
    pub(crate) fn enable(&mut self, max_procedures: usize) {
        self.store = Some(SharedProceduralStore::with_capacity(max_procedures));
        self.active_ids.clear();
    }

    /// Enable with a store that was built elsewhere (e.g. loaded from a file).
    ///
    /// Separate from [`enable`](Self::enable) because the caller already has
    /// the procedures and must not lose them to a fresh store.
    ///
    /// If a store is already in use, its **contents** are replaced and it stays
    /// the same store (V536): a conversation sharing the memory service's store
    /// that loads a file keeps sharing it, and the service sees the file's
    /// procedures too. Swapping in a private store instead would cut the link
    /// without a word, which is the defect sharing exists to remove.
    ///
    /// Frozen learning stays frozen (V541): the switch belongs to whoever
    /// froze it, not to the file, and loading one must not thaw it quietly.
    pub(crate) fn adopt(&mut self, mut store: ProceduralStore) {
        match &self.store {
            Some(shared) => {
                let mut current = shared.lock();
                store.set_frozen(current.is_frozen());
                *current = store;
            }
            None => self.store = Some(SharedProceduralStore::new(store)),
        }
    }

    /// Use `store`, which someone else also uses: a memory service's
    /// (`MemoryServiceHandle::procedural_store`) or another conversation's.
    ///
    /// The ids injected this turn belonged to the previous store, so they are
    /// dropped rather than reported against this one.
    pub(crate) fn share(&mut self, store: SharedProceduralStore) {
        self.store = Some(store);
        self.active_ids.clear();
    }

    /// Discard everything, including the ids injected this turn.
    ///
    /// The `active_ids` clear is the part that is easy to forget: leaving them
    /// behind would let an outcome report arrive for a procedure that no longer
    /// exists.
    ///
    /// A shared store is let go, not emptied: whoever else holds it keeps its
    /// procedures.
    pub(crate) fn disable(&mut self) {
        self.store = None;
        self.active_ids.clear();
    }

    /// Whether procedural memory is enabled.
    pub(crate) fn is_enabled(&self) -> bool {
        self.store.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_component_is_disabled() {
        let p = ProceduralMemory::new();
        assert!(!p.is_enabled());
        assert!(p.store.is_none());
        assert!(p.active_ids.is_empty());
    }

    #[test]
    fn enabling_gives_an_empty_store_that_learns() {
        let mut p = ProceduralMemory::new();
        p.enable(8);
        assert!(p.is_enabled());
        let store = p.store.as_ref().expect("enabled");
        assert!(store.lock().is_empty());
        assert!(!store.lock().is_frozen());
    }

    #[test]
    fn adopting_a_store_keeps_its_procedures() {
        let mut p = ProceduralMemory::new();
        let mut store = ProceduralStore::new(4);
        store.add(crate::advanced_memory::Procedure {
            id: "p1".to_string(),
            name: "Deploy".to_string(),
            condition: "deploy".to_string(),
            steps: vec!["step one".to_string()],
            ..Default::default()
        });
        p.adopt(store);
        assert_eq!(
            p.store.as_ref().map(|s| s.lock().len()),
            Some(1),
            "adopt must not replace the caller's procedures with an empty store"
        );
    }

    fn one_procedure(id: &str) -> crate::advanced_memory::Procedure {
        crate::advanced_memory::Procedure {
            id: id.to_string(),
            name: "Deploy".to_string(),
            condition: "deploy".to_string(),
            steps: vec!["step one".to_string()],
            ..Default::default()
        }
    }

    #[test]
    fn adopting_into_a_shared_store_fills_it_and_keeps_the_link() {
        // V536: `load_procedures` on a conversation that shares the service's
        // store must not swap in a private one --- the service would stop
        // seeing what the conversation does, with nothing said.
        let service_side = SharedProceduralStore::with_capacity(8);
        let mut p = ProceduralMemory::new();
        p.share(service_side.clone());

        let mut from_file = ProceduralStore::new(8);
        from_file.add(one_procedure("from-file"));
        p.adopt(from_file);

        let ours = p.store.as_ref().expect("still enabled");
        assert!(ours.is_same_store(&service_side), "the link survived");
        assert!(
            service_side.lock().get("from-file").is_some(),
            "the other holder sees what was loaded"
        );
    }

    #[test]
    fn letting_go_of_a_shared_store_leaves_it_full_for_the_others() {
        let service_side = SharedProceduralStore::with_capacity(8);
        service_side.lock().add(one_procedure("learnt"));

        let mut p = ProceduralMemory::new();
        p.share(service_side.clone());
        p.active_ids = vec!["learnt".to_string()];
        p.enable(8);
        assert!(
            !p.store
                .as_ref()
                .expect("enabled")
                .is_same_store(&service_side),
            "enable starts a store of this conversation's own"
        );
        assert!(p.active_ids.is_empty(), "ids of the old store were dropped");

        p.share(service_side.clone());
        p.disable();
        assert_eq!(service_side.lock().len(), 1, "disable let go, not emptied");
    }

    #[test]
    fn sharing_drops_the_ids_injected_from_the_previous_store() {
        let mut p = ProceduralMemory::new();
        p.enable(4);
        p.active_ids = vec!["p1".to_string()];
        p.share(SharedProceduralStore::with_capacity(4));
        assert!(p.active_ids.is_empty());
        assert!(p.is_enabled(), "sharing is enabling too");
    }

    #[test]
    fn loading_a_file_into_a_frozen_store_does_not_thaw_it() {
        // V541: `load_procedures` replaces the store's contents, and a file
        // carries no switch. Taking the file's (unfrozen) state would undo a
        // freeze with nobody saying so.
        let mut p = ProceduralMemory::new();
        p.enable(4);
        let shared = p.store.clone().expect("enabled");
        shared.lock().set_frozen(true);
        p.adopt(ProceduralStore::new(4));
        assert!(shared.lock().is_frozen(), "still frozen after the load");
    }

    #[test]
    fn disabling_clears_the_active_ids_too() {
        // Not cosmetic: an outcome report for a procedure that no longer exists
        // is the bug this clear prevents.
        let mut p = ProceduralMemory::new();
        p.enable(4);
        p.active_ids = vec!["p1".to_string(), "p2".to_string()];
        p.disable();
        assert!(!p.is_enabled());
        assert!(
            p.active_ids.is_empty(),
            "ids of procedures that no longer exist must not survive"
        );
    }

    #[test]
    fn default_is_disabled_like_new() {
        let p = ProceduralMemory::default();
        assert!(!p.is_enabled());
        assert!(p.active_ids.is_empty());
    }
}
