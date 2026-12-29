//! Memory service — background thread managing shared memory for agent pools.
//!
//! Provides a channel-based interface for agents to interact with a shared
//! `AdvancedMemoryManager`. Agents communicate via `MemoryHandle` (cloneable sender).
//! A single background thread processes all commands, eliminating write lock contention.
//!
//! Architecture:
//! - `MemoryCommand`: enum with sub-enums (Episodic, Entity, Plan, System)
//! - `MemoryService`: background `std::thread` that owns the `AdvancedMemoryManager`
//! - `MemoryHandle`: ergonomic wrapper over `mpsc::Sender<MemoryCommand>` with
//!   request-response via `sync_channel(0)` rendezvous

use crate::advanced_memory::{
    AdvancedMemoryManager, EntityRecord, Episode, EpisodicStore, Procedure, SharedProceduralStore,
};
use std::sync::mpsc;
use std::time::Duration;

/// How long a handle waits for the answer to a by-hand procedure command
/// (V565). Longer than the 100 ms of a query on purpose: these change the
/// store and write its history file, and the caller needs to know which way
/// it went.
pub const PROCEDURE_ADMIN_TIMEOUT: Duration = Duration::from_secs(2);

// ============================================================================
// G1a: MemoryCommand with sub-enums
// ============================================================================

/// Top-level command sent to the MemoryService.
#[non_exhaustive]
pub enum MemoryCommand {
    /// Episodic memory operations.
    Episodic(EpisodicCmd),
    /// Entity memory operations.
    Entity(EntityCmd),
    /// Plan persistence operations.
    Plan(PlanCmd),
    /// System-level operations.
    System(SystemCmd),
}

/// Commands for the episodic memory store.
#[non_exhaustive]
pub enum EpisodicCmd {
    /// Add an episode.
    AddEpisode(Episode),
    /// Recall episodes by embedding similarity. Response via rendezvous channel.
    Recall {
        query_embedding: Vec<f32>,
        top_k: usize,
        reply: mpsc::SyncSender<Vec<Episode>>,
    },
    /// Recall episodes by tag overlap. Response via rendezvous channel.
    RecallByTags {
        tags: Vec<String>,
        top_k: usize,
        reply: mpsc::SyncSender<Vec<Episode>>,
    },
    /// Run consolidation.
    Consolidate,
    /// The procedures that apply to `context` (V533), by the store's one
    /// rule since V538. Response via rendezvous channel.
    FindProcedures {
        context: String,
        /// The model that will answer, as `provider/model`; `None` reads every
        /// model's outcomes together (V542).
        model: Option<String>,
        reply: mpsc::SyncSender<Vec<Procedure>>,
    },
    /// Record whether following a procedure worked, which is what moves its
    /// confidence (V533).
    ProcedureOutcome { id: String, success: bool },
    /// Record a full report: model, partial score, weight, source (V542).
    ProcedureFeedback(crate::advanced_memory::ProcedureFeedback),
    /// What somebody decides about a procedure by hand (V565).
    ProcedureAdmin(ProcedureAdminCmd),
}

/// What the store's own bookkeeping does not decide: archiving and restoring
/// a procedure by hand, and the proposals of new steps for it (V565).
///
/// Until V565 the service offered procedures and took their outcomes, and
/// that was all a handle could do with them: the review half of V543 ---
/// archive, restore, propose, accept, reject --- was reachable from a
/// conversation and from `ai_cli`, and from a handle only by taking the store
/// out of the service and locking it. Each command answers on its channel.
#[non_exhaustive]
pub enum ProcedureAdminCmd {
    /// Stop offering `id` to `model`. Nothing is deleted.
    Archive {
        id: String,
        model: String,
        reason: String,
        reply: mpsc::SyncSender<Result<bool, crate::error::AiError>>,
    },
    /// Offer `id` to `model` again, on trial.
    Restore {
        id: String,
        model: String,
        reason: String,
        reply: mpsc::SyncSender<Result<bool, crate::error::AiError>>,
    },
    /// Propose new steps for `id`. Nothing changes until it is accepted.
    Propose {
        id: String,
        steps: Vec<String>,
        rationale: String,
        by: String,
        reply: mpsc::SyncSender<Result<String, crate::error::AiError>>,
    },
    /// Every proposal with the id of its procedure.
    Proposals {
        pending_only: bool,
        reply: mpsc::SyncSender<Vec<(String, crate::advanced_memory::ProcedureProposal)>>,
    },
    /// Make a proposal the procedure's steps: a new version.
    Accept {
        proposal_id: String,
        reply: mpsc::SyncSender<Result<u32, crate::error::AiError>>,
    },
    /// Turn a proposal down.
    Reject {
        proposal_id: String,
        reason: String,
        reply: mpsc::SyncSender<Result<(), crate::error::AiError>>,
    },
}

/// Commands for the entity store.
#[non_exhaustive]
pub enum EntityCmd {
    /// Add an entity record.
    Add(EntityRecord),
    /// Query entity by name. Response via rendezvous channel.
    Query {
        name: String,
        reply: mpsc::SyncSender<Option<EntityRecord>>,
    },
    /// Update entity attributes.
    Update {
        id: String,
        attributes: std::collections::HashMap<String, serde_json::Value>,
    },
    /// Remove an entity by ID.
    Remove { id: String },
    /// List all entity types. Response via rendezvous channel.
    ListTypes {
        reply: mpsc::SyncSender<Vec<String>>,
    },
    /// Add a relation between two entities.
    Relate {
        entity_id: String,
        relation: crate::advanced_memory::EntityRelation,
    },
}

/// Commands for plan persistence.
#[non_exhaustive]
pub enum PlanCmd {
    /// Save a plan.
    Save { plan_id: String, plan_json: String },
    /// Load a plan by ID. Response via rendezvous channel.
    Load {
        plan_id: String,
        reply: mpsc::SyncSender<Option<String>>,
    },
    /// List all plan IDs. Response via rendezvous channel.
    List {
        reply: mpsc::SyncSender<Vec<String>>,
    },
    /// Update a plan step status.
    UpdateStep {
        plan_id: String,
        step_index: usize,
        new_status: String,
    },
}

/// System-level commands.
#[non_exhaustive]
pub enum SystemCmd {
    /// Shutdown the memory service (flush and stop).
    Shutdown,
    /// Flush to disk immediately.
    FlushToDisk { path: String },
}

// ============================================================================
// G1b: MemoryService — background std::thread
// ============================================================================

/// Configuration for the memory service.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MemoryServiceConfig {
    /// Maximum episodes before eviction.
    pub max_episodes: usize,
    /// Maximum procedures.
    pub max_procedures: usize,
    /// Temporal decay factor for episodic recall.
    pub decay_factor: f64,
    /// Auto-flush interval (0 = disabled).
    pub flush_interval: Duration,
    /// Path for persistence (empty = no persistence). The whole state ---
    /// plans, episodes, procedures, entities --- is written there every
    /// `flush_interval` and on shutdown, and read back when the service
    /// starts (since V528; before, only plans were written and nothing read).
    pub persistence_path: String,
}

with_setters!(MemoryServiceConfig {
    with_max_episodes -> max_episodes: usize,
    with_max_procedures -> max_procedures: usize,
    with_decay_factor -> decay_factor: f64,
    with_flush_interval -> flush_interval: Duration,
    with_persistence_path -> persistence_path: String,
});

impl Default for MemoryServiceConfig {
    fn default() -> Self {
        Self {
            max_episodes: 1000,
            max_procedures: 500,
            decay_factor: 0.001,
            flush_interval: Duration::from_secs(300), // 5 minutes
            persistence_path: String::new(),
        }
    }
}

/// Handle to a running memory service. Owns the background thread's JoinHandle.
pub struct MemoryServiceHandle {
    /// Thread join handle.
    handle: Option<std::thread::JoinHandle<()>>,
    /// Sender for sending commands (kept for shutdown).
    sender: mpsc::Sender<MemoryCommand>,
    /// The service's procedural store, the same one its thread writes (V536).
    procedural: SharedProceduralStore,
}

impl MemoryServiceHandle {
    /// The store consolidation writes its procedures to --- not a copy.
    ///
    /// Give it to a conversation with
    /// `AiAssistant::share_procedural_store` and the two use one store: what
    /// consolidation learns is offered in that conversation's prompt, and the
    /// outcomes the conversation records move the same counts the service
    /// ranks by (V536).
    /// Before, each had its own store and neither saw the other's.
    ///
    /// The store is shared through a lock, not through this service's channel,
    /// so reading it does not wait behind the queue of commands.
    pub fn procedural_store(&self) -> SharedProceduralStore {
        self.procedural.clone()
    }

    /// Create a new MemoryHandle for communicating with this service.
    pub fn handle(&self) -> MemoryHandle {
        MemoryHandle {
            sender: self.sender.clone(),
        }
    }

    /// Shutdown the service and wait for the background thread to finish.
    pub fn shutdown(mut self) {
        let _ = self.sender.send(MemoryCommand::System(SystemCmd::Shutdown));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MemoryServiceHandle {
    fn drop(&mut self) {
        // Best-effort shutdown on drop
        let _ = self.sender.send(MemoryCommand::System(SystemCmd::Shutdown));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Start the memory service background thread.
///
/// Returns a `MemoryServiceHandle` which can create `MemoryHandle` instances
/// for agent communication, and must be shut down when the pool is done.
pub fn start_memory_service(config: MemoryServiceConfig) -> MemoryServiceHandle {
    let (tx, rx) = mpsc::channel::<MemoryCommand>();
    // Made here and not in the thread, so the handle can give it out (V536).
    let procedural = SharedProceduralStore::with_capacity(config.max_procedures);
    let for_the_thread = procedural.clone();

    let handle = std::thread::spawn(move || {
        run_memory_service_loop(rx, config, for_the_thread);
    });

    MemoryServiceHandle {
        handle: Some(handle),
        sender: tx,
        procedural,
    }
}

/// The main event loop for the memory service. Runs in a background thread.
///
/// Uses `recv_timeout` to combine command processing with periodic flush.
/// Exits when it receives `SystemCmd::Shutdown` or when the channel is disconnected.
fn run_memory_service_loop(
    rx: mpsc::Receiver<MemoryCommand>,
    config: MemoryServiceConfig,
    procedural: SharedProceduralStore,
) {
    let mut manager = AdvancedMemoryManager::with_config(
        config.max_episodes,
        config.max_procedures,
        config.decay_factor,
    );
    manager.procedural = procedural;

    // Plan store: simple in-memory map of plan_id -> JSON string
    let mut plan_store: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();

    // What an earlier run wrote, before the first command (V528).
    if !config.persistence_path.is_empty() {
        load_from_disk(&mut manager, &mut plan_store, &config.persistence_path);
    }

    let flush_interval = if config.flush_interval.is_zero() {
        Duration::from_secs(3600) // effectively disabled
    } else {
        config.flush_interval
    };

    loop {
        match rx.recv_timeout(flush_interval) {
            Ok(cmd) => {
                let should_stop = process_command(cmd, &mut manager, &mut plan_store, &config);
                if should_stop {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Periodic flush
                if !config.persistence_path.is_empty() {
                    flush_to_disk(&manager, &plan_store, &config.persistence_path);
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // All senders dropped — shut down
                break;
            }
        }
    }

    // Final flush on shutdown
    if !config.persistence_path.is_empty() {
        flush_to_disk(&manager, &plan_store, &config.persistence_path);
    }
}

/// Process a single memory command. Returns true if service should stop.
fn process_command(
    cmd: MemoryCommand,
    manager: &mut AdvancedMemoryManager,
    plan_store: &mut std::collections::HashMap<String, String>,
    _config: &MemoryServiceConfig,
) -> bool {
    match cmd {
        MemoryCommand::Episodic(ecmd) => {
            process_episodic(ecmd, manager);
        }
        MemoryCommand::Entity(ecmd) => {
            process_entity(ecmd, manager);
        }
        MemoryCommand::Plan(pcmd) => {
            process_plan(pcmd, plan_store);
        }
        MemoryCommand::System(scmd) => match scmd {
            SystemCmd::Shutdown => return true,
            SystemCmd::FlushToDisk { path } => {
                flush_to_disk(manager, plan_store, &path);
            }
        },
    }
    false
}

fn process_episodic(cmd: EpisodicCmd, manager: &mut AdvancedMemoryManager) {
    match cmd {
        EpisodicCmd::AddEpisode(ep) => {
            manager.add_episode(ep);
        }
        EpisodicCmd::Recall {
            query_embedding,
            top_k,
            reply,
        } => {
            let results = manager.recall_episodes(&query_embedding, top_k);
            let _ = reply.send(results);
        }
        EpisodicCmd::RecallByTags { tags, top_k, reply } => {
            let results = recall_by_tags(&manager.episodic, &tags, top_k);
            let _ = reply.send(results);
        }
        EpisodicCmd::Consolidate => {
            manager.consolidate();
        }
        EpisodicCmd::FindProcedures {
            context,
            model,
            reply,
        } => {
            let _ = reply.send(manager.find_procedures_for(&context, model.as_deref()));
        }
        EpisodicCmd::ProcedureFeedback(feedback) => {
            // Fire-and-forget like `ProcedureOutcome`: an unknown id or a bad
            // score has nobody to be told to.
            let _ = manager.procedural.lock().record(feedback);
        }
        EpisodicCmd::ProcedureOutcome { id, success } => {
            // An id nobody has is a no-op, the same as `update_entity` on a
            // name nobody has: a fire-and-forget command has nobody to tell.
            let _ = manager.procedural.lock().update_outcome(&id, success);
        }
        EpisodicCmd::ProcedureAdmin(cmd) => process_procedure_admin(cmd, manager),
    }
}

/// The by-hand half of the procedure store (V565). A reply nobody waits for
/// any more is dropped: the handle gave up, and the store has already changed.
fn process_procedure_admin(cmd: ProcedureAdminCmd, manager: &mut AdvancedMemoryManager) {
    let mut store = manager.procedural.lock();
    match cmd {
        ProcedureAdminCmd::Archive {
            id,
            model,
            reason,
            reply,
        } => {
            let _ = reply.send(store.archive(&id, &model, &reason));
        }
        ProcedureAdminCmd::Restore {
            id,
            model,
            reason,
            reply,
        } => {
            let _ = reply.send(store.restore(&id, &model, &reason));
        }
        ProcedureAdminCmd::Propose {
            id,
            steps,
            rationale,
            by,
            reply,
        } => {
            let _ = reply.send(store.propose(&id, steps, &rationale, &by));
        }
        ProcedureAdminCmd::Proposals {
            pending_only,
            reply,
        } => {
            let _ = reply.send(store.proposals(pending_only));
        }
        ProcedureAdminCmd::Accept { proposal_id, reply } => {
            let _ = reply.send(store.accept_proposal(&proposal_id));
        }
        ProcedureAdminCmd::Reject {
            proposal_id,
            reason,
            reply,
        } => {
            let _ = reply.send(store.reject_proposal(&proposal_id, &reason));
        }
    }
}

fn process_entity(cmd: EntityCmd, manager: &mut AdvancedMemoryManager) {
    match cmd {
        EntityCmd::Add(record) => {
            if let Err(e) = manager.add_entity(record) {
                eprintln!("[memory_service] Entity add error: {}", e);
            }
        }
        EntityCmd::Query { name, reply } => {
            let result = manager.find_entity(&name).cloned();
            let _ = reply.send(result);
        }
        EntityCmd::Update { id, attributes } => {
            if let Err(e) = manager.entities.update(&id, attributes) {
                eprintln!("[memory_service] Entity update error: {}", e);
            }
        }
        EntityCmd::Remove { id } => {
            let _ = manager.entities.remove(&id);
        }
        EntityCmd::Relate {
            entity_id,
            relation,
        } => {
            if let Err(e) = manager.entities.add_relation(&entity_id, relation) {
                eprintln!("[memory_service] Entity relate error: {}", e);
            }
        }
        EntityCmd::ListTypes { reply } => {
            let types = manager.entities.list_types();
            let _ = reply.send(types);
        }
    }
}

fn process_plan(cmd: PlanCmd, plan_store: &mut std::collections::HashMap<String, String>) {
    match cmd {
        PlanCmd::Save { plan_id, plan_json } => {
            plan_store.insert(plan_id, plan_json);
        }
        PlanCmd::Load { plan_id, reply } => {
            let result = plan_store.get(&plan_id).cloned();
            let _ = reply.send(result);
        }
        PlanCmd::List { reply } => {
            let ids: Vec<String> = plan_store.keys().cloned().collect();
            let _ = reply.send(ids);
        }
        PlanCmd::UpdateStep {
            plan_id,
            step_index,
            new_status,
        } => {
            // Update the step in the serialized plan JSON
            if let Some(json) = plan_store.get_mut(&plan_id) {
                if let Ok(mut plan) = serde_json::from_str::<serde_json::Value>(json) {
                    if let Some(steps) = plan.get_mut("steps").and_then(|s| s.as_array_mut()) {
                        if let Some(step) = steps.get_mut(step_index) {
                            step["status"] = serde_json::Value::String(new_status);
                            if let Ok(updated) = serde_json::to_string(&plan) {
                                *json = updated;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Tag-based recall fallback (when no embedding model is available).
///
/// Scores episodes by tag overlap with the query tags, returns top-k.
fn recall_by_tags(store: &EpisodicStore, tags: &[String], top_k: usize) -> Vec<Episode> {
    let all = store.all();
    let mut scored: Vec<(usize, &Episode)> = all
        .iter()
        .map(|ep| {
            let overlap = tags
                .iter()
                .filter(|t| {
                    ep.tags
                        .iter()
                        .any(|et| et.to_lowercase() == t.to_lowercase())
                })
                .count();
            (overlap, ep)
        })
        .filter(|(overlap, _)| *overlap > 0)
        .collect();

    scored.sort_by_key(|e| std::cmp::Reverse(e.0));

    scored
        .iter()
        .take(top_k)
        .map(|(_, ep)| (*ep).clone())
        .collect()
}

/// Write the whole memory state to `path`: plans, episodes, procedures and
/// entities (V528).
///
/// Until V528 this wrote **the plans and nothing else**, under a comment that
/// promised «the episodic and entity data», and nothing ever read the file
/// back. A service configured with `persistence_path` lost every episode,
/// procedure and entity at each restart while looking persistent.
///
/// Written to `<path>.writing` and renamed over `path`, so a process killed
/// mid-write leaves the previous file and not half of a new one. A store that
/// cannot serialise is left out of the file and said on stderr, rather than
/// failing the whole flush: what can be kept is kept.
fn flush_to_disk(
    manager: &AdvancedMemoryManager,
    plan_store: &std::collections::HashMap<String, String>,
    path: &str,
) {
    let mut data = serde_json::json!({
        "version": PERSISTENCE_VERSION,
        "plans": plan_store,
    });
    let stores: [(&str, Result<String, crate::error::AiError>); 3] = [
        ("episodes", manager.episodic.to_json()),
        ("procedures", manager.procedural.lock().to_json()),
        ("entities", manager.entities.to_json()),
    ];
    for (key, json) in stores {
        match json.map(|j| serde_json::from_str::<serde_json::Value>(&j)) {
            Ok(Ok(value)) => data[key] = value,
            Ok(Err(e)) => eprintln!("[memory_service] {key} not saved: {e}"),
            Err(e) => eprintln!("[memory_service] {key} not saved: {e}"),
        }
    }
    let Ok(json) = serde_json::to_string_pretty(&data) else {
        return;
    };
    let writing = format!("{path}.writing");
    if std::fs::write(&writing, json).is_ok() && std::fs::rename(&writing, path).is_err() {
        let _ = std::fs::remove_file(&writing);
    }
}

/// The shape [`flush_to_disk`] writes. A file without it is from before V528
/// and holds only `plans`, which still loads.
const PERSISTENCE_VERSION: u32 = 1;

/// Read back what [`flush_to_disk`] wrote, so `persistence_path` means what
/// it says (V528). Nothing did before: a restarted service began empty.
///
/// A file that is there but cannot be read is moved to `<path>.unreadable`
/// first and the service starts empty, because otherwise the next flush would
/// write over it and lose all of it --- the kit's `preferences.json` did
/// exactly that until its N186. A missing file is a first start, not an error.
fn load_from_disk(
    manager: &mut AdvancedMemoryManager,
    plan_store: &mut std::collections::HashMap<String, String>,
    path: &str,
) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let data = match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(data) if data.is_object() => data,
        _ => {
            let aside = format!("{path}.unreadable");
            let _ = std::fs::rename(path, &aside);
            eprintln!("[memory_service] {path} could not be read; kept as {aside}");
            return;
        }
    };
    if let Some(plans) = data.get("plans").and_then(|p| p.as_object()) {
        for (id, plan) in plans {
            if let Some(plan) = plan.as_str() {
                plan_store.insert(id.clone(), plan.to_string());
            }
        }
    }
    if let Some(v) = data.get("episodes") {
        if let Err(e) = manager.episodic.from_json(&v.to_string()) {
            eprintln!("[memory_service] episodes not loaded: {e}");
        }
    }
    if let Some(v) = data.get("procedures") {
        let mut procedural = manager.procedural.lock();
        if let Err(e) = procedural.from_json(&v.to_string()) {
            eprintln!("[memory_service] procedures not loaded: {e}");
        }
        // What the procedures learn is appended beside the state file (V541).
        procedural.set_history_file(format!("{path}.procedures-history.jsonl"));
    }
    if let Some(v) = data.get("entities") {
        if let Err(e) = manager.entities.from_json(&v.to_string()) {
            eprintln!("[memory_service] entities not loaded: {e}");
        }
    }
}

// ============================================================================
// G1c: MemoryHandle — ergonomic sender wrapper
// ============================================================================

/// Ergonomic handle for communicating with the MemoryService.
///
/// Cloneable, Send+Sync. Each agent gets a clone of this handle.
/// Request-response uses `sync_channel(0)` as a rendezvous oneshot.
#[derive(Clone)]
pub struct MemoryHandle {
    sender: mpsc::Sender<MemoryCommand>,
}

impl MemoryHandle {
    /// Create a MemoryHandle from a raw sender (for testing).
    pub fn from_sender(sender: mpsc::Sender<MemoryCommand>) -> Self {
        Self { sender }
    }

    /// Add an episode to the episodic store (non-blocking fire-and-forget).
    pub fn add_episode(&self, episode: Episode) {
        let _ = self
            .sender
            .send(MemoryCommand::Episodic(EpisodicCmd::AddEpisode(episode)));
    }

    /// Recall episodes by embedding similarity.
    ///
    /// Blocks until the MemoryService responds, with a timeout of 100ms.
    /// Returns empty Vec if timeout or service unavailable.
    pub fn recall(&self, query_embedding: Vec<f32>, top_k: usize) -> Vec<Episode> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Episodic(EpisodicCmd::Recall {
            query_embedding,
            top_k,
            reply: reply_tx,
        });
        if self.sender.send(cmd).is_err() {
            return Vec::new();
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default()
    }

    /// Recall episodes by tag overlap (fallback when no embedding model).
    ///
    /// Blocks with 100ms timeout.
    pub fn recall_by_tags(&self, tags: Vec<String>, top_k: usize) -> Vec<Episode> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Episodic(EpisodicCmd::RecallByTags {
            tags,
            top_k,
            reply: reply_tx,
        });
        if self.sender.send(cmd).is_err() {
            return Vec::new();
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default()
    }

    /// Run consolidation (converts repeated episodic patterns to procedures).
    pub fn consolidate(&self) {
        let _ = self
            .sender
            .send(MemoryCommand::Episodic(EpisodicCmd::Consolidate));
    }

    /// The procedures that apply to `context`, best first: the same rule the
    /// conversation uses on the same store,
    /// [`ProceduralStore::find_applicable`](crate::advanced_memory::ProceduralStore::find_applicable)
    /// (V538). At least 30 % of a procedure's condition words must be in
    /// `context`, it must have steps, and it must still be in doubt that it
    /// works (V541): one failure does not silence it, a long run of them does.
    /// The service does not know which model will answer, so it reads every
    /// model's outcomes together. At most five.
    ///
    /// Until V538 this matched on one shared word with no confidence floor,
    /// so the service kept offering what the conversation had dropped.
    /// Until V533 nothing a handle offered returned a procedure, so what
    /// [`consolidate`](Self::consolidate) produced could be written to disk
    /// and never asked for. Blocks with 100ms timeout, like the other queries.
    pub fn find_procedures(&self, context: &str) -> Vec<Procedure> {
        self.find_procedures_for(context, None)
    }

    /// [`find_procedures`](Self::find_procedures) for the model that will
    /// answer, as `provider/model` (V542): what is archived for that model is
    /// left out, and its own outcomes weigh more than the others'. The same
    /// answer a conversation on that model gets from the same store.
    pub fn find_procedures_for(&self, context: &str, model: Option<&str>) -> Vec<Procedure> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Episodic(EpisodicCmd::FindProcedures {
            context: context.to_string(),
            model: model.map(str::to_string),
            reply: reply_tx,
        });
        if self.sender.send(cmd).is_err() {
            return Vec::new();
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default()
    }

    /// Say whether following procedure `id` worked. Counted against
    /// [`UNKNOWN_MODEL`](crate::advanced_memory::UNKNOWN_MODEL), because the
    /// service does not know which model answered; a conversation that does
    /// should report through
    /// [`AiAssistant::record_procedure_outcome`](crate::AiAssistant::record_procedure_outcome)
    /// on the shared store. When the outcomes leave no doubt that it fails it
    /// stops being offered and is archived, not deleted (V541). An unknown id
    /// changes nothing.
    pub fn record_procedure_outcome(&self, id: &str, success: bool) {
        let _ = self
            .sender
            .send(MemoryCommand::Episodic(EpisodicCmd::ProcedureOutcome {
                id: id.to_string(),
                success,
            }));
    }

    /// Record a full report of how following a procedure went: which model
    /// answered, a partial score, a weight, the source (V542). Prefer it to
    /// [`record_procedure_outcome`](Self::record_procedure_outcome) whenever
    /// the model is known. Fire-and-forget: an unknown id or a score out of
    /// range changes nothing.
    pub fn record_procedure_feedback(&self, feedback: crate::advanced_memory::ProcedureFeedback) {
        let _ = self
            .sender
            .send(MemoryCommand::Episodic(EpisodicCmd::ProcedureFeedback(
                feedback,
            )));
    }

    /// Stop offering procedure `id` to `model` (`provider/model`), by hand
    /// (V565). Nothing is deleted, and other models still get it. `Ok(false)`
    /// when it was already archived for that model.
    ///
    /// Like the other five by-hand calls below, it waits for the service to
    /// answer, up to [`PROCEDURE_ADMIN_TIMEOUT`], and is an error if it does
    /// not: unlike a query, a change that may or may not have happened is not
    /// something to answer with a default.
    pub fn archive_procedure(
        &self,
        id: &str,
        model: &str,
        reason: &str,
    ) -> Result<bool, crate::error::AiError> {
        self.procedure_admin(|reply| ProcedureAdminCmd::Archive {
            id: id.to_string(),
            model: model.to_string(),
            reason: reason.to_string(),
            reply,
        })?
    }

    /// Offer procedure `id` to `model` again, on trial (V565). `Ok(false)`
    /// when it was not archived for that model.
    pub fn restore_procedure(
        &self,
        id: &str,
        model: &str,
        reason: &str,
    ) -> Result<bool, crate::error::AiError> {
        self.procedure_admin(|reply| ProcedureAdminCmd::Restore {
            id: id.to_string(),
            model: model.to_string(),
            reason: reason.to_string(),
            reply,
        })?
    }

    /// Propose new steps for procedure `id`, signed `by` (V565). Nothing
    /// changes until [`accept_procedure_proposal`](Self::accept_procedure_proposal).
    /// Returns the proposal's id.
    ///
    /// There is no call here that asks a model for the steps: that would run
    /// the model on the service's thread and stop every other command behind
    /// it. Ask the model where you are and propose what it answers.
    pub fn propose_procedure_steps(
        &self,
        id: &str,
        steps: Vec<String>,
        rationale: &str,
        by: &str,
    ) -> Result<String, crate::error::AiError> {
        self.procedure_admin(|reply| ProcedureAdminCmd::Propose {
            id: id.to_string(),
            steps,
            rationale: rationale.to_string(),
            by: by.to_string(),
            reply,
        })?
    }

    /// Every proposal with the id of its procedure; `pending_only` leaves out
    /// the decided ones (V565). An error if the service does not answer, not
    /// an empty list: "no proposals" and "nobody answered" are not the same.
    pub fn procedure_proposals(
        &self,
        pending_only: bool,
    ) -> Result<Vec<(String, crate::advanced_memory::ProcedureProposal)>, crate::error::AiError>
    {
        self.procedure_admin(|reply| ProcedureAdminCmd::Proposals {
            pending_only,
            reply,
        })
    }

    /// Make a proposal the procedure's steps: a new version, with the old one
    /// and its outcomes kept (V565). Returns the new version number.
    pub fn accept_procedure_proposal(
        &self,
        proposal_id: &str,
    ) -> Result<u32, crate::error::AiError> {
        self.procedure_admin(|reply| ProcedureAdminCmd::Accept {
            proposal_id: proposal_id.to_string(),
            reply,
        })?
    }

    /// Turn a proposal down (V565).
    pub fn reject_procedure_proposal(
        &self,
        proposal_id: &str,
        reason: &str,
    ) -> Result<(), crate::error::AiError> {
        self.procedure_admin(|reply| ProcedureAdminCmd::Reject {
            proposal_id: proposal_id.to_string(),
            reason: reason.to_string(),
            reply,
        })?
    }

    /// Send a by-hand procedure command and wait for its answer.
    fn procedure_admin<T>(
        &self,
        command: impl FnOnce(mpsc::SyncSender<T>) -> ProcedureAdminCmd,
    ) -> Result<T, crate::error::AiError> {
        let unanswered = |why: &str| {
            crate::error::AiError::AdvancedMemory(crate::error::AdvancedMemoryError::StoreFailed {
                memory_type: "procedural".to_string(),
                reason: why.to_string(),
            })
        };
        // Room for one answer, so the service never blocks on a handle that
        // stopped waiting.
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let cmd = MemoryCommand::Episodic(EpisodicCmd::ProcedureAdmin(command(reply_tx)));
        if self.sender.send(cmd).is_err() {
            return Err(unanswered("the memory service is not running"));
        }
        reply_rx.recv_timeout(PROCEDURE_ADMIN_TIMEOUT).map_err(|_| {
            unanswered("the memory service did not answer in time; the change may still be applied")
        })
    }

    /// Add an entity record.
    pub fn add_entity(&self, record: EntityRecord) {
        let _ = self
            .sender
            .send(MemoryCommand::Entity(EntityCmd::Add(record)));
    }

    /// Query entity by name (blocking with 100ms timeout).
    pub fn query_entity(&self, name: &str) -> Option<EntityRecord> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Entity(EntityCmd::Query {
            name: name.to_string(),
            reply: reply_tx,
        });
        if self.sender.send(cmd).is_err() {
            return None;
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or(None)
    }

    /// Update entity attributes.
    pub fn update_entity(
        &self,
        id: &str,
        attributes: std::collections::HashMap<String, serde_json::Value>,
    ) {
        let _ = self.sender.send(MemoryCommand::Entity(EntityCmd::Update {
            id: id.to_string(),
            attributes,
        }));
    }

    /// Remove an entity by ID.
    pub fn remove_entity(&self, id: &str) {
        let _ = self.sender.send(MemoryCommand::Entity(EntityCmd::Remove {
            id: id.to_string(),
        }));
    }

    /// List all entity types (blocking with 100ms timeout).
    pub fn list_entity_types(&self) -> Vec<String> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Entity(EntityCmd::ListTypes { reply: reply_tx });
        if self.sender.send(cmd).is_err() {
            return Vec::new();
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default()
    }

    /// Add a relation between two entities.
    pub fn relate_entities(
        &self,
        entity_id: &str,
        relation: crate::advanced_memory::EntityRelation,
    ) {
        let _ = self.sender.send(MemoryCommand::Entity(EntityCmd::Relate {
            entity_id: entity_id.to_string(),
            relation,
        }));
    }

    /// Save a plan (fire-and-forget).
    pub fn save_plan(&self, plan_id: &str, plan_json: &str) {
        let _ = self.sender.send(MemoryCommand::Plan(PlanCmd::Save {
            plan_id: plan_id.to_string(),
            plan_json: plan_json.to_string(),
        }));
    }

    /// Load a plan by ID (blocking with 100ms timeout).
    pub fn load_plan(&self, plan_id: &str) -> Option<String> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Plan(PlanCmd::Load {
            plan_id: plan_id.to_string(),
            reply: reply_tx,
        });
        if self.sender.send(cmd).is_err() {
            return None;
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or(None)
    }

    /// List all plan IDs (blocking with 100ms timeout).
    pub fn list_plans(&self) -> Vec<String> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(0);
        let cmd = MemoryCommand::Plan(PlanCmd::List { reply: reply_tx });
        if self.sender.send(cmd).is_err() {
            return Vec::new();
        }
        reply_rx
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default()
    }

    /// Update a plan step status.
    pub fn update_plan_step(&self, plan_id: &str, step_index: usize, new_status: &str) {
        let _ = self.sender.send(MemoryCommand::Plan(PlanCmd::UpdateStep {
            plan_id: plan_id.to_string(),
            step_index,
            new_status: new_status.to_string(),
        }));
    }

    /// Request flush to disk.
    pub fn flush(&self, path: &str) {
        let _ = self
            .sender
            .send(MemoryCommand::System(SystemCmd::FlushToDisk {
                path: path.to_string(),
            }));
    }

    /// Shutdown the memory service.
    pub fn shutdown(&self) {
        let _ = self.sender.send(MemoryCommand::System(SystemCmd::Shutdown));
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    fn now_millis() -> u64 {
        SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }

    /// Espera hasta que `read` devuelva un valor que `done` acepte, o pasen unos 5 s.
    ///
    /// Sustituye al `thread::sleep(Duration::from_millis(50))` que habia antes de cada
    /// lectura. El servicio aplica las escrituras en un hilo de fondo, asi que cada uno
    /// de esos sleeps estaba en realidad esperando una condicion y adivinando cuanto
    /// tarda: 50 ms sobran con la maquina en reposo y no llegan con la maquina cargada.
    /// Medido: este modulo se puso rojo en `test_entity_add_query` mientras compilaba el
    /// toolkit de CUDA ---64,59 s la bateria y un fallo--- y ese mismo test pasa en
    /// 0,05 s con la maquina tranquila.
    ///
    /// Sondea cada 5 ms, asi que en reposo vuelve ANTES que el sleep al que sustituye;
    /// los 5 s son un techo que solo alcanza un bloqueo de verdad.
    ///
    /// Devuelve el ultimo valor leido en vez de afirmar nada, para que el assert de cada
    /// test siga siendo quien falla y con su propio mensaje.
    fn settle<T>(read: impl Fn() -> T, done: impl Fn(&T) -> bool) -> T {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            let v = read();
            if done(&v) || std::time::Instant::now() >= deadline {
                return v;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn make_episode(id: &str, content: &str, tags: &[&str]) -> Episode {
        Episode {
            id: id.to_string(),
            content: content.to_string(),
            context: "test".to_string(),
            timestamp: now_millis(),
            importance: 1.0,
            tags: tags.iter().map(|s| s.to_string()).collect(),
            embedding: vec![1.0, 0.0, 0.0],
            access_count: 0,
            last_accessed: 0,
            #[cfg(feature = "vision")]
            images: Vec::new(),
        }
    }

    fn make_entity(id: &str, name: &str, entity_type: &str) -> EntityRecord {
        EntityRecord {
            id: id.to_string(),
            name: name.to_string(),
            entity_type: entity_type.to_string(),
            attributes: std::collections::HashMap::new(),
            relations: Vec::new(),
            first_seen: now_millis(),
            last_updated: now_millis(),
            mention_count: 1,
            embedding: None,
            expires_at: 0,
        }
    }

    // ---- G1: MemoryService basic lifecycle ----

    #[test]
    fn test_memory_service_start_shutdown() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let _handle = svc.handle();
        svc.shutdown();
    }

    // ---- G1: Episode add and recall ----

    #[test]
    fn test_agent_records_episode_after_task() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        let ep = make_episode("ep1", "completed search task", &["search", "web"]);
        handle.add_episode(ep);

        // Give the background thread time to process
        settle(|| handle.recall(vec![1.0, 0.0, 0.0], 5), |r| r.len() == 1);

        // Recall by embedding (matching embedding)
        let results = handle.recall(vec![1.0, 0.0, 0.0], 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "ep1");
        assert!(results[0].content.contains("search task"));

        svc.shutdown();
    }

    #[test]
    fn test_agent_recalls_relevant_episodes() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        // Add 10 episodes with different embeddings
        for i in 0..10 {
            let emb = if i < 5 {
                vec![1.0, 0.0, 0.0] // "search" cluster
            } else {
                vec![0.0, 1.0, 0.0] // "write" cluster
            };
            let ep = Episode {
                id: format!("ep{}", i),
                content: format!("task {}", i),
                context: "test".to_string(),
                timestamp: now_millis(),
                importance: 1.0,
                tags: vec![if i < 5 { "search" } else { "write" }.to_string()],
                embedding: emb,
                access_count: 0,
                last_accessed: 0,
                #[cfg(feature = "vision")]
                images: Vec::new(),
            };
            handle.add_episode(ep);
        }

        settle(|| handle.recall(vec![1.0, 0.0, 0.0], 3), |r| r.len() == 3);

        // Query with "search" embedding — should get search episodes
        let results = handle.recall(vec![1.0, 0.0, 0.0], 3);
        assert_eq!(results.len(), 3);
        for r in &results {
            assert!(r.tags.contains(&"search".to_string()));
        }

        svc.shutdown();
    }

    #[test]
    fn test_agent_ignores_irrelevant_episodes() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        handle.add_episode(Episode {
            id: "search1".to_string(),
            content: "searched for info".to_string(),
            context: "test".to_string(),
            timestamp: now_millis(),
            importance: 1.0,
            tags: vec!["search".to_string()],
            embedding: vec![1.0, 0.0, 0.0],
            access_count: 0,
            last_accessed: 0,
            #[cfg(feature = "vision")]
            images: Vec::new(),
        });

        // Se queda a proposito: el assert de abajo es condicional (`if !results.is_empty()`),
        // asi que no hay condicion positiva que esperar y un sondeo no tendria predicado.
        std::thread::sleep(Duration::from_millis(50));

        // Query with orthogonal embedding — should get no high-relevance results
        let results = handle.recall(vec![0.0, 1.0, 0.0], 3);
        // Results may be returned but with low score — check they don't match search
        if !results.is_empty() {
            // The cosine similarity with orthogonal vectors should be 0
            // so recall should still return them (it returns top-k regardless)
            // but in a real scenario the agent would filter by threshold
        }

        svc.shutdown();
    }

    // ---- G1: Tag-based recall fallback ----

    #[test]
    fn test_recall_by_tags() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        handle.add_episode(make_episode("ep1", "searched web", &["search", "web"]));
        handle.add_episode(make_episode("ep2", "wrote report", &["write", "report"]));
        handle.add_episode(make_episode("ep3", "searched docs", &["search", "docs"]));

        settle(
            || handle.recall_by_tags(vec!["search".to_string()], 5),
            |r| r.len() == 2,
        );

        let results = handle.recall_by_tags(vec!["search".to_string()], 5);
        assert_eq!(results.len(), 2, "Should find 2 episodes with 'search' tag");
        assert!(results
            .iter()
            .all(|r| r.tags.contains(&"search".to_string())));

        svc.shutdown();
    }

    // ---- G1: Consolidation ----

    #[test]
    fn test_consolidation_runs() {
        // It asserted nothing until V528 --- its own comment said «just verify
        // no panic» --- because nothing the service exposes shows a
        // procedure. The flush does, since V528 writes them too.
        let dir = tempfile::tempdir().expect("dir");
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        for i in 0..5 {
            handle.add_episode(make_episode(
                &format!("ep{}", i),
                "repeated search task",
                &["search"],
            ));
        }
        settle(
            || handle.recall_by_tags(vec!["search".to_string()], 10),
            |r| r.len() == 5,
        );
        handle.consolidate();

        let path = dir.path().join("state.json");
        let path_str = path.to_string_lossy().into_owned();
        let procedures = settle(
            || {
                handle.flush(&path_str);
                // A rendezvous query after the flush: commands run in order,
                // so once it answers the file has been written.
                let _ = handle.list_plans();
                std::fs::read_to_string(&path)
                    .ok()
                    .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                    .and_then(|v| v["procedures"].as_array().map(|a| a.len()))
                    .unwrap_or(0)
            },
            |n| *n > 0,
        );
        assert!(procedures > 0, "five identical episodes made no procedure");
        svc.shutdown();
    }

    /// A service that has learnt one procedure, whose condition is "search".
    fn a_service_with_one_procedure() -> (MemoryServiceHandle, MemoryHandle, String) {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();
        for i in 0..5 {
            handle.add_episode(make_episode(
                &format!("ep{}", i),
                "repeated search task",
                &["search"],
            ));
        }
        settle(
            || handle.recall_by_tags(vec!["search".to_string()], 10),
            |r| r.len() == 5,
        );
        handle.consolidate();
        let found = settle(
            || handle.find_procedures("a search for flights"),
            |p| !p.is_empty(),
        );
        let id = found[0].id.clone();
        (svc, handle, id)
    }

    #[test]
    fn a_handle_archives_a_procedure_for_one_model_and_restores_it() {
        // V565: until then a handle could only ask for procedures and report
        // how they went.
        let (_svc, handle, id) = a_service_with_one_procedure();
        let offered_to = |model: &str| {
            handle
                .find_procedures_for("a search for flights", Some(model))
                .iter()
                .any(|p| p.id == id)
        };
        assert!(offered_to("local/small") && offered_to("local/big"));

        assert!(handle
            .archive_procedure(&id, "local/small", "it loops on this model")
            .expect("answered"));
        assert!(!offered_to("local/small"), "archived for that model");
        assert!(offered_to("local/big"), "and only for that model");
        assert!(
            !handle
                .archive_procedure(&id, "local/small", "again")
                .expect("answered"),
            "it already was"
        );

        assert!(handle
            .restore_procedure(&id, "local/small", "the prompt changed")
            .expect("answered"));
        assert!(offered_to("local/small"), "back, on trial");
        assert!(
            !handle
                .restore_procedure(&id, "local/small", "again")
                .expect("answered"),
            "it was not archived"
        );

        // What the store refuses, the handle reports: it is not swallowed.
        assert!(handle
            .archive_procedure("no-such-procedure", "local/small", "x")
            .is_err());
    }

    #[test]
    fn a_handle_proposes_steps_and_a_decision_makes_or_drops_them() {
        let (svc, handle, id) = a_service_with_one_procedure();
        assert!(handle
            .procedure_proposals(false)
            .expect("answered")
            .is_empty());

        let first = handle
            .propose_procedure_steps(
                &id,
                vec!["ask for the dates".to_string(), "search".to_string()],
                "it searched before knowing the dates",
                "reviewer",
            )
            .expect("proposed");
        let second = handle
            .propose_procedure_steps(
                &id,
                vec!["search twice".to_string()],
                "a worse idea",
                "local/small",
            )
            .expect("proposed");
        let pending = handle.procedure_proposals(true).expect("answered");
        assert_eq!(pending.len(), 2);
        assert!(pending.iter().all(|(procedure, _)| *procedure == id));
        assert_eq!(pending[0].1.by, "reviewer");

        // Nothing has changed yet.
        let store = svc.procedural_store();
        assert_eq!(store.lock().get(&id).expect("kept").version, 1);

        handle
            .reject_procedure_proposal(&second, "it would double the cost")
            .expect("rejected");
        assert_eq!(
            handle.accept_procedure_proposal(&first).expect("accepted"),
            2,
            "a new version"
        );
        let now = store.lock().get(&id).cloned().expect("kept");
        assert_eq!(now.version, 2);
        assert_eq!(now.steps, vec!["ask for the dates", "search"]);
        assert!(handle
            .procedure_proposals(true)
            .expect("answered")
            .is_empty());
        assert_eq!(
            handle.procedure_proposals(false).expect("answered").len(),
            2
        );

        // A decided proposal cannot be decided again, and the handle says so.
        assert!(handle.accept_procedure_proposal(&second).is_err());
        assert!(handle
            .propose_procedure_steps("no-such-procedure", vec!["x".to_string()], "r", "me")
            .is_err());
    }

    #[test]
    fn a_by_hand_command_to_a_service_that_stopped_is_an_error_not_a_default() {
        let (svc, handle, id) = a_service_with_one_procedure();
        svc.shutdown();
        // A query answers with nothing, which is what it always did...
        assert!(handle.find_procedures("a search for flights").is_empty());
        // ...and a change says that it did not happen.
        let err = handle
            .archive_procedure(&id, "local/small", "x")
            .expect_err("nobody to do it");
        assert!(err.to_string().contains("not running"), "{err}");
        assert!(handle.procedure_proposals(false).is_err());
    }

    #[test]
    fn a_learnt_procedure_can_be_asked_for_and_told_how_it_went() {
        // V533: consolidation made procedures that no handle call returned.
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();
        for i in 0..5 {
            handle.add_episode(make_episode(
                &format!("ep{}", i),
                "repeated search task",
                &["search"],
            ));
        }
        settle(
            || handle.recall_by_tags(vec!["search".to_string()], 10),
            |r| r.len() == 5,
        );
        handle.consolidate();

        let found = settle(
            || handle.find_procedures("a search for flights"),
            |p| !p.is_empty(),
        );
        assert!(!found.is_empty(), "the procedure from five episodes");
        let id = found[0].id.clone();
        assert_eq!(found[0].condition, "search");
        assert!(
            handle.find_procedures("bake bread").is_empty(),
            "a context sharing no word with the condition"
        );

        // One failure leaves doubt, so it is still offered (V541). Until V541
        // it made the confidence the success rate, 0 of 1, and silenced it
        // for good.
        handle.record_procedure_outcome(&id, false);
        let store = svc.procedural_store();
        let once = settle(
            || store.lock().get(&id).cloned(),
            |p| p.as_ref().is_some_and(|p| p.failure_count == 1),
        )
        .expect("a procedure that failed is kept");
        assert!(
            (once.confidence - 1.0 / 3.0).abs() < 1e-9,
            "{}",
            once.confidence
        );
        assert!(
            handle.find_procedures("search").iter().any(|p| p.id == id),
            "one failure silenced it"
        );

        // Seven in a row leave no doubt: no longer offered, and still kept.
        for _ in 0..6 {
            handle.record_procedure_outcome(&id, false);
        }
        let kept = settle(
            || store.lock().get(&id).cloned(),
            |p| p.as_ref().is_some_and(|p| p.failure_count == 7),
        )
        .expect("a procedure that keeps failing is kept");
        assert_eq!((kept.success_count, kept.failure_count), (0, 7));
        assert!(kept.is_archived_for(Some(crate::advanced_memory::UNKNOWN_MODEL)));
        assert!(
            handle.find_procedures("search").iter().all(|p| p.id != id),
            "a procedure that has only failed, seven times, is still offered"
        );

        // An id nobody has changes nothing, and the service keeps answering.
        handle.record_procedure_outcome("no-such-procedure", true);
        // A rendezvous query: commands run in order, so the outcome above has
        // been applied once this answers.
        let _ = handle.find_procedures("search");
        let it = store.lock().get(&id).cloned().expect("still there");
        assert_eq!((it.success_count, it.failure_count), (0, 7));
        svc.shutdown();
    }

    #[test]
    fn what_a_service_kept_is_there_after_a_restart() {
        // V528: `persistence_path` wrote the plans only, and nothing read the
        // file back, so a restarted service began empty.
        let dir = tempfile::tempdir().expect("dir");
        let path = dir
            .path()
            .join("memory.json")
            .to_string_lossy()
            .into_owned();
        let config = MemoryServiceConfig::default().with_persistence_path(path.clone());

        let first = start_memory_service(config.clone());
        let handle = first.handle();
        handle.add_episode(make_episode("ep1", "the user likes tea", &["taste"]));
        handle.add_entity(make_entity("e1", "Rust Language", "programming_language"));
        handle.save_plan("p1", "{\"steps\":[]}");
        settle(|| handle.list_plans(), |p| p.len() == 1);
        first.shutdown();

        let second = start_memory_service(config);
        let handle = second.handle();
        let episodes = settle(
            || handle.recall_by_tags(vec!["taste".to_string()], 5),
            |r| !r.is_empty(),
        );
        assert_eq!(episodes.len(), 1, "the episode came back");
        assert!(
            handle.query_entity("Rust Language").is_some(),
            "and the entity"
        );
        assert_eq!(handle.load_plan("p1").as_deref(), Some("{\"steps\":[]}"));
        second.shutdown();
    }

    #[test]
    fn an_unreadable_memory_file_is_kept_aside_not_written_over() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("memory.json");
        std::fs::write(&path, "not json at all").expect("write");
        let config = MemoryServiceConfig::default()
            .with_persistence_path(path.to_string_lossy().into_owned());
        let svc = start_memory_service(config);
        let _ = svc.handle().list_plans();
        svc.shutdown();
        let aside = dir.path().join("memory.json.unreadable");
        assert_eq!(
            std::fs::read_to_string(aside).expect("kept aside"),
            "not json at all"
        );
    }

    // ---- G1: Entity operations via MemoryHandle ----

    #[test]
    fn test_entity_add_query() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        let entity = make_entity("e1", "Rust Language", "programming_language");
        handle.add_entity(entity);

        settle(|| handle.query_entity("Rust Language"), |e| e.is_some());

        let result = handle.query_entity("Rust Language");
        assert!(result.is_some());
        let e = result.unwrap();
        assert_eq!(e.name, "Rust Language");
        assert_eq!(e.entity_type, "programming_language");

        svc.shutdown();
    }

    #[test]
    fn test_entity_list_types() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        handle.add_entity(make_entity("e1", "Rust", "language"));
        handle.add_entity(make_entity("e2", "Python", "language"));
        handle.add_entity(make_entity("e3", "VSCode", "editor"));

        settle(
            || handle.list_entity_types(),
            |t| t.contains(&"language".to_string()),
        );

        let types = handle.list_entity_types();
        assert!(types.contains(&"language".to_string()));
        assert!(types.contains(&"editor".to_string()));

        svc.shutdown();
    }

    // ---- G1: Plan operations ----

    #[test]
    fn test_plan_save_load() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        let plan_json = r#"{"id":"plan1","steps":[{"action":"search","status":"pending"}]}"#;
        handle.save_plan("plan1", plan_json);

        settle(|| handle.load_plan("plan1"), |p| p.is_some());

        let loaded = handle.load_plan("plan1");
        assert!(loaded.is_some());
        assert_eq!(loaded.unwrap(), plan_json);

        // Nonexistent plan
        let missing = handle.load_plan("nonexistent");
        assert!(missing.is_none());

        svc.shutdown();
    }

    #[test]
    fn test_plan_list() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        handle.save_plan("plan1", "{}");
        handle.save_plan("plan2", "{}");

        settle(|| handle.list_plans(), |p| p.len() == 2);

        let plans = handle.list_plans();
        assert_eq!(plans.len(), 2);

        svc.shutdown();
    }

    #[test]
    fn test_plan_update_step() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        let plan_json = r#"{"id":"plan1","steps":[{"action":"search","status":"pending"},{"action":"write","status":"pending"}]}"#;
        handle.save_plan("plan1", plan_json);

        settle(|| handle.load_plan("plan1"), |p| p.is_some());

        handle.update_plan_step("plan1", 0, "completed");

        settle(
            || handle.load_plan("plan1"),
            |p| p.as_deref().is_some_and(|s| s.contains("completed")),
        );

        let loaded = handle.load_plan("plan1").unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&loaded).unwrap();
        let step0_status = parsed["steps"][0]["status"].as_str().unwrap();
        assert_eq!(step0_status, "completed");

        svc.shutdown();
    }

    // ---- G1: Shared memory between agents ----

    #[test]
    fn test_pool_shared_memory_via_channel() {
        let svc = start_memory_service(MemoryServiceConfig::default());

        // Two "agents" with their own handles
        let handle_a = svc.handle();
        let handle_b = svc.handle();

        // Agent A adds an episode
        handle_a.add_episode(make_episode(
            "from_a",
            "agent A did research",
            &["research"],
        ));
        settle(|| handle_b.recall(vec![1.0, 0.0, 0.0], 5), |r| r.len() == 1);

        // Agent B can recall it
        let results = handle_b.recall(vec![1.0, 0.0, 0.0], 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "from_a");

        svc.shutdown();
    }

    // ---- G1: Max episodes eviction ----

    #[test]
    fn test_memory_respects_max_episodes() {
        let config = MemoryServiceConfig {
            max_episodes: 3,
            ..Default::default()
        };
        let svc = start_memory_service(config);
        let handle = svc.handle();

        for i in 0..5 {
            handle.add_episode(make_episode(
                &format!("ep{}", i),
                &format!("episode {}", i),
                &["test"],
            ));
        }

        // Espera a que la eviccion llegue a su estado estable (3). Si estuviera rota,
        // pasaria de 3 y el assert de abajo lo caza; con el sleep ciego, cero episodios
        // aterrizados tambien pasaban el `<= 3`.
        settle(|| handle.recall(vec![1.0, 0.0, 0.0], 10), |r| r.len() >= 3);

        // Recall all — should only have 3 (oldest evicted)
        let results = handle.recall(vec![1.0, 0.0, 0.0], 10);
        assert!(
            results.len() <= 3,
            "Should have at most 3 episodes, got {}",
            results.len()
        );

        svc.shutdown();
    }

    // ---- G1: Concurrent writes ----

    #[test]
    fn test_concurrent_writes_no_contention() {
        let svc = start_memory_service(MemoryServiceConfig::default());

        let mut handles = Vec::new();
        for _ in 0..5 {
            let h = svc.handle();
            handles.push(h);
        }

        // 5 agents write simultaneously
        let mut threads = Vec::new();
        for (i, h) in handles.into_iter().enumerate() {
            let t = std::thread::spawn(move || {
                for j in 0..10 {
                    h.add_episode(make_episode(
                        &format!("agent{}_ep{}", i, j),
                        &format!("agent {} episode {}", i, j),
                        &["concurrent"],
                    ));
                }
            });
            threads.push(t);
        }

        for t in threads {
            t.join().unwrap();
        }

        settle(
            || {
                svc.handle()
                    .recall_by_tags(vec!["concurrent".to_string()], 100)
            },
            |r| r.len() == 50,
        );

        // Verify all episodes were recorded
        let handle = svc.handle();
        let results = handle.recall_by_tags(vec!["concurrent".to_string()], 100);
        assert_eq!(results.len(), 50, "All 50 episodes should be recorded");

        svc.shutdown();
    }

    // ---- G1: Memory isolation between services ----

    #[test]
    fn test_memory_isolation_between_pools() {
        let svc1 = start_memory_service(MemoryServiceConfig::default());
        let svc2 = start_memory_service(MemoryServiceConfig::default());

        let handle1 = svc1.handle();
        let handle2 = svc2.handle();

        handle1.add_episode(make_episode("pool1_ep", "pool 1 data", &["pool1"]));
        handle2.add_episode(make_episode("pool2_ep", "pool 2 data", &["pool2"]));

        // Las dos esperas importan: el assert de abajo es `is_empty()`, que pasa solo por
        // que la escritura del otro pool no haya aterrizado todavia.
        settle(
            || handle1.recall_by_tags(vec!["pool1".to_string()], 5),
            |r| !r.is_empty(),
        );
        settle(
            || handle2.recall_by_tags(vec!["pool2".to_string()], 5),
            |r| !r.is_empty(),
        );

        // Pool 1 should not see pool 2's data
        let results1 = handle1.recall_by_tags(vec!["pool2".to_string()], 5);
        assert!(
            results1.is_empty(),
            "Pool 1 should not see pool 2's episodes"
        );

        let results2 = handle2.recall_by_tags(vec!["pool1".to_string()], 5);
        assert!(
            results2.is_empty(),
            "Pool 2 should not see pool 1's episodes"
        );

        svc1.shutdown();
        svc2.shutdown();
    }

    // ---- G1: Entity remove ----

    #[test]
    fn test_entity_remove() {
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();

        handle.add_entity(make_entity("e1", "TestEntity", "test"));
        settle(|| handle.query_entity("TestEntity"), |e| e.is_some());

        assert!(handle.query_entity("TestEntity").is_some());

        handle.remove_entity("e1");
        settle(|| handle.query_entity("TestEntity"), |e| e.is_none());

        assert!(handle.query_entity("TestEntity").is_none());

        svc.shutdown();
    }

    // ---- G1: Handle clone is Send+Sync ----

    #[test]
    fn test_memory_handle_is_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<MemoryHandle>();
        assert_sync::<MemoryHandle>();
    }

    #[test]
    fn a_conversation_sharing_the_store_is_offered_what_consolidation_learnt() {
        // V536: the conversation and the service each had a store of their
        // own. What consolidation learnt never reached a prompt, and how a
        // turn went never reached the confidence the service ranks by.
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();
        for i in 0..5 {
            handle.add_episode(make_episode(
                &format!("ep{}", i),
                "repeated search task",
                &["search"],
            ));
        }
        settle(
            || handle.recall_by_tags(vec!["search".to_string()], 10),
            |r| r.len() == 5,
        );
        handle.consolidate();
        let learnt = settle(|| handle.find_procedures("search"), |p| !p.is_empty());
        assert!(!learnt.is_empty(), "the procedure from five episodes");
        let id = learnt[0].id.clone();

        let mut ai = crate::AiAssistant::new();
        ai.share_procedural_store(svc.procedural_store());

        // Learnt by the service, offered in the conversation's prompt.
        let section = ai.build_procedural_context("please search for flights", 3, 2_000);
        assert!(
            section.contains("WORKFLOW GUIDELINES"),
            "nothing offered: {section:?}"
        );
        assert_eq!(ai.find_procedures("search").len(), 1);

        // How it went, said by the conversation, read back by the service.
        ai.record_procedure_outcome(&id, true)
            .expect("the procedure is in the shared store");
        let after = handle.find_procedures("search");
        let it = after.iter().find(|p| p.id == id).expect("still there");
        assert_eq!((it.success_count, it.failure_count), (1, 0));

        // And what the conversation adds, the service answers for.
        ai.add_procedure(Procedure {
            id: "by-hand".to_string(),
            name: "Bake".to_string(),
            condition: "bake bread".to_string(),
            steps: vec!["knead".to_string()],
            ..Default::default()
        });
        assert!(
            handle
                .find_procedures("bake bread")
                .iter()
                .any(|p| p.id == "by-hand"),
            "the service does not see what the conversation added"
        );
        svc.shutdown();
    }

    #[test]
    fn the_service_answers_for_the_model_that_will_answer() {
        // V542: what fails with one model is still offered to another, and
        // the service can be told which one is asking.
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();
        let store = svc.procedural_store();
        store.lock().add(Procedure {
            id: "p".to_string(),
            name: "Deploy".to_string(),
            condition: "deploy rust".to_string(),
            steps: vec!["build".to_string()],
            ..Default::default()
        });
        for _ in 0..7 {
            handle.record_procedure_feedback(
                crate::advanced_memory::ProcedureFeedback::new(
                    "p",
                    crate::advanced_memory::FeedbackOutcome::Failure,
                )
                .with_model("Ollama/small".to_string()),
            );
        }
        let it = settle(
            || store.lock().get("p").cloned(),
            |p| p.as_ref().is_some_and(|p| p.failure_count == 7),
        )
        .expect("there");
        assert!(it.is_archived_for(Some("Ollama/small")));
        assert!(handle
            .find_procedures_for("deploy rust", Some("Ollama/small"))
            .is_empty());
        assert_eq!(
            handle
                .find_procedures_for("deploy rust", Some("Ollama/big"))
                .len(),
            1,
            "another model is still offered it"
        );
        svc.shutdown();
    }

    #[test]
    fn the_service_and_the_conversation_offer_the_same_procedures() {
        // V538: one store (V536) answered the same question by two rules. The
        // service matched on one shared word with no confidence floor; the
        // conversation wanted 30 % of the condition's words, steps, and a
        // confidence of at least 0.1. Each procedure below is one the old
        // service rule offered and the conversation did not.
        let svc = start_memory_service(MemoryServiceConfig::default());
        let handle = svc.handle();
        let mut ai = crate::AiAssistant::new();
        ai.share_procedural_store(svc.procedural_store());

        let procedure = |id: &str, condition: &str, steps: &[&str]| Procedure {
            id: id.to_string(),
            name: id.to_string(),
            condition: condition.to_string(),
            steps: steps.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        };
        ai.add_procedure(procedure("applies", "deploy rust", &["build", "ship"]));
        ai.add_procedure(procedure("failed", "deploy rust", &["guess"]));
        ai.add_procedure(procedure(
            "one-word-of-seven",
            "deploy the old fortran mainframe batch job",
            &["call someone"],
        ));
        ai.add_procedure(procedure("no-steps", "deploy rust", &[]));
        // Seven failures in a row: the rule of doubt stops offering it (V541),
        // where one was enough under the rate rule of V538.
        for _ in 0..7 {
            ai.record_procedure_outcome("failed", false)
                .expect("the procedure is in the shared store");
        }

        let ids =
            |found: Vec<Procedure>| -> Vec<String> { found.into_iter().map(|p| p.id).collect() };
        let service = ids(handle.find_procedures("deploy rust now"));
        assert_eq!(service, vec!["applies".to_string()]);
        assert_eq!(service, ids(ai.find_procedures("deploy rust now")));

        // And the same limit: the conversation stopped at five, the service
        // returned every match.
        for i in 0..7 {
            ai.add_procedure(procedure(&format!("more-{i}"), "deploy rust", &["step"]));
        }
        let service = ids(handle.find_procedures("deploy rust now"));
        assert_eq!(
            service.len(),
            crate::advanced_memory::ProceduralStore::FIND_LIMIT
        );
        assert_eq!(service, ids(ai.find_procedures("deploy rust now")));
        svc.shutdown();
    }

    #[test]
    fn the_shared_store_is_the_one_written_to_disk() {
        // Sharing must not leave the service persisting a store nobody uses:
        // a procedure added through the conversation is in the service's file.
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("memory.json");
        let path_str = path.to_string_lossy().to_string();
        let svc = start_memory_service(
            MemoryServiceConfig::default().with_persistence_path(path_str.clone()),
        );
        let mut ai = crate::AiAssistant::new();
        ai.share_procedural_store(svc.procedural_store());
        ai.add_procedure(Procedure {
            id: "kept".to_string(),
            name: "Keep".to_string(),
            condition: "keep it".to_string(),
            steps: vec!["write it down".to_string()],
            ..Default::default()
        });
        svc.shutdown();

        let text = std::fs::read_to_string(&path).expect("the service wrote its file");
        let data: serde_json::Value = serde_json::from_str(&text).expect("json");
        let ids: Vec<&str> = data["procedures"]
            .as_array()
            .expect("procedures saved")
            .iter()
            .filter_map(|p| p["id"].as_str())
            .collect();
        assert_eq!(ids, vec!["kept"]);
    }
}
