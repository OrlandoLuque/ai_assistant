//! Distributed agents --- which machine does which task, and handing them out
//!
//! [`DistributedAgentManager`] keeps, **in this process**, the nodes there are, the tasks
//! submitted, who has each and what came of it, plus map-reduce jobs: a list of map tasks
//! and a reduce over their results.
//!
//! [`run_over`](DistributedAgentManager::run_over) hands the queued ones out to the peers
//! of a [`NetworkNode`] that have an [`AgentHost`](crate::AgentHost), and ends when none is
//! left. Each machine runs its own agents and says who may ask for them. Without it this is
//! a ledger: whoever uses it carries the tasks and their results.
//!
//! - **A task may be done twice.** One whose node goes quiet goes to another, and the first
//!   may have done it. A result that arrives for a task that went back to the queue does
//!   not count.
//! - **The ledger is not shared** nor saved: if this process ends, it is lost.

use crate::distributed::{AgentTaskState, NodeId, NodeMessage};
use crate::distributed_network::NetworkNode;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// =============================================================================
// Types
// =============================================================================

/// Information about an agent node in the distributed network.
#[derive(Debug)]
pub struct AgentNodeInfo {
    pub node_id: NodeId,
    /// The agents it runs, by name.
    pub profiles: Vec<String>,
    pub status: String,
    pub current_task: Option<String>,
    pub load: f64,
    pub last_heartbeat: u64,
}

/// A task submitted for distributed execution.
#[derive(Debug)]
pub struct DistributedTask {
    pub id: String,
    pub description: String,
    pub profile: String,
    pub priority: u32,
    pub assigned_node: Option<NodeId>,
    pub status: TaskDistributionStatus,
    pub created_at: u64,
    pub started_at: Option<u64>,
    pub completed_at: Option<u64>,
    pub result: Option<String>,
    /// Always empty: no way to submit a task takes images, and they are not sent.
    #[cfg(feature = "vision")]
    pub image_inputs: Vec<crate::vision::ImageRef>,
}

/// Status of a distributed task.
#[derive(Debug)]
#[non_exhaustive]
pub enum TaskDistributionStatus {
    Queued,
    Assigned,
    Running,
    Completed,
    Failed(String),
    Cancelled,
}

/// A map-reduce style job that fans out work to multiple agents and then
/// reduces the collected results with a single agent.
#[derive(Debug)]
pub struct MapReduceAgentJob {
    pub id: String,
    pub map_tasks: Vec<String>,
    pub map_profile: String,
    pub reduce_prompt: String,
    pub reduce_profile: String,
    pub status: MapReduceStatus,
    pub map_results: HashMap<String, String>,
    pub reduce_result: Option<String>,
    /// Always empty, like [`DistributedTask::image_inputs`].
    #[cfg(feature = "vision")]
    pub image_inputs: Vec<crate::vision::ImageRef>,
}

impl MapReduceAgentJob {
    /// Two tasks with the same text are one, with one result.
    fn is_mapped(&self) -> bool {
        let mut tasks = self.map_tasks.iter();
        tasks.all(|task| self.map_results.contains_key(task))
    }
}

/// Status of a map-reduce agent job.
#[derive(Debug)]
#[non_exhaustive]
pub enum MapReduceStatus {
    Pending,
    Mapping,
    Reducing,
    Completed,
    Failed(String),
}

// =============================================================================
// Helpers
// =============================================================================

/// Return current wall-clock time in milliseconds since UNIX epoch.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Convert a `NodeId` to a hex string suitable for use as a `HashMap` key.
fn node_hex(id: &NodeId) -> String {
    id.to_hex()
}

// =============================================================================
// DistributedAgentManager
// =============================================================================

/// Manages distributed agent tasks, worker nodes, and map-reduce jobs.
#[derive(Debug)]
pub struct DistributedAgentManager {
    local_node_id: NodeId,
    tasks: HashMap<String, DistributedTask>,
    nodes: HashMap<String, AgentNodeInfo>,
    mr_jobs: HashMap<String, MapReduceAgentJob>,
    /// The tasks that are part of a job: which job, and which of its map tasks. The
    /// reduce has none.
    parts: HashMap<String, (String, Option<String>)>,
    next_task_id: u64,
    next_mr_id: u64,
}

impl DistributedAgentManager {
    /// Create a new manager for the given local node.
    pub fn new(local_node_id: NodeId) -> Self {
        Self {
            local_node_id,
            tasks: HashMap::new(),
            nodes: HashMap::new(),
            mr_jobs: HashMap::new(),
            parts: HashMap::new(),
            next_task_id: 0,
            next_mr_id: 0,
        }
    }

    // -------------------------------------------------------------------------
    // Task management
    // -------------------------------------------------------------------------

    /// Submit a new task and return its unique id.
    pub fn submit_task(&mut self, description: &str, profile: &str, priority: u32) -> String {
        self.next_task_id += 1;
        let id = format!("task-{}", self.next_task_id);
        let task = DistributedTask {
            id: id.clone(),
            description: description.to_string(),
            profile: profile.to_string(),
            priority,
            assigned_node: None,
            status: TaskDistributionStatus::Queued,
            created_at: now_ms(),
            started_at: None,
            completed_at: None,
            result: None,
            #[cfg(feature = "vision")]
            image_inputs: Vec::new(),
        };
        self.tasks.insert(id.clone(), task);
        id
    }

    /// Cancel a queued or assigned task. Returns `true` if the task was found
    /// and successfully cancelled.
    pub fn cancel_task(&mut self, task_id: &str) -> bool {
        if let Some(task) = self.tasks.get_mut(task_id) {
            match task.status {
                TaskDistributionStatus::Queued | TaskDistributionStatus::Assigned => {
                    task.status = TaskDistributionStatus::Cancelled;
                    task.completed_at = Some(now_ms());
                    self.release(task_id);
                    true
                }
                _ => false,
            }
        } else {
            false
        }
    }

    /// Look up a task by id.
    pub fn get_task(&self, task_id: &str) -> Option<&DistributedTask> {
        self.tasks.get(task_id)
    }

    /// Return all tasks.
    pub fn list_tasks(&self) -> Vec<&DistributedTask> {
        self.tasks.values().collect()
    }

    /// Return tasks that are still queued.
    pub fn pending_tasks(&self) -> Vec<&DistributedTask> {
        self.tasks
            .values()
            .filter(|t| matches!(t.status, TaskDistributionStatus::Queued))
            .collect()
    }

    /// Return tasks that have completed successfully.
    pub fn completed_tasks(&self) -> Vec<&DistributedTask> {
        self.tasks
            .values()
            .filter(|t| matches!(t.status, TaskDistributionStatus::Completed))
            .collect()
    }

    // -------------------------------------------------------------------------
    // Task claiming (worker nodes)
    // -------------------------------------------------------------------------

    /// Claim for the given node the queued task of its profiles with the highest
    /// priority and, among equals, the one submitted first. `None` if there is
    /// none, or if the node is not [registered](Self::register_node).
    ///
    /// Until V729 it gave any task to anybody.
    pub fn claim_task(&mut self, node_id: &NodeId) -> Option<&mut DistributedTask> {
        let node = self.nodes.get_mut(&node_hex(node_id))?;
        let submitted = |t: &DistributedTask| -> Option<u64> {
            t.id.strip_prefix("task-").and_then(|n| n.parse().ok())
        };
        let task = self
            .tasks
            .values_mut()
            .filter(|t| matches!(t.status, TaskDistributionStatus::Queued))
            .filter(|t| node.profiles.contains(&t.profile))
            .max_by_key(|t| (t.priority, std::cmp::Reverse(submitted(t))))?;
        task.status = TaskDistributionStatus::Assigned;
        task.assigned_node = Some(*node_id);
        task.started_at = Some(now_ms());
        node.current_task = Some(task.id.clone());
        node.last_heartbeat = now_ms();
        Some(task)
    }

    /// Put back in the queue the tasks of the nodes from which nothing has been
    /// heard for `timeout_ms`, and of the ones that are not registered. Returns
    /// their ids. A node that comes back later cannot finish a task that is no
    /// longer assigned.
    pub fn requeue_stale(&mut self, timeout_ms: u64) -> Vec<String> {
        let now = now_ms();
        let mut freed = Vec::new();
        for task in self.tasks.values_mut() {
            let (TaskDistributionStatus::Assigned | TaskDistributionStatus::Running, Some(id)) =
                (&task.status, &task.assigned_node)
            else {
                continue;
            };
            let node = self.nodes.get_mut(&node_hex(id));
            if let Some(node) = node {
                if now.saturating_sub(node.last_heartbeat) <= timeout_ms {
                    continue;
                }
                node.current_task = None;
            }
            task.status = TaskDistributionStatus::Queued;
            task.assigned_node = None;
            task.started_at = None;
            freed.push(task.id.clone());
        }
        freed.sort();
        freed
    }

    /// The node that had `task_id` is free.
    fn release(&mut self, task_id: &str) {
        for node in self.nodes.values_mut() {
            if node.current_task.as_deref() == Some(task_id) {
                node.current_task = None;
            }
        }
    }

    /// Mark a task as completed with the given result string.
    pub fn complete_task(&mut self, task_id: &str, result: &str) -> bool {
        if let Some(task) = self.tasks.get_mut(task_id) {
            match task.status {
                TaskDistributionStatus::Assigned | TaskDistributionStatus::Running => {
                    task.status = TaskDistributionStatus::Completed;
                    task.completed_at = Some(now_ms());
                    task.result = Some(result.to_string());
                    self.release(task_id);
                    true
                }
                _ => false,
            }
        } else {
            false
        }
    }

    /// Mark a task as failed with the given error message.
    pub fn fail_task(&mut self, task_id: &str, error: &str) -> bool {
        if let Some(task) = self.tasks.get_mut(task_id) {
            match task.status {
                TaskDistributionStatus::Assigned | TaskDistributionStatus::Running => {
                    task.status = TaskDistributionStatus::Failed(error.to_string());
                    task.completed_at = Some(now_ms());
                    self.release(task_id);
                    true
                }
                _ => false,
            }
        } else {
            false
        }
    }

    // -------------------------------------------------------------------------
    // Node management
    // -------------------------------------------------------------------------

    /// Register (or update) an agent node.
    pub fn register_node(&mut self, info: AgentNodeInfo) {
        let key = node_hex(&info.node_id);
        self.nodes.insert(key, info);
    }

    /// Refresh the heartbeat timestamp for a node to `now`.
    pub fn update_heartbeat(&mut self, node_id: &NodeId) {
        let key = node_hex(node_id);
        if let Some(info) = self.nodes.get_mut(&key) {
            info.last_heartbeat = now_ms();
        }
    }

    /// Look up a node by its id.
    pub fn get_node(&self, node_id: &NodeId) -> Option<&AgentNodeInfo> {
        let key = node_hex(node_id);
        self.nodes.get(&key)
    }

    /// Return nodes whose status is not `"offline"`.
    pub fn active_nodes(&self) -> Vec<&AgentNodeInfo> {
        self.nodes
            .values()
            .filter(|n| n.status != "offline")
            .collect()
    }

    /// Return nodes whose last heartbeat is older than `timeout_ms` milliseconds.
    pub fn stale_nodes(&self, timeout_ms: u64) -> Vec<&AgentNodeInfo> {
        let now = now_ms();
        self.nodes
            .values()
            .filter(|n| now.saturating_sub(n.last_heartbeat) > timeout_ms)
            .collect()
    }

    // -------------------------------------------------------------------------
    // MapReduce
    // -------------------------------------------------------------------------

    /// Submit a new map-reduce agent job and return its id.
    pub fn submit_map_reduce(
        &mut self,
        map_tasks: Vec<String>,
        map_profile: &str,
        reduce_prompt: &str,
        reduce_profile: &str,
    ) -> String {
        self.next_mr_id += 1;
        let id = format!("mr-{}", self.next_mr_id);
        let job = MapReduceAgentJob {
            id: id.clone(),
            map_tasks,
            map_profile: map_profile.to_string(),
            reduce_prompt: reduce_prompt.to_string(),
            reduce_profile: reduce_profile.to_string(),
            status: MapReduceStatus::Pending,
            map_results: HashMap::new(),
            reduce_result: None,
            #[cfg(feature = "vision")]
            image_inputs: Vec::new(),
        };
        self.mr_jobs.insert(id.clone(), job);
        id
    }

    /// Record a result for one map task inside a map-reduce job.
    /// If all map tasks now have results the job status transitions to `Reducing`.
    /// Returns `true` if the result was recorded.
    ///
    /// `false` for a `task_desc` that is not one of the job's map tasks
    /// (V554). Until then any string was accepted, and since the job moved to
    /// `Reducing` on a count, results for tasks nobody asked for could finish
    /// the map phase with the real ones still missing.
    pub fn record_map_result(&mut self, job_id: &str, task_desc: &str, result: &str) -> bool {
        if let Some(job) = self.mr_jobs.get_mut(job_id) {
            if !job.map_tasks.iter().any(|t| t == task_desc) {
                return false;
            }
            // Only accept results while still in Pending or Mapping phase.
            match job.status {
                MapReduceStatus::Pending => {
                    job.status = MapReduceStatus::Mapping;
                }
                MapReduceStatus::Mapping => {}
                _ => return false,
            }

            job.map_results
                .insert(task_desc.to_string(), result.to_string());

            // Transition to Reducing once every map task has a result.
            if job.is_mapped() {
                job.status = MapReduceStatus::Reducing;
            }
            true
        } else {
            false
        }
    }

    /// Check whether all map tasks in a job have produced results.
    pub fn is_map_phase_complete(&self, job_id: &str) -> bool {
        if let Some(job) = self.mr_jobs.get(job_id) {
            job.is_mapped()
        } else {
            false
        }
    }

    /// Store the reduce result and mark the job as completed.
    ///
    /// `false` unless the job is in `Reducing`, that is, unless every map
    /// task has its result (V554). Until then a job could be completed from
    /// any state, including with no map result at all.
    pub fn complete_reduce(&mut self, job_id: &str, result: &str) -> bool {
        if let Some(job) = self.mr_jobs.get_mut(job_id) {
            if !matches!(job.status, MapReduceStatus::Reducing) {
                return false;
            }
            job.reduce_result = Some(result.to_string());
            job.status = MapReduceStatus::Completed;
            true
        } else {
            false
        }
    }

    /// Look up a map-reduce job by id.
    pub fn get_mr_job(&self, job_id: &str) -> Option<&MapReduceAgentJob> {
        self.mr_jobs.get(job_id)
    }

    // -------------------------------------------------------------------------
    // Stats
    // -------------------------------------------------------------------------

    /// Total number of tasks (all statuses).
    /// Get the local node ID.
    pub fn local_node_id(&self) -> &NodeId {
        &self.local_node_id
    }

    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }

    /// Total number of registered nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of tasks currently in `Assigned` or `Running` state.
    pub fn active_task_count(&self) -> usize {
        self.tasks
            .values()
            .filter(|t| {
                matches!(
                    t.status,
                    TaskDistributionStatus::Assigned | TaskDistributionStatus::Running
                )
            })
            .count()
    }
}

// =============================================================================
// Handing the tasks out
// =============================================================================

/// How [`DistributedAgentManager::run_over`] hands the tasks out.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SharePlan {
    /// How long all of it may take.
    pub time_limit: Duration,
    /// How often the nodes are asked how their tasks are.
    pub ask_every: Duration,
    /// How long a node may be quiet before its task goes to another.
    pub silence: Duration,
    /// How many nodes may go quiet with the same task. Then it has failed: it may be what
    /// brings them down.
    pub max_tries: u32,
    /// Set it to `true` from anywhere to stop.
    pub stop: Option<Arc<AtomicBool>>,
}

with_setters!(SharePlan {
    with_time_limit -> time_limit: Duration,
    with_ask_every -> ask_every: Duration,
    with_silence -> silence: Duration,
    with_max_tries -> max_tries: u32,
    with_stop -> stop: Option<Arc<AtomicBool>>,
});

impl Default for SharePlan {
    fn default() -> Self {
        Self {
            time_limit: Duration::from_secs(60 * 60),
            ask_every: Duration::from_millis(500),
            silence: Duration::from_secs(60),
            max_tries: 3,
            stop: None,
        }
    }
}

/// A task that is in another machine.
struct Away {
    node: NodeId,
    /// What it is called there.
    name: String,
    heard: Instant,
}

/// What [`DistributedAgentManager::run_over`] knows while it lasts.
struct Round<'a> {
    node: &'a NetworkNode,
    plan: &'a SharePlan,
    /// Makes the names of its tasks different from those of any other run.
    tag: String,
    /// The nodes that have said which agents they run.
    known: HashSet<NodeId>,
    away: HashMap<String, Away>,
    /// How many times each task has been sent.
    tries: HashMap<String, u32>,
}

impl DistributedAgentManager {
    /// Hands the queued tasks out to the peers of `node`, one at a time to each, and waits
    /// for their results. A task goes to a node that says that it runs its profile for us.
    /// The parts of the map-reduce jobs go the same way, and the results of the map tasks
    /// are added to the text of the reduce.
    ///
    /// It ends when nothing is left, and what came of each task is in
    /// [`get_task`](Self::get_task): that one has failed is not an error here. A task that
    /// no node runs has failed too. It is an error that there are no peers, or that the
    /// time ends or somebody stops it with tasks to do: these stay in the queue, for
    /// another call.
    ///
    /// The results are written by models of other machines: they are something to read, not
    /// something to obey.
    pub fn run_over(&mut self, node: &NetworkNode, plan: &SharePlan) -> Result<(), String> {
        let until = Instant::now() + plan.time_limit;
        let mut round = Round {
            node,
            plan,
            tag: crate::unique_name::tag_at(crate::unique_name::now_nanos()),
            known: HashSet::new(),
            away: HashMap::new(),
            tries: HashMap::new(),
        };
        let mut with_peers = None;
        loop {
            self.advance_jobs();
            if round.away.is_empty() && self.pending_tasks().is_empty() {
                return Ok(());
            }
            let peers: Vec<NodeId> = node.peers().into_iter().map(|(id, _, _)| id).collect();
            if !peers.is_empty() {
                with_peers = Some(Instant::now());
            }
            let alone = with_peers.is_none_or(|last| last.elapsed() > plan.silence);
            let stopped = plan.stop.as_ref().is_some_and(|s| s.load(Ordering::SeqCst));
            let why = if alone {
                "there are no other nodes"
            } else if stopped {
                "it was stopped"
            } else if Instant::now() >= until {
                "there is no time left"
            } else {
                let moved = self.ask_around(&mut round, &peers);
                self.fail_what_nobody_runs(&round, &peers);
                if !moved {
                    std::thread::sleep(plan.ask_every);
                }
                continue;
            };
            self.bring_back(round);
            let left = self.pending_tasks().len();
            return Err(format!("{why}, and {left} tasks are not done"));
        }
    }

    /// Asks each node what there is to ask it, all at once, and notes what they say.
    /// `true` if there may be something more to do right now.
    fn ask_around(&mut self, round: &mut Round, peers: &[NodeId]) -> bool {
        let mut questions: Vec<(NodeId, Option<String>, NodeMessage)> = Vec::new();
        for (task_id, away) in &round.away {
            let ask = NodeMessage::AgentTaskAsk {
                task_id: away.name.clone(),
            };
            questions.push((away.node, Some(task_id.clone()), ask));
        }
        for peer in peers {
            if !round.known.contains(peer) {
                questions.push((*peer, None, NodeMessage::AgentProfilesAsk));
                continue;
            }
            let free = self
                .get_node(peer)
                .is_some_and(|node| node.current_task.is_none());
            let Some(task) = free.then(|| self.claim_task(peer)).flatten() else {
                continue;
            };
            let tries = round.tries.entry(task.id.clone()).or_default();
            *tries += 1;
            let name = format!("{}-{}-{tries}", round.tag, task.id);
            let offer = NodeMessage::AgentTask {
                task_id: name.clone(),
                profile: task.profile.clone(),
                prompt: task.description.clone(),
            };
            questions.push((*peer, Some(task.id.clone()), offer));
            let away = Away {
                node: *peer,
                name,
                heard: Instant::now(),
            };
            round.away.insert(task.id.clone(), away);
        }
        let node = round.node;
        let answers: Vec<_> = std::thread::scope(|scope| {
            let asked: Vec<_> = questions
                .into_iter()
                .map(|(peer, task, question)| {
                    let offer = matches!(question, NodeMessage::AgentTask { .. });
                    let answer = scope.spawn(move || node.request(&peer, question));
                    (peer, task, offer, answer)
                })
                .collect();
            let failed = |_| Err("the question panicked".to_string());
            asked
                .into_iter()
                .map(|(peer, task, offer, answer)| {
                    (peer, task, offer, answer.join().unwrap_or_else(failed))
                })
                .collect()
        });
        let mut moved = false;
        for (peer, task, offer, answer) in answers {
            moved |= match task {
                None => self.meet(round, peer, answer),
                Some(task) => self.note(round, &task, offer, answer),
            };
        }
        moved
    }

    /// What a node says that it runs for us.
    fn meet(
        &mut self,
        round: &mut Round,
        peer: NodeId,
        answer: Result<NodeMessage, String>,
    ) -> bool {
        let profiles = match answer {
            Ok(NodeMessage::AgentProfiles { profiles }) => profiles,
            // It does not run agents for anybody
            Ok(_) => Vec::new(),
            Err(e) => {
                log::debug!("node {peer} does not say which agents it runs: {e}");
                return false;
            }
        };
        round.known.insert(peer);
        self.register_node(AgentNodeInfo {
            node_id: peer,
            profiles,
            status: "idle".to_string(),
            current_task: None,
            load: 0.0,
            last_heartbeat: now_ms(),
        });
        true
    }

    /// How a task is, as its node says. `offer` is that it has just been sent.
    fn note(
        &mut self,
        round: &mut Round,
        task_id: &str,
        offer: bool,
        answer: Result<NodeMessage, String>,
    ) -> bool {
        let Some(away) = round.away.get_mut(task_id) else {
            return false;
        };
        let peer = away.node;
        let state = match answer {
            Ok(NodeMessage::AgentTaskAnswer { state, .. }) => state,
            Ok(_) => AgentTaskState::Refused("it does not run agents".to_string()),
            // An offer without an answer may have been taken: that node is not asked to do
            // anything more until it speaks
            Err(e) if offer || away.heard.elapsed() > round.plan.silence => {
                log::warn!("node {peer} has gone quiet with the task {task_id}: {e}");
                round.known.remove(&peer);
                self.try_again(round, task_id, &format!("the node {peer} went quiet"));
                return false;
            }
            Err(_) => return false,
        };
        away.heard = Instant::now();
        self.update_heartbeat(&peer);
        match state {
            AgentTaskState::Running => {
                if let Some(task) = self.tasks.get_mut(task_id) {
                    task.status = TaskDistributionStatus::Running;
                }
                return false;
            }
            AgentTaskState::Done(result) => self.complete_task(task_id, &result),
            AgentTaskState::Failed(why) => self.fail_task(task_id, &why),
            AgentTaskState::Refused(why) => {
                self.fail_task(task_id, &format!("the node {peer} refuses it: {why}"))
            }
            AgentTaskState::Busy => {
                // It was not even started there
                if let Some(tries) = round.tries.get_mut(task_id) {
                    *tries = tries.saturating_sub(1);
                }
                self.put_back(task_id);
                round.away.remove(task_id);
                return false;
            }
            AgentTaskState::Unknown => {
                let why = format!("the node {peer} no longer knows of it");
                return self.try_again(round, task_id, &why);
            }
        };
        round.away.remove(task_id);
        true
    }

    /// The task goes back to the queue, or has failed if it has done so too many times.
    fn try_again(&mut self, round: &mut Round, task_id: &str, why: &str) -> bool {
        round.away.remove(task_id);
        let tries = round.tries.get(task_id).copied().unwrap_or(0);
        if tries >= round.plan.max_tries {
            return self.fail_task(
                task_id,
                &format!("{why}, and it has been sent {tries} times"),
            );
        }
        self.put_back(task_id);
        true
    }

    fn put_back(&mut self, task_id: &str) {
        self.release(task_id);
        if let Some(task) = self.tasks.get_mut(task_id) {
            task.status = TaskDistributionStatus::Queued;
            task.assigned_node = None;
            task.started_at = None;
        }
    }

    /// When all the nodes have spoken, what none of them runs will not be done.
    fn fail_what_nobody_runs(&mut self, round: &Round, peers: &[NodeId]) {
        if !peers.iter().all(|peer| round.known.contains(peer)) {
            return;
        }
        let run: HashSet<&String> = peers
            .iter()
            .filter_map(|peer| self.nodes.get(&node_hex(peer)))
            .flat_map(|node| &node.profiles)
            .collect();
        for task in self.tasks.values_mut() {
            let queued = matches!(task.status, TaskDistributionStatus::Queued);
            if queued && !run.contains(&task.profile) {
                let why = format!("no node runs the agent '{}' for this one", task.profile);
                task.status = TaskDistributionStatus::Failed(why);
                task.completed_at = Some(now_ms());
            }
        }
    }

    /// It is over: nobody has to go on with what is out.
    fn bring_back(&mut self, round: Round) {
        let node = round.node;
        std::thread::scope(|scope| {
            for away in round.away.values() {
                let cancel = NodeMessage::AgentTaskCancel {
                    task_id: away.name.clone(),
                };
                scope.spawn(move || node.request(&away.node, cancel));
            }
        });
        for task_id in round.away.keys() {
            self.put_back(task_id);
        }
    }

    /// Makes the tasks that the map-reduce jobs need now, and gives each job the results of
    /// its own.
    fn advance_jobs(&mut self) {
        let ended: Vec<(String, Result<String, String>)> = self
            .parts
            .keys()
            .filter_map(|id| {
                let task = self.tasks.get(id)?;
                let result = match &task.status {
                    TaskDistributionStatus::Completed => Ok(task.result.clone()?),
                    TaskDistributionStatus::Failed(why) => Err(why.clone()),
                    TaskDistributionStatus::Cancelled => Err("it was cancelled".to_string()),
                    _ => return None,
                };
                Some((id.clone(), result))
            })
            .collect();
        for (id, result) in ended {
            let Some((job, part)) = self.parts.remove(&id) else {
                continue;
            };
            match (result, part) {
                (Ok(result), Some(part)) => {
                    self.record_map_result(&job, &part, &result);
                }
                (Ok(result), None) => {
                    self.complete_reduce(&job, &result);
                }
                (Err(why), _) => self.fail_job(&job, format!("its task {id} failed: {why}")),
            }
        }
        let mut to_do = Vec::new();
        for job in self.mr_jobs.values_mut() {
            match job.status {
                MapReduceStatus::Pending | MapReduceStatus::Mapping if job.map_tasks.is_empty() => {
                    job.status = MapReduceStatus::Failed("it has no map tasks".to_string());
                }
                MapReduceStatus::Pending | MapReduceStatus::Mapping => {
                    for text in &job.map_tasks {
                        let part = (job.id.clone(), Some(text.clone()));
                        if !job.map_results.contains_key(text) {
                            to_do.push((part, text.clone(), job.map_profile.clone()));
                        }
                    }
                }
                MapReduceStatus::Reducing => {
                    let mut text = job.reduce_prompt.clone();
                    let mut seen = HashSet::new();
                    for task in job.map_tasks.iter().filter(|task| seen.insert(*task)) {
                        let result = job.map_results.get(task).map_or("", String::as_str);
                        text.push_str(&format!("\n\n## {task}\n{result}"));
                    }
                    to_do.push(((job.id.clone(), None), text, job.reduce_profile.clone()));
                }
                MapReduceStatus::Completed | MapReduceStatus::Failed(_) => {}
            }
        }
        for (part, text, profile) in to_do {
            if !self.parts.values().any(|known| *known == part) {
                let id = self.submit_task(&text, &profile, 0);
                self.parts.insert(id, part);
            }
        }
    }

    /// The job has failed, and what was left of it is not needed.
    fn fail_job(&mut self, job_id: &str, why: String) {
        if let Some(job) = self.mr_jobs.get_mut(job_id) {
            job.status = MapReduceStatus::Failed(why);
        }
        let left: Vec<String> = self
            .parts
            .iter()
            .filter(|(_, (job, _))| job == job_id)
            .map(|(task, _)| task.clone())
            .collect();
        for task in left {
            self.parts.remove(&task);
            if self
                .get_task(&task)
                .is_some_and(|t| matches!(t.status, TaskDistributionStatus::Queued))
            {
                self.cancel_task(&task);
            }
        }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_manager() -> DistributedAgentManager {
        DistributedAgentManager::new(NodeId::from_string("local"))
    }

    /// Registers the node `name` for the tasks of `profile`.
    fn a_node(mgr: &mut DistributedAgentManager, name: &str, profile: &str) -> NodeId {
        let node_id = NodeId::from_string(name);
        mgr.register_node(AgentNodeInfo {
            node_id,
            profiles: vec![profile.to_string()],
            status: "idle".to_string(),
            current_task: None,
            load: 0.0,
            last_heartbeat: now_ms(),
        });
        node_id
    }

    #[test]
    fn a_node_gets_the_tasks_of_its_profile_and_loses_them_if_it_goes_quiet() {
        let mut mgr = make_manager();
        let code = mgr.submit_task("fix the bug", "coder", 1);
        let first = mgr.submit_task("read this", "reader", 5);
        for n in 0..20 {
            mgr.submit_task(&format!("read {n}"), "reader", 5);
        }
        assert!(mgr.claim_task(&NodeId::from_string("nobody")).is_none());
        let coder = a_node(&mut mgr, "c", "coder");
        let reader = a_node(&mut mgr, "r", "reader");
        // The other profile has more priority, and it is not for this node.
        assert_eq!(mgr.claim_task(&coder).unwrap().id, code);
        assert!(mgr.claim_task(&coder).is_none());
        assert_eq!(mgr.claim_task(&reader).unwrap().id, first);
        assert_eq!(
            mgr.get_node(&reader).unwrap().current_task,
            Some(first.clone())
        );
        assert!(mgr.complete_task(&first, "read"));
        assert_eq!(mgr.get_node(&reader).unwrap().current_task, None);

        assert!(mgr.requeue_stale(60_000).is_empty());
        mgr.nodes.get_mut(&node_hex(&coder)).unwrap().last_heartbeat = 1000;
        assert_eq!(mgr.requeue_stale(60_000), std::slice::from_ref(&code));
        assert!(!mgr.complete_task(&code, "too late"));
        assert_eq!(mgr.claim_task(&coder).unwrap().id, code);
    }

    // 1. test_submit_task
    #[test]
    fn test_submit_task() {
        let mut mgr = make_manager();
        let id = mgr.submit_task("Summarize document", "researcher", 5);
        assert!(!id.is_empty());

        let pending = mgr.pending_tasks();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].description, "Summarize document");
    }

    // 2. test_claim_task
    #[test]
    fn test_claim_task() {
        let mut mgr = make_manager();
        mgr.submit_task("Do work", "worker", 1);

        let worker = a_node(&mut mgr, "worker-1", "worker");
        let task = mgr.claim_task(&worker).unwrap();
        assert!(matches!(task.status, TaskDistributionStatus::Assigned));
        assert_eq!(task.assigned_node.unwrap(), worker);
        assert!(task.started_at.is_some());
    }

    // 3. test_claim_highest_priority
    #[test]
    fn test_claim_highest_priority() {
        let mut mgr = make_manager();
        mgr.submit_task("low", "worker", 1);
        mgr.submit_task("high", "worker", 10);
        mgr.submit_task("medium", "worker", 5);

        let worker = a_node(&mut mgr, "w", "worker");
        let task = mgr.claim_task(&worker).unwrap();
        assert_eq!(task.description, "high");
        assert_eq!(task.priority, 10);
    }

    // 4. test_complete_task
    #[test]
    fn test_complete_task() {
        let mut mgr = make_manager();
        let id = mgr.submit_task("Analyze data", "analyst", 3);

        let worker = a_node(&mut mgr, "w", "analyst");
        mgr.claim_task(&worker);

        assert!(mgr.complete_task(&id, "analysis done"));
        let task = mgr.get_task(&id).unwrap();
        assert!(matches!(task.status, TaskDistributionStatus::Completed));
        assert_eq!(task.result.as_deref(), Some("analysis done"));
        assert!(task.completed_at.is_some());
    }

    // 5. test_fail_task
    #[test]
    fn test_fail_task() {
        let mut mgr = make_manager();
        let id = mgr.submit_task("Risky job", "agent", 2);

        let worker = a_node(&mut mgr, "w", "agent");
        mgr.claim_task(&worker);

        assert!(mgr.fail_task(&id, "timeout"));
        let task = mgr.get_task(&id).unwrap();
        match &task.status {
            TaskDistributionStatus::Failed(e) => assert_eq!(e, "timeout"),
            _ => panic!("expected Failed status"),
        }
    }

    // 6. test_cancel_task
    #[test]
    fn test_cancel_task() {
        let mut mgr = make_manager();
        let id = mgr.submit_task("Cancel me", "worker", 1);
        assert!(mgr.cancel_task(&id));

        let task = mgr.get_task(&id).unwrap();
        assert!(matches!(task.status, TaskDistributionStatus::Cancelled));
    }

    // 7. test_register_node
    #[test]
    fn test_register_node() {
        let mut mgr = make_manager();
        let nid = NodeId::from_string("node-alpha");
        mgr.register_node(AgentNodeInfo {
            node_id: nid,
            profiles: vec!["researcher".to_string()],
            status: "idle".to_string(),
            current_task: None,
            load: 0.0,
            last_heartbeat: now_ms(),
        });

        let node = mgr.get_node(&nid).unwrap();
        assert_eq!(node.profiles, ["researcher"]);
        assert_eq!(node.status, "idle");
    }

    // 8. test_stale_nodes
    #[test]
    fn test_stale_nodes() {
        let mut mgr = make_manager();
        let nid = NodeId::from_string("old-node");
        // Heartbeat far in the past.
        mgr.register_node(AgentNodeInfo {
            node_id: nid,
            profiles: vec!["worker".to_string()],
            status: "idle".to_string(),
            current_task: None,
            load: 0.1,
            last_heartbeat: 1000, // very old
        });

        let stale = mgr.stale_nodes(5000);
        assert_eq!(stale.len(), 1);
        assert_eq!(stale[0].node_id, nid);
    }

    // 9. test_map_reduce_submit
    #[test]
    fn test_map_reduce_submit() {
        let mut mgr = make_manager();
        let id = mgr.submit_map_reduce(
            vec!["chunk-1".into(), "chunk-2".into()],
            "mapper",
            "Combine results",
            "reducer",
        );
        assert!(!id.is_empty());

        let job = mgr.get_mr_job(&id).unwrap();
        assert_eq!(job.map_tasks.len(), 2);
        assert!(matches!(job.status, MapReduceStatus::Pending));
    }

    // 10. test_map_reduce_results
    #[test]
    fn test_map_reduce_results() {
        let mut mgr = make_manager();
        let id = mgr.submit_map_reduce(vec!["a".into(), "b".into()], "mapper", "reduce", "reducer");

        assert!(!mgr.is_map_phase_complete(&id));

        assert!(mgr.record_map_result(&id, "a", "result-a"));
        assert!(!mgr.is_map_phase_complete(&id));

        assert!(mgr.record_map_result(&id, "b", "result-b"));
        assert!(mgr.is_map_phase_complete(&id));

        let job = mgr.get_mr_job(&id).unwrap();
        assert!(matches!(job.status, MapReduceStatus::Reducing));
    }

    #[test]
    fn a_map_result_for_a_task_the_job_does_not_have_is_refused() {
        let mut mgr = make_manager();
        let id = mgr.submit_map_reduce(vec!["a".into(), "b".into()], "mapper", "reduce", "reducer");
        assert!(!mgr.record_map_result(&id, "not-a-task", "x"));
        assert!(!mgr.record_map_result(&id, "also-not", "y"));
        let job = mgr.get_mr_job(&id).unwrap();
        assert!(job.map_results.is_empty());
        assert!(
            matches!(job.status, MapReduceStatus::Pending),
            "two strangers do not finish a two-task map phase"
        );
    }

    #[test]
    fn a_job_is_not_reduced_before_its_map_phase_is_complete() {
        let mut mgr = make_manager();
        let id = mgr.submit_map_reduce(vec!["a".into(), "b".into()], "mapper", "reduce", "reducer");
        assert!(!mgr.complete_reduce(&id, "too early"), "nothing mapped");
        mgr.record_map_result(&id, "a", "result-a");
        assert!(!mgr.complete_reduce(&id, "still early"), "one of two");
        assert!(mgr.get_mr_job(&id).unwrap().reduce_result.is_none());
        mgr.record_map_result(&id, "b", "result-b");
        assert!(mgr.complete_reduce(&id, "now"));
        assert!(!mgr.complete_reduce(&id, "twice"), "already completed");
    }

    // 11. test_map_reduce_reduce
    #[test]
    fn test_map_reduce_reduce() {
        let mut mgr = make_manager();
        let id = mgr.submit_map_reduce(vec!["x".into()], "mapper", "combine", "reducer");

        mgr.record_map_result(&id, "x", "mapped-x");
        assert!(mgr.complete_reduce(&id, "final-result"));

        let job = mgr.get_mr_job(&id).unwrap();
        assert!(matches!(job.status, MapReduceStatus::Completed));
        assert_eq!(job.reduce_result.as_deref(), Some("final-result"));
    }

    // 12. test_task_stats
    #[test]
    fn test_task_stats() {
        let mut mgr = make_manager();
        assert_eq!(mgr.task_count(), 0);
        assert_eq!(mgr.active_task_count(), 0);

        mgr.submit_task("t1", "p", 1);
        mgr.submit_task("t2", "p", 2);
        assert_eq!(mgr.task_count(), 2);

        let worker = a_node(&mut mgr, "w", "p");
        mgr.claim_task(&worker);
        assert_eq!(mgr.active_task_count(), 1);

        // Register a node for node_count check.
        mgr.register_node(AgentNodeInfo {
            node_id: worker,
            profiles: vec!["p".to_string()],
            status: "busy".to_string(),
            current_task: None,
            load: 0.5,
            last_heartbeat: now_ms(),
        });
        assert_eq!(mgr.node_count(), 1);
    }

    // 13. test_list_tasks_all
    #[test]
    fn test_list_tasks_all() {
        let mut mgr = make_manager();
        mgr.submit_task("alpha", "worker", 1);
        mgr.submit_task("beta", "worker", 2);
        mgr.submit_task("gamma", "worker", 3);

        let all = mgr.list_tasks();
        assert_eq!(all.len(), 3);

        let descriptions: Vec<&str> = all.iter().map(|t| t.description.as_str()).collect();
        assert!(descriptions.contains(&"alpha"));
        assert!(descriptions.contains(&"beta"));
        assert!(descriptions.contains(&"gamma"));
    }

    // 14. test_completed_tasks_filter
    #[test]
    fn test_completed_tasks_filter() {
        let mut mgr = make_manager();
        let _id1 = mgr.submit_task("task-a", "worker", 1);
        let _id2 = mgr.submit_task("task-b", "worker", 2);
        let _id3 = mgr.submit_task("task-c", "worker", 3);

        let worker = a_node(&mut mgr, "w", "worker");

        // Claim and complete task-b (highest priority among remaining queued)
        mgr.claim_task(&worker);
        // task-b has priority 2, task-c has priority 3 — claim gets highest first
        // After first claim: task-c is assigned (priority 3)
        // Complete whichever was claimed
        let claimed_id = mgr
            .list_tasks()
            .iter()
            .find(|t| matches!(t.status, TaskDistributionStatus::Assigned))
            .map(|t| t.id.clone())
            .unwrap();
        mgr.complete_task(&claimed_id, "done");

        // Claim and complete another
        mgr.claim_task(&worker);
        let claimed_id2 = mgr
            .list_tasks()
            .iter()
            .find(|t| matches!(t.status, TaskDistributionStatus::Assigned))
            .map(|t| t.id.clone())
            .unwrap();
        mgr.complete_task(&claimed_id2, "also done");

        // Two tasks completed, one still queued
        let completed = mgr.completed_tasks();
        assert_eq!(completed.len(), 2);
        for t in &completed {
            assert!(matches!(t.status, TaskDistributionStatus::Completed));
        }

        // One task still pending
        let pending = mgr.pending_tasks();
        assert_eq!(pending.len(), 1);
    }

    // 15. test_update_heartbeat
    #[test]
    fn test_update_heartbeat() {
        let mut mgr = make_manager();
        let nid = NodeId::from_string("heartbeat-node");

        // Register with an old heartbeat
        mgr.register_node(AgentNodeInfo {
            node_id: nid,
            profiles: vec!["worker".to_string()],
            status: "idle".to_string(),
            current_task: None,
            load: 0.0,
            last_heartbeat: 1000, // very old timestamp
        });

        let old_hb = mgr.get_node(&nid).unwrap().last_heartbeat;
        assert_eq!(old_hb, 1000);

        // Update heartbeat
        mgr.update_heartbeat(&nid);

        let new_hb = mgr.get_node(&nid).unwrap().last_heartbeat;
        assert!(new_hb > old_hb);
        // The new heartbeat should be a recent wall-clock value (way larger than 1000)
        assert!(new_hb > 1_000_000);
    }

    // 16. test_active_nodes
    #[test]
    fn test_active_nodes() {
        let mut mgr = make_manager();

        mgr.register_node(AgentNodeInfo {
            node_id: NodeId::from_string("online-1"),
            profiles: vec!["worker".to_string()],
            status: "idle".to_string(),
            current_task: None,
            load: 0.1,
            last_heartbeat: now_ms(),
        });
        mgr.register_node(AgentNodeInfo {
            node_id: NodeId::from_string("online-2"),
            profiles: vec!["researcher".to_string()],
            status: "busy".to_string(),
            current_task: Some("task-1".into()),
            load: 0.8,
            last_heartbeat: now_ms(),
        });
        mgr.register_node(AgentNodeInfo {
            node_id: NodeId::from_string("gone"),
            profiles: vec!["worker".to_string()],
            status: "offline".to_string(),
            current_task: None,
            load: 0.0,
            last_heartbeat: 500,
        });

        assert_eq!(mgr.node_count(), 3);

        let active = mgr.active_nodes();
        assert_eq!(active.len(), 2);
        for node in &active {
            assert_ne!(node.status, "offline");
        }
    }

    // 17. test_local_node_id
    #[test]
    fn test_local_node_id() {
        let nid = NodeId::from_string("my-node");
        let mgr = DistributedAgentManager::new(nid);
        assert_eq!(*mgr.local_node_id(), nid);
    }

    // ---- over the network ----

    use crate::agent_definition::AgentDefinitionLoader;
    use crate::agent_host::{AgentHost, AgentHostLimits};
    use crate::agent_wiring::{
        make_response_generator, make_response_generator_factory, AgentPool,
    };
    use crate::distributed_network::tests::a_cluster;

    /// A host of the agents `names`, which answer with `says` and what they were asked.
    fn hosts(
        node: &NetworkNode,
        from: &NetworkNode,
        names: &[&str],
        says: &'static str,
        takes: Duration,
    ) -> Arc<AgentHost> {
        let factory = make_response_generator_factory(move |_| {
            make_response_generator(move |messages, _| {
                std::thread::sleep(takes);
                let asked = messages.last().map(|m| m.content.clone());
                format!("{says}: {}", asked.unwrap_or_default())
            })
        });
        let mut pool = AgentPool::new(1, factory, crate::unified_tools::ToolRegistry::new());
        for name in names {
            let text = format!(r#"{{"agent": {{"name": "{name}", "role": "writer"}}}}"#);
            pool.register_definition(AgentDefinitionLoader::from_json(&text).unwrap());
        }
        AgentHost::new(pool, AgentHostLimits::default())
            .allow(from.node_id(), names.iter().copied())
            .unwrap()
            .serve(node)
    }

    fn quickly() -> SharePlan {
        SharePlan::default()
            .with_ask_every(Duration::from_millis(20))
            .with_silence(Duration::from_millis(300))
            .with_time_limit(Duration::from_secs(20))
    }

    fn why(mgr: &DistributedAgentManager, task: &str) -> String {
        match &mgr.get_task(task).unwrap().status {
            TaskDistributionStatus::Failed(why) => why.clone(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_tasks_are_done_in_the_other_machines() {
        let ([us, b, c], _dirs) = a_cluster([|c| c, |c| c, |c| c]);
        let mut mgr = DistributedAgentManager::new(us.node_id());
        mgr.submit_task("nobody is there", "reader", 1);
        let alone = mgr.run_over(&us, &quickly()).unwrap_err();
        assert!(alone.contains("no other nodes"), "{alone}");
        // It was not lost
        assert_eq!(mgr.pending_tasks().len(), 1);

        let work = Duration::from_millis(60);
        let _hosts = [
            hosts(&b, &us, &["reader"], "b", work),
            hosts(&c, &us, &["reader", "writer"], "c", work),
        ];
        us.connect(b.local_addr()).unwrap();
        us.connect(c.local_addr()).unwrap();
        for n in 0..5 {
            mgr.submit_task(&format!("read {n}"), "reader", 1);
        }
        let missing = mgr.submit_task("paint", "painter", 1);
        mgr.run_over(&us, &quickly()).unwrap();
        assert_eq!(mgr.completed_tasks().len(), 6);
        let by = |who: &str| {
            let done = mgr.completed_tasks();
            let of = |t: &&DistributedTask| t.result.as_ref().is_some_and(|r| r.starts_with(who));
            done.into_iter().filter(of).count()
        };
        assert!(by("b:") > 0 && by("c:") > 0, "{} {}", by("b:"), by("c:"));
        assert!(why(&mgr, &missing).contains("painter"));
    }

    #[test]
    fn a_machine_that_does_not_run_agents_for_us_gets_none() {
        let ([us, closed, other], _dirs) = a_cluster([|c| c, |c| c, |c| c]);
        // Without a host; and with one, for somebody else
        let _host = hosts(&other, &closed, &["reader"], "no", Duration::ZERO);
        us.connect(closed.local_addr()).unwrap();
        us.connect(other.local_addr()).unwrap();
        let mut mgr = DistributedAgentManager::new(us.node_id());
        let task = mgr.submit_task("read", "reader", 1);
        mgr.run_over(&us, &quickly()).unwrap();
        assert!(why(&mgr, &task).contains("no node runs"));
    }

    #[test]
    fn the_task_of_a_machine_that_goes_quiet_goes_to_another() {
        let ([us, lost, good], _dirs) = a_cluster([|c| c, |c| c, |c| c]);
        let slow = hosts(&lost, &us, &["reader"], "lost", Duration::from_secs(60));
        us.connect(lost.local_addr()).unwrap();
        let mut mgr = DistributedAgentManager::new(us.node_id());
        let task = mgr.submit_task("read", "reader", 1);
        std::thread::scope(|scope| {
            let run = scope.spawn(|| mgr.run_over(&us, &quickly()));
            std::thread::sleep(Duration::from_millis(500));
            let _host = hosts(&good, &us, &["reader"], "good", Duration::ZERO);
            us.connect(good.local_addr()).unwrap();
            lost.shutdown();
            run.join().unwrap().unwrap();
        });
        drop(slow);
        let result = mgr.get_task(&task).unwrap().result.clone().unwrap();
        assert!(result.starts_with("good:"), "{result}");
    }

    #[test]
    fn a_task_that_is_always_forgotten_has_failed() {
        let ([us, b], _dirs) = a_cluster([|c| c, |c| c]);
        let sent = Arc::new(std::sync::Mutex::new(Vec::new()));
        let seen = sent.clone();
        // It takes them, and then it does not know of them
        b.add_answers(move |_, asked| match asked {
            NodeMessage::AgentProfilesAsk => Some(NodeMessage::AgentProfiles {
                profiles: vec!["reader".to_string()],
            }),
            NodeMessage::AgentTask { task_id, .. } => {
                seen.lock().unwrap().push(task_id.clone());
                Some(NodeMessage::AgentTaskAnswer {
                    task_id: task_id.clone(),
                    state: AgentTaskState::Running,
                })
            }
            NodeMessage::AgentTaskAsk { task_id } => Some(NodeMessage::AgentTaskAnswer {
                task_id: task_id.clone(),
                state: AgentTaskState::Unknown,
            }),
            _ => None,
        });
        us.connect(b.local_addr()).unwrap();
        let mut mgr = DistributedAgentManager::new(us.node_id());
        let task = mgr.submit_task("read", "reader", 1);
        mgr.run_over(&us, &quickly()).unwrap();
        assert!(why(&mgr, &task).contains("3 times"));
        let sent: HashSet<String> = sent.lock().unwrap().iter().cloned().collect();
        assert_eq!(sent.len(), 3, "each time with another name");
    }

    #[test]
    fn what_is_stopped_goes_back_to_the_queue_and_is_cancelled_there() {
        let ([us, b], _dirs) = a_cluster([|c| c, |c| c]);
        let _host = hosts(&b, &us, &["reader"], "b", Duration::from_millis(300));
        us.connect(b.local_addr()).unwrap();
        let mut mgr = DistributedAgentManager::new(us.node_id());
        let task = mgr.submit_task("read", "reader", 1);
        let stop = Arc::new(AtomicBool::new(false));
        let plan = quickly().with_stop(Some(stop.clone()));
        let error = std::thread::scope(|scope| {
            let run = scope.spawn(|| mgr.run_over(&us, &plan));
            std::thread::sleep(Duration::from_millis(150));
            stop.store(true, Ordering::SeqCst);
            run.join().unwrap().unwrap_err()
        });
        assert!(error.contains("stopped"), "{error}");
        assert_eq!(mgr.pending_tasks().len(), 1);
        // The machine is free in a moment, and then it is done
        mgr.run_over(&us, &quickly()).unwrap();
        assert!(mgr.get_task(&task).unwrap().result.is_some());

        let plan = quickly().with_time_limit(Duration::ZERO);
        mgr.submit_task("read", "reader", 1);
        let error = mgr.run_over(&us, &plan).unwrap_err();
        assert!(error.contains("no time left"), "{error}");
    }

    #[test]
    fn a_map_reduce_goes_to_the_other_machines_too() {
        let ([us, b], _dirs) = a_cluster([|c| c, |c| c]);
        let _host = hosts(&b, &us, &["mapper", "reducer"], "b", Duration::ZERO);
        us.connect(b.local_addr()).unwrap();
        let mut mgr = DistributedAgentManager::new(us.node_id());
        // One of them twice
        let parts = ["one", "two", "one"].map(String::from).to_vec();
        let good = mgr.submit_map_reduce(parts, "mapper", "join them", "reducer");
        let bad = mgr.submit_map_reduce(vec!["x".into()], "nobody", "join", "reducer");
        let empty = mgr.submit_map_reduce(vec![], "mapper", "join", "reducer");
        mgr.run_over(&us, &quickly()).unwrap();
        let job = mgr.get_mr_job(&good).unwrap();
        assert_eq!(job.map_results.len(), 2);
        let result = job.reduce_result.clone().unwrap();
        for part in ["join them", "## one\nb: ", "## two\nb: "] {
            assert_eq!(result.matches(part).count(), 1, "{part}: {result}");
        }
        for failed in [bad, empty] {
            let job = mgr.get_mr_job(&failed).unwrap();
            assert!(matches!(job.status, MapReduceStatus::Failed(_)), "{job:?}");
        }
    }
}
