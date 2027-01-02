//! The agents that this machine runs for others.
//!
//! [`AgentHost`] answers the nodes of the cluster that hand out agent tasks, which is what
//! [`DistributedAgentManager::run_over`](crate::DistributedAgentManager::run_over) does.
//! Without one, a node refuses them all.
//!
//! What comes through the network is the name of a profile and a text. The profile is an
//! `AgentDefinition` of **this** machine: its model, its tools, its policies and its limits
//! are the ones written here. Who may ask for which one is said with
//! [`allow`](AgentHost::allow), and nobody may until then. Nobody is there to approve a
//! call, so the tools that need it are refused.

use crate::agent_definition::AgentDefinitionLoader;
use crate::agent_wiring::{AgentPool, PoolTask, ResponseGeneratorFactory};
use crate::distributed::{AgentTaskState, NodeId, NodeMessage};
use crate::distributed_network::NetworkNode;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How much a task of another machine may ask for.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AgentHostLimits {
    /// The longest text of a task, in bytes.
    pub max_prompt_bytes: usize,
    /// The longest result, in bytes. A longer one is a failure and not a text cut short.
    pub max_result_bytes: usize,
    /// How long a task may take. An agent is stopped between two iterations, not in the
    /// middle of an answer of the model.
    pub max_task_time: Duration,
    /// How long a result waits for who asked for it.
    pub keep_results: Duration,
}

with_setters!(AgentHostLimits {
    with_max_prompt_bytes -> max_prompt_bytes: usize,
    with_max_result_bytes -> max_result_bytes: usize,
    with_max_task_time -> max_task_time: Duration,
    with_keep_results -> keep_results: Duration,
});

impl Default for AgentHostLimits {
    fn default() -> Self {
        Self {
            max_prompt_bytes: 64 * 1024,
            max_result_bytes: 1024 * 1024,
            max_task_time: Duration::from_secs(30 * 60),
            keep_results: Duration::from_secs(60 * 60),
        }
    }
}

/// The most tasks that are remembered, whoever sent them.
const MOST_TASKS: usize = 1000;

/// What the file of [`AgentHost::from_file`] says.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HostFile {
    /// The files of the definitions.
    agents: Vec<PathBuf>,
    /// The folder they work in.
    folder: PathBuf,
    #[serde(default = "one")]
    max_at_once: usize,
    /// Who may ask for which agents.
    allow: HashMap<String, Vec<String>>,
}

fn one() -> usize {
    1
}

/// Runs agents for the nodes that may ask for them. See the [module](self).
pub struct AgentHost {
    allowed: HashMap<NodeId, HashSet<String>>,
    limits: AgentHostLimits,
    work: Mutex<Work>,
}

struct Work {
    pool: AgentPool,
    /// By the name they have in the pool, which has the node that sent them.
    tasks: HashMap<String, Hosted>,
}

struct Hosted {
    state: AgentTaskState,
    started: Instant,
    ended: Option<Instant>,
}

impl AgentHost {
    /// It runs the definitions of `pool`, as many at once as the pool does.
    pub fn new(pool: AgentPool, limits: AgentHostLimits) -> Self {
        Self {
            allowed: HashMap::new(),
            work: Mutex::new(Work {
                pool: pool.with_task_limit(Some(limits.max_task_time)),
                tasks: HashMap::new(),
            }),
            limits,
        }
    }

    /// The host that a JSON file describes, with the models of `models`:
    ///
    /// ```json
    /// {
    ///   "agents": ["reader.json"],
    ///   "folder": "work",
    ///   "max_at_once": 1,
    ///   "allow": { "<the 40 letters and digits of a node>": ["reader"] }
    /// }
    /// ```
    ///
    /// The paths are from the folder of the file. The agents have the tools of
    /// [`tools_for_dir`](crate::os_tools::tools_for_dir): they work inside `folder`, without
    /// network, and what would need an approval is refused.
    pub fn from_file(path: &Path, models: ResponseGeneratorFactory) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file: HostFile =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let here = path.parent().unwrap_or(Path::new("."));
        let folder = here.join(&file.folder);
        if !folder.is_dir() {
            return Err(format!("{} is not a folder", folder.display()));
        }
        if file.max_at_once == 0 {
            return Err("max_at_once is 0: it would run nothing".to_string());
        }
        let tools = crate::os_tools::tools_for_dir(&folder);
        let mut pool = AgentPool::new(file.max_at_once, models, tools);
        for agent in &file.agents {
            let agent = here.join(agent);
            let definition = AgentDefinitionLoader::from_file(&agent.to_string_lossy())
                .map_err(|e| format!("{}: {e}", agent.display()))?;
            pool.register_definition(definition);
        }
        let mut host = Self::new(pool, AgentHostLimits::default());
        for (who, profiles) in file.allow {
            let id = NodeId::from_hex(&who).ok_or_else(|| format!("'{who}' is not a node"))?;
            host = host.allow(id, profiles)?;
        }
        Ok(host)
    }

    /// The node `who` may ask for these profiles, besides the ones it already could. It is
    /// an error if there is no definition with that name.
    pub fn allow<S: Into<String>>(
        mut self,
        who: NodeId,
        profiles: impl IntoIterator<Item = S>,
    ) -> Result<Self, String> {
        for profile in profiles {
            let profile = profile.into();
            if !self.work().pool.definitions().contains_key(&profile) {
                return Err(format!("there is no agent called '{profile}' here"));
            }
            self.allowed.entry(who).or_default().insert(profile);
        }
        Ok(self)
    }

    /// Answers in `node` from now on. The agents stop when nobody has what this returns.
    #[must_use = "the agents stop when it is dropped"]
    pub fn serve(self, node: &NetworkNode) -> Arc<Self> {
        let host = Arc::new(self);
        let ours = Arc::downgrade(&host);
        node.add_answers(move |who, asked| ours.upgrade()?.answer(who, asked));
        host
    }

    /// The answer to what `who` asks. `None` if it is not about agents.
    pub fn answer(&self, who: &NodeId, asked: &NodeMessage) -> Option<NodeMessage> {
        let (task_id, state) = match asked {
            NodeMessage::AgentProfilesAsk => {
                let may = self.allowed.get(who).into_iter().flatten();
                let mut profiles: Vec<String> = may.cloned().collect();
                profiles.sort();
                return Some(NodeMessage::AgentProfiles { profiles });
            }
            NodeMessage::AgentTask {
                task_id,
                profile,
                prompt,
            } => (task_id, self.start(who, task_id, profile, prompt)),
            NodeMessage::AgentTaskAsk { task_id } => (task_id, self.state(who, task_id)),
            NodeMessage::AgentTaskCancel { task_id } => (task_id, self.cancel(who, task_id)),
            _ => return None,
        };
        Some(NodeMessage::AgentTaskAnswer {
            task_id: task_id.clone(),
            state,
        })
    }

    fn work(&self) -> MutexGuard<'_, Work> {
        self.work.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn start(&self, who: &NodeId, task_id: &str, profile: &str, prompt: &str) -> AgentTaskState {
        let may = self.allowed.get(who).is_some_and(|p| p.contains(profile));
        if !may {
            log::warn!("node {who} asks for the agent '{profile}', and it may not");
            // The same whether it exists or not
            return AgentTaskState::Refused(format!("it may not ask for '{profile}'"));
        }
        let most = self.limits.max_prompt_bytes;
        if prompt.len() > most {
            return AgentTaskState::Refused(format!("the text has more than {most} bytes"));
        }
        let mut work = self.work();
        self.gather(&mut work);
        let name = name_of(who, task_id);
        // Its first answer was lost: it is not another task
        if let Some(known) = work.tasks.get(&name) {
            return known.state.clone();
        }
        if work.pool.active_count() >= work.pool.capacity() || work.tasks.len() >= MOST_TASKS {
            return AgentTaskState::Busy;
        }
        let state = match work.pool.spawn_agent(profile, PoolTask::new(&name, prompt)) {
            Ok(()) => AgentTaskState::Running,
            Err(e) => AgentTaskState::Failed(e),
        };
        log::info!("task {task_id} of node {who} for the agent '{profile}': {state:?}");
        let now = Instant::now();
        let hosted = Hosted {
            ended: (state != AgentTaskState::Running).then_some(now),
            state: state.clone(),
            started: now,
        };
        work.tasks.insert(name, hosted);
        state
    }

    /// Of a task of another node, the same as of one that does not exist.
    fn state(&self, who: &NodeId, task_id: &str) -> AgentTaskState {
        let mut work = self.work();
        self.gather(&mut work);
        let task = work.tasks.get(&name_of(who, task_id));
        task.map_or(AgentTaskState::Unknown, |task| task.state.clone())
    }

    fn cancel(&self, who: &NodeId, task_id: &str) -> AgentTaskState {
        let mut work = self.work();
        self.gather(&mut work);
        let name = name_of(who, task_id);
        let Work { pool, tasks } = &mut *work;
        let Some(task) = tasks.get_mut(&name) else {
            return AgentTaskState::Unknown;
        };
        if task.state == AgentTaskState::Running {
            pool.cancel_task(&name);
            log::info!("task {task_id} of node {who}: cancelled by it");
            task.state = AgentTaskState::Failed("cancelled".to_string());
            task.ended = Some(Instant::now());
        }
        task.state.clone()
    }

    /// Takes the results there are, and forgets the ones nobody has come for.
    fn gather(&self, work: &mut Work) {
        let now = Instant::now();
        for done in work.pool.drain_completed() {
            let running = |task: &&mut Hosted| task.state == AgentTaskState::Running;
            let Some(task) = work.tasks.get_mut(&done.task_id).filter(running) else {
                continue;
            };
            let most = self.limits.max_result_bytes;
            task.state = match done.result {
                Ok(result) if result.output.len() > most => {
                    AgentTaskState::Failed(format!("the result has more than {most} bytes"))
                }
                Ok(result) => AgentTaskState::Done(result.output),
                Err(e) => AgentTaskState::Failed(e.chars().take(2000).collect()),
            };
            task.ended = Some(now);
            log::info!("task {}: ended", done.task_id);
        }
        // One whose model does not answer goes on, and who asked has no need to wait
        let limit = self.limits.max_task_time;
        for task in work.tasks.values_mut() {
            if task.ended.is_none() && task.started.elapsed() > limit {
                task.state = AgentTaskState::Failed(format!("it took more than {limit:?}"));
                task.ended = Some(now);
            }
        }
        let keep = self.limits.keep_results;
        work.tasks
            .retain(|_, task| task.ended.is_none_or(|ended| ended.elapsed() < keep));
    }
}

impl Drop for AgentHost {
    fn drop(&mut self) {
        let work = self.work.get_mut().unwrap_or_else(|e| e.into_inner());
        // It tells them to stop and does not wait for them
        work.pool.shutdown(Duration::ZERO);
    }
}

fn name_of(who: &NodeId, task_id: &str) -> String {
    format!("{}/{task_id}", who.to_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_wiring::{make_response_generator, make_response_generator_factory};
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A host with the agents "echo" and "other", one at a time. They answer what they are
    /// asked when the gate is open.
    fn a_host(limits: AgentHostLimits) -> (AgentHost, Arc<AtomicBool>) {
        let gate = Arc::new(AtomicBool::new(false));
        let open = gate.clone();
        let factory = make_response_generator_factory(move |_| {
            let open = open.clone();
            make_response_generator(move |messages, _| {
                let until = Instant::now() + Duration::from_secs(10);
                while !open.load(Ordering::SeqCst) && Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(2));
                }
                let asked = messages.last().map(|m| m.content.clone());
                format!("I read: {}", asked.unwrap_or_default())
            })
        });
        let mut pool = AgentPool::new(1, factory, crate::unified_tools::ToolRegistry::new());
        for name in ["echo", "other"] {
            let text = format!(r#"{{"agent": {{"name": "{name}", "role": "writer"}}}}"#);
            pool.register_definition(AgentDefinitionLoader::from_json(&text).expect("an agent"));
        }
        (AgentHost::new(pool, limits), gate)
    }

    fn who(name: &str) -> NodeId {
        NodeId::from_string(name)
    }

    fn state(host: &AgentHost, from: &str, asked: NodeMessage) -> AgentTaskState {
        match host.answer(&who(from), &asked) {
            Some(NodeMessage::AgentTaskAnswer { state, .. }) => state,
            other => panic!("{other:?}"),
        }
    }

    fn task(id: &str, profile: &str, prompt: &str) -> NodeMessage {
        NodeMessage::AgentTask {
            task_id: id.to_string(),
            profile: profile.to_string(),
            prompt: prompt.to_string(),
        }
    }

    fn ask(id: &str) -> NodeMessage {
        NodeMessage::AgentTaskAsk {
            task_id: id.to_string(),
        }
    }

    fn ended(host: &AgentHost, from: &str, id: &str) -> AgentTaskState {
        for _ in 0..1000 {
            let now = state(host, from, ask(id));
            if now != AgentTaskState::Running {
                return now;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("it does not end");
    }

    #[test]
    fn who_was_not_allowed_gets_nothing() {
        let (host, _) = a_host(AgentHostLimits::default());
        assert!(matches!(
            state(&host, "a", task("1", "echo", "hi")),
            AgentTaskState::Refused(_)
        ));
        let host = host.allow(who("a"), ["echo"]).expect("it exists");
        let other = state(&host, "a", task("1", "other", "hi"));
        let missing = state(&host, "a", task("1", "missing", "hi"));
        // What there is here is not said
        let text = |state: &AgentTaskState, name: &str| format!("{state:?}").replace(name, "");
        assert_eq!(text(&other, "other"), text(&missing, "missing"));
        assert!(matches!(
            state(&host, "b", task("1", "echo", "hi")),
            AgentTaskState::Refused(_)
        ));
        for (from, expected) in [("a", vec!["echo".to_string()]), ("b", vec![])] {
            let answer = host.answer(&who(from), &NodeMessage::AgentProfilesAsk);
            let Some(NodeMessage::AgentProfiles { profiles }) = answer else {
                panic!("{answer:?}");
            };
            assert_eq!(profiles, expected);
        }
        let wrong = host.allow(who("a"), ["missing"]).err();
        assert!(wrong.is_some_and(|e| e.contains("missing")));
    }

    #[test]
    fn a_task_is_of_who_sent_it() {
        let (host, gate) = a_host(AgentHostLimits::default());
        let host = host.allow(who("a"), ["echo"]).expect("it exists");
        let host = host.allow(who("b"), ["echo"]).expect("it exists");
        assert_eq!(
            state(&host, "a", task("1", "echo", "hi")),
            AgentTaskState::Running
        );
        // Twice is once, and there is room for one
        assert_eq!(
            state(&host, "a", task("1", "echo", "hi")),
            AgentTaskState::Running
        );
        assert_eq!(
            state(&host, "b", task("1", "echo", "hi")),
            AgentTaskState::Busy
        );
        assert_eq!(state(&host, "b", ask("1")), AgentTaskState::Unknown);
        let cancel = || NodeMessage::AgentTaskCancel {
            task_id: "1".to_string(),
        };
        assert_eq!(state(&host, "b", cancel()), AgentTaskState::Unknown);
        assert_eq!(state(&host, "a", ask("1")), AgentTaskState::Running);
        gate.store(true, Ordering::SeqCst);
        let AgentTaskState::Done(text) = ended(&host, "a", "1") else {
            panic!("it was not done");
        };
        assert!(text.contains("hi"), "{text}");
        // And its result is still there if the answer was lost
        assert!(matches!(
            state(&host, "a", ask("1")),
            AgentTaskState::Done(_)
        ));
    }

    #[test]
    fn what_is_cancelled_has_no_result() {
        let (host, gate) = a_host(AgentHostLimits::default());
        let host = host.allow(who("a"), ["echo"]).expect("it exists");
        state(&host, "a", task("1", "echo", "hi"));
        let cancel = NodeMessage::AgentTaskCancel {
            task_id: "1".to_string(),
        };
        let cancelled = AgentTaskState::Failed("cancelled".to_string());
        assert_eq!(state(&host, "a", cancel), cancelled);
        gate.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(state(&host, "a", ask("1")), cancelled);
    }

    #[test]
    fn the_limits_are_kept() {
        let limits = AgentHostLimits::default()
            .with_max_prompt_bytes(10)
            .with_max_result_bytes(12)
            .with_keep_results(Duration::from_secs(60));
        let (host, gate) = a_host(limits);
        let host = host.allow(who("a"), ["echo"]).expect("it exists");
        gate.store(true, Ordering::SeqCst);
        let long = state(&host, "a", task("1", "echo", "eleven byte"));
        assert!(matches!(long, AgentTaskState::Refused(_)), "{long:?}");
        state(&host, "a", task("2", "echo", "ten bytes!"));
        let result = ended(&host, "a", "2");
        assert!(
            matches!(&result, AgentTaskState::Failed(why) if why.contains("12 bytes")),
            "{result:?}"
        );

        let limits = AgentHostLimits::default().with_max_task_time(Duration::from_millis(20));
        let (host, _closed) = a_host(limits);
        let host = host.allow(who("a"), ["echo"]).expect("it exists");
        state(&host, "a", task("1", "echo", "hi"));
        let result = ended(&host, "a", "1");
        assert!(
            matches!(&result, AgentTaskState::Failed(why) if why.contains("more than")),
            "{result:?}"
        );
        // Its model has not answered: the place is still taken
        let next = state(&host, "a", task("2", "echo", "hi"));
        assert_eq!(next, AgentTaskState::Busy);
    }

    #[test]
    fn a_file_says_who_may_ask_for_what() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir(dir.path().join("work")).expect("folder");
        let write = |name: &str, text: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, text).expect("written");
            path
        };
        write(
            "echo.json",
            r#"{"agent": {"name": "echo", "role": "writer"}}"#,
        );
        let a = who("a");
        let good = format!(
            r#"{{"agents": ["echo.json"], "folder": "work", "allow": {{"{}": ["echo"]}}}}"#,
            a.to_hex()
        );
        let load = |text: &str| {
            let models = make_response_generator_factory(|_| {
                make_response_generator(|_, _| "done".to_string())
            });
            AgentHost::from_file(&write("host.json", text), models)
        };
        let host = load(&good).expect("a host");
        let Some(NodeMessage::AgentProfiles { profiles }) =
            host.answer(&a, &NodeMessage::AgentProfilesAsk)
        else {
            panic!("it does not say");
        };
        assert_eq!(profiles, ["echo"]);
        for (from, to, says) in [
            (a.to_hex().as_str(), "nobody", "'nobody' is not a node"),
            (r#"["echo"]"#, r#"["other"]"#, "other"),
            ("work", "missing", "is not a folder"),
            (
                r#""folder""#,
                r#""max_at_once": 0, "folder""#,
                "max_at_once",
            ),
            (r#""folder""#, r#""typo": 0, "folder""#, "typo"),
        ] {
            let error = load(&good.replace(from, to)).err().unwrap_or_default();
            assert!(error.contains(says), "{to}: {error}");
        }
    }

    #[test]
    fn a_result_nobody_comes_for_is_forgotten() {
        let limits = AgentHostLimits::default().with_keep_results(Duration::from_millis(30));
        let (host, gate) = a_host(limits);
        let host = host.allow(who("a"), ["echo"]).expect("it exists");
        gate.store(true, Ordering::SeqCst);
        state(&host, "a", task("1", "echo", "hi"));
        ended(&host, "a", "1");
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(state(&host, "a", ask("1")), AgentTaskState::Unknown);
    }
}
