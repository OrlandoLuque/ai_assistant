//! Procedures in the autonomous agent: which ones it is offered, and what it
//! takes for a run to teach them something (V661).
//!
//! In a conversation the person says how an answer went. An agent runs with
//! nobody in front, so what counts is what **proves** the result: a verifier of
//! the task, a run that ended in an error, a judge that passed its audit. When
//! there is none, the run counts for nothing and the history says why.
//!
//! The procedures are the ones of a [`SharedProceduralStore`], picked with the
//! same rule and shown in the same words as in the conversation. A run is a
//! group of entries of its history, so a person can rate it later by its
//! identifier, in another process too
//! ([`ProceduralStore::rate_run`](crate::advanced_memory::ProceduralStore::rate_run)).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::advanced_memory::{
    audit_judge, guidelines, judge_prompt, parse_judge_score, JudgeAudit, JudgeCase, OutcomeSource,
    Procedure, SharedProceduralStore, HARD_FAILURE_WEIGHT, JUDGE_WEIGHT,
};
use crate::autonomous_loop::{AgentResult, AgentState, AutonomousAgent, KnowledgeProvider};
use crate::llm_enhance::LlmEnhancer;
use crate::structured::{JsonSchema, SchemaValidator};

// ============================================================================
// Verifiers
// ============================================================================

/// What a [`TaskVerifier`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    /// From 0.0, the task was not done, to 1.0, it was.
    pub score: f64,
    /// Why, for whoever reads the history.
    pub detail: String,
}

impl Verdict {
    /// Done or not done.
    pub fn new(done: bool, detail: impl Into<String>) -> Self {
        Self {
            score: f64::from(u8::from(done)),
            detail: detail.into(),
        }
    }
}

/// Checks whether an agent did its task.
pub trait TaskVerifier: Send + Sync {
    /// What it checks, for the history.
    fn name(&self) -> String;

    /// `answer` is what the agent said at the end, or `None` if it ended in an
    /// error, which does not mean that the work is not done.
    ///
    /// `Err` is «I cannot tell», and why: it counts neither for nor against.
    fn verify(&self, answer: Option<&str>) -> Result<Verdict, String>;
}

/// A program that ends with exit code 0 if the task is done.
///
/// It is run as it is, without a shell. The agent has just been working in that
/// folder: give it the program and the arguments, and not a script that the
/// agent can write.
#[derive(Debug, Clone)]
pub struct CommandVerifier {
    program: String,
    args: Vec<String>,
    dir: Option<PathBuf>,
    timeout: Duration,
}

impl CommandVerifier {
    /// In the current folder and with five minutes at most.
    pub fn new<A: Into<String>>(
        program: impl Into<String>,
        args: impl IntoIterator<Item = A>,
    ) -> Self {
        Self {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
            dir: None,
            timeout: Duration::from_secs(300),
        }
    }

    /// The folder where it runs.
    pub fn in_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.dir = Some(dir.into());
        self
    }

    /// How long it has. Out of time is a task that is not done.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Whether it exited with 0, and what it wrote.
    fn run(&self) -> Result<(bool, String), String> {
        let mut command = std::process::Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Some(dir) = &self.dir {
            command.current_dir(dir);
        }
        let start = Instant::now();
        let child = command
            .spawn()
            .map_err(|e| format!("could not run {:?}: {e}", self.program))?;
        let mut config = crate::code_sandbox::SandboxConfig::default();
        config.timeout = self.timeout;
        let runner = crate::code_sandbox::CodeSandbox::with_config(config);
        let result = runner.wait_with_timeout(child, start);
        let output = format!("{}\n{}", result.stdout, result.stderr);
        Ok((result.exit_code == 0 && !result.timed_out, output))
    }
}

impl TaskVerifier for CommandVerifier {
    fn name(&self) -> String {
        let words = std::iter::once(&self.program).chain(&self.args);
        words.cloned().collect::<Vec<_>>().join(" ")
    }

    fn verify(&self, _answer: Option<&str>) -> Result<Verdict, String> {
        let (done, output) = self.run()?;
        let lines = output.lines().map(str::trim).filter(|l| !l.is_empty());
        let last: String = lines.last().unwrap_or_default().chars().take(200).collect();
        Ok(Verdict::new(done, last))
    }
}

/// The tests of a crate: `cargo test` in its folder.
///
/// Zero tests run prove nothing, however well `cargo` ends.
#[derive(Debug, Clone)]
pub struct CargoTestVerifier(CommandVerifier);

impl CargoTestVerifier {
    /// The crate of `dir`, with five minutes at most.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self(CommandVerifier::new("cargo", ["test"]).in_dir(dir))
    }

    /// How long they have, compilation included.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.0 = self.0.with_timeout(timeout);
        self
    }
}

/// The tests that passed, from the `test result: ok. 3 passed; ...` lines.
fn tests_passed(output: &str) -> usize {
    let results = output.lines().filter(|l| l.contains("test result:"));
    let passed = |line: &str| {
        let before = line.split(" passed").next()?;
        before.rsplit(' ').next()?.parse::<usize>().ok()
    };
    results.filter_map(passed).sum()
}

impl TaskVerifier for CargoTestVerifier {
    fn name(&self) -> String {
        self.0.name()
    }

    fn verify(&self, _answer: Option<&str>) -> Result<Verdict, String> {
        let (done, output) = self.0.run()?;
        tests_verdict(done, &output)
    }
}

/// What a run of the tests says of the task.
fn tests_verdict(done: bool, output: &str) -> Result<Verdict, String> {
    match (done, tests_passed(output)) {
        (true, 0) => Err("no test was run".to_string()),
        (_, passed) => Ok(Verdict::new(done, format!("{passed} tests passed"))),
    }
}

/// A file that the task had to leave: one that was not there when this was made,
/// or whose content has changed since. **Make it before the run.**
#[derive(Debug, Clone)]
pub struct FileVerifier {
    path: PathBuf,
    before: Option<u64>,
}

impl FileVerifier {
    /// Looks at how the file is now.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let before = Self::content(&path);
        Self { path, before }
    }

    fn content(path: &std::path::Path) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::fs::read(path).ok()?.hash(&mut hasher);
        Some(hasher.finish())
    }
}

impl TaskVerifier for FileVerifier {
    fn name(&self) -> String {
        format!("file {}", self.path.display())
    }

    fn verify(&self, _answer: Option<&str>) -> Result<Verdict, String> {
        match (self.before, Self::content(&self.path)) {
            (_, None) => Ok(Verdict::new(false, "the file is not there")),
            (before, now) if before == now => {
                Err("the file was already there and has not changed".to_string())
            }
            (None, _) => Ok(Verdict::new(true, "the file is there")),
            _ => Ok(Verdict::new(true, "the file has changed")),
        }
    }
}

/// An answer that is JSON and fits a schema, alone or inside a block of code.
#[derive(Debug, Clone)]
pub struct JsonVerifier(JsonSchema);

impl JsonVerifier {
    /// With the schema that the answer has to fit.
    pub fn new(schema: JsonSchema) -> Self {
        Self(schema)
    }
}

impl TaskVerifier for JsonVerifier {
    fn name(&self) -> String {
        format!("schema {}", self.0.name)
    }

    fn verify(&self, answer: Option<&str>) -> Result<Verdict, String> {
        let answer = answer.ok_or("there is no answer to look at")?;
        let json = crate::llm_enhance::extract_json(answer).unwrap_or(answer);
        let value = match serde_json::from_str(json.trim()) {
            Ok(value) => value,
            Err(e) => return Ok(Verdict::new(false, format!("not JSON: {e}"))),
        };
        let checked = SchemaValidator::validate(&value, &self.0);
        let detail = match checked.errors.first() {
            Some(error) => error.to_string(),
            None => "it fits".to_string(),
        };
        Ok(Verdict::new(checked.valid, detail))
    }
}

/// A judge model that passed [`audit_judge`]. There is no other way to have one,
/// so there is no way to let a judge in that approves wrong answers.
#[derive(Clone)]
pub struct AuditedJudge(Arc<dyn LlmEnhancer>);

impl AuditedJudge {
    /// Audits `judge` with `cases`
    /// ([`default_judge_cases`](crate::advanced_memory::default_judge_cases) are
    /// sixteen questions to it) and returns what it found if it did not pass.
    pub fn new(judge: Arc<dyn LlmEnhancer>, cases: &[JudgeCase]) -> Result<Self, JudgeAudit> {
        let audit = audit_judge(judge.as_ref(), cases);
        if audit.is_trustworthy() {
            Ok(Self(judge))
        } else {
            Err(audit)
        }
    }

    fn score(&self, task: &str, answer: &str, used: &[Procedure]) -> Result<f64, String> {
        let said = self.0.generate(&judge_prompt(task, answer, used), 200)?;
        parse_judge_score(&said).ok_or_else(|| "its score cannot be read".to_string())
    }
}

impl std::fmt::Debug for AuditedJudge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AuditedJudge")
            .field(&self.0.model_name())
            .finish()
    }
}

// ============================================================================
// Runs
// ============================================================================

/// What can prove how a task went. Empty, only a run that ends in an error
/// says something.
#[derive(Clone, Default)]
pub struct TaskGrading {
    verifier: Option<Arc<dyn TaskVerifier>>,
    judge: Option<AuditedJudge>,
}

impl TaskGrading {
    /// With nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// The first to be asked.
    pub fn with_verifier(mut self, verifier: impl TaskVerifier + 'static) -> Self {
        self.verifier = Some(Arc::new(verifier));
        self
    }

    /// Asked about an answer that no verifier could check.
    pub fn with_judge(mut self, judge: AuditedJudge) -> Self {
        self.judge = Some(judge);
        self
    }

    /// The first source with something to say, in the order of their weight as
    /// evidence.
    fn evidence(&self, ending: &Ending, task: &str, used: &[Procedure]) -> RunEvidence {
        let (answer, error) = match ending {
            Ending::Stopped(why) => return RunEvidence::None { why: why.clone() },
            Ending::Answered(answer) => (Some(answer.as_str()), None),
            Ending::Failed(error) => (None, Some(error)),
        };
        let mut unknown = Vec::new();
        if let Some(verifier) = &self.verifier {
            let name = verifier.name();
            match verifier.verify(answer) {
                Ok(Verdict { score, detail }) if (0.0..=1.0).contains(&score) => {
                    return RunEvidence::Verifier {
                        name,
                        score,
                        detail,
                    };
                }
                Ok(Verdict { score, .. }) => {
                    unknown.push(format!("{name}: {score} is not a score"))
                }
                Err(why) => unknown.push(format!("{name}: {why}")),
            }
        }
        if let Some(reason) = error {
            let reason = reason.clone();
            return RunEvidence::HardFailure { reason };
        }
        if let (Some(judge), Some(answer)) = (&self.judge, answer) {
            match judge.score(task, answer, used) {
                Ok(score) => return RunEvidence::Judge { score },
                Err(why) => unknown.push(format!("judge: {why}")),
            }
        }
        if unknown.is_empty() {
            unknown.push("there was nothing to check it with".to_string());
        }
        RunEvidence::None {
            why: unknown.join("; "),
        }
    }
}

/// What proved how a run went.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RunEvidence {
    /// A verifier checked it.
    Verifier {
        name: String,
        score: f64,
        detail: String,
    },
    /// It ended in an error, and no verifier could say more.
    HardFailure { reason: String },
    /// A judge read the answer.
    Judge { score: f64 },
    /// Nothing did, and it counts for nothing.
    None { why: String },
}

/// A task that an agent finished, one way or another.
#[derive(Debug)]
#[non_exhaustive]
pub struct TaskRun {
    /// What a person rates it by
    /// ([`ProceduralStore::rate_run`](crate::advanced_memory::ProceduralStore::rate_run)).
    pub id: String,
    /// What [`AutonomousAgent::run`] returned.
    pub result: Result<AgentResult, String>,
    /// The procedures that it had in its prompt.
    pub procedures: Vec<String>,
    /// What proved how it went.
    pub evidence: RunEvidence,
    /// Why the evidence could not be recorded, if it could not.
    pub not_recorded: Option<String>,
}

/// How a run ended, as evidence.
enum Ending {
    Answered(String),
    Failed(String),
    /// Somebody stopped it, or it did not start: nobody's failure.
    Stopped(String),
}

impl Ending {
    fn of(agent: &AutonomousAgent, result: &Result<AgentResult, String>) -> Self {
        match (agent.state(), result) {
            (AgentState::Paused, _) => Self::Stopped("the agent was paused".to_string()),
            (AgentState::Failed(why), _) if why == "Cancelled" || why == "User cancelled" => {
                Self::Stopped("it was cancelled".to_string())
            }
            (_, Ok(result)) => Self::Answered(result.output.clone()),
            (_, Err(error)) => Self::Failed(error.clone()),
        }
    }
}

/// The procedures picked for a task that is running.
struct Offer {
    task: String,
    block: String,
    used: Vec<Procedure>,
    /// Whether the agent has asked for them.
    seen: AtomicBool,
}

/// Offers an agent the procedures that apply to its task, and learns from how
/// the task ended when it is run through [`run`](Self::run).
pub struct ProcedureKnowledgeProvider {
    store: SharedProceduralStore,
    model: String,
    max_procedures: usize,
    max_tokens: usize,
    running: Mutex<Vec<Arc<Offer>>>,
}

impl ProcedureKnowledgeProvider {
    /// The procedures of `store` for `model`, named as `provider/model` like the
    /// conversation does: each model has its own count. Three at most, in 500
    /// tokens.
    pub fn new(store: SharedProceduralStore, model: impl Into<String>) -> Self {
        Self {
            store,
            model: model.into(),
            max_procedures: 3,
            max_tokens: 500,
            running: Mutex::new(Vec::new()),
        }
    }

    /// How many procedures at most, and the tokens for all of them.
    pub fn with_limits(mut self, max_procedures: usize, max_tokens: usize) -> Self {
        self.max_procedures = max_procedures;
        self.max_tokens = max_tokens;
        self
    }

    fn running(&self) -> MutexGuard<'_, Vec<Arc<Offer>>> {
        self.running.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn pick(&self, task: &str) -> Offer {
        let mut store = self.store.lock();
        store.revisit_archived(chrono::Utc::now());
        let found = store.find_applicable(task, Some(&self.model), self.max_procedures);
        let mut used: Vec<Procedure> = found.into_iter().cloned().collect();
        drop(store);
        let (block, ids) = guidelines(&used, &self.model, self.max_tokens);
        used.retain(|procedure| ids.contains(&procedure.id));
        Offer {
            task: task.to_string(),
            block,
            used,
            seen: AtomicBool::new(false),
        }
    }

    /// Run `task` with `agent`, which has to have this provider
    /// ([`with_knowledge_provider`](crate::autonomous_loop::AutonomousAgentBuilder::with_knowledge_provider)),
    /// and record how it went for the procedures it was offered: once, with the
    /// first evidence of `grading` that has something to say.
    ///
    /// The procedures are chosen at the start and are the same in every
    /// iteration.
    pub fn run(&self, agent: &mut AutonomousAgent, task: &str, grading: &TaskGrading) -> TaskRun {
        /// Takes the offer away, also if the agent panics.
        struct Running<'a>(&'a ProcedureKnowledgeProvider, Arc<Offer>);
        impl Drop for Running<'_> {
            fn drop(&mut self) {
                self.0.running().retain(|o| !Arc::ptr_eq(o, &self.1));
            }
        }

        let tag = crate::unique_name::tag_at(crate::unique_name::now_nanos());
        let id = format!("run_{tag}");
        let offer = Arc::new(self.pick(task));
        self.running().push(offer.clone());
        let running = Running(self, offer.clone());
        let result = agent.run(task);
        drop(running);

        // An agent that never asked had none of them in its prompt.
        let seen = offer.seen.load(Ordering::Relaxed);
        let used: &[Procedure] = if seen { &offer.used } else { &[] };
        let evidence = grading.evidence(&Ending::of(agent, &result), task, used);
        let not_recorded = self.record(&id, task, used, &evidence).err();
        TaskRun {
            id,
            result,
            procedures: used.iter().map(|p| p.id.clone()).collect(),
            evidence,
            not_recorded,
        }
    }

    fn record(
        &self,
        run: &str,
        task: &str,
        used: &[Procedure],
        evidence: &RunEvidence,
    ) -> Result<(), String> {
        if used.is_empty() {
            return Ok(());
        }
        let fits = used.iter().map(|p| (p.id.clone(), p.condition_match(task)));
        let fits: Vec<(String, f64)> = fits.collect();
        let mut store = self.store.lock();
        store.log_run(run, &self.model, task, &fits);
        let (score, source, weight, detail) = match evidence {
            RunEvidence::Verifier {
                name,
                score,
                detail,
            } => {
                let detail = format!("{name}: {detail}");
                (*score, OutcomeSource::Verifier, 1.0, detail)
            }
            RunEvidence::HardFailure { reason } => {
                let weight = HARD_FAILURE_WEIGHT;
                (0.0, OutcomeSource::HardFailure, weight, reason.clone())
            }
            RunEvidence::Judge { score } => {
                (*score, OutcomeSource::Judge, JUDGE_WEIGHT, String::new())
            }
            RunEvidence::None { why } => {
                store.log_unproven(run, why);
                return Ok(());
            }
        };
        store
            .record_run(run, score, source, weight, &detail)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

impl KnowledgeProvider for ProcedureKnowledgeProvider {
    fn enrich(&self, query: &str) -> String {
        self.pick(query).block
    }

    /// By the task: inside the loop the last message is usually the output of a
    /// tool.
    fn enrich_for_task(&self, task: &str, query: &str) -> String {
        let task = if task.is_empty() { query } else { task };
        let running = self.running().iter().find(|o| o.task == task).cloned();
        match running {
            Some(offer) => {
                offer.seen.store(true, Ordering::Relaxed);
                offer.block.clone()
            }
            None => self.enrich(task),
        }
    }

    fn name(&self) -> &str {
        "procedures"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::advanced_memory::{HistoryEvent, ProceduralStore};
    use crate::autonomous_loop::{ChainedKnowledgeProvider, SamplingParams};
    use crate::structured::SchemaProperty;
    use crate::LoopMessage;

    const TASK: &str = "publish the release of version two";
    const MODEL: &str = "test/model";

    fn store() -> SharedProceduralStore {
        let store = SharedProceduralStore::with_capacity(10);
        store.lock().add(Procedure {
            id: "release".to_string(),
            name: "Release".to_string(),
            condition: "publish release version".to_string(),
            steps: vec!["Run the tests".to_string()],
            ..Default::default()
        });
        store
    }

    /// An agent whose model always says the same, and what it was told.
    fn agent(
        provider: Option<Arc<dyn KnowledgeProvider>>,
        says: &'static str,
    ) -> (AutonomousAgent, Arc<Mutex<Vec<String>>>) {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let log = heard.clone();
        let model = crate::agent_wiring::make_response_generator(
            move |messages: &[LoopMessage], _: &SamplingParams| {
                let all: Vec<&str> = messages.iter().map(|m| m.content.as_str()).collect();
                log.lock().unwrap().push(all.join("\n"));
                says.to_string()
            },
        );
        let mut builder = AutonomousAgent::builder("a", model).max_iterations(3);
        if let Some(provider) = provider {
            builder = builder.with_knowledge_provider(provider);
        }
        (builder.build(), heard)
    }

    /// Says what it is told to.
    struct Fixed(Result<f64, &'static str>);
    impl TaskVerifier for Fixed {
        fn name(&self) -> String {
            "fixed".to_string()
        }
        fn verify(&self, _: Option<&str>) -> Result<Verdict, String> {
            let detail = String::new();
            self.0
                .map(|score| Verdict { score, detail })
                .map_err(str::to_string)
        }
    }

    /// The successes and failures of the procedure with the model.
    fn tally(store: &SharedProceduralStore) -> (f64, f64) {
        let store = store.lock();
        let tallies = &store.get("release").unwrap().outcomes_by_model;
        tallies
            .get(MODEL)
            .map_or((0.0, 0.0), |t| (t.successes, t.failures))
    }

    fn run(store: &SharedProceduralStore, says: &'static str, grading: TaskGrading) -> TaskRun {
        let provider = Arc::new(ProcedureKnowledgeProvider::new(store.clone(), MODEL));
        let (mut agent, heard) = agent(Some(provider.clone()), says);
        let run = provider.run(&mut agent, TASK, &grading);
        let heard = heard.lock().unwrap();
        assert!(heard.iter().all(|h| h.contains("1. Run the tests")));
        assert!(provider.running().is_empty());
        run
    }

    /// A call to a tool that does not exist, again and again.
    const LOOPS: &str = r#"[{"name": "nothing", "arguments": {"a": "b"}}]"#;

    #[test]
    fn a_verified_task_counts_once_and_whole() {
        let store = store();
        let done = run(
            &store,
            "done",
            TaskGrading::new().with_verifier(Fixed(Ok(1.0))),
        );
        assert_eq!(done.procedures, ["release"]);
        assert_eq!(done.result.unwrap().output, "done");
        assert_eq!(tally(&store), (1.0, 0.0));
        let undone = TaskGrading::new().with_verifier(Fixed(Ok(0.0)));
        run(&store, "done", undone);
        assert_eq!(tally(&store), (1.0, 1.0));
    }

    #[test]
    fn a_run_that_ends_in_an_error_is_a_third_of_a_failure() {
        let store = store();
        let run_ = run(&store, LOOPS, TaskGrading::new());
        assert!(
            matches!(run_.evidence, RunEvidence::HardFailure { .. }),
            "{run_:?}"
        );
        assert_eq!(run_.result.unwrap_err(), "Max iterations reached");
        assert_eq!(tally(&store), (0.0, HARD_FAILURE_WEIGHT));
        // Unless something says that the work is done all the same.
        run(
            &store,
            LOOPS,
            TaskGrading::new().with_verifier(Fixed(Ok(1.0))),
        );
        assert_eq!(tally(&store), (1.0, HARD_FAILURE_WEIGHT));
    }

    #[test]
    fn what_nothing_proves_counts_for_nothing_and_is_written_down() {
        let store = store();
        let unknown = TaskGrading::new().with_verifier(Fixed(Err("no idea")));
        for grading in [TaskGrading::new(), unknown] {
            let run = run(&store, "done", grading);
            assert!(matches!(run.evidence, RunEvidence::None { .. }), "{run:?}");
            let entries = store.lock().run_history(&run.id);
            assert!(matches!(entries[0].event, HistoryEvent::Used { fit, .. } if fit == 1.0));
            assert!(matches!(entries[1].event, HistoryEvent::Unproven { .. }));
            assert_eq!(entries.len(), 2);
        }
        let wrong = TaskGrading::new().with_verifier(Fixed(Ok(7.0)));
        let run = run(&store, "done", wrong);
        assert!(matches!(run.evidence, RunEvidence::None { why } if why.contains("not a score")));
        assert_eq!(tally(&store), (0.0, 0.0));
    }

    #[test]
    fn a_cancelled_run_is_nobodys_failure() {
        let store = store();
        let provider = Arc::new(ProcedureKnowledgeProvider::new(store.clone(), MODEL));
        let model = crate::agent_wiring::make_response_generator(
            |_: &[LoopMessage], _: &SamplingParams| LOOPS.to_string(),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let stopper = stop.clone();
        let mut agent = AutonomousAgent::builder("a", model)
            .with_knowledge_provider(provider.clone())
            .cancellation_token(stop)
            .iteration_hook(Arc::new(move |_, _| stopper.store(true, Ordering::Relaxed)))
            .build();
        let undone = TaskGrading::new().with_verifier(Fixed(Ok(0.0)));
        let run = provider.run(&mut agent, TASK, &undone);
        assert!(matches!(run.evidence, RunEvidence::None { .. }), "{run:?}");
        assert_eq!(tally(&store), (0.0, 0.0));
    }

    #[test]
    fn an_agent_without_the_provider_teaches_nothing() {
        let store = store();
        let provider = ProcedureKnowledgeProvider::new(store.clone(), MODEL);
        let (mut agent, _) = agent(None, "done");
        let grading = TaskGrading::new().with_verifier(Fixed(Ok(1.0)));
        let run = provider.run(&mut agent, TASK, &grading);
        assert!(run.procedures.is_empty());
        assert_eq!(tally(&store), (0.0, 0.0));
    }

    #[test]
    fn a_person_rates_a_finished_run_from_another_process() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.json");
        let store = store();
        let log = ProceduralStore::history_path_for(&path);
        store.lock().set_history_file(log);
        let id = run(&store, "done", TaskGrading::new()).id;
        store.lock().save_to_file(&path).unwrap();

        let mut other = ProceduralStore::load_from_file(&path, 10).unwrap();
        assert_eq!(other.rate_run(&id, 0.75).unwrap().len(), 1);
        let count = other.get("release").unwrap().outcomes_by_model[MODEL];
        assert_eq!((count.successes, count.failures), (0.75, 0.25));
        assert!(other.rate_run(&id, 0.75).is_err(), "it was counted twice");
        assert!(other.rate_run("run_of_nobody", 1.0).is_err());
    }

    #[test]
    fn a_judge_is_let_in_only_if_it_passes_its_audit() {
        /// Approves what does not have «bad» in it, or everything.
        struct Judge(bool);
        impl LlmEnhancer for Judge {
            fn generate(&self, prompt: &str, _: usize) -> Result<String, String> {
                let bad = self.0 && prompt.contains("bad");
                Ok(format!("{{\"score\": {}}}", if bad { 0.0 } else { 1.0 }))
            }
            fn model_name(&self) -> &str {
                "judge"
            }
        }
        let cases = [JudgeCase {
            question: "q".to_string(),
            steps: Vec::new(),
            good: "fine".to_string(),
            bad: "bad".to_string(),
        }];
        let audit = AuditedJudge::new(Arc::new(Judge(false)), &cases).unwrap_err();
        assert_eq!(audit.bad_rejected, 0);
        let judge = AuditedJudge::new(Arc::new(Judge(true)), &cases).unwrap();
        let store = store();
        let run = run(&store, "a bad answer", TaskGrading::new().with_judge(judge));
        assert_eq!(run.evidence, RunEvidence::Judge { score: 0.0 });
        assert_eq!(tally(&store), (0.0, JUDGE_WEIGHT));
    }

    #[test]
    fn the_verifiers_tell_done_from_not_done_and_from_unknown() {
        let git = |arg: &str| CommandVerifier::new("git", [arg]).verify(None);
        assert_eq!(git("--version").unwrap().score, 1.0);
        assert_eq!(git("no-such-command").unwrap().score, 0.0);
        let nobody = CommandVerifier::new("no-such-program-at-all", [""; 0]);
        assert!(nobody.verify(None).is_err());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.txt");
        let new = FileVerifier::new(&path);
        assert_eq!(new.verify(None).unwrap().score, 0.0);
        std::fs::write(&path, "one").unwrap();
        assert_eq!(new.verify(None).unwrap().score, 1.0);
        let changed = FileVerifier::new(&path);
        assert!(changed.verify(None).is_err(), "it was already there");
        std::fs::write(&path, "two").unwrap();
        assert_eq!(changed.verify(None).unwrap().score, 1.0);

        let schema = JsonSchema::new("s")
            .with_property("total", SchemaProperty::number())
            .with_required("total");
        let json = JsonVerifier::new(schema);
        let score = |answer: &str| json.verify(Some(answer)).unwrap().score;
        assert_eq!(score("{\"total\": 3}"), 1.0);
        assert_eq!(score("```json\n{\"total\": 3}\n```"), 1.0);
        assert_eq!(score("{\"sum\": 3}"), 0.0);
        assert_eq!(score("three"), 0.0);
        assert!(json.verify(None).is_err());

        let two = "test result: ok. 3 passed; 0 failed\ntest result: ok. 12 passed; 0 failed";
        assert_eq!(tests_passed(two), 15);
        assert_eq!(tests_passed("running 0 tests"), 0);
        assert_eq!(tests_verdict(true, two).unwrap().score, 1.0);
        assert_eq!(tests_verdict(false, two).unwrap().score, 0.0);
        assert!(
            tests_verdict(true, "running 0 tests").is_err(),
            "zero tests prove nothing"
        );
    }

    #[test]
    fn several_sources_speak_in_order_and_know_the_task() {
        struct Notes(&'static str);
        impl KnowledgeProvider for Notes {
            fn enrich(&self, _: &str) -> String {
                self.0.to_string()
            }
            fn name(&self) -> &str {
                "notes"
            }
        }
        let procedures = Arc::new(ProcedureKnowledgeProvider::new(store(), MODEL));
        let chain = ChainedKnowledgeProvider::new(vec![
            Arc::new(Notes("First.")),
            Arc::new(Notes("")),
            procedures,
        ]);
        assert_eq!(chain.name(), "notes + notes + procedures");
        let said = chain.enrich_for_task(TASK, "[Tool: x] 143 bytes");
        assert!(said.starts_with("First.\n\n--- WORKFLOW"), "{said}");
        assert_eq!(chain.enrich_for_task("sing", ""), "First.");
    }
}
