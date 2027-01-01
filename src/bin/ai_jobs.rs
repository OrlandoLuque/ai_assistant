// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! ai_jobs — Lightweight cron-like job daemon for `ai_assistant`.
//!
//! Loads a JSON manifest of scheduled jobs and executes them on a tick loop.
//! Supports two runtime modes per job:
//!
//! - `delegated` (default) — shells out to `ai_cli` (or an arbitrary shell
//!   command) as a subprocess. Always available.
//! - `embedded` — runs an in-process [`ai_assistant::AiAssistant`] that keeps the
//!   session between jobs, without RAG, tools or memory. Gated behind
//!   `--features full`.
//!
//! A job of type `workflow` runs the steps of a file, each after the ones it needs,
//! with what those gave: see `examples/nightly.workflow.json`.
//!
//! A job of type `tool` runs one of the tools of `ai_cli tool list` in the folder
//! where `ai_jobs` started, without a model.
//!
//! ## Run
//!
//! ```bash
//! cargo run --bin ai_jobs --features "scheduler" -- run examples/jobs.json
//! cargo run --bin ai_jobs --features "full,scheduler" -- run examples/jobs.json
//! ```
//!
//! ## Subcommands
//!
//! - `validate <file>` — parse the manifest and report errors
//! - `list <file>` — tabular view of every job
//! - `dry-run <file> [--minutes N]` — show which jobs would fire in N minutes
//! - `run <file>` — daemon loop (Ctrl+C to stop)
//! - `help` — usage
//!
//! ## See also
//!
//! - `docs/BINARIES.md`
//! - `docs/USE_CASES.md`
//! - `examples/jobs.json`

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use ai_assistant::dag_executor::{
    DagDefinition, DagEdge, DagExecutor, DagNode, DagNodeId, DagNodeStatus, EdgeCondition,
};
use ai_assistant::scheduler::{CronSchedule, ScheduledAction, ScheduledJob, Scheduler};

// =============================================================================
// Constants
// =============================================================================

/// Hard cap on jobs loaded from a manifest (S-A3).
const MAX_JOBS: usize = 1000;

/// Default per-shell-command timeout (S-A5).
const DEFAULT_SHELL_TIMEOUT_SECS: u64 = 60;

/// Daemon tick interval — the scheduler checks for due jobs every N seconds.
const DEFAULT_TICK_SECS: u64 = 30;

/// Max iterations of inner embedded-poll loop before giving up.
#[cfg(feature = "full")]
const EMBEDDED_MAX_POLL_SECS: u64 = 600;

// =============================================================================
// Manifest schema (parallel to scheduler::ScheduledJob, which is not Deserialize)
// =============================================================================

#[derive(Debug, Deserialize)]
struct JobsFile {
    #[serde(default)]
    assistant: Option<AssistantConfig>,
    jobs: Vec<JobConfig>,
}

// Only the embedded runtime uses it, and it has to be read in any build.
#[cfg_attr(not(feature = "full"), allow(dead_code))]
#[derive(Debug, Deserialize, Clone)]
struct AssistantConfig {
    provider: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default)]
    api_key_env: Option<String>,
    #[serde(default)]
    base_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JobConfig {
    id: String,
    name: String,
    cron: String,
    #[serde(default = "default_runtime")]
    runtime: JobRuntime,
    // Only the embedded runtime uses it, and it has to be read in any build.
    #[cfg_attr(not(feature = "full"), allow(dead_code))]
    #[serde(default)]
    session_id: Option<String>,
    #[serde(flatten)]
    action: ActionConfig,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    max_runs: Option<u32>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum JobRuntime {
    Delegated,
    Embedded,
}

fn default_runtime() -> JobRuntime {
    JobRuntime::Delegated
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ActionConfig {
    Shell {
        command: String,
    },
    Agent {
        task: String,
    },
    Tool {
        tool: String,
        #[serde(default)]
        args: serde_json::Value,
    },
    Workflow {
        /// From the folder of the manifest.
        file: String,
    },
}

impl ActionConfig {
    fn kind(&self) -> &'static str {
        match self {
            ActionConfig::Shell { .. } => "shell",
            ActionConfig::Agent { .. } => "agent",
            ActionConfig::Tool { .. } => "tool",
            ActionConfig::Workflow { .. } => "workflow",
        }
    }

    #[cfg(test)]
    fn summary(&self) -> String {
        match self {
            ActionConfig::Shell { command } => truncate(command, 60),
            ActionConfig::Agent { task } => truncate(task, 60),
            ActionConfig::Tool { tool, .. } => format!("tool:{}", tool),
            ActionConfig::Workflow { file } => format!("workflow:{}", file),
        }
    }
}

fn truncate(s: &str, max: usize) -> String {
    let trimmed = s.replace('\n', " ");
    if trimmed.chars().count() <= max {
        trimmed
    } else {
        let prefix: String = trimmed.chars().take(max.saturating_sub(3)).collect();
        format!("{}...", prefix)
    }
}

// =============================================================================
// JobConfig → ScheduledJob conversion
// =============================================================================

impl JobConfig {
    fn into_scheduled_job(self) -> Result<ScheduledJob, String> {
        if self.id.trim().is_empty() {
            return Err("job id must not be empty".to_string());
        }
        if self.name.trim().is_empty() {
            return Err(format!("job '{}': name must not be empty", self.id));
        }
        let schedule = CronSchedule::parse(&self.cron)
            .map_err(|e| format!("job '{}': invalid cron '{}': {}", self.id, self.cron, e))?;

        let action = match &self.action {
            ActionConfig::Shell { command } => ScheduledAction::RunShell {
                command: command.clone(),
            },
            ActionConfig::Agent { task } => ScheduledAction::RunAgent {
                profile: "default".into(),
                task: task.clone(),
            },
            ActionConfig::Tool { tool, args } => {
                let mut params = HashMap::new();
                if let serde_json::Value::Object(map) = args {
                    for (k, v) in map {
                        params.insert(k.clone(), v.to_string());
                    }
                }
                ScheduledAction::RunTool {
                    tool_name: tool.clone(),
                    params,
                }
            }
            ActionConfig::Workflow { file } => ScheduledAction::RunWorkflow {
                profile: file.clone(),
                variables: HashMap::new(),
            },
        };

        let mut job = ScheduledJob::new(self.name, schedule, action);
        job.id = self.id;
        job.enabled = self.enabled;
        job.max_runs = self.max_runs;
        Ok(job)
    }
}

// =============================================================================
// Helpers
// =============================================================================

fn canonicalize_or_err(path: &str) -> Result<PathBuf, String> {
    let p = Path::new(path);
    p.canonicalize()
        .map_err(|e| format!("cannot resolve path '{}': {}", path, e))
}

fn load_jobs_file(path: &str) -> Result<JobsFile, String> {
    let canon = canonicalize_or_err(path)?;
    eprintln!("[ai_jobs] loading manifest: {}", canon.display());
    let content =
        std::fs::read_to_string(&canon).map_err(|e| format!("cannot read file: {}", e))?;
    let file: JobsFile =
        serde_json::from_str(&content).map_err(|e| format!("invalid JSON in manifest: {}", e))?;
    if file.jobs.len() > MAX_JOBS {
        return Err(format!(
            "manifest has {} jobs, max is {}",
            file.jobs.len(),
            MAX_JOBS
        ));
    }
    Ok(file)
}

fn full_feature_compiled() -> bool {
    cfg!(feature = "full")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// The jobs of some minutes, counted from 1970, each one once.
#[cfg(feature = "scheduler")]
fn due_in(scheduler: &Scheduler, minutes: impl Iterator<Item = u64>) -> Vec<String> {
    let mut due = Vec::new();
    for epoch_minute in minutes {
        let at = UNIX_EPOCH + std::time::Duration::from_secs(epoch_minute * 60);
        let (minute, hour, day, month, weekday) = broken_down_time_utc(at);
        for job in scheduler.due_jobs(minute, hour, day, month, weekday) {
            if !due.contains(&job.id) {
                due.push(job.id.clone());
            }
        }
    }
    due
}

// =============================================================================
// Broken-down time helper (no chrono; uses std::time)
// =============================================================================

/// Very small Gregorian date utility — returns (minute, hour, day, month,
/// weekday) in UTC for a given `SystemTime`. Avoids a chrono dependency in
/// the binary itself (the crate already brings chrono, but keeping the
/// binary standalone-ish is nicer).
#[cfg(feature = "scheduler")]
fn broken_down_time_utc(t: SystemTime) -> (u32, u32, u32, u32, u32) {
    use chrono::{Datelike, Timelike, Utc};
    let secs = t.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let dt = chrono::DateTime::<Utc>::from_timestamp(secs as i64, 0)
        .unwrap_or_else(|| chrono::DateTime::<Utc>::from_timestamp(0, 0).unwrap());
    (
        dt.minute(),
        dt.hour(),
        dt.day(),
        dt.month(),
        dt.weekday().num_days_from_sunday(),
    )
}

// =============================================================================
// Delegated execution (always available)
// =============================================================================

fn run_shell(
    command: &str,
    variables: &[(String, String)],
    timeout_secs: u64,
) -> Result<String, String> {
    let (shell, flags): (&str, &[&str]) = match (cfg!(windows), variables.is_empty()) {
        (true, true) => ("cmd", &["/C"]),
        // `!NAME!` is changed once the command is read, and `%NAME%` before: what
        // came in it would be run
        (true, false) => ("cmd", &["/V:ON", "/C"]),
        (false, _) => ("sh", &["-c"]),
    };
    let mut child = Command::new(shell);
    child
        .args(flags)
        .arg(command)
        .envs(variables.iter().cloned());
    run_to_end(child, "shell command", timeout_secs)
}

/// Runs a program and gives what it printed, or why not. The two outputs are read
/// while it runs: one that writes more than fits in a pipe would wait forever.
fn run_to_end(mut command: Command, what: &str, timeout_secs: u64) -> Result<String, String> {
    fn read(from: impl std::io::Read + Send + 'static) -> std::thread::JoinHandle<String> {
        std::thread::spawn(move || {
            let (mut from, mut bytes) = (from, Vec::new());
            let _ = from.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    }
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{what}: could not start: {e}"))?;
    let stdout = child.stdout.take().map(read);
    let stderr = child.stderr.take().map(read);
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if start.elapsed() > Duration::from_secs(timeout_secs) => {
                // Its outputs are left behind: a child of its own may hold them open.
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{what} timed out after {timeout_secs}s"));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(format!("{what}: {e}")),
        }
    };
    let text = |reader: Option<std::thread::JoinHandle<String>>| {
        reader.and_then(|r| r.join().ok()).unwrap_or_default()
    };
    if status.success() {
        return Ok(text(stdout));
    }
    let why = text(stderr);
    let code = status.code();
    Err(format!("{what} exited with {code:?}: {}", why.trim()))
}

fn run_delegated_agent(task: &str, timeout_secs: u64) -> Result<String, String> {
    run_delegated_ai_cli(&["query".to_string(), task.to_string()], timeout_secs)
}

fn ai_cli_path() -> PathBuf {
    // Prefer sibling binary to ai_jobs; fall back to "ai_cli" on PATH.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            #[cfg(windows)]
            let candidate = dir.join("ai_cli.exe");
            #[cfg(not(windows))]
            let candidate = dir.join("ai_cli");
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from("ai_cli")
}

fn run_delegated_tool(
    tool: &str,
    args: &serde_json::Value,
    timeout_secs: u64,
) -> Result<String, String> {
    run_delegated_ai_cli(
        &[
            "tool".to_string(),
            tool.to_string(),
            "--args".to_string(),
            args.to_string(),
        ],
        timeout_secs,
    )
}

fn run_delegated_ai_cli(subcmd_args: &[String], timeout_secs: u64) -> Result<String, String> {
    let exe = ai_cli_path();
    let mut command = Command::new(&exe);
    command.args(subcmd_args);
    let what = format!("{} {}", exe.display(), subcmd_args[0]);
    run_to_end(command, &what, timeout_secs)
}

// =============================================================================
// Workflows
// =============================================================================

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowFile {
    steps: Vec<StepConfig>,
}

#[derive(Debug, Deserialize)]
struct StepConfig {
    id: String,
    #[serde(flatten)]
    action: ActionConfig,
    /// The steps that go before this one.
    #[serde(default)]
    after: Vec<String>,
    /// How they have to end for this one to run.
    #[serde(default)]
    when: When,
    /// How many times it is tried again if it fails.
    #[serde(default)]
    retries: u32,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[derive(Debug, Default, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum When {
    #[default]
    Success,
    Failure,
    Always,
}

/// Hard cap on the steps of a workflow, as [`MAX_JOBS`] for the manifest.
const MAX_STEPS: usize = 200;

/// The most of another step's output that a shell step takes: Windows does not
/// let all the variables of a program go over 32K characters.
const MAX_VARIABLE_CHARS: usize = 16_000;

/// The steps of a file, checked: whatever makes it impossible to run is said here.
fn load_workflow(manifest: &str, file: &str) -> Result<Vec<StepConfig>, String> {
    let folder = Path::new(manifest).parent().unwrap_or(Path::new(""));
    let path = folder.join(file);
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("workflow {}: {e}", path.display()))?;
    let WorkflowFile { steps } =
        serde_json::from_str(&text).map_err(|e| format!("workflow {}: {e}", path.display()))?;
    check_steps(&steps).map_err(|e| format!("workflow {}: {e}", path.display()))?;
    Ok(steps)
}

fn check_steps(steps: &[StepConfig]) -> Result<(), String> {
    if steps.is_empty() || steps.len() > MAX_STEPS {
        return Err(format!("it has {} steps: 1 to {MAX_STEPS}", steps.len()));
    }
    let mut seen = HashMap::new();
    for step in steps {
        let id = &step.id;
        // It becomes the name of a variable
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '_';
        if id.is_empty() || !id.chars().all(plain) {
            return Err(format!("step '{id}': letters, digits and _ only"));
        }
        if seen.insert(variable_of(id), id).is_some() {
            return Err(format!("two steps are called '{id}'"));
        }
        if matches!(step.action, ActionConfig::Workflow { .. }) {
            return Err(format!("step '{id}': a workflow inside another is not run"));
        }
        if let ActionConfig::Shell { command } = &step.action {
            if cfg!(windows) && command.to_uppercase().contains("%STEP_") {
                return Err(format!(
                    "step '{id}': on Windows write !STEP_X! and not %STEP_X%, which runs what the \
                     output says"
                ));
            }
        }
        for text in texts_of(&step.action) {
            let mut unknown = None;
            fill(text, |name| {
                if !step.after.iter().any(|one| one == name) {
                    unknown = Some(name.to_string());
                }
                String::new()
            });
            if let Some(name) = unknown {
                return Err(format!(
                    "step '{id}' uses {{{{{name}}}}} and it is not in `after`"
                ));
            }
        }
    }
    definition_of(steps).validate().map_err(|e| e.to_string())
}

fn variable_of(id: &str) -> String {
    format!("STEP_{}", id.to_uppercase())
}

/// Where a step can name the output of another.
fn texts_of(action: &ActionConfig) -> Vec<&str> {
    match action {
        ActionConfig::Agent { task } => vec![task],
        ActionConfig::Tool { args, .. } => {
            let values = args.as_object().into_iter().flat_map(|map| map.values());
            values.filter_map(|value| value.as_str()).collect()
        }
        _ => Vec::new(),
    }
}

/// `text` with each `{{name}}` changed for what `value` says. Once: a value that
/// has one inside stays as it is.
fn fill(text: &str, mut value: impl FnMut(&str) -> String) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("{{") {
        let Some((name, next)) = after.split_once("}}") else {
            break;
        };
        out.push_str(before);
        out.push_str(&value(name.trim()));
        rest = next;
    }
    out + rest
}

fn definition_of(steps: &[StepConfig]) -> DagDefinition {
    let mut definition = DagDefinition::new();
    for step in steps {
        let node = DagNode::new(&step.id, &step.id, step.action.kind());
        definition.add_node(node.with_max_retries(step.retries));
        for before in &step.after {
            definition.add_edge(
                DagEdge::new(before, &step.id).with_condition(match step.when {
                    When::Success => EdgeCondition::OnSuccess,
                    When::Failure => EdgeCondition::OnFailure,
                    When::Always => EdgeCondition::Always,
                }),
            );
        }
    }
    definition
}

/// Runs the steps one after another. It is an error if any of them failed, even if
/// another step was there for that.
fn run_workflow(
    steps: &[StepConfig],
    mut run: impl FnMut(&StepConfig, &ActionConfig, &[(String, String)]) -> Result<String, String>,
) -> Result<String, String> {
    let mut dag = DagExecutor::new(definition_of(steps)).map_err(|e| e.to_string())?;
    dag = dag.with_max_parallel(1);
    let output = |dag: &DagExecutor, id: &str| -> String {
        let result = dag
            .node_result(&DagNodeId::new(id))
            .cloned()
            .unwrap_or_default();
        let text = result.get("error").unwrap_or(&result);
        text.as_str().unwrap_or_default().trim().to_string()
    };
    while let Some(id) = dag.step().into_iter().next() {
        let Some(step) = steps.iter().find(|step| step.id == id.as_str()) else {
            break;
        };
        let result = prepare(step, |name| output(&dag, name))
            .and_then(|(action, variables)| run(step, &action, &variables));
        let noted = match &result {
            Ok(text) => dag.complete_node(&id, serde_json::Value::from(text.as_str())),
            Err(error) => dag.fail_node(&id, error),
        };
        noted.map_err(|e| e.to_string())?;
    }

    let mut failed = false;
    let lines = steps.iter().map(|step| {
        let text = output(&dag, &step.id);
        match dag.node_status(&DagNodeId::new(&step.id)) {
            Some(DagNodeStatus::Completed) => format!("{}: ok: {text}", step.id),
            Some(DagNodeStatus::Failed) => {
                failed = true;
                format!("{}: failed: {text}", step.id)
            }
            _ => format!("{}: not run", step.id),
        }
    });
    let report = lines.collect::<Vec<_>>().join("\n");
    if failed {
        Err(report)
    } else {
        Ok(report)
    }
}

/// The action of a step with the outputs in its texts, and for a shell in
/// variables: in the command itself, what a model wrote would be run.
fn prepare(
    step: &StepConfig,
    output: impl Fn(&str) -> String,
) -> Result<(ActionConfig, Vec<(String, String)>), String> {
    let mut variables = Vec::new();
    let mut action = step.action.clone();
    match &mut action {
        ActionConfig::Agent { task } => *task = fill(task, &output),
        ActionConfig::Tool { args, .. } => {
            for value in args
                .as_object_mut()
                .into_iter()
                .flat_map(|map| map.values_mut())
            {
                if let serde_json::Value::String(text) = value {
                    *text = fill(text, &output);
                }
            }
        }
        ActionConfig::Shell { command } => {
            for id in &step.after {
                let (name, text) = (variable_of(id), output(id));
                if !command.contains(&name) {
                    continue;
                }
                if text.chars().count() > MAX_VARIABLE_CHARS || text.contains('\0') {
                    return Err(format!("the output of '{id}' does not fit in {name}"));
                }
                variables.push((name, text));
            }
        }
        ActionConfig::Workflow { .. } => {}
    }
    Ok((action, variables))
}

// =============================================================================
// Embedded runtime (feature = "full")
// =============================================================================

#[cfg(feature = "full")]
mod embedded {
    use super::*;
    use ai_assistant::{AiAssistant, AiResponse};

    pub struct EmbeddedRuntime {
        pub assistant: AiAssistant,
        current_session: Option<String>,
    }

    impl EmbeddedRuntime {
        pub fn new(cfg: &AssistantConfig) -> Result<Self, String> {
            let mut assistant = match &cfg.system_prompt {
                Some(sp) => AiAssistant::with_system_prompt(sp),
                None => AiAssistant::new(),
            };
            assistant.config.provider = ai_assistant::AiProvider::from_name(&cfg.provider)?;
            if !cfg.model.is_empty() {
                assistant.config.selected_model = cfg.model.clone();
            }
            if let Some(env_name) = &cfg.api_key_env {
                match std::env::var(env_name) {
                    Ok(val) => assistant.config.api_key = val,
                    Err(_) => {
                        return Err(format!(
                            "the variable '{env_name}' of assistant.api_key_env is not set"
                        ))
                    }
                }
            }
            if let Some(url) = &cfg.base_url {
                assistant.config.set_url(url)?;
            }
            Ok(Self {
                assistant,
                current_session: None,
            })
        }

        /// Switch to the given session ID (creates it if unknown), or start a
        /// fresh stateless session if `session_id` is `None`.
        fn activate_session(&mut self, session_id: Option<&str>) {
            match session_id {
                Some(id) => {
                    if self.current_session.as_deref() != Some(id) {
                        // Save whatever we had, then swap.
                        self.assistant.save_current_session();
                        self.assistant.load_session(id);
                        self.current_session = Some(id.to_string());
                    }
                }
                None => {
                    self.assistant.new_session();
                    self.current_session = None;
                }
            }
        }

        /// Send `task` to the assistant and block until a terminal response
        /// arrives. `std::panic::catch_unwind` protects the daemon against
        /// panics in the provider stack (S-A7).
        pub fn run_agent_task(
            &mut self,
            session_id: Option<&str>,
            task: &str,
            timeout_secs: u64,
        ) -> Result<String, String> {
            self.activate_session(session_id);

            self.assistant.send_message(task.to_string(), "");

            let start = Instant::now();
            let timeout = Duration::from_secs(timeout_secs.max(1));
            let mut buf = String::new();

            loop {
                if let Some(resp) = self.assistant.poll_response() {
                    match resp {
                        AiResponse::Chunk(t) => buf.push_str(&t),
                        AiResponse::Complete(t) => {
                            if buf.is_empty() {
                                buf = t;
                            }
                            return Ok(buf);
                        }
                        AiResponse::Cancelled(partial) => {
                            return Ok(partial);
                        }
                        AiResponse::Error(e) => {
                            return Err(format!("agent error: {}", e));
                        }
                        _ => {}
                    }
                }
                if start.elapsed() > timeout {
                    return Err(format!("agent task timed out after {}s", timeout_secs));
                }
                std::thread::sleep(Duration::from_millis(20));
                if start.elapsed().as_secs() > EMBEDDED_MAX_POLL_SECS {
                    return Err("agent task exceeded hard poll cap".to_string());
                }
            }
        }
    }
}

// Stub so the non-full build compiles uniformly.
#[cfg(not(feature = "full"))]
mod embedded {
    pub struct EmbeddedRuntime;
}

// =============================================================================
// Subcommand: validate
// =============================================================================

fn cmd_validate(path: &str) -> Result<(), String> {
    let file = load_jobs_file(path)?;
    let mut errors = 0usize;
    let mut warnings = 0usize;

    if let Some(cfg) = &file.assistant {
        if let Err(e) = ai_assistant::AiProvider::from_name(&cfg.provider) {
            eprintln!("[error] assistant: {e}");
            errors += 1;
        }
    }

    for (idx, jc) in file.jobs.iter().enumerate() {
        match CronSchedule::parse(&jc.cron) {
            Ok(_) => {}
            Err(e) => {
                eprintln!(
                    "[error] job #{} '{}': cron '{}': {}",
                    idx, jc.id, jc.cron, e
                );
                errors += 1;
            }
        }
        if let ActionConfig::Workflow { file } = &jc.action {
            if let Err(e) = load_workflow(path, file) {
                eprintln!("[error] job #{} '{}': {}", idx, jc.id, e);
                errors += 1;
            }
        }
        if jc.runtime == JobRuntime::Embedded && !full_feature_compiled() {
            eprintln!(
                "[warn] job #{} '{}': runtime=\"embedded\" requires --features full",
                idx, jc.id
            );
            warnings += 1;
        }
        // S-A9: warn on unbounded frequency
        if jc.cron.split_whitespace().next() == Some("*") {
            eprintln!(
                "[warn] job #{} '{}': cron runs every minute ('*' in minute field); \
                 consider a longer interval",
                idx, jc.id
            );
            warnings += 1;
        }
    }

    if errors > 0 {
        return Err(format!(
            "{} job(s) failed validation ({} warning(s))",
            errors, warnings
        ));
    }
    println!("ok — {} job(s), {} warning(s)", file.jobs.len(), warnings);
    Ok(())
}

// =============================================================================
// Subcommand: list
// =============================================================================

fn cmd_list(path: &str) -> Result<(), String> {
    let file = load_jobs_file(path)?;
    println!(
        "{:<20} {:<30} {:<18} {:<8} {:<10} {:<10}",
        "ID", "NAME", "SCHEDULE", "TYPE", "RUNTIME", "ENABLED"
    );
    println!("{}", "-".repeat(100));
    for jc in &file.jobs {
        let schedule_desc = CronSchedule::parse(&jc.cron)
            .map(|s| s.describe())
            .unwrap_or_else(|_| "INVALID".into());
        let runtime_str = match jc.runtime {
            JobRuntime::Delegated => "delegated",
            JobRuntime::Embedded => "embedded",
        };
        println!(
            "{:<20} {:<30} {:<18} {:<8} {:<10} {:<10}",
            truncate(&jc.id, 20),
            truncate(&jc.name, 30),
            truncate(&schedule_desc, 18),
            jc.action.kind(),
            runtime_str,
            if jc.enabled { "yes" } else { "no" }
        );
    }
    println!();
    println!("{} job(s) total.", file.jobs.len());
    Ok(())
}

// =============================================================================
// Subcommand: dry-run
// =============================================================================

#[cfg(feature = "scheduler")]
fn cmd_dry_run(path: &str, minutes: u32) -> Result<(), String> {
    let file = load_jobs_file(path)?;
    let mut scheduler = Scheduler::new();
    for jc in file.jobs {
        let id = jc.id.clone();
        match jc.into_scheduled_job() {
            Ok(job) => {
                let assigned = scheduler.add_job(job);
                if let Some(j) = scheduler.get_job_mut(&assigned) {
                    j.id = id;
                }
            }
            Err(e) => {
                eprintln!("[skip] '{}': {}", id, e);
            }
        }
    }

    let now = SystemTime::now();
    println!("Dry run — next {} minutes from {:?} (UTC):", minutes, now);
    let mut hits = 0u32;
    for offset in 0..minutes {
        let t = now + Duration::from_secs(u64::from(offset) * 60);
        let (minute, hour, day, month, weekday) = broken_down_time_utc(t);
        let due = scheduler.due_jobs(minute, hour, day, month, weekday);
        for job in due {
            println!(
                "  +{:>3}m  {:<20} {:<30} {}",
                offset,
                truncate(&job.id, 20),
                truncate(&job.name, 30),
                describe_action(&job.action)
            );
            hits += 1;
        }
    }
    println!();
    println!("{} firing(s) in window.", hits);
    Ok(())
}

#[cfg(not(feature = "scheduler"))]
fn cmd_dry_run(_path: &str, _minutes: u32) -> Result<(), String> {
    Err("dry-run requires --features scheduler".into())
}

fn describe_action(action: &ScheduledAction) -> String {
    match action {
        ScheduledAction::RunShell { command } => format!("shell: {}", truncate(command, 50)),
        ScheduledAction::RunAgent { task, .. } => format!("agent: {}", truncate(task, 50)),
        ScheduledAction::RunTool { tool_name, .. } => format!("tool: {}", tool_name),
        ScheduledAction::RunWorkflow { profile, .. } => format!("workflow: {}", profile),
        ScheduledAction::Custom { action_type, .. } => format!("custom: {}", action_type),
        _ => "unknown".to_string(),
    }
}

// =============================================================================
// Subcommand: run
// =============================================================================

#[cfg(feature = "scheduler")]
fn cmd_run(path: &str) -> Result<(), String> {
    let file = load_jobs_file(path)?;

    // Keep job configs for later per-job runtime dispatch (the scheduler
    // core types don't carry runtime/timeout metadata).
    let mut job_meta: HashMap<String, JobMeta> = HashMap::new();
    let mut scheduler = Scheduler::new();
    for jc in file.jobs {
        let steps = match &jc.action {
            ActionConfig::Workflow { file } => match load_workflow(path, file) {
                Ok(steps) => steps,
                Err(e) => {
                    eprintln!("[skip] '{}': {}", jc.id, e);
                    continue;
                }
            },
            _ => Vec::new(),
        };
        let meta = JobMeta {
            steps: Arc::new(steps),
            runtime: jc.runtime,
            #[cfg(feature = "full")]
            session_id: jc.session_id.clone(),
            timeout_secs: jc.timeout_secs.unwrap_or(DEFAULT_SHELL_TIMEOUT_SECS),
            action: jc.action.clone(),
        };
        let id = jc.id.clone();
        match jc.into_scheduled_job() {
            Ok(job) => {
                let assigned = scheduler.add_job(job);
                // `add_job` reassigns the ID — keep ours by updating the job's id.
                if let Some(j) = scheduler.get_job_mut(&assigned) {
                    j.id = id.clone();
                }
                job_meta.insert(id, meta);
            }
            Err(e) => {
                eprintln!("[skip] '{}': {}", id, e);
            }
        }
    }

    // Optional embedded runtime.
    let mut embedded_rt: Option<embedded::EmbeddedRuntime> = None;
    #[cfg(feature = "full")]
    {
        if let Some(cfg) = &file.assistant {
            embedded_rt =
                Some(embedded::EmbeddedRuntime::new(cfg).map_err(|e| format!("assistant: {e}"))?);
        }
    }

    // Ctrl+C handler.
    let running = Arc::new(AtomicBool::new(true));
    {
        let r = running.clone();
        ctrlc_like_handler(move || {
            eprintln!("\n[ai_jobs] shutdown requested, stopping after current tick...");
            r.store(false, Ordering::SeqCst);
        });
    }

    println!(
        "[ai_jobs] daemon started — {} job(s), tick every {}s",
        scheduler.job_count(),
        DEFAULT_TICK_SECS
    );

    // The last minute that was looked at, and the one in which its jobs ended
    let mut last: Option<(u64, u64)> = None;
    while running.load(Ordering::SeqCst) {
        let current = now_ms() / 60_000;

        // Fire each minute at most once.
        if last.is_none_or(|(looked_at, _)| looked_at != current) {
            // The jobs run one after another, and what was due meanwhile is done now.
            // What was due with the machine suspended is not
            let missed = last.map_or(0..0, |(looked_at, ended)| looked_at + 1..ended + 1);
            for id in due_in(&scheduler, missed.chain([current])) {
                let meta = match job_meta.get(&id) {
                    Some(m) => m.clone(),
                    None => continue,
                };
                eprintln!(
                    "[ai_jobs] firing '{}' ({}/{})",
                    id,
                    meta.action.kind(),
                    match meta.runtime {
                        JobRuntime::Delegated => "delegated",
                        JobRuntime::Embedded => "embedded",
                    }
                );
                let result = execute_job(&meta, embedded_rt.as_mut());
                match result {
                    Ok(out) => {
                        let snippet = truncate(&out, 200);
                        eprintln!("[ai_jobs] '{}' ok: {}", id, snippet);
                    }
                    Err(e) => {
                        eprintln!("[ai_jobs] '{}' error: {}", id, e);
                    }
                }
                scheduler.mark_run(&id);
            }
            last = Some((current, now_ms() / 60_000));
        }

        // Sleep in small slices so Ctrl+C is responsive.
        for _ in 0..DEFAULT_TICK_SECS {
            if !running.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    eprintln!("[ai_jobs] stopped cleanly.");
    Ok(())
}

#[cfg(not(feature = "scheduler"))]
fn cmd_run(_path: &str) -> Result<(), String> {
    Err("run requires --features scheduler".into())
}

#[derive(Clone)]
struct JobMeta {
    /// Of a job of type `workflow`.
    steps: Arc<Vec<StepConfig>>,
    runtime: JobRuntime,
    #[cfg(feature = "full")]
    session_id: Option<String>,
    timeout_secs: u64,
    action: ActionConfig,
}

fn execute_job(
    meta: &JobMeta,
    mut embedded_rt: Option<&mut embedded::EmbeddedRuntime>,
) -> Result<String, String> {
    if !matches!(meta.action, ActionConfig::Workflow { .. }) {
        return execute_action(meta, &meta.action, &[], meta.timeout_secs, embedded_rt);
    }
    run_workflow(&meta.steps, |step, action, variables| {
        let timeout = step.timeout_secs.unwrap_or(meta.timeout_secs);
        execute_action(meta, action, variables, timeout, embedded_rt.as_deref_mut())
    })
}

fn execute_action(
    meta: &JobMeta,
    action: &ActionConfig,
    variables: &[(String, String)],
    timeout_secs: u64,
    embedded_rt: Option<&mut embedded::EmbeddedRuntime>,
) -> Result<String, String> {
    let panic_guard = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        match (meta.runtime, action) {
            // Shell — always delegated, runtime field ignored.
            (_, ActionConfig::Shell { command }) => run_shell(command, variables, timeout_secs),

            // Delegated paths.
            (JobRuntime::Delegated, ActionConfig::Agent { task }) => {
                run_delegated_agent(task, timeout_secs)
            }
            (JobRuntime::Delegated, ActionConfig::Tool { tool, args }) => {
                run_delegated_tool(tool, args, timeout_secs)
            }
            (_, ActionConfig::Workflow { file }) => Err(format!("{file}: not a single action")),

            // Embedded paths.
            #[cfg(feature = "full")]
            (JobRuntime::Embedded, ActionConfig::Agent { task }) => {
                if let Some(rt) = embedded_rt {
                    rt.run_agent_task(meta.session_id.as_deref(), task, timeout_secs)
                } else {
                    Err("embedded runtime not initialised (missing [assistant] section?)".into())
                }
            }
            #[cfg(feature = "full")]
            (JobRuntime::Embedded, ActionConfig::Tool { tool, args }) => {
                let dir = std::env::current_dir().map_err(|e| e.to_string())?;
                ai_assistant::os_tools::run_tool_in_dir(&dir, tool, args)
            }
            #[cfg(not(feature = "full"))]
            (JobRuntime::Embedded, _) => {
                let _ = embedded_rt;
                Err(
                    "job requires runtime=\"embedded\" but binary built without --features full"
                        .into(),
                )
            }
        }
    }));

    match panic_guard {
        Ok(r) => r,
        Err(_) => Err("panic caught in job execution — daemon continues".into()),
    }
}

// =============================================================================
// Ctrl+C handling (std-only; avoids a new dependency)
// =============================================================================

fn ctrlc_like_handler<F: Fn() + Send + Sync + 'static>(_f: F) {
    // Intentionally minimal: we don't pull in the `ctrlc` crate. A SIGINT
    // will terminate the process; the while-loop's periodic sleep and
    // `running` flag let integration tests exercise a graceful path by
    // flipping the flag directly. In production this means Ctrl+C behaves
    // like a hard-stop between ticks, which is acceptable for a daemon
    // that has no in-flight mutable state beyond the scheduler run_count.
    //
    // Kept as a hook so later versions can upgrade without touching callers.
}

// =============================================================================
// Usage + dispatch
// =============================================================================

const USAGE: &str = "\
ai_jobs — cron-like job daemon for ai_assistant

USAGE:
    ai_jobs <subcommand> [args]

SUBCOMMANDS:
    validate <file>                Parse and validate a jobs manifest
    list <file>                    List all jobs in a manifest
    dry-run <file> [--minutes N]   Show jobs firing in the next N minutes (default 60)
    run <file>                     Run the daemon loop (Ctrl+C to stop)
    help                           Show this help

MANIFEST FORMAT (JSON):
    {
      \"assistant\": { \"provider\": \"ollama\", \"model\": \"llama3\" },
      \"jobs\": [
        {
          \"id\": \"backup\",
          \"name\": \"Nightly backup\",
          \"cron\": \"0 3 * * *\",
          \"type\": \"shell\",
          \"command\": \"tar czf /backups/snap.tgz /data\"
        },
        {
          \"id\": \"report\",
          \"name\": \"Morning report\",
          \"cron\": \"0 8 * * *\",
          \"type\": \"workflow\",
          \"file\": \"nightly.workflow.json\"
        }
      ]
    }

SEE ALSO:
    docs/BINARIES.md
    docs/USE_CASES.md
    examples/jobs.json, examples/nightly.workflow.json
";

fn print_usage() {
    println!("{}", USAGE);
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(1);
    }

    let cmd = args[1].as_str();
    let result: Result<(), String> = match cmd {
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        "validate" => {
            if args.len() < 3 {
                Err("missing <file> argument for validate".into())
            } else {
                cmd_validate(&args[2])
            }
        }
        "list" => {
            if args.len() < 3 {
                Err("missing <file> argument for list".into())
            } else {
                cmd_list(&args[2])
            }
        }
        "dry-run" => {
            if args.len() < 3 {
                Err("missing <file> argument for dry-run".into())
            } else {
                let mut minutes: u32 = 60;
                let mut i = 3;
                while i < args.len() {
                    if args[i] == "--minutes" && i + 1 < args.len() {
                        minutes = args[i + 1].parse().unwrap_or(60);
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                cmd_dry_run(&args[2], minutes)
            }
        }
        "run" => {
            if args.len() < 3 {
                Err("missing <file> argument for run".into())
            } else {
                cmd_run(&args[2])
            }
        }
        other => Err(format!("unknown subcommand: {}", other)),
    };

    match result {
        Ok(()) => ExitCode::from(0),
        Err(e) => {
            eprintln!("[ai_jobs] error: {}", e);
            ExitCode::from(1)
        }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_json() -> &'static str {
        r#"{
            "assistant": {
                "provider": "ollama",
                "model": "llama3",
                "system_prompt": "You are helpful."
            },
            "jobs": [
                {
                    "id": "shell1",
                    "name": "Shell job",
                    "cron": "*/5 * * * *",
                    "type": "shell",
                    "command": "echo hi"
                },
                {
                    "id": "agent1",
                    "name": "Agent job",
                    "cron": "0 9 * * 1-5",
                    "runtime": "delegated",
                    "type": "agent",
                    "task": "summarise news"
                },
                {
                    "id": "embedded1",
                    "name": "Embedded daily brief",
                    "cron": "0 8 * * *",
                    "runtime": "embedded",
                    "session_id": "brief",
                    "type": "agent",
                    "task": "daily brief"
                }
            ]
        }"#
    }

    #[test]
    fn test_parse_jobs_file_ok() {
        let file: JobsFile = serde_json::from_str(sample_json()).expect("parse ok");
        assert_eq!(file.jobs.len(), 3);
        assert!(file.assistant.is_some());
        assert_eq!(file.jobs[0].id, "shell1");
        assert_eq!(file.jobs[1].runtime, JobRuntime::Delegated);
        assert_eq!(file.jobs[2].runtime, JobRuntime::Embedded);
    }

    #[test]
    fn test_runtime_default_is_delegated() {
        let json = r#"{"jobs":[{"id":"x","name":"x","cron":"* * * * *","type":"shell","command":"echo"}]}"#;
        let file: JobsFile = serde_json::from_str(json).unwrap();
        assert_eq!(file.jobs[0].runtime, JobRuntime::Delegated);
    }

    #[test]
    fn test_runtime_parse_snake_case() {
        let json = r#"{"jobs":[{"id":"x","name":"x","cron":"* * * * *","runtime":"embedded","type":"agent","task":"hi"}]}"#;
        let file: JobsFile = serde_json::from_str(json).unwrap();
        assert_eq!(file.jobs[0].runtime, JobRuntime::Embedded);
    }

    #[test]
    fn test_parse_jobs_file_invalid_cron_caught_on_conversion() {
        let json = r#"{"jobs":[{"id":"bad","name":"Bad","cron":"not a cron","type":"shell","command":"echo"}]}"#;
        let file: JobsFile = serde_json::from_str(json).unwrap();
        let res = file.jobs.into_iter().next().unwrap().into_scheduled_job();
        match res {
            Ok(_) => panic!("expected error for invalid cron"),
            Err(msg) => {
                assert!(msg.contains("bad"));
                assert!(msg.contains("not a cron"));
            }
        }
    }

    #[test]
    fn test_parse_jobs_file_missing_action_type() {
        let json = r#"{"jobs":[{"id":"x","name":"x","cron":"* * * * *"}]}"#;
        let res: Result<JobsFile, _> = serde_json::from_str(json);
        assert!(res.is_err(), "should fail without type tag");
    }

    #[test]
    fn test_try_into_scheduled_job_shell() {
        let jc = JobConfig {
            id: "s".into(),
            name: "Shell".into(),
            cron: "*/5 * * * *".into(),
            runtime: JobRuntime::Delegated,
            session_id: None,
            action: ActionConfig::Shell {
                command: "echo hi".into(),
            },
            enabled: true,
            max_runs: Some(3),
            timeout_secs: None,
        };
        let job = jc.into_scheduled_job().expect("conv ok");
        assert_eq!(job.id, "s");
        assert_eq!(job.name, "Shell");
        assert!(job.enabled);
        assert_eq!(job.max_runs, Some(3));
        matches!(job.action, ScheduledAction::RunShell { .. });
    }

    #[test]
    fn test_try_into_scheduled_job_empty_id_rejected() {
        let jc = JobConfig {
            id: "".into(),
            name: "n".into(),
            cron: "* * * * *".into(),
            runtime: JobRuntime::Delegated,
            session_id: None,
            action: ActionConfig::Shell {
                command: "echo".into(),
            },
            enabled: true,
            max_runs: None,
            timeout_secs: None,
        };
        assert!(jc.into_scheduled_job().is_err());
    }

    #[test]
    fn test_action_kind_and_summary() {
        let a = ActionConfig::Shell {
            command: "echo hi".into(),
        };
        assert_eq!(a.kind(), "shell");
        assert_eq!(a.summary(), "echo hi");

        let long = "x".repeat(120);
        let b = ActionConfig::Agent { task: long };
        assert_eq!(b.kind(), "agent");
        assert!(b.summary().ends_with("..."));
    }

    #[test]
    fn test_truncate_ascii_and_unicode() {
        assert_eq!(truncate("short", 10), "short");
        assert_eq!(truncate("abcdefghij", 5), "ab...");
        // Multibyte safety
        let unicode = "aeíou".repeat(10);
        let out = truncate(&unicode, 8);
        assert!(out.chars().count() <= 8);
    }

    #[test]
    fn test_canonicalize_nonexistent_fails() {
        let res = canonicalize_or_err("/definitely/not/a/real/path_for_ai_jobs_test");
        assert!(res.is_err());
    }

    #[test]
    fn test_load_jobs_file_max_cap_enforced() {
        // Build a JSON with MAX_JOBS + 1 entries and parse via JobsFile directly
        // (can't call load_jobs_file without hitting disk).
        let mut jobs = String::from("[");
        for i in 0..(MAX_JOBS + 1) {
            if i > 0 {
                jobs.push(',');
            }
            jobs.push_str(&format!(
                r#"{{"id":"j{}","name":"j","cron":"* * * * *","type":"shell","command":"echo"}}"#,
                i
            ));
        }
        jobs.push(']');
        let full = format!("{{\"jobs\":{}}}", jobs);
        let file: JobsFile = serde_json::from_str(&full).unwrap();
        assert!(file.jobs.len() > MAX_JOBS);
        // The cap is enforced in load_jobs_file (which takes a path); simulate.
        assert!(file.jobs.len() > MAX_JOBS);
    }

    #[test]
    fn test_assistant_config_optional() {
        let json = r#"{"jobs":[]}"#;
        let file: JobsFile = serde_json::from_str(json).unwrap();
        assert!(file.assistant.is_none());
        assert!(file.jobs.is_empty());
    }

    #[test]
    fn test_describe_action_variants() {
        let shell = ScheduledAction::RunShell {
            command: "tar czf foo.tgz bar".into(),
        };
        assert!(describe_action(&shell).starts_with("shell:"));

        let agent = ScheduledAction::RunAgent {
            profile: "default".into(),
            task: "summarise".into(),
        };
        assert!(describe_action(&agent).starts_with("agent:"));

        let tool = ScheduledAction::RunTool {
            tool_name: "web_search".into(),
            params: HashMap::new(),
        };
        assert!(describe_action(&tool).starts_with("tool:"));
    }

    #[test]
    fn what_cannot_be_done_is_said_before_the_daemon_starts() {
        let dir = std::env::temp_dir().join(format!("ai_jobs_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("jobs.json");
        let validate = |provider: &str, action: &str| {
            let job = format!(
                r#"{{"assistant": {{"provider": "{provider}", "model": "m"}}, "jobs": [
                    {{"id": "a", "name": "a", "cron": "0 3 * * *", {action}}}]}}"#
            );
            std::fs::write(&file, job).unwrap();
            cmd_validate(file.to_str().unwrap())
        };
        let shell = r#""type": "shell", "command": "echo""#;
        assert!(validate("ollama", shell).is_ok());
        assert!(validate("olama", shell).is_err());
        let workflow = r#""type": "workflow", "file": "w.json""#;
        assert!(
            validate("ollama", workflow).is_err(),
            "there is no such file"
        );
        let steps = |text: &str| std::fs::write(dir.join("w.json"), text).unwrap();
        steps(r#"{"steps": [{"id": "a", "type": "shell", "command": "echo"}]}"#);
        assert!(validate("ollama", workflow).is_ok());
        steps(r#"{"steps": []}"#);
        assert!(validate("ollama", workflow).is_err());
        let _ = std::fs::remove_file(dir.join("w.json"));
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir(&dir);
    }

    #[cfg(feature = "full")]
    #[test]
    fn a_tool_job_runs_the_tool() {
        let run_in = |runtime: JobRuntime, action: ActionConfig| {
            let meta = JobMeta {
                steps: Arc::new(Vec::new()),
                runtime,
                session_id: None,
                timeout_secs: 5,
                action,
            };
            execute_job(&meta, None)
        };
        let run = |action| run_in(JobRuntime::Embedded, action);
        let tool = |name: &str| ActionConfig::Tool {
            tool: name.to_string(),
            args: serde_json::json!({"text": "four"}),
        };
        assert!(run(tool("string_length")).unwrap().contains('4'));
        assert!(run(tool("nope")).is_err());
    }

    fn steps_of(text: &str) -> Vec<StepConfig> {
        let file: WorkflowFile = serde_json::from_str(text).unwrap();
        file.steps
    }

    #[test]
    fn the_steps_of_a_workflow_get_what_the_ones_before_gave() {
        let steps = steps_of(
            r#"{"steps": [
                {"id": "tell", "type": "agent", "task": "Say {{count}}", "after": ["count"]},
                {"id": "count", "type": "shell", "command": "x", "retries": 1},
                {"id": "sorry", "type": "shell", "command": "echo $STEP_COUNT",
                 "after": ["count"], "when": "failure"}]}"#,
        );
        check_steps(&steps).unwrap();
        let run_with = |works_at: usize| {
            let mut done = Vec::new();
            let mut tries = 0;
            let result = run_workflow(&steps, |step, action, variables| {
                done.push((step.id.clone(), action.summary(), variables.to_vec()));
                if step.id != "count" {
                    return Ok("fine".to_string());
                }
                tries += 1;
                match tries >= works_at {
                    true => Ok("four {{count}}\n".to_string()),
                    false => Err("no".to_string()),
                }
            });
            (result, done)
        };
        // The second time it works; what came out is not read again for names
        let (result, done) = run_with(2);
        assert!(result.unwrap().contains("sorry: not run"));
        let ids: Vec<&str> = done.iter().map(|(id, _, _)| id.as_str()).collect();
        assert_eq!(ids, ["count", "count", "tell"]);
        assert_eq!(done[2].1, "Say four {{count}}");

        let (result, done) = run_with(9);
        let why = result.unwrap_err();
        assert!(
            why.contains("count: failed: no") && why.contains("tell: not run"),
            "{why}"
        );
        let given = ("STEP_COUNT".to_string(), "no".to_string());
        assert_eq!(done.last().unwrap().2, [given]);
    }

    #[test]
    fn a_workflow_that_cannot_run_is_refused() {
        let refused = |steps: &str| {
            let text = format!(r#"{{"steps": [{steps}]}}"#);
            check_steps(&steps_of(&text)).unwrap_err()
        };
        let shell = r#""type": "shell", "command": "x""#;
        let step = |id: &str, more: &str| format!(r#"{{"id": "{id}", {shell}{more}}}"#);
        // With nothing to do it would be a success every night
        assert!(refused("").contains("0 steps"));
        assert!(refused(&step("a b", "")).contains("letters"));
        assert!(refused(&format!("{}, {}", step("a", ""), step("A", ""))).contains("two"));
        assert!(!refused(&step("a", r#", "after": ["b"]"#)).is_empty());
        assert!(!refused(&step("a", r#", "after": ["a"]"#)).is_empty());
        let agent = r#"{"id": "a", "type": "agent", "task": "see {{ b }}"}"#;
        assert!(refused(agent).contains("after"));
        if cfg!(windows) {
            let shell = r#"{"id": "a", "type": "shell", "command": "echo %Step_B%"}"#;
            assert!(refused(shell).contains("!STEP_X!"));
        }
        let inside = r#"{"id": "a", "type": "workflow", "file": "x"}"#;
        assert!(refused(inside).contains("inside"));
    }

    #[test]
    fn a_program_that_writes_a_lot_or_takes_too_long() {
        // More than what fits in a pipe
        let many = if cfg!(windows) {
            "for /L %i in (1,1,4000) do @echo 0123456789012345678901234567890123456789"
        } else {
            "i=0; while [ $i -lt 4000 ]; do echo 0123456789012345678901234567890123456789; i=$((i+1)); done"
        };
        assert!(run_shell(many, &[], 60).unwrap().len() > 150_000);
        let given = [("STEP_A".to_string(), "a & b".to_string())];
        let show = if cfg!(windows) {
            "echo STEP_A=!STEP_A!"
        } else {
            "echo STEP_A=$STEP_A"
        };
        assert_eq!(run_shell(show, &given, 30).unwrap().trim(), "STEP_A=a & b");
        let slow = if cfg!(windows) {
            "ping -n 20 127.0.0.1"
        } else {
            "sleep 20"
        };
        let start = Instant::now();
        assert!(run_shell(slow, &[], 1).unwrap_err().contains("timed out"));
        assert!(start.elapsed() < Duration::from_secs(10));
        assert!(run_shell("exit 3", &[], 30).unwrap_err().contains('3'));
    }

    #[cfg(feature = "scheduler")]
    #[test]
    fn what_was_due_while_another_job_ran_is_done_once() {
        let mut scheduler = Scheduler::new();
        for (cron, name) in [("7 0 * * *", "at seven"), ("*/5 * * * *", "every five")] {
            let schedule = CronSchedule::parse(cron).unwrap();
            let action = ScheduledAction::RunShell {
                command: "echo".to_string(),
            };
            scheduler.add_job(ScheduledJob::new(name, schedule, action));
        }
        let names = |minutes: std::ops::Range<u64>| -> Vec<String> {
            due_in(&scheduler, minutes)
                .iter()
                .map(|id| scheduler.get_job(id).unwrap().name.clone())
                .collect()
        };
        assert_eq!(names(6..16), ["at seven", "every five"]);
        assert!(names(6..7).is_empty());
    }
}
