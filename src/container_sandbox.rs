//! Container-based code sandbox with Docker isolation.
//!
//! Provides [`ContainerSandbox`] (wraps `ContainerExecutor` for Docker-based execution)
//! and [`ExecutionBackend`] (transparent fallback between container and process isolation).
//!
//! The `ContainerSandbox` offers the same interface as `CodeSandbox` but executes
//! code inside Docker containers for real process, filesystem, and network isolation.
//!
//! ## Key types
//!
//! - [`ContainerSandbox`] — Docker-based code execution sandbox
//! - [`ExecutionBackend`] — Enum dispatching to container or process backend
//! - [`ContainerSandboxConfig`] — Image, timeout, resource limits, network access
//!
//! ## Feature flags
//!
//! Requires the `containers` feature flag (not in `full` by default).
//! Needs Docker installed and running on the host.

use std::collections::HashMap;
use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::code_sandbox::{sanitize_env, CodeSandbox, ExecutionResult, Language, SandboxConfig};
use crate::container_executor::{
    ContainerConfig, ContainerError, ContainerExecutor, CreateOptions, NetworkMode,
};
use crate::shared_folder::SharedFolder;

// ============================================================================
// Helper: Language -> string key (Language lacks Hash+Eq)
// ============================================================================

fn language_key(lang: &Language) -> String {
    format!("{:?}", lang).to_lowercase()
}

// ============================================================================
// Configuration
// ============================================================================

/// Configuration for container-based sandboxing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ContainerSandboxConfig {
    /// Base sandbox config (timeout, output limits, etc.). `work_dir` is a
    /// directory of the container, and `env_vars` go through the same filter
    /// of secrets as in [`CodeSandbox`].
    pub sandbox_config: SandboxConfig,
    /// Docker images per language (keyed by language debug name, lowercase)
    pub images: HashMap<String, String>,
    /// Reuse containers across executions (faster but less isolated). One whose
    /// code ran out of time is not reused, because that code goes on running.
    pub reuse_containers: bool,
    /// Shared folder for input/output files
    pub shared_folder_path: Option<std::path::PathBuf>,
}

with_setters!(ContainerSandboxConfig {
    with_reuse_containers -> reuse_containers: bool,
    with_sandbox_config -> sandbox_config: SandboxConfig,
    with_shared_folder_path -> shared_folder_path: Option<std::path::PathBuf>,
});

impl ContainerSandboxConfig {
    /// Get the Docker image for a language.
    pub fn image_for(&self, lang: &Language) -> Option<&str> {
        self.images.get(&language_key(lang)).map(|s| s.as_str())
    }

    /// Set the Docker image for a language.
    pub fn set_image(&mut self, lang: &Language, image: String) {
        self.images.insert(language_key(lang), image);
    }
}

impl Default for ContainerSandboxConfig {
    fn default() -> Self {
        let mut images = HashMap::new();
        images.insert("python".into(), "python:3.12-slim".into());
        images.insert("javascript".into(), "node:20-slim".into());
        images.insert("bash".into(), "ubuntu:24.04".into());
        Self {
            sandbox_config: SandboxConfig::default(),
            images,
            reuse_containers: true,
            shared_folder_path: None,
        }
    }
}

// ============================================================================
// ContainerSandbox
// ============================================================================

/// Container-based code sandbox.
///
/// Executes code inside Docker containers for real process/filesystem/network
/// isolation. Falls back to process-based execution if Docker is unavailable.
pub struct ContainerSandbox {
    executor: ContainerExecutor,
    config: ContainerSandboxConfig,
    /// Reusable containers per language (keyed by language debug name)
    warm_containers: HashMap<String, String>,
    /// Shared folder for file I/O
    shared_folder: Option<SharedFolder>,
}

impl fmt::Debug for ContainerSandbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContainerSandbox")
            .field("config", &self.config)
            .field("warm_containers", &self.warm_containers)
            .field("shared_folder", &"...")
            .finish()
    }
}

impl ContainerSandbox {
    /// Create a new ContainerSandbox.
    pub fn new(config: ContainerSandboxConfig) -> Result<Self, ContainerError> {
        Self::with_executor(ContainerExecutor::new(ContainerConfig::default())?, config)
    }

    fn with_executor(
        mut executor: ContainerExecutor,
        config: ContainerSandboxConfig,
    ) -> Result<Self, ContainerError> {
        let shared_folder =
            match &config.shared_folder_path {
                Some(path) => Some(SharedFolder::new(path).map_err(|e| {
                    ContainerError::IoError(std::io::Error::other(format!("{e:#}")))
                })?),
                None => None,
            };
        if let Some(ref folder) = shared_folder {
            // The caller named this folder to share it; nothing else is mounted.
            executor.allow_bind_mount(folder.host_path());
        }
        Ok(Self {
            executor,
            config,
            warm_containers: HashMap::new(),
            shared_folder,
        })
    }

    /// Execute code in a Docker container.
    /// Returns the same ExecutionResult as CodeSandbox for compatibility.
    pub fn execute(&mut self, language: &Language, code: &str) -> ExecutionResult {
        self.try_execute(language, code)
            .unwrap_or_else(|e| ExecutionResult {
                stdout: String::new(),
                stderr: format!("Container execution failed: {}", e),
                exit_code: -1,
                duration: Duration::from_secs(0),
                timed_out: false,
                truncated: false,
            })
    }

    /// [`execute`](Self::execute) telling apart the code that failed from the
    /// code that was not run.
    fn try_execute(
        &mut self,
        language: &Language,
        code: &str,
    ) -> Result<ExecutionResult, ContainerError> {
        match self.config.sandbox_config.refusal(code) {
            Some(refusal) => Ok(refusal),
            None => self.execute_inner(language, code),
        }
    }

    fn execute_inner(
        &mut self,
        language: &Language,
        code: &str,
    ) -> Result<ExecutionResult, ContainerError> {
        let key = language_key(language);
        let image = self
            .config
            .images
            .get(&key)
            .cloned()
            .unwrap_or_else(|| "ubuntu:24.04".into());

        let file = format!("sandbox_code.{}", language.extension());
        // Taken out of the ready ones: it goes back if it ends up well.
        let ready = self.warm_containers.remove(&key);
        let container_id = match ready {
            Some(id) if self.put_code(&id, &file, code).is_ok() => id,
            // There was none, or it is no longer there: they last an hour.
            gone => {
                if let Some(id) = gone {
                    self.discard(&id);
                }
                let id = self.create_sandbox_container(language, &image)?;
                if let Err(e) = self.put_code(&id, &file, code) {
                    self.discard(&id);
                    return Err(e);
                }
                id
            }
        };

        let sandbox = &self.config.sandbox_config;
        let interpreter = sandbox.interpreter_for(language);
        let path = format!("/tmp/{file}");
        let ran = self.executor.exec_up_to(
            &container_id,
            &[&interpreter, &path],
            sandbox.timeout,
            sandbox.max_output_bytes,
        );
        let capture_stderr = sandbox.capture_stderr;

        let reusable = matches!(&ran, Ok((result, _)) if !result.timed_out);
        if self.config.reuse_containers && reusable {
            self.warm_containers.insert(key, container_id);
        } else {
            self.discard(&container_id);
        }

        let (result, (out_cut, err_cut)) = ran?;
        Ok(ExecutionResult {
            stdout: result.stdout,
            stderr: if capture_stderr {
                result.stderr
            } else {
                String::new()
            },
            exit_code: result.exit_code as i32,
            duration: result.duration,
            timed_out: result.timed_out,
            truncated: out_cut || (capture_stderr && err_cut),
        })
    }

    /// Leaves the code in the container, by Docker's own copy. Until V656 it was
    /// `xxd` inside the container, which the default images do not have: an
    /// empty file was run, and that ends well.
    fn put_code(&self, container_id: &str, file: &str, code: &str) -> Result<(), ContainerError> {
        self.executor
            .put_file(container_id, "/tmp", file, code.as_bytes())
    }

    /// Kills and removes a container, with whatever runs in it.
    fn discard(&mut self, container_id: &str) {
        if let Err(e) = self.executor.remove(container_id, true) {
            log::warn!("The sandbox container {container_id} was not removed: {e}");
        }
    }

    fn create_sandbox_container(
        &mut self,
        language: &Language,
        image: &str,
    ) -> Result<String, ContainerError> {
        let lang_abbrev = match language {
            Language::Python => "py",
            Language::JavaScript => "js",
            Language::Bash => "sh",
        };
        let name = format!(
            "ai_sandbox_{}_{}",
            lang_abbrev,
            crate::unique_name::tag_at(crate::unique_name::now_nanos())
        );

        let mut opts = CreateOptions::default();

        // Add shared folder mount if configured
        if let Some(ref folder) = self.shared_folder {
            opts.bind_mounts.push((
                folder.host_path().to_string_lossy().into_owned(),
                "/workspace".into(),
            ));
        }

        // Keep container running with a sleep command
        opts.cmd = Some(vec!["sleep".into(), "3600".into()]);

        let sandbox = &self.config.sandbox_config;
        opts.env_vars = sanitize_env(&sandbox.env_vars).into_iter().collect();
        opts.working_dir = sandbox
            .work_dir
            .as_ref()
            .map(|dir| dir.to_string_lossy().into_owned());

        let id = self.executor.create(image, &name, opts)?;
        if let Err(e) = self.executor.start(&id) {
            self.discard(&id);
            return Err(e);
        }
        Ok(id)
    }

    /// Get the shared folder if configured.
    pub fn shared_folder(&self) -> Option<&SharedFolder> {
        self.shared_folder.as_ref()
    }

    /// Get the configuration.
    pub fn config(&self) -> &ContainerSandboxConfig {
        &self.config
    }

    /// Clean up all warm containers.
    pub fn cleanup(&mut self) {
        for (_, id) in std::mem::take(&mut self.warm_containers) {
            self.discard(&id);
        }
    }
}

impl Drop for ContainerSandbox {
    fn drop(&mut self) {
        self.cleanup();
    }
}

// ============================================================================
// ExecutionBackend — transparent fallback
// ============================================================================

/// Execution backend that automatically selects between container and process
/// isolation based on Docker availability.
#[non_exhaustive]
pub enum ExecutionBackend {
    /// Docker container isolation (real isolation)
    Container(Box<ContainerSandbox>),
    /// Process-level isolation (fallback when Docker unavailable)
    Process(CodeSandbox),
}

impl fmt::Debug for ExecutionBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutionBackend::Container(_) => f.debug_tuple("Container").field(&"...").finish(),
            ExecutionBackend::Process(_) => f.debug_tuple("Process").field(&"...").finish(),
        }
    }
}

impl ExecutionBackend {
    /// Auto-detect: use Container if Docker is available, else Process.
    pub fn auto() -> Self {
        Self::auto_with_config(ContainerSandboxConfig::default(), SandboxConfig::default())
    }

    /// Auto-detect with custom configs.
    ///
    /// The fallback does not isolate anything, and it is logged as a warning:
    /// [`is_container`](Self::is_container) tells them apart, and
    /// [`container`](Self::container) does not fall back.
    pub fn auto_with_config(
        container_config: ContainerSandboxConfig,
        process_config: SandboxConfig,
    ) -> Self {
        let why = if ContainerExecutor::is_docker_available() {
            match ContainerSandbox::new(container_config) {
                Ok(sandbox) => return ExecutionBackend::Container(Box::new(sandbox)),
                Err(e) => e.to_string(),
            }
        } else {
            "Docker does not answer".to_string()
        };
        log::warn!("Code will run WITHOUT isolation, in a process of this machine: {why}");
        ExecutionBackend::Process(CodeSandbox::with_config(process_config))
    }

    /// Force container backend.
    pub fn container(config: ContainerSandboxConfig) -> Result<Self, ContainerError> {
        Ok(ExecutionBackend::Container(Box::new(
            ContainerSandbox::new(config)?,
        )))
    }

    /// Force process backend.
    pub fn process(config: SandboxConfig) -> Self {
        ExecutionBackend::Process(CodeSandbox::with_config(config))
    }

    /// Execute code using the selected backend.
    pub fn execute(&mut self, language: &Language, code: &str) -> ExecutionResult {
        match self {
            ExecutionBackend::Container(sandbox) => sandbox.execute(language, code),
            ExecutionBackend::Process(sandbox) => sandbox.execute(language, code),
        }
    }

    /// Check if the container backend is active.
    pub fn is_container(&self) -> bool {
        matches!(self, ExecutionBackend::Container(_))
    }

    /// Check if the process backend is active.
    pub fn is_process(&self) -> bool {
        matches!(self, ExecutionBackend::Process(_))
    }

    /// Get backend name as a string.
    pub fn backend_name(&self) -> &str {
        match self {
            ExecutionBackend::Container(_) => "container",
            ExecutionBackend::Process(_) => "process",
        }
    }
}

// ============================================================================
// Container name format helper (exposed for testing)
// ============================================================================

/// Build a sandbox container name that no other one of this process has.
/// Format: `ai_sandbox_{abbrev}_{pid}_{nanoseconds}_{count}`
pub fn sandbox_container_name(language: &Language) -> String {
    let lang_abbrev = match language {
        Language::Python => "py",
        Language::JavaScript => "js",
        Language::Bash => "sh",
    };
    format!(
        "ai_sandbox_{}_{}",
        lang_abbrev,
        crate::unique_name::tag_at(crate::unique_name::now_nanos())
    )
}

// ============================================================================
// Multi-Backend Sandbox (v6 Phase 10.1)
// ============================================================================

/// Trait for pluggable sandbox backends.
///
/// Each backend represents a different isolation mechanism (Docker, Podman,
/// WASM, process-level, etc.). Implementations must be thread-safe.
pub trait SandboxBackend: Send + Sync {
    /// Human-readable backend name (e.g. "docker", "podman", "wasm", "process").
    fn name(&self) -> &str;

    /// Whether this backend is currently available on the host.
    fn is_available(&self) -> bool;

    /// Execute code in the given language and return the result.
    ///
    /// `Ok` means the code was handed to something that ran it (or refused it
    /// and said so in `stderr`, with a non-zero `exit_code`). A backend that
    /// cannot run code must answer `Err`: an invented success is the one answer
    /// a caller cannot tell from the real thing.
    fn execute(&self, code: &str, language: &str) -> Result<SandboxExecutionResult, String>;

    /// [`execute`](Self::execute) within `limits`: memory, processor and time.
    ///
    /// What the backend cannot apply it must refuse, and not leave out. The
    /// provided implementation refuses every limit, because a backend that says
    /// nothing did not promise any.
    fn execute_within(
        &self,
        code: &str,
        language: &str,
        limits: &SandboxSelectorConfig,
    ) -> Result<SandboxExecutionResult, String> {
        if limits.max_runtime_secs > 0 {
            return Err(unlimited(self.name(), "time", "with_max_runtime_secs(0)"));
        }
        refuse_memory_and_cpu(self.name(), limits)?;
        self.execute(code, language)
    }

    /// Whether code run by this backend is kept off the network.
    ///
    /// `false` by default, so a backend that says nothing is not trusted with
    /// a promise it did not make: [`SandboxSelector::execute`] refuses it while
    /// [`SandboxSelectorConfig::network_enabled`] is `false`.
    fn isolates_network(&self) -> bool {
        false
    }

    /// Release any resources held by this backend.
    fn cleanup(&self) -> Result<(), String>;
}

fn unlimited(backend: &str, what: &str, instead: &str) -> String {
    format!(
        "The {backend:?} backend does not limit the {what} and the configuration does: the code \
         was NOT run. Set `{instead}` to accept that, or use a backend that limits it"
    )
}

fn refuse_memory_and_cpu(backend: &str, limits: &SandboxSelectorConfig) -> Result<(), String> {
    if limits.max_memory_mb > 0 {
        return Err(unlimited(backend, "memory", "with_max_memory_mb(0)"));
    }
    if limits.max_cpu_percent > 0.0 {
        return Err(unlimited(backend, "processor", "with_max_cpu_percent(0.0)"));
    }
    Ok(())
}

/// Result of executing code inside a sandbox backend.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxExecutionResult {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
    pub duration_ms: u64,
}

/// Configuration for the [`SandboxSelector`] that governs backend preference
/// and resource limits.
///
/// A limit is applied or the code is not run: [`DockerBackend`] applies them
/// all, and [`ProcessSandbox`] only the time. `0` is no limit. Until V659
/// nothing read them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SandboxSelectorConfig {
    /// Preferred backend names in priority order.
    pub preferred_backends: Vec<String>,
    /// Maximum memory in megabytes; 0 for no limit.
    pub max_memory_mb: u64,
    /// Maximum use of the processor, where 100.0 is one whole core; 0.0 for no
    /// limit.
    pub max_cpu_percent: f64,
    /// Maximum runtime in seconds; 0 for the backend's own.
    pub max_runtime_secs: u64,
    /// Whether network access is allowed inside the sandbox.
    pub network_enabled: bool,
}

with_setters!(SandboxSelectorConfig {
    with_preferred_backends -> preferred_backends: Vec<String>,
    with_max_memory_mb -> max_memory_mb: u64,
    with_max_cpu_percent -> max_cpu_percent: f64,
    with_max_runtime_secs -> max_runtime_secs: u64,
    with_network_enabled -> network_enabled: bool,
});

impl Default for SandboxSelectorConfig {
    fn default() -> Self {
        Self {
            preferred_backends: vec![
                "docker".to_string(),
                "podman".to_string(),
                "process".to_string(),
            ],
            max_memory_mb: 512,
            max_cpu_percent: 100.0,
            max_runtime_secs: 300,
            network_enabled: false,
        }
    }
}

/// Podman container backend. **Not implemented**: [`SandboxBackend::execute`]
/// is always an error. The type is here so that code can name the backend in a
/// preference list; it reports itself unavailable, so a selector skips it.
///
/// Until V577 `execute` answered `exit_code: 0` and a made-up line of output
/// without running anything.
#[derive(Debug)]
pub struct PodmanBackend {
    available: bool,
}

impl PodmanBackend {
    /// Create a new PodmanBackend, which is never available.
    pub fn new() -> Self {
        Self { available: false }
    }

    /// Create a PodmanBackend with explicit availability (useful for testing).
    pub fn with_availability(available: bool) -> Self {
        Self { available }
    }
}

impl SandboxBackend for PodmanBackend {
    fn name(&self) -> &str {
        "podman"
    }

    fn is_available(&self) -> bool {
        self.available
    }

    fn execute(&self, code: &str, language: &str) -> Result<SandboxExecutionResult, String> {
        Err(not_implemented("podman", code, language))
    }

    fn cleanup(&self) -> Result<(), String> {
        Ok(())
    }
}

/// The error of a backend that has no implementation behind its name.
fn not_implemented(backend: &str, code: &str, language: &str) -> String {
    format!(
        "The {backend} sandbox backend is not implemented: the {language} code ({} bytes) was NOT run",
        code.len()
    )
}

/// WASM-based sandbox backend. **Not implemented**: [`SandboxBackend::execute`]
/// is always an error, and the backend reports itself unavailable.
///
/// Until V577 it reported itself available and `execute` answered
/// `exit_code: 0` without running anything.
#[derive(Debug)]
pub struct WasmSandbox {
    available: bool,
    max_memory_bytes: u64,
}

impl WasmSandbox {
    /// Create a new WasmSandbox with the given memory limit.
    pub fn new(max_memory_bytes: u64) -> Self {
        Self {
            available: false,
            max_memory_bytes,
        }
    }

    /// Create a WasmSandbox with explicit availability (useful for testing).
    pub fn with_availability(available: bool, max_memory_bytes: u64) -> Self {
        Self {
            available,
            max_memory_bytes,
        }
    }

    /// Maximum memory in bytes.
    pub fn max_memory_bytes(&self) -> u64 {
        self.max_memory_bytes
    }
}

impl SandboxBackend for WasmSandbox {
    fn name(&self) -> &str {
        "wasm"
    }

    fn is_available(&self) -> bool {
        self.available
    }

    fn execute(&self, code: &str, language: &str) -> Result<SandboxExecutionResult, String> {
        Err(not_implemented("wasm", code, language))
    }

    fn cleanup(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Docker backend: runs the code in a container through [`ContainerSandbox`],
/// with no network unless the configuration allows it.
///
/// The container of each language is kept for the next execution, and made anew
/// when the limits change.
#[derive(Debug, Default)]
pub struct DockerBackend {
    config: ContainerSandboxConfig,
    /// The containers, and the limits they were made with.
    ready: std::sync::Mutex<Option<(DockerLimits, ContainerSandbox)>>,
}

#[derive(Debug, Clone, PartialEq)]
struct DockerLimits {
    memory_bytes: u64,
    cpu_quota: i64,
    timeout: Duration,
    network: bool,
}

impl DockerBackend {
    /// With the images and the shared folder of `config`. Its timeout is the
    /// one used when the selector sets none.
    pub fn new(config: ContainerSandboxConfig) -> Self {
        Self {
            config,
            ready: std::sync::Mutex::new(None),
        }
    }

    fn limits(&self, asked: &SandboxSelectorConfig) -> Result<DockerLimits, String> {
        let cpu = asked.max_cpu_percent;
        if !(0.0..=100_000.0).contains(&cpu) {
            return Err(format!("{cpu} is not a percentage of processor"));
        }
        Ok(DockerLimits {
            memory_bytes: asked.max_memory_mb.saturating_mul(1024 * 1024),
            // Microseconds of each tenth of a second. Docker takes no less than
            // one thousand.
            cpu_quota: if cpu > 0.0 {
                ((cpu * 1000.0) as i64).max(1000)
            } else {
                0
            },
            timeout: match asked.max_runtime_secs {
                0 => self.config.sandbox_config.timeout,
                seconds => Duration::from_secs(seconds),
            },
            network: asked.network_enabled,
        })
    }

    fn sandbox(&self, limits: &DockerLimits) -> Result<ContainerSandbox, ContainerError> {
        let mut config = self.config.clone();
        config.sandbox_config.timeout = limits.timeout;
        let docker = docker_config(limits);
        ContainerSandbox::with_executor(ContainerExecutor::new(docker)?, config)
    }
}

/// The configuration of the containers that keep `limits`.
fn docker_config(limits: &DockerLimits) -> ContainerConfig {
    ContainerConfig::default()
        .with_default_memory_limit(limits.memory_bytes)
        .with_default_cpu_quota(limits.cpu_quota)
        .with_default_network_mode(if limits.network {
            NetworkMode::Bridge
        } else {
            NetworkMode::None
        })
}

impl SandboxBackend for DockerBackend {
    fn name(&self) -> &str {
        "docker"
    }

    /// Asks Docker, every time.
    fn is_available(&self) -> bool {
        ContainerExecutor::is_docker_available()
    }

    fn execute(&self, code: &str, language: &str) -> Result<SandboxExecutionResult, String> {
        self.execute_within(code, language, &SandboxSelectorConfig::default())
    }

    fn execute_within(
        &self,
        code: &str,
        language: &str,
        limits: &SandboxSelectorConfig,
    ) -> Result<SandboxExecutionResult, String> {
        let parsed = Language::from_extension(language)
            .ok_or_else(|| format!("The Docker sandbox does not run {language:?}"))?;
        let limits = self.limits(limits)?;
        let mut ready = self.ready.lock().unwrap_or_else(|e| e.into_inner());
        let kept = ready.take().filter(|(made_with, _)| *made_with == limits);
        let sandbox = match kept {
            Some((_, sandbox)) => sandbox,
            None => self.sandbox(&limits).map_err(|e| e.to_string())?,
        };
        let (_, sandbox) = ready.insert((limits, sandbox));
        // What did not get to run is an error here, and not an exit code.
        sandbox
            .try_execute(&parsed, code)
            .map(Into::into)
            .map_err(|e| format!("The code was NOT run: {e}"))
    }

    fn isolates_network(&self) -> bool {
        true
    }

    fn cleanup(&self) -> Result<(), String> {
        *self.ready.lock().unwrap_or_else(|e| e.into_inner()) = None;
        Ok(())
    }
}

impl From<ExecutionResult> for SandboxExecutionResult {
    fn from(result: ExecutionResult) -> Self {
        Self {
            stdout: result.stdout,
            stderr: result.stderr,
            exit_code: result.exit_code,
            duration_ms: u64::try_from(result.duration.as_millis()).unwrap_or(u64::MAX),
        }
    }
}

/// Process-level backend: runs the code in a child process of this machine,
/// through [`CodeSandbox`].
///
/// **This is not isolation.** The child has a clean environment, a time limit
/// and a check for dangerous commands, and it runs with this user's files and
/// network. [`SandboxSelector::execute`] only uses it when the caller has set
/// [`SandboxSelectorConfig::network_enabled`] and no limit but the time.
///
/// Until V577 it ran nothing and answered `exit_code: 0`.
#[derive(Debug)]
pub struct ProcessSandbox {
    timeout_secs: u64,
}

impl ProcessSandbox {
    /// Create a new ProcessSandbox with the given timeout.
    pub fn new(timeout_secs: u64) -> Self {
        Self { timeout_secs }
    }

    /// Timeout in seconds.
    pub fn timeout_secs(&self) -> u64 {
        self.timeout_secs
    }

    fn run(
        &self,
        code: &str,
        language: &str,
        seconds: u64,
    ) -> Result<SandboxExecutionResult, String> {
        let parsed = Language::from_extension(language)
            .ok_or_else(|| format!("The process sandbox does not run {language:?}"))?;
        let mut config = SandboxConfig::default();
        config.timeout = Duration::from_secs(seconds);
        let result = CodeSandbox::with_config(config).execute(&parsed, code);
        Ok(result.into())
    }
}

impl SandboxBackend for ProcessSandbox {
    fn name(&self) -> &str {
        "process"
    }

    fn is_available(&self) -> bool {
        true
    }

    fn execute(&self, code: &str, language: &str) -> Result<SandboxExecutionResult, String> {
        self.run(code, language, self.timeout_secs)
    }

    /// Applies the time, the shorter of the two, and refuses the other limits.
    fn execute_within(
        &self,
        code: &str,
        language: &str,
        limits: &SandboxSelectorConfig,
    ) -> Result<SandboxExecutionResult, String> {
        refuse_memory_and_cpu(self.name(), limits)?;
        let seconds = match limits.max_runtime_secs {
            0 => self.timeout_secs,
            most => self.timeout_secs.min(most),
        };
        self.run(code, language, seconds)
    }

    fn cleanup(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Selects the best available sandbox backend based on configuration preferences.
pub struct SandboxSelector {
    backends: Vec<Box<dyn SandboxBackend>>,
    config: SandboxSelectorConfig,
}

impl fmt::Debug for SandboxSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SandboxSelector")
            .field("backend_count", &self.backends.len())
            .field("config", &self.config)
            .finish()
    }
}

impl SandboxSelector {
    /// Create a new SandboxSelector with the given configuration.
    pub fn new(config: SandboxSelectorConfig) -> Self {
        Self {
            backends: Vec::new(),
            config,
        }
    }

    /// Register a backend with the selector.
    pub fn add_backend(&mut self, backend: Box<dyn SandboxBackend>) {
        self.backends.push(backend);
    }

    /// Select the best available backend according to the preference order
    /// in [`SandboxSelectorConfig::preferred_backends`].
    ///
    /// Returns `None` if no available backend matches the preference list.
    pub fn select_best(&self) -> Option<&dyn SandboxBackend> {
        // Walk the preference list; for each preferred name find the first
        // registered backend with that name that is available.
        for preferred in &self.config.preferred_backends {
            for backend in &self.backends {
                if backend.name() == preferred.as_str() && backend.is_available() {
                    return Some(backend.as_ref());
                }
            }
        }
        // Fallback: any available backend not in the preference list.
        for backend in &self.backends {
            if backend.is_available() {
                return Some(backend.as_ref());
            }
        }
        None
    }

    /// Names of all currently available backends.
    pub fn available_backends(&self) -> Vec<&str> {
        self.backends
            .iter()
            .filter(|b| b.is_available())
            .map(|b| b.name())
            .collect()
    }

    /// Total number of registered backends (available or not).
    pub fn backend_count(&self) -> usize {
        self.backends.len()
    }

    /// Select the best available backend and execute code on it.
    ///
    /// With [`SandboxSelectorConfig::network_enabled`] at `false` (the default)
    /// a backend that does not isolate the network is refused instead of used:
    /// the configuration promises no network, and running anyway would break
    /// that promise in silence. The limits are applied by the backend, or it
    /// refuses ([`SandboxBackend::execute_within`]).
    pub fn execute(&self, code: &str, language: &str) -> Result<SandboxExecutionResult, String> {
        match self.select_best() {
            Some(backend) if !self.config.network_enabled && !backend.isolates_network() => {
                Err(format!(
                    "The {:?} backend does not isolate the network and `network_enabled` is \
                     false: the code was NOT run. Set `with_network_enabled(true)` to accept \
                     that, or register a backend that isolates it",
                    backend.name()
                ))
            }
            Some(backend) => backend.execute_within(code, language, &self.config),
            None => Err("No available sandbox backend".to_string()),
        }
    }

    /// Get a reference to the selector configuration.
    pub fn config(&self) -> &SandboxSelectorConfig {
        &self.config
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::MockHttpServer;

    /// A sandbox of a Docker that answers what is queued in the server.
    fn over(server: &MockHttpServer, config: ContainerSandboxConfig) -> ContainerSandbox {
        let docker = ContainerConfig::default().with_docker_host(Some(server.url()));
        ContainerSandbox::with_executor(ContainerExecutor::new(docker).unwrap(), config).unwrap()
    }

    fn created(server: &MockHttpServer, id: &str) {
        server.enqueue_json(201, serde_json::json!({"Id": id, "Warnings": []}));
        server.enqueue_text(204, "");
    }

    fn failure(server: &MockHttpServer) {
        server.enqueue_json(500, serde_json::json!({"message": "it broke"}));
    }

    /// What was asked of Docker, without the version and the options.
    fn asked(server: &MockHttpServer) -> Vec<String> {
        let short = |path: &str| {
            let path = path.split('?').next().unwrap_or_default();
            path[path.find("/containers").unwrap_or(0)..].to_string()
        };
        let requests = server.requests();
        let said = requests
            .iter()
            .map(|(method, path, _)| format!("{method} {}", short(path)));
        said.collect()
    }

    #[test]
    fn code_that_did_not_arrive_is_not_run_and_the_container_goes() {
        let server = MockHttpServer::start();
        created(&server, "one");
        failure(&server);
        server.enqueue_text(204, "");
        let mut sandbox = over(&server, ContainerSandboxConfig::default());
        let result = sandbox.execute(&Language::Python, "print('hello')");
        assert!(!result.success());
        assert!(result.stderr.contains("it broke"), "{}", result.stderr);
        assert_eq!(
            asked(&server),
            [
                "POST /containers/create",
                "POST /containers/one/start",
                "PUT /containers/one/archive",
                "DELETE /containers/one",
            ]
        );
        let (_, path, body) = &server.requests()[2];
        assert!(path.contains("tmp"), "{path}");
        assert!(body.contains("sandbox_code.py") && body.contains("print('hello')"));
    }

    #[test]
    fn a_ready_container_that_is_gone_is_replaced() {
        let server = MockHttpServer::start();
        failure(&server); // The copy to the one that was ready
        server.enqueue_text(204, "");
        created(&server, "new");
        server.enqueue_text(200, "");
        failure(&server); // The run
        server.enqueue_text(204, "");
        let mut sandbox = over(&server, ContainerSandboxConfig::default());
        sandbox
            .warm_containers
            .insert("python".into(), "old".into());
        let result = sandbox.execute(&Language::Python, "print(1)");
        assert!(result.stderr.contains("it broke"), "{}", result.stderr);
        assert_eq!(
            asked(&server),
            [
                "PUT /containers/old/archive",
                "DELETE /containers/old",
                "POST /containers/create",
                "POST /containers/new/start",
                "PUT /containers/new/archive",
                "POST /containers/new/exec",
                "DELETE /containers/new",
            ]
        );
        assert!(sandbox.warm_containers.is_empty());
    }

    #[test]
    fn a_container_that_does_not_start_is_not_left_behind() {
        let server = MockHttpServer::start();
        server.enqueue_json(201, serde_json::json!({"Id": "one", "Warnings": []}));
        failure(&server);
        server.enqueue_text(204, "");
        let mut sandbox = over(&server, ContainerSandboxConfig::default());
        assert!(!sandbox.execute(&Language::Bash, "true").success());
        assert_eq!(asked(&server)[2], "DELETE /containers/one");
    }

    #[test]
    fn the_base_configuration_reaches_the_container() {
        let server = MockHttpServer::start();
        created(&server, "one");
        server.enqueue_text(200, "");
        failure(&server);
        server.enqueue_text(204, "");
        let vars = [("MODE", "test"), ("OPENAI_API_KEY", "s3cret")];
        let vars = vars.map(|(k, v)| (k.to_string(), v.to_string()));
        let base = SandboxConfig::default()
            .with_env_vars(vars.into())
            .with_work_dir(Some("/srv".into()))
            .with_interpreters([("python".to_string(), "pypy3".to_string())].into());
        let config = ContainerSandboxConfig::default().with_sandbox_config(base);
        let mut sandbox = over(&server, config);

        let refused = sandbox.execute(&Language::Bash, "rm -rf / --no-preserve-root");
        assert!(refused.stderr.contains("blocked"), "{}", refused.stderr);
        assert_eq!(server.request_count(), 0);

        sandbox.execute(&Language::Python, "print(1)");
        let requests = server.requests();
        let body = |i: usize| -> serde_json::Value {
            serde_json::from_str(&requests[i].2).expect("a JSON body")
        };
        assert_eq!(body(0)["Env"], serde_json::json!(["MODE=test"]));
        assert_eq!(body(0)["WorkingDir"], "/srv");
        let run = serde_json::json!(["pypy3", "/tmp/sandbox_code.py"]);
        assert_eq!(body(3)["Cmd"], run);
    }

    #[test]
    fn a_shared_folder_that_cannot_be_made_is_an_error() {
        let file = std::env::temp_dir().join(format!(
            "ai_shared_{}",
            crate::unique_name::tag_at(crate::unique_name::now_nanos())
        ));
        std::fs::write(&file, "a file").unwrap();
        let config =
            ContainerSandboxConfig::default().with_shared_folder_path(Some(file.join("inside")));
        let docker = ContainerConfig::default().with_docker_host(Some("127.0.0.1:1".into()));
        let made = ContainerSandbox::with_executor(ContainerExecutor::new(docker).unwrap(), config);
        std::fs::remove_file(&file).unwrap();
        assert!(matches!(made, Err(ContainerError::IoError(_))));
    }

    // -- ContainerSandboxConfig tests --

    #[test]
    fn test_container_sandbox_config_default() {
        let config = ContainerSandboxConfig::default();
        assert_eq!(config.sandbox_config.timeout, Duration::from_secs(30));
        assert_eq!(config.sandbox_config.max_output_bytes, 1_048_576);
        assert!(config.sandbox_config.capture_stderr);
        assert!(config.sandbox_config.detect_dangerous);
        assert!(config.reuse_containers);
        assert!(config.shared_folder_path.is_none());
        assert_eq!(config.images.len(), 3);
    }

    #[test]
    fn test_container_sandbox_config_images() {
        let config = ContainerSandboxConfig::default();
        assert_eq!(
            config.image_for(&Language::Python),
            Some("python:3.12-slim")
        );
        assert_eq!(
            config.image_for(&Language::JavaScript),
            Some("node:20-slim")
        );
        assert_eq!(config.image_for(&Language::Bash), Some("ubuntu:24.04"));
    }

    #[test]
    fn test_container_sandbox_config_reuse() {
        let mut config = ContainerSandboxConfig::default();
        assert!(config.reuse_containers);
        config.reuse_containers = false;
        assert!(!config.reuse_containers);
    }

    #[test]
    fn test_container_sandbox_config_clone() {
        let mut config = ContainerSandboxConfig::default();
        config.reuse_containers = false;
        config.shared_folder_path = Some(std::path::PathBuf::from("/tmp/test"));

        let cloned = config.clone();
        assert!(!cloned.reuse_containers);
        assert_eq!(
            cloned.shared_folder_path,
            Some(std::path::PathBuf::from("/tmp/test"))
        );
        assert_eq!(cloned.images.len(), config.images.len());
    }

    #[test]
    fn test_container_sandbox_config_shared_folder() {
        let mut config = ContainerSandboxConfig::default();
        assert!(config.shared_folder_path.is_none());

        let path = std::path::PathBuf::from("/home/user/shared");
        config.shared_folder_path = Some(path.clone());
        assert_eq!(config.shared_folder_path.as_ref().unwrap(), &path);
    }

    #[test]
    fn test_container_sandbox_config_set_image() {
        let mut config = ContainerSandboxConfig::default();
        config.set_image(&Language::Python, "python:3.13-slim".into());
        assert_eq!(
            config.image_for(&Language::Python),
            Some("python:3.13-slim")
        );
        // Other images unchanged
        assert_eq!(
            config.image_for(&Language::JavaScript),
            Some("node:20-slim")
        );
    }

    // -- Language image mapping --

    #[test]
    fn test_language_image_mapping() {
        let config = ContainerSandboxConfig::default();
        // Python -> python:3.12-slim
        assert!(config
            .image_for(&Language::Python)
            .unwrap()
            .starts_with("python:"));
        // JavaScript -> node:20-slim
        assert!(config
            .image_for(&Language::JavaScript)
            .unwrap()
            .starts_with("node:"));
        // Bash -> ubuntu:24.04
        assert!(config
            .image_for(&Language::Bash)
            .unwrap()
            .starts_with("ubuntu:"));
    }

    // -- ExecutionBackend tests (no Docker required) --

    #[test]
    fn test_execution_backend_process_fallback() {
        let backend = ExecutionBackend::process(SandboxConfig::default());
        assert!(backend.is_process());
        assert!(!backend.is_container());
    }

    #[test]
    fn test_execution_backend_name_process() {
        let backend = ExecutionBackend::process(SandboxConfig::default());
        assert_eq!(backend.backend_name(), "process");
    }

    #[test]
    fn test_execution_backend_name_container_fallback() {
        // auto() on a system without Docker should return process backend
        let backend = ExecutionBackend::auto();
        // We cannot guarantee Docker is available, so just check the name
        // is one of the valid values.
        let name = backend.backend_name();
        assert!(name == "container" || name == "process");
    }

    #[test]
    fn test_execution_backend_is_container() {
        // Process backend should not be container
        let backend = ExecutionBackend::process(SandboxConfig::default());
        assert!(!backend.is_container());
    }

    #[test]
    fn test_execution_backend_is_process() {
        let backend = ExecutionBackend::process(SandboxConfig::default());
        assert!(backend.is_process());
    }

    #[test]
    fn test_execution_backend_auto() {
        // auto() should return either container or process depending on Docker
        let backend = ExecutionBackend::auto();
        // Must be one or the other
        assert!(backend.is_container() || backend.is_process());
        // Name must match
        if backend.is_container() {
            assert_eq!(backend.backend_name(), "container");
        } else {
            assert_eq!(backend.backend_name(), "process");
        }
    }

    // -- ExecutionResult tests --

    #[test]
    fn test_execution_result_error_format() {
        // Verify the error ExecutionResult format used when container execution fails
        let result = ExecutionResult {
            stdout: String::new(),
            stderr: format!("Container execution failed: {}", "Docker not running"),
            exit_code: -1,
            duration: Duration::from_secs(0),
            timed_out: false,
            truncated: false,
        };
        assert_eq!(result.exit_code, -1);
        assert!(result.stderr.contains("Container execution failed"));
        assert!(result.stdout.is_empty());
        assert!(!result.timed_out);
        assert!(!result.truncated);
    }

    #[test]
    fn test_execution_result_defaults() {
        let result = ExecutionResult {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: 0,
            duration: Duration::ZERO,
            timed_out: false,
            truncated: false,
        };
        assert!(result.success());
        assert!(result.stdout.is_empty());
        assert!(result.stderr.is_empty());
        assert_eq!(result.exit_code, 0);
        assert_eq!(result.duration, Duration::ZERO);
        assert!(!result.timed_out);
        assert!(!result.truncated);
    }

    // -- Container name format --

    #[test]
    fn test_sandbox_container_name_format() {
        let name_py = sandbox_container_name(&Language::Python);
        assert!(name_py.starts_with("ai_sandbox_py_"));

        let name_js = sandbox_container_name(&Language::JavaScript);
        assert!(name_js.starts_with("ai_sandbox_js_"));

        let name_sh = sandbox_container_name(&Language::Bash);
        assert!(name_sh.starts_with("ai_sandbox_sh_"));

        // Two made in the same instant are two names
        assert_ne!(name_py, sandbox_container_name(&Language::Python));
    }

    // -- Process backend execution --

    #[test]
    fn test_execution_backend_process_execute() {
        let mut backend = ExecutionBackend::process(SandboxConfig::default());
        assert!(backend.is_process());
        // Execute safe code — the actual execution depends on the interpreter
        // being available, but the backend should not panic.
        let result = backend.execute(&Language::Bash, "echo hello");
        // On systems with bash, exit_code should be 0.
        // On systems without a usable bash, the failure must at least be VISIBLE
        // somewhere — but not necessarily on stderr, which is what this assertion
        // used to assume. On Windows `bash` resolves to C:\Windows\System32\bash.exe,
        // the WSL launcher: with no distribution installed it exits 1 and prints
        // "no installed distributions" on STDOUT, leaving stderr empty. That is a
        // perfectly ordinary machine, and the old assertion called it a failure.
        // What the test actually cares about (see the comment above) is that the
        // backend does not panic and reports something a caller could act on.
        assert!(
            result.exit_code == 0 || !result.stderr.is_empty() || !result.stdout.is_empty(),
            "the process backend failed silently: exit {} with both streams empty",
            result.exit_code
        );
    }

    // -- language_key helper --

    #[test]
    fn test_language_key_values() {
        assert_eq!(language_key(&Language::Python), "python");
        assert_eq!(language_key(&Language::JavaScript), "javascript");
        assert_eq!(language_key(&Language::Bash), "bash");
    }

    // -- v6 Phase 10.1: Multi-Backend Sandbox tests --

    #[test]
    fn test_sandbox_selector_config_defaults() {
        let config = SandboxSelectorConfig::default();
        assert_eq!(
            config.preferred_backends,
            vec!["docker", "podman", "process"]
        );
        assert_eq!(config.max_memory_mb, 512);
        assert!((config.max_cpu_percent - 100.0).abs() < f64::EPSILON);
        assert_eq!(config.max_runtime_secs, 300);
        assert!(!config.network_enabled);
    }

    #[test]
    fn test_sandbox_execution_result_construction() {
        let result = SandboxExecutionResult {
            stdout: "hello".to_string(),
            stderr: String::new(),
            exit_code: 0,
            duration_ms: 42,
        };
        assert_eq!(result.stdout, "hello");
        assert!(result.stderr.is_empty());
        assert_eq!(result.exit_code, 0);
        assert_eq!(result.duration_ms, 42);
    }

    #[test]
    fn test_podman_backend_with_availability_true() {
        let backend = PodmanBackend::with_availability(true);
        assert!(backend.is_available());
    }

    #[test]
    fn test_podman_backend_with_availability_false() {
        let backend = PodmanBackend::with_availability(false);
        assert!(!backend.is_available());
    }

    #[test]
    fn test_podman_backend_name() {
        let backend = PodmanBackend::new();
        assert_eq!(backend.name(), "podman");
    }

    #[test]
    fn test_wasm_sandbox_new() {
        let sandbox = WasmSandbox::new(1024 * 1024);
        assert!(!sandbox.is_available(), "there is nothing behind it");
        assert_eq!(sandbox.max_memory_bytes(), 1024 * 1024);
    }

    #[test]
    fn test_wasm_sandbox_backend_impl() {
        let sandbox = WasmSandbox::with_availability(true, 2048);
        assert_eq!(sandbox.name(), "wasm");
        assert!(sandbox.is_available());
    }

    #[test]
    fn a_backend_with_nothing_behind_it_says_the_code_was_not_run() {
        // Forced available on purpose: V577's defect was a success invented
        // exactly there.
        let backends: [Box<dyn SandboxBackend>; 2] = [
            Box::new(PodmanBackend::with_availability(true)),
            Box::new(WasmSandbox::with_availability(true, 2048)),
        ];
        for backend in backends {
            let err = backend
                .execute("print(1)", "python")
                .expect_err("nothing ran, so nothing succeeded");
            assert!(err.contains("NOT run"), "{err}");
            assert!(err.contains(backend.name()), "{err}");
        }
    }

    #[test]
    fn test_process_sandbox_new_always_available() {
        let sandbox = ProcessSandbox::new(60);
        assert!(sandbox.is_available());
        assert_eq!(sandbox.timeout_secs(), 60);
    }

    #[test]
    fn the_process_backend_really_runs_the_code() {
        let sandbox = ProcessSandbox::new(30);
        // The exit code and the arithmetic can only come from a shell that ran.
        let result = sandbox.execute("echo $((6 * 7))\nexit 3", "bash").unwrap();
        assert_eq!(result.stdout.trim(), "42", "stderr: {}", result.stderr);
        assert_eq!(result.exit_code, 3);
        // What it cannot run it refuses, by name.
        let err = sandbox.execute("BEGIN END", "cobol").unwrap_err();
        assert!(err.contains("cobol"), "{err}");
    }

    #[test]
    fn test_sandbox_selector_new() {
        let selector = SandboxSelector::new(SandboxSelectorConfig::default());
        assert_eq!(selector.backend_count(), 0);
    }

    #[test]
    fn test_sandbox_selector_add_backend() {
        let mut selector = SandboxSelector::new(SandboxSelectorConfig::default());
        selector.add_backend(Box::new(ProcessSandbox::new(30)));
        assert_eq!(selector.backend_count(), 1);
        selector.add_backend(Box::new(PodmanBackend::new()));
        assert_eq!(selector.backend_count(), 2);
    }

    #[test]
    fn test_sandbox_selector_select_best_with_available() {
        let mut selector = SandboxSelector::new(SandboxSelectorConfig::default());
        selector.add_backend(Box::new(ProcessSandbox::new(30)));
        let best = selector.select_best();
        assert!(best.is_some());
        assert_eq!(best.unwrap().name(), "process");
    }

    #[test]
    fn test_sandbox_selector_select_best_none_available() {
        let mut selector = SandboxSelector::new(SandboxSelectorConfig {
            preferred_backends: vec!["podman".to_string()],
            ..SandboxSelectorConfig::default()
        });
        selector.add_backend(Box::new(PodmanBackend::new())); // unavailable
        let best = selector.select_best();
        assert!(best.is_none());
    }

    #[test]
    fn test_sandbox_selector_available_backends() {
        let mut selector = SandboxSelector::new(SandboxSelectorConfig::default());
        selector.add_backend(Box::new(PodmanBackend::new())); // unavailable
        selector.add_backend(Box::new(ProcessSandbox::new(30))); // available
        selector.add_backend(Box::new(WasmSandbox::new(1024))); // unavailable
        assert_eq!(selector.available_backends(), vec!["process"]);
    }

    #[test]
    fn a_selector_that_promises_no_network_refuses_a_backend_that_has_it() {
        let mut closed = SandboxSelector::new(SandboxSelectorConfig::default());
        closed.add_backend(Box::new(ProcessSandbox::new(30)));
        let err = closed.execute("echo hi", "bash").unwrap_err();
        assert!(err.contains("network"), "{err}");

        let mut open = SandboxSelector::new(
            SandboxSelectorConfig::default()
                .with_network_enabled(true)
                .with_max_memory_mb(0)
                .with_max_cpu_percent(0.0),
        );
        open.add_backend(Box::new(ProcessSandbox::new(30)));
        let result = open.execute("echo hi", "bash").unwrap();
        assert_eq!(result.stdout.trim(), "hi", "stderr: {}", result.stderr);
        assert_eq!(result.exit_code, 0);
    }

    #[test]
    fn a_limit_that_the_backend_does_not_apply_stops_the_code() {
        let run = |config: SandboxSelectorConfig, code: &str| {
            let config = config.with_network_enabled(true);
            let mut selector = SandboxSelector::new(config);
            selector.add_backend(Box::new(ProcessSandbox::new(30)));
            selector.execute(code, "bash")
        };
        let config = SandboxSelectorConfig::default();
        let memory = config.clone().with_max_cpu_percent(0.0);
        let error = run(memory.clone(), "echo hi").unwrap_err();
        assert!(
            error.contains("memory") && error.contains("NOT run"),
            "{error}"
        );
        let error = run(config.with_max_memory_mb(0), "echo hi").unwrap_err();
        assert!(error.contains("processor"), "{error}");

        // The time it does apply, the shorter one.
        let time = memory.with_max_memory_mb(0).with_max_runtime_secs(1);
        let start = std::time::Instant::now();
        let slow = run(time, "sleep 20").unwrap();
        assert!(slow.exit_code != 0 && start.elapsed() < Duration::from_secs(15));
    }

    #[test]
    fn a_backend_that_promised_no_limits_refuses_them() {
        struct Silent;
        impl SandboxBackend for Silent {
            fn name(&self) -> &str {
                "silent"
            }
            fn is_available(&self) -> bool {
                true
            }
            fn execute(&self, _: &str, _: &str) -> Result<SandboxExecutionResult, String> {
                Err("it ran".to_string())
            }
            fn cleanup(&self) -> Result<(), String> {
                Ok(())
            }
        }
        let none = SandboxSelectorConfig::default()
            .with_max_memory_mb(0)
            .with_max_cpu_percent(0.0)
            .with_max_runtime_secs(0);
        assert_eq!(Silent.execute_within("", "", &none).unwrap_err(), "it ran");
        for limited in [
            none.clone().with_max_memory_mb(1),
            none.clone().with_max_cpu_percent(1.0),
            none.clone().with_max_runtime_secs(1),
        ] {
            let error = Silent.execute_within("", "", &limited).unwrap_err();
            assert!(error.contains("NOT run"), "{error}");
        }
    }

    #[test]
    fn docker_containers_carry_the_limits() {
        let backend = DockerBackend::default();
        let asked = SandboxSelectorConfig::default()
            .with_max_memory_mb(64)
            .with_max_cpu_percent(50.0)
            .with_max_runtime_secs(7);
        let limits = backend.limits(&asked).unwrap();
        assert_eq!(limits.timeout, Duration::from_secs(7));

        let server = MockHttpServer::start();
        created(&server, "one");
        failure(&server);
        server.enqueue_text(204, "");
        let docker = docker_config(&limits).with_docker_host(Some(server.url()));
        let executor = ContainerExecutor::new(docker).unwrap();
        let mut sandbox =
            ContainerSandbox::with_executor(executor, ContainerSandboxConfig::default()).unwrap();
        assert!(sandbox.try_execute(&Language::Bash, "true").is_err());
        let body: serde_json::Value = serde_json::from_str(&server.requests()[0].2).unwrap();
        assert_eq!(body["HostConfig"]["Memory"], 64 * 1024 * 1024);
        assert_eq!(body["HostConfig"]["CpuQuota"], 50_000);
        assert_eq!(body["HostConfig"]["NetworkMode"], "none");

        let open = backend.limits(&asked.with_network_enabled(true)).unwrap();
        assert_eq!(
            docker_config(&open).default_network_mode,
            NetworkMode::Bridge
        );
        let wrong = SandboxSelectorConfig::default().with_max_cpu_percent(-1.0);
        assert!(backend.limits(&wrong).is_err());
        assert!(backend.execute("BEGIN END", "cobol").is_err());
    }

    #[test]
    fn test_sandbox_selector_execute_no_backend_error() {
        let selector = SandboxSelector::new(SandboxSelectorConfig::default());
        let result = selector.execute("print(1)", "python");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("No available sandbox backend"));
    }

    #[test]
    fn test_sandbox_selector_preference_ordering() {
        let config = SandboxSelectorConfig {
            preferred_backends: vec![
                "podman".to_string(),
                "wasm".to_string(),
                "process".to_string(),
            ],
            ..SandboxSelectorConfig::default()
        };
        let mut selector = SandboxSelector::new(config);
        // Add in reverse order to verify preference, not insertion order
        selector.add_backend(Box::new(ProcessSandbox::new(30)));
        selector.add_backend(Box::new(WasmSandbox::with_availability(true, 1024)));
        selector.add_backend(Box::new(PodmanBackend::with_availability(true)));

        // Podman is first in preference and available, so it should be selected
        let best = selector.select_best().unwrap();
        assert_eq!(best.name(), "podman");
    }
}
