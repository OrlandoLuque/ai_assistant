//! Butler — auto-detection, configuration, and optimization advisory.
//!
//! Detects the local environment, generates optimal configurations, and provides
//! multi-dimensional optimization recommendations (efficiency, quality, cost,
//! security, scalability, observability).

use crate::agent_policy::{AgentPolicyBuilder, InternetMode};
use crate::agent_profiles::AgentProfile;
use crate::config::{AiConfig, AiProvider};
use crate::http_client::{HttpClient, HttpRequest, UreqClient};
use crate::mode_manager::OperationMode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

// =============================================================================
// Detection types
// =============================================================================

/// Result of a single detector run.
#[derive(Debug)]
pub struct DetectionResult {
    /// Whether the resource was detected.
    pub detected: bool,
    /// Key-value details about what was found.
    pub details: HashMap<String, String>,
    /// Optional suggested configuration string.
    pub suggested_config: Option<String>,
}

impl DetectionResult {
    /// Convenience constructor for a positive detection with details.
    pub fn found(details: HashMap<String, String>) -> Self {
        Self {
            detected: true,
            details,
            suggested_config: None,
        }
    }

    /// Convenience constructor for a negative detection.
    pub fn not_found() -> Self {
        Self {
            detected: false,
            details: HashMap::new(),
            suggested_config: None,
        }
    }
}

/// Trait implemented by each environment detector.
pub trait ResourceDetector: Send + Sync {
    /// Human-readable name of this detector (e.g. "ollama").
    fn name(&self) -> &str;
    /// Run the detection. May make network calls or spawn subprocesses with short timeouts.
    fn detect(&self) -> DetectionResult;
}

// =============================================================================
// Detected environment types
// =============================================================================

/// An LLM provider that was detected in the environment.
#[derive(Debug)]
pub struct DetectedProvider {
    /// Human-readable name (e.g. "Ollama").
    pub name: String,
    /// Corresponding AiProvider variant.
    pub provider_type: AiProvider,
    /// Base URL for the provider.
    pub url: String,
    /// Models that are expected to be available (may be empty).
    pub available_models: Vec<String>,
}

/// The type of software project detected in the working directory.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProjectType {
    Rust,
    Node,
    Python,
    Go,
    Java,
    DotNet,
    Ruby,
    Unknown,
}

/// Version control information.
#[derive(Debug)]
pub struct VcsInfo {
    /// VCS type, currently always "git".
    pub vcs_type: String,
    /// Current branch name.
    pub branch: String,
    /// Whether the repository has any remotes configured.
    pub has_remotes: bool,
}

/// Runtime environment information.
#[derive(Debug)]
pub struct RuntimeInfo {
    /// Operating system name.
    pub os: String,
    /// CPU architecture.
    pub arch: String,
    /// Number of logical CPUs.
    pub cpus: usize,
    /// Whether a GPU was detected.
    pub has_gpu: bool,
    /// Number of GPUs detected (0 when none). Populated from the NVIDIA
    /// detector's `gpu_count` detail; other vendors currently report 1 when
    /// `has_gpu` is true.
    pub gpu_count: usize,
    /// Total GPU VRAM in MiB across all detected GPUs. `None` when we
    /// cannot read it (non-NVIDIA, nvidia-smi missing, CUDA env-var-only
    /// fallback). Drives quantization choice in the runtime recommender.
    pub gpu_vram_mb: Option<u64>,
    /// Whether Docker tooling was detected.
    pub has_docker: bool,
    /// Whether a browser binary was detected.
    pub has_browser: bool,
}

/// Full environment report produced by a Butler scan.
#[derive(Debug)]
pub struct EnvironmentReport {
    /// LLM providers that were detected.
    pub llm_providers: Vec<DetectedProvider>,
    /// The type of project in the working directory, if any.
    pub project_type: Option<ProjectType>,
    /// VCS information, if a repository was detected.
    pub vcs: Option<VcsInfo>,
    /// Runtime information (OS, CPU, GPU, etc.).
    pub runtime: RuntimeInfo,
    /// List of detected capability names.
    pub capabilities: Vec<String>,
    /// Suggested agent profile name.
    pub suggested_agent_profile: String,
    /// Suggested operation mode.
    pub suggested_mode: OperationMode,
}

// =============================================================================
// Built-in detectors
// =============================================================================

/// Detects Ollama by performing a real HTTP check against its API.
#[derive(Debug)]
pub struct OllamaDetector {
    pub base_url: String,
}

impl OllamaDetector {
    pub fn new() -> Self {
        let base_url =
            std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());
        Self { base_url }
    }
}

impl ResourceDetector for OllamaDetector {
    fn name(&self) -> &str {
        "ollama"
    }

    fn detect(&self) -> DetectionResult {
        let url = format!("{}/api/tags", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(std::time::Duration::from_secs(2))) {
            // `is_success()` explicito: antes lo garantizaba `.call()`, que metia
            // el no-2xx en el `Err`. Ahora el no-2xx llega como `Ok` y sin este
            // guardia un 404 pasaria por "detectado, 0 modelos".
            Ok(resp) if resp.is_success() => {
                let mut models = Vec::new();
                if let Ok(body) = resp.text() {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) {
                        if let Some(model_list) = val.get("models").and_then(|v| v.as_array()) {
                            for m in model_list {
                                if let Some(name) = m.get("name").and_then(|v| v.as_str()) {
                                    models.push(name.to_string());
                                }
                            }
                        }
                    }
                }
                let mut details = HashMap::new();
                details.insert("url".to_string(), self.base_url.clone());
                details.insert("model_count".to_string(), models.len().to_string());
                if !models.is_empty() {
                    details.insert("models".to_string(), models.join(", "));
                }
                DetectionResult {
                    detected: true,
                    details,
                    suggested_config: None,
                }
            }
            // Un no-2xx tampoco es este servicio, aunque algo haya contestado.
            Ok(_) | Err(_) => DetectionResult {
                detected: false,
                details: {
                    let mut d = HashMap::new();
                    d.insert("url".to_string(), self.base_url.clone());
                    d.insert(
                        "error".to_string(),
                        "Connection refused or timeout".to_string(),
                    );
                    d
                },
                suggested_config: None,
            },
        }
    }
}

/// Detects LM Studio by performing a real HTTP check against its API.
#[derive(Debug)]
pub struct LmStudioDetector {
    pub base_url: String,
}

impl LmStudioDetector {
    pub fn new() -> Self {
        let base_url =
            std::env::var("LM_STUDIO_URL").unwrap_or_else(|_| "http://127.0.0.1:1234".to_string());
        Self { base_url }
    }
}

impl ResourceDetector for LmStudioDetector {
    fn name(&self) -> &str {
        "lm_studio"
    }

    fn detect(&self) -> DetectionResult {
        let url = format!("{}/v1/models", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(std::time::Duration::from_secs(2))) {
            // `is_success()` explicito: antes lo garantizaba `.call()`, que metia
            // el no-2xx en el `Err`. Ahora el no-2xx llega como `Ok` y sin este
            // guardia un 404 pasaria por "detectado, 0 modelos".
            Ok(resp) if resp.is_success() => {
                let mut models = Vec::new();
                if let Ok(body) = resp.text() {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) {
                        if let Some(data) = val.get("data").and_then(|v| v.as_array()) {
                            for m in data {
                                if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                                    models.push(id.to_string());
                                }
                            }
                        }
                    }
                }
                let mut details = HashMap::new();
                details.insert("url".to_string(), self.base_url.clone());
                details.insert("model_count".to_string(), models.len().to_string());
                if !models.is_empty() {
                    details.insert("models".to_string(), models.join(", "));
                }
                DetectionResult {
                    detected: true,
                    details,
                    suggested_config: None,
                }
            }
            // Un no-2xx tampoco es este servicio, aunque algo haya contestado.
            Ok(_) | Err(_) => DetectionResult {
                detected: false,
                details: {
                    let mut d = HashMap::new();
                    d.insert("url".to_string(), self.base_url.clone());
                    d.insert(
                        "error".to_string(),
                        "Connection refused or timeout".to_string(),
                    );
                    d
                },
                suggested_config: None,
            },
        }
    }
}

/// Detects vLLM by probing `/v1/models` (OpenAI-compatible endpoint).
///
/// vLLM is a GPU-optimized LLM serving engine with PagedAttention and
/// continuous batching. Default port is 8000. Falls back to
/// `VLLM_BASE_URL` env var if set.
#[derive(Debug)]
pub struct VLlmDetector {
    pub base_url: String,
}

impl VLlmDetector {
    pub fn new() -> Self {
        let base_url =
            std::env::var("VLLM_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".to_string());
        Self { base_url }
    }
}

impl Default for VLlmDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl ResourceDetector for VLlmDetector {
    fn name(&self) -> &str {
        "vllm"
    }

    fn detect(&self) -> DetectionResult {
        let url = format!("{}/v1/models", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(std::time::Duration::from_secs(2))) {
            // `is_success()` explicito: antes lo garantizaba `.call()`, que metia
            // el no-2xx en el `Err`. Ahora el no-2xx llega como `Ok` y sin este
            // guardia un 404 pasaria por "detectado, 0 modelos".
            Ok(resp) if resp.is_success() => {
                let mut models = Vec::new();
                if let Ok(body) = resp.text() {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) {
                        if let Some(data) = val.get("data").and_then(|v| v.as_array()) {
                            for m in data {
                                if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                                    models.push(id.to_string());
                                }
                            }
                        }
                    }
                }
                let mut details = HashMap::new();
                details.insert("url".to_string(), self.base_url.clone());
                details.insert("model_count".to_string(), models.len().to_string());
                if !models.is_empty() {
                    details.insert("models".to_string(), models.join(", "));
                }
                DetectionResult {
                    detected: true,
                    details,
                    suggested_config: None,
                }
            }
            // Un no-2xx tampoco es este servicio, aunque algo haya contestado.
            Ok(_) | Err(_) => DetectionResult {
                detected: false,
                details: {
                    let mut d = HashMap::new();
                    d.insert("url".to_string(), self.base_url.clone());
                    d.insert(
                        "error".to_string(),
                        "Connection refused or timeout".to_string(),
                    );
                    d
                },
                suggested_config: None,
            },
        }
    }
}

/// Detects `llama.cpp`'s `llama-server` by probing `/health` (or `/v1/models`).
///
/// Default port 8080. Falls back to `LLAMACPP_BASE_URL` env var if set.
#[derive(Debug)]
pub struct LlamaCppDetector {
    pub base_url: String,
}

impl LlamaCppDetector {
    pub fn new() -> Self {
        let base_url = std::env::var("LLAMACPP_BASE_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8080".to_string());
        Self { base_url }
    }
}

impl Default for LlamaCppDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl ResourceDetector for LlamaCppDetector {
    fn name(&self) -> &str {
        "llamacpp"
    }

    fn detect(&self) -> DetectionResult {
        let url = format!("{}/v1/models", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(std::time::Duration::from_secs(2))) {
            // `is_success()` explicito: antes lo garantizaba `.call()`, que metia
            // el no-2xx en el `Err`. Ahora el no-2xx llega como `Ok` y sin este
            // guardia un 404 pasaria por "detectado, 0 modelos".
            Ok(resp) if resp.is_success() => {
                let mut models = Vec::new();
                if let Ok(body) = resp.text() {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body) {
                        if let Some(data) = val.get("data").and_then(|v| v.as_array()) {
                            for m in data {
                                if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                                    models.push(id.to_string());
                                }
                            }
                        }
                    }
                }
                let mut details = HashMap::new();
                details.insert("url".to_string(), self.base_url.clone());
                details.insert("model_count".to_string(), models.len().to_string());
                if !models.is_empty() {
                    details.insert("models".to_string(), models.join(", "));
                }
                DetectionResult {
                    detected: true,
                    details,
                    suggested_config: None,
                }
            }
            // Un no-2xx tampoco es este servicio, aunque algo haya contestado.
            Ok(_) | Err(_) => DetectionResult {
                detected: false,
                details: {
                    let mut d = HashMap::new();
                    d.insert("url".to_string(), self.base_url.clone());
                    d.insert(
                        "error".to_string(),
                        "Connection refused or timeout".to_string(),
                    );
                    d
                },
                suggested_config: None,
            },
        }
    }
}

/// Detects cloud API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).
#[derive(Debug)]
pub struct CloudApiDetector;

impl ResourceDetector for CloudApiDetector {
    fn name(&self) -> &str {
        "cloud_api"
    }

    fn detect(&self) -> DetectionResult {
        let has_openai = std::env::var("OPENAI_API_KEY").is_ok();
        let has_anthropic = std::env::var("ANTHROPIC_API_KEY").is_ok();

        if !has_openai && !has_anthropic {
            return DetectionResult::not_found();
        }

        let mut details = HashMap::new();
        if has_openai {
            details.insert("openai".to_string(), "true".to_string());
        }
        if has_anthropic {
            details.insert("anthropic".to_string(), "true".to_string());
        }
        DetectionResult::found(details)
    }
}

/// Detects project type by looking for common manifest files.
#[derive(Debug)]
pub struct ProjectTypeDetector {
    pub root: PathBuf,
}

impl ResourceDetector for ProjectTypeDetector {
    fn name(&self) -> &str {
        "project_type"
    }

    fn detect(&self) -> DetectionResult {
        let checks: &[(&str, &str)] = &[
            ("Cargo.toml", "rust"),
            ("package.json", "node"),
            ("requirements.txt", "python"),
            ("pyproject.toml", "python"),
            ("setup.py", "python"),
            ("go.mod", "go"),
            ("pom.xml", "java"),
            ("build.gradle", "java"),
            ("*.csproj", "dotnet"),
            ("*.sln", "dotnet"),
            ("Gemfile", "ruby"),
        ];

        for &(file, lang) in checks {
            if file.starts_with('*') {
                // Glob-style check: look for any file with that extension
                let ext = file.trim_start_matches('*');
                if has_file_with_extension(&self.root, ext) {
                    let mut details = HashMap::new();
                    details.insert("type".to_string(), lang.to_string());
                    details.insert("marker".to_string(), file.to_string());
                    return DetectionResult::found(details);
                }
            } else if self.root.join(file).exists() {
                let mut details = HashMap::new();
                details.insert("type".to_string(), lang.to_string());
                details.insert("marker".to_string(), file.to_string());
                return DetectionResult::found(details);
            }
        }

        // Unknown project type
        let mut details = HashMap::new();
        details.insert("type".to_string(), "unknown".to_string());
        DetectionResult {
            detected: true,
            details,
            suggested_config: None,
        }
    }
}

/// Detects Git by looking for a `.git` directory and reading `HEAD`.
#[derive(Debug)]
pub struct GitDetector {
    pub root: PathBuf,
}

impl ResourceDetector for GitDetector {
    fn name(&self) -> &str {
        "git"
    }

    fn detect(&self) -> DetectionResult {
        let git_dir = self.root.join(".git");
        if !git_dir.is_dir() {
            return DetectionResult::not_found();
        }

        let mut details = HashMap::new();
        details.insert("vcs".to_string(), "git".to_string());

        // Read current branch from HEAD
        let head_path = git_dir.join("HEAD");
        if let Ok(content) = std::fs::read_to_string(&head_path) {
            let trimmed = content.trim();
            if let Some(branch) = trimmed.strip_prefix("ref: refs/heads/") {
                details.insert("branch".to_string(), branch.to_string());
            } else {
                details.insert("branch".to_string(), "detached".to_string());
            }
        }

        // Check for remotes directory
        let remotes_dir = git_dir.join("refs").join("remotes");
        let has_remotes = remotes_dir.is_dir()
            && std::fs::read_dir(&remotes_dir)
                .map(|mut d| d.next().is_some())
                .unwrap_or(false);
        details.insert("has_remotes".to_string(), has_remotes.to_string());

        DetectionResult::found(details)
    }
}

/// Detects Docker by checking if the docker daemon is running.
#[derive(Debug)]
pub struct DockerDetector;

impl ResourceDetector for DockerDetector {
    fn name(&self) -> &str {
        "docker"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();

        // Check if docker command exists and daemon is running
        match std::process::Command::new("docker")
            .args(["info", "--format", "{{.ServerVersion}}"])
            .output()
        {
            Ok(output) if output.status.success() => {
                let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
                details.insert("docker_version".to_string(), version);
                details.insert("daemon_running".to_string(), "true".to_string());

                // Check for Dockerfile
                if std::path::Path::new("Dockerfile").exists()
                    || std::path::Path::new("docker-compose.yml").exists()
                    || std::path::Path::new("docker-compose.yaml").exists()
                {
                    details.insert("has_dockerfile".to_string(), "true".to_string());
                }

                DetectionResult {
                    detected: true,
                    details,
                    suggested_config: None,
                }
            }
            Ok(output) => {
                // docker exists but daemon not running
                let stderr = String::from_utf8_lossy(&output.stderr).to_string();
                if stderr.contains("Cannot connect") || stderr.contains("not running") {
                    details.insert("docker_installed".to_string(), "true".to_string());
                    details.insert("daemon_running".to_string(), "false".to_string());
                }
                DetectionResult {
                    detected: false,
                    details,
                    suggested_config: None,
                }
            }
            Err(_) => {
                // docker not installed
                DetectionResult {
                    detected: false,
                    details,
                    suggested_config: None,
                }
            }
        }
    }
}

/// Detects GPU availability via subprocess checks and env vars.
#[derive(Debug)]
pub struct GpuDetector;

impl ResourceDetector for GpuDetector {
    fn name(&self) -> &str {
        "gpu"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();

        // Try nvidia-smi
        #[cfg(not(target_os = "macos"))]
        {
            match std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
                .output()
            {
                Ok(output) if output.status.success() => {
                    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
                    let gpus: Vec<&str> = stdout.trim().lines().collect();
                    details.insert("gpu_type".to_string(), "nvidia".to_string());
                    details.insert("gpu_count".to_string(), gpus.len().to_string());
                    if let Some(first) = gpus.first() {
                        details.insert("gpu_info".to_string(), first.to_string());
                    }
                    // Parse total VRAM across all GPUs. Format is
                    // "NAME, MEM MiB" per line.
                    let mut total_vram_mb: u64 = 0;
                    for line in &gpus {
                        if let Some(mem) = line.split(',').nth(1) {
                            let num = mem
                                .trim()
                                .split_whitespace()
                                .next()
                                .unwrap_or("")
                                .parse::<u64>()
                                .ok();
                            if let Some(n) = num {
                                total_vram_mb += n;
                            }
                        }
                    }
                    if total_vram_mb > 0 {
                        details.insert("gpu_vram_mb".to_string(), total_vram_mb.to_string());
                    }
                    return DetectionResult {
                        detected: true,
                        details,
                        suggested_config: None,
                    };
                }
                _ => {}
            }
        }

        // Check CUDA env vars as fallback
        if std::env::var("CUDA_VISIBLE_DEVICES").is_ok() || std::env::var("CUDA_HOME").is_ok() {
            details.insert("gpu_type".to_string(), "nvidia (env vars only)".to_string());
            return DetectionResult {
                detected: true,
                details,
                suggested_config: None,
            };
        }

        // macOS: check for Apple Silicon
        #[cfg(target_os = "macos")]
        {
            match std::process::Command::new("sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
            {
                Ok(output) if output.status.success() => {
                    let cpu = String::from_utf8_lossy(&output.stdout).to_string();
                    if cpu.contains("Apple") {
                        details.insert("gpu_type".to_string(), "apple_silicon".to_string());
                        details.insert("gpu_info".to_string(), cpu.trim().to_string());
                        return DetectionResult {
                            detected: true,
                            details,
                            suggested_config: None,
                        };
                    }
                }
                _ => {}
            }
        }

        DetectionResult {
            detected: false,
            details,
            suggested_config: None,
        }
    }
}

/// Detects browser availability by checking env vars and common installation paths.
#[derive(Debug)]
pub struct BrowserDetector;

impl ResourceDetector for BrowserDetector {
    fn name(&self) -> &str {
        "browser"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();

        // Check env vars first
        for var in ["CHROME_BIN", "CHROMIUM_BIN"] {
            if let Ok(path) = std::env::var(var) {
                let p = std::path::PathBuf::from(&path);
                if p.exists() {
                    details.insert("browser_path".to_string(), path);
                    details.insert("source".to_string(), format!("${}", var));
                    return DetectionResult {
                        detected: true,
                        details,
                        suggested_config: None,
                    };
                }
            }
        }

        // Check common installation paths
        let candidates: Vec<&str> = {
            #[cfg(target_os = "windows")]
            {
                vec![
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                ]
            }
            #[cfg(target_os = "macos")]
            {
                vec![
                    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                    "/Applications/Chromium.app/Contents/MacOS/Chromium",
                ]
            }
            #[cfg(target_os = "linux")]
            {
                vec![
                    "/usr/bin/google-chrome",
                    "/usr/bin/google-chrome-stable",
                    "/usr/bin/chromium-browser",
                    "/usr/bin/chromium",
                ]
            }
            #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
            {
                vec![]
            }
        };

        for candidate in candidates {
            if std::path::Path::new(candidate).exists() {
                details.insert("browser_path".to_string(), candidate.to_string());
                details.insert("source".to_string(), "system path".to_string());
                return DetectionResult {
                    detected: true,
                    details,
                    suggested_config: None,
                };
            }
        }

        DetectionResult {
            detected: false,
            details,
            suggested_config: None,
        }
    }
}

/// Detects internet connectivity by performing real HTTP checks.
#[derive(Debug)]
pub struct NetworkDetector;

impl ResourceDetector for NetworkDetector {
    fn name(&self) -> &str {
        "network"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();

        // Check proxy env vars
        for var in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "http_proxy",
            "https_proxy",
            "NO_PROXY",
            "no_proxy",
        ] {
            if let Ok(val) = std::env::var(var) {
                details.insert(format!("proxy_{}", var.to_lowercase()), val);
            }
        }

        // Real connectivity test — try multiple endpoints
        let test_urls = [
            "https://httpbin.org/get",
            "https://api.github.com",
            "https://www.google.com",
        ];

        let mut connected = false;
        for url in &test_urls {
            match UreqClient
                .send(&HttpRequest::get(*url).timeout(std::time::Duration::from_secs(3)))
            {
                Ok(resp) => {
                    details.insert("internet".to_string(), "available".to_string());
                    details.insert("test_url".to_string(), url.to_string());
                    details.insert("status".to_string(), resp.status.to_string());
                    connected = true;
                    break;
                }
                Err(_) => continue,
            }
        }

        if !connected {
            details.insert("internet".to_string(), "unavailable".to_string());
        }

        DetectionResult {
            detected: connected,
            details,
            suggested_config: None,
        }
    }
}

/// Detects local Whisper resources: whisper.cpp HTTP server and/or model files.
#[derive(Debug)]
pub struct WhisperDetector;

impl ResourceDetector for WhisperDetector {
    fn name(&self) -> &str {
        "whisper_local"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();
        let mut detected = false;

        // 1. Check for whisper.cpp server (default port 8080, OpenAI-compatible)
        let server_url = std::env::var("WHISPER_SERVER_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8080".to_string());
        match UreqClient.send(
            &HttpRequest::get(format!("{}/v1/models", server_url))
                .timeout(std::time::Duration::from_secs(2)),
        ) {
            Ok(_) => {
                details.insert("whisper_server".to_string(), server_url);
                details.insert("server_available".to_string(), "true".to_string());
                detected = true;
            }
            Err(_) => {
                details.insert("server_available".to_string(), "false".to_string());
            }
        }

        // 2. Check for WHISPER_MODEL_PATH env var
        if let Ok(model_path) = std::env::var("WHISPER_MODEL_PATH") {
            let path = std::path::Path::new(&model_path);
            if path.exists() {
                details.insert("model_path".to_string(), model_path);
                details.insert("model_exists".to_string(), "true".to_string());
                detected = true;
            } else {
                details.insert("model_path".to_string(), model_path);
                details.insert("model_exists".to_string(), "false".to_string());
            }
        }

        // 3. Check common whisper model locations
        let common_paths = [
            "models/ggml-base.en.bin",
            "models/ggml-small.en.bin",
            "models/ggml-medium.en.bin",
            "models/ggml-large.bin",
        ];
        for path_str in &common_paths {
            let path = std::path::Path::new(path_str);
            if path.exists() {
                details.insert("discovered_model".to_string(), path_str.to_string());
                detected = true;
                break;
            }
        }

        // 4. Check ~/.cache/whisper/ (common download location)
        if let Some(home) = dirs_home() {
            let whisper_cache = home.join(".cache").join("whisper");
            if whisper_cache.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&whisper_cache) {
                    let models: Vec<String> = entries
                        .flatten()
                        .filter_map(|e| {
                            let name = e.file_name().to_string_lossy().to_string();
                            if name.ends_with(".bin") {
                                Some(name)
                            } else {
                                None
                            }
                        })
                        .collect();
                    if !models.is_empty() {
                        details.insert("cached_models".to_string(), models.join(", "));
                        detected = true;
                    }
                }
            }
        }

        if !detected {
            details.insert(
                "suggestion".to_string(),
                "Set WHISPER_MODEL_PATH or start whisper.cpp server on port 8080".to_string(),
            );
        }

        DetectionResult {
            detected,
            details,
            suggested_config: if detected {
                Some("whisper-local STT available".to_string())
            } else {
                None
            },
        }
    }
}

/// Detects a local Piper TTS HTTP server.
#[derive(Debug)]
pub struct PiperDetector {
    pub base_url: String,
}

impl PiperDetector {
    pub fn new() -> Self {
        let base_url =
            std::env::var("PIPER_URL").unwrap_or_else(|_| "http://127.0.0.1:5000".to_string());
        Self { base_url }
    }
}

impl ResourceDetector for PiperDetector {
    fn name(&self) -> &str {
        "piper_tts"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();
        details.insert("url".to_string(), self.base_url.clone());

        match UreqClient
            .send(&HttpRequest::get(&self.base_url).timeout(std::time::Duration::from_secs(2)))
        {
            // CUALQUIER estado significa que el servidor esta arriba (un 400 es
            // "falta el texto", que ya prueba que hay alguien). Antes esto eran
            // DOS brazos identicos --- `Ok(_)` y `Err(StatusCode(_))` --- porque
            // `.call()` partia en dos lo que aqui es una sola cosa. Detras del
            // puerto los dos son `Ok` y el duplicado desaparece.
            Ok(_) => {
                details.insert("available".to_string(), "true".to_string());
                DetectionResult {
                    detected: true,
                    details,
                    suggested_config: Some(
                        "Piper TTS available for local speech synthesis".to_string(),
                    ),
                }
            }
            Err(_) => {
                details.insert("available".to_string(), "false".to_string());
                details.insert(
                    "error".to_string(),
                    "Connection refused or timeout".to_string(),
                );
                DetectionResult {
                    detected: false,
                    details,
                    suggested_config: None,
                }
            }
        }
    }
}

/// Detects a local Coqui TTS HTTP server.
#[derive(Debug)]
pub struct CoquiDetector {
    pub base_url: String,
}

impl CoquiDetector {
    pub fn new() -> Self {
        let base_url =
            std::env::var("COQUI_URL").unwrap_or_else(|_| "http://127.0.0.1:5002".to_string());
        Self { base_url }
    }
}

impl ResourceDetector for CoquiDetector {
    fn name(&self) -> &str {
        "coqui_tts"
    }

    fn detect(&self) -> DetectionResult {
        let mut details = HashMap::new();
        details.insert("url".to_string(), self.base_url.clone());

        match UreqClient
            .send(&HttpRequest::get(&self.base_url).timeout(std::time::Duration::from_secs(2)))
        {
            Ok(resp) => {
                if resp.status == 200 {
                    details.insert("available".to_string(), "true".to_string());
                    DetectionResult {
                        detected: true,
                        details,
                        suggested_config: Some(
                            "Coqui TTS available for local speech synthesis".to_string(),
                        ),
                    }
                } else {
                    details.insert("available".to_string(), "false".to_string());
                    details.insert("status".to_string(), resp.status.to_string());
                    DetectionResult {
                        detected: false,
                        details,
                        suggested_config: None,
                    }
                }
            }
            Err(_) => {
                details.insert("available".to_string(), "false".to_string());
                details.insert(
                    "error".to_string(),
                    "Connection refused or timeout".to_string(),
                );
                DetectionResult {
                    detected: false,
                    details,
                    suggested_config: None,
                }
            }
        }
    }
}

// =============================================================================
// Butler
// =============================================================================

/// The Butler: auto-detects the local environment and suggests optimal configuration.
pub struct Butler {
    detectors: Vec<Box<dyn ResourceDetector>>,
    cache: HashMap<String, DetectionResult>,
}

impl Butler {
    /// Create a new Butler with all built-in detectors pointing to the current directory.
    pub fn new() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::with_root(cwd)
    }

    /// Create a new Butler with all built-in detectors pointing to the given root directory.
    pub fn with_root(root: PathBuf) -> Self {
        let detectors: Vec<Box<dyn ResourceDetector>> = vec![
            Box::new(OllamaDetector::new()),
            Box::new(LmStudioDetector::new()),
            Box::new(VLlmDetector::new()),
            Box::new(LlamaCppDetector::new()),
            Box::new(CloudApiDetector),
            Box::new(ProjectTypeDetector { root: root.clone() }),
            Box::new(GitDetector { root: root.clone() }),
            Box::new(DockerDetector),
            Box::new(GpuDetector),
            Box::new(BrowserDetector),
            Box::new(NetworkDetector),
            Box::new(WhisperDetector),
            Box::new(PiperDetector::new()),
            Box::new(CoquiDetector::new()),
        ];
        Self {
            detectors,
            cache: HashMap::new(),
        }
    }

    /// Add a custom detector.
    pub fn add_detector(&mut self, d: Box<dyn ResourceDetector>) {
        self.detectors.push(d);
    }

    /// Run all detectors, cache results, and produce an `EnvironmentReport`.
    pub fn scan(&mut self) -> EnvironmentReport {
        // Run every detector and cache by name. Detectors are independent and
        // several make network calls or spawn subprocesses, so run them
        // CONCURRENTLY (scoped threads): serial execution made a full scan take
        // tens of seconds; concurrent it is ≈ the slowest single probe.
        self.cache.clear();
        let results: Vec<(String, DetectionResult)> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .detectors
                .iter()
                .map(|d| s.spawn(move || (d.name().to_string(), d.detect())))
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for (name, result) in results {
            self.cache.insert(name, result);
        }

        // Build report from cached results
        let mut llm_providers = Vec::new();
        let mut capabilities = Vec::new();

        // Ollama
        if let Some(r) = self.cache.get("ollama") {
            if r.detected {
                let url = r
                    .details
                    .get("url")
                    .cloned()
                    .unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
                llm_providers.push(DetectedProvider {
                    name: "Ollama".to_string(),
                    provider_type: AiProvider::Ollama,
                    url,
                    available_models: r
                        .details
                        .get("models")
                        .map(|m| m.split(", ").map(|s| s.to_string()).collect())
                        .unwrap_or_default(),
                });
                capabilities.push("ollama".to_string());
            }
        }

        // LM Studio
        if let Some(r) = self.cache.get("lm_studio") {
            if r.detected {
                let url = r
                    .details
                    .get("url")
                    .cloned()
                    .unwrap_or_else(|| "http://127.0.0.1:1234".to_string());
                llm_providers.push(DetectedProvider {
                    name: "LM Studio".to_string(),
                    provider_type: AiProvider::LMStudio,
                    url,
                    available_models: r
                        .details
                        .get("models")
                        .map(|m| m.split(", ").map(|s| s.to_string()).collect())
                        .unwrap_or_default(),
                });
                capabilities.push("lm_studio".to_string());
            }
        }

        // vLLM
        if let Some(r) = self.cache.get("vllm") {
            if r.detected {
                let url = r
                    .details
                    .get("url")
                    .cloned()
                    .unwrap_or_else(|| "http://127.0.0.1:8000".to_string());
                llm_providers.push(DetectedProvider {
                    name: "vLLM".to_string(),
                    provider_type: AiProvider::VLLM,
                    url,
                    available_models: r
                        .details
                        .get("models")
                        .map(|m| m.split(", ").map(|s| s.to_string()).collect())
                        .unwrap_or_default(),
                });
                capabilities.push("vllm".to_string());
            }
        }

        // llama.cpp
        if let Some(r) = self.cache.get("llamacpp") {
            if r.detected {
                let url = r
                    .details
                    .get("url")
                    .cloned()
                    .unwrap_or_else(|| "http://127.0.0.1:8080".to_string());
                llm_providers.push(DetectedProvider {
                    name: "llama.cpp".to_string(),
                    provider_type: AiProvider::LlamaCpp,
                    url,
                    available_models: r
                        .details
                        .get("models")
                        .map(|m| m.split(", ").map(|s| s.to_string()).collect())
                        .unwrap_or_default(),
                });
                capabilities.push("llamacpp".to_string());
            }
        }

        // Cloud APIs
        if let Some(r) = self.cache.get("cloud_api") {
            if r.detected {
                if r.details
                    .get("anthropic")
                    .map(|v| v == "true")
                    .unwrap_or(false)
                {
                    llm_providers.push(DetectedProvider {
                        name: "Anthropic".to_string(),
                        provider_type: AiProvider::Anthropic,
                        url: "https://api.anthropic.com".to_string(),
                        available_models: Vec::new(),
                    });
                    capabilities.push("anthropic_api".to_string());
                }
                if r.details
                    .get("openai")
                    .map(|v| v == "true")
                    .unwrap_or(false)
                {
                    llm_providers.push(DetectedProvider {
                        name: "OpenAI".to_string(),
                        provider_type: AiProvider::OpenAI,
                        url: "https://api.openai.com".to_string(),
                        available_models: Vec::new(),
                    });
                    capabilities.push("openai_api".to_string());
                }
            }
        }

        // Project type
        let project_type = if let Some(r) = self.cache.get("project_type") {
            if r.detected {
                let pt = r
                    .details
                    .get("type")
                    .map(|s| s.as_str())
                    .unwrap_or("unknown");
                Some(parse_project_type(pt))
            } else {
                None
            }
        } else {
            None
        };

        if project_type.is_some() {
            capabilities.push("project".to_string());
        }

        // VCS
        let vcs = if let Some(r) = self.cache.get("git") {
            if r.detected {
                let branch = r.details.get("branch").cloned().unwrap_or_default();
                let has_remotes = r
                    .details
                    .get("has_remotes")
                    .map(|v| v == "true")
                    .unwrap_or(false);
                capabilities.push("git".to_string());
                Some(VcsInfo {
                    vcs_type: "git".to_string(),
                    branch,
                    has_remotes,
                })
            } else {
                None
            }
        } else {
            None
        };

        // Docker
        let has_docker = self
            .cache
            .get("docker")
            .map(|r| r.detected)
            .unwrap_or(false);
        if has_docker {
            capabilities.push("docker".to_string());
        }

        // GPU
        let gpu_result = self.cache.get("gpu");
        let has_gpu = gpu_result.map(|r| r.detected).unwrap_or(false);
        let gpu_count = gpu_result
            .and_then(|r| r.details.get("gpu_count"))
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if has_gpu { 1 } else { 0 });
        let gpu_vram_mb = gpu_result
            .and_then(|r| r.details.get("gpu_vram_mb"))
            .and_then(|s| s.parse::<u64>().ok());
        if has_gpu {
            capabilities.push("gpu".to_string());
        }

        // Browser
        let has_browser = self
            .cache
            .get("browser")
            .map(|r| r.detected)
            .unwrap_or(false);
        if has_browser {
            capabilities.push("browser".to_string());
        }

        // Network
        if let Some(r) = self.cache.get("network") {
            if r.detected {
                capabilities.push("network".to_string());
            }
        }

        // Speech — Whisper local STT
        if let Some(r) = self.cache.get("whisper_local") {
            if r.detected {
                capabilities.push("whisper_stt".to_string());
            }
        }

        // Speech — Piper TTS
        if let Some(r) = self.cache.get("piper_tts") {
            if r.detected {
                capabilities.push("piper_tts".to_string());
            }
        }

        // Speech — Coqui TTS
        if let Some(r) = self.cache.get("coqui_tts") {
            if r.detected {
                capabilities.push("coqui_tts".to_string());
            }
        }

        let runtime = RuntimeInfo {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpus: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            has_gpu,
            gpu_count,
            gpu_vram_mb,
            has_docker,
            has_browser,
        };

        // Suggest profile and mode
        let (suggested_agent_profile, suggested_mode) = suggest_profile_and_mode(&project_type);

        EnvironmentReport {
            llm_providers,
            project_type,
            vcs,
            runtime,
            capabilities,
            suggested_agent_profile,
            suggested_mode,
        }
    }

    /// Retrieve the cached result for a detector by name (available after `scan`).
    pub fn cached_result(&self, detector_name: &str) -> Option<&DetectionResult> {
        self.cache.get(detector_name)
    }

    /// Suggest an `AiConfig` based on the environment report.
    pub fn suggest_config(&self, report: &EnvironmentReport) -> AiConfig {
        let mut config = AiConfig::default();

        // Priority: Anthropic > OpenAI > Ollama > LMStudio > default
        for provider in &report.llm_providers {
            match &provider.provider_type {
                AiProvider::Anthropic => {
                    config.provider = AiProvider::Anthropic;
                    return config;
                }
                _ => {}
            }
        }
        for provider in &report.llm_providers {
            match &provider.provider_type {
                AiProvider::OpenAI => {
                    config.provider = AiProvider::OpenAI;
                    return config;
                }
                _ => {}
            }
        }
        for provider in &report.llm_providers {
            match &provider.provider_type {
                AiProvider::Ollama => {
                    config.provider = AiProvider::Ollama;
                    config.ollama_url = provider.url.clone();
                    return config;
                }
                _ => {}
            }
        }
        for provider in &report.llm_providers {
            match &provider.provider_type {
                AiProvider::VLLM => {
                    config.provider = AiProvider::VLLM;
                    config.vllm_url = provider.url.clone();
                    return config;
                }
                _ => {}
            }
        }
        for provider in &report.llm_providers {
            match &provider.provider_type {
                AiProvider::LlamaCpp => {
                    config.provider = AiProvider::LlamaCpp;
                    config.llamacpp_url = provider.url.clone();
                    return config;
                }
                _ => {}
            }
        }
        for provider in &report.llm_providers {
            match &provider.provider_type {
                AiProvider::LMStudio => {
                    config.provider = AiProvider::LMStudio;
                    config.lm_studio_url = provider.url.clone();
                    return config;
                }
                _ => {}
            }
        }

        config
    }

    /// Suggest an `AgentProfile` based on the environment report.
    pub fn suggest_agent_profile(&self, report: &EnvironmentReport) -> AgentProfile {
        let has_project = report.project_type.is_some()
            && !matches!(report.project_type.as_ref(), Some(ProjectType::Unknown));

        if has_project {
            // Coding assistant profile
            let mut builder = AgentPolicyBuilder::new()
                .allow_path(std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
                .max_iterations(100)
                .max_cost(2.0);

            if report.capabilities.contains(&"network".to_string()) {
                builder = builder.internet(InternetMode::SearchOnly);
            }

            AgentProfile {
                name: "coding-assistant".to_string(),
                description: "Auto-detected coding assistant for local project".to_string(),
                policy: builder.build(),
                model: None,
                system_prompt: Some(
                    "You are a coding assistant. Help the user write, debug, and refactor code."
                        .to_string(),
                ),
                tools: vec![
                    "read_file".to_string(),
                    "write_file".to_string(),
                    "run_command".to_string(),
                ],
                mcp_servers: Vec::new(),
                mode: OperationMode::Programming,
                tags: vec!["coding".to_string(), "auto-detected".to_string()],
            }
        } else {
            // Research agent profile
            let mut builder = AgentPolicyBuilder::new().max_iterations(80).max_cost(3.0);

            if report.capabilities.contains(&"network".to_string()) {
                builder = builder.internet(InternetMode::FullAccess);
            }

            AgentProfile {
                name: "research-agent".to_string(),
                description: "Auto-detected research agent (no project found)".to_string(),
                policy: builder.build(),
                model: None,
                system_prompt: Some(
                    "You are a research agent. Search the web, read documents, and synthesize information."
                        .to_string(),
                ),
                tools: vec![
                    "web_search".to_string(),
                    "web_fetch".to_string(),
                    "read_file".to_string(),
                ],
                mcp_servers: Vec::new(),
                mode: OperationMode::Assistant,
                tags: vec!["research".to_string(), "auto-detected".to_string()],
            }
        }
    }

    /// Suggest a speech provider configuration based on detected capabilities.
    ///
    /// Returns a tuple of (stt_provider_name, tts_provider_name) suggestions.
    /// Either may be `None` if no suitable provider was detected.
    pub fn suggest_speech_config(&self) -> (Option<String>, Option<String>) {
        // STT: prefer local whisper > cloud OpenAI
        let stt = if self
            .cache
            .get("whisper_local")
            .map(|r| r.detected)
            .unwrap_or(false)
        {
            let has_server = self
                .cache
                .get("whisper_local")
                .and_then(|r| r.details.get("server_available"))
                .map(|v| v == "true")
                .unwrap_or(false);
            if has_server {
                Some("openai+local".to_string())
            } else {
                Some("whisper-local".to_string())
            }
        } else if self
            .cache
            .get("cloud_api")
            .and_then(|r| r.details.get("openai"))
            .map(|v| v == "true")
            .unwrap_or(false)
        {
            Some("openai".to_string())
        } else {
            None
        };

        // TTS: prefer Piper > Coqui > cloud OpenAI
        let tts = if self
            .cache
            .get("piper_tts")
            .map(|r| r.detected)
            .unwrap_or(false)
        {
            Some("piper".to_string())
        } else if self
            .cache
            .get("coqui_tts")
            .map(|r| r.detected)
            .unwrap_or(false)
        {
            Some("coqui".to_string())
        } else if self
            .cache
            .get("cloud_api")
            .and_then(|r| r.details.get("openai"))
            .map(|v| v == "true")
            .unwrap_or(false)
        {
            Some("openai".to_string())
        } else {
            None
        };

        (stt, tts)
    }
}

impl fmt::Debug for Butler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Butler")
            .field("detectors", &"<...>")
            .field("cache", &self.cache)
            .finish()
    }
}

impl Default for Butler {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// Advisor types
// =============================================================================

/// Category of optimization recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum OptimizationCategory {
    /// Reduce latency, use caching, batch requests, compiled routing.
    Efficiency,
    /// Enable guardrails, use better models, enable RAG for factual queries.
    Quality,
    /// Route cheap tasks to local models, budget limits, cost-effective selection.
    Cost,
    /// PII detection, guardrails, RBAC, encrypted storage.
    Security,
    /// Distributed setup, memory persistence, load balancing.
    Scalability,
    /// Tracing, metrics, logging, alerting.
    Observability,
}

impl fmt::Display for OptimizationCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Efficiency => write!(f, "efficiency"),
            Self::Quality => write!(f, "quality"),
            Self::Cost => write!(f, "cost"),
            Self::Security => write!(f, "security"),
            Self::Scalability => write!(f, "scalability"),
            Self::Observability => write!(f, "observability"),
        }
    }
}

/// Priority level for a recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RecommendationPriority {
    /// Nice to have, minor improvement.
    Low,
    /// Noticeable improvement, worth enabling.
    Medium,
    /// Significant improvement, strongly recommended.
    High,
    /// Essential for production use; leaving this off is a risk.
    Critical,
}

impl fmt::Display for RecommendationPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Low => write!(f, "low"),
            Self::Medium => write!(f, "medium"),
            Self::High => write!(f, "high"),
            Self::Critical => write!(f, "critical"),
        }
    }
}

/// A single optimization recommendation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ButlerRecommendation {
    /// Which optimization category this falls into.
    pub category: OptimizationCategory,
    /// Priority of this recommendation.
    pub priority: RecommendationPriority,
    /// Short title (e.g., "Enable response caching").
    pub title: String,
    /// Detailed description explaining why this is recommended.
    pub description: String,
    /// Actionable instruction for the user.
    pub action: String,
    /// Feature flag that enables this capability. `None` if always available.
    pub feature_flag: Option<String>,
    /// Whether this recommendation is already satisfied.
    pub already_enabled: bool,
}

/// Summary statistics for the advisor report.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdvisorSummary {
    /// Total number of recommendations.
    pub total: usize,
    /// Number already enabled (satisfied).
    pub already_enabled: usize,
    /// Count by category.
    pub by_category: HashMap<OptimizationCategory, usize>,
    /// Count by priority.
    pub by_priority: HashMap<RecommendationPriority, usize>,
    /// Top priority among pending (non-enabled) recommendations.
    pub top_priority: Option<RecommendationPriority>,
}

/// Full advisor report with all recommendations and summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdvisorReport {
    /// All generated recommendations, sorted by priority descending.
    pub recommendations: Vec<ButlerRecommendation>,
    /// Summary statistics.
    pub summary: AdvisorSummary,
}

impl AdvisorReport {
    /// Get only the pending (not yet enabled) recommendations.
    pub fn pending(&self) -> Vec<&ButlerRecommendation> {
        self.recommendations
            .iter()
            .filter(|r| !r.already_enabled)
            .collect()
    }

    /// Get recommendations filtered by category.
    pub fn by_category(&self, cat: OptimizationCategory) -> Vec<&ButlerRecommendation> {
        self.recommendations
            .iter()
            .filter(|r| r.category == cat)
            .collect()
    }

    /// Get recommendations filtered by minimum priority.
    pub fn by_min_priority(&self, min: RecommendationPriority) -> Vec<&ButlerRecommendation> {
        self.recommendations
            .iter()
            .filter(|r| r.priority >= min)
            .collect()
    }
}

/// Configuration snapshot for the advisor to analyze.
///
/// Captures which features and settings are currently active so the advisor
/// can determine what is already enabled vs. what should be recommended.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AdvisorConfig {
    /// Whether response caching is enabled.
    pub caching_enabled: bool,
    /// Whether RAG is enabled.
    pub rag_enabled: bool,
    /// Whether guardrails pipeline is active.
    pub guardrails_enabled: bool,
    /// Whether PII detection is enabled.
    pub pii_detection_enabled: bool,
    /// Whether RBAC/access control is enabled.
    pub access_control_enabled: bool,
    /// Whether audit logging is enabled.
    pub audit_logging_enabled: bool,
    /// Whether OpenTelemetry tracing is enabled.
    pub otel_enabled: bool,
    /// Whether memory persistence is configured.
    pub memory_persistence_enabled: bool,
    /// Whether bandit/advanced routing is used.
    pub advanced_routing_enabled: bool,
    /// Whether budget limits are set.
    pub budget_limits_set: bool,
    /// Whether rate limiting is enabled.
    pub rate_limiting_enabled: bool,
    /// Whether content encryption is enabled.
    pub content_encryption_enabled: bool,
    /// Whether eval-suite benchmarking has been run.
    pub eval_suite_used: bool,
    /// Whether distributed features are active.
    pub distributed_enabled: bool,
    /// Whether constrained decoding is used.
    pub constrained_decoding_enabled: bool,
    /// Whether HITL approval gates are configured.
    pub hitl_enabled: bool,
    /// Active feature flags (e.g., `["full", "butler", "rag"]`).
    #[serde(default)]
    pub active_features: Vec<String>,
    /// Whether anti-hallucination pipeline is enabled.
    #[serde(default)]
    pub anti_hallucination_enabled: bool,
    /// Whether quality gates are configured.
    #[serde(default)]
    pub quality_gates_configured: bool,
    /// Whether research mode is enabled.
    #[serde(default)]
    pub research_mode_enabled: bool,
    /// Whether academic API keys are present in environment.
    #[serde(default)]
    pub academic_api_keys_present: bool,
}

with_setters!(AdvisorConfig {
    with_caching_enabled -> caching_enabled: bool,
    with_rag_enabled -> rag_enabled: bool,
    with_guardrails_enabled -> guardrails_enabled: bool,
    with_pii_detection_enabled -> pii_detection_enabled: bool,
    with_access_control_enabled -> access_control_enabled: bool,
    with_audit_logging_enabled -> audit_logging_enabled: bool,
    with_otel_enabled -> otel_enabled: bool,
    with_memory_persistence_enabled -> memory_persistence_enabled: bool,
    with_advanced_routing_enabled -> advanced_routing_enabled: bool,
    with_budget_limits_set -> budget_limits_set: bool,
    with_rate_limiting_enabled -> rate_limiting_enabled: bool,
    with_content_encryption_enabled -> content_encryption_enabled: bool,
    with_eval_suite_used -> eval_suite_used: bool,
    with_distributed_enabled -> distributed_enabled: bool,
    with_constrained_decoding_enabled -> constrained_decoding_enabled: bool,
    with_hitl_enabled -> hitl_enabled: bool,
    with_active_features -> active_features: Vec<String>,
    with_anti_hallucination_enabled -> anti_hallucination_enabled: bool,
    with_quality_gates_configured -> quality_gates_configured: bool,
    with_research_mode_enabled -> research_mode_enabled: bool,
    with_academic_api_keys_present -> academic_api_keys_present: bool,
});

// =============================================================================
// Butler Advisor
// =============================================================================

/// Analyzes environment and configuration to produce optimization recommendations
/// across efficiency, quality, cost, security, scalability, and observability.
pub struct ButlerAdvisor<'a> {
    report: &'a EnvironmentReport,
    config: Option<&'a AdvisorConfig>,
}

impl<'a> ButlerAdvisor<'a> {
    /// Create an advisor from an environment report (assumes no features enabled).
    pub fn new(report: &'a EnvironmentReport) -> Self {
        Self {
            report,
            config: None,
        }
    }

    /// Create an advisor with both environment report and current configuration.
    pub fn with_config(report: &'a EnvironmentReport, config: &'a AdvisorConfig) -> Self {
        Self {
            report,
            config: Some(config),
        }
    }

    /// Generate the full advisor report.
    pub fn analyze(&self) -> AdvisorReport {
        let mut recommendations = Vec::new();
        self.check_efficiency(&mut recommendations);
        self.check_quality(&mut recommendations);
        self.check_cost(&mut recommendations);
        self.check_security(&mut recommendations);
        self.check_scalability(&mut recommendations);
        self.check_observability(&mut recommendations);

        // Sort by priority descending (Critical first)
        recommendations.sort_by_key(|e| std::cmp::Reverse(e.priority));

        let summary = Self::compute_summary(&recommendations);
        AdvisorReport {
            recommendations,
            summary,
        }
    }

    fn is_enabled(&self, check: impl Fn(&AdvisorConfig) -> bool) -> bool {
        self.config.map(|c| check(c)).unwrap_or(false)
    }

    fn has_feature(&self, feature: &str) -> bool {
        self.config
            .map(|c| c.active_features.iter().any(|f| f == feature))
            .unwrap_or(false)
    }

    fn has_local_provider(&self) -> bool {
        self.report
            .llm_providers
            .iter()
            .any(|p| matches!(p.provider_type, AiProvider::Ollama | AiProvider::LMStudio))
    }

    fn has_cloud_provider(&self) -> bool {
        self.report.llm_providers.iter().any(|p| {
            matches!(
                p.provider_type,
                AiProvider::OpenAI | AiProvider::Anthropic | AiProvider::Gemini
            )
        })
    }

    // --- Efficiency ---

    fn check_efficiency(&self, recs: &mut Vec<ButlerRecommendation>) {
        // E1: Enable caching
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Efficiency,
            priority: RecommendationPriority::High,
            title: "Enable response caching".into(),
            description: "Response caching avoids redundant API calls for similar queries, \
                reducing latency by 50-90% for repeated requests and saving token costs."
                .into(),
            action: "Set `cache.enabled = true` in your config, or create a \
                `ResponseCache::new(CacheConfig::default())`."
                .into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.caching_enabled),
        });

        // E2: Semantic cache dedup (only if caching is on)
        if self.is_enabled(|c| c.caching_enabled) {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Efficiency,
                priority: RecommendationPriority::Medium,
                title: "Enable semantic cache deduplication".into(),
                description: "Semantic caching recognises paraphrased queries that map to the \
                    same intent, further reducing redundant API calls beyond exact-match caching."
                    .into(),
                action: "Enable the embeddings-backed semantic cache layer in your \
                    `CacheConfig`."
                    .into(),
                feature_flag: Some("embeddings".into()),
                already_enabled: false,
            });
        }

        // E3: Bandit routing (2+ providers)
        if self.report.llm_providers.len() >= 2 {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Efficiency,
                priority: RecommendationPriority::High,
                title: "Enable bandit-based model routing".into(),
                description: format!(
                    "You have {} LLM providers available. Thompson Sampling bandit routing \
                     automatically learns which model performs best for each task type, \
                     optimising both latency and quality over time.",
                    self.report.llm_providers.len()
                ),
                action: "Create a `RoutingPipeline::for_models(&[...])` with your provider \
                    names and feed it `ArmFeedback` after each request."
                    .into(),
                feature_flag: None,
                already_enabled: self.is_enabled(|c| c.advanced_routing_enabled),
            });
        }

        // E4: Batch API requests
        if self.has_cloud_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Efficiency,
                priority: RecommendationPriority::Low,
                title: "Use batch API for bulk operations".into(),
                description: "Cloud providers (OpenAI, Anthropic) offer batch APIs that process \
                    multiple requests at reduced cost and better throughput."
                    .into(),
                action: "For bulk workloads, collect requests and submit them via the \
                    provider's batch endpoint."
                    .into(),
                feature_flag: None,
                already_enabled: false,
            });
        }

        // E5: Constrained decoding (local provider)
        if self.has_local_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Efficiency,
                priority: RecommendationPriority::Medium,
                title: "Use constrained decoding for structured output".into(),
                description: "Local models support grammar-guided generation (GBNF, JSON Schema). \
                    This guarantees valid output format, eliminating retry overhead."
                    .into(),
                action: "Enable `constrained-decoding` feature and use \
                    `generate_with_grammar()`."
                    .into(),
                feature_flag: Some("constrained-decoding".into()),
                already_enabled: self.is_enabled(|c| c.constrained_decoding_enabled),
            });
        }

        // E6: GPU acceleration
        if self.report.runtime.has_gpu && self.has_local_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Efficiency,
                priority: RecommendationPriority::Medium,
                title: "Leverage detected GPU for local inference".into(),
                description: "A GPU was detected. Ensure your local LLM provider is configured \
                    to use GPU acceleration for 5-20x faster inference."
                    .into(),
                action: "For Ollama: set `OLLAMA_NUM_GPU=-1` (all layers on GPU). \
                    For LM Studio: enable GPU offloading in model settings."
                    .into(),
                feature_flag: None,
                already_enabled: false,
            });
        }
    }

    // --- Quality ---

    fn check_quality(&self, recs: &mut Vec<ButlerRecommendation>) {
        // Q1: Guardrails
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::High,
            title: "Enable guardrail pipeline".into(),
            description: "The guardrail pipeline validates inputs and outputs through multiple \
                safety layers (toxicity, bias, PII, custom rules), ensuring response quality."
                .into(),
            action: "Create a `GuardrailPipeline` with your desired guards and wire it \
                into your request flow."
                .into(),
            feature_flag: Some("security".into()),
            already_enabled: self.is_enabled(|c| c.guardrails_enabled),
        });

        // Q2: RAG
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::High,
            title: "Enable RAG for factual accuracy".into(),
            description: "Retrieval-Augmented Generation grounds responses in your documents, \
                dramatically reducing hallucination for factual queries."
                .into(),
            action: "Enable the `rag` feature and configure a vector database backend \
                (SQLite, Qdrant, etc.) with your documents."
                .into(),
            feature_flag: Some("rag".into()),
            already_enabled: self.is_enabled(|c| c.rag_enabled),
        });

        // Q3: Route complex to cloud (local + cloud)
        if self.has_local_provider() && self.has_cloud_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Quality,
                priority: RecommendationPriority::Medium,
                title: "Route complex tasks to cloud models".into(),
                description: "You have both local and cloud providers. Route complex tasks \
                    (multi-step reasoning, code generation) to cloud models for higher \
                    quality, while using local models for simple tasks."
                    .into(),
                action: "Use `RoutingPipeline::with_tiered_models()` to assign models to \
                    Premium/Standard/Economy tiers."
                    .into(),
                feature_flag: None,
                already_enabled: self.is_enabled(|c| c.advanced_routing_enabled),
            });
        }

        // Q4: Eval suite
        if !self.report.llm_providers.is_empty() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Quality,
                priority: RecommendationPriority::Medium,
                title: "Run eval-suite to measure model quality".into(),
                description: "The eval-suite benchmarks models on standardised tasks (HumanEval, \
                    MMLU, GSM8K), giving you data-driven model selection instead of guessing."
                    .into(),
                action: "Enable `eval-suite` feature and run `BenchmarkRunner` with your \
                    available models."
                    .into(),
                feature_flag: Some("eval-suite".into()),
                already_enabled: self.is_enabled(|c| c.eval_suite_used),
            });
        }

        // Q5: HITL
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::Low,
            title: "Add human-in-the-loop approval for critical actions".into(),
            description: "HITL approval gates let humans review and approve agent actions \
                before execution, preventing costly mistakes in high-stakes scenarios."
                .into(),
            action: "Enable `hitl` feature and add `ApprovalGate` to critical tool calls.".into(),
            feature_flag: Some("hitl".into()),
            already_enabled: self.is_enabled(|c| c.hitl_enabled),
        });

        // Q6: Prompt signatures
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::Low,
            title: "Use DSPy-style prompt optimisation".into(),
            description: "Prompt signatures with GEPA/MIPROv2 optimisers automatically tune \
                prompts for your specific use case, often improving accuracy 10-30%."
                .into(),
            action: "Enable `prompt-signatures` feature and define `PromptSignature` for \
                your main workflows."
                .into(),
            feature_flag: Some("prompt-signatures".into()),
            already_enabled: self.has_feature("prompt-signatures"),
        });

        // Q7: Anti-hallucination pipeline
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::High,
            title: "Enable anti-hallucination pipeline".into(),
            description: "The anti-hallucination pipeline validates LLM output through \
                calibrated abstention, faithfulness scoring, and attribution checks, \
                dramatically reducing ungrounded claims."
                .into(),
            action: "Set anti_hallucination.enabled = true in config".into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.anti_hallucination_enabled),
        });

        // Q8: Faithfulness scoring
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::Medium,
            title: "Enable faithfulness scoring".into(),
            description: "Faithfulness scoring decomposes responses into atomic claims and \
                verifies each against source context using NLI, catching contradictions \
                and unsupported statements."
                .into(),
            action: "Set anti_hallucination.faithfulness_scoring = true".into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.anti_hallucination_enabled),
        });

        // Q9: Quality gates
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::Medium,
            title: "Configure quality gates".into(),
            description: "Quality gates enforce minimum thresholds on faithfulness, \
                confidence, and grounding ratio, blocking low-quality responses \
                before they reach users."
                .into(),
            action: "Add quality gate thresholds to config".into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.quality_gates_configured),
        });

        // Q10: Chain-of-Verification
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Quality,
            priority: RecommendationPriority::Low,
            title: "Enable Chain-of-Verification for critical queries".into(),
            description: "CoVe generates verification questions for each claim, checks them \
                against sources, and corrects inaccuracies. Best for high-stakes domains."
                .into(),
            action: "Set anti_hallucination.chain_of_verification = true".into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.anti_hallucination_enabled),
        });

        // Q11: Academic search (research feature)
        if self.has_feature("research") {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Quality,
                priority: RecommendationPriority::Medium,
                title: "Configure academic search providers".into(),
                description: "Academic search integrates arXiv, Semantic Scholar, and PubMed \
                    for research-grade fact verification and literature review."
                    .into(),
                action: "Set SEMANTIC_SCHOLAR_API_KEY and NCBI_API_KEY env vars".into(),
                feature_flag: Some("research".into()),
                already_enabled: self.is_enabled(|c| c.academic_api_keys_present),
            });

            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Quality,
                priority: RecommendationPriority::Low,
                title: "Enable research mode for academic use".into(),
                description: "Research mode enables mandatory attribution, auto-temperature \
                    adjustment, and reranking for academic writing workflows."
                    .into(),
                action: "Call RagFeatures::enable_research_mode()".into(),
                feature_flag: Some("research".into()),
                already_enabled: self.is_enabled(|c| c.research_mode_enabled),
            });
        }
    }

    // --- Cost ---

    fn check_cost(&self, recs: &mut Vec<ButlerRecommendation>) {
        // C1: Local models for simple tasks
        if self.has_local_provider() && self.has_cloud_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Cost,
                priority: RecommendationPriority::High,
                title: "Route simple tasks to local models".into(),
                description: "You have both local and cloud providers. Routing simple tasks \
                    (summarisation, formatting, classification) to local models saves \
                    significant API costs with minimal quality loss."
                    .into(),
                action: "Use `RoutingPreferences` or `RoutingPipeline::with_tiered_models()` \
                    to direct simple tasks to Ollama/LM Studio."
                    .into(),
                feature_flag: None,
                already_enabled: self.is_enabled(|c| c.advanced_routing_enabled),
            });
        }

        // C2: Budget limits
        if self.has_cloud_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Cost,
                priority: RecommendationPriority::High,
                title: "Configure token/cost budget limits".into(),
                description: "Cloud API calls can be expensive. Token budget limits prevent \
                    runaway costs from loops or verbose prompts."
                    .into(),
                action: "Set `daily_limit` or `monthly_limit` in a `cost::BudgetManager`.".into(),
                feature_flag: None,
                already_enabled: self.is_enabled(|c| c.budget_limits_set),
            });
        }

        // C3: Cost tracking
        if self.has_cloud_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Cost,
                priority: RecommendationPriority::Medium,
                title: "Enable per-request cost tracking".into(),
                description: "Per-request cost tracking lets you identify expensive queries \
                    and optimise them. Combined with OTel, it enables cost attribution."
                    .into(),
                action: "Enable `CostTracker` and wire it into your request pipeline.".into(),
                feature_flag: None,
                already_enabled: self.is_enabled(|c| c.otel_enabled),
            });
        }

        // C4: Benchmark cost-effectiveness
        if self.has_cloud_provider() {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Cost,
                priority: RecommendationPriority::Medium,
                title: "Benchmark cost-effectiveness with eval-suite".into(),
                description: "The eval-suite ComparisonMatrix calculates cost-effectiveness \
                    scores per model. Find the cheapest model that meets your quality bar."
                    .into(),
                action: "Run `ModelComparator` with your models to get cost-effectiveness \
                    rankings, then use `BanditBootstrapper` to warm-start routing."
                    .into(),
                feature_flag: Some("eval-suite".into()),
                already_enabled: self.is_enabled(|c| c.eval_suite_used),
            });
        }

        // C5: Cache TTL
        if self.is_enabled(|c| c.caching_enabled) {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Cost,
                priority: RecommendationPriority::Low,
                title: "Extend cache TTL for repetitive workloads".into(),
                description: "If your workload has many similar queries, extending cache TTL \
                    maximises hit rate and reduces API calls."
                    .into(),
                action: "Increase `CacheConfig.ttl_seconds` for workloads with stable answers."
                    .into(),
                feature_flag: None,
                already_enabled: false,
            });
        }

        // C6: Anti-hallucination LLM call budget
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Cost,
            priority: RecommendationPriority::High,
            title: "Set anti-hallucination LLM call budget".into(),
            description: "With faithfulness scoring, CoVe, and fact-checking enabled, a single \
                query can trigger 15+ extra LLM calls. Set max_verification_calls to limit cost."
                .into(),
            action: "Set max_antihallucination_calls to limit verification cost (default: 5)"
                .into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.anti_hallucination_enabled),
        });
    }

    // --- Security ---

    fn check_security(&self, recs: &mut Vec<ButlerRecommendation>) {
        // S1: PII detection (Critical)
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Security,
            priority: RecommendationPriority::Critical,
            title: "Enable PII detection".into(),
            description: "PII detection identifies and redacts personal information (emails, \
                phones, SSNs, credit cards) before sending data to LLM providers. Essential \
                for compliance (GDPR, HIPAA)."
                .into(),
            action: "Enable `security` feature and add `PiiGuard` to your \
                `GuardrailPipeline`."
                .into(),
            feature_flag: Some("security".into()),
            already_enabled: self.is_enabled(|c| c.pii_detection_enabled),
        });

        // S2: RBAC
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Security,
            priority: RecommendationPriority::High,
            title: "Configure role-based access control".into(),
            description: "RBAC restricts which users can access which tools, models, and \
                capabilities. Prevents unauthorised use in multi-user deployments."
                .into(),
            action: "Configure `AccessControl` with roles and permissions for your users.".into(),
            feature_flag: Some("security".into()),
            already_enabled: self.is_enabled(|c| c.access_control_enabled),
        });

        // S3: Content encryption (if RAG active)
        if self.is_enabled(|c| c.rag_enabled) {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Security,
                priority: RecommendationPriority::High,
                title: "Enable AES-256-GCM content encryption".into(),
                description: "RAG stores document chunks that may contain sensitive data. \
                    AES-256-GCM encryption protects data at rest."
                    .into(),
                action: "Enable content encryption in your RAG configuration.".into(),
                feature_flag: Some("rag".into()),
                already_enabled: self.is_enabled(|c| c.content_encryption_enabled),
            });
        }

        // S4: Audit logging
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Security,
            priority: RecommendationPriority::Medium,
            title: "Enable security audit logging".into(),
            description: "Audit logs record all security-relevant events (access attempts, \
                guardrail triggers, tool invocations) for compliance and forensics."
                .into(),
            action: "Enable `ServerAuditLog` in your server configuration.".into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.audit_logging_enabled),
        });

        // S5: Rate limiting
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Security,
            priority: RecommendationPriority::Medium,
            title: "Enable request rate limiting".into(),
            description: "Rate limiting prevents abuse and protects against denial-of-service. \
                Essential for any internet-facing deployment."
                .into(),
            action: "Configure `ServerRateLimiter` with appropriate request-per-second limits."
                .into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.rate_limiting_enabled),
        });

        // S6: Input sanitisation
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Security,
            priority: RecommendationPriority::High,
            title: "Enable input sanitisation guards".into(),
            description: "Input sanitisation strips control characters, enforces length limits, \
                and detects prompt injection attempts before they reach the model."
                .into(),
            action: "Add `AttackGuard` and `ContentLengthGuard` to your \
                `GuardrailPipeline`."
                .into(),
            feature_flag: Some("security".into()),
            already_enabled: self.is_enabled(|c| c.guardrails_enabled),
        });
    }

    // --- Scalability ---

    fn check_scalability(&self, recs: &mut Vec<ButlerRecommendation>) {
        // SC1: Distributed computing
        if self.report.runtime.cpus >= 8 {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Scalability,
                priority: RecommendationPriority::Medium,
                title: "Enable distributed computing".into(),
                description: format!(
                    "You have {} CPUs. Distributed computing with CRDTs and DHT enables \
                     horizontal scaling across multiple nodes for heavy workloads.",
                    self.report.runtime.cpus
                ),
                action: "Enable `distributed` feature and configure peer discovery.".into(),
                feature_flag: Some("distributed".into()),
                already_enabled: self.is_enabled(|c| c.distributed_enabled),
            });
        }

        // SC2: Memory persistence
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Scalability,
            priority: RecommendationPriority::High,
            title: "Enable memory persistence".into(),
            description: "Memory persistence saves conversation history, learned facts, and \
                routing state across restarts. Essential for production deployments."
                .into(),
            action: "Call `AutoPersistenceConfig::keep_saving` with a storage path and your \
                memory store: it saves every so often and at the end."
                .into(),
            feature_flag: Some("advanced-memory".into()),
            already_enabled: self.is_enabled(|c| c.memory_persistence_enabled),
        });

        // SC3: QUIC networking (Docker + many CPUs)
        if self.report.runtime.has_docker && self.report.runtime.cpus >= 4 {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Scalability,
                priority: RecommendationPriority::Low,
                title: "Set up QUIC-based distributed networking".into(),
                description: "Docker is available and you have enough CPUs. QUIC/TLS 1.3 \
                    networking enables fast, secure inter-node communication for \
                    distributed agent deployments."
                    .into(),
                action: "Enable `distributed-network` feature and configure `NetworkNode`.".into(),
                feature_flag: Some("distributed-network".into()),
                already_enabled: self.is_enabled(|c| c.distributed_enabled),
            });
        }

        // SC4: Container sandboxing
        if self.report.runtime.has_docker {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Scalability,
                priority: RecommendationPriority::Low,
                title: "Enable container-based execution sandboxing".into(),
                description: "Docker was detected. Container sandboxing isolates agent code \
                    execution in secure containers, preventing damage to the host system."
                    .into(),
                action: "Enable `containers` feature and configure `ContainerSandbox`.".into(),
                feature_flag: Some("containers".into()),
                already_enabled: self.has_feature("containers"),
            });
        }

        // SC5: vLLM for multi-agent / autonomous workloads on GPU
        let multi_agent_active = self.has_feature("multi-agent")
            || self.has_feature("autonomous")
            || self.has_feature("agents");
        let has_vllm = self
            .report
            .llm_providers
            .iter()
            .any(|p| matches!(p.provider_type, AiProvider::VLLM));
        if self.report.runtime.has_gpu && multi_agent_active && !has_vllm {
            recs.push(ButlerRecommendation {
                category: OptimizationCategory::Scalability,
                priority: RecommendationPriority::High,
                title: "Switch to vLLM for multi-agent / autonomous workloads".into(),
                description: "GPU detected and multi-agent / autonomous features are active, \
                    but vLLM is not running. vLLM's continuous batching + PagedAttention \
                    typically give 2-10x higher aggregate throughput than Ollama or \
                    llama.cpp once you have multiple concurrent requests — the exact \
                    pattern multi-agent orchestration and autonomous scheduling produce."
                    .into(),
                action: "Install vLLM (`ai_setup install vllm` or `docker run \
                    vllm/vllm-openai:latest`) and point the assistant at it \
                    (provider: VLLM, url: http://127.0.0.1:8000)."
                    .into(),
                feature_flag: None,
                already_enabled: false,
            });
        }
    }

    // --- Observability ---

    fn check_observability(&self, recs: &mut Vec<ButlerRecommendation>) {
        // O1: OTel tracing
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Observability,
            priority: RecommendationPriority::High,
            title: "Enable OpenTelemetry tracing".into(),
            description: "OTel tracing provides distributed request tracing, GenAI semantic \
                conventions, and cost attribution. Essential for debugging and monitoring."
                .into(),
            action: "Configure `OpenTelemetryIntegration` with your OTel collector endpoint."
                .into(),
            feature_flag: None,
            already_enabled: self.is_enabled(|c| c.otel_enabled),
        });

        // O2: Metrics logging
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Observability,
            priority: RecommendationPriority::Medium,
            title: "Enable Prometheus metrics exposition".into(),
            description: "Prometheus metrics expose request counts, latencies, error rates, \
                and cache hit ratios for operational dashboards and alerting."
                .into(),
            action: "Enable the `/metrics` endpoint on your HTTP server configuration.".into(),
            feature_flag: None,
            already_enabled: false,
        });

        // O3: DevTools
        recs.push(ButlerRecommendation {
            category: OptimizationCategory::Observability,
            priority: RecommendationPriority::Low,
            title: "Enable agent debugging devtools".into(),
            description: "DevTools provide a debugger, profiler, and replay system for agent \
                executions, making it easy to diagnose issues and optimise performance."
                .into(),
            action: "Enable `devtools` feature and use `AgentDebugger` during development.".into(),
            feature_flag: Some("devtools".into()),
            already_enabled: self.has_feature("devtools"),
        });
    }

    fn compute_summary(recs: &[ButlerRecommendation]) -> AdvisorSummary {
        let total = recs.len();
        let already_enabled = recs.iter().filter(|r| r.already_enabled).count();
        let mut by_category: HashMap<OptimizationCategory, usize> = HashMap::new();
        let mut by_priority: HashMap<RecommendationPriority, usize> = HashMap::new();
        let mut top_priority: Option<RecommendationPriority> = None;

        for rec in recs {
            *by_category.entry(rec.category).or_insert(0) += 1;
            *by_priority.entry(rec.priority).or_insert(0) += 1;
            if !rec.already_enabled {
                match top_priority {
                    None => top_priority = Some(rec.priority),
                    Some(current) if rec.priority > current => top_priority = Some(rec.priority),
                    _ => {}
                }
            }
        }

        AdvisorSummary {
            total,
            already_enabled,
            by_category,
            by_priority,
            top_priority,
        }
    }
}

// Add advise methods to Butler
impl Butler {
    /// Generate optimization recommendations based on an environment report.
    ///
    /// Assumes no features are currently enabled (use `advise_with_config` for
    /// more precise recommendations).
    pub fn advise(&self, report: &EnvironmentReport) -> AdvisorReport {
        ButlerAdvisor::new(report).analyze()
    }

    /// Generate optimization recommendations with knowledge of current configuration.
    ///
    /// Produces more precise recommendations by marking features that are
    /// already enabled as `already_enabled = true`.
    pub fn advise_with_config(
        &self,
        report: &EnvironmentReport,
        config: &AdvisorConfig,
    ) -> AdvisorReport {
        ButlerAdvisor::with_config(report, config).analyze()
    }
}

// =============================================================================
// Helpers
// =============================================================================

fn parse_project_type(s: &str) -> ProjectType {
    match s {
        "rust" => ProjectType::Rust,
        "node" => ProjectType::Node,
        "python" => ProjectType::Python,
        "go" => ProjectType::Go,
        "java" => ProjectType::Java,
        "dotnet" => ProjectType::DotNet,
        "ruby" => ProjectType::Ruby,
        _ => ProjectType::Unknown,
    }
}

fn suggest_profile_and_mode(project_type: &Option<ProjectType>) -> (String, OperationMode) {
    match project_type {
        Some(pt) => match pt {
            ProjectType::Unknown => ("research-agent".to_string(), OperationMode::Assistant),
            _ => ("coding-assistant".to_string(), OperationMode::Programming),
        },
        None => ("research-agent".to_string(), OperationMode::Assistant),
    }
}

/// Check if any file in a directory has the given extension (non-recursive, shallow).
fn has_file_with_extension(dir: &Path, ext: &str) -> bool {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file() {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if name.ends_with(ext) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Get the user's home directory (cross-platform).
fn dirs_home() -> Option<std::path::PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var("USERPROFILE")
            .ok()
            .map(std::path::PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::env::var("HOME").ok().map(std::path::PathBuf::from)
    }
}

// =============================================================================
// Feature Flag Analyzer (Phase 15)
// =============================================================================

/// Deployment scenario for compilation profile recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DeploymentScenario {
    /// Core only — smallest binary, chat only
    MinimalChat,
    /// Core + RAG + embeddings
    ChatWithRag,
    /// Full + server-axum — single binary server
    StandaloneServer,
    /// Full + server-axum + server-cluster — horizontal scaling
    ClusterNode,
    /// Full + autonomous + butler + browser + devtools
    DeveloperWorkstation,
    /// Full + research — academic workstation
    ResearchWorkstation,
    /// Everything enabled
    EnterpriseAll,
}

/// Recommended compilation profile for a deployment scenario.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilationProfile {
    pub scenario: DeploymentScenario,
    pub features: Vec<String>,
    pub estimated_binary_size: String,
    pub estimated_ram: String,
    pub cargo_command: String,
}

/// Analysis of active feature flags vs. detected environment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureFlagAnalysis {
    pub active_flags: Vec<String>,
    pub unnecessary_flags: Vec<UnnecessaryFlag>,
    pub missing_flags: Vec<MissingFlag>,
    pub recommended_profile: CompilationProfile,
}

/// A feature flag that's enabled but may not be needed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnnecessaryFlag {
    pub flag: String,
    pub reason: String,
}

/// A feature flag that's not enabled but should be.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissingFlag {
    pub flag: String,
    pub reason: String,
    pub priority: RecommendationPriority,
}

impl Butler {
    /// Analyze active feature flags against the detected environment.
    ///
    /// Identifies unnecessary flags (enabled but not needed) and missing flags
    /// (not enabled but environment suggests they should be).
    pub fn analyze_features(
        &self,
        report: &EnvironmentReport,
        active_flags: &[String],
    ) -> FeatureFlagAnalysis {
        let mut unnecessary = Vec::new();
        let mut missing = Vec::new();

        let has_flag = |f: &str| active_flags.iter().any(|a| a == f);

        // Check for unnecessary flags based on RuntimeInfo
        if has_flag("containers") && !report.runtime.has_docker {
            unnecessary.push(UnnecessaryFlag {
                flag: "containers".to_string(),
                reason: "No Docker detected on this system".to_string(),
            });
        }

        if has_flag("audio") {
            // Check if any audio capabilities were detected
            let has_audio = report.capabilities.iter().any(|c| {
                c.contains("whisper")
                    || c.contains("piper")
                    || c.contains("coqui")
                    || c.contains("speech")
            });
            if !has_audio {
                unnecessary.push(UnnecessaryFlag {
                    flag: "audio".to_string(),
                    reason: "No Whisper/Piper/Coqui speech tools detected".to_string(),
                });
            }
        }

        if has_flag("browser") && !report.runtime.has_browser {
            unnecessary.push(UnnecessaryFlag {
                flag: "browser".to_string(),
                reason: "No Chrome/Chromium detected for CDP automation".to_string(),
            });
        }

        // Check for missing flags
        let ollama_detected = report
            .llm_providers
            .iter()
            .any(|p| p.provider_type == AiProvider::Ollama);
        if ollama_detected && !has_flag("async-runtime") {
            missing.push(MissingFlag {
                flag: "async-runtime".to_string(),
                reason: "Ollama detected — async-runtime enables HTTP provider support".to_string(),
                priority: RecommendationPriority::High,
            });
        }

        if report.runtime.has_gpu && !has_flag("full") {
            missing.push(MissingFlag {
                flag: "full".to_string(),
                reason: "GPU detected — full feature set can leverage GPU acceleration".to_string(),
                priority: RecommendationPriority::Medium,
            });
        }

        if report.runtime.has_docker && !has_flag("containers") {
            missing.push(MissingFlag {
                flag: "containers".to_string(),
                reason: "Docker detected — enable containers for sandboxed execution".to_string(),
                priority: RecommendationPriority::Low,
            });
        }

        // Recommend a profile based on active flags
        let recommended = self.recommend_compilation_from_flags(active_flags);

        FeatureFlagAnalysis {
            active_flags: active_flags.to_vec(),
            unnecessary_flags: unnecessary,
            missing_flags: missing,
            recommended_profile: recommended,
        }
    }

    /// Recommend the optimal compilation profile for a deployment scenario.
    pub fn recommend_compilation(&self, scenario: DeploymentScenario) -> CompilationProfile {
        match scenario {
            DeploymentScenario::MinimalChat => CompilationProfile {
                scenario,
                features: vec!["core".to_string()],
                estimated_binary_size: "~5 MB".to_string(),
                estimated_ram: "~10 MB".to_string(),
                cargo_command: "cargo build --release".to_string(),
            },
            DeploymentScenario::ChatWithRag => CompilationProfile {
                scenario,
                features: vec!["core".to_string(), "rag".to_string(), "embeddings".to_string()],
                estimated_binary_size: "~8 MB".to_string(),
                estimated_ram: "~30 MB".to_string(),
                cargo_command: "cargo build --release --features rag".to_string(),
            },
            DeploymentScenario::StandaloneServer => CompilationProfile {
                scenario,
                features: vec!["full".to_string(), "server-axum".to_string()],
                estimated_binary_size: "~15 MB".to_string(),
                estimated_ram: "~50 MB".to_string(),
                cargo_command: "cargo build --release --features \"full,server-axum\"".to_string(),
            },
            DeploymentScenario::ClusterNode => CompilationProfile {
                scenario,
                features: vec![
                    "full".to_string(),
                    "server-axum".to_string(),
                    "server-cluster".to_string(),
                ],
                estimated_binary_size: "~20 MB".to_string(),
                estimated_ram: "~80 MB".to_string(),
                cargo_command: "cargo build --release --features \"full,server-cluster\"".to_string(),
            },
            DeploymentScenario::DeveloperWorkstation => CompilationProfile {
                scenario,
                features: vec![
                    "full".to_string(),
                    "autonomous".to_string(),
                    "butler".to_string(),
                    "browser".to_string(),
                    "devtools".to_string(),
                    "server-axum".to_string(),
                ],
                estimated_binary_size: "~25 MB".to_string(),
                estimated_ram: "~100 MB".to_string(),
                cargo_command: "cargo build --release --features \"full,autonomous,butler,browser,devtools,server-axum\"".to_string(),
            },
            DeploymentScenario::ResearchWorkstation => CompilationProfile {
                scenario,
                features: vec![
                    "full".to_string(),
                    "research".to_string(),
                    "autonomous".to_string(),
                    "butler".to_string(),
                    "server-axum".to_string(),
                ],
                estimated_binary_size: "~28 MB".to_string(),
                estimated_ram: "~120 MB".to_string(),
                cargo_command: "cargo build --release --features \"full,research,autonomous,butler,server-axum\"".to_string(),
            },
            DeploymentScenario::EnterpriseAll => CompilationProfile {
                scenario,
                features: vec![
                    "full".to_string(),
                    "autonomous".to_string(),
                    "scheduler".to_string(),
                    "butler".to_string(),
                    "browser".to_string(),
                    "distributed-agents".to_string(),
                    "containers".to_string(),
                    "audio".to_string(),
                    "server-axum".to_string(),
                    "server-cluster".to_string(),
                    "server-openapi".to_string(),
                    "redis-backend".to_string(),
                ],
                estimated_binary_size: "~35 MB".to_string(),
                estimated_ram: "~150 MB".to_string(),
                cargo_command: "cargo build --release --features \"full,autonomous,scheduler,butler,browser,distributed-agents,containers,audio,server-axum,server-cluster,server-openapi,redis-backend\"".to_string(),
            },
        }
    }

    /// Infer the best matching deployment scenario from active feature flags.
    fn recommend_compilation_from_flags(&self, active_flags: &[String]) -> CompilationProfile {
        let has = |f: &str| active_flags.iter().any(|a| a == f);

        let scenario = if has("server-cluster") {
            DeploymentScenario::ClusterNode
        } else if has("autonomous") && has("browser") && has("devtools") {
            DeploymentScenario::DeveloperWorkstation
        } else if has("research") && has("full") {
            DeploymentScenario::ResearchWorkstation
        } else if has("server-axum") {
            DeploymentScenario::StandaloneServer
        } else if has("rag") || has("embeddings") {
            DeploymentScenario::ChatWithRag
        } else if active_flags.len() > 10 {
            DeploymentScenario::EnterpriseAll
        } else {
            DeploymentScenario::MinimalChat
        };

        self.recommend_compilation(scenario)
    }
}

// =============================================================================
// Runtime recommendation (V103 — vLLM / llama.cpp / Ollama / LM Studio)
// =============================================================================

/// High-level workload hint used to bias [`Butler::recommend_runtime`].
///
/// Each runtime (Ollama, llama.cpp, LM Studio, vLLM) has different sweet
/// spots: Ollama is easiest for single-user interactive chat; vLLM wins on
/// GPU-bound multi-agent or batch workloads because of continuous batching
/// and PagedAttention; llama.cpp is unbeatable on CPU and exotic quants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum WorkloadHint {
    /// Let the butler decide from the environment alone (default).
    Auto,
    /// Single-user interactive chat — latency matters more than throughput.
    InteractiveChat,
    /// IDE-integrated coding assistant, 1–3 concurrent requests.
    CodeAssist,
    /// Multi-agent orchestration with N concurrent agents hitting the same
    /// model.
    MultiAgent { concurrent_agents: usize },
    /// Long-running autonomous coding agent (e.g. Aider/Cline-style loops).
    AgenticCoding,
    /// Research pipeline: many sequential queries per document, often with
    /// long context.
    ResearchPipeline,
    /// Eval / benchmark batch over many prompts.
    EvalBatch { prompt_count: usize },
    /// Autonomous scheduler running cron-style jobs.
    AutonomousScheduler,
}

impl Default for WorkloadHint {
    fn default() -> Self {
        Self::Auto
    }
}

/// Kind of local inference runtime the Butler can recommend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum RuntimeKind {
    Ollama,
    LmStudio,
    LlamaCpp,
    VLlm,
}

impl fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ollama => write!(f, "Ollama"),
            Self::LmStudio => write!(f, "LM Studio"),
            Self::LlamaCpp => write!(f, "llama.cpp"),
            Self::VLlm => write!(f, "vLLM"),
        }
    }
}

/// Output of [`Butler::recommend_runtime`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeRecommendation {
    /// Preferred runtime for the given workload + environment.
    pub preferred: RuntimeKind,
    /// Fallback runtime if the preferred one isn't installed (`None` when
    /// the preferred is already the most universal option).
    pub fallback: Option<RuntimeKind>,
    /// One-paragraph justification surfaced to the user.
    pub reason: String,
    /// Coarse speedup estimate vs. the fallback (e.g. "2-4x"). Empty when
    /// no meaningful comparison applies.
    pub estimated_speedup: String,
    /// Caveats the user should know (missing GPU, Windows-only WSL, gated
    /// repos, etc.).
    pub caveats: Vec<String>,
    /// Short install hint — points at `ai_setup install <target>` or the
    /// native installer.
    pub install_hint: Option<String>,
    /// Suggested `--tensor-parallel-size` value when the preferred runtime is
    /// vLLM and multiple GPUs were detected. `None` means "do not shard"
    /// (single-GPU or non-vLLM target).
    pub suggested_tensor_parallel_size: Option<u8>,
}

impl Butler {
    /// Recommend a local inference runtime for the given workload.
    ///
    /// Scoring is rule-based and deterministic — never hits the network.
    /// Takes the [`EnvironmentReport`] from [`Butler::scan`] and a
    /// [`WorkloadHint`]. Returns a [`RuntimeRecommendation`] with a
    /// primary choice, a fallback, and a human-readable justification.
    ///
    /// Rules of thumb (V103):
    /// - **vLLM** when: GPU present AND (multi-agent OR eval batch OR
    ///   autonomous scheduler OR research pipeline OR agentic coding).
    ///   Continuous batching + PagedAttention scale well past 4 parallel
    ///   requests.
    /// - **Ollama** when: single-user interactive chat, or GPU not
    ///   detected and user wants the path of least resistance.
    /// - **llama.cpp** when: CPU-only or exotic quant (Q1_0, ternary,
    ///   Bonsai).
    /// - **LM Studio** when: user already has it running and no strong
    ///   reason to switch.
    pub fn recommend_runtime(
        &self,
        report: &EnvironmentReport,
        workload: WorkloadHint,
    ) -> RuntimeRecommendation {
        let has_gpu = report.runtime.has_gpu;
        let has_vllm_running = report
            .llm_providers
            .iter()
            .any(|p| matches!(p.provider_type, AiProvider::VLLM));
        let has_ollama_running = report
            .llm_providers
            .iter()
            .any(|p| matches!(p.provider_type, AiProvider::Ollama));
        let has_llamacpp_running = report
            .llm_providers
            .iter()
            .any(|p| matches!(p.provider_type, AiProvider::LlamaCpp));
        let has_lmstudio_running = report
            .llm_providers
            .iter()
            .any(|p| matches!(p.provider_type, AiProvider::LMStudio));

        // Classify workload as GPU-heavy (continuous batching wins) vs
        // interactive (latency wins).
        let gpu_heavy = matches!(
            workload,
            WorkloadHint::MultiAgent { concurrent_agents } if concurrent_agents >= 2
        ) || matches!(
            workload,
            WorkloadHint::EvalBatch { prompt_count } if prompt_count >= 20
        ) || matches!(
            workload,
            WorkloadHint::AgenticCoding
                | WorkloadHint::ResearchPipeline
                | WorkloadHint::AutonomousScheduler
        );

        let interactive = matches!(
            workload,
            WorkloadHint::InteractiveChat | WorkloadHint::CodeAssist
        );

        // Decision tree.
        let mut caveats: Vec<String> = Vec::new();

        if gpu_heavy && has_gpu {
            let mut reason = String::from(
                "GPU-bound parallel workload detected. vLLM's continuous batching + \
                 PagedAttention typically gives 2-10x higher throughput than \
                 Ollama/llama.cpp once you have multiple concurrent requests.",
            );
            if !has_vllm_running {
                reason.push_str(
                    " vLLM does not appear to be running — install with \
                     `pip install vllm` (Linux, CUDA 12.1+) or use the Docker image.",
                );
            }
            let tp = suggest_tensor_parallel_size(report.runtime.gpu_count);
            if let Some(n) = tp {
                reason.push_str(&format!(
                    " {n} GPUs detected — suggest `--tensor-parallel-size {n}` to \
                     shard the model across them.",
                    n = n
                ));
            }
            // Prefix caching: agentic / multi-agent / research / autonomous
            // workloads reuse a large system prompt across turns, so the
            // cache hit rate is usually high.
            let agentic = matches!(
                workload,
                WorkloadHint::AgenticCoding
                    | WorkloadHint::MultiAgent { .. }
                    | WorkloadHint::ResearchPipeline
                    | WorkloadHint::AutonomousScheduler
            );
            if agentic {
                reason.push_str(
                    " Agentic/multi-turn workload — add `--enable-prefix-caching` \
                     so repeated system prompts re-use KV cache (5-30% latency win).",
                );
            }
            if cfg!(target_os = "windows") {
                caveats.push(
                    "vLLM does not support Windows natively — use WSL2 or Docker.".to_string(),
                );
            }
            if cfg!(target_os = "macos") {
                caveats.push(
                    "vLLM support on macOS is experimental (CPU/MPS); llama.cpp \
                     usually wins on Apple Silicon."
                        .to_string(),
                );
            }
            let prefix_flag = if agentic {
                " --enable-prefix-caching"
            } else {
                ""
            };
            let install_hint = match tp {
                Some(n) => format!(
                    "ai_setup install vllm  # then: vllm serve <repo> --tensor-parallel-size {}{}",
                    n, prefix_flag
                ),
                None => format!(
                    "ai_setup install vllm  # then: vllm serve <repo>{}",
                    prefix_flag
                ),
            };
            return RuntimeRecommendation {
                preferred: RuntimeKind::VLlm,
                fallback: Some(if has_ollama_running {
                    RuntimeKind::Ollama
                } else {
                    RuntimeKind::LlamaCpp
                }),
                reason,
                estimated_speedup: "2-10x vs. Ollama for concurrent requests".to_string(),
                caveats,
                install_hint: Some(install_hint),
                suggested_tensor_parallel_size: tp,
            };
        }

        if gpu_heavy && !has_gpu {
            caveats.push(
                "No GPU detected — vLLM would give the biggest win but requires CUDA. \
                 Falling back to llama.cpp (CPU-optimized) for this workload."
                    .to_string(),
            );
            return RuntimeRecommendation {
                preferred: RuntimeKind::LlamaCpp,
                fallback: Some(RuntimeKind::Ollama),
                reason: "No GPU available. llama.cpp has the best CPU throughput \
                 of the local runtimes and supports exotic quantizations (Q4_K_M, \
                 Q1_0 on PrismML fork)."
                    .to_string(),
                estimated_speedup: String::new(),
                caveats,
                install_hint: Some("ai_setup install llamacpp".to_string()),
                suggested_tensor_parallel_size: None,
            };
        }

        if interactive {
            // Prefer whatever is already running. Ollama is the usual default
            // because model management is one command.
            let preferred = if has_ollama_running {
                RuntimeKind::Ollama
            } else if has_lmstudio_running {
                RuntimeKind::LmStudio
            } else if has_llamacpp_running {
                RuntimeKind::LlamaCpp
            } else if has_vllm_running {
                RuntimeKind::VLlm
            } else {
                RuntimeKind::Ollama
            };
            return RuntimeRecommendation {
                preferred,
                fallback: if preferred == RuntimeKind::Ollama {
                    None
                } else {
                    Some(RuntimeKind::Ollama)
                },
                reason: "Interactive single-user workload: pick the runtime with \
                 the lowest friction. Ollama manages models with a single \
                 `ollama pull` command; LM Studio offers a GUI."
                    .to_string(),
                estimated_speedup: String::new(),
                caveats,
                install_hint: if preferred == RuntimeKind::Ollama && !has_ollama_running {
                    Some("ai_setup install ollama".to_string())
                } else {
                    None
                },
                suggested_tensor_parallel_size: None,
            };
        }

        // Auto / unknown: pick whatever is already running, with a mild
        // preference for vLLM when a GPU is available.
        if has_gpu && has_vllm_running {
            let tp = suggest_tensor_parallel_size(report.runtime.gpu_count);
            return RuntimeRecommendation {
                preferred: RuntimeKind::VLlm,
                fallback: Some(RuntimeKind::Ollama),
                reason: "GPU detected and vLLM is already running — keep using it \
                 for best throughput."
                    .to_string(),
                estimated_speedup: String::new(),
                caveats,
                install_hint: None,
                suggested_tensor_parallel_size: tp,
            };
        }
        if has_ollama_running {
            return RuntimeRecommendation {
                preferred: RuntimeKind::Ollama,
                fallback: None,
                reason: "Ollama is already running — using it keeps friction low. \
                 Switch to vLLM if you start running multi-agent or batch workloads \
                 on a GPU."
                    .to_string(),
                estimated_speedup: String::new(),
                caveats,
                install_hint: None,
                suggested_tensor_parallel_size: None,
            };
        }
        if has_llamacpp_running {
            return RuntimeRecommendation {
                preferred: RuntimeKind::LlamaCpp,
                fallback: Some(RuntimeKind::Ollama),
                reason: "llama.cpp is already running. Good CPU performance and \
                 supports exotic quantizations."
                    .to_string(),
                estimated_speedup: String::new(),
                caveats,
                install_hint: None,
                suggested_tensor_parallel_size: None,
            };
        }
        if has_lmstudio_running {
            return RuntimeRecommendation {
                preferred: RuntimeKind::LmStudio,
                fallback: Some(RuntimeKind::Ollama),
                reason: "LM Studio is already running — keep using it for the GUI \
                 convenience."
                    .to_string(),
                estimated_speedup: String::new(),
                caveats,
                install_hint: None,
                suggested_tensor_parallel_size: None,
            };
        }

        // Nothing running — default to Ollama.
        RuntimeRecommendation {
            preferred: RuntimeKind::Ollama,
            fallback: Some(RuntimeKind::LlamaCpp),
            reason: "No local runtime detected. Ollama is the recommended starting \
             point: one-command install and model management."
                .to_string(),
            estimated_speedup: String::new(),
            caveats,
            install_hint: Some("ai_setup install ollama".to_string()),
            suggested_tensor_parallel_size: None,
        }
    }

    /// Return a model-specific runtime hint when the model needs a non-stock
    /// runtime (custom fork, exotic kernel, etc.). Returns `None` for models
    /// that run on mainline runtimes without special handling.
    ///
    /// Pattern matching is case-insensitive substring on the bare model name
    /// (e.g. `"prism-ml/Bonsai-8B-gguf"` or `"bonsai-8b"` both match `bonsai`).
    pub fn model_runtime_hint(&self, model_name: &str) -> Option<ModelRuntimeHint> {
        let lower = model_name.to_lowercase();
        if lower.contains("bonsai") {
            let family = if lower.contains("ternary") {
                "Ternary Bonsai (1.58-bit)"
            } else {
                "Bonsai (Q1_0, 1.125 bpw)"
            };
            return Some(ModelRuntimeHint {
                model_family: family.to_string(),
                required_runtime: RuntimeKind::LlamaCpp,
                requires_fork: true,
                fork_repo: Some("https://github.com/PrismML-Eng/llama.cpp".to_string()),
                reason: format!(
                    "{family} weights ship with a custom Q1_0 / 1.58-bit kernel \
                     that mainline llama.cpp does not implement. Build the \
                     PrismML fork (CUDA + Metal + CPU) before serving these \
                     GGUFs."
                ),
                install_hint: Some(
                    "git clone https://github.com/PrismML-Eng/llama.cpp && \
                     cd llama.cpp && cmake -B build -DGGML_CUDA=ON && \
                     cmake --build build -j"
                        .to_string(),
                ),
                alt_runtime: Some("MLX (Apple Silicon) via PrismML/mlx fork".to_string()),
            });
        }
        None
    }
}

/// Runtime advisory tied to a specific model (returned by
/// [`Butler::model_runtime_hint`]). Surfaces fork / kernel requirements that
/// the generic [`Butler::recommend_runtime`] flow cannot infer from
/// environment alone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRuntimeHint {
    /// Human-readable family name (e.g. "Bonsai (Q1_0, 1.125 bpw)").
    pub model_family: String,
    /// Runtime that must be used (typically `LlamaCpp` when a fork is needed).
    pub required_runtime: RuntimeKind,
    /// Whether the official runtime release is insufficient.
    pub requires_fork: bool,
    /// Repo URL of the required fork, if any.
    pub fork_repo: Option<String>,
    /// One-paragraph justification surfaced to the user.
    pub reason: String,
    /// Build / install hint for the required runtime.
    pub install_hint: Option<String>,
    /// Alternative runtime path (e.g. MLX on Apple Silicon).
    pub alt_runtime: Option<String>,
}

/// Pick a vLLM `--tensor-parallel-size` for a multi-GPU host.
///
/// vLLM requires the attention-head count to divide the TP size evenly;
/// in practice the safe choices are powers of two (1, 2, 4, 8). This
/// returns the largest power of two ≤ `gpu_count`, capped at 8. Returns
/// `None` for zero or single-GPU hosts (TP would add overhead without
/// speedup).
pub fn suggest_tensor_parallel_size(gpu_count: usize) -> Option<u8> {
    if gpu_count < 2 {
        return None;
    }
    let capped = gpu_count.min(8);
    let mut n: u8 = 1;
    while (n as usize) * 2 <= capped {
        n *= 2;
    }
    Some(n)
}

/// Pick a vLLM weight-quantization flag value given a parameter count (in
/// billions) and available VRAM (in MiB).
///
/// Rules of thumb:
/// - FP16 needs ≈ 2 GiB per billion parameters plus ~20% overhead (KV
///   cache, activations, framework).
/// - AWQ/GPTQ 4-bit needs ≈ 0.55 GiB per billion params + overhead.
///
/// Returns `Some("awq")` / `Some("gptq")` when quantization is required to
/// fit, `None` when full precision fits comfortably.
pub fn pick_quantization_for_vram(params_b: f32, vram_mb: u64) -> Option<&'static str> {
    if params_b <= 0.0 || vram_mb == 0 {
        return None;
    }
    let vram_gib = (vram_mb as f32) / 1024.0;
    let fp16_gib = params_b * 2.0 * 1.2;
    if vram_gib >= fp16_gib {
        return None;
    }
    // Needs quantization. Prefer AWQ (better quality than GPTQ at 4-bit).
    let awq_gib = params_b * 0.55 * 1.3;
    if vram_gib >= awq_gib {
        Some("awq")
    } else {
        // Even 4-bit barely fits — still suggest AWQ so the user at least
        // tries; the server will OOM and the user will know to pick a
        // smaller model.
        Some("awq")
    }
}

// =============================================================================
// Prompt fragments integration (Phase 3 of V91)
// =============================================================================

/// Recommendation produced by [`Butler::recommend_prompt_fragments`].
///
/// The `preset` is a good seed; `extra_fragment_keys` lists additional built-in
/// fragment keys to overlay (strings so callers can look them up in
/// `prompt_fragments::catalog`). `justification` explains the choice in human
/// terms — surface it to the end user when asking for confirmation.
#[cfg(feature = "prompt-fragments")]
#[derive(Debug, Clone)]
pub struct PromptRecommendation {
    pub preset: crate::prompt_fragments::PromptPreset,
    pub extra_fragment_keys: Vec<&'static str>,
    pub justification: String,
}

#[cfg(feature = "prompt-fragments")]
impl Butler {
    /// Recommend a [`PromptPreset`](crate::prompt_fragments::PromptPreset) plus
    /// overlay fragments given a natural-language intent and a scanned
    /// environment report.
    ///
    /// This is rule-based and deterministic. An LLM-assisted variant is
    /// planned as a follow-up behind a separate feature flag.
    pub fn recommend_prompt_fragments(
        &self,
        intent: &str,
        report: &EnvironmentReport,
    ) -> PromptRecommendation {
        use crate::prompt_fragments::PromptPreset;

        let lower = intent.to_lowercase();
        let mut reasons: Vec<String> = Vec::new();

        // --- pick preset based on intent keywords first, then env fallback ---
        let preset = if Self::intent_matches(
            &lower,
            &["research", "paper", "arxiv", "literature", "review"],
        ) {
            reasons.push("intent mentions research / paper / literature review".to_string());
            PromptPreset::ResearchAgent
        } else if Self::intent_matches(
            &lower,
            &[
                "code",
                "develop",
                "programm",
                "implement",
                "fix",
                "bug",
                "refactor",
                "test",
            ],
        ) {
            reasons.push("intent mentions coding / development".to_string());
            PromptPreset::CodeDeveloper
        } else if Self::intent_matches(&lower, &["retriev", "rag", "document", "search over"]) {
            reasons.push("intent mentions retrieval / RAG / documents".to_string());
            PromptPreset::RagAssistant
        } else if Self::intent_matches(
            &lower,
            &["autonomous", "agent loop", "automatic", "loop over"],
        ) {
            reasons.push("intent mentions autonomous / agentic behaviour".to_string());
            PromptPreset::AgenticLoop
        } else if Self::intent_matches(&lower, &["chat", "conversation", "assistant"]) {
            reasons.push("intent suggests a conversational assistant".to_string());
            PromptPreset::ToolUseChatbot
        } else {
            // Fallback: infer from project type
            match report.project_type.as_ref() {
                Some(ProjectType::Rust)
                | Some(ProjectType::Node)
                | Some(ProjectType::Python)
                | Some(ProjectType::Go)
                | Some(ProjectType::Java)
                | Some(ProjectType::DotNet)
                | Some(ProjectType::Ruby) => {
                    reasons.push("no intent keyword matched; detected a code project".to_string());
                    PromptPreset::CodeDeveloper
                }
                _ => {
                    reasons.push(
                        "no intent keyword matched and no code project detected; \
                         defaulting to a generic tool-use chatbot"
                            .to_string(),
                    );
                    PromptPreset::ToolUseChatbot
                }
            }
        };

        // --- overlay extra fragments based on detected environment ---
        let mut extras: Vec<&'static str> = Vec::new();

        if report.vcs.is_some() && !Self::preset_includes(preset, "git_commit_conventions") {
            extras.push("git_commit_conventions");
            reasons.push("git repository detected → add git_commit_conventions".to_string());
        }

        if matches!(report.project_type, Some(ProjectType::Rust))
            && !Self::preset_includes(preset, "rust_idioms")
        {
            extras.push("rust_idioms");
            reasons.push("Rust project detected → add rust_idioms".to_string());
        }

        // Platform shell notes always overlay (fragment applies-closure gates actual inclusion).
        extras.push("windows_shell_note");
        extras.push("unix_shell_note");
        reasons
            .push("platform shell notes overlaid (the fragment self-gates by host OS)".to_string());

        let justification = format!(
            "Recommended preset: {:?}. Extras: [{}]. Reasons:\n  - {}",
            preset,
            extras.join(", "),
            reasons.join("\n  - ")
        );

        PromptRecommendation {
            preset,
            extra_fragment_keys: extras,
            justification,
        }
    }

    fn intent_matches(haystack: &str, needles: &[&str]) -> bool {
        needles.iter().any(|n| haystack.contains(n))
    }

    fn preset_includes(preset: crate::prompt_fragments::PromptPreset, key: &str) -> bool {
        preset.fragments().iter().any(|f| f.key == key)
    }
}

// =============================================================================
// V140.1 — model recommender delegate
// =============================================================================

#[cfg(feature = "model-recommender")]
impl Butler {
    /// Recommend a model + variant for the request, using the in-crate
    /// rule-based scorer (with optional LLM advisor refinement).
    ///
    /// Thin delegate over [`crate::model_recommender::recommend`] — kept on
    /// `Butler` so callers that already have a `Butler` instance don't need
    /// to know about the lower-level module. Stateless: does not consult
    /// `self.detectors` or `self.cache`.
    pub fn recommend_model(
        &self,
        req: &crate::model_recommender::RecommendationRequest,
        registry: &crate::models_dev::ModelRegistry,
        hw: &crate::hardware_info::HardwareInfo,
        advisor: Option<&dyn crate::llm_enhance::LlmEnhancer>,
    ) -> Result<crate::model_recommender::Recommendation, crate::model_recommender::RecommendError>
    {
        crate::model_recommender::recommend(req, registry, hw, advisor)
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_ollama_detector() {
        let detector = OllamaDetector::new();
        assert_eq!(detector.name(), "ollama");
        let result = detector.detect();
        // With real HTTP check, detection depends on whether Ollama is running
        assert!(result.details.contains_key("url"));
    }

    #[test]
    fn test_cloud_api_no_keys() {
        // Remove the env vars if they happen to be set, then test.
        // We cannot truly guarantee the env, so we test the detector logic
        // by constructing a CloudApiDetector and checking when both vars are absent.
        let detector = CloudApiDetector;
        let result = detector.detect();
        // This test may pass as detected=true if the CI has these keys.
        // At minimum, verify the structure is correct.
        if !result.detected {
            assert!(result.details.is_empty());
        } else {
            assert!(
                result.details.contains_key("openai") || result.details.contains_key("anthropic")
            );
        }
    }

    #[test]
    fn test_project_type_detector_rust() {
        let tmp = std::env::temp_dir().join("butler_test_rust_project");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        fs::write(tmp.join("Cargo.toml"), "[package]\nname = \"test\"").unwrap();

        let detector = ProjectTypeDetector { root: tmp.clone() };
        let result = detector.detect();
        assert!(result.detected);
        assert_eq!(result.details.get("type").map(|s| s.as_str()), Some("rust"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_git_detector_no_git() {
        let tmp = std::env::temp_dir().join("butler_test_no_git");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let detector = GitDetector { root: tmp.clone() };
        let result = detector.detect();
        assert!(!result.detected);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_project_type_unknown() {
        let tmp = std::env::temp_dir().join("butler_test_unknown_project");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let detector = ProjectTypeDetector { root: tmp.clone() };
        let result = detector.detect();
        assert!(result.detected);
        assert_eq!(
            result.details.get("type").map(|s| s.as_str()),
            Some("unknown")
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_butler_new() {
        let butler = Butler::new();
        // Should have 14 built-in detectors (Ollama, LMStudio, vLLM, llama.cpp,
        // CloudApi, ProjectType, Git, Docker, GPU, Browser, Network, Whisper,
        // Piper, Coqui)
        assert_eq!(butler.detectors.len(), 14);
        assert!(butler.cache.is_empty());
    }

    #[test]
    fn test_butler_scan() {
        let tmp = std::env::temp_dir().join("butler_test_scan");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut butler = Butler::with_root(tmp.clone());
        let report = butler.scan();

        // With real checks, providers may or may not be detected
        // Runtime info should be populated
        assert!(!report.runtime.os.is_empty());
        assert!(!report.runtime.arch.is_empty());
        assert!(report.runtime.cpus >= 1);
        // Suggested values should be set
        assert!(!report.suggested_agent_profile.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_suggest_config_default() {
        let butler = Butler::new();
        // Empty report — no providers detected
        let report = EnvironmentReport {
            llm_providers: Vec::new(),
            project_type: None,
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus: 4,
                has_gpu: false,
                gpu_count: 0,
                gpu_vram_mb: None,
                has_docker: false,
                has_browser: false,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "research-agent".to_string(),
            suggested_mode: OperationMode::Assistant,
        };

        let config = butler.suggest_config(&report);
        // Default should be Ollama
        assert_eq!(config.provider, AiProvider::Ollama);
    }

    #[test]
    fn test_suggest_config_with_provider() {
        let butler = Butler::new();
        let report = EnvironmentReport {
            llm_providers: vec![DetectedProvider {
                name: "Anthropic".to_string(),
                provider_type: AiProvider::Anthropic,
                url: "https://api.anthropic.com".to_string(),
                available_models: Vec::new(),
            }],
            project_type: None,
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus: 4,
                has_gpu: false,
                gpu_count: 0,
                gpu_vram_mb: None,
                has_docker: false,
                has_browser: false,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "research-agent".to_string(),
            suggested_mode: OperationMode::Assistant,
        };

        let config = butler.suggest_config(&report);
        assert_eq!(config.provider, AiProvider::Anthropic);
    }

    #[test]
    fn test_suggest_agent_profile_coding() {
        let butler = Butler::new();
        let report = EnvironmentReport {
            llm_providers: Vec::new(),
            project_type: Some(ProjectType::Rust),
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus: 4,
                has_gpu: false,
                gpu_count: 0,
                gpu_vram_mb: None,
                has_docker: false,
                has_browser: false,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "coding-assistant".to_string(),
            suggested_mode: OperationMode::Programming,
        };

        let profile = butler.suggest_agent_profile(&report);
        assert_eq!(profile.name, "coding-assistant");
        assert_eq!(profile.mode, OperationMode::Programming);
    }

    #[test]
    fn test_suggest_agent_profile_research() {
        let butler = Butler::new();
        let report = EnvironmentReport {
            llm_providers: Vec::new(),
            project_type: None,
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus: 4,
                has_gpu: false,
                gpu_count: 0,
                gpu_vram_mb: None,
                has_docker: false,
                has_browser: false,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "research-agent".to_string(),
            suggested_mode: OperationMode::Assistant,
        };

        let profile = butler.suggest_agent_profile(&report);
        assert_eq!(profile.name, "research-agent");
        assert_eq!(profile.mode, OperationMode::Assistant);
    }

    #[test]
    fn test_cached_result() {
        let tmp = std::env::temp_dir().join("butler_test_cache");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut butler = Butler::with_root(tmp.clone());
        // Before scan, cache is empty
        assert!(butler.cached_result("ollama").is_none());

        butler.scan();

        // After scan, cache should contain results for all detectors
        assert!(butler.cached_result("ollama").is_some());
        assert!(butler.cached_result("lm_studio").is_some());
        assert!(butler.cached_result("cloud_api").is_some());
        assert!(butler.cached_result("project_type").is_some());
        assert!(butler.cached_result("git").is_some());
        assert!(butler.cached_result("docker").is_some());
        assert!(butler.cached_result("gpu").is_some());
        assert!(butler.cached_result("browser").is_some());
        assert!(butler.cached_result("network").is_some());
        // Non-existent detector should return None
        assert!(butler.cached_result("nonexistent").is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_ollama_detector_real_check() {
        // This tests that the detector doesn't crash and returns a valid result
        // (will return detected=false if Ollama isn't running)
        let detector = OllamaDetector::new();
        let result = detector.detect();
        // Should have URL in details regardless
        assert!(result.details.contains_key("url"));
        if !result.detected {
            assert!(result.details.contains_key("error"));
        }
    }

    #[test]
    fn test_lm_studio_detector_real_check() {
        let detector = LmStudioDetector::new();
        let result = detector.detect();
        assert!(result.details.contains_key("url"));
        if !result.detected {
            assert!(result.details.contains_key("error"));
        }
    }

    #[test]
    fn test_gpu_detector_doesnt_crash() {
        let detector = GpuDetector;
        let result = detector.detect();
        // Should complete without panicking
        let _ = result.detected;
    }

    #[test]
    fn test_browser_detector_checks_paths() {
        let detector = BrowserDetector;
        let result = detector.detect();
        // Should complete and either find or not find a browser
        if result.detected {
            assert!(result.details.contains_key("browser_path"));
        }
    }

    #[test]
    fn test_docker_detector_real_check() {
        let detector = DockerDetector;
        let result = detector.detect();
        // If detected, should have version info
        if result.detected {
            assert!(result.details.contains_key("docker_version"));
        }
    }

    #[test]
    fn test_network_detector_real_check() {
        // This test might be slow if no internet; that's OK
        let detector = NetworkDetector;
        let result = detector.detect();
        if result.detected {
            assert!(result
                .details
                .get("internet")
                .map(|v| v == "available")
                .unwrap_or(false));
        } else {
            assert!(result
                .details
                .get("internet")
                .map(|v| v == "unavailable")
                .unwrap_or(false));
        }
    }

    // ==========================================
    // Speech detector tests
    // ==========================================

    #[test]
    fn test_whisper_detector_name() {
        let d = WhisperDetector;
        assert_eq!(d.name(), "whisper_local");
    }

    #[test]
    fn test_whisper_detector_returns_valid_result() {
        let d = WhisperDetector;
        let result = d.detect();
        // Structure is valid regardless of detection
        assert!(result.details.contains_key("server_available"));
    }

    #[test]
    fn test_piper_detector_name() {
        let d = PiperDetector::new();
        assert_eq!(d.name(), "piper_tts");
    }

    #[test]
    fn test_piper_detector_returns_valid_result() {
        let d = PiperDetector::new();
        let result = d.detect();
        assert!(result.details.contains_key("url"));
        assert!(result.details.contains_key("available"));
    }

    #[test]
    fn test_coqui_detector_name() {
        let d = CoquiDetector::new();
        assert_eq!(d.name(), "coqui_tts");
    }

    #[test]
    fn test_coqui_detector_returns_valid_result() {
        let d = CoquiDetector::new();
        let result = d.detect();
        assert!(result.details.contains_key("url"));
        assert!(result.details.contains_key("available"));
    }

    #[test]
    fn test_butler_has_14_detectors() {
        let butler = Butler::new();
        assert_eq!(butler.detectors.len(), 14);
    }

    #[test]
    fn test_suggest_speech_config_empty_cache() {
        let butler = Butler {
            detectors: vec![],
            cache: HashMap::new(),
        };
        let (stt, tts) = butler.suggest_speech_config();
        assert!(stt.is_none());
        assert!(tts.is_none());
    }

    #[test]
    fn test_suggest_speech_config_with_piper() {
        let mut cache = HashMap::new();
        cache.insert(
            "piper_tts".to_string(),
            DetectionResult::found({
                let mut d = HashMap::new();
                d.insert("available".to_string(), "true".to_string());
                d
            }),
        );
        let butler = Butler {
            detectors: vec![],
            cache,
        };
        let (stt, tts) = butler.suggest_speech_config();
        assert!(stt.is_none());
        assert_eq!(tts, Some("piper".to_string()));
    }

    #[test]
    fn test_suggest_speech_config_with_whisper_server() {
        let mut cache = HashMap::new();
        cache.insert(
            "whisper_local".to_string(),
            DetectionResult::found({
                let mut d = HashMap::new();
                d.insert("server_available".to_string(), "true".to_string());
                d
            }),
        );
        let butler = Butler {
            detectors: vec![],
            cache,
        };
        let (stt, tts) = butler.suggest_speech_config();
        assert_eq!(stt, Some("openai+local".to_string()));
        assert!(tts.is_none());
    }

    #[test]
    fn test_suggest_speech_config_with_coqui() {
        let mut cache = HashMap::new();
        cache.insert(
            "coqui_tts".to_string(),
            DetectionResult::found({
                let mut d = HashMap::new();
                d.insert("available".to_string(), "true".to_string());
                d
            }),
        );
        let butler = Butler {
            detectors: vec![],
            cache,
        };
        let (stt, tts) = butler.suggest_speech_config();
        assert!(stt.is_none());
        assert_eq!(tts, Some("coqui".to_string()));
    }

    // ==========================================
    // Advisor tests
    // ==========================================

    fn make_test_report(
        providers: Vec<DetectedProvider>,
        has_gpu: bool,
        has_docker: bool,
        cpus: usize,
    ) -> EnvironmentReport {
        EnvironmentReport {
            llm_providers: providers,
            project_type: None,
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus,
                has_gpu,
                gpu_count: if has_gpu { 1 } else { 0 },
                gpu_vram_mb: if has_gpu { Some(24576) } else { None },
                has_docker,
                has_browser: false,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "research-agent".to_string(),
            suggested_mode: OperationMode::Assistant,
        }
    }

    fn make_ollama_provider() -> DetectedProvider {
        DetectedProvider {
            name: "Ollama".to_string(),
            provider_type: AiProvider::Ollama,
            url: "http://127.0.0.1:11434".to_string(),
            available_models: vec!["llama3".to_string()],
        }
    }

    fn make_openai_provider() -> DetectedProvider {
        DetectedProvider {
            name: "OpenAI".to_string(),
            provider_type: AiProvider::OpenAI,
            url: "https://api.openai.com".to_string(),
            available_models: Vec::new(),
        }
    }

    fn make_report(has_gpu: bool, has_docker: bool, has_browser: bool) -> EnvironmentReport {
        EnvironmentReport {
            llm_providers: vec![],
            project_type: None,
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus: 4,
                has_gpu,
                gpu_count: if has_gpu { 1 } else { 0 },
                gpu_vram_mb: if has_gpu { Some(24576) } else { None },
                has_docker,
                has_browser,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "research-agent".to_string(),
            suggested_mode: OperationMode::Assistant,
        }
    }

    #[test]
    fn test_optimization_category_display() {
        assert_eq!(OptimizationCategory::Efficiency.to_string(), "efficiency");
        assert_eq!(OptimizationCategory::Quality.to_string(), "quality");
        assert_eq!(OptimizationCategory::Cost.to_string(), "cost");
        assert_eq!(OptimizationCategory::Security.to_string(), "security");
        assert_eq!(OptimizationCategory::Scalability.to_string(), "scalability");
        assert_eq!(
            OptimizationCategory::Observability.to_string(),
            "observability"
        );
    }

    #[test]
    fn test_recommendation_priority_ordering() {
        assert!(RecommendationPriority::Low < RecommendationPriority::Medium);
        assert!(RecommendationPriority::Medium < RecommendationPriority::High);
        assert!(RecommendationPriority::High < RecommendationPriority::Critical);
    }

    #[test]
    fn test_recommendation_priority_display() {
        assert_eq!(RecommendationPriority::Low.to_string(), "low");
        assert_eq!(RecommendationPriority::Medium.to_string(), "medium");
        assert_eq!(RecommendationPriority::High.to_string(), "high");
        assert_eq!(RecommendationPriority::Critical.to_string(), "critical");
    }

    #[test]
    fn test_advisor_report_pending() {
        let report = make_test_report(vec![], false, false, 4);
        let config = AdvisorConfig {
            guardrails_enabled: true,
            pii_detection_enabled: true,
            ..Default::default()
        };
        let advisor = ButlerAdvisor::with_config(&report, &config);
        let result = advisor.analyze();

        let pending = result.pending();
        // Pending items should NOT include those marked already_enabled
        for r in &pending {
            assert!(!r.already_enabled);
        }
        // There should be some enabled ones
        let enabled_count = result
            .recommendations
            .iter()
            .filter(|r| r.already_enabled)
            .count();
        assert!(enabled_count >= 2); // guardrails + PII
    }

    #[test]
    fn test_advisor_report_by_category() {
        let report = make_test_report(vec![], false, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let security_recs = result.by_category(OptimizationCategory::Security);
        assert!(!security_recs.is_empty());
        for r in &security_recs {
            assert_eq!(r.category, OptimizationCategory::Security);
        }
    }

    #[test]
    fn test_advisor_report_by_min_priority() {
        let report = make_test_report(vec![], false, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let high_plus = result.by_min_priority(RecommendationPriority::High);
        for r in &high_plus {
            assert!(r.priority >= RecommendationPriority::High);
        }
        // PII detection is Critical, so at least 1
        assert!(!high_plus.is_empty());
    }

    #[test]
    fn test_advisor_empty_environment() {
        let report = make_test_report(vec![], false, false, 2);
        let result = ButlerAdvisor::new(&report).analyze();

        // Should still generate baseline recs (caching, guardrails, PII, etc.)
        assert!(result.recommendations.len() >= 10);
        assert!(result.summary.total >= 10);
    }

    #[test]
    fn test_advisor_all_enabled_config() {
        let report = make_test_report(
            vec![make_ollama_provider(), make_openai_provider()],
            true,
            true,
            16,
        );
        let config = AdvisorConfig {
            caching_enabled: true,
            rag_enabled: true,
            guardrails_enabled: true,
            pii_detection_enabled: true,
            access_control_enabled: true,
            audit_logging_enabled: true,
            otel_enabled: true,
            memory_persistence_enabled: true,
            advanced_routing_enabled: true,
            budget_limits_set: true,
            rate_limiting_enabled: true,
            content_encryption_enabled: true,
            eval_suite_used: true,
            distributed_enabled: true,
            constrained_decoding_enabled: true,
            hitl_enabled: true,
            active_features: vec![
                "prompt-signatures".into(),
                "containers".into(),
                "devtools".into(),
            ],
            anti_hallucination_enabled: true,
            quality_gates_configured: true,
            research_mode_enabled: false,
            academic_api_keys_present: false,
        };
        let result = ButlerAdvisor::with_config(&report, &config).analyze();

        // Most should be already_enabled
        assert!(result.summary.already_enabled > result.summary.total / 2);
    }

    #[test]
    fn test_advisor_multi_provider_routing() {
        let report = make_test_report(
            vec![make_ollama_provider(), make_openai_provider()],
            false,
            false,
            4,
        );
        let result = ButlerAdvisor::new(&report).analyze();

        let routing_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("bandit"))
            .collect();
        assert_eq!(routing_recs.len(), 1);
        assert!(!routing_recs[0].already_enabled);
    }

    #[test]
    fn test_advisor_single_provider_no_routing() {
        let report = make_test_report(vec![make_ollama_provider()], false, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let routing_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("bandit"))
            .collect();
        assert!(routing_recs.is_empty());
    }

    #[test]
    fn test_advisor_local_provider_constrained_decoding() {
        let report = make_test_report(vec![make_ollama_provider()], false, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let cd_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("constrained decoding"))
            .collect();
        assert_eq!(cd_recs.len(), 1);
    }

    #[test]
    fn test_advisor_gpu_with_local_provider() {
        let report = make_test_report(vec![make_ollama_provider()], true, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let gpu_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("GPU"))
            .collect();
        assert_eq!(gpu_recs.len(), 1);
    }

    #[test]
    fn test_advisor_gpu_without_local_no_rec() {
        let report = make_test_report(vec![make_openai_provider()], true, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let gpu_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("GPU"))
            .collect();
        assert!(gpu_recs.is_empty());
    }

    #[test]
    fn test_advisor_docker_suggests_containers() {
        let report = make_test_report(vec![], false, true, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let container_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("container"))
            .collect();
        assert!(!container_recs.is_empty());
    }

    #[test]
    fn test_advisor_cloud_suggests_budget() {
        let report = make_test_report(vec![make_openai_provider()], false, false, 4);
        let result = ButlerAdvisor::new(&report).analyze();

        let budget_recs: Vec<_> = result
            .recommendations
            .iter()
            .filter(|r| r.title.contains("budget"))
            .collect();
        assert!(!budget_recs.is_empty());
    }

    #[test]
    fn test_advisor_summary_stats_correct() {
        let report = make_test_report(
            vec![make_ollama_provider(), make_openai_provider()],
            true,
            true,
            16,
        );
        let result = ButlerAdvisor::new(&report).analyze();

        assert_eq!(result.summary.total, result.recommendations.len());
        assert_eq!(
            result.summary.already_enabled,
            result
                .recommendations
                .iter()
                .filter(|r| r.already_enabled)
                .count()
        );

        let cat_total: usize = result.summary.by_category.values().sum();
        assert_eq!(cat_total, result.summary.total);

        let pri_total: usize = result.summary.by_priority.values().sum();
        assert_eq!(pri_total, result.summary.total);
    }

    #[test]
    fn test_advisor_sorted_by_priority() {
        let report = make_test_report(
            vec![make_ollama_provider(), make_openai_provider()],
            true,
            true,
            16,
        );
        let result = ButlerAdvisor::new(&report).analyze();

        for window in result.recommendations.windows(2) {
            assert!(window[0].priority >= window[1].priority);
        }
    }

    #[test]
    fn test_butler_advise_method() {
        let butler = Butler {
            detectors: vec![],
            cache: HashMap::new(),
        };
        let report = make_test_report(vec![], false, false, 4);
        let result = butler.advise(&report);

        assert!(!result.recommendations.is_empty());
        assert!(result.summary.total > 0);
    }

    #[test]
    fn test_suggest_speech_config_whisper_model_only() {
        let mut cache = HashMap::new();
        cache.insert(
            "whisper_local".to_string(),
            DetectionResult::found({
                let mut d = HashMap::new();
                d.insert("server_available".to_string(), "false".to_string());
                d.insert("model_exists".to_string(), "true".to_string());
                d
            }),
        );
        let butler = Butler {
            detectors: vec![],
            cache,
        };
        let (stt, tts) = butler.suggest_speech_config();
        assert_eq!(stt, Some("whisper-local".to_string()));
        assert!(tts.is_none());
    }

    // =========================================================================
    // Feature Flag Analyzer tests (Phase 15)
    // =========================================================================

    #[test]
    fn test_deployment_scenario_serialization() {
        let scenarios = vec![
            DeploymentScenario::MinimalChat,
            DeploymentScenario::ChatWithRag,
            DeploymentScenario::StandaloneServer,
            DeploymentScenario::ClusterNode,
            DeploymentScenario::DeveloperWorkstation,
            DeploymentScenario::ResearchWorkstation,
            DeploymentScenario::EnterpriseAll,
        ];
        for s in scenarios {
            let json = serde_json::to_string(&s).unwrap();
            let parsed: DeploymentScenario = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, s);
        }
    }

    #[test]
    fn test_recommend_minimal_chat() {
        let butler = Butler::new();
        let profile = butler.recommend_compilation(DeploymentScenario::MinimalChat);
        assert_eq!(profile.scenario, DeploymentScenario::MinimalChat);
        assert!(profile.features.contains(&"core".to_string()));
        assert!(profile.cargo_command.contains("cargo build --release"));
    }

    #[test]
    fn test_recommend_standalone_server() {
        let butler = Butler::new();
        let profile = butler.recommend_compilation(DeploymentScenario::StandaloneServer);
        assert!(profile.features.contains(&"full".to_string()));
        assert!(profile.features.contains(&"server-axum".to_string()));
        assert!(profile.cargo_command.contains("server-axum"));
    }

    #[test]
    fn test_recommend_cluster_node() {
        let butler = Butler::new();
        let profile = butler.recommend_compilation(DeploymentScenario::ClusterNode);
        assert!(profile.features.contains(&"server-cluster".to_string()));
    }

    #[test]
    fn test_recommend_enterprise_all() {
        let butler = Butler::new();
        let profile = butler.recommend_compilation(DeploymentScenario::EnterpriseAll);
        assert!(profile.features.len() > 8);
        assert!(profile.features.contains(&"redis-backend".to_string()));
    }

    #[test]
    fn test_analyze_features_unnecessary_containers() {
        let butler = Butler::new();
        let report = make_report(false, false, false); // no docker
        let active = vec!["full".to_string(), "containers".to_string()];
        let analysis = butler.analyze_features(&report, &active);
        assert!(analysis
            .unnecessary_flags
            .iter()
            .any(|f| f.flag == "containers"));
    }

    #[test]
    fn test_analyze_features_no_unnecessary_when_docker_present() {
        let butler = Butler::new();
        let report = make_report(false, true, false); // docker present
        let active = vec!["full".to_string(), "containers".to_string()];
        let analysis = butler.analyze_features(&report, &active);
        assert!(analysis
            .unnecessary_flags
            .iter()
            .all(|f| f.flag != "containers"));
    }

    #[test]
    fn test_analyze_features_missing_containers_for_docker() {
        let butler = Butler::new();
        let report = make_report(false, true, false); // docker present
        let active = vec!["full".to_string()]; // no containers
        let analysis = butler.analyze_features(&report, &active);
        assert!(analysis
            .missing_flags
            .iter()
            .any(|f| f.flag == "containers"));
    }

    #[test]
    fn test_analyze_features_unnecessary_audio() {
        let butler = Butler::new();
        let report = make_report(false, false, false);
        let active = vec!["audio".to_string()];
        let analysis = butler.analyze_features(&report, &active);
        assert!(analysis.unnecessary_flags.iter().any(|f| f.flag == "audio"));
    }

    #[test]
    fn test_analyze_features_unnecessary_browser() {
        let butler = Butler::new();
        let report = make_report(false, false, false);
        let active = vec!["browser".to_string()];
        let analysis = butler.analyze_features(&report, &active);
        assert!(analysis
            .unnecessary_flags
            .iter()
            .any(|f| f.flag == "browser"));
    }

    #[test]
    fn test_infer_scenario_from_flags() {
        let butler = Butler::new();

        // Cluster flags → ClusterNode
        let flags = vec!["full".to_string(), "server-cluster".to_string()];
        let profile = butler.recommend_compilation_from_flags(&flags);
        assert_eq!(profile.scenario, DeploymentScenario::ClusterNode);

        // Server-axum only → StandaloneServer
        let flags = vec!["full".to_string(), "server-axum".to_string()];
        let profile = butler.recommend_compilation_from_flags(&flags);
        assert_eq!(profile.scenario, DeploymentScenario::StandaloneServer);

        // RAG → ChatWithRag
        let flags = vec!["rag".to_string()];
        let profile = butler.recommend_compilation_from_flags(&flags);
        assert_eq!(profile.scenario, DeploymentScenario::ChatWithRag);

        // Minimal → MinimalChat
        let flags = vec!["core".to_string()];
        let profile = butler.recommend_compilation_from_flags(&flags);
        assert_eq!(profile.scenario, DeploymentScenario::MinimalChat);
    }

    #[test]
    fn test_compilation_profile_serialization() {
        let butler = Butler::new();
        let profile = butler.recommend_compilation(DeploymentScenario::StandaloneServer);
        let json = serde_json::to_string(&profile).unwrap();
        let parsed: CompilationProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.scenario, DeploymentScenario::StandaloneServer);
    }

    #[test]
    fn test_feature_flag_analysis_serialization() {
        let analysis = FeatureFlagAnalysis {
            active_flags: vec!["full".to_string()],
            unnecessary_flags: vec![UnnecessaryFlag {
                flag: "test".to_string(),
                reason: "test reason".to_string(),
            }],
            missing_flags: vec![MissingFlag {
                flag: "missing".to_string(),
                reason: "should add".to_string(),
                priority: RecommendationPriority::High,
            }],
            recommended_profile: CompilationProfile {
                scenario: DeploymentScenario::MinimalChat,
                features: vec!["core".to_string()],
                estimated_binary_size: "5 MB".to_string(),
                estimated_ram: "10 MB".to_string(),
                cargo_command: "cargo build".to_string(),
            },
        };
        let json = serde_json::to_string(&analysis).unwrap();
        assert!(json.contains("\"active_flags\""));
        assert!(json.contains("\"unnecessary_flags\""));
        assert!(json.contains("\"missing_flags\""));
    }

    #[test]
    fn test_analyze_features_empty_flags() {
        let butler = Butler::new();
        let report = make_report(false, false, false);
        let analysis = butler.analyze_features(&report, &[]);
        assert!(analysis.unnecessary_flags.is_empty());
        assert!(analysis.active_flags.is_empty());
    }

    // ---- V103: vLLM + llama.cpp detector + runtime recommendation ----

    fn empty_runtime_report() -> EnvironmentReport {
        EnvironmentReport {
            llm_providers: Vec::new(),
            project_type: None,
            vcs: None,
            runtime: RuntimeInfo {
                os: "test".to_string(),
                arch: "x86_64".to_string(),
                cpus: 4,
                has_gpu: false,
                gpu_count: 0,
                gpu_vram_mb: None,
                has_docker: false,
                has_browser: false,
            },
            capabilities: Vec::new(),
            suggested_agent_profile: "research-agent".to_string(),
            suggested_mode: OperationMode::Assistant,
        }
    }

    /// Env vars are process-global; tests mutating the same var race when
    /// the harness runs them on parallel threads (one test's remove_var can
    /// land between a sibling's set_var and its assert — seen in CI
    /// Coverage). Every test touching VLLM_BASE_URL must hold this lock.
    static VLLM_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn vllm_detector_name_and_default_url() {
        let _guard = VLLM_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Detector should have deterministic name + URL when no env vars.
        std::env::remove_var("VLLM_BASE_URL");
        let detector = VLlmDetector::new();
        assert_eq!(detector.name(), "vllm");
        assert_eq!(detector.base_url, "http://127.0.0.1:8000");
    }

    #[test]
    fn vllm_detector_honors_env_var() {
        let _guard = VLLM_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("VLLM_BASE_URL", "http://my-gpu-host:8000");
        let detector = VLlmDetector::new();
        let url = detector.base_url.clone();
        std::env::remove_var("VLLM_BASE_URL");
        assert_eq!(url, "http://my-gpu-host:8000");
    }

    #[test]
    fn llamacpp_detector_name_and_default_url() {
        std::env::remove_var("LLAMACPP_BASE_URL");
        let detector = LlamaCppDetector::new();
        assert_eq!(detector.name(), "llamacpp");
        assert_eq!(detector.base_url, "http://127.0.0.1:8080");
    }

    #[test]
    fn recommend_runtime_prefers_vllm_for_multi_agent_on_gpu() {
        let butler = Butler::new();
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        let rec = butler.recommend_runtime(
            &report,
            WorkloadHint::MultiAgent {
                concurrent_agents: 4,
            },
        );
        assert_eq!(rec.preferred, RuntimeKind::VLlm);
        assert!(rec.reason.to_lowercase().contains("vllm"));
        assert!(!rec.estimated_speedup.is_empty());
    }

    #[test]
    fn recommend_runtime_falls_back_to_llamacpp_when_no_gpu_for_batch() {
        let butler = Butler::new();
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = false;
        let rec = butler.recommend_runtime(&report, WorkloadHint::EvalBatch { prompt_count: 100 });
        assert_eq!(rec.preferred, RuntimeKind::LlamaCpp);
        assert!(rec.caveats.iter().any(|c| c.to_lowercase().contains("gpu")));
    }

    #[test]
    fn recommend_runtime_prefers_ollama_for_interactive_chat_by_default() {
        let butler = Butler::new();
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        let rec = butler.recommend_runtime(&report, WorkloadHint::InteractiveChat);
        assert_eq!(rec.preferred, RuntimeKind::Ollama);
    }

    #[test]
    fn recommend_runtime_keeps_running_vllm_on_auto() {
        let butler = Butler::new();
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        report.llm_providers.push(DetectedProvider {
            name: "vLLM".into(),
            provider_type: AiProvider::VLLM,
            url: "http://127.0.0.1:8000".into(),
            available_models: vec![],
        });
        let rec = butler.recommend_runtime(&report, WorkloadHint::Auto);
        assert_eq!(rec.preferred, RuntimeKind::VLlm);
    }

    #[test]
    fn recommend_runtime_defaults_to_ollama_when_nothing_running() {
        let butler = Butler::new();
        let rec = butler.recommend_runtime(&empty_runtime_report(), WorkloadHint::Auto);
        assert_eq!(rec.preferred, RuntimeKind::Ollama);
        assert!(rec.install_hint.is_some());
    }

    #[test]
    fn suggest_config_picks_up_vllm_when_detected() {
        let butler = Butler::new();
        let mut report = empty_runtime_report();
        report.llm_providers.push(DetectedProvider {
            name: "vLLM".into(),
            provider_type: AiProvider::VLLM,
            url: "http://127.0.0.1:8000".into(),
            available_models: vec![],
        });
        let config = butler.suggest_config(&report);
        assert_eq!(config.provider, AiProvider::VLLM);
        assert_eq!(config.vllm_url, "http://127.0.0.1:8000");
    }

    #[test]
    fn suggest_config_picks_up_llamacpp_when_detected() {
        let butler = Butler::new();
        let mut report = empty_runtime_report();
        report.llm_providers.push(DetectedProvider {
            name: "llama.cpp".into(),
            provider_type: AiProvider::LlamaCpp,
            url: "http://127.0.0.1:8080".into(),
            available_models: vec![],
        });
        let config = butler.suggest_config(&report);
        assert_eq!(config.provider, AiProvider::LlamaCpp);
    }

    #[test]
    fn runtime_kind_display_shows_friendly_names() {
        assert_eq!(RuntimeKind::Ollama.to_string(), "Ollama");
        assert_eq!(RuntimeKind::VLlm.to_string(), "vLLM");
        assert_eq!(RuntimeKind::LlamaCpp.to_string(), "llama.cpp");
        assert_eq!(RuntimeKind::LmStudio.to_string(), "LM Studio");
    }

    #[test]
    fn suggest_tensor_parallel_size_picks_power_of_two() {
        assert_eq!(suggest_tensor_parallel_size(0), None);
        assert_eq!(suggest_tensor_parallel_size(1), None);
        assert_eq!(suggest_tensor_parallel_size(2), Some(2));
        assert_eq!(suggest_tensor_parallel_size(3), Some(2));
        assert_eq!(suggest_tensor_parallel_size(4), Some(4));
        assert_eq!(suggest_tensor_parallel_size(7), Some(4));
        assert_eq!(suggest_tensor_parallel_size(8), Some(8));
        // Caps at 8 even for absurd GPU counts.
        assert_eq!(suggest_tensor_parallel_size(16), Some(8));
        assert_eq!(suggest_tensor_parallel_size(64), Some(8));
    }

    #[test]
    fn vllm_recommendation_includes_tensor_parallel_on_multi_gpu() {
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        report.runtime.gpu_count = 4;
        let butler = Butler::new();
        let rec = butler.recommend_runtime(&report, WorkloadHint::AgenticCoding);
        assert_eq!(rec.preferred, RuntimeKind::VLlm);
        assert_eq!(rec.suggested_tensor_parallel_size, Some(4));
        assert!(rec.reason.contains("tensor-parallel-size 4"));
        assert!(rec
            .install_hint
            .as_ref()
            .map(|h| h.contains("--tensor-parallel-size 4"))
            .unwrap_or(false));
    }

    #[test]
    fn vllm_recommendation_omits_tensor_parallel_on_single_gpu() {
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        report.runtime.gpu_count = 1;
        let butler = Butler::new();
        let rec = butler.recommend_runtime(&report, WorkloadHint::EvalBatch { prompt_count: 100 });
        assert_eq!(rec.preferred, RuntimeKind::VLlm);
        assert_eq!(rec.suggested_tensor_parallel_size, None);
        assert!(!rec.reason.contains("tensor-parallel-size"));
    }

    #[test]
    fn non_vllm_recommendation_has_no_tensor_parallel() {
        let butler = Butler::new();
        let report = empty_runtime_report();
        let rec = butler.recommend_runtime(&report, WorkloadHint::InteractiveChat);
        assert_eq!(rec.preferred, RuntimeKind::Ollama);
        assert_eq!(rec.suggested_tensor_parallel_size, None);
    }

    #[test]
    fn pick_quantization_none_when_fp16_fits() {
        // 7B fp16 needs ~16.8 GiB; 24 GiB card fits it.
        assert_eq!(pick_quantization_for_vram(7.0, 24 * 1024), None);
    }

    #[test]
    fn pick_quantization_awq_when_only_4bit_fits() {
        // 70B fp16 needs ~168 GiB; 4-bit needs ~50 GiB; 48 GiB card
        // should still get AWQ suggestion.
        assert_eq!(pick_quantization_for_vram(70.0, 48 * 1024), Some("awq"));
    }

    #[test]
    fn pick_quantization_handles_zero_inputs() {
        assert_eq!(pick_quantization_for_vram(0.0, 24 * 1024), None);
        assert_eq!(pick_quantization_for_vram(7.0, 0), None);
    }

    #[test]
    fn vllm_recommendation_enables_prefix_caching_for_agentic() {
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        report.runtime.gpu_count = 1;
        let butler = Butler::new();
        let rec = butler.recommend_runtime(&report, WorkloadHint::AgenticCoding);
        assert_eq!(rec.preferred, RuntimeKind::VLlm);
        assert!(rec.reason.contains("enable-prefix-caching"));
        assert!(rec
            .install_hint
            .as_ref()
            .map(|h| h.contains("--enable-prefix-caching"))
            .unwrap_or(false));
    }

    #[test]
    fn vllm_recommendation_skips_prefix_caching_for_eval_batch() {
        let mut report = empty_runtime_report();
        report.runtime.has_gpu = true;
        report.runtime.gpu_count = 1;
        let butler = Butler::new();
        let rec = butler.recommend_runtime(&report, WorkloadHint::EvalBatch { prompt_count: 100 });
        assert_eq!(rec.preferred, RuntimeKind::VLlm);
        // Eval batches use distinct prompts; prefix caching adds cost without win.
        assert!(!rec.reason.contains("enable-prefix-caching"));
    }

    // ---- Phase 3 of V91: prompt_fragments recommendations ----

    #[cfg(feature = "prompt-fragments")]
    mod prompt_fragments_tests {
        use super::*;
        use crate::prompt_fragments::PromptPreset;

        fn empty_report() -> EnvironmentReport {
            EnvironmentReport {
                llm_providers: vec![],
                project_type: None,
                vcs: None,
                runtime: RuntimeInfo {
                    os: "test".to_string(),
                    arch: "x86_64".to_string(),
                    cpus: 4,
                    has_gpu: false,
                    gpu_count: 0,
                    gpu_vram_mb: None,
                    has_docker: false,
                    has_browser: false,
                },
                capabilities: Vec::new(),
                suggested_agent_profile: "research-agent".to_string(),
                suggested_mode: OperationMode::Assistant,
            }
        }

        fn rust_report_with_vcs() -> EnvironmentReport {
            let mut r = empty_report();
            r.project_type = Some(ProjectType::Rust);
            r.vcs = Some(VcsInfo {
                vcs_type: "git".to_string(),
                branch: "main".to_string(),
                has_remotes: false,
            });
            r
        }

        #[test]
        fn research_intent_picks_research_preset() {
            let rec = Butler::new().recommend_prompt_fragments(
                "Help me write a literature review on arxiv papers",
                &empty_report(),
            );
            assert_eq!(rec.preset, PromptPreset::ResearchAgent);
            assert!(rec.justification.contains("research"));
        }

        #[test]
        fn coding_intent_picks_code_developer_preset() {
            let rec = Butler::new()
                .recommend_prompt_fragments("I need to refactor and fix a bug", &empty_report());
            assert_eq!(rec.preset, PromptPreset::CodeDeveloper);
        }

        #[test]
        fn rag_intent_picks_rag_assistant_preset() {
            let rec = Butler::new().recommend_prompt_fragments(
                "Answer questions using retrieval over my documents",
                &empty_report(),
            );
            assert_eq!(rec.preset, PromptPreset::RagAssistant);
        }

        #[test]
        fn autonomous_intent_picks_agentic_loop_preset() {
            let rec = Butler::new().recommend_prompt_fragments(
                "Build an autonomous agent that can loop over tasks automatically",
                &empty_report(),
            );
            assert_eq!(rec.preset, PromptPreset::AgenticLoop);
        }

        #[test]
        fn chat_intent_picks_tool_use_chatbot_preset() {
            let rec = Butler::new()
                .recommend_prompt_fragments("Build a conversation assistant", &empty_report());
            assert_eq!(rec.preset, PromptPreset::ToolUseChatbot);
        }

        #[test]
        fn fallback_picks_code_developer_for_rust_project() {
            let mut report = empty_report();
            report.project_type = Some(ProjectType::Rust);
            let rec = Butler::new().recommend_prompt_fragments("just do something", &report);
            assert_eq!(rec.preset, PromptPreset::CodeDeveloper);
            assert!(rec.justification.contains("code project"));
        }

        #[test]
        fn fallback_picks_tool_use_chatbot_when_no_signals() {
            let rec = Butler::new().recommend_prompt_fragments("???", &empty_report());
            assert_eq!(rec.preset, PromptPreset::ToolUseChatbot);
        }

        #[test]
        fn rust_project_with_vcs_overlays_extras() {
            let rec = Butler::new()
                .recommend_prompt_fragments("help me refactor this code", &rust_report_with_vcs());
            assert_eq!(rec.preset, PromptPreset::CodeDeveloper);
            // CodeDeveloper preset may already include some of these — we only
            // care that we don't double-add and that the extras list has the
            // expected shell notes at minimum.
            assert!(rec.extra_fragment_keys.contains(&"windows_shell_note"));
            assert!(rec.extra_fragment_keys.contains(&"unix_shell_note"));
        }

        #[test]
        fn justification_is_non_empty_and_mentions_preset() {
            let rec =
                Butler::new().recommend_prompt_fragments("let's code something", &empty_report());
            assert!(!rec.justification.is_empty());
            assert!(rec.justification.contains("CodeDeveloper"));
        }

        #[test]
        fn extras_dedup_against_preset_contents() {
            // CodeDeveloper preset already carries git_commit_conventions and
            // rust_idioms, so asking with a Rust+git environment should NOT
            // re-add them as extras.
            let rec =
                Butler::new().recommend_prompt_fragments("fix a bug", &rust_report_with_vcs());
            assert_eq!(rec.preset, PromptPreset::CodeDeveloper);
            assert!(!rec.extra_fragment_keys.contains(&"git_commit_conventions"));
            assert!(!rec.extra_fragment_keys.contains(&"rust_idioms"));
        }
    }

    #[test]
    fn model_runtime_hint_flags_bonsai_as_fork_required() {
        let butler = Butler::new();
        let hint = butler
            .model_runtime_hint("prism-ml/Bonsai-8B-gguf")
            .expect("bonsai should produce a hint");
        assert!(hint.requires_fork);
        assert_eq!(hint.required_runtime, RuntimeKind::LlamaCpp);
        assert!(hint.fork_repo.as_deref().unwrap().contains("PrismML-Eng"));
        assert!(hint.model_family.contains("Bonsai"));
    }

    #[test]
    fn model_runtime_hint_distinguishes_ternary_bonsai() {
        let butler = Butler::new();
        let hint = butler
            .model_runtime_hint("Ternary-Bonsai-4B-gguf")
            .expect("ternary bonsai should produce a hint");
        assert!(hint.model_family.contains("Ternary"));
        assert!(hint.requires_fork);
    }

    #[test]
    fn model_runtime_hint_returns_none_for_mainline_models() {
        let butler = Butler::new();
        assert!(butler.model_runtime_hint("llama-3-8b").is_none());
        assert!(butler.model_runtime_hint("qwen2.5-coder-7b").is_none());
        assert!(butler.model_runtime_hint("gemma3:12b").is_none());
    }

    #[test]
    fn model_runtime_hint_is_case_insensitive() {
        let butler = Butler::new();
        assert!(butler.model_runtime_hint("BONSAI-8B").is_some());
        assert!(butler.model_runtime_hint("bonsai-8b").is_some());
    }
}
