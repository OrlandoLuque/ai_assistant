//! Container Backend Abstraction (Block C)
//!
//! Defines a common trait `ContainerBackend` and shared types
//! that unify `container_tools::ContainerExecutor` (Docker CLI)
//! and `container_executor::ContainerExecutor` (Bollard API).

use std::collections::HashMap;
use std::time::Duration;

/// Errors from container operations.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BackendError {
    /// Docker daemon not available.
    NotAvailable(String),
    /// Requested image not found.
    ImageNotFound(String),
    /// Requested container not found.
    ContainerNotFound(String),
    /// Operation failed with a message.
    OperationFailed(String),
    /// Operation timed out.
    Timeout,
    /// Policy violation (e.g., disallowed mount).
    PolicyViolation(String),
    /// I/O error.
    Io(String),
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAvailable(msg) => write!(f, "Docker not available: {}", msg),
            Self::ImageNotFound(img) => write!(f, "Image not found: {}", img),
            Self::ContainerNotFound(id) => write!(f, "Container not found: {}", id),
            Self::OperationFailed(msg) => write!(f, "Operation failed: {}", msg),
            Self::Timeout => write!(f, "Operation timed out"),
            Self::PolicyViolation(msg) => write!(f, "Policy violation: {}", msg),
            Self::Io(msg) => write!(f, "I/O error: {}", msg),
        }
    }
}

impl std::error::Error for BackendError {}

impl Default for BackendError {
    fn default() -> Self {
        Self::OperationFailed("unknown error".to_string())
    }
}

/// Options for creating a container.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct BackendCreateOptions {
    /// Environment variables (key → value).
    pub env_vars: HashMap<String, String>,
    /// Port mappings (host_port → container_port).
    pub ports: Vec<(u16, u16)>,
    /// Bind mounts ("host_path:container_path").
    pub bind_mounts: Vec<String>,
    /// Working directory inside the container.
    pub working_dir: Option<String>,
    /// Command to run.
    pub cmd: Option<Vec<String>>,
    /// Memory limit in bytes (0 = unlimited).
    pub memory_limit: u64,
    /// CPU quota (0 = unlimited).
    pub cpu_quota: i64,
    /// Labels for the container.
    pub labels: HashMap<String, String>,
}

/// Result of executing a command inside a container.
#[derive(Debug, Clone)]
pub struct BackendExecResult {
    /// Standard output.
    pub stdout: String,
    /// Standard error.
    pub stderr: String,
    /// Process exit code.
    pub exit_code: i64,
    /// Wall-clock duration.
    pub duration: Duration,
    /// Whether the command timed out.
    pub timed_out: bool,
}

impl BackendExecResult {
    /// Whether the command exited successfully (code 0, no timeout).
    pub fn success(&self) -> bool {
        self.exit_code == 0 && !self.timed_out
    }

    /// Combined stdout + stderr.
    pub fn combined_output(&self) -> String {
        if self.stderr.is_empty() {
            self.stdout.clone()
        } else if self.stdout.is_empty() {
            self.stderr.clone()
        } else {
            format!("{}\n{}", self.stdout, self.stderr)
        }
    }
}

/// Summary of a container's state.
#[derive(Debug, Clone)]
pub struct BackendContainerInfo {
    /// Container ID.
    pub id: String,
    /// Container name.
    pub name: String,
    /// Image used.
    pub image: String,
    /// Current status description.
    pub status: String,
}

/// Trait for container backends.
///
/// Both the Docker CLI backend (`container_tools`) and the Bollard API
/// backend (`container_executor`) implement this trait, providing a
/// unified interface for container lifecycle operations.
pub trait ContainerBackend {
    /// Check whether the container runtime is available.
    fn is_available(&self) -> Result<bool, BackendError>;

    /// Create a container from an image. Returns the container ID.
    fn create(
        &mut self,
        image: &str,
        name: Option<&str>,
        options: &BackendCreateOptions,
    ) -> Result<String, BackendError>;

    /// Start a created container.
    fn start(&mut self, container_id: &str) -> Result<(), BackendError>;

    /// Stop a running container.
    fn stop(&mut self, container_id: &str, timeout_secs: u64) -> Result<(), BackendError>;

    /// Remove a container (optionally force-remove running containers).
    fn remove(&mut self, container_id: &str, force: bool) -> Result<(), BackendError>;

    /// Execute a command inside a running container.
    fn exec(
        &self,
        container_id: &str,
        cmd: &[&str],
        timeout: Duration,
    ) -> Result<BackendExecResult, BackendError>;

    /// Get recent logs from a container.
    fn logs(&self, container_id: &str, tail: u64) -> Result<String, BackendError>;

    /// List known containers.
    fn list(&self) -> Result<Vec<BackendContainerInfo>, BackendError>;
}

/// Whether `host_path` may be mounted into a container: only under one of
/// `allowed`, and an empty list allows nothing.
///
/// The error says why, for the caller to pass on.
pub(crate) fn check_bind_mount(
    host_path: &str,
    allowed: &[std::path::PathBuf],
) -> Result<(), String> {
    const DANGEROUS_MOUNTS: &[&str] = &[
        "/", "/etc", "/var", "/home", "/root", "/proc", "/sys", "/dev",
    ];
    let normalized = host_path.replace('\\', "/");
    // `trim_end_matches` leaves "" for the root itself.
    let trimmed = match normalized.trim_end_matches('/') {
        "" if !normalized.is_empty() => "/",
        t => t,
    };
    let path = std::path::Path::new(host_path);
    if DANGEROUS_MOUNTS.contains(&trimmed) || path.is_absolute() && path.parent().is_none() {
        return Err(format!(
            "Bind mount to dangerous host path '{host_path}' is not allowed"
        ));
    }
    if !path.is_absolute() {
        // A bare name is a Docker volume, maybe another application's.
        return Err(format!(
            "Bind mount '{host_path}' is not an absolute host path"
        ));
    }
    if normalized.split('/').any(|part| part == "..") {
        // Docker resolves it after this check has read it literally.
        return Err(format!("Bind mount host path '{host_path}' contains '..'"));
    }
    let resolved = resolve_existing(path);
    let ok = allowed.iter().any(|prefix| {
        // An empty prefix would match every path.
        !prefix.as_os_str().is_empty() && resolved.starts_with(resolve_existing(prefix))
    });
    if ok {
        Ok(())
    } else {
        Err(format!(
            "Bind mount host path '{host_path}' is not in allowed prefixes \
             (`allowed_bind_mount_prefixes` has {})",
            allowed.len()
        ))
    }
}

/// `path` with its symlinks resolved as far as it exists.
///
/// `canonicalize` fails on a path that is not there yet, and falling back to
/// the literal path let a link inside an allowed folder lead out of it as long
/// as the last component was new --- Docker creates it on the other side.
fn resolve_existing(path: &std::path::Path) -> std::path::PathBuf {
    let mut tail = Vec::new();
    let mut current = path;
    loop {
        if let Ok(real) = std::fs::canonicalize(current) {
            return tail.iter().rev().fold(real, |acc, part| acc.join(part));
        }
        match (current.parent(), current.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                current = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of this test's own, which exists.
    fn own_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ai_bind_{tag}_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn an_empty_allow_list_mounts_nothing() {
        let dir = own_dir("empty");
        let path = dir.to_string_lossy().into_owned();
        assert!(check_bind_mount(&path, &[]).is_err());
        // An empty prefix is not a way of saying "everything".
        assert!(check_bind_mount(&path, &[std::path::PathBuf::new()]).is_err());
        assert_eq!(check_bind_mount(&path, std::slice::from_ref(&dir)), Ok(()));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_mount_stays_under_its_prefix() {
        let dir = own_dir("prefix");
        let inside = dir.join("shared");
        std::fs::create_dir_all(&inside).expect("inside");
        let allowed = [inside.clone()];
        let ok = |p: &std::path::Path| check_bind_mount(&p.to_string_lossy(), &allowed);
        assert_eq!(ok(&inside.join("not_there_yet")), Ok(()));
        assert!(ok(&dir).is_err(), "the parent of an allowed folder");
        assert!(
            ok(&dir.join("shared_too")).is_err(),
            "a name that starts the same"
        );
        // `new` does not exist, so nothing resolves the `..` before Docker does.
        let climb = inside.join("new").join("..").join("..").join("secret");
        let err = ok(&climb).unwrap_err();
        // The reason, not just the path, which has the dots in it already. On Unix
        // this check is the only one that stops it.
        assert!(err.contains("contains '..'"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_volume_name_and_a_disk_root_are_not_mounts_to_allow() {
        let everywhere = [std::path::PathBuf::from(if cfg!(windows) {
            "C:\\"
        } else {
            "/"
        })];
        for path in ["postgres_data", "./here", "", "/", "/etc", "/etc/", "/home"] {
            assert!(check_bind_mount(path, &everywhere).is_err(), "{path:?}");
        }
        assert!(check_bind_mount(&everywhere[0].to_string_lossy(), &everywhere).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_of_an_allowed_folder_is_followed_before_deciding() {
        let dir = own_dir("link");
        let (inside, outside) = (dir.join("in"), dir.join("out"));
        std::fs::create_dir_all(&inside).expect("in");
        std::fs::create_dir_all(&outside).expect("out");
        std::os::unix::fs::symlink(&outside, inside.join("link")).expect("link");
        for tail in ["link", "link/new"] {
            let path = inside.join(tail);
            assert!(
                check_bind_mount(&path.to_string_lossy(), std::slice::from_ref(&inside)).is_err(),
                "{tail}"
            );
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn test_backend_exec_result_success() {
        let result = BackendExecResult {
            stdout: "hello".to_string(),
            stderr: String::new(),
            exit_code: 0,
            duration: Duration::from_millis(100),
            timed_out: false,
        };
        assert!(result.success());
        assert_eq!(result.combined_output(), "hello");
    }

    #[test]
    fn test_backend_exec_result_failure() {
        let result = BackendExecResult {
            stdout: String::new(),
            stderr: "error".to_string(),
            exit_code: 1,
            duration: Duration::from_millis(50),
            timed_out: false,
        };
        assert!(!result.success());
    }

    #[test]
    fn test_backend_exec_result_timeout() {
        let result = BackendExecResult {
            stdout: String::new(),
            stderr: String::new(),
            exit_code: 0,
            duration: Duration::from_secs(30),
            timed_out: true,
        };
        assert!(!result.success());
    }

    #[test]
    fn test_backend_create_options_default() {
        let opts = BackendCreateOptions::default();
        assert!(opts.env_vars.is_empty());
        assert!(opts.ports.is_empty());
        assert!(opts.cmd.is_none());
        assert_eq!(opts.memory_limit, 0);
    }

    #[test]
    fn test_backend_error_display() {
        let err = BackendError::Timeout;
        assert_eq!(err.to_string(), "Operation timed out");

        let err = BackendError::ImageNotFound("alpine:latest".to_string());
        assert!(err.to_string().contains("alpine:latest"));
    }
}
