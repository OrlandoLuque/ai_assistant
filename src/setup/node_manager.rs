// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! Node lifecycle management: start, stop, and status checks.
//!
//! Manages the ai_assistant server process, supporting both foreground and
//! background (daemon) modes.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use crate::http_client::{HttpClient, HttpRequest, UreqClient};

/// Information about a running (or stopped) node.
#[derive(Debug, Clone)]
pub struct NodeInfo {
    /// Whether the node process is currently running.
    pub running: bool,
    /// Process ID (0 if not running).
    pub pid: u32,
    /// Port of the server, or the one it uses by default if it is not running.
    pub port: u16,
    /// Seconds since `start_node` launched it (0 if not running, or launched by
    /// something else).
    pub uptime_secs: u64,
    /// What `/health` said: "ok (3ms)", "HTTP 503", "starting", "unreachable"…
    pub health: String,
}

/// PID file location within the config directory: the process and its port.
const PID_FILENAME: &str = "ai_assistant.pid";

/// What a server launched in the background writes.
const LOG_FILENAME: &str = "ai_assistant_server.log";

const SERVER_NAME: &str = "ai_assistant_server";

/// How long a server has to answer before `start_node` says that it does not.
const START_PATIENCE: Duration = Duration::from_secs(20);

fn default_port() -> u16 {
    crate::server::ServerConfig::default().port
}

/// The arguments of the server for this file, and the port it will listen on.
///
/// A configuration of the library goes in `--assistant-config`. A JSON file that
/// is not one is taken for the configuration of the server, which has the port.
fn server_args(config_path: &Path) -> Result<(Vec<String>, u16), String> {
    let path = config_path.display().to_string();
    if !config_path.exists() {
        if config_path == crate::config_file::default_config_path() {
            return Ok((Vec::new(), default_port()));
        }
        return Err(format!("{path} does not exist"));
    }
    let error = match crate::config_file::ConfigFile::load(config_path) {
        Ok(_) => return Ok((vec!["--assistant-config".into(), path], default_port())),
        Err(error) => error,
    };
    let server: Option<crate::server::ServerConfig> = std::fs::read_to_string(config_path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok());
    match server {
        Some(server) => Ok((vec!["--config".into(), path], server.port)),
        None => Err(format!("{path} cannot be used: {error}")),
    }
}

/// Start the ai_assistant server node.
///
/// If `foreground` is true, it waits until the server ends. If false, the server
/// stays in the background, and this is an error if it ends or does not answer:
/// what it wrote is in the error and in a log next to the configuration.
pub fn start_node(config_path: &Path, foreground: bool) -> Result<String, String> {
    // Determine the binary path (same directory as the current executable)
    let current_exe =
        std::env::current_exe().map_err(|e| format!("Cannot determine executable path: {}", e))?;
    let exe_dir = current_exe.parent().unwrap_or(Path::new("."));

    let server_bin = if cfg!(target_os = "windows") {
        exe_dir.join("ai_assistant_server.exe")
    } else {
        exe_dir.join("ai_assistant_server")
    };

    if !server_bin.exists() {
        return Err(format!(
            "Server binary not found at {}. Build it with: cargo build --bin ai_assistant_server --features full",
            server_bin.display()
        ));
    }

    let (args, port) = server_args(config_path)?;

    if foreground {
        // Run in foreground — blocks until the server exits
        let status = Command::new(&server_bin)
            .args(&args)
            .status()
            .map_err(|e| format!("Failed to start server: {}", e))?;

        if status.success() {
            Ok("Server exited normally".to_string())
        } else {
            Err(format!("Server exited with status: {}", status))
        }
    } else {
        let before = node_status()?;
        if before.running {
            return Err(format!(
                "There is a server already (PID: {}, port: {})",
                before.pid, before.port
            ));
        }
        let dir = default_config_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("Cannot create {}: {}", dir.display(), e))?;
        let log_path = dir.join(LOG_FILENAME);
        let log = std::fs::File::create(&log_path)
            .map_err(|e| format!("Cannot write {}: {}", log_path.display(), e))?;
        let errors = log
            .try_clone()
            .map_err(|e| format!("Cannot write {}: {}", log_path.display(), e))?;

        let mut command = Command::new(&server_bin);
        command.args(&args).stdout(log).stderr(errors);
        command.stdin(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
            keep_our_output();
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("Failed to spawn server: {}", e))?;
        let pid = child.id();

        // Without it nothing could stop the server later
        let pid_path = dir.join(PID_FILENAME);
        if let Err(e) = std::fs::write(&pid_path, format!("{pid} {port}")) {
            let _ = child.kill();
            return Err(format!("Cannot write {}: {}", pid_path.display(), e));
        }

        let answers = || health_of(&UreqClient, port).is_some_and(|health| health.ours);
        let ended = || match child.try_wait() {
            Ok(None) => None,
            Ok(Some(status)) => Some(status.to_string()),
            Err(e) => Some(e.to_string()),
        };
        match wait_for_the_start(ended, answers, START_PATIENCE) {
            Start::Answers => Ok(format!("Server started (PID: {pid}, port: {port})")),
            Start::Ended(status) => {
                let _ = std::fs::remove_file(&pid_path);
                let said = std::fs::read_to_string(&log_path).unwrap_or_default();
                Err(format!("The server ended ({status}): {}", last_lines(&said, 5)))
            }
            Start::Silent => Err(format!(
                "The server runs (PID: {pid}) and does not answer on port {port} after {} s. It writes in {}",
                START_PATIENCE.as_secs(),
                log_path.display()
            )),
        }
    }
}

/// Keep the input and the outputs of this program out of the ones it launches from
/// here on. Windows gives a child every handle that can be inherited, not only the
/// three it is launched with: the server kept the output of `ai_setup start`, and
/// who read it through a pipe waited until the server ended.
#[cfg(windows)]
fn keep_our_output() {
    extern "system" {
        fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
        fn SetHandleInformation(handle: *mut std::ffi::c_void, mask: u32, flags: u32) -> i32;
    }
    const HANDLE_FLAG_INHERIT: u32 = 1;
    // STD_INPUT_HANDLE, STD_OUTPUT_HANDLE and STD_ERROR_HANDLE
    for which in [-10i32, -11, -12] {
        // SAFETY: both take plain values and keep nothing. A handle that is missing or
        // not valid makes the second one fail, and then there is nothing to keep.
        unsafe {
            SetHandleInformation(GetStdHandle(which as u32), HANDLE_FLAG_INHERIT, 0);
        }
    }
}

/// How a server that has just been launched is doing.
#[derive(Debug, PartialEq)]
enum Start {
    Answers,
    Ended(String),
    Silent,
}

fn wait_for_the_start(
    mut ended: impl FnMut() -> Option<String>,
    mut answers: impl FnMut() -> bool,
    patience: Duration,
) -> Start {
    let start = Instant::now();
    loop {
        // First: another program could be the one that answers on the port
        if let Some(status) = ended() {
            return Start::Ended(status);
        }
        if answers() {
            return Start::Answers;
        }
        if start.elapsed() >= patience {
            return Start::Silent;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn last_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// Stop the ai_assistant server node.
///
/// Ends the process of the PID file, if it is a server, and waits until it is
/// gone. The number of a server that ended can be of another program by now: that
/// one is left alone, and it is an error.
pub fn stop_node() -> Result<(), String> {
    let pid_path = default_config_dir().join(PID_FILENAME);
    let (pid, _) = read_pid(&pid_path)?;
    if !is_the_server(pid) {
        let _ = std::fs::remove_file(&pid_path);
        return Err(format!(
            "Nothing was stopped: the server of the PID file ({pid}) is not running"
        ));
    }
    kill_process(pid)?;
    let start = Instant::now();
    while is_the_server(pid) {
        if start.elapsed() > Duration::from_secs(10) {
            return Err(format!("Process {pid} was told to end and is still there"));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    let _ = std::fs::remove_file(&pid_path);
    Ok(())
}

/// Check the status of the ai_assistant server node.
pub fn node_status() -> Result<NodeInfo, String> {
    let pid_path = default_config_dir().join(PID_FILENAME);
    let launched = read_pid(&pid_path)
        .ok()
        .filter(|(pid, _)| is_the_server(*pid));
    let age = std::fs::metadata(&pid_path)
        .and_then(|file| file.modified())
        .ok()
        .and_then(|time| time.elapsed().ok());
    Ok(status_of(&UreqClient, launched, age.unwrap_or_default()))
}

/// The status, from the process that `start_node` launched, if it is alive, and
/// from what answers on its port.
fn status_of(client: &dyn HttpClient, launched: Option<(u32, u16)>, age: Duration) -> NodeInfo {
    let port = launched.map_or_else(default_port, |(_, port)| port);
    let answer = health_of(client, port);
    let ours = answer.as_ref().is_some_and(|answer| answer.ours);
    let health = match (answer, launched) {
        (Some(answer), _) => answer.text,
        (None, Some(_)) => "starting".to_string(),
        (None, None) => "unreachable".to_string(),
    };
    NodeInfo {
        running: ours || launched.is_some(),
        pid: launched.map_or(0, |(pid, _)| pid),
        port,
        uptime_secs: launched.map_or(0, |_| age.as_secs()),
        health,
    }
}

struct Health {
    text: String,
    /// It is a server of this library, and not another program on that port.
    ours: bool,
}

/// What answers on the port, or none if nothing does.
fn health_of(client: &dyn HttpClient, port: u16) -> Option<Health> {
    let url = format!("http://127.0.0.1:{port}/health");
    let start = Instant::now();
    let response = client
        .send(&HttpRequest::get(&url).timeout(Duration::from_secs(2)))
        .ok()?;
    let said: serde_json::Value = serde_json::from_slice(&response.body).unwrap_or_default();
    let ours = said["status"].is_string();
    let text = match response.status {
        _ if !ours => format!("another program answers on port {port}"),
        200 => format!("ok ({}ms)", start.elapsed().as_millis()),
        status => format!("HTTP {status}"),
    };
    Some(Health { text, ours })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Where the configuration is.
fn default_config_dir() -> PathBuf {
    crate::config_file::default_config_path()
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

/// The process and the port of a PID file. An old one has no port.
fn read_pid(path: &Path) -> Result<(u32, u16), String> {
    let content = std::fs::read_to_string(path)
        .map_err(|_| "No PID file found. Server may not be running.".to_string())?;
    let mut parts = content.split_whitespace();
    let pid = parts.next().unwrap_or_default().parse::<u32>();
    let pid = pid.map_err(|e| format!("Invalid PID in {}: {}", path.display(), e))?;
    let port = parts.next().and_then(|port| port.parse().ok());
    Ok((pid, port.unwrap_or_else(default_port)))
}

fn kill_process(pid: u32) -> Result<(), String> {
    let pid_text = pid.to_string();
    #[cfg(target_os = "windows")]
    let output = Command::new("taskkill")
        .args(["/PID", &pid_text, "/F"])
        .output();
    #[cfg(not(target_os = "windows"))]
    let output = Command::new("kill").arg(&pid_text).output();
    let output = output.map_err(|e| format!("Failed to kill process {pid}: {e}"))?;
    if output.status.success() {
        return Ok(());
    }
    let why = String::from_utf8_lossy(&output.stderr);
    Err(format!("Failed to kill process {pid}: {}", why.trim()))
}

/// Whether there is a process with this number and it is the server.
fn is_the_server(pid: u32) -> bool {
    let pid_text = pid.to_string();
    #[cfg(target_os = "windows")]
    let output = Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid_text}"), "/NH", "/FO", "CSV"])
        .output();
    #[cfg(not(target_os = "windows"))]
    let output = Command::new("ps")
        .args(["-p", &pid_text, "-o", "args="])
        .output();
    output.is_ok_and(|output| String::from_utf8_lossy(&output.stdout).contains(SERVER_NAME))
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use crate::http_client::CannedHttpClient;

    fn temp(name: &str, text: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("node_{}_{name}", uuid::Uuid::new_v4()));
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn each_kind_of_file_goes_to_the_server_in_its_own_flag() {
        let ours = temp("a.toml", "[provider]\ntype = \"ollama\"\n");
        let (args, port) = server_args(&ours).unwrap();
        assert_eq!(args[0], "--assistant-config");
        assert_eq!(port, 8090);
        let server = temp("b.json", r#"{"port": 4000}"#);
        let (args, port) = server_args(&server).unwrap();
        assert_eq!(args, ["--config".to_string(), server.display().to_string()]);
        assert_eq!(port, 4000);
        let broken = temp("c.toml", "[provider]\ntype = \"olama\"\nmodl = 1\n");
        assert!(server_args(&broken).unwrap_err().contains("modl"));
        for path in [ours, server, broken] {
            let _ = std::fs::remove_file(&path);
            assert!(server_args(&path).unwrap_err().contains("does not exist"));
        }
    }

    #[test]
    fn a_server_that_ends_has_not_started() {
        let now = Duration::ZERO;
        let ended = wait_for_the_start(|| Some("exit code: 1".into()), || true, now);
        assert_eq!(ended, Start::Ended("exit code: 1".into()));
        assert_eq!(wait_for_the_start(|| None, || false, now), Start::Silent);
        let mut asked = 0;
        let third = || {
            asked += 1;
            asked == 3
        };
        let answers = wait_for_the_start(|| None, third, Duration::from_secs(30));
        assert_eq!(answers, Start::Answers);
        assert_eq!(last_lines("a\nb\n\nc\n", 2), "b\nc");
        assert_eq!(last_lines("", 2), "");
    }

    #[test]
    fn the_status_is_of_the_server_and_not_of_whatever_answers() {
        let ours = CannedHttpClient::new(200, r#"{"status":"ok"}"#);
        let info = status_of(&ours, Some((7, 4000)), Duration::from_secs(90));
        assert!(ours.seen().url.contains(":4000/health"));
        assert!(info.running && info.health.starts_with("ok"));
        assert_eq!((info.pid, info.port, info.uptime_secs), (7, 4000, 90));

        // Launched by somebody else
        let info = status_of(&ours, None, Duration::from_secs(90));
        assert!(info.running);
        assert_eq!((info.pid, info.port, info.uptime_secs), (0, 8090, 0));

        let busy = CannedHttpClient::new(503, r#"{"status":"draining"}"#);
        let info = status_of(&busy, None, Duration::ZERO);
        assert_eq!((info.running, info.health.as_str()), (true, "HTTP 503"));

        let other = CannedHttpClient::new(200, "<html>a router</html>");
        let info = status_of(&other, None, Duration::ZERO);
        assert!(!info.running);
        assert!(info.health.contains("another program"));
    }

    #[test]
    fn a_pid_file_has_the_process_and_the_port() {
        let new = temp("new.pid", "123 4000");
        assert_eq!(read_pid(&new), Ok((123, 4000)));
        let old = temp("old.pid", "123");
        assert_eq!(read_pid(&old), Ok((123, 8090)));
        let bad = temp("bad.pid", "");
        assert!(read_pid(&bad).unwrap_err().contains("Invalid PID"));
        for path in [new, old, bad] {
            let _ = std::fs::remove_file(path);
        }
        // This process exists, and it is not a server
        assert!(!is_the_server(std::process::id()));
    }

    #[test]
    fn test_default_config_dir_is_not_empty() {
        let dir = default_config_dir();
        // On any platform, this should produce a non-empty path
        assert!(!dir.as_os_str().is_empty());
    }
}
