//! OS tools — filesystem, shell, git, and network tools for the ToolRegistry
//!
//! Provides system-level tools that autonomous agents can use, with each
//! tool call validated through the sandbox before execution.

use crate::agent_sandbox::SandboxValidator;
use crate::http_client::{HttpClient, HttpRequest, UreqClient};
use crate::unified_tools::{
    ParamSchema, ToolBuilder, ToolCall, ToolDef, ToolError, ToolHandler, ToolOutput, ToolRegistry,
};
use std::fs;
use std::io::Read as IoRead;
use std::sync::{Arc, RwLock};

// ============================================================================
// Registration
// ============================================================================

/// Register all OS tools into a ToolRegistry with sandbox validation.
pub fn register_os_tools(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    // Filesystem
    register_read_file(registry, Arc::clone(&sandbox));
    register_write_file(registry, Arc::clone(&sandbox));
    register_list_dir(registry, Arc::clone(&sandbox));
    register_create_dir(registry, Arc::clone(&sandbox));
    register_delete_file(registry, Arc::clone(&sandbox));
    register_file_info(registry, Arc::clone(&sandbox));

    // Shell
    register_run_command(registry, Arc::clone(&sandbox));

    // Git
    register_git_status(registry, Arc::clone(&sandbox));
    register_git_diff(registry, Arc::clone(&sandbox));
    register_git_log(registry, Arc::clone(&sandbox));

    // Network
    register_http_get(registry, Arc::clone(&sandbox));
}

/// The tools of a program that runs one because its user names it: the built-in
/// ones and the ones of this module, inside `dir`. What the policy leaves for
/// somebody to approve is refused, and so is the network.
pub fn tools_for_dir(dir: &std::path::Path) -> ToolRegistry {
    let policy = crate::agent_policy::AgentPolicyBuilder::new()
        .working_directory(dir)
        .internet(crate::agent_policy::InternetMode::Disabled)
        .build();
    let mut registry = ToolRegistry::with_builtins();
    register_os_tools(
        &mut registry,
        Arc::new(RwLock::new(SandboxValidator::new(policy))),
    );
    registry
}

/// Run the tool `name` of [`tools_for_dir`] with `arguments`, a JSON object.
///
/// # Errors
///
/// If there is no such tool, the arguments are not its own, the policy refuses
/// it, or it fails.
pub fn run_tool_in_dir(
    dir: &std::path::Path,
    name: &str,
    arguments: &serde_json::Value,
) -> Result<String, String> {
    let arguments = match arguments {
        serde_json::Value::Null => std::collections::HashMap::new(),
        serde_json::Value::Object(map) => map.clone().into_iter().collect(),
        _ => return Err("the arguments of a tool are a JSON object".to_string()),
    };
    let registry = tools_for_dir(dir);
    if registry.get(name).is_none() {
        let mut names: Vec<_> = registry.list().iter().map(|t| t.name.clone()).collect();
        names.sort();
        return Err(format!("no tool '{name}': there are {}", names.join(", ")));
    }
    registry
        .execute(&ToolCall::new(name, arguments))
        .map(|output| output.content)
        .map_err(|e| e.to_string())
}

// ============================================================================
// Filesystem Tools
// ============================================================================

/// `path` as the policy places it: relative to its working directory, if any.
fn placed(sandbox: &RwLock<SandboxValidator>, path: &str) -> Result<String, ToolError> {
    let guard = sandbox
        .read()
        .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?;
    let path = guard.policy().resolve_path(std::path::Path::new(path));
    Ok(path.to_string_lossy().into_owned())
}

/// Give a command the policy's working directory and environment variables.
fn in_policy_environment(
    sandbox: &RwLock<SandboxValidator>,
    command: &mut std::process::Command,
) -> Result<(), ToolError> {
    let guard = sandbox
        .read()
        .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?;
    let policy = guard.policy();
    command.envs(&policy.env_vars);
    if let Some(dir) = &policy.working_directory {
        command.current_dir(dir);
    }
    Ok(())
}

fn register_read_file(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("read_file", "Read the contents of a file")
        .param(ParamSchema::string("path", "Absolute path to the file"))
        .category("filesystem")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let path = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
        let path = placed(&sandbox, path)?;
        let path = path.as_str();

        sandbox
            .write()
            .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
            .validate_file_read(path)
            .map_err(|e| ToolError::ExecutionFailed(e.message))?;

        let content = fs::read_to_string(path)
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to read {}: {}", path, e)))?;
        Ok(ToolOutput::text(content))
    });

    registry.register(def, handler);
}

fn register_write_file(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("write_file", "Write content to a file")
        .param(ParamSchema::string("path", "Absolute path to the file"))
        .param(ParamSchema::string("content", "Content to write"))
        .category("filesystem")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let path = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
        let path = placed(&sandbox, path)?;
        let path = path.as_str();
        let content = call
            .arguments
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("content".into()))?;

        sandbox
            .write()
            .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
            .validate_file_write(path)
            .map_err(|e| ToolError::ExecutionFailed(e.message))?;

        fs::write(path, content)
            .map_err(|e| ToolError::ExecutionFailed(format!("Failed to write {}: {}", path, e)))?;
        Ok(ToolOutput::text(format!(
            "Written {} bytes to {}",
            content.len(),
            path
        )))
    });

    registry.register(def, handler);
}

fn register_list_dir(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("list_dir", "List contents of a directory")
        .param(ParamSchema::string(
            "path",
            "Absolute path to the directory",
        ))
        .category("filesystem")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let path = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
        let path = placed(&sandbox, path)?;
        let path = path.as_str();

        sandbox
            .write()
            .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
            .validate_file_read(path)
            .map_err(|e| ToolError::ExecutionFailed(e.message))?;

        let entries = fs::read_dir(path).map_err(|e| {
            ToolError::ExecutionFailed(format!("Failed to read dir {}: {}", path, e))
        })?;

        let mut lines = Vec::new();
        for entry in entries.flatten() {
            let meta = entry.metadata().ok();
            let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
            let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let name = entry.file_name().to_string_lossy().to_string();
            if is_dir {
                lines.push(format!("  [DIR] {}/", name));
            } else {
                lines.push(format!("  {:>8} {}", format_size(size), name));
            }
        }
        lines.sort();
        Ok(ToolOutput::text(lines.join("\n")))
    });

    registry.register(def, handler);
}

fn register_create_dir(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("create_dir", "Create a directory (and parents)")
        .param(ParamSchema::string(
            "path",
            "Absolute path for the new directory",
        ))
        .category("filesystem")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let path = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
        let path = placed(&sandbox, path)?;
        let path = path.as_str();

        sandbox
            .write()
            .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
            .validate_file_write(path)
            .map_err(|e| ToolError::ExecutionFailed(e.message))?;

        fs::create_dir_all(path).map_err(|e| {
            ToolError::ExecutionFailed(format!("Failed to create dir {}: {}", path, e))
        })?;
        Ok(ToolOutput::text(format!("Created directory: {}", path)))
    });

    registry.register(def, handler);
}

fn register_delete_file(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("delete_file", "Delete a file")
        .param(ParamSchema::string(
            "path",
            "Absolute path to the file to delete",
        ))
        .category("filesystem")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let path_str = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
        let path_str = placed(&sandbox, path_str)?;
        let path_str = path_str.as_str();

        {
            use crate::agent_policy::{ActionDescriptor, ActionType};
            let action = ActionDescriptor::new(ActionType::FileDelete, path_str);
            sandbox
                .write()
                .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
                .validate(&action)
                .map_err(|e| ToolError::ExecutionFailed(e.message))?;
        }

        fs::remove_file(path_str).map_err(|e| {
            ToolError::ExecutionFailed(format!("Failed to delete {}: {}", path_str, e))
        })?;
        Ok(ToolOutput::text(format!("Deleted: {}", path_str)))
    });

    registry.register(def, handler);
}

fn register_file_info(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("file_info", "Get metadata about a file or directory")
        .param(ParamSchema::string("path", "Absolute path"))
        .category("filesystem")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let path_str = call
            .arguments
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
        let path_str = placed(&sandbox, path_str)?;
        let path_str = path_str.as_str();

        sandbox
            .write()
            .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
            .validate_file_read(path_str)
            .map_err(|e| ToolError::ExecutionFailed(e.message))?;

        let meta = fs::metadata(path_str).map_err(|e| {
            ToolError::ExecutionFailed(format!("Failed to stat {}: {}", path_str, e))
        })?;

        let info = format!(
            "Path: {}\nType: {}\nSize: {}\nReadonly: {}",
            path_str,
            if meta.is_dir() {
                "directory"
            } else if meta.is_file() {
                "file"
            } else {
                "other"
            },
            format_size(meta.len()),
            meta.permissions().readonly(),
        );
        Ok(ToolOutput::text(info))
    });

    registry.register(def, handler);
}

// ============================================================================
// Shell Tools
// ============================================================================

/// Characters that enable shell injection when passed to `sh -c` or `cmd /C`.
const SHELL_METACHARACTERS: &[char] = &[
    ';', '|', '&', '$', '`', '(', ')', '>', '<', '{', '}', '\n', '\r',
];

/// Reject commands containing shell metacharacters (prevents injection via `sh -c`).
fn validate_no_shell_metacharacters(cmd: &str) -> Result<(), ToolError> {
    for ch in SHELL_METACHARACTERS {
        if cmd.contains(*ch) {
            return Err(ToolError::ExecutionFailed(format!(
                "Command contains disallowed shell metacharacter '{}'",
                ch
            )));
        }
    }
    Ok(())
}

fn register_run_command(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("run_command", "Execute a command (no shell interpretation)")
        .param(ParamSchema::string(
            "command",
            "The command to execute (program + arguments)",
        ))
        .category("shell")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let cmd = call
            .arguments
            .get("command")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("command".into()))?;

        // Security: reject shell metacharacters before any execution
        validate_no_shell_metacharacters(cmd)?;

        sandbox
            .write()
            .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
            .validate_command(cmd)
            .map_err(|e| ToolError::ExecutionFailed(e.message))?;

        // Split into program + args without invoking a shell
        let parts: Vec<&str> = cmd.split_whitespace().collect();
        if parts.is_empty() {
            return Err(ToolError::ExecutionFailed("Empty command".into()));
        }

        let mut command = std::process::Command::new(parts[0]);
        command.args(&parts[1..]).env_clear(); // Security: don't leak parent env vars (API keys, secrets)
        in_policy_environment(&sandbox, &mut command)?;
        let output = command
            .output()
            .map_err(|e| ToolError::ExecutionFailed(format!("Command failed: {}", e)))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let exit_code = output.status.code().unwrap_or(-1);

        let result = format!(
            "Exit code: {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            exit_code,
            if stdout.is_empty() {
                "(empty)"
            } else {
                stdout.trim()
            },
            if stderr.is_empty() {
                "(empty)"
            } else {
                stderr.trim()
            }
        );
        Ok(ToolOutput::text(result))
    });

    registry.register(def, handler);
}

// ============================================================================
// Git Tools
// ============================================================================

/// The variables of the environment that git keeps.
const GIT_NEEDS: [&str; 14] = [
    "PATH",
    "PATHEXT",
    "HOME",
    "HOMEDRIVE",
    "HOMEPATH",
    "USERPROFILE",
    "APPDATA",
    "PROGRAMDATA",
    "XDG_CONFIG_HOME",
    "SYSTEMROOT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "LANG",
];

/// A git that gets what it needs to find itself and its configuration, and not the keys
/// that are in the environment: a repository can make it run a program (a filter, a
/// hook, `fsmonitor`).
pub(crate) fn git_command() -> std::process::Command {
    let mut command = std::process::Command::new("git");
    command.env_clear();
    command.envs(std::env::vars_os().filter(|(name, _)| {
        let name = name.to_string_lossy().to_uppercase();
        GIT_NEEDS.contains(&name.as_str())
    }));
    command
}

fn run_git(args: &[&str], sandbox: &Arc<RwLock<SandboxValidator>>) -> Result<String, ToolError> {
    let cmd = format!("git {}", args.join(" "));
    sandbox
        .write()
        .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
        .validate_command(&cmd)
        .map_err(|e| ToolError::ExecutionFailed(e.message))?;

    let mut command = git_command();
    command.args(args);
    in_policy_environment(sandbox, &mut command)?;
    let output = command
        .output()
        .map_err(|e| ToolError::ExecutionFailed(format!("git failed: {}", e)))?;

    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();

    if output.status.success() {
        Ok(stdout)
    } else {
        Err(ToolError::ExecutionFailed(format!(
            "git {} failed: {}",
            args.join(" "),
            if stderr.is_empty() { &stdout } else { &stderr }
        )))
    }
}

fn register_git_status(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("git_status", "Show git working tree status")
        .category("git")
        .build();

    let handler: ToolHandler = Arc::new(move |_call: &ToolCall| {
        let output = run_git(&["status", "--short"], &sandbox)?;
        Ok(ToolOutput::text(if output.is_empty() {
            "Clean working tree".to_string()
        } else {
            output
        }))
    });

    registry.register(def, handler);
}

fn register_git_diff(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("git_diff", "Show git diff of changes")
        .category("git")
        .build();

    let handler: ToolHandler = Arc::new(move |_call: &ToolCall| {
        let output = run_git(&["diff"], &sandbox)?;
        Ok(ToolOutput::text(if output.is_empty() {
            "No unstaged changes".to_string()
        } else {
            output
        }))
    });

    registry.register(def, handler);
}

fn register_git_log(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("git_log", "Show recent git commits")
        .category("git")
        .build();

    let handler: ToolHandler = Arc::new(move |_call: &ToolCall| {
        let output = run_git(&["log", "--oneline", "-10"], &sandbox)?;
        Ok(ToolOutput::text(output))
    });

    registry.register(def, handler);
}

// ============================================================================
// Network Tools
// ============================================================================

/// What `http_get` hands back: the status, whichever it is, and up to 1 MB of
/// the page. If there was more, it says so.
fn read_page(
    client: &dyn HttpClient,
    url: &str,
    check: &dyn Fn(&str) -> anyhow::Result<()>,
) -> anyhow::Result<String> {
    const MOST: u64 = 1_000_000;
    let request = HttpRequest::get(url).timeout(std::time::Duration::from_secs(30));
    let page = crate::ssrf::open_checked(client, request, check)?;
    let mut body = Vec::new();
    page.body.take(MOST + 1).read_to_end(&mut body)?;
    let cut = body.len() as u64 > MOST;
    body.truncate(MOST as usize);
    let shown = String::from_utf8_lossy(&body);
    let rest = if cut { "\n\n[cut at 1 MB]" } else { "" };
    Ok(format!("Status: {}\n\n{shown}{rest}", page.status))
}

fn register_http_get(registry: &mut ToolRegistry, sandbox: Arc<RwLock<SandboxValidator>>) {
    let def = ToolBuilder::new("http_get", "Fetch content from a URL via HTTP GET")
        .param(ParamSchema::string("url", "The URL to fetch"))
        .category("network")
        .build();

    let handler: ToolHandler = Arc::new(move |call: &ToolCall| {
        let url = call
            .arguments
            .get("url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MissingParameter("url".into()))?;

        // Asked about the URL and about each one it redirects to.
        //
        // NOTE: This is a best-effort pre-flight check.  It does NOT resolve
        // DNS names to IPs, so a malicious DNS name that resolves to 127.0.0.1
        // (DNS rebinding) can still bypass this guard.  Full protection
        // requires a DNS-resolving proxy or a connect-callback in the HTTP
        // client, which ureq does not currently expose.  The shared
        // `ssrf` normalizer closes the encoded-IP (decimal/hex/octal),
        // `userinfo@host` and bracketed/mapped-IPv6 bypasses.
        let check = |url: &str| {
            if crate::ssrf::is_ssrf_blocked_url(url) {
                anyhow::bail!(
                    "SSRF blocked: requests to private/internal addresses are not allowed"
                );
            }
            let mut sandbox = sandbox
                .write()
                .map_err(|_| anyhow::anyhow!("sandbox lock poisoned"))?;
            sandbox
                .validate_url(url)
                .map_err(|e| anyhow::anyhow!(e.message))
        };
        read_page(&UreqClient, url, &check)
            .map(ToolOutput::text)
            .map_err(|e| ToolError::ExecutionFailed(format!("HTTP GET failed: {e:#}")))
    });

    registry.register(def, handler);
}

// ============================================================================
// Helpers
// ============================================================================

fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{}B", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1}GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

/// Get the list of tool definitions without registering them.
/// Useful for documentation/introspection.
pub fn os_tool_definitions() -> Vec<ToolDef> {
    vec![
        ToolBuilder::new("read_file", "Read the contents of a file")
            .param(ParamSchema::string("path", "Absolute path to the file"))
            .category("filesystem")
            .build(),
        ToolBuilder::new("write_file", "Write content to a file")
            .param(ParamSchema::string("path", "Absolute path to the file"))
            .param(ParamSchema::string("content", "Content to write"))
            .category("filesystem")
            .build(),
        ToolBuilder::new("list_dir", "List contents of a directory")
            .param(ParamSchema::string(
                "path",
                "Absolute path to the directory",
            ))
            .category("filesystem")
            .build(),
        ToolBuilder::new("create_dir", "Create a directory (and parents)")
            .param(ParamSchema::string(
                "path",
                "Absolute path for the new directory",
            ))
            .category("filesystem")
            .build(),
        ToolBuilder::new("delete_file", "Delete a file")
            .param(ParamSchema::string(
                "path",
                "Absolute path to the file to delete",
            ))
            .category("filesystem")
            .build(),
        ToolBuilder::new("file_info", "Get metadata about a file or directory")
            .param(ParamSchema::string("path", "Absolute path"))
            .category("filesystem")
            .build(),
        ToolBuilder::new("run_command", "Execute a shell command")
            .param(ParamSchema::string("command", "The command to execute"))
            .category("shell")
            .build(),
        ToolBuilder::new("git_status", "Show git working tree status")
            .category("git")
            .build(),
        ToolBuilder::new("git_diff", "Show git diff of changes")
            .category("git")
            .build(),
        ToolBuilder::new("git_log", "Show recent git commits")
            .category("git")
            .build(),
        ToolBuilder::new("http_get", "Fetch content from a URL via HTTP GET")
            .param(ParamSchema::string("url", "The URL to fetch"))
            .category("network")
            .build(),
    ]
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    // These tests deliberately use the deprecated `AutoApproveAll` handler: the
    // point is to exercise the policy/sandbox paths without a human in the loop.
    #![allow(deprecated)]
    use super::*;
    use crate::agent_policy::{AgentPolicyBuilder, AutoApproveAll, InternetMode};
    use std::collections::HashMap;

    fn test_sandbox() -> Arc<RwLock<SandboxValidator>> {
        let policy = AgentPolicyBuilder::new()
            .allow_path(std::env::temp_dir())
            .allow_command("git")
            .allow_command("echo")
            .internet(InternetMode::FullAccess)
            .build();
        let handler: Arc<dyn crate::agent_policy::ApprovalHandler> = Arc::new(AutoApproveAll);
        Arc::new(RwLock::new(SandboxValidator::with_approval(
            policy, handler,
        )))
    }

    #[test]
    fn a_tool_named_by_the_user_runs_inside_the_folder() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), "the note").unwrap();
        let run = |name: &str, arguments: serde_json::Value| {
            run_tool_in_dir(dir.path(), name, &arguments)
        };
        let read = run("read_file", serde_json::json!({"path": "note.txt"}));
        assert!(read.unwrap().contains("the note"));
        let length = run("string_length", serde_json::json!({"text": "four"}));
        assert!(length.unwrap().contains('4'));

        let outside = tempfile::tempdir().unwrap();
        let file = outside.path().join("other.txt");
        std::fs::write(&file, "not yours").unwrap();
        assert!(run("read_file", serde_json::json!({"path": file})).is_err());
        assert!(run("http_get", serde_json::json!({"url": "http://127.0.0.1:9"})).is_err());
        let refused = run(
            "http_get",
            serde_json::json!({"url": "http://nobody.invalid/"}),
        );
        let refused = refused.unwrap_err();
        assert!(refused.contains("URL not allowed"), "{refused}");
        assert!(run("nope", serde_json::Value::Null)
            .unwrap_err()
            .contains("read_file"));
        assert!(run("read_file", serde_json::json!("note.txt")).is_err());
    }

    #[test]
    fn test_register_os_tools() {
        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let tools = registry.list();
        assert!(tools.iter().any(|t| t.name == "read_file"));
        assert!(tools.iter().any(|t| t.name == "write_file"));
        assert!(tools.iter().any(|t| t.name == "list_dir"));
        assert!(tools.iter().any(|t| t.name == "create_dir"));
        assert!(tools.iter().any(|t| t.name == "delete_file"));
        assert!(tools.iter().any(|t| t.name == "file_info"));
        assert!(tools.iter().any(|t| t.name == "run_command"));
        assert!(tools.iter().any(|t| t.name == "git_status"));
        assert!(tools.iter().any(|t| t.name == "git_diff"));
        assert!(tools.iter().any(|t| t.name == "git_log"));
        assert!(tools.iter().any(|t| t.name == "http_get"));
    }

    #[test]
    fn test_read_file_tool() {
        let dir = std::env::temp_dir().join("os_tools_test_read");
        let _ = fs::create_dir_all(&dir);
        let file_path = dir.join("test.txt");
        fs::write(&file_path, "hello world").unwrap();

        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "read_file",
            HashMap::from([(
                "path".to_string(),
                serde_json::Value::String(file_path.to_string_lossy().to_string()),
            )]),
        );
        let result = registry.execute(&call).unwrap();
        assert_eq!(result.content, "hello world");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_write_file_tool() {
        let dir = std::env::temp_dir().join("os_tools_test_write");
        let _ = fs::create_dir_all(&dir);
        let file_path = dir.join("output.txt");

        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "write_file",
            HashMap::from([
                (
                    "path".to_string(),
                    serde_json::Value::String(file_path.to_string_lossy().to_string()),
                ),
                (
                    "content".to_string(),
                    serde_json::Value::String("test content".to_string()),
                ),
            ]),
        );
        let result = registry.execute(&call).unwrap();
        assert!(result.content.contains("12 bytes"));

        let content = fs::read_to_string(&file_path).unwrap();
        assert_eq!(content, "test content");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_list_dir_tool() {
        let dir = std::env::temp_dir().join("os_tools_test_list");
        let _ = fs::create_dir_all(&dir);
        fs::write(dir.join("a.txt"), "").unwrap();
        fs::write(dir.join("b.txt"), "").unwrap();

        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "list_dir",
            HashMap::from([(
                "path".to_string(),
                serde_json::Value::String(dir.to_string_lossy().to_string()),
            )]),
        );
        let result = registry.execute(&call).unwrap();
        assert!(result.content.contains("a.txt"));
        assert!(result.content.contains("b.txt"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_create_dir_tool() {
        let dir = std::env::temp_dir()
            .join("os_tools_test_mkdir")
            .join("sub")
            .join("dir");
        let _ = fs::remove_dir_all(std::env::temp_dir().join("os_tools_test_mkdir"));

        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "create_dir",
            HashMap::from([(
                "path".to_string(),
                serde_json::Value::String(dir.to_string_lossy().to_string()),
            )]),
        );
        let result = registry.execute(&call).unwrap();
        assert!(result.content.contains("Created directory"));
        assert!(dir.exists());

        let _ = fs::remove_dir_all(std::env::temp_dir().join("os_tools_test_mkdir"));
    }

    #[test]
    fn test_delete_file_tool() {
        let dir = std::env::temp_dir().join("os_tools_test_delete");
        let _ = fs::create_dir_all(&dir);
        let file = dir.join("to_delete.txt");
        fs::write(&file, "delete me").unwrap();

        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "delete_file",
            HashMap::from([(
                "path".to_string(),
                serde_json::Value::String(file.to_string_lossy().to_string()),
            )]),
        );
        let result = registry.execute(&call).unwrap();
        assert!(result.content.contains("Deleted"));
        assert!(!file.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_file_info_tool() {
        let dir = std::env::temp_dir().join("os_tools_test_info");
        let _ = fs::create_dir_all(&dir);
        fs::write(dir.join("info.txt"), "12345").unwrap();

        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "file_info",
            HashMap::from([(
                "path".to_string(),
                serde_json::Value::String(dir.join("info.txt").to_string_lossy().to_string()),
            )]),
        );
        let result = registry.execute(&call).unwrap();
        assert!(result.content.contains("file"));
        assert!(result.content.contains("5B"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sandbox_denies_unauthorized_path() {
        let policy = AgentPolicyBuilder::new()
            .allow_path(std::env::temp_dir())
            .build();
        let sandbox = Arc::new(RwLock::new(SandboxValidator::new(policy)));
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "read_file",
            HashMap::from([(
                "path".to_string(),
                serde_json::Value::String("/etc/passwd".to_string()),
            )]),
        );
        let result = registry.execute(&call);
        assert!(result.is_err());
    }

    #[test]
    fn test_os_tool_definitions() {
        let defs = os_tool_definitions();
        assert_eq!(defs.len(), 11);
        assert!(defs.iter().any(|d| d.name == "read_file"));
        assert!(defs.iter().any(|d| d.name == "run_command"));
        assert!(defs.iter().any(|d| d.name == "http_get"));
    }

    #[test]
    fn test_format_size() {
        assert_eq!(format_size(100), "100B");
        assert_eq!(format_size(1536), "1.5KB");
        assert_eq!(format_size(2_097_152), "2.0MB");
    }

    #[test]
    fn test_run_command_tool() {
        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        let call = ToolCall::new(
            "run_command",
            HashMap::from([(
                "command".to_string(),
                serde_json::Value::String("echo hello_test".to_string()),
            )]),
        );
        let result = registry.execute(&call).unwrap();
        assert!(result.content.contains("hello_test"));
        assert!(result.content.contains("Exit code: 0"));
    }

    #[test]
    fn a_page_comes_with_its_status_and_says_if_it_was_cut() {
        let server = crate::http_client::MockHttpServer::start();
        let read = |check: &dyn Fn(&str) -> anyhow::Result<()>| {
            read_page(&UreqClient, &server.url(), check)
        };
        server.enqueue_text(404, "no such page");
        assert_eq!(read(&|_| Ok(())).unwrap(), "Status: 404\n\nno such page");
        // Two bytes each, so that the cut falls inside of one.
        server.enqueue_text(200, &format!("a{}", "\u{e9}".repeat(600_000)));
        let page = read(&|_| Ok(())).unwrap();
        assert!(page.ends_with("[cut at 1 MB]"));
        let to = vec![("Location".to_string(), "/inside".to_string())];
        server.enqueue_with_headers(302, to, "");
        let refuse = |url: &str| match url.ends_with("/inside") {
            true => Err(anyhow::anyhow!("not there")),
            false => Ok(()),
        };
        assert!(read(&refuse).is_err());
    }

    /// Wiring regression (audit V188): http_get's SSRF pre-flight must block
    /// the encoded-IP / userinfo / bracketed-IPv6 loopback forms even under
    /// InternetMode::FullAccess (the scenario where this guard is the only
    /// SSRF protection). Each URL points at loopback/metadata, so the guard
    /// returns an error before any network access.
    #[test]
    fn test_http_get_blocks_ssrf_bypasses() {
        let sandbox = test_sandbox();
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);

        for url in [
            "http://127.0.0.1/",
            "http://2130706433/",                  // decimal loopback
            "http://0x7f000001/",                  // hex loopback
            "http://017700000001/",                // octal loopback
            "http://127.1/",                       // short-form loopback
            "http://trusted.com@127.0.0.1/",       // userinfo bypass
            "http://[::1]:9000/",                  // bracketed IPv6 loopback
            "http://2852039166/latest/meta-data/", // decimal 169.254.169.254
            "http://localhost:8080/",
        ] {
            let call = ToolCall::new(
                "http_get",
                HashMap::from([(
                    "url".to_string(),
                    serde_json::Value::String(url.to_string()),
                )]),
            );
            let result = registry.execute(&call);
            assert!(
                result.is_err(),
                "expected SSRF block for {url}, got {result:?}"
            );
        }
    }

    #[test]
    fn the_policy_says_where_an_agent_works_and_with_what_variables() {
        let dir = tempfile::tempdir().expect("temp dir");
        fs::write(dir.path().join("here.txt"), "from the working directory").expect("write");
        let policy = AgentPolicyBuilder::new()
            .working_directory(dir.path())
            .env_var("GIT_CEILING_DIRECTORIES", dir.path().to_string_lossy())
            .env_var("GIT_AUTHOR_NAME", "from the policy")
            .env_var("GIT_AUTHOR_EMAIL", "policy@example.com")
            .allow_command("git")
            .build();
        let sandbox = Arc::new(RwLock::new(SandboxValidator::with_approval(
            policy,
            Arc::new(AutoApproveAll),
        )));
        let mut registry = ToolRegistry::new();
        register_os_tools(&mut registry, sandbox);
        let run = |tool: &str, key: &str, value: &str| {
            registry.execute(&ToolCall::new(
                tool,
                HashMap::from([(key.to_string(), serde_json::json!(value))]),
            ))
        };

        // A relative path is under the working directory, for reading and for
        // writing, and one that climbs out of it is refused.
        assert_eq!(
            run("read_file", "path", "here.txt").expect("read").content,
            "from the working directory"
        );
        run("create_dir", "path", "made").expect("made");
        assert!(dir.path().join("made").is_dir());
        assert!(run("read_file", "path", "../here.txt").is_err());

        // A command starts there, with the policy's variables.
        run("run_command", "command", "git init").expect("git ran");
        assert!(dir.path().join(".git").is_dir());
        let ident = run("run_command", "command", "git var GIT_AUTHOR_IDENT").expect("git ran");
        assert!(
            ident
                .content
                .contains("from the policy <policy@example.com>"),
            "{}",
            ident.content
        );
    }
}
