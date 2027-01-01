use super::*;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ai_assistant::unified_tools::{ToolBuilder, ToolCall, ToolError, ToolOutput, ToolRegistry};
use ai_assistant::{
    AgentPolicyBuilder, AutonomousAgent, AutonomyLevel, LoopMessage, LoopRole, OperationMode,
};

// ─── Agentic coding loop (live model drives tools, execution-verified) ─────────
//
// The library's OWN autonomous agent (AutonomousAgent) is pointed at a real local
// model and given three workspace-scoped tools: write_file, read_file, run_python.
// The model must DRIVE those tools (emit JSON tool calls the agent parses) to
// build or fix a small program. We then verify the ARTIFACT it produced by
// executing it against a checker — success means the model sustained the
// write → run → observe → fix loop, not just that it can emit code.
//
// This is where models actually separate: single-function code-gen saturates at
// 3B (see code_gen_bench), but reliably emitting the tool-call protocol AND
// iterating to a green test is much harder for small models.
//
// Skips unless BOTH a `python` interpreter and the configured backend
// (AI_BENCH_* — see bench_util) are present.

pub(crate) const MAX_ITERS: usize = 6;
const RUN_TIMEOUT: Duration = Duration::from_secs(15);

pub(crate) static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Teaches the exact tool-call protocol `parse_tool_calls` accepts: a bare JSON
/// array of `{"name", "arguments"}` objects, no prose, no markdown fences.
const AGENT_SYSTEM_PROMPT: &str = r#"You are an autonomous coding agent working inside a fixed workspace directory. You get things done by calling tools.

To call tools, reply with ONLY a JSON array (no prose, no ``` fences), each element being {"name": <tool>, "arguments": {<args>}}. Example:
[{"name":"write_file","arguments":{"path":"solution.py","content":"def add(a, b):\n    return a + b\n"}}]

Available tools:
- write_file(path, content): create or overwrite a file. `path` is RELATIVE to the workspace, e.g. "solution.py". `content` is the full file text.
- read_file(path): return the current contents of a file.
- run_python(path): execute a python file; returns its stdout, stderr and exit code.
- list_dir(): list the files currently in the workspace.
- run_command(command): run a whitelisted command (python, python3, pytest) in the workspace.

Rules:
- When you act, output ONLY the JSON array — nothing before or after it, no code fences.
- After writing code, run_python it to confirm it works before you finish.
- Use RELATIVE paths only (no absolute paths, no ".." segments).
- When the task is fully complete and verified, reply with a short plain-text confirmation and NO JSON array."#;

/// The prompt above, or the same with the calls in text.
fn agent_system_prompt() -> String {
    if crate::bench_util::tool_format() == ai_assistant::ToolCallFormat::Json {
        return AGENT_SYSTEM_PROMPT.to_string();
    }
    let (start, rest) = AGENT_SYSTEM_PROMPT
        .split_once("To call tools,")
        .unwrap_or((AGENT_SYSTEM_PROMPT, ""));
    let tools = rest
        .split_once("Available tools:")
        .map_or("", |(_, tools)| tools);
    let text = format!(
        "{start}To call a tool, write these three lines and stop there; the result will be given to you. Example:
Thought: I write the file first.
Action: write_file
Action Input: {{\"path\":\"solution.py\",\"content\":\"def add(a, b):\\n    return a + b\\n\"}}

Available tools:{tools}"
    );
    text.replace(
        "- When you act, output ONLY the JSON array \u{2014} nothing before or after it, no code fences.",
        "- One action each time.",
    )
    .replace(
        "reply with a short plain-text confirmation and NO JSON array.",
        "the action is final_answer and its input a short confirmation.",
    )
}

struct AgenticTask {
    name: &'static str,
    /// Files pre-created in the workspace before the agent runs (path, content).
    seed: &'static [(&'static str, &'static str)],
    /// Instruction handed to the agent.
    prompt: &'static str,
    /// File the agent is expected to end up producing/fixing.
    target: &'static str,
    /// Python appended to the target to verify it (asserts raise → non-zero
    /// exit, so exit 0 == all checks passed).
    checker: &'static str,
}

const TASKS: &[AgenticTask] = &[
    AgenticTask {
        name: "create fizzbuzz",
        seed: &[],
        prompt: "Create a file `solution.py` containing a function `fizzbuzz(n)` that returns \
                 the string 'Fizz' if n is divisible by 3, 'Buzz' if divisible by 5, 'FizzBuzz' \
                 if divisible by both 3 and 5, otherwise str(n). Write the file, then run it to \
                 make sure it imports cleanly.",
        target: "solution.py",
        checker: "assert fizzbuzz(3) == 'Fizz'\n\
                  assert fizzbuzz(5) == 'Buzz'\n\
                  assert fizzbuzz(15) == 'FizzBuzz'\n\
                  assert fizzbuzz(7) == '7'\n",
    },
    AgenticTask {
        name: "fix is_even bug",
        seed: &[(
            "buggy.py",
            "def is_even(n):\n    # BUG: wrong operator\n    return n % 2 == 1\n",
        )],
        prompt: "The file `buggy.py` defines `is_even(n)`, but it is WRONG — it returns True for \
                 ODD numbers. Read the file, fix the bug so `is_even(n)` returns True exactly when \
                 n is even, and save the corrected file at the same path.",
        target: "buggy.py",
        checker: "assert is_even(2) == True\n\
                  assert is_even(4) == True\n\
                  assert is_even(3) == False\n\
                  assert is_even(0) == True\n\
                  assert is_even(7) == False\n",
    },
    AgenticTask {
        name: "bank account class",
        seed: &[],
        prompt: "Create `bank.py` defining a class `BankAccount` whose constructor takes an \
                 optional starting balance (default 0). It has a `balance` attribute, a method \
                 `deposit(self, amount)` that adds to the balance, and `withdraw(self, amount)` \
                 that subtracts from the balance but raises ValueError('insufficient funds') if \
                 amount is greater than the current balance. Write it and run it.",
        target: "bank.py",
        checker: "a = BankAccount()\n\
                  assert a.balance == 0\n\
                  a.deposit(100)\n\
                  assert a.balance == 100\n\
                  a.withdraw(30)\n\
                  assert a.balance == 70\n\
                  raised = False\n\
                  try:\n    a.withdraw(1000)\nexcept ValueError:\n    raised = True\n\
                  assert raised, 'overdraw must raise ValueError'\n",
    },
    AgenticTask {
        name: "fix binary_search off-by-one",
        seed: &[(
            "bsearch.py",
            "def binary_search(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return -1\n",
        )],
        prompt: "The file `bsearch.py` has a `binary_search(arr, target)` that should return the \
                 index of target in the sorted list `arr`, or -1 if absent. It has a bug that makes \
                 it loop forever on some inputs. Read it, fix the bug, and save the file.",
        target: "bsearch.py",
        checker: "assert binary_search([1, 3, 5, 7, 9], 5) == 2\n\
                  assert binary_search([1, 3, 5, 7, 9], 1) == 0\n\
                  assert binary_search([1, 3, 5, 7, 9], 9) == 4\n\
                  assert binary_search([1, 3, 5, 7, 9], 4) == -1\n\
                  assert binary_search([], 1) == -1\n",
    },
    AgenticTask {
        name: "run-length encode",
        seed: &[],
        prompt: "Create `rle.py` with a function `encode(s)` that run-length encodes the string `s`, \
                 returning a list of [character, count] pairs for each run of consecutive identical \
                 characters (e.g. the string aaabbc encodes to a list with three pairs: a with 3, \
                 b with 2, c with 1). An empty string returns an empty list. Write the file, then \
                 run it to check it works.",
        target: "rle.py",
        checker: "assert encode('aaabbc') == [['a', 3], ['b', 2], ['c', 1]]\n\
                  assert encode('') == []\n\
                  assert encode('x') == [['x', 1]]\n\
                  assert encode('aabbaa') == [['a', 2], ['b', 2], ['a', 2]]\n",
    },
];

/// Resolve a model-supplied relative path inside `workspace`, rejecting escapes.
///
/// Validation is by path COMPONENT, not by string matching. A previous version
/// only rejected `..` textually, which left a Windows-specific hole: `Path::join`
/// REPLACES the base when the argument is absolute, so a model writing to
/// `C:/Windows/x.txt` — or even the drive-relative `C:evil.txt` — landed outside
/// the workspace entirely. Verified before and after the fix.
///
/// SCOPE (be honest about what this is): this is containment against accidents and
/// stray paths, **not** a security boundary. `run_python` / `run_command` execute
/// model-written code with the full privileges of whoever runs the harness, so a
/// determined program can do anything the user can, path checks or not. Real
/// isolation would mean running the tasks in a container (the crate has a
/// `containers` feature) — see the threat-model note in docs/MODEL_BENCHMARKS.md.
pub(crate) fn safe_join(workspace: &Path, rel: &str) -> Result<PathBuf, String> {
    use std::path::Component;

    let normalized = rel.trim().replace('\\', "/");
    let candidate = Path::new(normalized.trim_start_matches('/'));
    if normalized.trim().is_empty() || candidate.as_os_str().is_empty() {
        return Err("illegal workspace path: empty".to_string());
    }
    for comp in candidate.components() {
        match comp {
            // `..` escapes upwards; a drive prefix (`C:`) or root makes the path
            // absolute, which would silently replace the workspace in `join`.
            Component::ParentDir => {
                return Err(format!("illegal workspace path (traversal): {rel:?}"))
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err(format!("illegal workspace path (absolute): {rel:?}"))
            }
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    Ok(workspace.join(candidate))
}

/// First available Python interpreter, if any.
fn python_cmd() -> Option<&'static str> {
    for c in ["python", "python3"] {
        let ok = std::process::Command::new(c)
            .arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            return Some(c);
        }
    }
    None
}

/// Run a program with args in `cwd` under a timeout, capturing stdout+stderr and
/// exit code as text — what the agent's run_python / run_command tools hand back
/// to the model so it can see errors and iterate.
pub(crate) fn run_capture(prog: &str, args: &[String], cwd: &Path, timeout: Duration) -> String {
    use std::io::Read;
    let spawn = std::process::Command::new(prog)
        .args(args)
        .current_dir(cwd)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn();
    let mut child = match spawn {
        Ok(c) => c,
        Err(e) => return format!("failed to launch {prog}: {e}"),
    };
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => break None,
        }
    };
    let mut out = String::new();
    if let Some(mut so) = child.stdout.take() {
        let _ = so.read_to_string(&mut out);
    }
    let mut err = String::new();
    if let Some(mut se) = child.stderr.take() {
        let _ = se.read_to_string(&mut err);
    }
    match status {
        Some(st) => format!(
            "exit_code={}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            st.code().unwrap_or(-1),
            out.trim(),
            err.trim()
        ),
        None => format!(
            "TIMEOUT after {}s (possible infinite loop)\n--- stdout ---\n{}",
            timeout.as_secs(),
            out.trim()
        ),
    }
}

/// Run a python file (the run_python tool), capturing output.
fn run_python_capture(py: &str, file: &Path, timeout: Duration) -> String {
    let cwd = file.parent().unwrap_or_else(|| Path::new("."));
    run_capture(py, &[file.to_string_lossy().into_owned()], cwd, timeout)
}

/// Run a python file with a timeout; true iff it exits 0. Used for verification.
fn run_python_exit_ok(py: &str, file: &Path, timeout: Duration) -> bool {
    let spawn = std::process::Command::new(py)
        .arg(file)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    let mut child = match spawn {
        Ok(c) => c,
        Err(_) => return false,
    };
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return st.success(),
            Ok(None) => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => return false,
        }
    }
}

/// Verify the agent's artifact: concatenate the file the agent produced with the
/// checker asserts and execute — exit 0 == the code actually works.
fn verify_file(py: &str, target: &Path, checker: &str) -> bool {
    let src = match std::fs::read_to_string(target) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let full = format!("{src}\n\n# --- checker ---\n{checker}\nprint('OK')\n");
    let vpath = target.with_file_name(format!(
        "__verify_{}.py",
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    if std::fs::write(&vpath, full).is_err() {
        return false;
    }
    let ok = run_python_exit_ok(py, &vpath, RUN_TIMEOUT);
    let _ = std::fs::remove_file(&vpath);
    ok
}

/// Prefix stamped on a reply when the BACKEND failed rather than the model. A task
/// whose run contains this was never really attempted, and scoring it as a model
/// failure would be a lie — categories surface it as an infrastructure error instead.
pub(crate) const BACKEND_FAILURE_MARKER: &str = "[BACKEND-FAILURE] ";

/// Did this agent run die because the backend fell over, and with what error?
///
/// It was `hit_backend_failure`, a `bool`. Every caller then wrote the same
/// «check the backend log» sentence, because a bool cannot say why.
///
/// The error text of the generation that never returned, if one did not.
///
/// The text and not just the fact, because since V507 it says WHY --- the
/// library stopped dropping the cause under `Failed to send request to ...` ---
/// and `bench_stats::lost_run` reads it to tell a timeout from a crash.
pub(crate) fn backend_failure(agent: &AutonomousAgent) -> Option<String> {
    agent
        .conversation()
        .iter()
        .find_map(|m| m.content.strip_prefix(BACKEND_FAILURE_MARKER))
        .map(str::to_string)
}

/// Extract the balanced `[..]` substring starting at byte offset `start`,
/// respecting string quoting so brackets inside code content don't throw off the
/// depth count. None if it never balances.
fn balanced_array_at(s: &str, start: usize) -> Option<String> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (i, c) in s.char_indices().skip_while(|&(i, _)| i < start) {
        if in_str {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
        } else {
            match c {
                '"' => in_str = true,
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(s[start..i + c.len_utf8()].to_string());
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Find the first substring of `s` that is a VALID JSON array of tool calls.
///
/// Local models often wrap the call in noise: a malformed array first, or the
/// model hallucinating the rest of the transcript after a good one. So every `[`
/// is tried as a start and the candidate must actually PARSE (serde_json) and
/// contain a `name` field. We deliberately do NOT repair malformed JSON — a model
/// that cannot emit a valid tool call has genuinely failed the protocol, and
/// patching it would inflate the score.
fn first_json_array(s: &str) -> Option<String> {
    for (start, c) in s.char_indices() {
        if c != '[' {
            continue;
        }
        let Some(cand) = balanced_array_at(s, start) else {
            continue;
        };
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&cand) {
            let looks_like_calls = v
                .as_array()
                .map(|a| !a.is_empty() && a.iter().any(|e| e.get("name").is_some()))
                .unwrap_or(false);
            if looks_like_calls {
                return Some(cand);
            }
        }
    }
    None
}

/// Flatten the agent's loop conversation into a single stateless prompt.
fn render_conversation(conv: &[LoopMessage]) -> String {
    let mut s = String::new();
    for m in conv {
        let tag = match m.role {
            LoopRole::System => "SYSTEM",
            LoopRole::User => "USER",
            LoopRole::Assistant => "ASSISTANT",
            LoopRole::Tool => "TOOL_RESULT",
            _ => "NOTE",
        };
        s.push_str(tag);
        s.push_str(":\n");
        s.push_str(&m.content);
        s.push_str("\n\n");
    }
    s.push_str("Respond now as ASSISTANT:\n");
    s
}

/// Build the response generator: each call renders the full loop conversation
/// and asks the live model statelessly (the assistant's own history is cleared
/// so only the rendered transcript drives generation).
pub(crate) type Generator = ai_assistant::AgentGenerator;

/// Stable 64-bit fingerprint of a string (FNV-1a), for comparing prompts and
/// replies across runs. Not a hash for security — just enough to tell "same
/// text" from "different text" in a trace line.
fn fingerprint(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(crate) fn make_generator(assistant: Arc<Mutex<ai_assistant::AiAssistant>>) -> Generator {
    Arc::new(move |conv: &[LoopMessage], sampling| {
        let prompt = render_conversation(conv);
        let mut a = match assistant.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        a.clear_conversation();
        // What an agent asks for is for its calls, not for the ones of the next.
        let of_the_bench = a.config.clone();
        if let Some(temperature) = sampling.temperature {
            a.config.temperature = temperature;
        }
        a.config.top_p = sampling.top_p.or(a.config.top_p);
        if let Some(tokens) = sampling.max_tokens {
            a.config.max_reply_tokens = u32::try_from(tokens).ok();
        }
        // AGENTIC_TRACE fingerprints each exchange so two runs can be compared
        // turn by turn. A pinned seed only makes generation reproducible for an
        // IDENTICAL prompt — when two runs diverge, this says whether the prompt
        // had already drifted (harness state leaking in) or the same prompt came
        // back different (the seed is not reaching the backend).
        // AGENTIC_TRACE=full prints the reply too: whether a low score is the
        // model's or of what reads it can only be seen there.
        let trace = std::env::var("AGENTIC_TRACE").is_ok();
        let prompt_fp = if trace { fingerprint(&prompt) } else { 0 };
        let reply = a.generate_sync(prompt, "");
        a.config = of_the_bench;
        let reply = match reply {
            Ok(reply) => reply,
            Err(e) => return format!("{BACKEND_FAILURE_MARKER}{e}"),
        };
        if trace {
            println!(
                "    [trace] prompt={:016x} reply={:016x}",
                prompt_fp,
                fingerprint(&reply)
            );
            if std::env::var("AGENTIC_TRACE").as_deref() == Ok("full") {
                println!("{reply}\n    [trace] end of reply");
            }
        }
        // A dead backend must never be scored as a bad model. `generate_sync`
        // reports transport failures as an Err, which previously became just another
        // assistant turn saying "(generation error: …)" — indistinguishable from the
        // model choosing to answer in prose. Tag it so callers can tell an
        // INFRASTRUCTURE failure from a capability one.
        //
        // Local models (especially mid-conversation) tend to emit the tool-call
        // array and then HALLUCINATE the rest of the transcript ("TOOL_RESULT: …",
        // more ASSISTANT turns). Keep only the first tool-call array so the agent
        // parses a clean call and the fabricated continuation is discarded; if the
        // reply is a plain-text final answer, pass it through untouched.
        match first_json_array(&reply) {
            Some(arr) if arr.contains("\"name\"") => arr,
            _ => reply,
        }
    })
}

/// Register the three workspace-scoped coding tools.
fn build_tools(workspace: PathBuf, py: &'static str) -> ToolRegistry {
    let mut reg = ToolRegistry::new();

    // write_file
    {
        let ws = workspace.clone();
        let def = ToolBuilder::new(
            "write_file",
            "Create or overwrite a text file in the workspace.",
        )
        .required_string(
            "path",
            "File path relative to the workspace, e.g. \"solution.py\"",
        )
        .required_string("content", "The full file content to write")
        .category("filesystem")
        .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |call: &ToolCall| {
                let path = call
                    .get_string("path")
                    .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
                let content = call
                    .get_string("content")
                    .ok_or_else(|| ToolError::MissingParameter("content".into()))?;
                let full = safe_join(&ws, path).map_err(ToolError::ExecutionFailed)?;
                if let Some(parent) = full.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(&full, content)
                    .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?;
                Ok(ToolOutput::text(format!(
                    "wrote {} bytes to {path}",
                    content.len()
                )))
            });
        reg.register(def, handler);
    }

    // read_file
    {
        let ws = workspace.clone();
        let def = ToolBuilder::new("read_file", "Read a text file from the workspace.")
            .required_string("path", "File path relative to the workspace")
            .category("filesystem")
            .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |call: &ToolCall| {
                let path = call
                    .get_string("path")
                    .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
                let full = safe_join(&ws, path).map_err(ToolError::ExecutionFailed)?;
                match std::fs::read_to_string(&full) {
                    Ok(c) => Ok(ToolOutput::text(c)),
                    Err(e) => Ok(ToolOutput::text(format!("(could not read {path}: {e})"))),
                }
            });
        reg.register(def, handler);
    }

    // run_python
    {
        let ws = workspace.clone();
        let def = ToolBuilder::new(
            "run_python",
            "Execute a Python file in the workspace and return stdout, stderr and exit code.",
        )
        .required_string("path", "Python file path relative to the workspace")
        .category("shell")
        .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |call: &ToolCall| {
                let path = call
                    .get_string("path")
                    .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
                let full = safe_join(&ws, path).map_err(ToolError::ExecutionFailed)?;
                if !full.exists() {
                    return Ok(ToolOutput::text(format!("(file does not exist: {path})")));
                }
                Ok(ToolOutput::text(run_python_capture(py, &full, RUN_TIMEOUT)))
            });
        reg.register(def, handler);
    }

    // list_dir
    {
        let ws = workspace.clone();
        let def = ToolBuilder::new(
            "list_dir",
            "List the file names currently in the workspace.",
        )
        .category("filesystem")
        .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |_call: &ToolCall| {
                let mut names: Vec<String> = std::fs::read_dir(&ws)
                    .map(|rd| {
                        rd.flatten()
                            .map(|e| e.file_name().to_string_lossy().into_owned())
                            .collect()
                    })
                    .unwrap_or_default();
                names.sort();
                Ok(ToolOutput::text(if names.is_empty() {
                    "(empty workspace)".to_string()
                } else {
                    names.join("\n")
                }))
            });
        reg.register(def, handler);
    }

    // run_command (allowlisted programs only, no shell interpretation)
    {
        let ws = workspace.clone();
        let def = ToolBuilder::new(
            "run_command",
            "Run a whitelisted command (python, python3, pytest) in the workspace and return its \
             stdout, stderr and exit code.",
        )
        .required_string(
            "command",
            "The command line, e.g. \"pytest -q\" or \"python solution.py\"",
        )
        .category("shell")
        .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |call: &ToolCall| {
                let cmd = call
                    .get_string("command")
                    .ok_or_else(|| ToolError::MissingParameter("command".into()))?;
                let parts: Vec<String> = cmd.split_whitespace().map(|s| s.to_string()).collect();
                let prog = parts.first().map(|s| s.as_str()).unwrap_or("");
                const ALLOWED: &[&str] = &["python", "python3", "pytest"];
                if !ALLOWED.contains(&prog) {
                    return Ok(ToolOutput::text(format!(
                        "(command not allowed: '{prog}'. Allowed: python, python3, pytest)"
                    )));
                }
                Ok(ToolOutput::text(run_capture(
                    prog,
                    &parts[1..],
                    &ws,
                    RUN_TIMEOUT,
                )))
            });
        reg.register(def, handler);
    }

    reg
}

fn run_one_task(py: &'static str, task: &AgenticTask) -> Result<(), String> {
    // Fresh isolated workspace.
    let workspace = std::env::temp_dir().join(format!(
        "agentic_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&workspace).map_err(|e| e.to_string())?;
    for (p, c) in task.seed {
        if let Ok(full) = safe_join(&workspace, p) {
            let _ = std::fs::write(full, c);
        }
    }

    // Wire the agent: live model as response generator + workspace tools.
    let assistant = Arc::new(Mutex::new(crate::bench_util::bench_assistant()));
    let generator = make_generator(assistant);
    let policy = AgentPolicyBuilder::new()
        .autonomy(AutonomyLevel::Autonomous)
        .working_directory(workspace.clone())
        .allow_path(workspace.clone())
        .allow_command("python")
        .allow_command("python3")
        .allow_command("pytest")
        .allow_tool("write_file")
        .allow_tool("read_file")
        .allow_tool("run_python")
        .allow_tool("list_dir")
        .allow_tool("run_command")
        .build();
    let registry = build_tools(workspace.clone(), py);
    let mut agent = AutonomousAgent::builder("coder", generator)
        .repair_unclosed_tool_calls(crate::bench_util::repair_unclosed_enabled())
        // The prompt of the bench has them, in the words its results were
        // measured with.
        .describe_tools(false)
        .max_iterations(MAX_ITERS)
        .tool_format(crate::bench_util::tool_format())
        .system_prompt(agent_system_prompt())
        .policy(policy)
        .tool_registry(registry)
        .mode(OperationMode::Autonomous)
        .build();

    // Run to completion (or max-iters); we care about the ARTIFACT regardless of
    // how the agent decided to terminate.
    let outcome = crate::bench_stats::run_agent(&mut agent, task.prompt);
    let iters = match &outcome {
        Ok(r) => r.iterations,
        Err(_) => MAX_ITERS,
    };

    // The backend falling over is not evidence about the model: `agent.run`'s error is
    // swallowed into the iteration count above, so the conversation is where it survives.
    if let Some(detail) = backend_failure(&agent) {
        let _ = std::fs::remove_dir_all(&workspace);
        return Err(crate::bench_stats::lost_run("the generation", &detail));
    }

    let target = safe_join(&workspace, task.target)?;
    let passed = verify_file(py, &target, task.checker);
    let _ = std::fs::remove_dir_all(&workspace);

    if passed {
        Ok(())
    } else {
        Err(format!(
            "artifact failed checker after {iters} agent iteration(s) — model did not sustain the tool loop"
        ))
    }
}

pub(crate) fn tests_agentic_code() -> CategoryResult {
    println!(
        "\n{}",
        bold(&cyan("▶ Agentic coding loop (live model drives tools)"))
    );
    let mut results = Vec::new();

    let py = python_cmd();
    if !crate::bench_util::backend_reachable() || py.is_none() {
        let why = if py.is_none() {
            "no python interpreter"
        } else {
            "backend not reachable"
        };
        println!("  {} skipping agentic-code ({why})", yellow("SKIP"));
        results.push(TestResult {
            name: "prerequisites".to_string(),
            passed: true,
            message: Some(format!("Skipped — {why}")),
            duration_ms: 0.0,
            score: None,
            details: Vec::new(),
            skipped: true,
            slow: false,
        });
        return CategoryResult {
            name: "agentic_code".to_string(),
            results,
        };
    }
    let py = py.unwrap();
    println!("  backend: {}", crate::bench_util::bench_label());
    crate::bench_util::warn_if_cpu_offloaded();

    let repeats = crate::bench_util::bench_repeats();
    let tasks: Vec<&AgenticTask> = TASKS
        .iter()
        .filter(|t| crate::should_run(&format!("agentic: {}", t.name)))
        .collect();
    let outcomes = crate::bench_stats::run_interleaved(
        &tasks,
        |t| format!("agentic: {}", t.name),
        repeats,
        |task| run_one_task(py, task),
    );

    results.extend(crate::bench_stats::to_results(&outcomes, repeats));
    crate::bench_stats::print_summary(
        "agentic_code",
        "tasks (tool-driven, execution-verified)",
        &[("artifact failed checker", "artifact was there but wrong")],
        &outcomes,
        repeats,
    );

    CategoryResult {
        name: "agentic_code".to_string(),
        results,
    }
}

// ─── Multi-step agentic coding (build → extend → fix, persistent workspace) ────
//
// The SAME agent runs a SEQUENCE of instructions against ONE workspace. Because
// `AutonomousAgent::run()` appends to (never clears) its conversation, each step
// sees everything the earlier steps built — this is iterative development, the
// "use it like Claude Code" flow. The final accumulated artifact is verified
// against a checker that exercises EVERY feature, so the model only passes if it
// preserved earlier work while adding to it (write_file overwrites the whole
// file, so it must re-emit prior code correctly each edit).

struct MultiStepTask {
    name: &'static str,
    /// File that accumulates across the steps.
    target: &'static str,
    seed: &'static [(&'static str, &'static str)],
    /// Sequential instructions handed to the same agent, in order.
    steps: &'static [&'static str],
    /// Verifies the FINAL artifact against every feature that should exist.
    checker: &'static str,
}

const MULTI_TASKS: &[MultiStepTask] = &[
    MultiStepTask {
        name: "calculator (build up)",
        target: "calc.py",
        seed: &[],
        steps: &[
            "Create `calc.py` with a function `add(a, b)` that returns a + b. Then run it to check it works.",
            "Add a function `subtract(a, b)` to `calc.py` returning a - b. KEEP the existing add function. Save the whole file and run it.",
            "Add two more functions to `calc.py`, keeping everything already there: `multiply(a, b)` returning a * b, and `divide(a, b)` returning a / b but raising ValueError('division by zero') when b == 0. Save and run.",
        ],
        checker: "assert add(2, 3) == 5\n\
                  assert subtract(10, 4) == 6\n\
                  assert multiply(3, 4) == 12\n\
                  assert divide(9, 3) == 3\n\
                  raised = False\n\
                  try:\n    divide(1, 0)\nexcept ValueError:\n    raised = True\n\
                  assert raised, 'divide by zero must raise ValueError'\n",
    },
    MultiStepTask {
        name: "stack class (build + fix)",
        target: "stack.py",
        seed: &[],
        steps: &[
            "Create `stack.py` defining a class `Stack` with methods `push(self, x)`, `pop(self)` and `is_empty(self)`, backed by a Python list. Run it to make sure it imports.",
            "Add a `peek(self)` method to the `Stack` class returning the top item without removing it, and a `size(self)` method returning the number of items. Keep all existing methods. Save and run.",
            "Make `pop(self)` raise IndexError('pop from empty stack') when the stack is empty. Keep everything else intact. Save and run.",
        ],
        checker: "s = Stack()\n\
                  assert s.is_empty() == True\n\
                  s.push(1)\ns.push(2)\ns.push(3)\n\
                  assert s.size() == 3\n\
                  assert s.peek() == 3\n\
                  assert s.pop() == 3\n\
                  assert s.pop() == 2\n\
                  assert s.pop() == 1\n\
                  raised = False\n\
                  try:\n    s.pop()\nexcept IndexError:\n    raised = True\n\
                  assert raised, 'pop on empty must raise IndexError'\n",
    },
    MultiStepTask {
        name: "stats module (4-step build)",
        target: "stats.py",
        seed: &[],
        steps: &[
            "Create `stats.py` with a function `mean(nums)` returning the arithmetic mean of the \
             list `nums`. Run it to check it works.",
            "Add `median(nums)` to `stats.py` returning the median (for an even-length list, the \
             average of the two middle values). Keep the existing `mean`. Save and run.",
            "Add `mode(nums)` to `stats.py` returning the most frequent value; on a tie, return \
             the smallest of the tied values. Keep everything already there. Save and run.",
            "Add `stdev(nums)` to `stats.py` returning the POPULATION standard deviation (divide \
             the summed squared deviations by N, not N-1). Keep everything. Save and run.",
        ],
        checker: "assert mean([1, 2, 3, 4]) == 2.5\n\
                  assert median([1, 2, 3, 4]) == 2.5\n\
                  assert median([1, 2, 3]) == 2\n\
                  assert mode([1, 2, 2, 3]) == 2\n\
                  assert mode([1, 1, 2, 2]) == 1\n\
                  assert abs(stdev([2, 4, 4, 4, 5, 5, 7, 9]) - 2.0) < 1e-9\n",
    },
    MultiStepTask {
        name: "todo list class",
        target: "todo.py",
        seed: &[],
        steps: &[
            "Create `todo.py` with a class `TodoList` whose constructor takes no arguments. It has \
             a method `add(self, item)` that appends an item, and `all(self)` returning the list of \
             items in insertion order. Run it to check it imports.",
            "Add a method `remove(self, item)` to `TodoList` that removes the first occurrence of \
             item, and raises ValueError('not found') if the item is not present. Keep the existing \
             methods. Save and run.",
            "Add two more methods to `TodoList`, keeping everything already there: `count(self)` \
             returning how many items there are, and `clear(self)` removing all items. Save and run.",
        ],
        checker: "t = TodoList()\n\
                  assert t.all() == []\n\
                  t.add('a')\nt.add('b')\n\
                  assert t.all() == ['a', 'b']\n\
                  assert t.count() == 2\n\
                  t.remove('a')\n\
                  assert t.all() == ['b']\n\
                  raised = False\n\
                  try:\n    t.remove('zzz')\nexcept ValueError:\n    raised = True\n\
                  assert raised, 'removing a missing item must raise ValueError'\n\
                  t.clear()\n\
                  assert t.all() == []\n\
                  assert t.count() == 0\n",
    },
    MultiStepTask {
        name: "word counter (must modify earlier step)",
        target: "words.py",
        seed: &[],
        steps: &[
            "Create `words.py` with a function `count_words(text)` returning a dict mapping each \
             whitespace-separated word in `text` to how many times it occurs. Run it to check.",
            "Add `top_word(text)` returning the most frequent word; if several tie, return the \
             alphabetically smallest of the tied words. Keep `count_words`. Save and run.",
            "Now make the counting CASE-INSENSITIVE: both functions must treat Hello and hello as \
             the same word, and the keys returned by count_words must be lowercase. Keep both \
             functions working. Save and run.",
        ],
        checker: "assert count_words('a b a') == {'a': 2, 'b': 1}\n\
                  assert count_words('') == {}\n\
                  assert count_words('Hello hello HELLO') == {'hello': 3}\n\
                  assert top_word('x y y') == 'y'\n\
                  assert top_word('b b a a') == 'a'\n\
                  assert top_word('Cat cat dog') == 'cat'\n",
    },
    MultiStepTask {
        name: "matrix utils",
        target: "matrix.py",
        seed: &[],
        steps: &[
            "Create `matrix.py` with a function `transpose(m)` returning the transpose of the \
             matrix `m` (a list of equal-length lists). Run it to check.",
            "Add `identity(n)` returning the n by n identity matrix as a list of lists. Keep \
             `transpose`. Save and run.",
            "Add `multiply(a, b)` returning the matrix product of `a` and `b`. Keep everything \
             already there. Save and run.",
        ],
        checker: "assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]\n\
                  assert transpose([[1, 2, 3]]) == [[1], [2], [3]]\n\
                  assert identity(2) == [[1, 0], [0, 1]]\n\
                  assert identity(1) == [[1]]\n\
                  assert multiply([[1, 2], [3, 4]], [[1, 0], [0, 1]]) == [[1, 2], [3, 4]]\n\
                  assert multiply([[1, 2]], [[3], [4]]) == [[11]]\n",
    },
    MultiStepTask {
        name: "expression evaluator (algorithmic)",
        target: "expr.py",
        seed: &[],
        steps: &[
            "Create `expr.py` with a function `tokenize(s)` that splits an arithmetic expression \
             string into a list of tokens: integers become int values, and the characters + - * / \
             ( ) become single-character string tokens. Spaces are ignored. Multi-digit numbers \
             must stay together. Run it to check.",
            "Add `evaluate(s)` to `expr.py` that evaluates the expression using `tokenize`, \
             honouring operator precedence (* and / bind tighter than + and -). No parentheses \
             support yet. Integer division is not required; normal division is fine. Keep \
             `tokenize`. Save and run.",
            "Now extend `evaluate` to also support parentheses, which override precedence. Keep \
             everything working. Save and run.",
        ],
        checker: "assert tokenize('12+3') == [12, '+', 3]\n\
                  assert tokenize('2 * (30 - 4)') == [2, '*', '(', 30, '-', 4, ')']\n\
                  assert evaluate('2+3') == 5\n\
                  assert evaluate('2+3*4') == 14\n\
                  assert evaluate('10-2-3') == 5\n\
                  assert evaluate('(2+3)*4') == 20\n\
                  assert evaluate('2*(3+4)-5') == 9\n",
    },
    MultiStepTask {
        name: "LRU cache (modify earlier step)",
        target: "lru.py",
        seed: &[],
        steps: &[
            "Create `lru.py` with a class `LRUCache` whose constructor takes a capacity. It has \
             `put(self, key, value)` storing a pair, and `get(self, key)` returning the value or \
             None if absent. No eviction yet. Run it to check.",
            "Add eviction: when `put` would exceed the capacity, discard the LEAST RECENTLY \
             INSERTED key before inserting. Also add `size(self)` returning the number of stored \
             pairs. Keep everything. Save and run.",
            "Now make it a true LRU: a successful `get(key)` must also count as a use, so that key \
             becomes the most recently used and is evicted last. Keep all methods working. Save \
             and run.",
        ],
        checker: "c = LRUCache(2)\n\
                  c.put(1, 'a')\nc.put(2, 'b')\n\
                  assert c.get(1) == 'a'\n\
                  assert c.size() == 2\n\
                  c.put(3, 'c')\n\
                  assert c.get(2) is None, 'key 2 was least recently used and must be evicted'\n\
                  assert c.get(1) == 'a'\n\
                  assert c.get(3) == 'c'\n\
                  assert c.size() == 2\n",
    },
    MultiStepTask {
        name: "inventory manager (5-step chain)",
        target: "inventory.py",
        seed: &[],
        steps: &[
            "Create `inventory.py` with a class `Inventory` (constructor takes no arguments) with \
             a method `add(self, name, qty, price)` recording an item, and `names(self)` returning \
             the list of item names in insertion order. Run it to check.",
            "Add `quantity(self, name)` returning the recorded quantity of an item, or 0 if the \
             item is unknown. Keep everything. Save and run.",
            "Add `restock(self, name, amount)` which increases that item's quantity, raising \
             ValueError('unknown item') if the item does not exist. Keep everything. Save and run.",
            "Add `total_value(self)` returning the sum of quantity * price over all items. Keep \
             everything. Save and run.",
            "Add `low_stock(self, threshold)` returning the list of item names whose quantity is \
             strictly below the threshold, in insertion order. Keep everything. Save and run.",
        ],
        checker: "inv = Inventory()\n\
                  inv.add('bolt', 10, 0.5)\n\
                  inv.add('nut', 4, 0.25)\n\
                  assert inv.names() == ['bolt', 'nut']\n\
                  assert inv.quantity('bolt') == 10\n\
                  assert inv.quantity('ghost') == 0\n\
                  inv.restock('nut', 6)\n\
                  assert inv.quantity('nut') == 10\n\
                  raised = False\n\
                  try:\n    inv.restock('ghost', 1)\nexcept ValueError:\n    raised = True\n\
                  assert raised, 'restocking an unknown item must raise ValueError'\n\
                  assert abs(inv.total_value() - 7.5) < 1e-9\n\
                  assert inv.low_stock(10) == []\n\
                  assert inv.low_stock(11) == ['bolt', 'nut']\n",
    },
    MultiStepTask {
        name: "min-heap priority queue",
        target: "pq.py",
        seed: &[],
        steps: &[
            "Create `pq.py` with a class `PriorityQueue` (constructor takes no arguments) with \
             `push(self, item)` and `pop(self)` which removes and returns the SMALLEST item. Run \
             it to check.",
            "Add `peek(self)` returning the smallest item without removing it, and `size(self)` \
             returning how many items are queued. Keep everything. Save and run.",
            "Make `pop` and `peek` raise IndexError('empty queue') when the queue is empty, and \
             make sure duplicate items are handled (pushing the same value twice keeps both). \
             Keep everything. Save and run.",
        ],
        checker: "q = PriorityQueue()\n\
                  assert q.size() == 0\n\
                  q.push(5)\nq.push(1)\nq.push(3)\nq.push(1)\n\
                  assert q.size() == 4\n\
                  assert q.peek() == 1\n\
                  assert q.pop() == 1\n\
                  assert q.pop() == 1\n\
                  assert q.pop() == 3\n\
                  assert q.pop() == 5\n\
                  assert q.size() == 0\n\
                  raised = False\n\
                  try:\n    q.pop()\nexcept IndexError:\n    raised = True\n\
                  assert raised, 'pop on empty must raise IndexError'\n",
    },
];

fn run_multi_task(py: &'static str, task: &MultiStepTask) -> Result<(), String> {
    let workspace = std::env::temp_dir().join(format!(
        "agentic_multi_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&workspace).map_err(|e| e.to_string())?;
    for (p, c) in task.seed {
        if let Ok(full) = safe_join(&workspace, p) {
            let _ = std::fs::write(full, c);
        }
    }

    // ONE agent for the whole sequence — the conversation carries prior steps.
    let assistant = Arc::new(Mutex::new(crate::bench_util::bench_assistant()));
    let generator = make_generator(assistant);
    let policy = AgentPolicyBuilder::new()
        .autonomy(AutonomyLevel::Autonomous)
        .working_directory(workspace.clone())
        .allow_path(workspace.clone())
        .allow_command("python")
        .allow_command("python3")
        .allow_command("pytest")
        .allow_tool("write_file")
        .allow_tool("read_file")
        .allow_tool("run_python")
        .allow_tool("list_dir")
        .allow_tool("run_command")
        .build();
    let registry = build_tools(workspace.clone(), py);
    let mut agent = AutonomousAgent::builder("coder", generator)
        .repair_unclosed_tool_calls(crate::bench_util::repair_unclosed_enabled())
        // The prompt of the bench has them, in the words its results were
        // measured with.
        .describe_tools(false)
        .max_iterations(MAX_ITERS)
        .system_prompt(AGENT_SYSTEM_PROMPT)
        .policy(policy)
        .tool_registry(registry)
        .mode(OperationMode::Autonomous)
        .build();

    let debug = std::env::var("AGENTIC_DEBUG").is_ok();
    let mut total_iters = 0usize;
    for (i, step) in task.steps.iter().enumerate() {
        let prompt = format!("Step {}/{}: {}", i + 1, task.steps.len(), step);
        let outcome = crate::bench_stats::run_agent(&mut agent, &prompt);
        let (it, tools) = match &outcome {
            Ok(r) => (r.iterations, r.tools_called.join(",")),
            Err(e) => (MAX_ITERS, format!("<err: {e}>")),
        };
        total_iters += it;
        if debug {
            let snap =
                std::fs::read_to_string(safe_join(&workspace, task.target).unwrap_or_default())
                    .unwrap_or_else(|_| "<target missing>".to_string());
            let last_reply = agent
                .conversation()
                .iter()
                .rev()
                .find(|m| matches!(m.role, LoopRole::Assistant))
                .map(|m| m.content.clone())
                .unwrap_or_else(|| "<none>".to_string());
            let arr = first_json_array(&last_reply);
            println!(
                "    [dbg] step {} iters={it} tools=[{tools}] target {} bytes | reply {} chars, balanced_array={} | tail={:?}",
                i + 1,
                snap.len(),
                last_reply.len(),
                arr.is_some(),
                last_reply.chars().rev().take(80).collect::<String>().chars().rev().collect::<String>()
            );
        }
    }

    // As in the single-step runner: a step whose generation never returned says nothing
    // about the model, and must not be recorded as it losing state.
    if let Some(detail) = backend_failure(&agent) {
        if !debug {
            let _ = std::fs::remove_dir_all(&workspace);
        }
        return Err(crate::bench_stats::lost_run("a step's generation", &detail));
    }

    let target = safe_join(&workspace, task.target)?;
    let passed = verify_file(py, &target, task.checker);
    if !debug {
        let _ = std::fs::remove_dir_all(&workspace);
    }

    if passed {
        Ok(())
    } else {
        Err(format!(
            "final artifact failed checker after {} steps ({total_iters} total iters) — model lost state across edits",
            task.steps.len()
        ))
    }
}

pub(crate) fn tests_agentic_multi() -> CategoryResult {
    println!(
        "\n{}",
        bold(&cyan(
            "▶ Multi-step agentic coding (build → extend → fix, persistent workspace)"
        ))
    );
    let mut results = Vec::new();

    let py = python_cmd();
    if !crate::bench_util::backend_reachable() || py.is_none() {
        let why = if py.is_none() {
            "no python interpreter"
        } else {
            "backend not reachable"
        };
        println!("  {} skipping agentic-multi ({why})", yellow("SKIP"));
        results.push(TestResult {
            name: "prerequisites".to_string(),
            passed: true,
            message: Some(format!("Skipped — {why}")),
            duration_ms: 0.0,
            score: None,
            details: Vec::new(),
            skipped: true,
            slow: false,
        });
        return CategoryResult {
            name: "agentic_multi".to_string(),
            results,
        };
    }
    let py = py.unwrap();
    println!("  backend: {}", crate::bench_util::bench_label());
    crate::bench_util::warn_if_cpu_offloaded();

    let repeats = crate::bench_util::bench_repeats();
    let tasks: Vec<&MultiStepTask> = MULTI_TASKS
        .iter()
        .filter(|t| crate::should_run(&format!("multi: {}", t.name)))
        .collect();
    let outcomes = crate::bench_stats::run_interleaved(
        &tasks,
        |t| format!("multi: {}", t.name),
        repeats,
        |task| run_multi_task(py, task),
    );

    results.extend(crate::bench_stats::to_results(&outcomes, repeats));
    crate::bench_stats::print_summary(
        "agentic_multi",
        "tasks (multi-step, execution-verified)",
        &[("lost state across edits", "lost state across the steps")],
        &outcomes,
        repeats,
    );

    CategoryResult {
        name: "agentic_multi".to_string(),
        results,
    }
}

#[cfg(test)]
mod safe_join_tests {
    use super::safe_join;
    use std::path::Path;

    fn ws() -> &'static Path {
        Path::new("C:/tmp/agentic_ws")
    }

    #[test]
    fn accepts_ordinary_relative_paths() {
        let p = safe_join(ws(), "src/lib.rs").expect("relative path allowed");
        assert!(p.starts_with(ws()));
        assert!(safe_join(ws(), "./main.py")
            .expect("curdir ok")
            .starts_with(ws()));
    }

    #[test]
    fn rejects_traversal_in_both_separators() {
        assert!(safe_join(ws(), "../../evil.txt").is_err());
        assert!(safe_join(ws(), "..\\..\\evil.txt").is_err());
        assert!(safe_join(ws(), "src/../../evil.txt").is_err());
    }

    /// The regression this fix is about: on Windows these used to ESCAPE, because
    /// `Path::join` drops the base for an absolute argument.
    #[test]
    fn rejects_drive_absolute_and_drive_relative_paths() {
        for evil in [
            "C:/Windows/System32/x.txt",
            "C:\\Windows\\x.txt",
            "C:evil.txt",
        ] {
            let got = safe_join(ws(), evil);
            assert!(got.is_err(), "{evil:?} should be rejected, got {got:?}");
        }
    }

    #[test]
    fn rooted_and_unc_paths_stay_inside() {
        // Leading slashes are stripped rather than rejected, so these land inside.
        for rooted in ["/etc/passwd", "\\\\server\\share\\x"] {
            let p = safe_join(ws(), rooted).expect("rooted path is contained");
            assert!(p.starts_with(ws()), "{rooted:?} escaped to {p:?}");
        }
    }

    #[test]
    fn rejects_empty() {
        assert!(safe_join(ws(), "").is_err());
        assert!(safe_join(ws(), "   ").is_err());
    }
}
