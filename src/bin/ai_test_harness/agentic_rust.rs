use super::*;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ai_assistant::unified_tools::{ToolBuilder, ToolCall, ToolError, ToolOutput, ToolRegistry};
use ai_assistant::{
    AgentPolicyBuilder, AutonomousAgent, AutonomyLevel, KnowledgeProvider, OperationMode,
};

use crate::agentic_code::{make_generator, run_capture, safe_join, COUNTER, MAX_ITERS};

// ─── Agentic RUST coding (compiler + cargo test as the verifier) ──────────────
//
// The BACKLOG asks for "un set propio de tareas reales sobre este mismo repo" and
// names execution/compilation as the key lever. Everything else in this benchmark
// is Python, where the interpreter only complains at runtime. Rust is the harder
// and more relevant target for THIS project: the model must satisfy the type
// checker and the borrow checker before a single test runs, and `cargo test` is a
// far stricter verifier than `python file.py`.
//
// Each task gets a throwaway zero-dependency cargo crate; the model edits
// `src/lib.rs` through the tools and can run `cargo test` / `cargo build` itself.
// Verification appends a checker test module to whatever the model produced and
// runs `cargo test` — exit 0 means it compiles AND the assertions hold.
//
// NOTE on task design: Rust string literals require double quotes, which the model
// has to escape inside the JSON tool-call payload — a known confound that measures
// escaping rather than coding (see docs/MODEL_BENCHMARKS.md). Most tasks here are
// therefore quote-free (numbers, Option/Result, structs); `fizzbuzz` is kept
// deliberately as the one task that does stress escaping.

/// cargo is much slower than python: a cold crate build can take a few seconds,
/// and a model can write code that takes a while to compile.
const CARGO_TIMEOUT: Duration = Duration::from_secs(90);

const CARGO_TOML: &str =
    "[package]\nname = \"task\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n";

const RUST_SYSTEM_PROMPT: &str = r#"You are an autonomous Rust coding agent working inside a cargo project. You get things done by calling tools.

To call tools, reply with ONLY a JSON array (no prose, no ``` fences), each element being {"name": <tool>, "arguments": {<args>}}. Example:
[{"name":"write_file","arguments":{"path":"src/lib.rs","content":"pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"}}]

The crate is a normal cargo project: the library source is `src/lib.rs`. Items you must expose have to be `pub`.

Available tools:
- write_file(path, content): create or overwrite a file, e.g. "src/lib.rs". `content` is the full file text.
- read_file(path): return the current contents of a file.
- list_dir(): list the files in the project.
- run_command(command): run a whitelisted command — `cargo build`, `cargo test`, `cargo check`.

Rules:
- When you act, output ONLY the JSON array — nothing before or after it, no code fences.
- After writing code, run `cargo test` (or `cargo build`) to confirm it COMPILES before you finish; fix any compiler errors it reports.
- Use RELATIVE paths only (no absolute paths, no ".." segments).
- When the task is fully complete and it compiles, reply with a short plain-text confirmation and NO JSON array."#;

struct RustTask {
    name: &'static str,
    /// Initial contents of `src/lib.rs` (empty string = start from scratch).
    seed_lib: &'static str,
    /// Optional "pre-chewed" starting point used only when `AI_BENCH_PRECHEW=1`:
    /// the exact signature(s) with a `todo!()` body, so the model supplies the
    /// ALGORITHM and not the Rust syntax. Empty = no pre-chewing available.
    ///
    /// This deliberately measures a DIFFERENT, easier task ("can it fill a hole we
    /// prepared") and is therefore never on by default.
    prechew: &'static str,
    prompt: &'static str,
    /// Test body appended inside a `mod harness_checker` to verify the artifact.
    checker: &'static str,
}

const RUST_TASKS: &[RustTask] = &[
    RustTask {
        name: "sum_even (from scratch)",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public function `sum_even(nums: &[i32]) -> i32` that \
                 returns the sum of the even numbers in the slice. Then run cargo test to make \
                 sure it compiles.",
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(sum_even(&[1, 2, 3, 4, 5, 6]), 12);\n        \
                  assert_eq!(sum_even(&[1, 3, 5]), 0);\n        \
                  assert_eq!(sum_even(&[]), 0);\n    }\n",
    },
    RustTask {
        name: "fix is_even bug",
        prechew: "",
        seed_lib: "// BUG: this returns true for ODD numbers.\npub fn is_even(n: i32) -> bool {\n    n % 2 == 1\n}\n",
        prompt: "The file `src/lib.rs` defines `is_even(n: i32) -> bool`, but it is WRONG — it \
                 returns true for ODD numbers. Read the file, fix the bug so it returns true \
                 exactly when n is even, and save it. Then run cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  assert!(is_even(2));\n        \
                  assert!(is_even(0));\n        \
                  assert!(is_even(-4));\n        \
                  assert!(!is_even(3));\n        \
                  assert!(!is_even(7));\n    }\n",
    },
    RustTask {
        name: "divide returning Option",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public function `divide(a: f64, b: f64) -> Option<f64>` \
                 that returns Some(a / b), or None when b is 0.0. Then run cargo test to make sure \
                 it compiles.",
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(divide(6.0, 3.0), Some(2.0));\n        \
                  assert_eq!(divide(1.0, 0.0), None);\n        \
                  assert!(divide(-9.0, 3.0).is_some());\n    }\n",
    },
    RustTask {
        name: "Stack struct with impl",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, define a public struct `Stack` holding a vector of i32, with a \
                 public `new()` constructor, and public methods `push(&mut self, x: i32)`, \
                 `pop(&mut self) -> Option<i32>` and `is_empty(&self) -> bool`. Then run cargo \
                 test to make sure it compiles.",
        checker: "    #[test]\n    fn check() {\n        \
                  let mut s = Stack::new();\n        \
                  assert!(s.is_empty());\n        \
                  s.push(1);\n        s.push(2);\n        \
                  assert!(!s.is_empty());\n        \
                  assert_eq!(s.pop(), Some(2));\n        \
                  assert_eq!(s.pop(), Some(1));\n        \
                  assert_eq!(s.pop(), None);\n    }\n",
    },
    RustTask {
        name: "count occurrences (HashMap)",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public function \
                 `count_occurrences(nums: &[i32]) -> std::collections::HashMap<i32, usize>` that \
                 maps each distinct number to how many times it appears in the slice. Then run \
                 cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  let m = count_occurrences(&[1, 2, 2, 3, 3, 3]);\n        \
                  assert_eq!(m.get(&1), Some(&1));\n        \
                  assert_eq!(m.get(&2), Some(&2));\n        \
                  assert_eq!(m.get(&3), Some(&3));\n        \
                  assert_eq!(m.get(&9), None);\n        \
                  assert!(count_occurrences(&[]).is_empty());\n    }\n",
    },
    // ── Harder: the things that make Rust Rust (generics, traits, lifetimes,
    //    the borrow checker). Single functions saturate; these should not.
    RustTask {
        name: "generic largest<T> with trait bounds",
        prechew: "pub fn largest<T: PartialOrd + Copy>(list: &[T]) -> T {
    todo!()
}
",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public GENERIC function \
                 `largest<T: PartialOrd + Copy>(list: &[T]) -> T` returning the largest element of \
                 the slice. It must compile for both integers and floats. Then run cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(largest(&[1, 5, 3]), 5);\n        \
                  assert_eq!(largest(&[-4, -9]), -4);\n        \
                  assert!((largest(&[1.5f64, 2.5, 0.5]) - 2.5).abs() < 1e-9);\n    }\n",
    },
    RustTask {
        name: "trait with two impls",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, define a public trait `Shape` with a method \
                 `area(&self) -> f64`. Then define public structs `Circle` (field `radius: f64`) \
                 and `Rect` (fields `w: f64` and `h: f64`), each with a public `new` constructor, \
                 and implement `Shape` for both. Circle area is PI * r * r. Then run cargo test.",
        // radius 2, NOT 1: at r = 1 the common `PI * r` mistake is numerically
        // identical to the correct `PI * r * r`, so a radius-1 test cannot tell
        // them apart (caught by checker_adequacy).
        checker: "    #[test]\n    fn check() {\n        \
                  let c = Circle::new(2.0);\n        \
                  let r = Rect::new(2.0, 3.0);\n        \
                  assert!((c.area() - 4.0 * std::f64::consts::PI).abs() < 1e-9);\n        \
                  assert!((r.area() - 6.0).abs() < 1e-9);\n        \
                  let shapes: Vec<Box<dyn Shape>> = vec![Box::new(Circle::new(2.0)), Box::new(Rect::new(2.0, 3.0))];\n        \
                  assert_eq!(shapes.len(), 2);\n    }\n",
    },
    RustTask {
        name: "explicit lifetimes",
        prechew: "pub fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {
    todo!()
}
",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public function `longest` that takes two string slices \
                 with the SAME lifetime and returns the longer one (the first when equal length), \
                 using an explicit lifetime annotation. Then run cargo test.",
        // Every case here used to have the answer as the FIRST argument, so a
        // function that just returns `a` passed (caught by checker_adequacy). The
        // second case now puts the longer string SECOND, and the assertions compare
        // the value rather than only its length.
        checker: "    #[test]\n    fn check() {\n        \
                  let a = String::from(\"hello\");\n        \
                  let b = String::from(\"hi\");\n        \
                  assert_eq!(longest(a.as_str(), b.as_str()), \"hello\");\n        \
                  assert_eq!(longest(\"hi\", \"hello\"), \"hello\");\n        \
                  assert_eq!(longest(\"ab\", \"cd\"), \"ab\");\n    }\n",
    },
    RustTask {
        name: "implement the Iterator trait",
        prechew: "pub struct Countdown {
    n: u32,
}

impl Countdown {
    pub fn new(start: u32) -> Self {
        todo!()
    }
}

impl Iterator for Countdown {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        todo!()
    }
}
",
        seed_lib: "",
        prompt: "In `src/lib.rs`, define a public struct `Countdown` holding a u32, with a public \
                 `new(start: u32)` constructor, and implement the standard `Iterator` trait for it \
                 so it yields the numbers from start down to 1 (Item = u32), then None. Then run \
                 cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  let v: Vec<u32> = Countdown::new(3).collect();\n        \
                  assert_eq!(v, vec![3, 2, 1]);\n        \
                  assert_eq!(Countdown::new(0).count(), 0);\n        \
                  assert_eq!(Countdown::new(5).sum::<u32>(), 15);\n    }\n",
    },
    RustTask {
        name: "dedup preserving first-appearance order",
        prechew: "pub fn dedup_in_place(v: &mut Vec<i32>) {
    todo!()
}
",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public function `dedup_in_place(v: &mut Vec<i32>)` that \
                 removes duplicate values IN PLACE while preserving the order of first appearance \
                 (do not sort). Then run cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  let mut v = vec![3, 1, 3, 2, 1, 4];\n        \
                  dedup_in_place(&mut v);\n        \
                  assert_eq!(v, vec![3, 1, 2, 4]);\n        \
                  let mut e: Vec<i32> = vec![];\n        \
                  dedup_in_place(&mut e);\n        \
                  assert!(e.is_empty());\n    }\n",
    },
    RustTask {
        name: "enum + match evaluator",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, define a public enum `Op` with variants `Add`, `Sub`, `Mul` and \
                 `Div`, and a public function `apply(op: Op, a: f64, b: f64) -> Option<f64>` that \
                 applies the operation, returning None for a division by zero. Derive Clone and \
                 Copy on the enum. Then run cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(apply(Op::Add, 2.0, 3.0), Some(5.0));\n        \
                  assert_eq!(apply(Op::Sub, 2.0, 3.0), Some(-1.0));\n        \
                  assert_eq!(apply(Op::Mul, 2.0, 3.0), Some(6.0));\n        \
                  assert_eq!(apply(Op::Div, 6.0, 3.0), Some(2.0));\n        \
                  assert_eq!(apply(Op::Div, 1.0, 0.0), None);\n    }\n",
    },
    RustTask {
        name: "fizzbuzz (stresses quote escaping)",
        prechew: "",
        seed_lib: "",
        prompt: "In `src/lib.rs`, write a public function `fizzbuzz(n: u32) -> String` returning \
                 Fizz when n is divisible by 3, Buzz when divisible by 5, FizzBuzz when divisible \
                 by both, and otherwise the number as a string. Then run cargo test.",
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(fizzbuzz(3), \"Fizz\");\n        \
                  assert_eq!(fizzbuzz(5), \"Buzz\");\n        \
                  assert_eq!(fizzbuzz(15), \"FizzBuzz\");\n        \
                  assert_eq!(fizzbuzz(7), \"7\");\n    }\n",
    },
];

/// Is a cargo binary available?
fn cargo_cmd() -> Option<&'static str> {
    let ok = std::process::Command::new("cargo")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        Some("cargo")
    } else {
        None
    }
}

/// Create a throwaway zero-dependency cargo crate seeded with `seed_lib`.
/// All task crates share one target dir so only the first build pays full cost.
fn scaffold_crate(seed_lib: &str) -> Result<std::path::PathBuf, String> {
    let root = std::env::temp_dir().join("agentic_rust_bench");
    let shared_target = root.join("_target");
    let ws = root.join(format!(
        "task_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(ws.join("src")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(ws.join(".cargo")).map_err(|e| e.to_string())?;
    std::fs::write(ws.join("Cargo.toml"), CARGO_TOML).map_err(|e| e.to_string())?;
    std::fs::write(ws.join("src").join("lib.rs"), seed_lib).map_err(|e| e.to_string())?;
    // Share one target dir across tasks (path escaped for TOML on Windows).
    let cfg = format!(
        "[build]\ntarget-dir = \"{}\"\n",
        shared_target.to_string_lossy().replace('\\', "\\\\")
    );
    std::fs::write(ws.join(".cargo").join("config.toml"), cfg).map_err(|e| e.to_string())?;
    Ok(ws)
}

// ─── Compiler-guided repair (AI_BENCH_AUTOFIX=1) ──────────────────────────────
//
// rustc emits its suggestions in structured form: each diagnostic child can carry a
// `suggested_replacement` for a byte span, tagged with an applicability. `cargo fix`
// applies only `MachineApplicable` ones, which in practice excludes most of what a
// weak model gets wrong — both failures analysed in V255 were `MaybeIncorrect`.
//
// So this applies them SPECULATIVELY, including MaybeIncorrect, and keeps the result
// only if the crate then compiles AND THE TESTS PASS. It asks the model nothing: it
// is deterministic search over rustc's own advice with execution as the judge.
//
// Verifying by compilation alone would be wrong, and provably so — the V255 analysis
// found rustc suggesting `+ Ord` on a generic bound, which compiles the signature and
// breaks the task's f64 case. The tests are the only trustworthy acceptance criterion,
// which is why `checker_adequacy` (V256) had to come first.

/// The splicing rules (apply back to front, skip ranges that split a character)
/// live in the library now — see `ai_assistant::self_correction::machine_fix`. Only the
/// cargo-specific half, turning rustc's JSON into suggestions, stays here.
use ai_assistant::self_correction::machine_fix::Suggestion;

/// Ask cargo for machine-readable diagnostics and collect every replacement it
/// proposes, most specific first.
fn collect_suggestions(cargo: &str, ws: &Path) -> Vec<Suggestion> {
    let out = run_capture(
        cargo,
        &["build".to_string(), "--message-format=json".to_string()],
        ws,
        CARGO_TIMEOUT,
    );
    let mut found = Vec::new();
    for line in out.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line.trim()) else {
            continue;
        };
        let Some(msg) = v.get("message") else {
            continue;
        };
        let children = msg.get("children").and_then(|c| c.as_array());
        for child in children.into_iter().flatten() {
            for span in child
                .get("spans")
                .and_then(|s| s.as_array())
                .into_iter()
                .flatten()
            {
                let Some(rep) = span.get("suggested_replacement").and_then(|r| r.as_str()) else {
                    continue;
                };
                let (Some(file), Some(start), Some(end)) = (
                    span.get("file_name").and_then(|f| f.as_str()),
                    span.get("byte_start").and_then(|b| b.as_u64()),
                    span.get("byte_end").and_then(|b| b.as_u64()),
                ) else {
                    continue;
                };
                found.push(Suggestion {
                    file: file.to_string(),
                    start: start as usize,
                    end: end as usize,
                    replacement: rep.to_string(),
                    applicability: span
                        .get("suggestion_applicability")
                        .and_then(|a| a.as_str())
                        .unwrap_or("Unspecified")
                        .to_string(),
                });
            }
        }
    }
    found
}

/// Apply every suggestion for `src/lib.rs` at once (back-to-front so earlier byte
/// offsets stay valid), then accept the edit only if the checker passes.
///
/// Returns true when the repair was kept.
fn try_compiler_guided_repair(cargo: &str, ws: &Path, checker: &str) -> bool {
    let lib = ws.join("src").join("lib.rs");
    let Ok(original) = std::fs::read_to_string(&lib) else {
        return false;
    };

    let sugg: Vec<Suggestion> = collect_suggestions(cargo, ws)
        .into_iter()
        .filter(|s| s.file.replace('\\', "/").ends_with("src/lib.rs"))
        .collect();
    let Some(patched) =
        ai_assistant::self_correction::machine_fix::apply_suggestions(&original, &sugg)
    else {
        return false;
    };
    let applied: Vec<String> = sugg
        .iter()
        .map(|s| format!("{} ({})", s.replacement.trim(), s.applicability))
        .collect();

    if std::fs::write(&lib, &patched).is_err() {
        return false;
    }
    // The tests — not the compiler — decide whether this edit was real.
    let (ok, _) = verify_crate_verbose(cargo, ws, checker);
    if ok {
        if std::env::var("AGENTIC_DEBUG").is_ok() {
            println!(
                "    [dbg] compiler-guided repair ACCEPTED: {}",
                applied.join(", ")
            );
        }
        true
    } else {
        let _ = std::fs::write(&lib, original); // reject: leave the model's code alone
        if std::env::var("AGENTIC_DEBUG").is_ok() {
            println!(
                "    [dbg] compiler-guided repair rejected (tests still fail): {}",
                applied.join(", ")
            );
        }
        false
    }
}

fn autofix_enabled() -> bool {
    matches!(
        std::env::var("AI_BENCH_AUTOFIX").ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// Markers that mean "the model stopped before finishing", not "the model got it
/// wrong". Detecting them matters because **the compiler is blind to them**:
/// `todo!()` and `unimplemented!()` type-check as `!`, so `cargo build` reports
/// success and an agent that trusts the compiler concludes it is done. That is
/// exactly what happened under `AI_BENCH_PRECHEW` (V255): two `todo!()` left in
/// place, a green build, and a confident agent.
const INCOMPLETE_MARKERS: &[&str] = &["todo!", "unimplemented!"];

/// What an unfinished artifact looks like: the marker and how many are left.
fn incompleteness(src: &str) -> Option<(&'static str, usize)> {
    for marker in INCOMPLETE_MARKERS {
        let n = src.matches(marker).count();
        if n > 0 {
            return Some((marker, n));
        }
    }
    None
}

/// Instruction handed back to the agent when it left the work unfinished. This is
/// information the compiler could never have given it.
fn unfinished_prompt(marker: &str, count: usize) -> String {
    format!(
        "Your implementation is INCOMPLETE: `src/lib.rs` still contains {count} \
         `{marker}` placeholder(s). Note these COMPILE, so a successful `cargo build` \
         does not mean the task is done. Read the file, replace every `{marker}` with \
         a real working implementation, and run cargo test."
    )
}

/// Compiles and tests a scaffolded crate, returning the cargo output as well
/// as the verdict, so a scaffolding loop can hand the compiler's own errors
/// back to the model.
///
/// The doc used to open with "same as `verify_crate`", naming a function that
/// no longer exists under that name -- which told a reader to go and compare
/// against nothing.
fn verify_crate_verbose(cargo: &str, ws: &Path, checker: &str) -> (bool, String) {
    let lib = ws.join("src").join("lib.rs");
    let Ok(src) = std::fs::read_to_string(&lib) else {
        return (false, "src/lib.rs is missing".to_string());
    };
    let full =
        format!("{src}\n\n#[cfg(test)]\nmod harness_checker {{\n    use super::*;\n{checker}}}\n");
    if std::fs::write(&lib, &full).is_err() {
        return (false, "could not write src/lib.rs".to_string());
    }
    // `--lib` and not a bare `cargo test`: what we are verifying is the checker module
    // appended above, which lives in the lib target. A bare `cargo test` ALSO runs
    // doctests, and that made the verdict depend on `rustdoc` being installed — on a
    // toolchain without it (observed here: components are cargo/clippy/rust-std/rustc/
    // rustfmt, no rustdoc) cargo exits non-zero *after every assertion has passed*:
    //
    //     test result: ok. 1 passed; 0 failed
    //     error: the 'rustdoc.exe' binary ... is not applicable to this toolchain
    //     error: doctest failed
    //
    // Read as a verdict, that is "the model got it wrong" — or, in `checker_adequacy`,
    // "our own oracle rejects its own reference implementation". Neither was true.
    let out = run_capture(
        cargo,
        &[
            "test".to_string(),
            "--lib".to_string(),
            "--quiet".to_string(),
        ],
        ws,
        CARGO_TIMEOUT,
    );
    let _ = std::fs::write(&lib, src); // restore the model's own file
    (out.starts_with("exit_code=0"), out)
}

/// How many verify→retry rounds the agent gets (`AI_BENCH_SCAFFOLD`, default 1 =
/// no scaffolding, a single shot). This is the BACKLOG's central hypothesis —
/// "agentic scaffolding compensates for a weaker local model, at the cost of
/// time" — expressed as an A/B knob: same model, same tasks, only the number of
/// verify→feedback→retry rounds changes.
fn scaffold_rounds() -> usize {
    std::env::var("AI_BENCH_SCAFFOLD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(1)
}

/// Multi-agent lever (`AI_BENCH_CRITIC=1`): a SECOND agent in a reviewer role reads
/// the task and the produced code and reports defects, and that critique — rather
/// than the compiler's output — is what the coder gets for its retry.
///
/// This is the qualitatively different thing the BACKLOG's multi-agent lever
/// promises: the compiler can only report what fails to build or assert, while a
/// reviewer can catch code that compiles happily and is simply wrong.
fn critic_enabled() -> bool {
    matches!(
        std::env::var("AI_BENCH_CRITIC").ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// Ask the reviewer agent to critique `code` against `task`. Returns None when the
/// reviewer approves (or cannot be reached), so the caller can skip a pointless
/// revision round.
fn critique(task: &str, code: &str, cargo_output: &str) -> Option<String> {
    let mut a = crate::bench_util::bench_assistant();
    a.clear_conversation();
    let prompt = format!(
        "You are a meticulous Rust code reviewer. Review the implementation below \
         against its specification.\n\n\
         SPECIFICATION:\n{task}\n\n\
         CURRENT src/lib.rs:\n```rust\n{code}\n```\n\n\
         The build/test output was:\n{}\n\n\
         If the code fully satisfies the specification and compiles, reply with exactly \
         APPROVED and nothing else. Otherwise list the concrete defects as short bullet \
         points, naming the specific item (function, type, signature, behaviour) that is \
         wrong and what it should be. Do not write the corrected code.",
        cargo_output.chars().take(1200).collect::<String>()
    );
    match a.generate_sync(prompt, "") {
        Ok(r) if !r.trim().is_empty() && !r.trim().to_uppercase().starts_with("APPROVED") => {
            Some(r)
        }
        _ => None,
    }
}

/// Turn a failing cargo run into a retry instruction for the model. The hidden
/// checker itself is NOT revealed — only the compiler/test output, which is what
/// a developer would see.
fn retry_prompt(cargo_output: &str) -> String {
    let tail: String = cargo_output.chars().take(2500).collect();
    format!(
        "Your code was compiled and tested against a hidden test suite, and it FAILED. \
         Here is the exact cargo output:\n\n{tail}\n\n\
         Fix `src/lib.rs` so it compiles and satisfies the requirements of the original task. \
         Re-read the file first if you need to, write the corrected version, and run cargo test."
    )
}

/// Tools for the Rust workspace: file I/O plus a cargo-only run_command.
fn build_rust_tools(ws: std::path::PathBuf, cargo: &'static str) -> ToolRegistry {
    let mut reg = ToolRegistry::new();

    {
        let w = ws.clone();
        let def = ToolBuilder::new("write_file", "Create or overwrite a file in the crate.")
            .required_string(
                "path",
                "Path relative to the crate root, e.g. \"src/lib.rs\"",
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
                let full = safe_join(&w, path).map_err(ToolError::ExecutionFailed)?;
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

    {
        let w = ws.clone();
        let def = ToolBuilder::new("read_file", "Read a file from the crate.")
            .required_string("path", "Path relative to the crate root")
            .category("filesystem")
            .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |call: &ToolCall| {
                let path = call
                    .get_string("path")
                    .ok_or_else(|| ToolError::MissingParameter("path".into()))?;
                let full = safe_join(&w, path).map_err(ToolError::ExecutionFailed)?;
                match std::fs::read_to_string(&full) {
                    Ok(c) => Ok(ToolOutput::text(c)),
                    Err(e) => Ok(ToolOutput::text(format!("(could not read {path}: {e})"))),
                }
            });
        reg.register(def, handler);
    }

    {
        let w = ws.clone();
        let def = ToolBuilder::new("list_dir", "List the files in the crate.")
            .category("filesystem")
            .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |_call: &ToolCall| {
                let mut names: Vec<String> = Vec::new();
                for sub in ["", "src"] {
                    let dir = if sub.is_empty() {
                        w.clone()
                    } else {
                        w.join(sub)
                    };
                    if let Ok(rd) = std::fs::read_dir(&dir) {
                        for e in rd.flatten() {
                            let n = e.file_name().to_string_lossy().into_owned();
                            names.push(if sub.is_empty() {
                                n
                            } else {
                                format!("{sub}/{n}")
                            });
                        }
                    }
                }
                names.sort();
                Ok(ToolOutput::text(names.join("\n")))
            });
        reg.register(def, handler);
    }

    {
        let w = ws.clone();
        let def = ToolBuilder::new(
            "run_command",
            "Run a cargo command in the crate (cargo build / cargo test / cargo check).",
        )
        .required_string("command", "The command line, e.g. \"cargo test\"")
        .category("shell")
        .build();
        let handler: Arc<dyn Fn(&ToolCall) -> Result<ToolOutput, ToolError> + Send + Sync> =
            Arc::new(move |call: &ToolCall| {
                let cmd = call
                    .get_string("command")
                    .ok_or_else(|| ToolError::MissingParameter("command".into()))?;
                let parts: Vec<String> = cmd.split_whitespace().map(|s| s.to_string()).collect();
                if parts.first().map(|s| s.as_str()) != Some("cargo") {
                    return Ok(ToolOutput::text(
                        "(only cargo commands are allowed here, e.g. \"cargo test\")".to_string(),
                    ));
                }
                const ALLOWED_SUB: &[&str] = &["build", "test", "check"];
                let sub = parts.get(1).map(|s| s.as_str()).unwrap_or("");
                if !ALLOWED_SUB.contains(&sub) {
                    return Ok(ToolOutput::text(format!(
                        "(cargo subcommand not allowed: '{sub}'. Allowed: build, test, check)"
                    )));
                }
                // Cap output so a wall of compiler errors can't blow up the context.
                let out = run_capture(cargo, &parts[1..], &w, CARGO_TIMEOUT);
                let trimmed: String = out.chars().take(4000).collect();
                Ok(ToolOutput::text(trimmed))
            });
        reg.register(def, handler);
    }

    reg
}

// ─── Information lever: a KnowledgeProvider of Rust idioms ────────────────────
//
// Two "more attempts" levers (verify→retry, best-of-N) both failed to rescue a
// weak model. The remaining hypothesis is that what a small model lacks is
// INFORMATION, not chances. `AutonomousAgent` has a built-in hook for exactly
// that: `KnowledgeProvider::enrich(query)` is called before every iteration and
// its output injected as a system message.
//
// IMPORTANT for the validity of the experiment: these snippets are generic Rust
// PATTERNS (a cheat-sheet), never solutions to the benchmark tasks. Handing the
// model the answer would measure nothing.

/// (keywords that must appear in the task text, worked example of the pattern)
const RUST_IDIOMS: &[(&[&str], &str)] = &[
    (
        &["generic", "largest", "any type"],
        "// Generic function with trait bounds:\n\
         pub fn count_above<T: PartialOrd + Copy>(xs: &[T], limit: T) -> usize {\n    \
             xs.iter().filter(|x| **x > limit).count()\n\
         }",
    ),
    (
        &["trait", "shape", "impl", "dyn"],
        "// A trait, two implementors, and dynamic dispatch:\n\
         pub trait Weigh { fn grams(&self) -> f64; }\n\
         pub struct Apple { pub n: f64 }\n\
         impl Apple { pub fn new(n: f64) -> Self { Apple { n } } }\n\
         impl Weigh for Apple { fn grams(&self) -> f64 { self.n } }\n\
         // let items: Vec<Box<dyn Weigh>> = vec![Box::new(Apple::new(1.0))];",
    ),
    (
        &["lifetime", "longest", "string slice"],
        "// Explicit lifetime tying the output to both inputs:\n\
         pub fn pick<'a>(a: &'a str, b: &'a str, first: bool) -> &'a str {\n    \
             if first { a } else { b }\n\
         }",
    ),
    (
        &["iterator", "yields", "collect", "countdown"],
        "// Implementing the Iterator trait:\n\
         pub struct Ups { n: u32 }\n\
         impl Ups { pub fn new() -> Self { Ups { n: 0 } } }\n\
         impl Iterator for Ups {\n    \
             type Item = u32;\n    \
             fn next(&mut self) -> Option<u32> {\n        \
                 self.n += 1;\n        \
                 if self.n > 3 { None } else { Some(self.n) }\n    \
             }\n\
         }",
    ),
    (
        &["option", "none", "result", "err", "error"],
        "// Option and Result:\n\
         pub fn half(x: i32) -> Option<i32> {\n    \
             if x % 2 == 0 { Some(x / 2) } else { None }\n\
         }\n\
         pub fn parse_one(s: &str) -> Result<i32, String> {\n    \
             s.parse::<i32>().map_err(|e| e.to_string())\n\
         }",
    ),
    (
        &["hashmap", "occurrences", "frequency", "map"],
        "// Counting into a HashMap with the entry API:\n\
         use std::collections::HashMap;\n\
         pub fn tally(xs: &[i32]) -> HashMap<i32, usize> {\n    \
             let mut m = HashMap::new();\n    \
             for x in xs { *m.entry(*x).or_insert(0) += 1; }\n    \
             m\n\
         }",
    ),
    (
        &["in place", "&mut vec", "dedup", "remove"],
        "// Mutating a Vec in place (borrow-checker friendly):\n\
         pub fn keep_positive(v: &mut Vec<i32>) {\n    \
             v.retain(|x| *x > 0);\n\
         }",
    ),
    (
        &["enum", "match", "variants"],
        "// Enum with derives, matched exhaustively:\n\
         #[derive(Clone, Copy, Debug, PartialEq)]\n\
         pub enum Color { Red, Blue }\n\
         pub fn code(c: Color) -> u8 {\n    \
             match c { Color::Red => 0, Color::Blue => 1 }\n\
         }",
    ),
    (
        &["builder", "chainable", "chained"],
        "// Builder with chained by-value setters:\n\
         pub struct Cfg { pub a: u32 }\n\
         pub struct CfgBuilder { a: u32 }\n\
         impl CfgBuilder {\n    \
             pub fn new() -> Self { CfgBuilder { a: 0 } }\n    \
             pub fn a(mut self, v: u32) -> Self { self.a = v; self }\n    \
             pub fn build(self) -> Cfg { Cfg { a: self.a } }\n\
         }",
    ),
    (
        &["struct", "stack", "push", "pop", "methods"],
        "// Struct with a constructor and methods:\n\
         pub struct Bag { items: Vec<i32> }\n\
         impl Bag {\n    \
             pub fn new() -> Self { Bag { items: Vec::new() } }\n    \
             pub fn add(&mut self, x: i32) { self.items.push(x); }\n    \
             pub fn take(&mut self) -> Option<i32> { self.items.pop() }\n    \
             pub fn len(&self) -> usize { self.items.len() }\n\
         }",
    ),
];

/// Injects Rust patterns relevant to the current task. Enabled with
/// `AI_BENCH_KNOWLEDGE=1`.
///
/// NOTE: the agent calls `enrich()` with the LAST user/tool message, which after
/// the first iteration is tool output ("wrote 143 bytes to src/lib.rs") rather
/// than the task. Matching on that alone injects almost nothing — measured, and it
/// silently turned the first version of this experiment into a no-op. So the
/// provider carries the task text it was built with and matches on task + query.
struct RustIdiomProvider {
    task: String,
}

impl KnowledgeProvider for RustIdiomProvider {
    // The agent now supplies the task alongside the latest message (V251), so the
    // provider no longer has to carry a copy of it just to retrieve sensibly.
    fn enrich(&self, query: &str) -> String {
        self.enrich_for_task(&self.task, query)
    }

    fn enrich_for_task(&self, task: &str, query: &str) -> String {
        let q = format!("{task} {query}").to_lowercase();
        let hits: Vec<&str> = RUST_IDIOMS
            .iter()
            .filter(|(keys, _)| keys.iter().any(|k| q.contains(k)))
            .map(|(_, snippet)| *snippet)
            .take(3) // keep the injection small; a wall of text hurts small models
            .collect();
        if std::env::var("AGENTIC_DEBUG").is_ok() {
            eprintln!(
                "    [dbg] knowledge: {} snippet(s) matched for query {:?}",
                hits.len(),
                query.chars().take(70).collect::<String>()
            );
        }
        if hits.is_empty() {
            String::new()
        } else {
            format!(
                "Reference Rust patterns that may be relevant (these are EXAMPLES of the \
                 syntax, not the answer — adapt them):\n\n{}",
                hits.join("\n\n")
            )
        }
    }

    fn name(&self) -> &str {
        "RustIdiomProvider"
    }
}

fn knowledge_enabled() -> bool {
    matches!(
        std::env::var("AI_BENCH_KNOWLEDGE").ok().as_deref(),
        Some("1") | Some("true")
    )
}

/// How many INDEPENDENT attempts a task gets (`AI_BENCH_SAMPLES`, default 1).
/// This is best-of-N: unlike the retry loop, each sample starts from a clean crate
/// with a fresh agent and no memory of the failure — it tests whether *sampling*
/// rescues a weak model where *feedback* did not. Pair it with `AI_BENCH_TEMP>0`,
/// or every sample is the same answer.
fn sample_count() -> usize {
    std::env::var("AI_BENCH_SAMPLES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(1)
}

fn run_rust_task(cargo: &'static str, task: &RustTask) -> Result<(), String> {
    let samples = sample_count();
    let mut last_err = String::new();
    for _ in 0..samples {
        match run_rust_task_once(cargo, task) {
            Ok(()) => return Ok(()),
            Err(e) => last_err = e,
        }
    }
    // The crash label is detected by PREFIX, so wrapping it in "all N samples failed"
    // would hide it and the lost run would be scored as the model being wrong.
    if samples > 1 && !crate::bench_stats::is_lost_run(&last_err) {
        Err(format!(
            "all {samples} independent samples failed; last: {last_err}"
        ))
    } else {
        Err(last_err)
    }
}

/// `AI_BENCH_PRECHEW=1`: deterministically hand the model the exact signature with a
/// `todo!()` body, so it supplies the ALGORITHM and not the Rust syntax.
///
/// This is not another persuasion lever — it removes a class of difficulty
/// mechanically. It therefore measures a **different, easier task**, and is off by
/// default so ordinary numbers stay comparable. Reported separately.
fn prechew_enabled() -> bool {
    matches!(
        std::env::var("AI_BENCH_PRECHEW").ok().as_deref(),
        Some("1") | Some("true")
    )
}

fn run_rust_task_once(cargo: &'static str, task: &RustTask) -> Result<(), String> {
    let task_text = task.prompt;
    let prechewing = prechew_enabled() && !task.prechew.is_empty();
    let seed = if prechewing {
        task.prechew
    } else {
        task.seed_lib
    };
    let ws = scaffold_crate(seed)?;

    let assistant = Arc::new(Mutex::new(crate::bench_util::bench_assistant()));
    let generator = make_generator(assistant);
    let policy = AgentPolicyBuilder::new()
        .autonomy(AutonomyLevel::Autonomous)
        .working_directory(ws.clone())
        .allow_path(ws.clone())
        .allow_command("cargo")
        .allow_tool("write_file")
        .allow_tool("read_file")
        .allow_tool("list_dir")
        .allow_tool("run_command")
        .build();
    let registry = build_rust_tools(ws.clone(), cargo);
    let mut builder = AutonomousAgent::builder("rust-coder", generator)
        .repair_unclosed_tool_calls(crate::bench_util::repair_unclosed_enabled())
        // The prompt of the bench has them, in the words its results were
        // measured with.
        .describe_tools(false)
        .max_iterations(MAX_ITERS)
        .system_prompt(RUST_SYSTEM_PROMPT)
        .policy(policy)
        .tool_registry(registry)
        .mode(OperationMode::Autonomous);
    if knowledge_enabled() {
        builder = builder.with_knowledge_provider(Arc::new(RustIdiomProvider {
            task: task_text.to_string(),
        }));
    }
    let mut agent = builder.build();

    // Scaffolding loop: run, verify by compiling+testing, and on failure hand the
    // model the compiler's own output and let it try again (AI_BENCH_SCAFFOLD).
    // The critic lever implies at least one revision round (that is the point of it),
    // unless the caller already asked for more.
    let rounds = if critic_enabled() {
        scaffold_rounds().max(2)
    } else {
        scaffold_rounds()
    };
    let mut iters = 0usize;
    let mut last_out = String::new();
    let mut passed = false;
    let mut unfinished: Option<(&'static str, usize)> = None;
    let mut repaired = false;
    for round in 0..rounds {
        let prompt = if round == 0 && prechewing {
            format!(
                "`src/lib.rs` ALREADY CONTAINS the required signature(s) with `todo!()` bodies. \
                 Do not change any signature — read the file and replace each `todo!()` with a \
                 working implementation, then run cargo test.\n\nTask: {}",
                task.prompt
            )
        } else if round == 0 {
            task.prompt.to_string()
        } else if let Some((marker, count)) = unfinished {
            // Highest-priority feedback: the model stopped early. Say so plainly —
            // the compiler said nothing because these placeholders type-check.
            unfinished_prompt(marker, count)
        } else if critic_enabled() {
            // Feed the REVIEWER's findings instead of the raw compiler output.
            let code = std::fs::read_to_string(ws.join("src").join("lib.rs"))
                .unwrap_or_else(|_| "<missing>".to_string());
            match critique(task.prompt, &code, &last_out) {
                Some(review) => format!(
                    "A reviewer inspected your implementation against the task and reported \
                     these problems:\n\n{review}\n\nFix `src/lib.rs` accordingly, then run \
                     cargo test."
                ),
                // Reviewer approved code that actually fails: fall back to the
                // compiler so the round is not wasted.
                None => retry_prompt(&last_out),
            }
        } else {
            retry_prompt(&last_out)
        };
        match crate::bench_stats::run_agent(&mut agent, &prompt) {
            Ok(r) => iters += r.iterations,
            Err(_) => iters += MAX_ITERS,
        }
        let (ok, out) = verify_crate_verbose(cargo, &ws, task.checker);
        passed = ok;
        last_out = out;
        // Before spending another model round, see whether rustc's own suggestions
        // repair it — accepted only if the CHECKER then passes, never on compilation.
        if !passed && autofix_enabled() && try_compiler_guided_repair(cargo, &ws, task.checker) {
            passed = true;
            repaired = true;
        }
        // Detect an UNFINISHED artifact separately from a wrong one. The compiler
        // cannot flag `todo!()`, so without this the retry round would hand the
        // model a green build and nothing to act on.
        unfinished = std::fs::read_to_string(ws.join("src").join("lib.rs"))
            .ok()
            .and_then(|src| incompleteness(&src));
        if passed {
            break;
        }
    }
    if std::env::var("AGENTIC_DEBUG").is_ok() && !passed {
        let src = std::fs::read_to_string(ws.join("src").join("lib.rs")).unwrap_or_default();
        println!(
            "    [dbg] final lib.rs: {} bytes, {} todo!() left
----
{}
----",
            src.len(),
            src.matches("todo!").count(),
            src.chars().take(900).collect::<String>()
        );
        println!(
            "    [dbg] cargo said:
----
{}
----",
            last_out.chars().take(1400).collect::<String>()
        );
    }
    let backend_died = crate::agentic_code::backend_failure(&agent);
    let _ = std::fs::remove_dir_all(&ws);

    // Checked only when the task did NOT pass: a run that produced working code despite
    // a failed round is real evidence, and discarding it would throw away a success.
    if let (false, Some(detail)) = (passed, backend_died) {
        return Err(crate::bench_stats::lost_run("a generation", &detail));
    }

    if passed {
        if repaired && std::env::var("AGENTIC_DEBUG").is_ok() {
            println!("    [dbg] task passed only AFTER compiler-guided repair");
        }
        Ok(())
    } else {
        Err(match unfinished {
            Some((marker, count)) => format!(
                "artifact INCOMPLETE after {rounds} round(s), {iters} agent iteration(s) —                  {count} `{marker}` placeholder(s) left (these compile, so the agent saw a green build)"
            ),
            None => format!(
                "cargo test failed after {rounds} round(s), {iters} agent iteration(s) —                  code did not compile or assertions failed"
            ),
        })
    }
}

// ─── Multi-step Rust (build -> extend -> refactor, one persistent crate) ──────
//
// Single-function Rust saturates exactly like single-function Python (7B and 14B
// both score 12/12 on the set above). What discriminates is sustaining a SEQUENCE
// of edits on one crate: the model must keep prior code compiling while adding to
// it, and — the hardest variant — REWRITE earlier code when a later step changes
// its shape (e.g. making a concrete type generic).

struct RustMultiTask {
    name: &'static str,
    steps: &'static [&'static str],
    checker: &'static str,
}

const RUST_MULTI_TASKS: &[RustMultiTask] = &[
    RustMultiTask {
        name: "shapes: trait then impls then aggregate",
        steps: &[
            "In `src/lib.rs`, define a public trait `Shape` with `area(&self) -> f64`, and a \
             public struct `Rect` (fields `w: f64`, `h: f64`) with a public `new(w, h)` \
             constructor implementing it. Run cargo test.",
            "Add a public struct `Circle` (field `radius: f64`) with a public `new(radius)` \
             constructor, also implementing `Shape` (area = PI * r * r). Keep `Rect` working. \
             Run cargo test.",
            "Add a public free function `total_area(shapes: &[Box<dyn Shape>]) -> f64` returning \
             the sum of the areas. Keep everything already there. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  let shapes: Vec<Box<dyn Shape>> = vec![Box::new(Rect::new(2.0, 3.0)), Box::new(Circle::new(1.0))];\n        \
                  assert!((total_area(&shapes) - (6.0 + std::f64::consts::PI)).abs() < 1e-9);\n        \
                  assert!((Rect::new(2.0, 2.0).area() - 4.0).abs() < 1e-9);\n    }\n",
    },
    RustMultiTask {
        name: "stack: concrete then generic (must rewrite)",
        steps: &[
            "In `src/lib.rs`, define a public struct `Stack` holding a Vec<i32>, with public \
             `new()`, `push(&mut self, x: i32)` and `pop(&mut self) -> Option<i32>`. Run cargo test.",
            "Add public methods `len(&self) -> usize` and `peek(&self) -> Option<&i32>`. Keep the \
             existing ones. Run cargo test.",
            "Now make the whole thing GENERIC: `Stack<T>` must work for any element type, so \
             rewrite the struct and all its methods accordingly (push takes T, pop returns \
             Option<T>, peek returns Option<&T>). Everything must still compile. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  let mut s: Stack<i32> = Stack::new();\n        \
                  s.push(1);\n        s.push(2);\n        \
                  assert_eq!(s.len(), 2);\n        \
                  assert_eq!(s.peek(), Some(&2));\n        \
                  assert_eq!(s.pop(), Some(2));\n        \
                  let mut t: Stack<bool> = Stack::new();\n        \
                  t.push(true);\n        \
                  assert_eq!(t.pop(), Some(true));\n        \
                  assert_eq!(t.len(), 0);\n    }\n",
    },
    RustMultiTask {
        name: "errors: Option then custom error type",
        steps: &[
            "In `src/lib.rs`, write a public function `parse_pair(s: &str) -> Option<(i32, i32)>` \
             that parses a string like 3,4 (two integers separated by a comma) into a tuple, \
             returning None when it cannot. Run cargo test.",
            "Define a public enum `ParseErr` with variants `Missing` and `NotANumber`, and change \
             `parse_pair` to return `Result<(i32, i32), ParseErr>` instead: `Missing` when there \
             is no comma, `NotANumber` when a side is not an integer. Derive Debug and PartialEq \
             on the enum. Run cargo test.",
            "Add a public function `sum_pair(s: &str) -> Result<i32, ParseErr>` that uses \
             `parse_pair` and returns the sum of the two numbers. Keep everything. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(parse_pair(\"3,4\"), Ok((3, 4)));\n        \
                  assert_eq!(parse_pair(\"7\"), Err(ParseErr::Missing));\n        \
                  assert_eq!(parse_pair(\"a,2\"), Err(ParseErr::NotANumber));\n        \
                  assert_eq!(sum_pair(\"10,5\"), Ok(15));\n        \
                  assert!(sum_pair(\"x\").is_err());\n    }\n",
    },
    RustMultiTask {
        name: "builder pattern with validation",
        steps: &[
            "In `src/lib.rs`, define a public struct `Server` with public fields `port: u16` and \
             `retries: u32`, plus a public `new(port: u16, retries: u32)` constructor. Run cargo test.",
            "Add a public struct `ServerBuilder` with a public `new()` returning a builder whose \
             defaults are port 80 and retries 0, chainable methods `port(self, p: u16) -> Self` and \
             `retries(self, r: u32) -> Self`, and `build(self) -> Server`. Keep `Server`. Run cargo test.",
            "Change `build` to `build(self) -> Result<Server, String>`, returning Err when the port \
             is 0. Everything else must keep working. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  let s = ServerBuilder::new().port(8080).retries(3).build().unwrap();\n        \
                  assert_eq!(s.port, 8080);\n        \
                  assert_eq!(s.retries, 3);\n        \
                  let d = ServerBuilder::new().build().unwrap();\n        \
                  assert_eq!(d.port, 80);\n        \
                  assert_eq!(d.retries, 0);\n        \
                  assert!(ServerBuilder::new().port(0).build().is_err());\n    }\n",
    },
    RustMultiTask {
        name: "matrix ops accumulate",
        steps: &[
            "In `src/lib.rs`, write a public function `transpose(m: &Vec<Vec<i32>>) -> Vec<Vec<i32>>` \
             returning the transpose of the matrix. Run cargo test.",
            "Add a public function `identity(n: usize) -> Vec<Vec<i32>>` returning the n by n \
             identity matrix. Keep `transpose`. Run cargo test.",
            "Add a public function `multiply(a: &Vec<Vec<i32>>, b: &Vec<Vec<i32>>) -> Vec<Vec<i32>>` \
             returning the matrix product. Keep everything already there. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(transpose(&vec![vec![1, 2], vec![3, 4]]), vec![vec![1, 3], vec![2, 4]]);\n        \
                  assert_eq!(identity(2), vec![vec![1, 0], vec![0, 1]]);\n        \
                  assert_eq!(multiply(&vec![vec![1, 2]], &vec![vec![3], vec![4]]), vec![vec![11]]);\n        \
                  let m = vec![vec![1, 2], vec![3, 4]];\n        \
                  assert_eq!(multiply(&m, &identity(2)), m);\n    }\n",
    },
    RustMultiTask {
        name: "trait then generic over it",
        steps: &[
            "In `src/lib.rs`, define a public trait `Score` with a method `score(&self) -> i32`, \
             and a public struct `Player` (public field `points: i32`) with a public `new(points)` \
             constructor implementing it (score returns points). Run cargo test.",
            "Add a public struct `Team` (public field `members: Vec<Player>`) with a public \
             `new(members: Vec<Player>)` constructor, also implementing `Score` — a team's score is \
             the sum of its members' scores. Keep `Player`. Run cargo test.",
            "Add a public GENERIC function `best<T: Score>(items: &[T]) -> Option<i32>` returning \
             the highest score among the items, or None when empty. Keep everything. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  let p = Player::new(7);\n        \
                  assert_eq!(p.score(), 7);\n        \
                  let t = Team::new(vec![Player::new(2), Player::new(5)]);\n        \
                  assert_eq!(t.score(), 7);\n        \
                  assert_eq!(best(&[Player::new(1), Player::new(9)]), Some(9));\n        \
                  let empty: Vec<Player> = vec![];\n        \
                  assert_eq!(best(&empty), None);\n    }\n",
    },
    // ── The four below are the harder set (V273) ────────────────────────────────
    //
    // The six above stopped separating models: measured at three repeats, the 14B and
    // the 30B both score 6.00/6 with sd 0.00. They are all ADDITIVE — every step adds
    // to what the last one built, so a model that can write each piece in isolation
    // passes without ever revisiting a decision.
    //
    // These four are not additive. In each, a late step INVALIDATES an earlier one: a
    // method is renamed and its callers must be re-pointed, an enum grows a variant that
    // makes an existing match non-exhaustive, a signature becomes fallible so every call
    // site has to handle it. That is the capability the category claims to measure —
    // carrying state across edits — and the additive set never asked for it.
    RustMultiTask {
        name: "counter: rename a method and re-point its callers",
        steps: &[
            "In `src/lib.rs`, define a public struct `Counter` with a public field `total: i32`, \
             a public `new()` starting at zero, and a public method `add(&mut self, n: i32)` that \
             adds n to the total. Run cargo test.",
            "Add a public FREE function (not a method) `sum_all(cs: &mut [Counter], n: i32)` that calls `add` with n \
             on every counter in the slice. Keep `Counter` as it is. Run cargo test.",
            "Add a public free function `largest(cs: &[Counter]) -> i32` returning the biggest total, \
             or zero when the slice is empty. Keep everything. Run cargo test.",
            "Now RENAME `add` to `bump` and make it RETURN the new total: \
             `bump(&mut self, n: i32) -> i32`. Every existing caller must be updated so the crate \
             still compiles — and `sum_all` must change to `sum_all(cs: &mut [Counter], n: i32) \
             -> i32`, returning the sum of the totals `bump` gave back. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  let mut c = Counter::new();\n        \
                  assert_eq!(c.bump(3), 3);\n        \
                  assert_eq!(c.bump(2), 5);\n        \
                  let mut cs = vec![Counter::new(), Counter::new()];\n        \
                  cs[0].bump(5);\n        \
                  assert_eq!(sum_all(&mut cs, 10), 25);\n        \
                  assert_eq!(cs[0].total, 15);\n        \
                  assert_eq!(largest(&cs), 15);\n        \
                  let none: Vec<Counter> = vec![];\n        \
                  assert_eq!(largest(&none), 0);\n    }\n",
    },
    RustMultiTask {
        name: "state machine: a new variant breaks the old match",
        steps: &[
            "In `src/lib.rs`, define a public enum `State` with variants `Idle` and `Running`, \
             deriving Debug, Clone, Copy and PartialEq, and a public FREE function (not a \
             method) `next(s: State) -> State` where Idle becomes Running and Running becomes Idle. \
             Run cargo test.",
            "Add a public free function `run_n(s: State, n: usize) -> State` that applies `next` n \
             times. Keep everything. Run cargo test.",
            "Add a THIRD variant `Paused`, and change the transitions: Idle becomes Running, \
             Running becomes Paused, Paused becomes Running. The existing match must be made \
             exhaustive again and `run_n` must keep working. Run cargo test.",
            "Add a public free function `count_running(states: &[State]) -> usize` returning how many \
             of them are Running. Keep everything. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(next(State::Idle), State::Running);\n        \
                  assert_eq!(next(State::Running), State::Paused);\n        \
                  assert_eq!(next(State::Paused), State::Running);\n        \
                  assert_eq!(run_n(State::Idle, 3), State::Running);\n        \
                  assert_eq!(run_n(State::Idle, 0), State::Idle);\n        \
                  assert_eq!(count_running(&[State::Running, State::Idle, State::Paused, State::Running]), 2);\n    }\n",
    },
    RustMultiTask {
        name: "ledger: an infallible API becomes fallible",
        steps: &[
            "In `src/lib.rs`, define a public struct `Ledger` holding a private Vec<i32>, with a \
             public `new()`, a public `push(&mut self, v: i32)` and a public `sum(&self) -> i32`. \
             Run cargo test.",
            "Add a public FREE function (not a method) `apply(l: &mut Ledger, vs: &[i32])` that pushes every value in \
             the slice. Keep `Ledger` as it is. Run cargo test.",
            "Add a public method `entries(&self) -> &[i32]` exposing the values, and rewrite `sum` \
             so it goes through `entries` instead of touching the field directly. Run cargo test.",
            "Now `push` must REJECT negative values: change it to \
             `push(&mut self, v: i32) -> Result<(), i32>`, returning Err with the offending value \
             and storing nothing in that case. `apply` must become \
             `apply(l: &mut Ledger, vs: &[i32]) -> Result<(), i32>` and STOP at the first negative, \
             keeping everything pushed before it. Every caller must compile. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  let mut l = Ledger::new();\n        \
                  assert!(l.push(4).is_ok());\n        \
                  assert_eq!(l.push(-1), Err(-1));\n        \
                  assert_eq!(l.entries(), &[4]);\n        \
                  assert_eq!(l.sum(), 4);\n        \
                  let mut m = Ledger::new();\n        \
                  assert!(apply(&mut m, &[1, 2, 3]).is_ok());\n        \
                  assert_eq!(m.sum(), 6);\n        \
                  assert_eq!(apply(&mut m, &[5, -2, 7]), Err(-2));\n        \
                  assert_eq!(m.entries(), &[1, 2, 3, 5]);\n    }\n",
    },
    RustMultiTask {
        name: "scores: concrete function becomes generic over a late trait",
        steps: &[
            "In `src/lib.rs`, define a public struct `Player` with a public field `pts: i32` and a \
             public `new(pts: i32)` constructor, plus a public free function \
             `best(items: &[Player]) -> i32` returning the highest `pts`, or zero when empty. \
             Run cargo test.",
            "Add a public trait `Scored` with a method `score(&self) -> i32`, and implement it for \
             `Player` (returning `pts`). Leave `best` alone for now. Run cargo test.",
            "Add a public struct `Team` with a public field `total: i32`, a public \
             `new(total: i32)` constructor, and an implementation of `Scored`. Run cargo test.",
            "Now make `best` GENERIC: `best<T: Scored>(items: &[T]) -> i32`, using `score` rather \
             than the field, so it works for both `Player` and `Team`. Run cargo test.",
            "Add a public free function `ranked<T: Scored>(items: &[T]) -> Vec<i32>` returning every \
             score sorted from highest to lowest. Keep everything. Run cargo test.",
        ],
        checker: "    #[test]\n    fn check() {\n        \
                  assert_eq!(best(&[Player::new(3), Player::new(9)]), 9);\n        \
                  assert_eq!(best(&[Team::new(4)]), 4);\n        \
                  let empty: Vec<Player> = vec![];\n        \
                  assert_eq!(best(&empty), 0);\n        \
                  assert_eq!(ranked(&[Player::new(1), Player::new(5), Player::new(3)]), vec![5, 3, 1]);\n        \
                  assert_eq!(Team::new(2).score(), 2);\n    }\n",
    },
];

fn run_rust_multi_task(cargo: &'static str, task: &RustMultiTask) -> Result<(), String> {
    let task_text = task.steps.join(" ");
    let ws = scaffold_crate("")?;

    let assistant = Arc::new(Mutex::new(crate::bench_util::bench_assistant()));
    let generator = make_generator(assistant);
    let policy = AgentPolicyBuilder::new()
        .autonomy(AutonomyLevel::Autonomous)
        .working_directory(ws.clone())
        .allow_path(ws.clone())
        .allow_command("cargo")
        .allow_tool("write_file")
        .allow_tool("read_file")
        .allow_tool("list_dir")
        .allow_tool("run_command")
        .build();
    let registry = build_rust_tools(ws.clone(), cargo);
    let mut builder = AutonomousAgent::builder("rust-coder", generator)
        .repair_unclosed_tool_calls(crate::bench_util::repair_unclosed_enabled())
        // The prompt of the bench has them, in the words its results were
        // measured with.
        .describe_tools(false)
        .max_iterations(MAX_ITERS)
        .system_prompt(RUST_SYSTEM_PROMPT)
        .policy(policy)
        .tool_registry(registry)
        .mode(OperationMode::Autonomous);
    if knowledge_enabled() {
        builder = builder.with_knowledge_provider(Arc::new(RustIdiomProvider {
            task: task_text.to_string(),
        }));
    }
    let mut agent = builder.build();

    let mut total_iters = 0usize;
    for (i, step) in task.steps.iter().enumerate() {
        let prompt = format!("Step {}/{}: {}", i + 1, task.steps.len(), step);
        match crate::bench_stats::run_agent(&mut agent, &prompt) {
            Ok(r) => total_iters += r.iterations,
            Err(_) => total_iters += MAX_ITERS,
        }
    }

    // A step whose generation never came back says nothing about the model, and
    // scoring it as a failure would blame the model for the runner falling over
    // (the llama.cpp sampler abort — see `agentic_test_gen`). The loop above
    // swallows `agent.run` errors into the iteration count, so the conversation is
    // the only place that evidence survives.
    if let Some(detail) = crate::agentic_code::backend_failure(&agent) {
        let _ = std::fs::remove_dir_all(&ws);
        return Err(crate::bench_stats::lost_run("a step's generation", &detail));
    }

    // `_verbose` rather than `verify_crate`, because a multi-step failure is the one
    // that most needs the artifact: "lost state or broke compilation across edits" does
    // not say WHICH, and this runner was the only agentic one with no debug dump — so
    // diagnosing it meant reproducing the whole sequence by hand.
    let (mut passed, cargo_out) = verify_crate_verbose(cargo, &ws, task.checker);

    // `AI_BENCH_AUTOFIX=1`: rustc's own suggestions, applied speculatively and kept only
    // if the CHECKER then passes. Off by default, like every other lever, so plain
    // numbers stay comparable.
    //
    // Wired here because of a measured case, not a hunch. On `ledger`, qwen2.5-coder:14b
    // produced logically CORRECT code and failed on `Ok((` — an unclosed delimiter it
    // never repaired across four steps of running `cargo test`. That is not a reasoning
    // failure and no amount of retrying fixes it (the task sits at p = 0, where the
    // blind-retry projection is flat by construction). It is exactly the class rustc
    // points straight at, so it is the sharpest available test of whether scaffolding
    // that REPAIRS — rather than scaffolding that merely re-rolls — can move a task off
    // zero. The single-step runner has had this since V255; multi-step never did.
    let mut repaired = false;
    if !passed && autofix_enabled() && try_compiler_guided_repair(cargo, &ws, task.checker) {
        passed = true;
        repaired = true;
    }
    if repaired && std::env::var("AGENTIC_DEBUG").is_ok() {
        println!("    [dbg] multi-step task passed only AFTER compiler-guided repair");
    }

    if !passed && std::env::var("AGENTIC_DEBUG").is_ok() {
        let src = std::fs::read_to_string(ws.join("src").join("lib.rs")).unwrap_or_default();
        println!(
            "    [dbg] final lib.rs after {} steps ({} bytes):\n----\n{}\n----",
            task.steps.len(),
            src.len(),
            src.chars().take(1600).collect::<String>()
        );
        println!(
            "    [dbg] cargo said:\n----\n{}\n----",
            cargo_out.chars().take(1600).collect::<String>()
        );
    }
    let _ = std::fs::remove_dir_all(&ws);

    if passed {
        Ok(())
    } else {
        Err(format!(
            "cargo test failed after {} steps ({total_iters} iters) — lost state or broke compilation across edits",
            task.steps.len()
        ))
    }
}

pub(crate) fn tests_agentic_rust_multi() -> CategoryResult {
    println!(
        "\n{}",
        bold(&cyan(
            "▶ Multi-step RUST coding (build → extend → refactor)"
        ))
    );
    let mut results = Vec::new();

    let cargo = cargo_cmd();
    if !crate::bench_util::backend_reachable() || cargo.is_none() {
        let why = if cargo.is_none() {
            "cargo not available"
        } else {
            "backend not reachable"
        };
        println!("  {} skipping agentic-rust-multi ({why})", yellow("SKIP"));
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
            name: "agentic_rust_multi".to_string(),
            results,
        };
    }
    let cargo = cargo.unwrap();
    println!("  backend: {}", crate::bench_util::bench_label());
    crate::bench_util::warn_if_cpu_offloaded();

    // Scored as a pass RATE over interleaved repeats, like `agentic_test_gen`.
    //
    // Six tasks judged once each is what produced "the 14B is dominated" and then
    // its retraction: a one-task gap between two models is inside the ±1 noise band
    // of single runs, so the category could not tell a real difference from a coin
    // landing the same way twice. See `bench_stats`.
    let repeats = crate::bench_util::bench_repeats();
    let tasks: Vec<&RustMultiTask> = RUST_MULTI_TASKS
        .iter()
        .filter(|t| crate::should_run(&format!("rust multi: {}", t.name)))
        .collect();
    let outcomes = crate::bench_stats::run_interleaved(
        &tasks,
        |t| format!("rust multi: {}", t.name),
        repeats,
        |t| run_rust_multi_task(cargo, t),
    );

    results.extend(crate::bench_stats::to_results(&outcomes, repeats));
    crate::bench_stats::print_summary(
        "agentic_rust_multi",
        "tasks carried across every step (cargo-verified)",
        &[(
            "cargo test failed after",
            "lost state or broke compilation across steps",
        )],
        &outcomes,
        repeats,
    );

    CategoryResult {
        name: "agentic_rust_multi".to_string(),
        results,
    }
}

pub(crate) fn tests_agentic_rust() -> CategoryResult {
    println!(
        "\n{}",
        bold(&cyan("▶ Agentic RUST coding (cargo test as the verifier)"))
    );
    let mut results = Vec::new();

    let cargo = cargo_cmd();
    if !crate::bench_util::backend_reachable() || cargo.is_none() {
        let why = if cargo.is_none() {
            "cargo not available"
        } else {
            "backend not reachable"
        };
        println!("  {} skipping agentic-rust ({why})", yellow("SKIP"));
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
            name: "agentic_rust".to_string(),
            results,
        };
    }
    let cargo = cargo.unwrap();
    println!("  backend: {}", crate::bench_util::bench_label());
    crate::bench_util::warn_if_cpu_offloaded();

    let repeats = crate::bench_util::bench_repeats();
    let tasks: Vec<&RustTask> = RUST_TASKS
        .iter()
        .filter(|t| crate::should_run(&format!("rust: {}", t.name)))
        .collect();
    let outcomes = crate::bench_stats::run_interleaved(
        &tasks,
        |t| format!("rust: {}", t.name),
        repeats,
        |task| run_rust_task(cargo, task),
    );

    results.extend(crate::bench_stats::to_results(&outcomes, repeats));
    crate::bench_stats::print_summary(
        "agentic_rust",
        "tasks (cargo-verified)",
        &[
            ("artifact INCOMPLETE", "left a placeholder that compiles"),
            (
                "cargo test failed",
                "did not compile or the assertions failed",
            ),
        ],
        &outcomes,
        repeats,
    );

    CategoryResult {
        name: "agentic_rust".to_string(),
        results,
    }
}

// ─── Exposed for the `checker_adequacy` category ──────────────────────────────

/// Names of every single-step Rust task, so adequacy entries cannot silently
/// drift away from the tasks they claim to cover.
///
/// DERIVED from `RUST_TASKS` rather than typed out again. It used to be a
/// hand-maintained copy, and the copy is the drift: adding four multi-step tasks
/// in V273 left the twin list untouched, so the adequacy check reported that every
/// task had an audited oracle while four of them had none.
pub(crate) fn rust_task_names() -> Vec<&'static str> {
    RUST_TASKS.iter().map(|t| t.name).collect()
}

/// The assert suite a given task is scored with.
pub(crate) fn rust_task_checker(name: &str) -> Option<&'static str> {
    RUST_TASKS
        .iter()
        .find(|t| t.name == name)
        .map(|t| t.checker)
}

/// Is cargo usable?
pub(crate) fn cargo_available() -> bool {
    cargo_cmd().is_some()
}

/// Compile `snippet` with `checker` appended and report whether the tests pass.
/// This is the same oracle the benchmark applies to model output, so adequacy is
/// measured against the real thing rather than a copy of it.
/// Run `checker` against `snippet` and say what happened, **distinguishing a verdict
/// from a non-run**.
///
/// `Ok(true)` the checker accepted, `Ok(false)` it rejected, `Err(why)` the check never
/// executed — no cargo, scaffolding failed, or the build was killed on timeout.
///
/// The distinction is the whole point. This function used to return a bare `bool` and
/// collapse all three into `false`, which made `checker_adequacy` draw two wrong
/// conclusions from an infrastructure hiccup: the "accepts a correct impl" case reported
/// "the checker is too strict or simply wrong" when nothing had run, and — far worse —
/// every "rejects mutant" case **silently passed**, because a toolchain that never ran
/// looks exactly like a mutant being caught. An audit of our oracles that reports success
/// because it did not execute is the one failure mode it must not have.
pub(crate) fn verify_snippet_with_checker_checked(
    snippet: &str,
    checker: &str,
) -> Result<(bool, String), String> {
    let Some(cargo) = cargo_cmd() else {
        return Err("no cargo on PATH".to_string());
    };
    let ws = scaffold_crate(snippet).map_err(|e| format!("could not scaffold the crate: {e}"))?;
    // Private target dir, overriding `scaffold_crate`'s shared one. Adequacy runs 67
    // checks in a row, every crate is called `task`, and the sources differ only in
    // their bodies — so a shared artifact cache makes cargo reuse a stale build and the
    // verdict depends on what ran before. Observed exactly that: `ledger` passed alone
    // and failed inside the full category. Same reasoning as `scaffold_crate_files`, and
    // it costs a second here because these crates have no dependencies.
    let cfg = format!(
        "[build]\ntarget-dir = \"{}\"\n",
        ws.join("_target").to_string_lossy().replace('\\', "\\\\")
    );
    std::fs::write(ws.join(".cargo").join("config.toml"), cfg)
        .map_err(|e| format!("could not isolate the target dir: {e}"))?;
    let (passed, out) = verify_crate_verbose(cargo, &ws, checker);
    let _ = std::fs::remove_dir_all(&ws);
    // `run_capture` prefixes real completions with `exit_code=`. Anything else means the
    // process failed to launch or was killed on timeout, which is not a verdict about
    // the code.
    if !out.starts_with("exit_code=") {
        return Err(out
            .lines()
            .next()
            .unwrap_or("cargo produced no exit code")
            .to_string());
    }
    // The output travels with the verdict. Discarding it on `Ok(false)` is what made
    // the checker_adequacy flake opaque: "the checker REJECTED a correct implementation"
    // says nothing about WHY, and the difference between a compile error and a failed
    // assertion is the whole diagnosis.
    Ok((passed, out))
}

/// Names of the multi-step Rust tasks, for adequacy drift-checking. Derived, for the
/// reason given on [`rust_task_names`].
pub(crate) fn rust_multi_task_names() -> Vec<&'static str> {
    RUST_MULTI_TASKS.iter().map(|t| t.name).collect()
}

/// The assert suite a multi-step task is scored with.
pub(crate) fn rust_multi_task_checker(name: &str) -> Option<&'static str> {
    RUST_MULTI_TASKS
        .iter()
        .find(|t| t.name == name)
        .map(|t| t.checker)
}

/// Public wrappers so the test-generation category can reuse the same crate
/// scaffolding, tool set and cargo probe rather than duplicating them.
pub(crate) fn scaffold_crate_pub(seed_lib: &str) -> Result<std::path::PathBuf, String> {
    scaffold_crate(seed_lib)
}

pub(crate) fn build_rust_tools_pub(ws: std::path::PathBuf, cargo: &'static str) -> ToolRegistry {
    build_rust_tools(ws, cargo)
}

/// Scaffold a crate of SEVERAL files, for the editing category.
///
/// Every other category seeds a single `src/lib.rs`, which is enough when the task is
/// to write code. It is not enough to measure EDITING: half of that skill is finding
/// which file to touch, and a one-file crate hands the answer over for free. Paths are
/// relative to the crate root (`src/parser.rs`, `tests/existing.rs`, …) and their parent
/// directories are created as needed.
pub(crate) fn scaffold_crate_files(files: &[(&str, &str)]) -> Result<std::path::PathBuf, String> {
    let ws = scaffold_crate("")?;
    for (rel, contents) in files {
        // Reject absolute paths and traversal: these strings are ours, not a model's,
        // but the scaffolding is one `include!` away from being fed untrusted input.
        if std::path::Path::new(rel).is_absolute() || rel.contains("..") {
            return Err(format!("illegal seed path: {rel}"));
        }
        let path = ws.join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, contents).map_err(|e| e.to_string())?;
    }

    // Own target directory, unlike `scaffold_crate`'s shared one. Every crate here is
    // called `task` and they differ STRUCTURALLY — different module sets, different test
    // files — so sharing one set of build artifacts between them produced verdicts that
    // changed between identical runs: the same mutant judged "broke" once and "not done"
    // the next time, which in a benchmark is worse than being wrong consistently. These
    // crates have no dependencies, so a private target dir costs a second, not a build.
    let cfg = format!(
        "[build]\ntarget-dir = \"{}\"\n",
        ws.join("_target").to_string_lossy().replace('\\', "\\\\")
    );
    std::fs::write(ws.join(".cargo").join("config.toml"), cfg).map_err(|e| e.to_string())?;
    Ok(ws)
}

pub(crate) fn cargo_cmd_pub() -> Option<&'static str> {
    cargo_cmd()
}
