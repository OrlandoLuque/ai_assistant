// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! ai_optimize — Configuration optimizer CLI.
//!
//! Run with: `cargo run --bin ai_optimize --features full -- <command>`
//!
//! ## Commands
//!
//! ```text
//! ai_optimize run --tasks FILE --model NAME [--provider P] [--url URL] [--rounds N]
//!                                      Ask the model the tasks of FILE with N
//!                                      configurations (default: 10)
//! ai_optimize status                   Show phase, best config, arm stats
//! ai_optimize report [--html FILE] [--json]  Generate report
//! ai_optimize reset                    Clear optimizer state
//! ai_optimize arms                     List all bandit arms
//! ai_optimize version                  Show version info
//! ```

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ai_assistant::config_optimizer::{
    get_code_version, ConfigOptimizer, ConfigPoint, ConfigValue, OptimizationPhase,
    OptimizerConfig, RoundBudget,
};
use ai_assistant::{AiConfig, AiProvider, ChatMessage, RetryConfig};
use serde::{Deserialize, Serialize};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    match args.get(1).map(|s| s.as_str()) {
        Some("run") => cmd_run(&args[2..]),
        Some("status") => cmd_status(&args[2..]),
        Some("report") => cmd_report(&args[2..]),
        Some("reset") => cmd_reset(&args[2..]),
        Some("arms") => cmd_arms(&args[2..]),
        Some("version") => cmd_version(),
        Some("--help") | Some("-h") | None => {
            print_help();
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!(
                "{}Unknown command: {}. Run ai_optimize --help{}",
                RED, other, RESET
            );
            ExitCode::from(1)
        }
    }
}

// =============================================================================
// ANSI color helpers
// =============================================================================

const GREEN: &str = "\x1b[32m";
const RED: &str = "\x1b[31m";
const YELLOW: &str = "\x1b[33m";
const CYAN: &str = "\x1b[36m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";

fn state_path() -> PathBuf {
    let dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    dir.join(".ai_optimizer_state.json")
}

/// What is kept between runs, with what it was measured on: the scores of one
/// model, or of other tasks, say nothing about another.
#[derive(Serialize, Deserialize)]
struct State {
    measured_on: String,
    optimizer: ConfigOptimizer,
}

fn load(path: &Path) -> Result<State, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {}. Start with `ai_optimize run`", path.display(), e))?;
    serde_json::from_str(&text).map_err(|e| {
        format!(
            "{} cannot be read ({}). Until 0.2.655 it kept the scores of a formula and not of a \
             model: clear it with `ai_optimize reset`",
            path.display(),
            e
        )
    })
}

fn save(path: &Path, state: &State) -> Result<(), String> {
    let text = serde_json::to_string_pretty(state).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {}", path.display(), e))
}

/// The state, or what to say and leave with.
fn load_or_fail() -> Result<ConfigOptimizer, ExitCode> {
    load(&state_path())
        .map(|state| state.optimizer)
        .map_err(failed)
}

fn failed(error: String) -> ExitCode {
    eprintln!("{}Error: {}{}", RED, error, RESET);
    ExitCode::from(1)
}

/// A question whose answer is known.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Task {
    prompt: String,
    /// The answer is right if it has this text, whatever its capitals.
    expect: String,
}

fn read_tasks(path: &str) -> Result<Vec<Task>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let tasks: Vec<Task> = serde_json::from_str(&text)
        .map_err(|e| format!("{path}: {e}. It is a list of {{\"prompt\": …, \"expect\": …}}"))?;
    if tasks.is_empty() || tasks.iter().any(|task| task.expect.trim().is_empty()) {
        return Err(format!("{path}: every task needs an answer to expect"));
    }
    Ok(tasks)
}

/// The parameters that reach the model, with their usual value.
fn parameters() -> Vec<(String, ConfigValue)> {
    vec![
        ("temperature".to_string(), ConfigValue::Float(0.7)),
        ("top_p".to_string(), ConfigValue::Float(0.9)),
        ("max_reply_tokens".to_string(), ConfigValue::Uint(1024)),
    ]
}

/// `config` with what `point` says. A zero in the last two is «not set».
fn applied(config: &AiConfig, point: &ConfigPoint) -> AiConfig {
    let mut config = config.clone();
    if let Some(ConfigValue::Float(t)) = point.get("temperature") {
        config.temperature = *t as f32;
    }
    if let Some(ConfigValue::Float(p)) = point.get("top_p") {
        config.top_p = (*p > 0.0).then_some(p.min(1.0) as f32);
    }
    if let Some(ConfigValue::Uint(n)) = point.get("max_reply_tokens") {
        config.max_reply_tokens = u32::try_from(*n).ok().filter(|n| *n > 0);
    }
    config
}

/// The part of the tasks that the model gets right with this configuration.
fn score(
    tasks: &[Task],
    ask: &dyn Fn(&AiConfig, &str) -> Result<String, String>,
    config: &AiConfig,
    budget: &RoundBudget,
) -> Result<f64, String> {
    let mut config = config.clone();
    let mut right = 0;
    for task in tasks {
        if let Some(left) = budget.call()? {
            config.retry_config = RetryConfig::no_retry().with_attempt_timeout(Some(left));
        }
        let answer = ask(&config, &task.prompt)?.to_lowercase();
        right += usize::from(answer.contains(&task.expect.trim().to_lowercase()));
    }
    Ok(right as f64 / tasks.len() as f64)
}

fn ask_the_model(config: &AiConfig, prompt: &str) -> Result<String, String> {
    ai_assistant::llm_provider::provider_from_config(config.clone())
        .generate(&[ChatMessage::user(prompt)], "")
        .map_err(|e| format!("{e:#}"))
}

/// Up to `rounds` more rounds. It stops at the first question that cannot be
/// asked: a model that is not there has not failed the task.
fn optimize(
    optimizer: &mut ConfigOptimizer,
    rounds: usize,
    tasks: &[Task],
    config: &AiConfig,
    ask: &dyn Fn(&AiConfig, &str) -> Result<String, String>,
    mut each: impl FnMut(usize, &ai_assistant::config_optimizer::EvaluationResult),
) -> Result<(), String> {
    // The ablation comes back to its starting point in every round
    let known = RefCell::new(BTreeMap::new());
    let benchmark = |point: &ConfigPoint, budget: &RoundBudget| {
        let key = format!("{:?}", point.iter().collect::<BTreeMap<_, _>>());
        if let Some(score) = known.borrow().get(&key) {
            return Ok(*score);
        }
        let score = score(tasks, ask, &applied(config, point), budget)?;
        known.borrow_mut().insert(key, score);
        Ok(score)
    };
    for round in 1..=rounds {
        if optimizer.phase() == OptimizationPhase::Done {
            break;
        }
        let result = optimizer.run_round(&benchmark)?;
        each(round, &result);
    }
    Ok(())
}

// =============================================================================
// Commands
// =============================================================================

fn cmd_run(args: &[String]) -> ExitCode {
    let mut rounds = 10usize;
    let mut config = AiConfig::default();
    let mut tasks_file = None;
    let mut url = None;
    let (mut max_calls, mut timeout) = (0, 0);

    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        let Some(value) = rest.next() else {
            return failed(format!("{flag} requires a value"));
        };
        match flag.as_str() {
            "--rounds" | "-n" => match value.parse::<usize>() {
                Ok(n) => rounds = n,
                Err(_) => return failed("--rounds requires a number".to_string()),
            },
            "--max-calls" => match value.parse() {
                Ok(n) => max_calls = n,
                Err(_) => return failed("--max-calls requires a number".to_string()),
            },
            "--timeout" => match value.parse() {
                Ok(secs) => timeout = secs,
                Err(_) => return failed("--timeout requires a number of seconds".to_string()),
            },
            "--tasks" => tasks_file = Some(value),
            "--model" => config.selected_model = value.clone(),
            "--url" => url = Some(value),
            "--provider" => match serde_json::from_value::<AiProvider>(value.as_str().into()) {
                Ok(provider) => config.provider = provider,
                Err(e) => return failed(format!("--provider: {e}")),
            },
            _ => return failed(format!("Unknown flag: {flag}")),
        }
    }
    let Some(tasks_file) = tasks_file else {
        return failed("--tasks FILE says what to ask the model. See ai_optimize --help".into());
    };
    if config.selected_model.is_empty() {
        return failed("--model NAME says which model to ask".into());
    }
    if let Some(url) = url {
        let field = match config.provider {
            AiProvider::Ollama => &mut config.ollama_url,
            AiProvider::LMStudio => &mut config.lm_studio_url,
            AiProvider::TextGenWebUI => &mut config.text_gen_webui_url,
            AiProvider::KoboldCpp => &mut config.kobold_url,
            AiProvider::LocalAI => &mut config.local_ai_url,
            AiProvider::LlamaCpp => &mut config.llamacpp_url,
            AiProvider::VLLM => &mut config.vllm_url,
            _ => return failed("--url is for the providers of this machine".into()),
        };
        field.clone_from(url);
    }
    let tasks = match read_tasks(tasks_file) {
        Ok(tasks) => tasks,
        Err(e) => return failed(e),
    };

    let measured_on = format!(
        "{:?} {} {}",
        config.provider,
        config.selected_model,
        serde_json::to_string(&tasks).unwrap_or_default()
    );
    let path = state_path();
    let mut state = if path.exists() {
        match load(&path) {
            Ok(state) if state.measured_on == measured_on => state,
            Ok(_) => {
                return failed(format!(
                    "{} is of another model or other tasks. Clear it with `ai_optimize reset`",
                    path.display()
                ))
            }
            Err(e) => return failed(e),
        }
    } else {
        State {
            measured_on,
            optimizer: ConfigOptimizer::new(OptimizerConfig::default()).with_features(parameters()),
        }
    };
    let optimizer = &mut state.optimizer;
    optimizer.config_mut().max_llm_calls_per_round = max_calls;
    optimizer.config_mut().benchmark_timeout_secs = timeout;
    optimizer.check_version_change();

    println!("{}{}=== Configuration Optimizer ==={}\n", BOLD, CYAN, RESET);
    println!("{}Model:{} {}", DIM, RESET, config.selected_model);
    println!("{}Phase:{} {:?}", DIM, RESET, optimizer.phase());
    println!(
        "{}Running {} optimization round(s), {} task(s) in each...{}\n",
        GREEN,
        rounds,
        tasks.len(),
        RESET
    );

    let show = |r: usize, result: &ai_assistant::config_optimizer::EvaluationResult| {
        let phase_str = match result.phase {
            OptimizationPhase::Ablation => format!("{}ABL{}", YELLOW, RESET),
            OptimizationPhase::BayesianSearch => format!("{}BAY{}", CYAN, RESET),
            OptimizationPhase::FineTuning => format!("{}FIN{}", GREEN, RESET),
            OptimizationPhase::Done => format!("{}DONE{}", DIM, RESET),
        };
        println!(
            "  [{}/{}] {} score={:.4} bench={}",
            r, rounds, phase_str, result.quality_score, result.benchmark_name
        );
    };
    if let Err(e) = optimize(optimizer, rounds, &tasks, &config, &ask_the_model, show) {
        return failed(format!(
            "a configuration could not be measured, nothing is saved: {e}"
        ));
    }
    if optimizer.phase() == OptimizationPhase::Done {
        println!("{}The search is complete.{}", GREEN, RESET);
    }

    // Check regressions
    let regressions = optimizer.detect_regressions();
    if !regressions.is_empty() {
        println!("\n{}Regressions detected:{}", RED, RESET);
        for (id, old, new) in &regressions {
            println!(
                "  {} {} {:.4} -> {:.4} ({:.1}% drop){}",
                RED,
                id,
                old,
                new,
                (old - new) / old * 100.0,
                RESET
            );
        }
    }

    // Summary
    if let Some((best, score)) = optimizer.best_config() {
        let best = applied(&AiConfig::default(), best);
        println!("\n{}Best score: {:.4}{}", BOLD, score, RESET);
        println!(
            "  temperature={:.2} top_p={:?} max_reply_tokens={:?}",
            best.temperature, best.top_p, best.max_reply_tokens
        );
    }

    if let Err(e) = save(&path, &state) {
        return failed(e);
    }
    println!("\n{}State saved.{}", DIM, RESET);

    ExitCode::SUCCESS
}

fn cmd_status(_args: &[String]) -> ExitCode {
    let optimizer = match load_or_fail() {
        Ok(optimizer) => optimizer,
        Err(code) => return code,
    };

    println!("{}{}=== Optimizer Status ==={}\n", BOLD, CYAN, RESET);
    println!("{}Phase:{}       {:?}", DIM, RESET, optimizer.phase());
    println!("{}Rounds:{}      {}", DIM, RESET, optimizer.total_rounds());
    println!(
        "{}Evaluations:{} {}",
        DIM,
        RESET,
        optimizer.all_evaluations().len()
    );
    println!("{}Arms:{}        {}", DIM, RESET, optimizer.arms().len());

    if let Some((_, score)) = optimizer.best_config() {
        println!("{}Best score:{} {}{:.4}{}", DIM, RESET, GREEN, score, RESET);
    } else {
        println!("{}Best score:{} (none yet)", DIM, RESET);
    }

    let fi = optimizer.feature_importance();
    if !fi.is_empty() {
        println!("\n{}Feature Importance:{}", BOLD, RESET);
        for r in fi.iter().take(10) {
            let color = if r.impact > 0.0 { GREEN } else { RED };
            println!(
                "  #{:<2} {:<25} impact: {}{:+.4}{}",
                r.importance_rank, r.feature_name, color, r.impact, RESET
            );
        }
    }

    ExitCode::SUCCESS
}

fn cmd_report(args: &[String]) -> ExitCode {
    let optimizer = match load_or_fail() {
        Ok(optimizer) => optimizer,
        Err(code) => return code,
    };
    let mut html_file: Option<String> = None;
    let mut json_output = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_ref() {
            "--html" => {
                html_file = args.get(i + 1).map(|s| s.to_string());
                i += 1;
            }
            "--json" => {
                json_output = true;
            }
            _ => {}
        }
        i += 1;
    }

    if json_output {
        match serde_json::to_string_pretty(&optimizer.all_evaluations()) {
            Ok(json) => {
                println!("{}", json);
            }
            Err(e) => {
                eprintln!("{}Failed to generate JSON: {}{}", RED, e, RESET);
                return ExitCode::from(1);
            }
        }
        return ExitCode::SUCCESS;
    }

    if let Some(path) = html_file {
        let html = optimizer.report_html();
        match std::fs::write(&path, &html) {
            Ok(_) => {
                println!("{}HTML report written to: {}{}", GREEN, path, RESET);
            }
            Err(e) => {
                eprintln!("{}Failed to write HTML: {}{}", RED, e, RESET);
                return ExitCode::from(1);
            }
        }
    } else {
        println!("{}", optimizer.report());
    }

    ExitCode::SUCCESS
}

fn cmd_reset(_args: &[String]) -> ExitCode {
    let path = state_path();
    if path.exists() {
        match std::fs::remove_file(&path) {
            Ok(_) => {
                println!("{}Optimizer state cleared.{}", GREEN, RESET);
            }
            Err(e) => {
                eprintln!("{}Failed to delete state file: {}{}", RED, e, RESET);
                return ExitCode::from(1);
            }
        }
    } else {
        println!("{}No state file found — nothing to reset.{}", YELLOW, RESET);
    }
    ExitCode::SUCCESS
}

fn cmd_arms(_args: &[String]) -> ExitCode {
    let optimizer = match load_or_fail() {
        Ok(optimizer) => optimizer,
        Err(code) => return code,
    };

    let arms = optimizer.arms();
    if arms.is_empty() {
        println!(
            "{}No arms registered yet. Run some optimization rounds first.{}",
            YELLOW, RESET
        );
        return ExitCode::SUCCESS;
    }

    println!(
        "{}{}=== Bandit Arms ({}) ==={}\n",
        BOLD,
        CYAN,
        arms.len(),
        RESET
    );

    println!(
        "  {}{:<20} {:>6} {:>10} {:>10} {:>8}{}",
        DIM, "ID", "Pulls", "Mean", "Thompson", "Status", RESET
    );
    println!("  {}", "-".repeat(60));

    for arm in arms {
        let status = if arm.available {
            format!("{}OK{}", GREEN, RESET)
        } else {
            format!("{}OFF{}", RED, RESET)
        };

        println!(
            "  {:<20} {:>6} {:>10.4} {:>10.4} {:>8}",
            arm.id,
            arm.pull_count,
            arm.mean_reward(),
            arm.thompson_score(),
            status
        );
    }

    ExitCode::SUCCESS
}

fn cmd_version() -> ExitCode {
    let version = env!("CARGO_PKG_VERSION");
    let code_version = get_code_version();

    println!(
        "{}{}ai_optimize{} v{} (ai_assistant)",
        BOLD, CYAN, RESET, version
    );
    println!("{}Code version:{} {}", DIM, RESET, code_version);
    println!("{}Platform:{}     {}", DIM, RESET, std::env::consts::OS);
    println!("{}Arch:{}         {}", DIM, RESET, std::env::consts::ARCH);

    ExitCode::SUCCESS
}

fn print_help() {
    println!(
        "{}{}ai_optimize{} — Configuration Optimizer for AI Assistant\n",
        BOLD, CYAN, RESET
    );
    println!("{}USAGE:{}", BOLD, RESET);
    println!("  ai_optimize <COMMAND> [OPTIONS]\n");
    println!("{}COMMANDS:{}", BOLD, RESET);
    println!(
        "  {}run{}    --tasks FILE --model NAME  Ask the model the tasks with several configurations",
        GREEN, RESET
    );
    println!(
        "  {}status{}                      Show phase, best config, arm stats",
        GREEN, RESET
    );
    println!(
        "  {}report{} [--html FILE] [--json]  Generate report",
        GREEN, RESET
    );
    println!(
        "  {}reset{}                       Clear optimizer state",
        GREEN, RESET
    );
    println!(
        "  {}arms{}                        List all bandit arms",
        GREEN, RESET
    );
    println!(
        "  {}version{}                     Show version info",
        GREEN, RESET
    );
    println!("\n{}OPTIONS OF run:{}", BOLD, RESET);
    println!("  --tasks FILE     JSON list of {{\"prompt\": …, \"expect\": …}}: the score is the");
    println!("                   part of the answers that have the text of \"expect\"");
    println!("  --model NAME     The model to ask");
    println!("  --provider NAME  As the library names it: Ollama (default), LMStudio, LlamaCpp...");
    println!("  --url URL        Where it is, if not in its usual address");
    println!("  --rounds N       Rounds to run (default: 10)");
    println!("  --max-calls N    The most questions to the model in a round (default: no limit).");
    println!("                   A round asks every task once or twice");
    println!("  --timeout SECS   How long asking every task once may take (default: no limit)");
    println!("\n{}EXAMPLES:{}", BOLD, RESET);
    println!("  ai_optimize run --tasks tasks.json --model llama3.2:3b --rounds 20");
    println!("  ai_optimize report --html optimizer_report.html");
    println!("  ai_optimize status");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tasks() -> Vec<Task> {
        let task = |prompt: &str, expect: &str| Task {
            prompt: prompt.to_string(),
            expect: expect.to_string(),
        };
        vec![task("2+2?", "4"), task("Capital of France?", "Paris")]
    }

    #[test]
    fn the_score_is_what_the_model_gets_right() {
        let half = |_: &AiConfig, prompt: &str| {
            Ok(if prompt == "2+2?" { "five" } else { "PARIS." }.to_string())
        };
        let mut optimizer = ConfigOptimizer::new(OptimizerConfig::default());
        optimize(
            &mut optimizer,
            1,
            &tasks(),
            &AiConfig::default(),
            &half,
            |_, result| assert_eq!(result.quality_score, 0.5),
        )
        .unwrap();
    }

    #[test]
    fn a_question_gets_the_time_there_is_for_it() {
        for (secs, limited) in [(0, false), (60, true)] {
            let ask = |config: &AiConfig, _: &str| {
                let limit = config.retry_config.attempt_timeout;
                assert_eq!(limit.is_some(), limited, "{secs}: {limit:?}");
                Ok("4 Paris".to_string())
            };
            let config = OptimizerConfig::default().with_benchmark_timeout_secs(secs);
            let mut optimizer = ConfigOptimizer::new(config);
            let config = AiConfig::default();
            optimize(&mut optimizer, 1, &tasks(), &config, &ask, |_, _| {}).unwrap();
        }
    }

    #[test]
    fn it_finds_the_configuration_that_the_model_answers_well_with() {
        // Right only when it is cold: the usual value is not the best one.
        let cold = |config: &AiConfig, _: &str| {
            let right = config.temperature < 0.2;
            Ok(if right { "4 Paris" } else { "?" }.to_string())
        };
        let mut optimizer =
            ConfigOptimizer::new(OptimizerConfig::default()).with_features(parameters());
        let config = AiConfig::default();
        optimize(&mut optimizer, 20, &tasks(), &config, &cold, |_, _| {}).unwrap();
        let (best, score) = optimizer.best_config().unwrap();
        assert_eq!(score, 1.0);
        assert!(applied(&config, best).temperature < 0.2);
    }

    #[test]
    fn a_model_that_is_not_there_has_no_score() {
        let nobody = |_: &AiConfig, _: &str| Err("connection refused".to_string());
        let mut optimizer = ConfigOptimizer::new(OptimizerConfig::default());
        let mut shown = 0;
        let error = optimize(
            &mut optimizer,
            5,
            &tasks(),
            &AiConfig::default(),
            &nobody,
            |_, _| shown += 1,
        );
        assert_eq!((error, shown), (Err("connection refused".to_string()), 0));
    }

    #[test]
    fn the_state_of_the_formula_is_not_read_as_measured() {
        let path = std::env::temp_dir().join(format!("optimize-{}.json", std::process::id()));
        let optimizer = ConfigOptimizer::new(OptimizerConfig::default());
        optimizer.save(&path).unwrap();
        let old = load(&path).err().expect("it says what it was measured on");
        let state = State {
            measured_on: "x".to_string(),
            optimizer,
        };
        save(&path, &state).unwrap();
        let new = load(&path).map(|state| state.measured_on);
        let _ = std::fs::remove_file(&path);
        assert!(old.contains("ai_optimize reset"), "{old}");
        assert_eq!(new, Ok("x".to_string()));
    }

    #[test]
    fn a_zero_is_not_set() {
        let point: ConfigPoint = [
            ("top_p".to_string(), ConfigValue::Float(0.0)),
            ("max_reply_tokens".to_string(), ConfigValue::Uint(0)),
        ]
        .into();
        let config = applied(&AiConfig::default().with_max_reply_tokens(9), &point);
        assert_eq!((config.top_p, config.max_reply_tokens), (None, None));
    }
}
