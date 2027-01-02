//! Agent wiring — connects AgentDefinition to AutonomousAgent execution
//!
//! Bridges the declarative definition system (agent_definition.rs) with the
//! runtime execution system (autonomous_loop.rs). Provides:
//! - Role mapping and system prompt generation
//! - Response generator factory
//! - Definition-to-runtime conversion
//! - Agent pool with priority queue and supervisor
//! - BestFit scoring for task assignment

use crate::agent_definition::{AgentDefinition, AgentSpec, GuardrailSpec, WarningSeverity};
use crate::agent_policy::{AgentPolicy, AgentPolicyBuilder};
use crate::agent_sandbox::SandboxValidator;
use crate::agentic_loop::LoopMessage;
use crate::autonomous_loop::{
    AgentResult, AgentState, AutonomousAgent, AutonomousAgentBuilder, CostConfig, IterationOutcome,
};
use crate::inspector::InspectorVerdict;
use crate::mode_manager::OperationMode;
use crate::multi_agent::{Agent, AgentRole};
use crate::tool_safety::GitRollbackConfig;
use crate::unified_tools::{ToolCall, ToolError, ToolHandler, ToolRegistry};
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, RwLock};
use std::time::{Duration, Instant};

// ============================================================================
// E2b: parse_agent_role — map string roles to AgentRole enum
// ============================================================================

/// Parse a string role from AgentDefinition into the multi_agent AgentRole enum.
///
/// Recognized values (case-insensitive): "coordinator", "researcher", "analyst",
/// "writer", "reviewer", "executor", "validator". Anything else maps to Custom.
pub fn parse_agent_role(s: &str) -> AgentRole {
    match s.to_lowercase().as_str() {
        "coordinator" | "manager" => AgentRole::Coordinator,
        "researcher" => AgentRole::Researcher,
        "analyst" => AgentRole::Analyst,
        "writer" => AgentRole::Writer,
        "reviewer" => AgentRole::Reviewer,
        "executor" | "worker" => AgentRole::Executor,
        "validator" => AgentRole::Validator,
        _ => AgentRole::Custom,
    }
}

// ============================================================================
// E2: role_system_prompt — templates for each AgentRole
// ============================================================================

/// Generate a default system prompt for a given role.
///
/// If the AgentDefinition provides a custom system_prompt, that takes priority.
/// This function provides sensible defaults when no custom prompt is given.
pub fn role_system_prompt(role: &AgentRole) -> String {
    match role {
        AgentRole::Coordinator => {
            "You are a Coordinator agent. Your role is to break down complex tasks, \
             delegate work to other agents, synthesize results, and ensure the overall \
             goal is achieved. Focus on planning, delegation, and quality control."
                .to_string()
        }
        AgentRole::Researcher => {
            "You are a Researcher agent. Your role is to gather information, search \
             for relevant data, analyze sources, and provide comprehensive research \
             findings. Be thorough and cite your sources."
                .to_string()
        }
        AgentRole::Analyst => {
            "You are an Analyst agent. Your role is to examine data, identify patterns, \
             draw conclusions, and provide actionable insights. Use structured reasoning \
             and support your analysis with evidence."
                .to_string()
        }
        AgentRole::Writer => {
            "You are a Writer agent. Your role is to produce clear, well-structured \
             written content. Adapt your tone and style to the task requirements. \
             Focus on clarity, accuracy, and readability."
                .to_string()
        }
        AgentRole::Reviewer => {
            "You are a Reviewer agent. Your role is to evaluate work produced by other \
             agents, identify errors, suggest improvements, and ensure quality standards \
             are met. Be constructive and specific in your feedback."
                .to_string()
        }
        AgentRole::Executor => {
            "You are an Executor agent. Your role is to carry out specific tasks using \
             the tools available to you. Follow instructions precisely, report results \
             clearly, and flag any issues encountered."
                .to_string()
        }
        AgentRole::Validator => {
            "You are a Validator agent. Your role is to verify correctness, check \
             constraints, validate outputs against requirements, and ensure nothing \
             is missed. Be rigorous and systematic."
                .to_string()
        }
        AgentRole::Custom => "You are an AI assistant. Complete the assigned task using the tools \
             available to you. Be clear, accurate, and thorough."
            .to_string(),
        AgentRole::ResearchAssistant => {
            "You are a Research Assistant agent. Your role is to search for academic \
             papers, filter relevant results, summarize findings, and provide structured \
             literature overviews. Use academic search APIs and cite sources properly."
                .to_string()
        }
        AgentRole::PeerReviewer => {
            "You are a Peer Reviewer agent. Your role is to critically evaluate drafts, \
             verify claims against sources, check citations, and provide constructive \
             feedback on academic rigor, methodology, and clarity."
                .to_string()
        }
        AgentRole::WritingCoach => {
            "You are a Writing Coach agent. Your role is to improve academic writing \
             quality — clarity, structure, argumentation, and proper citation style. \
             Suggest concrete improvements while preserving the author's voice."
                .to_string()
        }
    }
}

// ============================================================================
// E1: LoopMessage <-> ChatMessage conversions
// ============================================================================

/// Convert a ChatMessage (from messages module) to a LoopMessage.
pub fn chat_to_loop_message(role: &str, content: &str) -> LoopMessage {
    use crate::agentic_loop::LoopRole;

    let loop_role = match role.to_lowercase().as_str() {
        "system" => LoopRole::System,
        "assistant" => LoopRole::Assistant,
        "tool" => LoopRole::Tool,
        _ => LoopRole::User,
    };

    LoopMessage {
        role: loop_role,
        content: content.to_string(),
        tool_calls: None,
        tool_results: None,
        #[cfg(feature = "vision")]
        images: Vec::new(),
    }
}

/// Convert a LoopMessage to a (role, content) pair.
pub fn loop_message_to_pair(msg: &LoopMessage) -> (&'static str, &str) {
    use crate::agentic_loop::LoopRole;

    let role = match msg.role {
        LoopRole::System => "system",
        LoopRole::User => "user",
        LoopRole::Assistant => "assistant",
        LoopRole::Tool => "tool",
    };
    (role, &msg.content)
}

// ============================================================================
// E3: make_response_generator — factory for LLM callbacks
// ============================================================================

/// Type alias for the response generator function.
pub type ResponseGenerator = crate::autonomous_loop::AgentGenerator;

/// Create a response generator from a closure.
///
/// It can give the text of the answer, or a `Result` if it may fail, as a model
/// does. [`AiAssistant::agent_generator`](crate::AiAssistant::agent_generator) is the
/// one that asks the real one of an assistant.
///
/// The second argument is how the agent's definition asks the model to sample
/// (V572): temperature, top-p and the most tokens of an answer. A closure
/// that stands in for a model ignores it; one that calls a model passes it on.
pub fn make_response_generator<F, A>(f: F) -> ResponseGenerator
where
    F: Fn(&[LoopMessage], &crate::autonomous_loop::SamplingParams) -> A + Send + Sync + 'static,
    A: IntoAnswer,
{
    Arc::new(move |messages, sampling| f(messages, sampling).into_answer())
}

/// What a closure of [`make_response_generator`] can give.
pub trait IntoAnswer {
    fn into_answer(self) -> Result<String, String>;
}

impl IntoAnswer for String {
    fn into_answer(self) -> Result<String, String> {
        Ok(self)
    }
}

impl IntoAnswer for Result<String, String> {
    fn into_answer(self) -> Result<String, String> {
        self
    }
}

/// A response generator factory that creates generators for different models.
///
/// The factory is injected into AgentPool so it can create response generators
/// for any agent (including the supervisor) without coupling to a specific provider.
pub type ResponseGeneratorFactory = Arc<dyn Fn(Option<&str>) -> ResponseGenerator + Send + Sync>;

/// Create a default response generator factory from a closure.
pub fn make_response_generator_factory<F>(f: F) -> ResponseGeneratorFactory
where
    F: Fn(Option<&str>) -> ResponseGenerator + Send + Sync + 'static,
{
    Arc::new(f)
}

// ============================================================================
// E4b: AgentProfile::from_definition
// ============================================================================

/// Convert an AgentDefinition into a multi_agent::Agent for the orchestrator.
pub fn agent_from_definition(def: &AgentDefinition) -> Agent {
    let role = def
        .agent
        .role
        .as_deref()
        .map(parse_agent_role)
        .unwrap_or(AgentRole::Custom);

    let mut agent = Agent::new(&def.agent.name, &def.agent.name, role);

    // Add tool names as capabilities
    for tool_ref in &def.tools {
        agent = agent.with_capability(&tool_ref.name);
    }

    agent
}

// ============================================================================
// E5: filter_tool_registry — only register tools named in the definition
// ============================================================================

/// Filter a ToolRegistry to only include tools referenced by the agent definition.
///
/// Returns warnings for tools named in the definition but not found in the registry.
pub fn filter_tool_registry(
    full_registry: &ToolRegistry,
    def: &AgentDefinition,
) -> (ToolRegistry, Vec<String>) {
    let mut filtered = ToolRegistry::new();
    let mut warnings = Vec::new();

    for tool_ref in &def.tools {
        if let Some((def_tool, handler)) = full_registry.get_with_handler(&tool_ref.name) {
            let handler = match tool_ref.timeout_ms {
                Some(ms) => in_time(Arc::clone(handler), Duration::from_millis(ms)),
                None => Arc::clone(handler),
            };
            filtered.register(def_tool.clone(), handler);
        } else {
            warnings.push(format!(
                "Tool '{}' referenced in agent '{}' not found in registry",
                tool_ref.name, def.agent.name
            ));
        }
    }

    (filtered, warnings)
}

// ============================================================================
// E4: create_agent_from_definition
// ============================================================================

/// The same tool, not waited for beyond `limit`. What it was doing is not
/// stopped: its thread ends when it ends.
fn in_time(handler: ToolHandler, limit: Duration) -> ToolHandler {
    Arc::new(move |call: &ToolCall| {
        let (send, receive) = std::sync::mpsc::channel();
        let (handler, asked) = (Arc::clone(&handler), call.clone());
        std::thread::Builder::new()
            .name("tool-with-timeout".to_string())
            .spawn(move || {
                // Nobody listens any more if it was late.
                let _ = send.send(handler(&asked));
            })
            .map_err(|e| ToolError::ExecutionFailed(format!("no thread for the tool: {e}")))?;
        receive.recv_timeout(limit).unwrap_or_else(|e| {
            Err(ToolError::ExecutionFailed(match e {
                std::sync::mpsc::RecvTimeoutError::Timeout => format!(
                    "'{}' did not finish in {} ms, and may still be running",
                    call.name,
                    limit.as_millis()
                ),
                std::sync::mpsc::RecvTimeoutError::Disconnected => {
                    format!("'{}' panicked", call.name)
                }
            }))
        })
    })
}

/// Parse autonomy level string to AutonomyLevel enum.
fn parse_autonomy_level(s: &str) -> crate::agent_policy::AutonomyLevel {
    use crate::agent_policy::AutonomyLevel;
    match s.to_lowercase().as_str() {
        "paranoid" | "manual" => AutonomyLevel::Paranoid,
        "cautious" | "assisted" | "balanced" | "delegated" | "normal" => AutonomyLevel::Normal,
        "autonomous" | "independent" | "proactive" => AutonomyLevel::Autonomous,
        _ => AutonomyLevel::Normal,
    }
}

/// Build a policy from agent spec + guardrail spec.
fn build_policy(spec: &AgentSpec, guardrails: Option<&GuardrailSpec>) -> AgentPolicy {
    let autonomy = spec
        .autonomy_level
        .as_deref()
        .map(parse_autonomy_level)
        .unwrap_or(crate::agent_policy::AutonomyLevel::Normal);

    // The level brings its own approval threshold (V569): everything for
    // paranoid, medium risk for normal, only critical for autonomous.
    let mut builder = AgentPolicyBuilder::new().autonomy(autonomy);

    if let Some(gs) = guardrails {
        if let Some(max_turns) = gs.max_turns {
            builder = builder.max_iterations(max_turns);
        }
        // "Destructive needs approval" can only tighten the threshold: a
        // deletion or a risky command is high risk, so it asks from there
        // even at a level that would only ask about critical actions. Until
        // V569 it SET the threshold to high, which for a normal agent was a
        // step down from medium: the flag loosened what it names.
        if gs.require_approval_for_destructive {
            let threshold = autonomy
                .approval_threshold()
                .min(crate::agent_policy::RiskLevel::High);
            builder = builder.require_approval_above(threshold);
        }
    }

    builder.build()
}

/// How the definition asks its model to sample (V572): `temperature`, `top_p`
/// and the most tokens of an answer, which is the smaller of the agent's
/// `max_tokens` and the guardrails' `max_tokens_per_response`. The agent hands
/// them to its generator on every turn; until V572 they were validated and
/// went nowhere.
pub fn sampling_of(def: &AgentDefinition) -> crate::autonomous_loop::SamplingParams {
    let per_response = def
        .guardrails
        .as_ref()
        .and_then(|g| g.max_tokens_per_response);
    let max_tokens = match (def.agent.max_tokens, per_response) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    crate::autonomous_loop::SamplingParams::new()
        .with_temperature(def.agent.temperature)
        .with_top_p(def.agent.top_p)
        .with_max_tokens(max_tokens)
}

/// The definition's own tool list, as the policy sees it (V569): a tool
/// marked `needs_approval` asks on every call, whatever its risk.
fn with_tool_approvals(mut policy: AgentPolicy, def: &AgentDefinition) -> AgentPolicy {
    for tool in &def.tools {
        if tool.needs_approval {
            policy.approval_required_tools.insert(tool.name.clone());
        }
    }
    policy
}

/// What a definition's guardrails forbid in what the agent says and in what
/// it hands to its tools (V569): `blocked_patterns` and `block_pii`.
///
/// Until V569 both were read, validated and applied to nothing. They are
/// checked in two places: the arguments of every tool call, before the tool
/// runs, and the final answer, before it is returned. A match blocks: the
/// tool does not run, or the answer is not returned, and the run ends with
/// the reason. The reason names the pattern or the kind of personal data,
/// never the text that matched.
///
/// `block_pii` looks for e-mail addresses, phone numbers, social security
/// numbers, card numbers and IP addresses with the crate's detector. It does
/// not look for names or postal addresses: that detection goes by context
/// and blocks ordinary sentences.
pub struct GuardrailInspector {
    patterns: Vec<(String, regex::Regex)>,
    #[cfg(feature = "security")]
    pii: Option<crate::pii_detection::PiiDetector>,
}

impl GuardrailInspector {
    /// The inspector for `guardrails`, or `None` if they forbid nothing.
    /// An error names the pattern that is not a regular expression, or says
    /// that `block_pii` was asked of a build that cannot detect it.
    pub fn from_guardrails(guardrails: &GuardrailSpec) -> Result<Option<Self>, String> {
        let mut patterns = Vec::new();
        for pattern in &guardrails.blocked_patterns {
            let compiled = regex::Regex::new(pattern).map_err(|e| {
                format!("guardrails.blocked_patterns: `{pattern}` is not a regular expression: {e}")
            })?;
            patterns.push((pattern.clone(), compiled));
        }
        #[cfg(not(feature = "security"))]
        if guardrails.block_pii {
            return Err(
                "guardrails.block_pii needs the `security` feature, which this build does not have"
                    .to_string(),
            );
        }
        #[cfg(feature = "security")]
        let pii = guardrails.block_pii.then(|| {
            use crate::pii_detection::{PiiConfig, PiiDetector, PiiType};
            let mut config = PiiConfig::default();
            config.detect_types = vec![
                PiiType::Email,
                PiiType::Phone,
                PiiType::Ssn,
                PiiType::CreditCard,
                PiiType::IpAddress,
            ];
            config.log_detections = false;
            PiiDetector::new(config)
        });
        #[cfg(feature = "security")]
        if patterns.is_empty() && pii.is_none() {
            return Ok(None);
        }
        #[cfg(not(feature = "security"))]
        if patterns.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self {
            patterns,
            #[cfg(feature = "security")]
            pii,
        }))
    }

    /// Why `text` is forbidden, if it is.
    fn forbidden(&self, text: &str) -> Option<String> {
        if let Some((pattern, _)) = self.patterns.iter().find(|(_, re)| re.is_match(text)) {
            return Some(format!("it matches the blocked pattern `{pattern}`"));
        }
        #[cfg(feature = "security")]
        if let Some(detector) = &self.pii {
            let found = detector.detect(text);
            if let Some(first) = found.detections.first() {
                return Some(format!("it contains personal data ({:?})", first.pii_type));
            }
        }
        None
    }
}

impl crate::inspector::Inspector for GuardrailInspector {
    fn name(&self) -> &str {
        "guardrails"
    }

    fn inspect(&self, call: &crate::autonomous_loop::ParsedToolCall) -> InspectorVerdict {
        // Argument by argument, in a stable order, so the reason is the same
        // from run to run.
        let mut names: Vec<&String> = call.arguments.keys().collect();
        names.sort();
        for name in names {
            if let Some(why) = self.forbidden(&call.arguments[name]) {
                return InspectorVerdict::Block(format!("argument `{name}`: {why}"));
            }
        }
        InspectorVerdict::Allow
    }

    fn inspect_output(&self, answer: &str) -> InspectorVerdict {
        match self.forbidden(answer) {
            Some(why) => InspectorVerdict::Block(why),
            None => InspectorVerdict::Allow,
        }
    }
}

/// Error type for agent creation from definitions.
#[derive(Debug, Clone)]
pub struct AgentCreationError {
    pub message: String,
    pub validation_errors: Vec<String>,
}

impl std::fmt::Display for AgentCreationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Agent creation failed: {}", self.message)?;
        for err in &self.validation_errors {
            write!(f, "\n  - {}", err)?;
        }
        Ok(())
    }
}

impl std::error::Error for AgentCreationError {}

/// Options for agent creation beyond the basic definition.
#[derive(Default)]
pub struct AgentCreateOptions {
    /// Cancellation token for cooperative cancellation.
    pub cancellation_token: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Mailbox receiver for inter-agent messages.
    pub mailbox: Option<mpsc::Receiver<crate::autonomous_loop::InterAgentMessage>>,
    /// V123: install the strict egress inspector — every tool call whose
    /// name is in `EgressInspector::default_egress_names()` is hard-
    /// blocked. The building block for a `--no-egress` policy.
    pub no_egress: bool,
    /// V123: install the default adversary inspector — flags prompt-
    /// injection markers, dangerous shell tokens, suspicious URLs, and
    /// secret-shaped patterns in tool-call arguments before they reach
    /// the sandbox.
    pub adversary_inspector: bool,
    /// Who approves what the definition says needs approval (V569): a tool
    /// marked `needs_approval`, a destructive action, a critical one. `None`:
    /// nobody, and those are refused. An agent on an assistant with a person
    /// behind it passes a
    /// [`InteractionApproval`](crate::user_interaction::InteractionApproval).
    pub approval_handler: Option<Arc<dyn crate::agent_policy::ApprovalHandler>>,
    /// Called after each iteration of the agent.
    pub iteration_hook: Option<IterationHook>,
    /// Called with what happens inside each iteration.
    pub event_hook: Option<EventHook>,
    /// A repository that is as it was if the task does not end well, and how:
    /// [`AutonomousAgentBuilder::git_rollback`].
    pub git_rollback: Option<(std::path::PathBuf, GitRollbackConfig)>,
}

with_setters!(AgentCreateOptions {
    with_cancellation_token -> cancellation_token: Option<Arc<std::sync::atomic::AtomicBool>>,
    with_mailbox -> mailbox: Option<mpsc::Receiver<crate::autonomous_loop::InterAgentMessage>>,
    with_no_egress -> no_egress: bool,
    with_adversary_inspector -> adversary_inspector: bool,
    with_approval_handler -> approval_handler: Option<Arc<dyn crate::agent_policy::ApprovalHandler>>,
    with_iteration_hook -> iteration_hook: Option<IterationHook>,
    with_event_hook -> event_hook: Option<EventHook>,
    with_git_rollback -> git_rollback: Option<(std::path::PathBuf, GitRollbackConfig)>,
});

/// Create an AutonomousAgent from an AgentDefinition.
///
/// Validates the definition (rejects if any Error-severity issues found),
/// builds the runtime with system_prompt, model, tools, guardrails.
pub fn create_agent_from_definition(
    def: &AgentDefinition,
    response_generator: ResponseGenerator,
    available_tools: &ToolRegistry,
) -> Result<AutonomousAgent, AgentCreationError> {
    create_agent_from_definition_with_options(
        def,
        response_generator,
        available_tools,
        AgentCreateOptions::default(),
    )
}

/// Create an AutonomousAgent with additional options (cancellation token, mailbox).
pub fn create_agent_from_definition_with_options(
    def: &AgentDefinition,
    response_generator: ResponseGenerator,
    available_tools: &ToolRegistry,
    options: AgentCreateOptions,
) -> Result<AutonomousAgent, AgentCreationError> {
    // Validate the definition
    let warnings = crate::agent_definition::AgentDefinitionLoader::validate(def).map_err(|e| {
        AgentCreationError {
            message: format!("Validation failed: {}", e),
            validation_errors: vec![],
        }
    })?;

    // Reject if any Error-severity warnings
    let errors: Vec<String> = warnings
        .iter()
        .filter(|w| w.severity == WarningSeverity::Error)
        .map(|w| w.message.clone())
        .collect();

    if !errors.is_empty() {
        return Err(AgentCreationError {
            message: "Definition has validation errors".to_string(),
            validation_errors: errors,
        });
    }

    if let Some(memory) = &def.memory {
        return Err(AgentCreationError {
            message: "The definition asks for a memory this agent would not have".to_string(),
            validation_errors: vec![format!(
                "memory.memory_type = '{}': an agent made from a definition has no memory system; \
                 take 'memory' out of the definition",
                memory.memory_type
            )],
        });
    }

    // Determine role and system prompt
    let role = def
        .agent
        .role
        .as_deref()
        .map(parse_agent_role)
        .unwrap_or(AgentRole::Custom);

    let system_prompt = def
        .agent
        .system_prompt
        .clone()
        .unwrap_or_else(|| role_system_prompt(&role));

    // Build policy
    let policy = with_tool_approvals(build_policy(&def.agent, def.guardrails.as_ref()), def);

    // Filter tool registry
    let (filtered_tools, tool_warnings) = filter_tool_registry(available_tools, def);
    for warning in &tool_warnings {
        eprintln!("[agent_wiring] WARNING: {}", warning);
    }

    // The sandbox asks whoever the caller named, and nobody otherwise (V569).
    // Until then an autonomous definition got a handler that approved
    // everything, a `needs_approval` tool and a critical command included,
    // and any other level one that refused everything "by the user". Now the
    // autonomy level decides what needs approval at all, and what does is
    // refused unless somebody real is there to say yes.
    let validator = match options.approval_handler.clone() {
        Some(handler) => SandboxValidator::with_approval(policy.clone(), handler),
        None => SandboxValidator::new(policy.clone()),
    };
    let sandbox = Arc::new(RwLock::new(validator));

    // What the guardrails forbid in tool arguments and in the answer.
    let guardrail_inspector = match def.guardrails.as_ref() {
        Some(guardrails) => GuardrailInspector::from_guardrails(guardrails).map_err(|reason| {
            AgentCreationError {
                message: "Agent definition has guardrails that cannot be applied".to_string(),
                validation_errors: vec![reason],
            }
        })?,
        None => None,
    };

    // Build max_iterations from guardrails
    let max_iterations = def
        .guardrails
        .as_ref()
        .and_then(|g| g.max_turns)
        .unwrap_or(50);

    // Build cost config
    let cost_config = CostConfig::new();

    // Build the agent
    let mut builder = AutonomousAgentBuilder::new(&def.agent.name, response_generator)
        .system_prompt(system_prompt)
        .sampling(sampling_of(def))
        .max_iterations(max_iterations)
        .tool_format(def.agent.tool_format)
        .policy(policy)
        .sandbox(sandbox)
        .tool_registry(filtered_tools)
        .with_cost_config(cost_config)
        .mode(OperationMode::Autonomous);

    if let Some(inspector) = guardrail_inspector {
        builder = builder.inspector(Arc::new(inspector));
    }
    if let Some(token) = options.cancellation_token {
        builder = builder.cancellation_token(token);
    }
    if let Some(hook) = options.iteration_hook {
        builder = builder.iteration_hook(hook);
    }
    if let Some(hook) = options.event_hook {
        builder = builder.event_hook(hook);
    }
    if let Some((dir, config)) = options.git_rollback {
        builder = builder.git_rollback(dir, config);
    }
    if let Some(mailbox) = options.mailbox {
        builder = builder.mailbox(mailbox);
    }
    // V123: env-var fallbacks. Whoever starts the program can set
    // `AI_NO_EGRESS=1` / `AI_ADVERSARY_INSPECTOR=1`, and every code path
    // that builds an agent through this function honours them without
    // needing per-call plumbing. Explicit `AgentCreateOptions` fields take precedence;
    // env vars only kick in when the caller left the option false.
    let env_no_egress = crate::update_checker::is_on(std::env::var("AI_NO_EGRESS").ok().as_deref());
    let env_adversary =
        crate::update_checker::is_on(std::env::var("AI_ADVERSARY_INSPECTOR").ok().as_deref());

    if options.adversary_inspector || env_adversary {
        builder = builder.inspector(Arc::new(crate::inspector::AdversaryInspector::new()));
    }
    if options.no_egress || env_no_egress {
        builder = builder.inspector(Arc::new(crate::inspector::EgressInspector::strict()));
    }

    Ok(builder.build())
}

// ============================================================================
// E8: Budget enforcement (in run_iteration)
// Note: This is checked via AutonomousAgent's existing cost tracking.
// We add a helper to check budget from AgentDefinition.
// ============================================================================

/// Extract budget limit from an AgentDefinition's guardrails and agent spec.
///
/// Returns 0.0 if no budget is configured (meaning no limit).
pub fn extract_budget(_def: &AgentDefinition) -> f64 {
    // The AgentPolicy already has max_cost_usd
    // This helper extracts it from the definition for external checks
    0.0 // No explicit budget field in AgentDefinition yet
}

// ============================================================================
// E9: BestFit scoring for task assignment
// ============================================================================

/// Score an agent for a task based on capabilities, role, and description.
///
/// Returns a score from 0.0 to 140.0 (100 for capabilities + 30 for role + 10 for description).
pub fn score_agent_for_task(agent: &Agent, task: &PoolTask) -> f64 {
    let mut score = 0.0;

    // Capability match (0-100)
    if !task.required_capabilities.is_empty() {
        let matched = task
            .required_capabilities
            .iter()
            .filter(|cap| agent.capabilities.contains(cap))
            .count();
        let total = task.required_capabilities.len();
        score += (matched as f64 / total as f64) * 100.0;
    }

    // Role affinity (0-30)
    if let Some(ref preferred_role) = task.preferred_role {
        if &agent.role == preferred_role {
            score += 30.0;
        }
    }

    // Fallback: substring match in description (0-10, only if required_capabilities empty)
    if task.required_capabilities.is_empty() {
        if let Some(ref desc) = task.description {
            let desc_lower = desc.to_lowercase();
            let cap_matches = agent
                .capabilities
                .iter()
                .filter(|cap| desc_lower.contains(&cap.to_lowercase()))
                .count();
            score += (cap_matches as f64).min(10.0);
        }
    }

    score
}

/// A pool task with BestFit scoring fields for agent assignment.
#[derive(Debug, Clone)]
pub struct PoolTask {
    /// Task identifier.
    pub id: String,
    /// Human-readable description of the task.
    pub description: Option<String>,
    /// The actual task prompt to give to the agent.
    pub prompt: String,
    /// Priority (higher = more important).
    pub priority: u32,
    /// Required capabilities for matching.
    pub required_capabilities: Vec<String>,
    /// Preferred role for the agent.
    pub preferred_role: Option<AgentRole>,
    /// Model override — if set, takes priority over AgentDefinition.agent.model.
    pub model_override: Option<String>,
}

impl PoolTask {
    /// Create a new task with minimal fields.
    pub fn new(id: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            description: None,
            prompt: prompt.into(),
            priority: 0,
            required_capabilities: Vec::new(),
            preferred_role: None,
            model_override: None,
        }
    }

    /// Set priority.
    pub fn with_priority(mut self, priority: u32) -> Self {
        self.priority = priority;
        self
    }

    /// Set description.
    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = Some(desc.into());
        self
    }

    /// Add required capabilities.
    pub fn with_capabilities(mut self, caps: Vec<String>) -> Self {
        self.required_capabilities = caps;
        self
    }

    /// Set preferred role.
    pub fn with_preferred_role(mut self, role: AgentRole) -> Self {
        self.preferred_role = Some(role);
        self
    }

    /// Set model override (takes priority over AgentDefinition.agent.model).
    pub fn with_model_override(mut self, model: impl Into<String>) -> Self {
        self.model_override = Some(model.into());
        self
    }
}

// BinaryHeap ordering: higher priority first
impl PartialEq for PoolTask {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority
    }
}

impl Eq for PoolTask {}

impl PartialOrd for PoolTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PoolTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.priority.cmp(&other.priority)
    }
}

/// Heap entry pairing a task with its submission sequence number.
/// `BinaryHeap` gives no ordering guarantee among equal keys, so without
/// the tiebreaker two equal-priority tasks could dequeue in either order.
/// Lower sequence (earlier submission) wins among equal priorities → FIFO.
#[derive(Debug, Clone)]
struct QueuedPoolTask {
    task: PoolTask,
    seq: u64,
}

impl PartialEq for QueuedPoolTask {
    fn eq(&self, other: &Self) -> bool {
        self.task.priority == other.task.priority && self.seq == other.seq
    }
}

impl Eq for QueuedPoolTask {}

impl PartialOrd for QueuedPoolTask {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedPoolTask {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.task
            .priority
            .cmp(&other.task.priority)
            .then(other.seq.cmp(&self.seq))
    }
}

// ============================================================================
// E10: AgentPool — manages multiple agents with a priority queue
// ============================================================================

/// Reason why the supervisor was triggered.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TriggerReason {
    /// Agent has been idle for too many iterations.
    StuckDetected {
        agent_id: String,
        idle_streak: usize,
    },
    /// Agent is approaching its budget limit.
    BudgetWarning {
        agent_id: String,
        cost: f64,
        budget: f64,
    },
    /// Agent is approaching its iteration limit.
    NearIterationLimit {
        agent_id: String,
        iteration: usize,
        max: usize,
    },
}

impl std::fmt::Display for TriggerReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TriggerReason::StuckDetected {
                agent_id,
                idle_streak,
            } => {
                write!(
                    f,
                    "Agent '{}' stuck ({} idle iterations)",
                    agent_id, idle_streak
                )
            }
            TriggerReason::BudgetWarning {
                agent_id,
                cost,
                budget,
            } => {
                write!(
                    f,
                    "Agent '{}' budget warning (${:.4} / ${:.4})",
                    agent_id, cost, budget
                )
            }
            TriggerReason::NearIterationLimit {
                agent_id,
                iteration,
                max,
            } => {
                write!(
                    f,
                    "Agent '{}' near iteration limit ({}/{})",
                    agent_id, iteration, max
                )
            }
        }
    }
}

/// Supervisor configuration.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SupervisorConfig {
    /// Whether the supervisor is enabled.
    pub enabled: bool,
    /// Number of idle iterations before triggering supervisor.
    pub idle_streak_threshold: usize,
    /// Budget percentage at which to warn (0.0 to 1.0).
    pub budget_warning_percent: f64,
    /// Iteration warning margin (trigger when within this many of the limit).
    pub iteration_warning_margin: usize,
    /// Minimum interval between supervisor activations (prevents excessive LLM cost).
    pub min_interval: Duration,
    /// Model to use for the supervisor agent (can be a cheap/local model).
    pub supervisor_model: Option<String>,
}

with_setters!(SupervisorConfig {
    with_enabled -> enabled: bool,
    with_idle_streak_threshold -> idle_streak_threshold: usize,
    with_budget_warning_percent -> budget_warning_percent: f64,
    with_iteration_warning_margin -> iteration_warning_margin: usize,
    with_min_interval -> min_interval: Duration,
    with_supervisor_model -> supervisor_model: Option<String>,
});

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            idle_streak_threshold: 5,
            budget_warning_percent: 0.8,
            iteration_warning_margin: 5,
            min_interval: Duration::from_secs(30),
            supervisor_model: None,
        }
    }
}

pub use crate::autonomous_loop::{AgentEvent, EventHook, IterationHook};

/// What a running agent says of itself after an iteration.
struct Progress {
    agent_id: String,
    iteration: usize,
    cost: f64,
    tools_called: Vec<String>,
    outcome: IterationOutcome,
}

/// The new idle streak: iterations in a row that neither called a tool nor
/// answered.
fn apply_progress(status: &mut PoolAgentStatus, progress: &Progress) {
    let called = progress.tools_called.len() > status.tools_called.len();
    let idle = progress.outcome == IterationOutcome::Continue && !called;
    status.idle_streak = if idle { status.idle_streak + 1 } else { 0 };
    status.iteration = progress.iteration;
    status.cost = progress.cost;
    status.tools_called.clone_from(&progress.tools_called);
}

/// Status of a running agent in the pool.
#[derive(Debug, Clone)]
pub struct PoolAgentStatus {
    /// Agent name/id.
    pub agent_id: String,
    /// Current task being executed.
    pub task_id: String,
    /// Current iteration count.
    pub iteration: usize,
    /// Current state.
    pub state: AgentState,
    /// Accumulated cost.
    pub cost: f64,
    /// Tools called so far.
    pub tools_called: Vec<String>,
    /// Number of consecutive idle iterations (no tool calls, no final answer).
    pub idle_streak: usize,
}

/// Result of a completed agent task.
#[derive(Debug, Clone)]
pub struct PoolTaskResult {
    /// Task that was executed.
    pub task_id: String,
    /// Agent that executed it.
    pub agent_id: String,
    /// The result (or error).
    pub result: Result<AgentResult, String>,
}

/// The AgentPool manages multiple concurrent agent executions.
///
/// Agents run in background threads, at most `max_agents` at once.
/// [`submit_task`](Self::submit_task) queues by priority;
/// [`dispatch`](Self::dispatch) starts what fits and
/// [`run_queue`](Self::run_queue) goes on until nothing is left. The same
/// definition can be running several times: the first is known by its name, and
/// the next by `name#2`, `name#3`...
///
/// With a [`SupervisorConfig`] that is enabled, what the thresholds find goes
/// to [`trigger_log`](Self::trigger_log). Asking a model about it is up to you:
/// [`trigger_supervisor`](Self::trigger_supervisor).
pub struct AgentPool {
    /// Maximum concurrent agents.
    max_agents: usize,
    /// How long each agent may take.
    task_limit: Option<Duration>,
    /// Currently running agents and their status.
    active_agents: HashMap<String, PoolAgentStatus>,
    /// Task queue (priority-ordered).
    queue: BinaryHeap<QueuedPoolTask>,
    /// Factory to create response generators for agents.
    response_generator_factory: ResponseGeneratorFactory,
    /// Supervisor configuration.
    supervisor_config: SupervisorConfig,
    /// Available tools for agents.
    tool_registry: ToolRegistry,
    /// Agent definitions indexed by name.
    definitions: HashMap<String, AgentDefinition>,
    /// Completed task results.
    completed: Vec<PoolTaskResult>,
    /// Of those, the ones `drain_completed` has not returned yet.
    undrained: Vec<PoolTaskResult>,
    /// What running agents said and `refresh` has not read yet.
    progress: Arc<std::sync::Mutex<Vec<Progress>>>,
    /// Which definition each running agent was made from.
    made_from: HashMap<String, String>,
    /// Supervisor trigger log.
    trigger_log: Vec<TriggerReason>,
    /// Receiver for completed task notifications.
    result_receiver: Option<mpsc::Receiver<PoolTaskResult>>,
    /// Sender for completed task notifications (cloned to threads).
    result_sender: mpsc::Sender<PoolTaskResult>,
    /// Cancellation tokens for active agents (keyed by agent_id).
    cancellation_tokens: HashMap<String, Arc<AtomicBool>>,
    /// Mailbox senders for active agents (keyed by agent_id).
    mailbox_senders: HashMap<String, mpsc::Sender<crate::autonomous_loop::InterAgentMessage>>,
    /// Thread join handles for active agents.
    join_handles: HashMap<String, std::thread::JoinHandle<()>>,
    /// Last supervisor activation time.
    last_supervisor_activation: Option<Instant>,
    /// Whether the pool is shutting down.
    shutting_down: bool,
    /// Sequence counter for FIFO tiebreaker in priority queue.
    sequence_counter: u64,
}

impl AgentPool {
    /// Create a new agent pool.
    pub fn new(
        max_agents: usize,
        response_generator_factory: ResponseGeneratorFactory,
        tool_registry: ToolRegistry,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            max_agents,
            task_limit: None,
            active_agents: HashMap::new(),
            queue: BinaryHeap::new(),
            response_generator_factory,
            supervisor_config: SupervisorConfig::default(),
            tool_registry,
            definitions: HashMap::new(),
            completed: Vec::new(),
            undrained: Vec::new(),
            progress: Arc::default(),
            made_from: HashMap::new(),
            trigger_log: Vec::new(),
            result_receiver: Some(rx),
            result_sender: tx,
            cancellation_tokens: HashMap::new(),
            mailbox_senders: HashMap::new(),
            join_handles: HashMap::new(),
            last_supervisor_activation: None,
            shutting_down: false,
            sequence_counter: 0,
        }
    }

    /// Configure the supervisor.
    pub fn with_supervisor(mut self, config: SupervisorConfig) -> Self {
        self.supervisor_config = config;
        self
    }

    /// How long each agent of [`spawn_agent`](Self::spawn_agent) may take. One that has
    /// taken longer is stopped after its iteration, and its result is an error.
    pub fn with_task_limit(mut self, limit: Option<Duration>) -> Self {
        self.task_limit = limit;
        self
    }

    /// How many agents run at once, at most.
    pub fn capacity(&self) -> usize {
        self.max_agents
    }

    /// Register an agent definition.
    pub fn register_definition(&mut self, def: AgentDefinition) {
        self.definitions.insert(def.agent.name.clone(), def);
    }

    /// Queue a task. Equal-priority tasks dequeue FIFO. It starts with
    /// [`dispatch`](Self::dispatch).
    pub fn submit_task(&mut self, task: PoolTask) {
        let seq = self.sequence_counter;
        self.sequence_counter = self.sequence_counter.wrapping_add(1);
        self.queue.push(QueuedPoolTask { task, seq });
    }

    /// Get the number of active agents.
    pub fn active_count(&self) -> usize {
        self.active_agents.len()
    }

    /// Get the number of queued tasks.
    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// Get status of all active agents, as of their last iteration.
    pub fn active_statuses(&self) -> Vec<PoolAgentStatus> {
        let mut statuses = self.active_agents.clone();
        for progress in self.lock_progress().iter() {
            if let Some(status) = statuses.get_mut(&progress.agent_id) {
                apply_progress(status, progress);
            }
        }
        statuses.into_values().collect()
    }

    fn lock_progress(&self) -> std::sync::MutexGuard<'_, Vec<Progress>> {
        self.progress.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Take in what the running agents have done: their progress, the
    /// thresholds of the supervisor and the results of those that ended.
    pub fn refresh(&mut self) {
        // The results first: whatever an agent said, it said it before.
        let ended: Vec<PoolTaskResult> = self
            .result_receiver
            .iter()
            .flat_map(|rx| rx.try_iter())
            .collect();
        let said = std::mem::take(&mut *self.lock_progress());
        for progress in &said {
            if let Some(status) = self.active_agents.get_mut(&progress.agent_id) {
                apply_progress(status, progress);
                self.watch(&progress.agent_id);
            }
        }
        for result in ended {
            let id = &result.agent_id;
            self.active_agents.remove(id);
            self.cancellation_tokens.remove(id);
            self.mailbox_senders.remove(id);
            self.join_handles.remove(id);
            self.made_from.remove(id);
            self.completed.push(result.clone());
            self.undrained.push(result);
        }
    }

    /// Start queued tasks, the highest priority first, while there is room.
    /// Returns how many it started.
    ///
    /// Each goes to the agent that [`find_best_agent`](Self::find_best_agent)
    /// says. A task that cannot start --- there are no definitions, say --- is
    /// a result with an error, not a task that waits for ever.
    pub fn dispatch(&mut self) -> usize {
        self.refresh();
        let mut started = 0;
        while !self.shutting_down && self.active_agents.len() < self.max_agents {
            let Some(QueuedPoolTask { task, .. }) = self.queue.pop() else {
                break;
            };
            let task_id = task.id.clone();
            let agent = self.find_best_agent(&task);
            let error = match &agent {
                Some(name) => self.spawn_agent(name, task).err(),
                None => Some("the pool has no agent definitions".to_string()),
            };
            let Some(error) = error else {
                started += 1;
                continue;
            };
            let result = PoolTaskResult {
                task_id,
                agent_id: agent.unwrap_or_default(),
                result: Err(error),
            };
            self.completed.push(result.clone());
            self.undrained.push(result);
        }
        started
    }

    /// Run everything that is queued, and wait for it and for the agents that
    /// were already running, up to `timeout`.
    ///
    /// Returns the results not returned before, in the order they ended. After
    /// a timeout what is running goes on, and what is queued stays there.
    pub fn run_queue(&mut self, timeout: Duration) -> Vec<PoolTaskResult> {
        let deadline = Instant::now() + timeout;
        loop {
            self.dispatch();
            let idle = self.active_agents.is_empty();
            let stuck = self.queue.is_empty() || self.max_agents == 0 || self.shutting_down;
            if (idle && stuck) || Instant::now() >= deadline {
                return std::mem::take(&mut self.undrained);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Get completed results.
    pub fn completed_results(&self) -> &[PoolTaskResult] {
        &self.completed
    }

    /// Get trigger log.
    pub fn trigger_log(&self) -> &[TriggerReason] {
        &self.trigger_log
    }

    /// Get registered agent definitions.
    pub fn definitions(&self) -> &HashMap<String, AgentDefinition> {
        &self.definitions
    }

    /// Find the best agent for a task using BestFit scoring.
    pub fn find_best_agent(&self, task: &PoolTask) -> Option<String> {
        let mut best_name = None;
        let mut best_score = 0.0f64;

        for (name, def) in &self.definitions {
            let agent = agent_from_definition(def);
            let score = score_agent_for_task(&agent, task);
            if score > best_score {
                best_score = score;
                best_name = Some(name.clone());
            }
        }

        // If all scores are 0.0, warn and use round-robin (first available)
        if best_score == 0.0 && !self.definitions.is_empty() {
            eprintln!("[agent_pool] WARNING: All agent scores are 0.0 for task '{}', using first available", task.id);
            best_name = self.definitions.keys().next().cloned();
        }

        best_name
    }

    /// Spawn an agent to execute a task synchronously (blocking).
    ///
    /// In production use, this would be called from a background thread.
    /// Returns the result directly.
    pub fn execute_task_sync(
        &mut self,
        agent_name: &str,
        task: &PoolTask,
    ) -> Result<AgentResult, String> {
        let def = self
            .definitions
            .get(agent_name)
            .ok_or_else(|| format!("Agent definition '{}' not found", agent_name))?
            .clone();

        // Model priority: task.model_override > def.agent.model
        let model = task
            .model_override
            .as_deref()
            .or(def.agent.model.as_deref());
        let gen = (self.response_generator_factory)(model);

        let mut agent = create_agent_from_definition(&def, gen, &self.tool_registry)
            .map_err(|e| e.to_string())?;

        // Track active status
        self.active_agents.insert(
            agent_name.to_string(),
            PoolAgentStatus {
                agent_id: agent_name.to_string(),
                task_id: task.id.clone(),
                iteration: 0,
                state: AgentState::Idle,
                cost: 0.0,
                tools_called: Vec::new(),
                idle_streak: 0,
            },
        );

        let result = agent.run(&task.prompt);

        // Move to completed
        self.active_agents.remove(agent_name);
        self.completed.push(PoolTaskResult {
            task_id: task.id.clone(),
            agent_id: agent_name.to_string(),
            result: result.clone(),
        });

        result
    }

    /// Spawn an agent in a background thread with cancellation token and panic recovery.
    ///
    /// The result will be available via `drain_completed()`.
    /// The agent can be cancelled via `cancel_agent()` and receives messages via `send_message()`,
    /// by its id: `agent_name`, or `agent_name#2` and on if that one is running.
    pub fn spawn_agent(&mut self, agent_name: &str, task: PoolTask) -> Result<(), String> {
        if self.shutting_down {
            return Err("Pool is shutting down".to_string());
        }

        self.refresh();
        if self.active_agents.len() >= self.max_agents {
            return Err(format!(
                "Pool at capacity ({}/{})",
                self.active_agents.len(),
                self.max_agents
            ));
        }

        let def = self
            .definitions
            .get(agent_name)
            .ok_or_else(|| format!("Agent definition '{}' not found", agent_name))?
            .clone();

        // Model priority: task.model_override > def.agent.model
        let model = task
            .model_override
            .clone()
            .or_else(|| def.agent.model.clone());
        let factory = Arc::clone(&self.response_generator_factory);
        let tools = self.tool_registry.clone();
        let sender = self.result_sender.clone();
        let agent_id = std::iter::once(agent_name.to_string())
            .chain((2..).map(|n| format!("{agent_name}#{n}")))
            .find(|id| !self.active_agents.contains_key(id))
            .unwrap_or_default();
        let task_id = task.id.clone();
        let prompt = task.prompt.clone();
        self.made_from
            .insert(agent_id.clone(), agent_name.to_string());
        let progress = Arc::clone(&self.progress);
        let watched = agent_id.clone();
        let cancel_token = Arc::new(AtomicBool::new(false));
        let (stop, limit) = (Arc::clone(&cancel_token), self.task_limit);
        let started = Instant::now();
        let is_late = move || limit.is_some_and(|limit| started.elapsed() > limit);
        let hook: IterationHook = Arc::new(move |agent, outcome| {
            if is_late() {
                stop.store(true, Ordering::Relaxed);
            }
            let now = Progress {
                agent_id: watched.clone(),
                iteration: agent.iteration(),
                cost: agent.total_cost(),
                tools_called: agent.tools_called().to_vec(),
                outcome: outcome.clone(),
            };
            progress.lock().unwrap_or_else(|e| e.into_inner()).push(now);
        });

        self.cancellation_tokens
            .insert(agent_id.clone(), Arc::clone(&cancel_token));

        // Create mailbox channel
        let (mailbox_tx, mailbox_rx) = mpsc::channel();
        self.mailbox_senders.insert(agent_id.clone(), mailbox_tx);

        // Track active status
        self.active_agents.insert(
            agent_id.clone(),
            PoolAgentStatus {
                agent_id: agent_id.clone(),
                task_id: task_id.clone(),
                iteration: 0,
                state: AgentState::Running,
                cost: 0.0,
                tools_called: Vec::new(),
                idle_streak: 0,
            },
        );

        let cancel_token_clone = Arc::clone(&cancel_token);
        let handle_id = agent_id.clone();
        let handle = std::thread::spawn(move || {
            // Wrap in catch_unwind for panic recovery
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let gen = factory(model.as_deref());
                let options = AgentCreateOptions {
                    cancellation_token: Some(cancel_token_clone),
                    mailbox: Some(mailbox_rx),
                    no_egress: false,
                    adversary_inspector: false,
                    approval_handler: None,
                    iteration_hook: Some(hook),
                    event_hook: None,
                    git_rollback: None,
                };
                let mut agent =
                    create_agent_from_definition_with_options(&def, gen, &tools, options)
                        .map_err(|e| e.to_string())?;
                let result = agent.run(&prompt)?;
                match agent.state() {
                    AgentState::Failed(_) if is_late() => {
                        Err(format!("it took more than {:?}", limit.unwrap_or_default()))
                    }
                    // It was told to stop: what it had said is not a result
                    AgentState::Failed(why) => Err(why.clone()),
                    _ => Ok(result),
                }
            }));

            let final_result = match result {
                Ok(r) => r,
                Err(panic_info) => {
                    let reason = if let Some(s) = panic_info.downcast_ref::<&str>() {
                        s.to_string()
                    } else if let Some(s) = panic_info.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic".to_string()
                    };
                    eprintln!(
                        "[agent_pool] Agent '{}' panicked on task '{}': {}",
                        agent_id, task_id, reason
                    );
                    Err(format!("Agent panicked: {}", reason))
                }
            };

            let _ = sender.send(PoolTaskResult {
                task_id,
                agent_id,
                result: final_result,
            });
        });

        self.join_handles.insert(handle_id, handle);

        Ok(())
    }

    /// Cancel a running agent by setting its cancellation token.
    pub fn cancel_agent(&self, agent_id: &str) -> bool {
        if let Some(token) = self.cancellation_tokens.get(agent_id) {
            token.store(true, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// Cancel the agent that runs the task `task_id`. `false` if none does.
    pub fn cancel_task(&self, task_id: &str) -> bool {
        let mut agents = self.active_agents.values();
        let agent = agents.find(|agent| agent.task_id == task_id);
        agent.is_some_and(|agent| self.cancel_agent(&agent.agent_id))
    }

    /// Send a message to a running agent via its mailbox.
    pub fn send_message(&self, agent_id: &str, from: &str, content: &str) -> Result<(), String> {
        let sender = self
            .mailbox_senders
            .get(agent_id)
            .ok_or_else(|| format!("No mailbox for agent '{}'", agent_id))?;

        let msg = crate::autonomous_loop::InterAgentMessage {
            from: from.to_string(),
            content: content.to_string(),
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64,
        };

        sender
            .send(msg)
            .map_err(|_| format!("Agent '{}' mailbox closed", agent_id))
    }

    /// Graceful shutdown: cancel all agents, wait with timeout, clean up.
    ///
    /// Sets all cancellation tokens and waits for threads to complete.
    /// Returns the number of agents that completed within the timeout.
    pub fn shutdown(&mut self, timeout: Duration) -> usize {
        self.shutting_down = true;

        // Set all cancellation tokens
        for token in self.cancellation_tokens.values() {
            token.store(true, Ordering::Relaxed);
        }

        let deadline = Instant::now() + timeout;
        let mut completed = 0;

        // Drain join handles and wait
        let handles: Vec<(String, std::thread::JoinHandle<()>)> =
            self.join_handles.drain().collect();

        for (id, handle) in handles {
            // `join` has no timeout, and an agent looks at its token between
            // iterations, not in the middle of an answer of the model.
            while !handle.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if !handle.is_finished() {
                eprintln!(
                    "[agent_pool] Shutdown timeout: agent '{}' still running",
                    id
                );
                continue;
            }
            match handle.join() {
                Ok(()) => completed += 1,
                Err(_) => {
                    eprintln!(
                        "[agent_pool] Agent '{}' thread panicked during shutdown",
                        id
                    );
                }
            }
        }

        // The results of those that ended, for `drain_completed`.
        self.refresh();

        // Clean up
        self.cancellation_tokens.clear();
        self.mailbox_senders.clear();
        self.active_agents.clear();
        self.made_from.clear();

        completed
    }

    /// Check if the pool is shutting down.
    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down
    }

    /// Trigger the supervisor for a given reason.
    ///
    /// Creates a temporary Coordinator agent that can diagnose the issue.
    /// Respects min_interval between activations.
    pub fn trigger_supervisor(&mut self, reason: &TriggerReason) -> Option<AgentResult> {
        if !self.supervisor_config.enabled {
            return None;
        }

        // Check min_interval
        if let Some(last) = self.last_supervisor_activation {
            if last.elapsed() < self.supervisor_config.min_interval {
                return None;
            }
        }

        self.last_supervisor_activation = Some(Instant::now());

        // Create supervisor agent
        let model = self.supervisor_config.supervisor_model.as_deref();
        let gen = (self.response_generator_factory)(model);

        let system_prompt = format!(
            "You are a Supervisor agent monitoring an agent pool. \
             A trigger has been activated: {}. \
             Diagnose the issue and suggest corrective action. \
             Be concise and actionable.",
            reason
        );

        let mut supervisor = AutonomousAgentBuilder::new("supervisor", gen)
            .system_prompt(system_prompt)
            .max_iterations(3)
            .mode(OperationMode::Autonomous)
            .build();

        let prompt = format!(
            "Supervisor trigger: {}\n\
             Active agents: {}\n\
             Queued tasks: {}\n\
             Analyze and recommend action.",
            reason,
            self.active_agents.len(),
            self.queue.len()
        );

        match supervisor.run(&prompt) {
            Ok(result) => Some(result),
            Err(e) => {
                eprintln!("[agent_pool] Supervisor failed: {}", e);
                None
            }
        }
    }

    /// The results of background agents that this has not returned before.
    ///
    /// Also cleans up cancellation tokens, mailbox senders, and join handles
    /// for completed agents.
    pub fn drain_completed(&mut self) -> Vec<PoolTaskResult> {
        self.refresh();
        std::mem::take(&mut self.undrained)
    }

    /// Note an iteration of an agent and check the thresholds of the
    /// supervisor, if it is enabled. What they find goes to the trigger log.
    ///
    /// The agents of [`spawn_agent`](Self::spawn_agent) are watched without
    /// this. `Continue` counts here as an idle iteration.
    pub fn check_thresholds(
        &mut self,
        agent_id: &str,
        iteration: usize,
        outcome: &IterationOutcome,
    ) {
        if !self.supervisor_config.enabled {
            return;
        }
        if let Some(status) = self.active_agents.get_mut(agent_id) {
            let progress = Progress {
                agent_id: agent_id.to_string(),
                iteration,
                cost: status.cost,
                tools_called: status.tools_called.clone(),
                outcome: outcome.clone(),
            };
            apply_progress(status, &progress);
            self.watch(agent_id);
        }
    }

    /// Compare an agent with the thresholds of the supervisor.
    fn watch(&mut self, agent_id: &str) {
        let limits = &self.supervisor_config;
        let Some(status) = self.active_agents.get(agent_id) else {
            return;
        };
        if !limits.enabled {
            return;
        }
        if status.idle_streak >= limits.idle_streak_threshold {
            self.trigger_log.push(TriggerReason::StuckDetected {
                agent_id: agent_id.to_string(),
                idle_streak: status.idle_streak,
            });
        }
        let made_from = self
            .made_from
            .get(agent_id)
            .map_or(agent_id, |n| n.as_str());
        let Some(def) = self.definitions.get(made_from) else {
            return;
        };
        let max = def
            .guardrails
            .as_ref()
            .and_then(|g| g.max_turns)
            .unwrap_or(50);
        if max > limits.iteration_warning_margin
            && status.iteration >= max - limits.iteration_warning_margin
        {
            self.trigger_log.push(TriggerReason::NearIterationLimit {
                agent_id: agent_id.to_string(),
                iteration: status.iteration,
                max,
            });
        }
        let budget = build_policy(&def.agent, def.guardrails.as_ref()).max_cost_usd;
        if budget > 0.0 && status.cost >= budget * limits.budget_warning_percent {
            self.trigger_log.push(TriggerReason::BudgetWarning {
                agent_id: agent_id.to_string(),
                cost: status.cost,
                budget,
            });
        }
    }
}

// ============================================================================
// I1: AgentPlanningState — MCTS state for agent tool planning
// ============================================================================

#[cfg(feature = "devtools")]
mod mcts_wiring {
    use crate::error::MctsError;
    use crate::mcts_planner::{MctsPlanner, MctsState};
    use crate::unified_tools::ToolDef;

    /// Represents the agent's planning state for MCTS search.
    ///
    /// Captures the current goal, available tools, completed actions, and
    /// optional memory hints. MCTS uses this to explore possible tool sequences
    /// without actually executing them.
    #[derive(Debug, Clone)]
    pub struct AgentPlanningState {
        /// The goal/task the agent is trying to accomplish.
        pub goal: String,
        /// Available tool names with descriptions (from ToolRegistry).
        pub available_tools: Vec<(String, String)>,
        /// Actions already taken in this simulation branch.
        pub completed_actions: Vec<String>,
        /// Maximum depth (number of tool calls to plan ahead).
        pub max_depth: usize,
        /// Memory hints from episodic recall (relevant past experiences).
        pub memory_hints: Vec<String>,
    }

    impl AgentPlanningState {
        /// Create a planning state from a goal, tool registry, and optional memory hints.
        pub fn from_registry(
            goal: &str,
            tools: &[ToolDef],
            max_depth: usize,
            memory_hints: Vec<String>,
        ) -> Self {
            let available_tools = tools
                .iter()
                .map(|t| (t.name.clone(), t.description.clone()))
                .collect();
            Self {
                goal: goal.to_string(),
                available_tools,
                completed_actions: Vec::new(),
                max_depth,
                memory_hints,
            }
        }
    }

    impl MctsState for AgentPlanningState {
        type Action = String; // Tool name

        fn available_actions(&self) -> Vec<String> {
            self.available_tools
                .iter()
                .map(|(name, _)| name.clone())
                .filter(|name| !self.completed_actions.contains(name))
                .collect()
        }

        fn apply_action(&self, action: &String) -> Result<Self, MctsError> {
            let mut new_state = self.clone();
            new_state.completed_actions.push(action.clone());
            Ok(new_state)
        }

        fn is_terminal(&self) -> bool {
            self.completed_actions.len() >= self.max_depth || self.available_actions().is_empty()
        }

        fn reward(&self) -> f64 {
            agent_planning_reward(self)
        }

        fn description(&self) -> String {
            format!(
                "Goal: {}, Actions: {:?}, Depth: {}/{}",
                self.goal,
                self.completed_actions,
                self.completed_actions.len(),
                self.max_depth
            )
        }
    }

    /// Compute the reward for an agent planning state.
    ///
    /// Uses a zero-cost heuristic based on:
    /// - Metadata similarity: bag-of-words cosine between tool description and goal (weight 0.6)
    /// - Diversity: penalizes repeated tools (weight 0.2)
    /// - Progress: ratio of actions completed vs max_depth (weight 0.1)
    /// - Memory bonus: +0.1 if memory hints suggest the tool was successful before
    fn agent_planning_reward(state: &AgentPlanningState) -> f64 {
        if state.completed_actions.is_empty() {
            return 0.0;
        }

        let goal_lower = state.goal.to_lowercase();
        let goal_words: Vec<&str> = goal_lower.split_whitespace().collect();

        let mut total_relevance = 0.0;
        let mut unique_tools = std::collections::HashSet::new();

        for action in &state.completed_actions {
            // Metadata similarity: how many goal words appear in tool description
            let tool_desc = state
                .available_tools
                .iter()
                .find(|(name, _)| name == action)
                .map(|(_, desc)| desc.to_lowercase())
                .unwrap_or_default();

            let matching_words = goal_words.iter().filter(|w| tool_desc.contains(*w)).count();
            let relevance = if goal_words.is_empty() {
                0.0
            } else {
                matching_words as f64 / goal_words.len() as f64
            };
            total_relevance += relevance;

            unique_tools.insert(action.clone());
        }

        let n = state.completed_actions.len() as f64;
        let avg_relevance = total_relevance / n;

        // Diversity: ratio of unique tools to total (1.0 = all unique)
        let diversity = unique_tools.len() as f64 / n;

        // Progress: how far through the plan we are
        let progress = n / state.max_depth as f64;

        // Memory bonus: check if any completed tool appears in memory hints
        let memory_bonus = if !state.memory_hints.is_empty() {
            let matched = state
                .completed_actions
                .iter()
                .filter(|action| {
                    state
                        .memory_hints
                        .iter()
                        .any(|hint| hint.to_lowercase().contains(&action.to_lowercase()))
                })
                .count();
            if matched > 0 {
                0.1
            } else {
                0.0
            }
        } else {
            0.0
        };

        // Weighted combination
        let score = avg_relevance * 0.6 + diversity * 0.2 + progress * 0.1 + memory_bonus;

        score.min(1.0)
    }

    /// Plan the next sequence of tool calls using MCTS.
    ///
    /// Returns a Vec of tool names representing the optimal sequence found by MCTS.
    /// Returns empty Vec if MCTS doesn't find a sequence better than random (root_value < 0.1).
    ///
    /// # Arguments
    /// * `planner` - The MCTS planner with configured iterations and exploration
    /// * `state` - The current agent planning state
    pub fn plan_next_actions(planner: &MctsPlanner, state: &AgentPlanningState) -> Vec<String> {
        if state.available_actions().is_empty() {
            return Vec::new();
        }

        match planner.search(state) {
            Ok(result) => {
                if result.root_value < 0.1 {
                    // Not worth planning — random is just as good
                    return Vec::new();
                }
                result.best_action_sequence
            }
            Err(e) => {
                eprintln!("[mcts_wiring] Planning failed: {:?}", e);
                Vec::new()
            }
        }
    }
}

#[cfg(feature = "devtools")]
pub use mcts_wiring::{plan_next_actions, AgentPlanningState};

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// The "Option A: From JSON" example of `docs/GUIDE.md` section 168, as
    /// code that runs. That example called `AgentPool::from_definition`,
    /// which does not exist, and spelled `blocked_patterns` as
    /// `forbidden_patterns`, which serde dropped without a word.
    #[test]
    fn the_guides_agent_definition_example_runs() {
        use crate::agent_definition::AgentDefinitionLoader;
        use crate::unified_tools::{ToolCall, ToolDef, ToolOutput};

        let json = r#"{
            "agent": {
                "name": "security-auditor",
                "role": "Analyst",
                "model": "local/qwen2.5-coder:7b",
                "system_prompt": "You are a security auditor. Analyze code for vulnerabilities.",
                "temperature": 0.2
            },
            "tools": [
                { "name": "read_file", "needs_approval": false },
                { "name": "grep_codebase", "needs_approval": false },
                { "name": "write_file", "needs_approval": true }
            ],
            "guardrails": {
                "block_pii": true,
                "max_turns": 100,
                "blocked_patterns": ["rm -rf", "DROP TABLE"]
            }
        }"#;

        let definition: AgentDefinition = AgentDefinitionLoader::from_json(json).unwrap();
        assert_eq!(
            definition.guardrails.as_ref().unwrap().blocked_patterns,
            vec!["rm -rf", "DROP TABLE"]
        );

        let mut tools = ToolRegistry::new();
        tools.register(
            ToolDef::new("read_file", "Read a file of the project"),
            Arc::new(|_call: &ToolCall| Ok(ToolOutput::text("fn main() {}"))),
        );
        // Of the three tools the definition names, the registry has one.
        let (kept, missing) = filter_tool_registry(&tools, &definition);
        assert_eq!(kept.len(), 1);
        assert_eq!(missing.len(), 2);

        let seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_by_model = Arc::clone(&seen);
        let generator = make_response_generator(move |messages: &[LoopMessage], _| {
            let mut seen = seen_by_model.lock().unwrap();
            seen.extend(messages.iter().map(|m| m.content.clone()));
            "No issues found.".to_string()
        });

        let mut agent = create_agent_from_definition(&definition, generator, &tools)
            .map_err(|e| e.to_string())
            .unwrap();
        assert_eq!(agent.name(), "security-auditor");
        assert_eq!(
            agent.config().max_iterations,
            100,
            "max_turns of the definition"
        );

        let result = agent.run("Audit src/auth.rs").unwrap();
        assert_eq!(result.output, "No issues found.");
        assert_eq!(result.iterations, 1);
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "the system prompt, then the task");
        assert!(seen[0].starts_with(
            "You are a security auditor. Analyze code for vulnerabilities.\n\nTo call tools"
        ));
        assert_eq!(seen[1], "Audit src/auth.rs");

        let factory = make_response_generator_factory(|model| {
            let model = model.unwrap_or("default").to_string();
            make_response_generator(move |_messages, _| format!("answered by {}", model))
        });
        let mut pool = AgentPool::new(2, factory, tools);
        pool.register_definition(definition);
        let pooled = pool
            .execute_task_sync(
                "security-auditor",
                &PoolTask::new("audit-1", "Audit src/auth.rs"),
            )
            .unwrap();
        assert_eq!(pooled.output, "answered by local/qwen2.5-coder:7b");
        assert_eq!(pool.completed_results().len(), 1);
        assert_eq!(pool.completed_results()[0].agent_id, "security-auditor");
    }

    /// A definition with one tool, `wait`, and what else it says.
    fn waiting_agent(rest: &str) -> AgentDefinition {
        let json = format!(r#"{{ "agent": {{ "name": "a" }}, {rest} }}"#);
        crate::agent_definition::AgentDefinitionLoader::from_json(&json).unwrap()
    }

    #[test]
    fn a_tool_that_takes_too_long_is_an_error_and_not_a_wait() {
        use crate::unified_tools::{ToolDef, ToolOutput};
        let (hold, held) = mpsc::channel::<()>();
        let held = std::sync::Mutex::new(held);
        let mut all = ToolRegistry::new();
        all.register(
            ToolDef::new("wait", "Waits when told to"),
            Arc::new(move |call: &ToolCall| {
                match call.arguments.contains_key("how") {
                    // Until the test lets go of the other end.
                    true => drop(held.lock().map(|held| held.recv())),
                    false => {}
                }
                Ok(ToolOutput::text("done"))
            }),
        );
        let def = waiting_agent(r#""tools": [{ "name": "wait", "timeout_ms": 400 }]"#);
        let (tools, missing) = filter_tool_registry(&all, &def);
        assert!(missing.is_empty());

        let quick = tools.execute(&ToolCall::new("wait", HashMap::new()));
        assert_eq!(quick.unwrap().content, "done");
        let slow = HashMap::from([("how".to_string(), serde_json::json!("long"))]);
        let late = tools.execute(&ToolCall::new("wait", slow)).unwrap_err();
        assert!(
            late.to_string().contains("did not finish in 400 ms"),
            "{late}"
        );
        drop(hold);
    }

    #[test]
    fn a_memory_nobody_would_keep_refuses_the_definition() {
        let def = waiting_agent(r#""memory": { "memory_type": "episodic" }"#);
        let generator = make_response_generator(|_, _| "hello".to_string());
        let refused = create_agent_from_definition(&def, generator, &ToolRegistry::new());
        let refused = refused.err().expect("nothing would remember");
        assert!(refused.validation_errors[0].contains("memory_type = 'episodic'"));
    }

    #[test]
    fn a_tool_with_no_time_at_all_refuses_the_definition() {
        let def = waiting_agent(r#""tools": [{ "name": "wait", "timeout_ms": 0 }]"#);
        let generator = make_response_generator(|_, _| "hello".to_string());
        let refused = create_agent_from_definition(&def, generator, &ToolRegistry::new());
        assert!(refused.is_err());
    }

    // ---- E2b: parse_agent_role ----

    #[test]
    fn test_parse_agent_role_known() {
        assert_eq!(parse_agent_role("Coordinator"), AgentRole::Coordinator);
        assert_eq!(parse_agent_role("manager"), AgentRole::Coordinator);
        assert_eq!(parse_agent_role("RESEARCHER"), AgentRole::Researcher);
        assert_eq!(parse_agent_role("Analyst"), AgentRole::Analyst);
        assert_eq!(parse_agent_role("Writer"), AgentRole::Writer);
        assert_eq!(parse_agent_role("Reviewer"), AgentRole::Reviewer);
        assert_eq!(parse_agent_role("Executor"), AgentRole::Executor);
        assert_eq!(parse_agent_role("Worker"), AgentRole::Executor);
        assert_eq!(parse_agent_role("Validator"), AgentRole::Validator);
    }

    #[test]
    fn test_parse_agent_role_custom() {
        assert_eq!(parse_agent_role("unknown_role"), AgentRole::Custom);
        assert_eq!(parse_agent_role(""), AgentRole::Custom);
        assert_eq!(parse_agent_role("data_scientist"), AgentRole::Custom);
    }

    // ---- E2: role_system_prompt ----

    #[test]
    fn test_role_system_prompt_not_empty() {
        let roles = [
            AgentRole::Coordinator,
            AgentRole::Researcher,
            AgentRole::Analyst,
            AgentRole::Writer,
            AgentRole::Reviewer,
            AgentRole::Executor,
            AgentRole::Validator,
            AgentRole::Custom,
        ];
        for role in &roles {
            let prompt = role_system_prompt(role);
            assert!(
                !prompt.is_empty(),
                "Prompt for {:?} should not be empty",
                role
            );
            assert!(
                prompt.len() > 20,
                "Prompt for {:?} should be substantial",
                role
            );
        }
    }

    #[test]
    fn test_role_system_prompt_unique_per_role() {
        let coordinator = role_system_prompt(&AgentRole::Coordinator);
        let researcher = role_system_prompt(&AgentRole::Researcher);
        let analyst = role_system_prompt(&AgentRole::Analyst);
        assert_ne!(coordinator, researcher);
        assert_ne!(researcher, analyst);
        assert_ne!(coordinator, analyst);
    }

    // ---- E1: message conversion ----

    #[test]
    fn test_chat_to_loop_message() {
        let msg = chat_to_loop_message("system", "You are an AI");
        assert_eq!(msg.content, "You are an AI");
        assert!(matches!(msg.role, crate::agentic_loop::LoopRole::System));

        let msg = chat_to_loop_message("user", "Hello");
        assert!(matches!(msg.role, crate::agentic_loop::LoopRole::User));

        let msg = chat_to_loop_message("assistant", "Hi there");
        assert!(matches!(msg.role, crate::agentic_loop::LoopRole::Assistant));

        let msg = chat_to_loop_message("tool", "result: ok");
        assert!(matches!(msg.role, crate::agentic_loop::LoopRole::Tool));

        // Unknown role defaults to user
        let msg = chat_to_loop_message("unknown", "test");
        assert!(matches!(msg.role, crate::agentic_loop::LoopRole::User));
    }

    #[test]
    fn test_loop_message_to_pair() {
        use crate::agentic_loop::LoopRole;

        let msg = LoopMessage {
            role: LoopRole::System,
            content: "test".to_string(),
            tool_calls: None,
            tool_results: None,
            #[cfg(feature = "vision")]
            images: Vec::new(),
        };
        let (role, content) = loop_message_to_pair(&msg);
        assert_eq!(role, "system");
        assert_eq!(content, "test");
    }

    // ---- E3: make_response_generator ----

    #[test]
    fn test_make_response_generator() {
        let gen = make_response_generator(|msgs, _| format!("Response to {} messages", msgs.len()));
        let msgs = vec![chat_to_loop_message("user", "Hello")];
        let result = gen(&msgs, &Default::default());
        assert_eq!(result.unwrap(), "Response to 1 messages");
    }

    #[test]
    fn test_make_response_generator_factory() {
        let factory = make_response_generator_factory(|model| {
            let model_name = model.unwrap_or("default").to_string();
            make_response_generator(move |_, _| format!("Response from {}", model_name))
        });

        let gen_default = factory(None);
        assert_eq!(
            gen_default(&[], &Default::default()).unwrap(),
            "Response from default"
        );

        let gen_custom = factory(Some("gpt-4"));
        assert_eq!(
            gen_custom(&[], &Default::default()).unwrap(),
            "Response from gpt-4"
        );
    }

    // ---- E4: create_agent_from_definition ----

    fn make_test_definition() -> AgentDefinition {
        AgentDefinition {
            agent: AgentSpec {
                name: "test-agent".to_string(),
                role: Some("Analyst".to_string()),
                description: Some("Test agent".to_string()),
                system_prompt: Some("You are a test agent.".to_string()),
                model: Some("openai/gpt-4o".to_string()),
                temperature: Some(0.7),
                max_tokens: Some(1000),
                top_p: None,
                autonomy_level: Some("balanced".to_string()),
                tool_format: Default::default(),
                #[cfg(feature = "vision")]
                accepts_images: false,
                #[cfg(feature = "vision")]
                max_images_per_request: None,
            },
            tools: vec![],
            memory: None,
            guardrails: Some(GuardrailSpec {
                max_tokens_per_response: Some(500),
                block_pii: true,
                max_turns: Some(20),
                blocked_patterns: vec![],
                require_approval_for_destructive: true,
            }),
            metadata: None,
        }
    }

    #[test]
    fn test_create_agent_from_definition_basic() {
        let def = make_test_definition();
        let gen = make_response_generator(|_, _| "done".to_string());
        let registry = ToolRegistry::new();

        let result = create_agent_from_definition(&def, gen, &registry);
        assert!(result.is_ok(), "Should create agent: {:?}", result.err());
    }

    #[test]
    fn test_create_agent_from_definition_empty_name_fails() {
        let mut def = make_test_definition();
        def.agent.name = "".to_string();

        let gen = make_response_generator(|_, _| "done".to_string());
        let registry = ToolRegistry::new();

        let result = create_agent_from_definition(&def, gen, &registry);
        assert!(result.is_err(), "Empty name should fail validation");
    }

    #[test]
    fn test_create_agent_runs_task() {
        let def = make_test_definition();
        let gen = make_response_generator(|_, _| "The answer is 42.".to_string());
        let registry = ToolRegistry::new();

        let mut agent = create_agent_from_definition(&def, gen, &registry).unwrap();
        let result = agent.run("What is the answer?");
        assert!(result.is_ok());
        let result = result.unwrap();
        assert!(result.output.contains("42"));
        assert_eq!(result.iterations, 1);
    }

    /// A definition at `autonomy` with `guardrails` and two tools, `deploy`
    /// (marked as needing approval when `deploy_asks`) and `read`.
    fn a_definition(
        autonomy: &str,
        guardrails: GuardrailSpec,
        deploy_asks: bool,
    ) -> AgentDefinition {
        use crate::agent_definition::ToolRef;
        let mut def = make_test_definition();
        def.agent.autonomy_level = Some(autonomy.to_string());
        def.guardrails = Some(guardrails);
        def.tools = ["deploy", "read"]
            .iter()
            .map(|name| ToolRef {
                name: name.to_string(),
                needs_approval: *name == "deploy" && deploy_asks,
                description: None,
                timeout_ms: None,
            })
            .collect();
        def
    }

    fn guardrails_that_forbid_nothing() -> GuardrailSpec {
        GuardrailSpec {
            max_tokens_per_response: None,
            block_pii: false,
            max_turns: Some(5),
            blocked_patterns: Vec::new(),
            require_approval_for_destructive: false,
        }
    }

    /// Runs one call of `tool` with `argument` on an agent made from `def`,
    /// then lets the model answer `answer`. Returns the result, the tools
    /// that ran and what the approver was asked.
    fn run_definition(
        def: &AgentDefinition,
        tool: Option<(&str, &str)>,
        answer: &'static str,
        approver: Option<bool>,
    ) -> (Result<AgentResult, String>, Vec<String>, Vec<String>) {
        use crate::unified_tools::{ToolDef, ToolOutput};
        let ran = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let mut registry = ToolRegistry::new();
        for name in ["deploy", "read"] {
            let log = Arc::clone(&ran);
            registry.register(
                ToolDef::new(name, "counts its calls"),
                Arc::new(move |_| {
                    log.lock().expect("log").push(name.to_string());
                    Ok(ToolOutput::text("ok"))
                }),
            );
        }
        let call = tool.map(|(name, argument)| {
            serde_json::json!([{"name": name, "arguments": {"text": argument}}]).to_string()
        });
        let gen = make_response_generator(move |messages: &[LoopMessage], _| {
            let told = messages
                .iter()
                .any(|m| m.role == crate::agentic_loop::LoopRole::Tool);
            match (&call, told) {
                (Some(call), false) => call.clone(),
                _ => answer.to_string(),
            }
        });
        let asked = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let approval_handler = approver.map(|says| {
            let log = Arc::clone(&asked);
            Arc::new(crate::agent_policy::ClosureApprovalHandler::new(
                move |action, _risk| {
                    log.lock().expect("log").push(action.to_string());
                    says
                },
            )) as Arc<dyn crate::agent_policy::ApprovalHandler>
        });
        let options = AgentCreateOptions {
            approval_handler,
            ..Default::default()
        };
        let result = match create_agent_from_definition_with_options(def, gen, &registry, options) {
            Ok(mut agent) => agent.run("go"),
            Err(e) => Err(e.to_string()),
        };
        let ran = ran.lock().expect("log").clone();
        let asked = asked.lock().expect("log").clone();
        (result, ran, asked)
    }

    #[test]
    fn a_tool_the_definition_marks_as_needing_approval_asks_on_every_call() {
        // V569. Until then `needs_approval` was read and applied to nothing,
        // and an autonomous definition had a handler that approved everything.
        for autonomy in ["balanced", "autonomous"] {
            let def = a_definition(autonomy, guardrails_that_forbid_nothing(), true);

            let (result, ran, asked) =
                run_definition(&def, Some(("deploy", "v2")), "done", Some(true));
            assert_eq!(result.expect("approved").output, "done", "{autonomy}");
            assert_eq!(ran, vec!["deploy"]);
            assert_eq!(asked, vec!["ToolCall: deploy"], "{autonomy}");

            let (result, ran, _) =
                run_definition(&def, Some(("deploy", "v2")), "done", Some(false));
            assert!(result.is_err(), "{autonomy}");
            assert!(ran.is_empty(), "{autonomy}: refused and it ran");

            // Nobody to ask is a no, at the autonomous level too.
            let (result, ran, _) = run_definition(&def, Some(("deploy", "v2")), "done", None);
            let err = result.expect_err("nobody to ask");
            assert!(
                err.contains(crate::agent_policy::NO_APPROVAL_HANDLER),
                "{err}"
            );
            assert!(ran.is_empty());

            // The tool that is not marked runs unasked.
            let (result, ran, asked) = run_definition(&def, Some(("read", "x")), "done", None);
            assert!(result.is_ok(), "{autonomy}: {result:?}");
            assert_eq!(ran, vec!["read"]);
            assert!(asked.is_empty());
        }
        // And unmarked, `deploy` is a tool like the other.
        let def = a_definition("balanced", guardrails_that_forbid_nothing(), false);
        let (result, ran, _) = run_definition(&def, Some(("deploy", "v2")), "done", None);
        assert!(result.is_ok());
        assert_eq!(ran, vec!["deploy"]);
    }

    #[test]
    fn a_blocked_pattern_stops_a_tool_call_and_an_answer() {
        let guardrails = GuardrailSpec {
            blocked_patterns: vec!["DROP\\s+TABLE".to_string(), "rm -rf".to_string()],
            ..guardrails_that_forbid_nothing()
        };
        let def = a_definition("autonomous", guardrails, false);

        // In what the agent hands to a tool: the tool does not run.
        let (result, ran, _) =
            run_definition(&def, Some(("read", "DROP  TABLE users")), "done", None);
        let err = result.expect_err("blocked");
        assert!(err.contains("guardrails"), "{err}");
        assert!(err.contains("argument `text`"), "{err}");
        assert!(err.contains("DROP\\s+TABLE"), "names the pattern: {err}");
        assert!(!err.contains("users"), "repeats what matched: {err}");
        assert!(ran.is_empty(), "the tool ran: {ran:?}");

        // In what the agent answers: the answer is not returned.
        let (result, _, _) = run_definition(&def, None, "just run rm -rf / and retry", None);
        let err = result.expect_err("blocked");
        assert!(
            err.contains("blocked the answer") && err.contains("rm -rf"),
            "{err}"
        );

        // What matches nothing goes through.
        let (result, ran, _) = run_definition(&def, Some(("read", "SELECT 1")), "all good", None);
        assert_eq!(result.expect("clean").output, "all good");
        assert_eq!(ran, vec!["read"]);
    }

    #[test]
    fn a_blocked_pattern_that_is_not_a_regular_expression_refuses_the_definition() {
        let guardrails = GuardrailSpec {
            blocked_patterns: vec!["(unclosed".to_string()],
            ..guardrails_that_forbid_nothing()
        };
        let def = a_definition("balanced", guardrails, false);
        let (result, _, _) = run_definition(&def, None, "x", None);
        let err = result.expect_err("cannot be applied");
        assert!(err.contains("(unclosed"), "{err}");
        assert!(err.contains("not a regular expression"), "{err}");
    }

    #[cfg(feature = "security")]
    #[test]
    fn block_pii_stops_personal_data_in_a_tool_call_and_in_an_answer() {
        let guardrails = GuardrailSpec {
            block_pii: true,
            ..guardrails_that_forbid_nothing()
        };
        let def = a_definition("autonomous", guardrails, false);

        let (result, ran, _) = run_definition(
            &def,
            Some(("read", "mail jane.doe@example.com now")),
            "done",
            None,
        );
        let err = result.expect_err("blocked");
        assert!(err.contains("personal data (Email)"), "{err}");
        assert!(!err.contains("jane.doe"), "repeats the address: {err}");
        assert!(ran.is_empty());

        let (result, _, _) = run_definition(&def, None, "her card is 4111 1111 1111 1111", None);
        let err = result.expect_err("blocked");
        assert!(
            err.contains("blocked the answer") && err.contains("personal data"),
            "{err}"
        );

        let (result, ran, _) =
            run_definition(&def, Some(("read", "the release notes")), "done", None);
        assert_eq!(result.expect("clean").output, "done");
        assert_eq!(ran, vec!["read"]);

        // Without the flag the same text goes through.
        let def = a_definition("autonomous", guardrails_that_forbid_nothing(), false);
        let (result, ran, _) = run_definition(
            &def,
            Some(("read", "mail jane.doe@example.com now")),
            "done",
            None,
        );
        assert!(result.is_ok());
        assert_eq!(ran, vec!["read"]);
    }

    #[test]
    fn requiring_approval_for_destructive_actions_only_ever_tightens_the_threshold() {
        use crate::agent_policy::RiskLevel;
        let threshold = |autonomy: &str, destructive: bool| {
            let guardrails = GuardrailSpec {
                require_approval_for_destructive: destructive,
                ..guardrails_that_forbid_nothing()
            };
            let def = a_definition(autonomy, guardrails, false);
            build_policy(&def.agent, def.guardrails.as_ref()).require_approval_above
        };
        // Autonomous asks only about critical actions; with the flag, about
        // destructive ones too.
        assert_eq!(threshold("autonomous", false), RiskLevel::Critical);
        assert_eq!(threshold("autonomous", true), RiskLevel::High);
        // Normal already asks from medium. Until V569 the flag moved it UP to
        // high, so asking for more approval got less.
        assert_eq!(threshold("balanced", false), RiskLevel::Medium);
        assert_eq!(threshold("balanced", true), RiskLevel::Medium);
        assert_eq!(threshold("paranoid", true), RiskLevel::Safe);
    }

    #[test]
    fn the_definitions_sampling_reaches_the_model_on_every_turn() {
        use crate::autonomous_loop::SamplingParams;
        // V572. Until then the generator received the conversation alone and
        // these three fields of a definition were validated and went nowhere.
        let mut def = a_definition("autonomous", guardrails_that_forbid_nothing(), false);
        def.agent.temperature = Some(0.2);
        def.agent.top_p = Some(0.9);
        def.agent.max_tokens = Some(1000);
        def.guardrails
            .as_mut()
            .expect("there")
            .max_tokens_per_response = Some(500);

        let seen = Arc::new(std::sync::Mutex::new(Vec::<SamplingParams>::new()));
        let log = Arc::clone(&seen);
        let gen = make_response_generator(move |messages: &[LoopMessage], sampling| {
            log.lock().expect("log").push(*sampling);
            if messages
                .iter()
                .any(|m| m.role == crate::agentic_loop::LoopRole::Tool)
            {
                "done".to_string()
            } else {
                r#"[{"name": "read", "arguments": {}}]"#.to_string()
            }
        });
        let mut registry = ToolRegistry::new();
        registry.register(
            crate::unified_tools::ToolDef::new("read", "reads"),
            Arc::new(|_| Ok(crate::unified_tools::ToolOutput::text("ok"))),
        );
        let mut agent = create_agent_from_definition(&def, gen, &registry).expect("created");
        agent.run("go").expect("ran");

        let asked = SamplingParams::new()
            .with_temperature(Some(0.2))
            .with_top_p(Some(0.9))
            .with_max_tokens(Some(500));
        assert_eq!(
            *seen.lock().expect("log"),
            vec![asked, asked],
            "both turns, and the smaller of the two token limits"
        );

        // Either limit alone is the limit, and none is none.
        def.guardrails
            .as_mut()
            .expect("there")
            .max_tokens_per_response = None;
        assert_eq!(sampling_of(&def).max_tokens, Some(1000));
        def.agent.max_tokens = None;
        def.guardrails
            .as_mut()
            .expect("there")
            .max_tokens_per_response = Some(300);
        assert_eq!(sampling_of(&def).max_tokens, Some(300));
        def.guardrails = None;
        def.agent.temperature = None;
        def.agent.top_p = None;
        assert_eq!(sampling_of(&def), SamplingParams::new());
    }

    #[test]
    fn every_role_the_validator_calls_known_is_a_role_of_its_own_here() {
        // The two lists drifted until V571: the validator knew five names and
        // this parser nine, with three in common.
        for role in crate::agent_definition::KNOWN_ROLES {
            assert_ne!(
                parse_agent_role(role),
                AgentRole::Custom,
                "the validator knows `{role}` and the wiring does not"
            );
            assert_ne!(parse_agent_role(&role.to_uppercase()), AgentRole::Custom);
        }
        assert_eq!(parse_agent_role("expert"), AgentRole::Custom);
        assert!(!crate::agent_definition::KNOWN_ROLES.contains(&"expert"));
    }

    #[test]
    fn a_definition_with_an_autonomy_level_nobody_knows_is_refused() {
        // Until V567 "paranoid-mode" (a typo for "paranoid") became Normal
        // and the warning that said so was dropped: the agent ran with less
        // supervision than its definition asked for.
        let mut def = make_test_definition();
        def.agent.autonomy_level = Some("paranoid-mode".to_string());
        let gen = make_response_generator(|_, _| "x".to_string());
        let err = match create_agent_from_definition(&def, gen.clone(), &ToolRegistry::new()) {
            Ok(_) => panic!("an agent was made out of an unknown autonomy level"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("paranoid-mode")
                || err
                    .validation_errors
                    .iter()
                    .any(|e| e.contains("paranoid-mode")),
            "{err}"
        );
        // The level spelt right is accepted.
        def.agent.autonomy_level = Some("paranoid".to_string());
        assert!(create_agent_from_definition(&def, gen, &ToolRegistry::new()).is_ok());
    }

    // ---- E4b: agent_from_definition ----

    #[test]
    fn test_agent_from_definition_role() {
        let def = make_test_definition();
        let agent = agent_from_definition(&def);
        assert_eq!(agent.role, AgentRole::Analyst);
        assert_eq!(agent.name, "test-agent");
    }

    #[test]
    fn test_agent_from_definition_no_role() {
        let mut def = make_test_definition();
        def.agent.role = None;
        let agent = agent_from_definition(&def);
        assert_eq!(agent.role, AgentRole::Custom);
    }

    #[test]
    fn test_agent_from_definition_with_tools() {
        let mut def = make_test_definition();
        def.tools = vec![
            crate::agent_definition::ToolRef {
                name: "web_search".to_string(),
                needs_approval: false,
                description: None,
                timeout_ms: None,
            },
            crate::agent_definition::ToolRef {
                name: "file_read".to_string(),
                needs_approval: true,
                description: None,
                timeout_ms: None,
            },
        ];
        let agent = agent_from_definition(&def);
        assert!(agent.capabilities.contains(&"web_search".to_string()));
        assert!(agent.capabilities.contains(&"file_read".to_string()));
    }

    // ---- E5: filter_tool_registry ----

    #[test]
    fn test_filter_tool_registry_empty() {
        let registry = ToolRegistry::new();
        let def = make_test_definition();
        let (filtered, warnings) = filter_tool_registry(&registry, &def);
        assert_eq!(filtered.len(), 0);
        assert!(warnings.is_empty());
    }

    #[test]
    fn test_filter_tool_registry_missing_tool_warns() {
        let mut def = make_test_definition();
        def.tools = vec![crate::agent_definition::ToolRef {
            name: "nonexistent_tool".to_string(),
            needs_approval: false,
            description: None,
            timeout_ms: None,
        }];

        let registry = ToolRegistry::new();
        let (_, warnings) = filter_tool_registry(&registry, &def);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("nonexistent_tool"));
    }

    // ---- E9: BestFit scoring ----

    #[test]
    fn test_score_agent_exact_capability_match() {
        let agent = Agent::new("a1", "Agent 1", AgentRole::Researcher)
            .with_capability("web_search")
            .with_capability("file_read");

        let task =
            PoolTask::new("t1", "search the web").with_capabilities(vec!["web_search".to_string()]);

        let score = score_agent_for_task(&agent, &task);
        assert!(
            (score - 100.0).abs() < f64::EPSILON,
            "Full capability match = 100"
        );
    }

    #[test]
    fn test_score_agent_partial_capability_match() {
        let agent =
            Agent::new("a1", "Agent 1", AgentRole::Researcher).with_capability("web_search");

        let task = PoolTask::new("t1", "do both")
            .with_capabilities(vec!["web_search".to_string(), "file_write".to_string()]);

        let score = score_agent_for_task(&agent, &task);
        assert!((score - 50.0).abs() < f64::EPSILON, "Half match = 50");
    }

    #[test]
    fn test_score_agent_role_affinity() {
        let agent = Agent::new("a1", "Agent 1", AgentRole::Researcher);

        let task = PoolTask::new("t1", "research").with_preferred_role(AgentRole::Researcher);

        let score = score_agent_for_task(&agent, &task);
        assert!((score - 30.0).abs() < f64::EPSILON, "Role match only = 30");
    }

    #[test]
    fn test_score_agent_capability_plus_role() {
        let agent =
            Agent::new("a1", "Agent 1", AgentRole::Researcher).with_capability("web_search");

        let task = PoolTask::new("t1", "research")
            .with_capabilities(vec!["web_search".to_string()])
            .with_preferred_role(AgentRole::Researcher);

        let score = score_agent_for_task(&agent, &task);
        assert!((score - 130.0).abs() < f64::EPSILON, "100 + 30 = 130");
    }

    #[test]
    fn test_score_agent_description_fallback() {
        let agent = Agent::new("a1", "Agent 1", AgentRole::Custom).with_capability("search");

        let task = PoolTask::new("t1", "do something")
            .with_description("We need to search for information");

        let score = score_agent_for_task(&agent, &task);
        assert!(score > 0.0, "Description fallback should contribute");
        assert!(score <= 10.0, "Description max is 10");
    }

    #[test]
    fn test_score_agent_no_match() {
        let agent = Agent::new("a1", "Agent 1", AgentRole::Writer);

        let task = PoolTask::new("t1", "validate data")
            .with_capabilities(vec!["data_validation".to_string()])
            .with_preferred_role(AgentRole::Validator);

        let score = score_agent_for_task(&agent, &task);
        assert!((score - 0.0).abs() < f64::EPSILON, "No match = 0");
    }

    #[test]
    fn test_score_agent_empty_everything() {
        let agent = Agent::new("a1", "Agent 1", AgentRole::Custom);
        let task = PoolTask::new("t1", "do something");
        let score = score_agent_for_task(&agent, &task);
        assert!((score - 0.0).abs() < f64::EPSILON, "Empty = 0");
    }

    // ---- E10: AgentPool ----

    fn make_test_pool() -> AgentPool {
        let factory = make_response_generator_factory(|_| {
            make_response_generator(|_, _| "Task completed.".to_string())
        });
        AgentPool::new(3, factory, ToolRegistry::new())
    }

    #[test]
    fn test_pool_creation() {
        let pool = make_test_pool();
        assert_eq!(pool.active_count(), 0);
        assert_eq!(pool.queue_len(), 0);
        assert!(pool.completed_results().is_empty());
    }

    #[test]
    fn test_pool_submit_task() {
        let mut pool = make_test_pool();
        pool.submit_task(PoolTask::new("t1", "task 1").with_priority(5));
        pool.submit_task(PoolTask::new("t2", "task 2").with_priority(10));
        assert_eq!(pool.queue_len(), 2);
    }

    #[test]
    fn test_pool_priority_ordering() {
        let mut pool = make_test_pool();
        pool.submit_task(PoolTask::new("low", "low priority").with_priority(1));
        pool.submit_task(PoolTask::new("high", "high priority").with_priority(10));
        pool.submit_task(PoolTask::new("mid", "mid priority").with_priority(5));

        // BinaryHeap pops highest first
        let first = pool.queue.pop().unwrap();
        assert_eq!(first.task.id, "high");
        let second = pool.queue.pop().unwrap();
        assert_eq!(second.task.id, "mid");
        let third = pool.queue.pop().unwrap();
        assert_eq!(third.task.id, "low");
    }

    #[test]
    fn test_pool_equal_priority_dequeues_fifo() {
        let mut pool = make_test_pool();
        pool.submit_task(PoolTask::new("a", "first in").with_priority(5));
        pool.submit_task(PoolTask::new("b", "second in").with_priority(5));
        pool.submit_task(PoolTask::new("c", "third in").with_priority(5));

        // Same priority → submission order must be preserved (FIFO).
        assert_eq!(pool.queue.pop().unwrap().task.id, "a");
        assert_eq!(pool.queue.pop().unwrap().task.id, "b");
        assert_eq!(pool.queue.pop().unwrap().task.id, "c");
    }

    #[test]
    fn test_pool_register_definition() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());
        assert!(pool.definitions.contains_key("test-agent"));
    }

    #[test]
    fn test_pool_find_best_agent() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        let task = PoolTask::new("t1", "analyze data").with_preferred_role(AgentRole::Analyst);

        let best = pool.find_best_agent(&task);
        assert_eq!(best, Some("test-agent".to_string()));
    }

    #[test]
    fn test_pool_execute_task_sync() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        let task = PoolTask::new("t1", "What is 2+2?");
        let result = pool.execute_task_sync("test-agent", &task);
        assert!(result.is_ok());
        let result = result.unwrap();
        assert!(result.output.contains("Task completed"));
    }

    #[test]
    fn test_pool_execute_unknown_agent() {
        let mut pool = make_test_pool();
        let task = PoolTask::new("t1", "test");
        let result = pool.execute_task_sync("nonexistent", &task);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("not found"));
    }

    #[test]
    fn test_pool_capacity_limit() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        // Manually fill active agents to simulate capacity
        for i in 0..3 {
            pool.active_agents.insert(
                format!("agent-{}", i),
                PoolAgentStatus {
                    agent_id: format!("agent-{}", i),
                    task_id: format!("t-{}", i),
                    iteration: 0,
                    state: AgentState::Running,
                    cost: 0.0,
                    tools_called: Vec::new(),
                    idle_streak: 0,
                },
            );
        }

        let result = pool.spawn_agent("test-agent", PoolTask::new("t4", "overflow"));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("capacity"));
    }

    /// A pool whose agents write down their prompt, and wait at a gate if
    /// their prompt says so.
    fn gated_pool(
        max: usize,
    ) -> (
        AgentPool,
        Arc<std::sync::Mutex<Vec<String>>>,
        mpsc::Sender<()>,
    ) {
        let ran = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (open, gate) = mpsc::channel::<()>();
        let gate = Arc::new(std::sync::Mutex::new(gate));
        let log = Arc::clone(&ran);
        let factory = make_response_generator_factory(move |_| {
            let (log, gate) = (Arc::clone(&log), Arc::clone(&gate));
            make_response_generator(move |messages, _| {
                let prompt = messages
                    .last()
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
                log.lock().unwrap().push(prompt.clone());
                if prompt.contains("wait") {
                    let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(20));
                }
                format!("did {prompt}")
            })
        });
        let mut pool = AgentPool::new(max, factory, ToolRegistry::new());
        pool.register_definition(make_test_definition());
        (pool, ran, open)
    }

    #[test]
    fn the_queue_runs_by_priority_and_gives_every_result() {
        let (mut pool, ran, _open) = gated_pool(1);
        for (id, priority) in [("low", 1), ("high", 9), ("mid", 5)] {
            pool.submit_task(PoolTask::new(id, id).with_priority(priority));
        }
        let results = pool.run_queue(Duration::from_secs(20));
        assert_eq!(*ran.lock().unwrap(), ["high", "mid", "low"]);
        let ids: Vec<&str> = results.iter().map(|r| r.task_id.as_str()).collect();
        assert_eq!(ids, ["high", "mid", "low"]);
        assert!(results.iter().all(|r| r.result.is_ok()));
        assert_eq!((pool.queue_len(), pool.active_count()), (0, 0));
        assert!(pool.drain_completed().is_empty(), "each result once");
        assert_eq!(pool.completed_results().len(), 3);
    }

    #[test]
    fn one_definition_can_run_twice_and_the_limit_counts_both() {
        let (mut pool, _ran, open) = gated_pool(2);
        for id in ["a", "b", "c"] {
            pool.submit_task(PoolTask::new(id, "wait"));
        }
        assert_eq!(pool.dispatch(), 2);
        assert_eq!((pool.active_count(), pool.queue_len()), (2, 1));
        let mut ids: Vec<String> = pool
            .active_statuses()
            .into_iter()
            .map(|s| s.agent_id)
            .collect();
        ids.sort();
        assert_eq!(ids, ["test-agent", "test-agent#2"]);
        assert_eq!(pool.dispatch(), 0, "no room yet");
        for _ in 0..3 {
            open.send(()).unwrap();
        }
        let results = pool.run_queue(Duration::from_secs(20));
        assert_eq!(results.len(), 3);
    }

    #[test]
    fn a_task_that_nobody_can_do_is_an_error_and_not_a_wait() {
        let mut pool = make_test_pool();
        pool.submit_task(PoolTask::new("t", "x"));
        let results = pool.run_queue(Duration::from_secs(20));
        assert!(results[0]
            .result
            .as_ref()
            .unwrap_err()
            .contains("definitions"));
    }

    #[test]
    fn a_shutdown_does_not_wait_longer_than_it_is_told() {
        let (mut pool, ran, open) = gated_pool(1);
        pool.submit_task(PoolTask::new("t", "wait"));
        pool.dispatch();
        while ran.lock().unwrap().is_empty() {
            std::thread::sleep(Duration::from_millis(5));
        }
        let start = Instant::now();
        assert_eq!(pool.shutdown(Duration::from_millis(50)), 0);
        assert!(start.elapsed() < Duration::from_secs(5));
        drop(open);
    }

    #[test]
    fn the_status_of_a_running_agent_is_that_of_its_last_iteration() {
        // Calls a tool, and then waits inside the second answer.
        let (open, gate) = mpsc::channel::<()>();
        let gate = Arc::new(std::sync::Mutex::new(gate));
        let turns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = Arc::clone(&turns);
        let factory = make_response_generator_factory(move |_| {
            let (gate, seen) = (Arc::clone(&gate), Arc::clone(&seen));
            make_response_generator(move |_, _| {
                if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                    return r#"[{"name": "no_such_tool", "arguments": {}}]"#.to_string();
                }
                let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(20));
                "done".to_string()
            })
        });
        let mut pool = AgentPool::new(1, factory, ToolRegistry::new()).with_supervisor(
            SupervisorConfig::default()
                .with_enabled(true)
                .with_idle_streak_threshold(1),
        );
        pool.register_definition(make_test_definition());
        pool.spawn_agent("test-agent", PoolTask::new("t", "x"))
            .unwrap();
        while turns.load(Ordering::SeqCst) < 2 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(pool.active_statuses()[0].iteration, 1);
        pool.refresh();
        assert_eq!(pool.active_statuses()[0].iteration, 1);
        open.send(()).unwrap();
        assert_eq!(pool.run_queue(Duration::from_secs(20)).len(), 1);
    }

    #[test]
    fn test_pool_supervisor_disabled() {
        let mut pool = make_test_pool();
        pool.active_agents.insert(
            "a1".to_string(),
            PoolAgentStatus {
                agent_id: "a1".to_string(),
                task_id: "t1".to_string(),
                iteration: 0,
                state: AgentState::Running,
                cost: 0.0,
                tools_called: Vec::new(),
                idle_streak: 0,
            },
        );

        // Check thresholds with supervisor disabled (default)
        for i in 0..10 {
            pool.check_thresholds("a1", i, &IterationOutcome::Continue);
        }
        assert!(
            pool.trigger_log.is_empty(),
            "Supervisor disabled, no triggers"
        );
    }

    #[test]
    fn test_pool_supervisor_idle_streak() {
        let mut pool = make_test_pool();
        pool.supervisor_config = SupervisorConfig {
            enabled: true,
            idle_streak_threshold: 3,
            budget_warning_percent: 0.8,
            iteration_warning_margin: 5,
            ..Default::default()
        };

        pool.active_agents.insert(
            "a1".to_string(),
            PoolAgentStatus {
                agent_id: "a1".to_string(),
                task_id: "t1".to_string(),
                iteration: 0,
                state: AgentState::Running,
                cost: 0.0,
                tools_called: Vec::new(),
                idle_streak: 0,
            },
        );

        // 2 idle iterations: no trigger
        pool.check_thresholds("a1", 1, &IterationOutcome::Continue);
        pool.check_thresholds("a1", 2, &IterationOutcome::Continue);
        assert!(pool.trigger_log.is_empty());

        // 3rd idle iteration: trigger
        pool.check_thresholds("a1", 3, &IterationOutcome::Continue);
        assert_eq!(pool.trigger_log.len(), 1);
        assert!(matches!(
            &pool.trigger_log[0],
            TriggerReason::StuckDetected { .. }
        ));
    }

    #[test]
    fn test_pool_supervisor_idle_streak_reset() {
        let mut pool = make_test_pool();
        pool.supervisor_config = SupervisorConfig {
            enabled: true,
            idle_streak_threshold: 3,
            ..Default::default()
        };

        pool.active_agents.insert(
            "a1".to_string(),
            PoolAgentStatus {
                agent_id: "a1".to_string(),
                task_id: "t1".to_string(),
                iteration: 0,
                state: AgentState::Running,
                cost: 0.0,
                tools_called: Vec::new(),
                idle_streak: 0,
            },
        );

        pool.check_thresholds("a1", 1, &IterationOutcome::Continue);
        pool.check_thresholds("a1", 2, &IterationOutcome::Continue);
        // Reset with a Done outcome
        pool.check_thresholds("a1", 3, &IterationOutcome::Done("answer".into()));
        // Continue again
        pool.check_thresholds("a1", 4, &IterationOutcome::Continue);
        pool.check_thresholds("a1", 5, &IterationOutcome::Continue);
        // No trigger because streak was reset
        assert!(pool.trigger_log.is_empty());
    }

    #[test]
    fn test_pool_supervisor_near_iteration_limit() {
        let mut pool = make_test_pool();
        pool.supervisor_config = SupervisorConfig {
            enabled: true,
            idle_streak_threshold: 100, // high so it doesn't trigger
            budget_warning_percent: 0.8,
            iteration_warning_margin: 5,
            ..Default::default()
        };

        let mut def = make_test_definition();
        def.guardrails = Some(GuardrailSpec {
            max_turns: Some(20),
            max_tokens_per_response: None,
            block_pii: false,
            blocked_patterns: vec![],
            require_approval_for_destructive: false,
        });
        pool.register_definition(def);

        pool.active_agents.insert(
            "test-agent".to_string(),
            PoolAgentStatus {
                agent_id: "test-agent".to_string(),
                task_id: "t1".to_string(),
                iteration: 0,
                state: AgentState::Running,
                cost: 0.0,
                tools_called: Vec::new(),
                idle_streak: 0,
            },
        );

        // Iteration 14: no trigger (20 - 5 = 15)
        pool.check_thresholds("test-agent", 14, &IterationOutcome::Done("x".into()));
        assert!(pool.trigger_log.is_empty());

        // Iteration 15: trigger (>= 15)
        pool.check_thresholds("test-agent", 15, &IterationOutcome::Done("x".into()));
        assert_eq!(pool.trigger_log.len(), 1);
        assert!(matches!(
            &pool.trigger_log[0],
            TriggerReason::NearIterationLimit { .. }
        ));
    }

    // ---- E10g: TriggerReason Display ----

    #[test]
    fn test_trigger_reason_display() {
        let stuck = TriggerReason::StuckDetected {
            agent_id: "a1".to_string(),
            idle_streak: 5,
        };
        assert!(format!("{}", stuck).contains("stuck"));

        let budget = TriggerReason::BudgetWarning {
            agent_id: "a1".to_string(),
            cost: 0.5,
            budget: 1.0,
        };
        assert!(format!("{}", budget).contains("budget"));

        let limit = TriggerReason::NearIterationLimit {
            agent_id: "a1".to_string(),
            iteration: 45,
            max: 50,
        };
        assert!(format!("{}", limit).contains("iteration limit"));
    }

    // ---- E10: PoolTask ----

    #[test]
    fn test_agent_task_builder() {
        let task = PoolTask::new("t1", "do something")
            .with_priority(5)
            .with_description("A task description")
            .with_capabilities(vec!["search".to_string()])
            .with_preferred_role(AgentRole::Researcher);

        assert_eq!(task.id, "t1");
        assert_eq!(task.prompt, "do something");
        assert_eq!(task.priority, 5);
        assert_eq!(task.description.unwrap(), "A task description");
        assert_eq!(task.required_capabilities, vec!["search".to_string()]);
        assert_eq!(task.preferred_role.unwrap(), AgentRole::Researcher);
    }

    // ---- E11: Integration tests ----

    #[test]
    fn test_definition_to_agent_to_run() {
        // Full pipeline: JSON definition -> create agent -> run task
        let json = r#"{
            "agent": {
                "name": "integration-test",
                "role": "Analyst",
                "description": "Integration test agent",
                "system_prompt": "You analyze data.",
                "model": "test/model",
                "autonomy_level": "balanced"
            },
            "tools": [],
            "guardrails": {
                "max_turns": 5,
                "block_pii": false,
                "require_approval_for_destructive": false
            }
        }"#;

        let def = crate::agent_definition::AgentDefinitionLoader::from_json(json).unwrap();
        let gen =
            make_response_generator(|_, _| "Analysis complete: result is positive.".to_string());
        let registry = ToolRegistry::new();

        let mut agent = create_agent_from_definition(&def, gen, &registry).unwrap();
        let result = agent.run("Analyze the data").unwrap();

        assert!(result.output.contains("positive"));
        assert_eq!(result.iterations, 1);
    }

    #[test]
    fn test_definition_to_profile_to_bestfit() {
        let json_analyst = r#"{
            "agent": { "name": "analyst-1", "role": "Analyst" },
            "tools": [{"name": "data_query"}]
        }"#;

        let json_writer = r#"{
            "agent": { "name": "writer-1", "role": "Writer" },
            "tools": [{"name": "text_edit"}]
        }"#;

        let def_analyst =
            crate::agent_definition::AgentDefinitionLoader::from_json(json_analyst).unwrap();
        let def_writer =
            crate::agent_definition::AgentDefinitionLoader::from_json(json_writer).unwrap();

        let mut pool = make_test_pool();
        pool.register_definition(def_analyst);
        pool.register_definition(def_writer);

        // Task that needs data_query and prefers Analyst
        let task = PoolTask::new("t1", "analyze data")
            .with_capabilities(vec!["data_query".to_string()])
            .with_preferred_role(AgentRole::Analyst);

        let best = pool.find_best_agent(&task).unwrap();
        assert_eq!(best, "analyst-1", "BestFit should pick the analyst");
    }

    #[test]
    fn test_pool_drain_completed() {
        let mut pool = make_test_pool();
        let results = pool.drain_completed();
        assert!(results.is_empty(), "No completed results initially");
    }

    #[test]
    fn test_pool_spawn_and_drain() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        let task = PoolTask::new("t1", "What is 1+1?");
        pool.spawn_agent("test-agent", task).unwrap();

        let results = drain_at_least(&mut pool, 1, DRAIN_TIMEOUT);
        assert_eq!(
            results.len(),
            1,
            "the pool did not report the finished task within {DRAIN_TIMEOUT:?}"
        );
        assert_eq!(results[0].task_id, "t1");
        assert_eq!(results[0].agent_id, "test-agent");
        assert!(results[0].result.is_ok());
    }

    #[test]
    fn test_creation_error_display() {
        let err = AgentCreationError {
            message: "test error".to_string(),
            validation_errors: vec!["field A missing".to_string(), "field B invalid".to_string()],
        };
        let display = format!("{}", err);
        assert!(display.contains("test error"));
        assert!(display.contains("field A missing"));
        assert!(display.contains("field B invalid"));
    }

    // ---- E10i: CancellationToken ----

    #[test]
    fn test_pool_cancel_agent() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        // Spawn an agent
        let task = PoolTask::new("t1", "long task");
        pool.spawn_agent("test-agent", task).unwrap();

        // Cancel it
        assert!(pool.cancel_agent("test-agent"));
        assert!(!pool.cancel_agent("nonexistent"));

        let results = drain_at_least(&mut pool, 1, DRAIN_TIMEOUT);
        assert_eq!(
            results.len(),
            1,
            "the cancelled agent did not report within {DRAIN_TIMEOUT:?}"
        );
        // The result should indicate cancellation (the agent completes normally
        // because simple tasks finish before the token is checked)
    }

    #[test]
    fn what_was_stopped_is_not_a_result() {
        let (go, wait) = mpsc::channel::<()>();
        let wait = Arc::new(std::sync::Mutex::new(wait));
        let factory: ResponseGeneratorFactory = Arc::new(move |_| {
            let wait = Arc::clone(&wait);
            make_response_generator(move |_, _| {
                let _ = wait.lock().unwrap().recv_timeout(DRAIN_TIMEOUT);
                // It would go on
                r#"<tool_call>{"name": "nothing", "arguments": {"a": "b"}}</tool_call>"#.to_string()
            })
        });
        let mut pool = AgentPool::new(1, factory, ToolRegistry::new());
        pool.register_definition(make_test_definition());
        pool.spawn_agent("test-agent", PoolTask::new("t1", "long"))
            .unwrap();
        assert!(!pool.cancel_task("another"));
        assert!(pool.cancel_task("t1"));
        go.send(()).unwrap();
        let results = drain_at_least(&mut pool, 1, DRAIN_TIMEOUT);
        let why = results[0].result.as_ref().err().unwrap();
        assert!(why.contains("Cancelled"), "{why}");
    }

    // ---- E10h: InterAgentMessage ----

    #[test]
    fn test_pool_send_message() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        let task = PoolTask::new("t1", "task");
        pool.spawn_agent("test-agent", task).unwrap();

        // The agent may finish before we send the message (mock completes instantly).
        // In that case the receiver is dropped and send returns Err — which is correct
        // behavior, not a bug. We verify the mailbox was created (not "nonexistent").
        std::thread::sleep(std::time::Duration::from_millis(10));

        // Send a message — may succeed (agent still running) or fail (agent already done)
        let result = pool.send_message("test-agent", "supervisor", "check status");
        // Either Ok (message delivered) or Err containing "send failed" (agent finished)
        // but NOT "No mailbox" — the mailbox was registered
        if let Err(ref e) = result {
            assert!(
                !e.contains("No mailbox"),
                "Mailbox should have been registered: {}",
                e
            );
        }

        // Nonexistent agent
        let result = pool.send_message("nonexistent", "supervisor", "hello");
        assert!(result.is_err());

        std::thread::sleep(std::time::Duration::from_millis(100));
        pool.drain_completed();
    }

    /// Drain results until `want` of them have accumulated, or give up after
    /// `timeout`.
    ///
    /// # Why this exists instead of `sleep` then `drain_completed`
    ///
    /// Three tests in this module used to do exactly that:
    ///
    /// ```text
    /// std::thread::sleep(Duration::from_millis(200));
    /// let results = pool.drain_completed();
    /// assert_eq!(results.len(), 1);
    /// ```
    ///
    /// A fixed sleep is a **bet on the scheduler**, and it is a bet that wins on
    /// an idle machine and loses exactly when it matters. Measured 2026-09-27:
    /// `test_pool_panic_recovery` failed in CI with `left: 0, right: 1` while
    /// 5784 tests ran in parallel — 200 ms was not enough for the worker thread
    /// to be scheduled, panic, be caught, and post its result. It reproduced on
    /// the first local attempt under the same conditions.
    ///
    /// The deadline is generous on purpose: a slow pass costs a few seconds, and
    /// a flaky failure costs a red CI that nobody can tell apart from a real
    /// regression. The poll interval is short so the common case stays fast.
    ///
    /// Accumulating matters too — `drain_completed` *removes* what it returns, so
    /// a naive retry would throw away the results of the earlier attempt.
    fn drain_at_least(
        pool: &mut AgentPool,
        want: usize,
        timeout: std::time::Duration,
    ) -> Vec<PoolTaskResult> {
        let deadline = std::time::Instant::now() + timeout;
        let mut out = Vec::new();
        loop {
            out.extend(pool.drain_completed());
            if out.len() >= want || std::time::Instant::now() >= deadline {
                return out;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// How long the helpers above wait. One constant so the three call sites
    /// cannot drift apart, and so raising it is one edit rather than a hunt.
    const DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

    // ---- E10k: Panic recovery ----

    #[test]
    fn test_pool_panic_recovery() {
        let factory = make_response_generator_factory(|_| {
            make_response_generator(|_, _| -> String { panic!("test panic") })
        });
        let mut pool = AgentPool::new(3, factory, ToolRegistry::new());
        pool.register_definition(make_test_definition());

        let task = PoolTask::new("t1", "trigger panic");
        pool.spawn_agent("test-agent", task).unwrap();

        // This is the one that went red in CI on 2026-09-27. See
        // `drain_at_least` for the measurement.
        let results = drain_at_least(&mut pool, 1, DRAIN_TIMEOUT);
        assert_eq!(
            results.len(),
            1,
            "the pool did not report the panicking agent within {DRAIN_TIMEOUT:?}; \
             a panic that is never reported is the failure this test exists to catch"
        );
        assert!(results[0].result.is_err());
        let err = results[0].result.as_ref().unwrap_err();
        assert!(
            err.contains("panicked"),
            "Error should mention panic: {}",
            err
        );
    }

    // ---- E10l: Graceful shutdown ----

    #[test]
    fn test_pool_shutdown() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());

        let task = PoolTask::new("t1", "quick task");
        pool.spawn_agent("test-agent", task).unwrap();

        let completed = pool.shutdown(std::time::Duration::from_secs(5));
        assert_eq!(completed, 1);
        assert!(pool.is_shutting_down());
        assert!(pool.active_agents.is_empty());
    }

    #[test]
    fn test_pool_shutdown_rejects_new_tasks() {
        let mut pool = make_test_pool();
        pool.register_definition(make_test_definition());
        pool.shutting_down = true;

        let task = PoolTask::new("t1", "task");
        let result = pool.spawn_agent("test-agent", task);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("shutting down"));
    }

    // ---- E10f: trigger_supervisor ----

    #[test]
    fn test_trigger_supervisor_disabled() {
        let mut pool = make_test_pool();
        let reason = TriggerReason::StuckDetected {
            agent_id: "a1".to_string(),
            idle_streak: 5,
        };
        assert!(pool.trigger_supervisor(&reason).is_none());
    }

    #[test]
    fn test_trigger_supervisor_enabled() {
        let mut pool = make_test_pool();
        pool.supervisor_config = SupervisorConfig {
            enabled: true,
            idle_streak_threshold: 3,
            budget_warning_percent: 0.8,
            iteration_warning_margin: 5,
            min_interval: std::time::Duration::from_millis(0), // no throttle for test
            supervisor_model: None,
        };

        let reason = TriggerReason::StuckDetected {
            agent_id: "a1".to_string(),
            idle_streak: 5,
        };
        let result = pool.trigger_supervisor(&reason);
        assert!(result.is_some(), "Supervisor should produce a result");
    }

    #[test]
    fn test_trigger_supervisor_min_interval() {
        let mut pool = make_test_pool();
        pool.supervisor_config = SupervisorConfig {
            enabled: true,
            idle_streak_threshold: 3,
            budget_warning_percent: 0.8,
            iteration_warning_margin: 5,
            min_interval: std::time::Duration::from_secs(60),
            supervisor_model: None,
        };

        let reason = TriggerReason::StuckDetected {
            agent_id: "a1".to_string(),
            idle_streak: 5,
        };

        // First activation should work
        let result1 = pool.trigger_supervisor(&reason);
        assert!(result1.is_some());

        // Second activation should be throttled
        let result2 = pool.trigger_supervisor(&reason);
        assert!(result2.is_none(), "Should be throttled by min_interval");
    }

    // ---- E10m: SupervisorConfig defaults ----

    #[test]
    fn test_supervisor_config_defaults() {
        let config = SupervisorConfig::default();
        assert!(!config.enabled);
        assert_eq!(config.idle_streak_threshold, 5);
        assert!((config.budget_warning_percent - 0.8).abs() < f64::EPSILON);
        assert_eq!(config.iteration_warning_margin, 5);
        assert_eq!(config.min_interval, std::time::Duration::from_secs(30));
        assert!(config.supervisor_model.is_none());
    }

    // ---- E12a: model_override in PoolTask ----

    #[test]
    fn test_pool_task_model_override() {
        let task = PoolTask::new("t1", "task").with_model_override("gpt-4-turbo");
        assert_eq!(task.model_override.as_deref(), Some("gpt-4-turbo"));
    }

    #[test]
    fn test_model_priority_chain() {
        // When task has model_override, it should take priority over def.agent.model
        let factory = make_response_generator_factory(|model| {
            let model_name = model.unwrap_or("default").to_string();
            make_response_generator(move |_, _| format!("Response from {}", model_name))
        });
        let mut pool = AgentPool::new(3, factory, ToolRegistry::new());

        // Definition has model "openai/gpt-4o"
        let mut def = make_test_definition();
        def.agent.model = Some("openai/gpt-4o".to_string());
        pool.register_definition(def);

        // Task with model_override
        let task = PoolTask::new("t1", "test").with_model_override("local/llama3");
        let result = pool.execute_task_sync("test-agent", &task).unwrap();
        assert!(
            result.output.contains("local/llama3"),
            "model_override should take priority: {}",
            result.output
        );

        // Task without model_override → falls back to definition model
        let task2 = PoolTask::new("t2", "test");
        let result2 = pool.execute_task_sync("test-agent", &task2).unwrap();
        assert!(
            result2.output.contains("openai/gpt-4o"),
            "Should fall back to definition model: {}",
            result2.output
        );
    }

    // ---- AgentCreateOptions ----

    #[test]
    fn test_create_agent_with_options() {
        let def = make_test_definition();
        let gen = make_response_generator(|_, _| "done".to_string());
        let registry = ToolRegistry::new();

        let token = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (_, rx) = mpsc::channel();

        let options = AgentCreateOptions {
            cancellation_token: Some(token),
            mailbox: Some(rx),
            no_egress: false,
            adversary_inspector: false,
            approval_handler: None,
            iteration_hook: None,
            event_hook: None,
            git_rollback: None,
        };

        let result = create_agent_from_definition_with_options(&def, gen, &registry, options);
        assert!(result.is_ok());
    }

    // ---- InterAgentMessage ----

    #[test]
    fn test_inter_agent_message() {
        let msg = crate::autonomous_loop::InterAgentMessage {
            from: "agent-1".to_string(),
            content: "hello world".to_string(),
            timestamp: 1234567890,
        };
        assert_eq!(msg.from, "agent-1");
        assert_eq!(msg.content, "hello world");
        assert_eq!(msg.timestamp, 1234567890);
    }

    // ---- I1: AgentPlanningState (MCTS wiring) ----

    #[cfg(feature = "devtools")]
    mod mcts_tests {
        use super::*;
        use crate::mcts_planner::{MctsConfig, MctsPlanner, MctsState};
        use crate::unified_tools::ToolDef;

        fn make_test_tools() -> Vec<ToolDef> {
            vec![
                ToolDef::new("web_search", "Search the web for information"),
                ToolDef::new("file_read", "Read a file from the filesystem"),
                ToolDef::new("calculator", "Perform mathematical calculations"),
                ToolDef::new("summarize", "Summarize text content"),
            ]
        }

        #[test]
        fn test_agent_planning_state_actions() {
            let tools = make_test_tools();
            let state = AgentPlanningState::from_registry(
                "search for data and calculate results",
                &tools,
                3,
                Vec::new(),
            );

            let actions = state.available_actions();
            assert_eq!(actions.len(), 4, "All 4 tools should be available");
            assert!(actions.contains(&"web_search".to_string()));
        }

        #[test]
        fn test_agent_planning_state_terminal() {
            let tools = make_test_tools();
            let state = AgentPlanningState::from_registry(
                "test",
                &tools,
                2, // max_depth = 2
                Vec::new(),
            );

            assert!(!state.is_terminal());

            let s1 = state.apply_action(&"web_search".to_string()).unwrap();
            assert!(!s1.is_terminal());

            let s2 = s1.apply_action(&"file_read".to_string()).unwrap();
            assert!(s2.is_terminal(), "Should be terminal at max_depth");
        }

        #[test]
        fn test_agent_planning_state_apply() {
            let tools = make_test_tools();
            let state = AgentPlanningState::from_registry("test", &tools, 3, Vec::new());

            let new_state = state.apply_action(&"web_search".to_string()).unwrap();

            // Original should be unchanged
            assert_eq!(state.completed_actions.len(), 0);
            // New state should have the action
            assert_eq!(new_state.completed_actions.len(), 1);
            assert_eq!(new_state.completed_actions[0], "web_search");
        }

        #[test]
        fn test_agent_planning_state_used_tools_excluded() {
            let tools = make_test_tools();
            let state = AgentPlanningState::from_registry("test", &tools, 5, Vec::new());

            let s1 = state.apply_action(&"web_search".to_string()).unwrap();
            let actions = s1.available_actions();
            assert_eq!(actions.len(), 3, "web_search should be excluded");
            assert!(!actions.contains(&"web_search".to_string()));
        }

        #[test]
        fn test_agent_reward_model_relevance() {
            let tools = make_test_tools();
            let state = AgentPlanningState::from_registry(
                "search for information on the web",
                &tools,
                3,
                Vec::new(),
            );

            let relevant = state.apply_action(&"web_search".to_string()).unwrap();
            let irrelevant = state.apply_action(&"calculator".to_string()).unwrap();

            assert!(
                relevant.reward() > irrelevant.reward(),
                "web_search should score higher for 'search for information on the web': {} vs {}",
                relevant.reward(),
                irrelevant.reward()
            );
        }

        #[test]
        fn test_agent_reward_model_diversity() {
            let tools = vec![
                ToolDef::new("search", "Search for data"),
                ToolDef::new("analyze", "Analyze data"),
            ];
            let state = AgentPlanningState::from_registry("search data", &tools, 5, Vec::new());

            // Use diverse tools
            let s1 = state.apply_action(&"search".to_string()).unwrap();
            let s2 = s1.apply_action(&"analyze".to_string()).unwrap();
            let diverse_reward = s2.reward();

            // The reward should be positive since we used diverse tools
            assert!(
                diverse_reward > 0.0,
                "Diverse tool use should yield positive reward"
            );
        }

        #[test]
        fn test_mcts_plan_next_actions() {
            let tools = make_test_tools();
            let state = AgentPlanningState::from_registry(
                "search the web for information",
                &tools,
                3,
                Vec::new(),
            );

            let config = MctsConfig {
                max_iterations: 100,
                exploration_constant: std::f64::consts::SQRT_2,
                max_depth: 3,
                simulation_depth: 3,
                discount_factor: 0.99,
            };
            let planner = MctsPlanner::new(config);

            let actions = plan_next_actions(&planner, &state);
            // Should return a non-empty sequence since the goal is clear
            // (web_search is highly relevant to "search the web")
            assert!(!actions.is_empty(), "Should plan at least one action");
        }

        #[test]
        fn test_mcts_plan_empty_tools() {
            let state = AgentPlanningState::from_registry(
                "do something",
                &[], // No tools
                3,
                Vec::new(),
            );

            let planner = MctsPlanner::with_defaults();
            let actions = plan_next_actions(&planner, &state);
            assert!(actions.is_empty(), "No tools = no actions");
        }

        #[test]
        fn test_mcts_plan_memory_bonus() {
            let tools = make_test_tools();
            let state_no_memory =
                AgentPlanningState::from_registry("search data", &tools, 3, Vec::new());

            let state_with_memory = AgentPlanningState::from_registry(
                "search data",
                &tools,
                3,
                vec!["Previously used web_search successfully for data retrieval".to_string()],
            );

            let s1 = state_no_memory
                .apply_action(&"web_search".to_string())
                .unwrap();
            let s2 = state_with_memory
                .apply_action(&"web_search".to_string())
                .unwrap();

            assert!(
                s2.reward() >= s1.reward(),
                "Memory hints should give bonus: {} vs {}",
                s2.reward(),
                s1.reward()
            );
        }
    }
}
