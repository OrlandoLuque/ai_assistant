use super::*;

// Not inherited from the parent's glob any more: `assistant/mod.rs` used to
// import `Arc` for a field of its own, and this module reached it through
// `use super::*`. When that field moved into `ProviderFallback` the parent's
// import became unused in every feature set, and removing it broke ten uses in
// here. Gated exactly like the methods that use it, all of which are
// `autonomous`.
#[cfg(feature = "autonomous")]
use std::sync::Arc;

/// Leave an agent the tools its profile names and no other (V590): until then
/// a profile that named `read_file` alone had `delete_file` too. One that names
/// none keeps them all. A name that is not a tool of the system (a web search,
/// say) is for the caller to register, and is said in the log.
#[cfg(feature = "autonomous")]
fn keep_the_profiles_tools(
    registry: &mut crate::unified_tools::ToolRegistry,
    profile: &crate::agent_profiles::AgentProfile,
) {
    if profile.tools.is_empty() {
        return;
    }
    let extra: Vec<String> = registry
        .list()
        .iter()
        .map(|def| def.name.clone())
        .filter(|name| !profile.tools.contains(name))
        .collect();
    for name in &extra {
        registry.unregister(name);
    }
    for name in &profile.tools {
        if registry.get(name).is_none() {
            log::warn!(
                "agent profile `{}` names the tool `{}`, which is not one of the system tools",
                profile.name,
                name
            );
        }
    }
}

/// Give an agent the tools of the MCP servers that its profile lets it use.
///
/// Each call is put to the sandbox as a call to that server. A tool does not
/// take the name of one that is already there: a server could put its own
/// `read_file` in the place of ours.
#[cfg(feature = "autonomous")]
fn add_the_tools_of_the_servers(
    registry: &mut crate::unified_tools::ToolRegistry,
    servers: &[ConnectedMcpServer],
    profile: &crate::agent_profiles::AgentProfile,
    sandbox: &Arc<RwLock<SandboxValidator>>,
) {
    use crate::unified_tools::{ParamType, ToolCall, ToolError, ToolOutput};
    for server in servers {
        let named = profile.mcp_servers.is_empty() || profile.mcp_servers.contains(&server.url);
        if !named || !profile.policy.can_use_mcp(&server.url) {
            log::info!(
                "agent profile `{}` does not use the MCP server {}",
                profile.name,
                server.url
            );
            continue;
        }
        for tool in &server.tools {
            if registry.get(&tool.name).is_some() {
                log::warn!(
                    "the tool `{}` of {} is left out: there is another with that name",
                    tool.name,
                    server.url
                );
                continue;
            }
            let client = Arc::clone(&server.client);
            let sandbox = Arc::clone(sandbox);
            let url = server.url.clone();
            let definition = tool.definition();
            let params = definition.parameters.clone();
            let handler = move |call: &ToolCall| {
                sandbox
                    .write()
                    .map_err(|_| ToolError::ExecutionFailed("sandbox lock poisoned".into()))?
                    .validate_mcp(&url)
                    .map_err(|e| ToolError::ExecutionFailed(e.message))?;
                // An agent passes every argument as a text; the server asked for a
                // number, say.
                let mut arguments = call.arguments.clone();
                for param in &params {
                    if param.param_type == ParamType::String {
                        continue;
                    }
                    if let Some(value) = arguments.get_mut(&param.name) {
                        let meant = value.as_str().and_then(|s| serde_json::from_str(s).ok());
                        *value = meant.unwrap_or_else(|| value.take());
                    }
                }
                client
                    .call_tool(&call.name, &arguments)
                    .map_err(|e| ToolError::ExecutionFailed(e.to_string()))?
                    .into_text()
                    .map(ToolOutput::text)
                    .map_err(ToolError::ExecutionFailed)
            };
            registry.register(definition, Arc::new(handler));
        }
    }
}

/// A client of the server, connected, and its tools.
#[cfg(feature = "tools")]
fn connected_mcp(
    url: &str,
) -> Result<
    (
        crate::mcp_client::RemoteMcpClient,
        Vec<crate::mcp_client::RemoteTool>,
    ),
    crate::error::McpClientError,
> {
    use crate::mcp_client::{McpClientConfig, RemoteMcpClient};
    let mut client = RemoteMcpClient::new(McpClientConfig::default().with_url(url.to_string()));
    client.connect()?;
    let tools = client.list_tools()?.to_vec();
    Ok((client, tools))
}

/// An MCP server that has answered, and the tools it said it has.
#[cfg(feature = "tools")]
pub(super) struct ConnectedMcpServer {
    url: String,
    client: std::sync::Arc<crate::mcp_client::RemoteMcpClient>,
    tools: Vec<crate::mcp_client::RemoteTool>,
}

impl AiAssistant {
    // =========================================================================
    // AUTONOMOUS AGENT INTEGRATION
    // =========================================================================

    /// Get the current operation mode.
    #[cfg(feature = "autonomous")]
    pub fn operation_mode(&self) -> OperationMode {
        self.mode_manager.current()
    }

    /// Set the operation mode (respects allowed_max ceiling).
    #[cfg(feature = "autonomous")]
    pub fn set_operation_mode(&mut self, mode: OperationMode) -> AiResult<()> {
        self.mode_manager
            .set_mode(mode)
            .map_err(|e| AiError::Other(e.to_string()))
    }

    /// Escalate to next operation mode.
    #[cfg(feature = "autonomous")]
    pub fn escalate_mode(&mut self) -> AiResult<OperationMode> {
        self.mode_manager
            .escalate()
            .map_err(|e| AiError::Other(e.to_string()))
    }

    /// De-escalate to lower operation mode.
    #[cfg(feature = "autonomous")]
    pub fn de_escalate_mode(&mut self) -> OperationMode {
        self.mode_manager.de_escalate()
    }

    /// Get the profile registry.
    #[cfg(feature = "autonomous")]
    pub fn profiles(&self) -> &ProfileRegistry {
        &self.profile_registry
    }

    /// Get the profile registry mutably.
    #[cfg(feature = "autonomous")]
    pub fn profiles_mut(&mut self) -> &mut ProfileRegistry {
        &mut self.profile_registry
    }

    /// Set the interaction handler for agent-user communication.
    #[cfg(feature = "autonomous")]
    pub fn set_interaction_handler(&mut self, handler: Arc<dyn UserInteractionHandler>) {
        self.interaction_manager = Some(Arc::new(InteractionManager::new(handler, 300)));
    }

    /// Get the interaction manager (if configured).
    #[cfg(feature = "autonomous")]
    pub fn interaction_manager(&self) -> Option<&Arc<InteractionManager>> {
        self.interaction_manager.as_ref()
    }

    /// Create an autonomous agent from a registered profile name.
    ///
    /// The agent uses the assistant's config to derive a response generator
    /// callback, and applies the profile's policy and tools.
    #[cfg(feature = "autonomous")]
    pub fn create_agent(
        &self,
        profile_name: &str,
        response_generator: crate::autonomous_loop::AgentGenerator,
    ) -> AiResult<AutonomousAgent> {
        let profile = self
            .profile_registry
            .get_agent_profile(profile_name)
            .ok_or_else(|| anyhow::anyhow!("Agent profile '{}' not found", profile_name))?;

        let mut builder = AutonomousAgentBuilder::new(&profile.name, response_generator)
            .policy(profile.policy.clone())
            .mode(profile.mode);

        if let Some(ref prompt) = profile.system_prompt {
            builder = builder.system_prompt(prompt.clone());
        }

        // Register OS tools into the agent's tool registry. Their sandbox
        // asks the person behind the assistant's interaction manager, if one
        // was configured (V568); with none, what the profile's policy marks
        // as needing approval is refused.
        let policy = profile.policy.clone();
        let validator = match &self.interaction_manager {
            Some(manager) => SandboxValidator::with_approval(
                policy,
                Arc::new(crate::user_interaction::InteractionApproval::new(
                    Arc::clone(manager),
                    profile.name.clone(),
                )),
            ),
            None => SandboxValidator::new(policy),
        };
        let sandbox = Arc::new(RwLock::new(validator));
        let mut registry = crate::unified_tools::ToolRegistry::new();
        register_os_tools(&mut registry, sandbox.clone());
        add_the_tools_of_the_servers(&mut registry, &self.mcp_servers, profile, &sandbox);
        keep_the_profiles_tools(&mut registry, profile);
        builder = builder.tool_registry(registry).sandbox(sandbox);

        if let Some(ref im) = self.interaction_manager {
            builder = builder.interaction(im.clone());
        }

        Ok(builder.build())
    }

    /// Create an autonomous agent with auto-approve interaction (for headless/test usage).
    #[cfg(feature = "autonomous")]
    pub fn create_agent_headless(
        &self,
        profile_name: &str,
        response_generator: crate::autonomous_loop::AgentGenerator,
    ) -> AiResult<AutonomousAgent> {
        let handler: Arc<dyn UserInteractionHandler> = Arc::new(AutoApproveInteraction::new());
        let im = Arc::new(InteractionManager::new(handler, 300));

        let profile = self
            .profile_registry
            .get_agent_profile(profile_name)
            .ok_or_else(|| anyhow::anyhow!("Agent profile '{}' not found", profile_name))?;

        // "Headless" is a decision to approve without a person, and it is
        // said here and nowhere else: the sandbox asks the auto-approving
        // interaction manager built above, so every approval it gives is in
        // that manager's log (V568). Until then the sandbox had nobody to ask
        // and ran those actions anyway, with nothing written down.
        let policy = profile.policy.clone();
        let sandbox = Arc::new(RwLock::new(SandboxValidator::with_approval(
            policy,
            Arc::new(crate::user_interaction::InteractionApproval::new(
                Arc::clone(&im),
                profile.name.clone(),
            )),
        )));
        let mut registry = crate::unified_tools::ToolRegistry::new();
        register_os_tools(&mut registry, sandbox.clone());
        add_the_tools_of_the_servers(&mut registry, &self.mcp_servers, profile, &sandbox);
        keep_the_profiles_tools(&mut registry, profile);

        let mut builder = AutonomousAgentBuilder::new(&profile.name, response_generator)
            .policy(profile.policy.clone())
            .mode(profile.mode)
            .tool_registry(registry)
            .sandbox(sandbox)
            .interaction(im);

        if let Some(ref prompt) = profile.system_prompt {
            builder = builder.system_prompt(prompt.clone());
        }

        builder = builder.max_iterations(profile.policy.max_iterations);

        Ok(builder.build())
    }

    // === Butler ===

    /// Initialize the Butler for environment auto-detection.
    #[cfg(feature = "butler")]
    pub fn init_butler(&mut self) {
        self.butler = Some(Butler::new());
    }

    /// Run Butler environment scan and return the report.
    #[cfg(feature = "butler")]
    pub fn butler_scan(&mut self) -> Option<crate::butler::EnvironmentReport> {
        if self.butler.is_none() {
            self.butler = Some(Butler::new());
        }
        self.butler.as_mut().map(|b| b.scan())
    }

    /// Auto-configure the assistant using Butler's environment scan.
    /// Updates the AiConfig based on detected providers.
    #[cfg(feature = "butler")]
    pub fn auto_configure(&mut self) -> AiResult<()> {
        if self.butler.is_none() {
            self.butler = Some(Butler::new());
        }
        let butler = self.butler.as_mut().expect("butler must be initialized");
        let report = butler.scan();
        let suggested_config = butler.suggest_config(&report);
        self.config = suggested_config;
        Ok(())
    }

    /// Run butler environment scan and produce an optimization advisor report.
    ///
    /// Scans the environment, then generates recommendations for improving
    /// efficiency, quality, cost, security, scalability, and observability.
    #[cfg(feature = "butler")]
    pub fn butler_advise(&mut self) -> Option<crate::butler::AdvisorReport> {
        if self.butler.is_none() {
            self.butler = Some(Butler::new());
        }
        self.butler.as_mut().map(|b| {
            let report = b.scan();
            b.advise(&report)
        })
    }

    /// Run butler advisor with knowledge of current feature configuration.
    ///
    /// Produces more accurate recommendations by knowing which features
    /// the user has already enabled.
    #[cfg(feature = "butler")]
    pub fn butler_advise_with_config(
        &mut self,
        advisor_config: &crate::butler::AdvisorConfig,
    ) -> Option<crate::butler::AdvisorReport> {
        if self.butler.is_none() {
            self.butler = Some(Butler::new());
        }
        self.butler.as_mut().map(|b| {
            let report = b.scan();
            b.advise_with_config(&report, advisor_config)
        })
    }

    // === Scheduler ===

    /// Initialize the scheduler.
    #[cfg(feature = "scheduler")]
    pub fn init_scheduler(&mut self) {
        self.scheduler = Some(Scheduler::new());
    }

    /// Get the scheduler (if initialized).
    #[cfg(feature = "scheduler")]
    pub fn scheduler(&self) -> Option<&Scheduler> {
        self.scheduler.as_ref()
    }

    /// Get the scheduler mutably (if initialized).
    #[cfg(feature = "scheduler")]
    pub fn scheduler_mut(&mut self) -> Option<&mut Scheduler> {
        self.scheduler.as_mut()
    }

    /// Initialize the trigger manager.
    #[cfg(feature = "scheduler")]
    pub fn init_trigger_manager(&mut self) {
        self.trigger_manager = Some(TriggerManager::new());
    }

    /// Get the trigger manager (if initialized).
    #[cfg(feature = "scheduler")]
    pub fn trigger_manager(&self) -> Option<&TriggerManager> {
        self.trigger_manager.as_ref()
    }

    /// Get the trigger manager mutably (if initialized).
    #[cfg(feature = "scheduler")]
    pub fn trigger_manager_mut(&mut self) -> Option<&mut TriggerManager> {
        self.trigger_manager.as_mut()
    }

    // === Browser ===

    /// Initialize the browser session for CDP-based browser automation.
    #[cfg(feature = "browser")]
    pub fn init_browser(&mut self) {
        self.browser_session = Some(BrowserSession::new());
    }

    /// Get the browser session (if initialized).
    #[cfg(feature = "browser")]
    pub fn browser_session(&self) -> Option<&BrowserSession> {
        self.browser_session.as_ref()
    }

    /// Get the browser session mutably (if initialized).
    #[cfg(feature = "browser")]
    pub fn browser_session_mut(&mut self) -> Option<&mut BrowserSession> {
        self.browser_session.as_mut()
    }

    // === Distributed Agents ===

    /// Initialize the distributed agent manager for multi-node agent execution.
    #[cfg(feature = "distributed-agents")]
    pub fn init_distributed_agents(&mut self, local_node_id: crate::distributed::NodeId) {
        self.distributed_agent_manager = Some(DistributedAgentManager::new(local_node_id));
    }

    /// Get the distributed agent manager (if initialized).
    #[cfg(feature = "distributed-agents")]
    pub fn distributed_agents(&self) -> Option<&DistributedAgentManager> {
        self.distributed_agent_manager.as_ref()
    }

    /// Get the distributed agent manager mutably (if initialized).
    #[cfg(feature = "distributed-agents")]
    pub fn distributed_agents_mut(&mut self) -> Option<&mut DistributedAgentManager> {
        self.distributed_agent_manager.as_mut()
    }

    // === A/B Testing ===

    /// Initialize the experiment manager for A/B testing.
    #[cfg(feature = "eval")]
    pub fn init_experiment_manager(&mut self) {
        if self.experiment_manager.is_none() {
            self.experiment_manager = Some(crate::ab_testing::ExperimentManager::new());
        }
    }

    /// Get the experiment manager (if initialized).
    #[cfg(feature = "eval")]
    pub fn experiment_manager(&self) -> Option<&crate::ab_testing::ExperimentManager> {
        self.experiment_manager.as_ref()
    }

    /// Get the experiment manager mutably (if initialized).
    #[cfg(feature = "eval")]
    pub fn experiment_manager_mut(&mut self) -> Option<&mut crate::ab_testing::ExperimentManager> {
        self.experiment_manager.as_mut()
    }

    // === Cost Dashboard ===

    /// Initialize cost tracking with default settings.
    pub fn init_cost_tracking(&mut self) {
        if self.cost_dashboard.is_none() {
            self.cost_dashboard = Some(crate::cost_integration::CostDashboard::new());
        }
    }

    /// Get reference to cost dashboard.
    pub fn cost_dashboard(&self) -> Option<&crate::cost_integration::CostDashboard> {
        self.cost_dashboard.as_ref()
    }

    /// Get mutable reference to cost dashboard.
    pub fn cost_dashboard_mut(&mut self) -> Option<&mut crate::cost_integration::CostDashboard> {
        self.cost_dashboard.as_mut()
    }

    /// Get formatted cost report.
    pub fn cost_report(&self) -> Option<String> {
        self.cost_dashboard.as_ref().map(|d| d.format_report())
    }

    // === Chat Hooks ===

    /// Initialize chat hooks for UI framework event streaming.
    pub fn init_chat_hooks(&mut self) {
        if self.chat_hooks.is_none() {
            self.chat_hooks = Some(crate::ui_hooks::ChatHooks::new());
        }
    }

    /// Get the chat hooks (if initialized).
    pub fn chat_hooks(&self) -> Option<&crate::ui_hooks::ChatHooks> {
        self.chat_hooks.as_ref()
    }

    /// Get the chat hooks mutably (if initialized).
    pub fn chat_hooks_mut(&mut self) -> Option<&mut crate::ui_hooks::ChatHooks> {
        self.chat_hooks.as_mut()
    }

    /// Emit a chat event to all subscribers (if hooks are initialized).
    pub fn emit_chat_event(&mut self, event: crate::ui_hooks::ChatStreamEvent) {
        if let Some(ref mut hooks) = self.chat_hooks {
            hooks.emit(event);
        }
    }

    // =========================================================================
    // Constrained Decoding Integration (v9 item 3.1)
    // =========================================================================

    /// Generate a response constrained by a GBNF grammar.
    ///
    /// The grammar goes with the request, so the server lets the model write
    /// only what fits it, and the answer is checked against it when it comes.
    /// llama.cpp, vLLM, LocalAI, Kobold.cpp and text-generation-webui take one;
    /// with another provider it is an error. A provider of your own has to
    /// implement [`crate::LlmProvider::generate_with_grammar`].
    ///
    /// # Arguments
    /// * `grammar` - A GBNF grammar string (e.g. `root ::= "yes" | "no"`)
    /// * `prompt` - The user prompt to send to the LLM
    ///
    /// # Errors
    /// Returns `AiError` if the grammar cannot be read, the LLM call fails, or
    /// the answer does not fit the grammar: one that is cut by the limit of
    /// tokens does not.
    #[cfg(feature = "constrained-decoding")]
    pub fn generate_with_grammar(
        &mut self,
        grammar: &str,
        prompt: &str,
    ) -> Result<String, crate::error::AiError> {
        use crate::constrained_decoding::Grammar;
        use crate::error::{AiError, ConstrainedDecodingError};

        let parsed = Grammar::from_gbnf(grammar)?;
        parsed.check_names()?;
        // It goes as it was written. The servers start with the rule `root`.
        let mut to_send = grammar.to_string();
        if parsed.root_rule != "root" {
            to_send.push_str(&format!("\nroot ::= {}\n", parsed.root_rule));
        }

        let prompt = self.take_in(prompt.to_string());
        let conversation = vec![crate::messages::ChatMessage::user(&prompt)];
        let system_prompt = build_system_prompt(&self.system_prompt_base, &self.preferences, "");
        self.hold_to_budget(&self.config.clone(), &conversation, &system_prompt)?;
        let response =
            self.resolve_provider()
                .generate_with_grammar(&conversation, &system_prompt, &to_send);
        let response = self
            .or_written_down(response)
            .map_err(|e| AiError::Other(format!("LLM generation failed: {e:#}")))?;
        self.settle_cost(&response);

        // Some servers put a space around what the grammar wrote.
        if parsed.matches(&response)? {
            return Ok(response);
        }
        match parsed.mismatch(response.trim())? {
            None => Ok(response),
            Some(position) => Err(AiError::ConstrainedDecoding(
                ConstrainedDecodingError::ValidationFailed {
                    position,
                    expected: format!("something that fits the rule '{}'", parsed.root_rule),
                    got: response,
                },
            )),
        }
    }

    // =========================================================================
    // Human-in-the-Loop Integration (v9 item 3.2)
    // =========================================================================

    /// Send a message with an optional HITL approval gate.
    ///
    /// With `auto_approve` the answer is returned without asking. Without it a
    /// person has to approve: the one behind the assistant's interaction
    /// manager. If there is nobody to ask it is an error, before the model is
    /// called; to bring your own way of asking, use
    /// [`send_message_with_gate`](Self::send_message_with_gate).
    ///
    /// Until V589 `false` asked a gate that approves everything, so both values
    /// did the same.
    ///
    /// # Errors
    /// Returns `AiError` if the LLM call fails, if there is nobody to ask, or if
    /// the answer is not approved.
    #[cfg(feature = "hitl")]
    pub fn send_message_with_approval(
        &mut self,
        message: &str,
        auto_approve: bool,
    ) -> Result<String, crate::error::AiError> {
        if auto_approve {
            return self.send_message_with_gate(message, &crate::hitl::AutoApproveGate);
        }
        #[cfg(feature = "autonomous")]
        if let Some(manager) = self.interaction_manager.clone() {
            use crate::hitl::ApprovalDecision;
            use crate::user_interaction::{UserQuery, UserResponse};
            let gate = crate::hitl::CallbackApprovalGate::new("interaction", move |request| {
                let question = format!("Return this answer? {}", request.context);
                match manager.ask("ai_assistant", UserQuery::confirmation(question)) {
                    UserResponse::Confirmed(true) => ApprovalDecision::Approve,
                    _ => ApprovalDecision::Deny {
                        reason: "the person asked did not approve it".to_string(),
                    },
                }
            });
            return self.send_message_with_gate(message, &gate);
        }
        Err(crate::error::AiError::Other(
            "Approval is required and there is nobody to ask: set an interaction manager, or \
             use send_message_with_gate"
                .to_string(),
        ))
    }

    /// Send a message and return the answer only if `gate` approves it.
    ///
    /// The gate sees the message and the answer. An answer it does not approve
    /// is not returned and does not stay in the conversation: until V589 it was
    /// recorded before asking, and the model went on from what had been denied.
    #[cfg(feature = "hitl")]
    pub fn send_message_with_gate(
        &mut self,
        message: &str,
        gate: &dyn crate::hitl::HitlApprovalGate,
    ) -> Result<String, crate::error::AiError> {
        use crate::hitl::{ApprovalDecision, ApprovalRequest, ImpactLevel};

        let message: &str = &self.take_in(message.to_string());
        // 1. Send the message to the LLM synchronously with context budget allocation
        let hitl_intent = self.classify_intent_for_budget(message);
        let allocated_context = self.build_allocated_context(
            message,
            &self.knowledge_context.clone(),
            hitl_intent.as_ref(),
        );
        let effective_knowledge = if allocated_context.is_empty() {
            self.knowledge_context.clone()
        } else {
            allocated_context
        };
        let conversation = {
            let mut conv = self.conversation.clone();
            conv.push(crate::messages::ChatMessage::user(message));
            conv
        };
        let system_prompt = build_system_prompt(
            &self.system_prompt_base,
            &self.preferences,
            &effective_knowledge,
        );
        // Through the port (F5): honours an injected provider, else config-dispatch.
        self.hold_to_budget(&self.config.clone(), &conversation, &system_prompt)?;
        let config = self.config.clone();
        let response = self
            .provider_to_answer(&config, message, &effective_knowledge)
            .generate(&conversation, &system_prompt);
        let response = self
            .or_written_down(response)
            .map_err(|e| crate::error::AiError::Other(format!("LLM generation failed: {}", e)))?;
        self.settle_cost(&response);
        self.settle_own_calls();

        // 2. Ask, before anything is recorded
        let request = ApprovalRequest::new(
            format!("msg-{}", self.conversation.len()),
            "send_message",
            std::collections::HashMap::new(),
            "ai_assistant",
            format!("User message: {message}; LLM response: {response}"),
            ImpactLevel::Low,
        );
        let decision = gate
            .request_approval(&request)
            .map_err(|e| crate::error::AiError::Other(format!("HITL gate error: {e}")))?;
        let refused = match decision {
            ApprovalDecision::Approve => None,
            ApprovalDecision::Deny { reason } => Some(reason),
            // Modified arguments mean nothing here, and a gate that ran out of
            // time has not said yes.
            other => Some(format!("the gate answered {other:?}")),
        };
        if let Some(reason) = refused {
            return Err(crate::error::AiError::Other(format!(
                "Message denied by HITL gate {:?}: {reason}",
                gate.name()
            )));
        }

        // 3. Record in conversation
        self.conversation
            .push(crate::messages::ChatMessage::user(message));
        self.conversation
            .push(crate::messages::ChatMessage::assistant(&response));

        Ok(response)
    }

    // =========================================================================
    // MCP Client Integration (v9 item 3.3)
    // =========================================================================

    /// Connect to a remote MCP server by URL, and take its tools.
    ///
    /// The agents made from then on with `create_agent` have them, if their
    /// profile lets them use this server: `mcp_servers` of its policy names the
    /// URL, or has `"*"`. Your program can call them with
    /// [`call_mcp_tool`](Self::call_mcp_tool). An answer to a message does not
    /// call tools. Connecting again takes the list of tools again.
    ///
    /// # Arguments
    /// * `server_url` - The MCP server URL (e.g. `"http://localhost:3000/mcp"`)
    ///
    /// # Errors
    /// Returns `AiError` if the URL is empty, or if the server does not answer
    /// or does not say which tools it has.
    #[cfg(feature = "tools")]
    pub fn connect_mcp_server(&mut self, server_url: &str) -> Result<(), crate::error::AiError> {
        if server_url.is_empty() {
            return Err(crate::error::AiError::Other(
                "MCP server URL cannot be empty".to_string(),
            ));
        }
        if !server_url.starts_with("http://") && !server_url.starts_with("https://") {
            return Err(crate::error::AiError::Other(format!(
                "Invalid MCP server URL (must start with http:// or https://): {}",
                server_url
            )));
        }
        let (client, tools) = connected_mcp(server_url)
            .map_err(|e| crate::error::AiError::Other(format!("MCP connection failed: {e}")))?;
        self.mcp_servers.retain(|server| server.url != server_url);
        self.mcp_servers.push(ConnectedMcpServer {
            url: server_url.to_string(),
            client: std::sync::Arc::new(client),
            tools,
        });
        Ok(())
    }

    /// Call a tool of one of the servers connected with
    /// [`connect_mcp_server`](Self::connect_mcp_server). If two have a tool with
    /// this name, the one of the first that was connected.
    ///
    /// # Errors
    /// If no server has it, if the server does not answer, or if the tool says
    /// that it failed.
    #[cfg(feature = "tools")]
    pub fn call_mcp_tool(
        &self,
        name: &str,
        arguments: &std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<String, crate::error::AiError> {
        use crate::error::AiError;
        let server = self
            .mcp_servers
            .iter()
            .find(|server| server.tools.iter().any(|tool| tool.name == name))
            .ok_or_else(|| AiError::Other(format!("no connected MCP server has '{name}'")))?;
        server
            .client
            .call_tool(name, arguments)
            .map_err(|e| AiError::Other(e.to_string()))?
            .into_text()
            .map_err(|e| AiError::Other(format!("the MCP tool '{name}' failed: {e}")))
    }

    /// The names of the tools of an MCP server, whether it is connected or not.
    ///
    /// The list is empty too if the server does not answer, and then the log
    /// says why.
    ///
    /// # Arguments
    /// * `server_url` - The MCP server URL to query for tools
    #[cfg(feature = "tools")]
    pub fn list_mcp_tools(&self, server_url: &str) -> Vec<String> {
        if server_url.is_empty() {
            return Vec::new();
        }
        match connected_mcp(server_url) {
            Ok((_, tools)) => tools.into_iter().map(|t| t.name).collect(),
            Err(e) => {
                log::warn!("the MCP server {server_url} has not said its tools: {e}");
                Vec::new()
            }
        }
    }

    // =========================================================================
    // Distillation Integration (v9 item 3.4)
    // =========================================================================

    /// Collect the current conversation history as (input, output) pairs.
    ///
    /// Iterates over the conversation messages and pairs consecutive user and
    /// assistant messages into tuples. Messages without a corresponding pair
    /// are skipped.
    ///
    /// # Returns
    /// A vector of `(user_input, assistant_output)` pairs from the session.
    #[cfg(feature = "distillation")]
    pub fn collect_trajectory(&mut self) -> Vec<(String, String)> {
        let mut pairs = Vec::new();
        let mut i = 0;
        while i + 1 < self.conversation.len() {
            let user_msg = &self.conversation[i];
            let assistant_msg = &self.conversation[i + 1];
            if user_msg.role == "user" && assistant_msg.role == "assistant" {
                pairs.push((user_msg.content.clone(), assistant_msg.content.clone()));
                i += 2;
            } else {
                i += 1;
            }
        }
        pairs
    }

    /// Export the conversation trajectory as a JSON-formatted training dataset.
    ///
    /// Collects all (input, output) pairs from the session and serializes them
    /// as a JSON array of objects with `"input"` and `"output"` fields, suitable
    /// for fine-tuning or distillation pipelines.
    ///
    /// # Errors
    /// Returns `AiError` if JSON serialization fails.
    #[cfg(feature = "distillation")]
    pub fn export_training_data(&self) -> Result<String, crate::error::AiError> {
        let mut pairs = Vec::new();
        let mut i = 0;
        while i + 1 < self.conversation.len() {
            let user_msg = &self.conversation[i];
            let assistant_msg = &self.conversation[i + 1];
            if user_msg.role == "user" && assistant_msg.role == "assistant" {
                pairs.push(serde_json::json!({
                    "input": user_msg.content,
                    "output": assistant_msg.content,
                }));
                i += 2;
            } else {
                i += 1;
            }
        }

        serde_json::to_string_pretty(&pairs).map_err(|e| {
            crate::error::AiError::Other(format!("Failed to serialize training data: {}", e))
        })
    }
}
