use super::*;

/// A request that was sent and whose cost is not recorded yet.
#[derive(Debug)]
pub(crate) struct PendingCost {
    /// Provider and model of each one that may answer, the primary first.
    candidates: Vec<(String, String)>,
    input_tokens: usize,
    /// The size of each image, `None` when nobody knows it.
    images: Vec<Option<(u32, u32)>>,
}

#[cfg(feature = "vision")]
fn sizes_of_images(conversation: &[ChatMessage]) -> Vec<Option<(u32, u32)>> {
    let images = conversation.iter().flat_map(|m| &m.images);
    images.map(|image| image.dimensions()).collect()
}

#[cfg(not(feature = "vision"))]
fn sizes_of_images(_: &[ChatMessage]) -> Vec<Option<(u32, u32)>> {
    Vec::new()
}

impl AiAssistant {
    // === LLM provider injection (hexagonal port, phase 2) ===

    /// Inject an [`crate::llm_provider::LlmProvider`] adapter so text generation
    /// routes through it instead of the default enum-dispatch path — e.g. a mock
    /// for server-less tests, or a custom/remote provider. It is driven by the
    /// same `send_message` / `poll_response` flow. [`Self::clear_llm_provider`]
    /// restores the default behaviour.
    pub fn set_llm_provider(
        &mut self,
        provider: std::sync::Arc<dyn crate::llm_provider::LlmProvider>,
    ) {
        self.llm_provider = Some(provider);
    }

    /// Whether a custom [`crate::llm_provider::LlmProvider`] is currently injected.
    pub fn has_custom_llm_provider(&self) -> bool {
        self.llm_provider.is_some()
    }

    /// Remove any injected provider, restoring the default generation path.
    pub fn clear_llm_provider(&mut self) {
        self.llm_provider = None;
    }

    /// The provider to generate through: the injected custom one if present,
    /// otherwise the default config-dispatch chain (see [`build_default_provider`]).
    ///
    /// This is the single seam the strangler-fig routes every generation entry
    /// point through, so the `Option<Arc<dyn LlmProvider>>` check lives in exactly
    /// one place.
    ///
    /// [`build_default_provider`]: Self::build_default_provider
    #[cfg(any(feature = "constrained-decoding", feature = "hitl"))]
    pub(crate) fn resolve_provider(&self) -> std::sync::Arc<dyn crate::llm_provider::LlmProvider> {
        self.resolve_provider_for(&self.config)
    }

    /// A whole answer, apart from what the model wrote while it thought.
    fn without_thinking(&self, text: &str) -> crate::adaptive_thinking::ThinkingParseResult {
        let strip = self.adaptive_thinking.strip_thinking_from_response;
        let mut parser = ThinkingTagParser::new(strip);
        parser.process_chunk(text);
        parser.finalize();
        parser.result()
    }

    /// Like [`resolve_provider`](Self::resolve_provider) but builds the default
    /// chain from an explicit `base` config. Used where adaptive
    /// thinking has adjusted the config, which is then not `self.config`.
    pub(crate) fn resolve_provider_for(
        &self,
        base: &crate::config::AiConfig,
    ) -> std::sync::Arc<dyn crate::llm_provider::LlmProvider> {
        self.who_answers().provider(base)
    }

    /// Without the checks of the feature `eval`.
    #[cfg(not(feature = "eval"))]
    pub(super) fn provider_to_answer(
        &self,
        config: &AiConfig,
        _question: &str,
        _knowledge: &str,
    ) -> std::sync::Arc<dyn crate::llm_provider::LlmProvider> {
        self.resolve_provider_for(config)
    }

    /// The answer. If there is none, it is written down.
    pub(super) fn or_written_down(&mut self, answer: anyhow::Result<String>) -> AiResult<String> {
        #[cfg(feature = "security")]
        if let Err(why) = &answer {
            self.not_answered(&format!("{why:#}"));
        }
        Ok(answer?)
    }

    fn who_answers(&self) -> crate::engine_provider::WhoAnswers {
        crate::engine_provider::WhoAnswers {
            engines: self.engines.clone(),
            want: self.engine_want.clone(),
            waits: self.waits_for_engine.clone(),
            injected: self.llm_provider.clone(),
            fallback: self.fallback.active_providers().to_vec(),
            winner: self.fallback.sink(),
        }
    }

    /// The model of this assistant for an agent: its engines with their places, or its
    /// provider, and its fallback chain. How the agent samples goes before what the
    /// configuration says. What it spends is counted by the agent, in its
    /// `CostConfig`, and not by this assistant.
    #[cfg(feature = "autonomous")]
    pub fn agent_generator(&self) -> crate::autonomous_loop::AgentGenerator {
        (self.agent_generators())(None)
    }

    /// The same for an [`AgentPool`](crate::AgentPool), where each agent may have a
    /// model of its own.
    #[cfg(feature = "autonomous")]
    pub fn agent_generators(&self) -> crate::agent_wiring::ResponseGeneratorFactory {
        let mut who = self.who_answers();
        // What is shown of the assistant is not what its agents do
        who.waits = Default::default();
        who.winner = Default::default();
        who.generators(self.config.clone())
    }

    /// Answer with several engines: one is taken before each answer, and when they
    /// are all busy it waits in their queue. Without them, which is how it starts,
    /// everything goes to the provider of the configuration, with no limit.
    ///
    /// Describing an image, embeddings and what the library asks for its own work
    /// do not go through them yet.
    pub fn set_engines(&mut self, engines: crate::Engines) {
        self.engines = Some(engines);
    }

    pub fn engines(&self) -> Option<&crate::Engines> {
        self.engines.as_ref()
    }

    pub fn clear_engines(&mut self) {
        self.engines = None;
    }

    /// The kind of task, the priority or the user to ask the engines with. The model
    /// is the one of the configuration.
    pub fn set_engine_want(&mut self, want: crate::Want) {
        self.engine_want = want;
    }

    /// Ask only the engines that ask `provider`. If there are none, its name is in the
    /// error.
    #[cfg(feature = "server-axum")]
    pub(crate) fn only_engines_of(&mut self, provider: &crate::config::AiProvider) {
        let of_it = self.engines.as_ref().map(|engines| engines.of(provider));
        self.engine_want.only = match of_it {
            Some(none) if none.is_empty() => vec![provider.display_name().to_string()],
            some => some.unwrap_or_default(),
        };
    }

    fn want_for(&self, base: &crate::config::AiConfig) -> crate::Want {
        self.who_answers().want_for(base)
    }

    // === Budget ===

    /// Hold a request to the budget and to what is asked of each message before
    /// sending it. An error means it must not be sent. Any provider of the fallback chain may be the one that
    /// answers, so all of them have to fit.
    pub(super) fn hold_to_budget(
        &mut self,
        config: &AiConfig,
        conversation: &[ChatMessage],
        system_prompt: &str,
    ) -> AiResult<()> {
        self.within_budget(config, conversation, system_prompt)?;
        #[cfg(feature = "security")]
        {
            let message = conversation.last().map_or("", |m| m.content.as_str());
            if let Err(why) = self.let_through(message) {
                self.pending_cost = None;
                return Err(why);
            }
        }
        Ok(())
    }

    /// As it is, without somebody who looks at what comes in.
    #[cfg(not(feature = "security"))]
    pub(super) fn take_in(&mut self, message: String) -> String {
        message
    }

    fn within_budget(
        &mut self,
        config: &AiConfig,
        conversation: &[ChatMessage],
        system_prompt: &str,
    ) -> AiResult<()> {
        self.pending_cost = None;
        let Some(dashboard) = &self.cost_dashboard else {
            return Ok(());
        };
        let input_tokens = estimate_tokens(system_prompt)
            + conversation
                .iter()
                .map(|m| estimate_tokens(&m.content))
                .sum::<usize>();
        let mut candidates = vec![(
            config.provider.display_name().to_string(),
            config.selected_model.clone(),
        )];
        if let Some(engines) = &self.engines {
            let could = engines.who_could(config, &self.want_for(config));
            let model = &config.selected_model;
            let could = could
                .iter()
                .map(|p| (p.display_name().into(), model.clone()));
            let could: Vec<_> = could.collect();
            if !could.is_empty() {
                candidates = could;
            }
        }
        if self.llm_provider.is_none() {
            candidates.extend(
                self.fallback
                    .active_providers()
                    .iter()
                    .map(|(p, model)| (p.display_name().to_string(), model.clone())),
            );
        }
        let images = sizes_of_images(conversation);
        let mut warning = None;
        for (provider, model) in &candidates {
            use crate::cost_integration::CostDecision;
            match dashboard.check_request_with_images(
                provider,
                model,
                input_tokens,
                input_tokens,
                &images,
            ) {
                CostDecision::Block(reason) => {
                    return Err(crate::error::ResourceLimitError::BudgetRefused { reason }.into())
                }
                CostDecision::Warn(message) => warning = Some(message),
                CostDecision::Allow => {}
            }
        }
        if let Some(message) = warning {
            self.event_bus
                .emit(crate::events::AiEvent::BudgetWarning { message });
        }
        self.pending_cost = Some(PendingCost {
            candidates,
            input_tokens,
            images,
        });
        Ok(())
    }

    /// Record what the request held by [`hold_to_budget`](Self::hold_to_budget)
    /// cost, at the price of the provider that answered.
    pub(super) fn settle_cost(&mut self, answer: &str) {
        #[cfg(feature = "security")]
        self.answered(answer);
        let (Some(pending), Some(dashboard)) =
            (self.pending_cost.take(), self.cost_dashboard.as_mut())
        else {
            return;
        };
        let winner = self.fallback.last_winner();
        let answered = pending
            .candidates
            .iter()
            .find(|(provider, _)| Some(provider) == winner.as_ref())
            .or(pending.candidates.first());
        if let Some((provider, model)) = answered {
            dashboard.record_with_images(
                provider,
                model,
                pending.input_tokens,
                estimate_tokens(answer),
                &pending.images,
                crate::cost_integration::RequestType::Chat,
            );
        }
    }

    /// Record what the library has asked a model for its own work.
    pub(super) fn settle_own_calls(&mut self) {
        match self.cost_dashboard.as_mut() {
            Some(dashboard) => dashboard.record_own_calls(&self.own_calls),
            None => self.own_calls.forget(),
        }
    }

    // === Message Handling ===

    /// Send a message and start generating a response
    ///
    /// # Arguments
    /// * `user_message` - The user's message
    /// * `knowledge_context` - Optional knowledge/context to include in system prompt
    pub fn send_message(&mut self, user_message: String, knowledge_context: &str) {
        crate::diag_debug!(
            "[assistant] send_message: mode={:?}, conversation_len={}, knowledge_context_len={} chars",
            self.context_mode, self.conversation.len(), knowledge_context.len()
        );
        let user_message = self.take_in(user_message);
        self.conversation.push(ChatMessage::user(&user_message));
        self.turn_counter += 1;
        let conversation = match self.context_mode {
            ContextMode::Conversation => {
                self.maybe_compact_conversation();
                self.conversation.clone()
            }
            ContextMode::FreshContext => {
                vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()]
            }
        };
        self.is_generating = true;
        self.current_response.clear();

        let (tx, rx) = mpsc::channel();
        self.rx_response = Some(rx);

        // FreshContext sends only the latest turn to the model. To still let it
        // recall facts stated earlier, retrieve the turns of the full
        // conversation relevant to this question and inject them as context —
        // this is the whole point of FreshContext: keep the entire conversation
        // available and pull in only what the current turn needs.
        let fresh_history = if matches!(self.context_mode, ContextMode::FreshContext)
            && self.conversation.len() > 1
        {
            let prior = &self.conversation[..self.conversation.len() - 1];
            // Always keep the most recent turns verbatim (recency — so a
            // mid-conversation correction/update is never dropped by relevance
            // ranking), PLUS retrieve older turns relevant to the current
            // question. Emitted oldest-first so the model reads any updates in
            // chronological order and uses the latest value.
            const RECENT_TURNS: usize = 6;
            let split = prior.len().saturating_sub(RECENT_TURNS);
            let fmt = |m: &ChatMessage| format!("{}: {}", m.role, m.content);
            let recent: String = prior[split..]
                .iter()
                .map(fmt)
                .collect::<Vec<_>>()
                .join("\n");
            let older_text: String = prior[..split]
                .iter()
                .map(fmt)
                .collect::<Vec<_>>()
                .join("\n");
            let older = if older_text.is_empty() {
                String::new()
            } else {
                crate::knowledge_retrieval::select_relevant_auto(
                    &older_text,
                    &user_message,
                    3000,
                    &self.config.ollama_url,
                    self.config.embedding_model.as_deref(),
                )
            };
            [older, recent]
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            String::new()
        };
        let merged_knowledge: String;
        let knowledge_context: &str = if fresh_history.is_empty() {
            knowledge_context
        } else if knowledge_context.is_empty() {
            merged_knowledge = format!("Relevant earlier conversation:\n{fresh_history}");
            &merged_knowledge
        } else {
            merged_knowledge =
                format!("Relevant earlier conversation:\n{fresh_history}\n\n{knowledge_context}");
            &merged_knowledge
        };

        // Build context using the adaptive budget allocator
        let intent = self.classify_intent_for_budget(&user_message);
        let allocated_context =
            self.build_allocated_context(&user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };

        let system_prompt =
            build_system_prompt(&self.system_prompt_base, &self.preferences, knowledge_ref);
        let (system_prompt, config) = self.apply_adaptive_thinking(&user_message, system_prompt);

        if let Err(e) = self.hold_to_budget(&config, &conversation, &system_prompt) {
            let _ = tx.send(AiResponse::Error(e.to_string()));
            return;
        }

        // Hexagonal port (F5): the resolved provider is either the injected custom
        // one or the default config-dispatch fallback chain (which records the
        // winning provider through `ProviderFallback::record_winner`).
        let provider = self.provider_to_answer(&config, &user_message, knowledge_ref);

        thread::spawn(move || {
            if let Err(e) = provider.generate_streaming(&conversation, &system_prompt, &tx) {
                let _ = tx.send(crate::messages::AiResponse::Error(e.to_string()));
            }
        });
    }

    /// Send a message without knowledge context
    pub fn send_message_simple(&mut self, user_message: String) {
        self.send_message(user_message, "");
    }

    /// Send a message using the internal knowledge context
    ///
    /// This method automatically uses the knowledge context that was set via
    /// `set_knowledge_context()` or `append_knowledge_context()`.
    ///
    /// # Example
    /// ```no_run
    /// use ai_assistant::AiAssistant;
    ///
    /// let mut assistant = AiAssistant::new();
    /// assistant.set_knowledge_context("# Guide\nImportant info...");
    /// assistant.send_message_auto("What does the guide say?".to_string());
    /// ```
    pub fn send_message_auto(&mut self, user_message: String) {
        let context = self.knowledge_context.clone();
        self.send_message(user_message, &context);
    }

    /// Send a message with automatic RAG context lookup.
    ///
    /// Calls `build_rag_context()` internally before sending, so the caller
    /// doesn't need to manage RAG context manually. If RAG is not configured,
    /// behaves like `send_message_simple()`.
    #[cfg(feature = "rag")]
    pub fn send_message_with_rag(&mut self, user_message: String) {
        let (knowledge_ctx, _conversation_ctx) = self.build_rag_context(&user_message);
        self.send_message(user_message, &knowledge_ctx);
    }

    /// Synchronous response generation with automatic RAG context.
    ///
    /// Like `generate_sync()` but automatically builds RAG context from the query.
    #[cfg(feature = "rag")]
    pub fn generate_sync_with_rag(&mut self, user_message: String) -> AiResult<String> {
        let (knowledge_ctx, _conversation_ctx) = self.build_rag_context(&user_message);
        self.generate_sync(user_message, &knowledge_ctx)
    }

    /// Send a message with image attachments. Streaming-style entry point —
    /// emits a single `AiResponse::Complete` (vision dispatch is currently
    /// non-streaming). Fallback chain skips providers that do not support
    /// vision at the transport level.
    #[cfg(feature = "vision")]
    pub fn send_message_with_images(
        &mut self,
        user_message: String,
        images: Vec<crate::vision::ImageInput>,
        knowledge_context: &str,
    ) {
        let user_message = self.take_in(user_message);
        self.conversation
            .push(ChatMessage::user(&user_message).with_images(images));
        self.turn_counter += 1;
        let conversation = match self.context_mode {
            ContextMode::Conversation => {
                self.maybe_compact_conversation();
                self.conversation.clone()
            }
            ContextMode::FreshContext => {
                vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()]
            }
        };
        self.is_generating = true;
        self.current_response.clear();

        let (tx, rx) = mpsc::channel();
        self.rx_response = Some(rx);

        let intent = self.classify_intent_for_budget(&user_message);
        let allocated_context =
            self.build_allocated_context(&user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };

        let config = self.config.clone();
        let system_prompt =
            build_system_prompt(&self.system_prompt_base, &self.preferences, knowledge_ref);

        if let Err(e) = self.hold_to_budget(&config, &conversation, &system_prompt) {
            let _ = tx.send(AiResponse::Error(e.to_string()));
            return;
        }

        // A clone, not a borrow: the provider list is a snapshot for this
        // generation, exactly as it was when the thread received a `Vec`, while
        // the `Arc` inside keeps the winner indicator shared with the facade.
        let fallback = self.fallback.clone();
        #[cfg(feature = "eval")]
        let checks = self.checks(&config, knowledge_ref);

        thread::spawn(move || {
            let generate = |tx: &Sender<AiResponse>| {
                try_generate_vision_with_fallback(
                    &config,
                    &conversation,
                    &system_prompt,
                    tx,
                    &fallback,
                );
                Ok(())
            };
            #[cfg(feature = "eval")]
            let ended = match checks {
                Some(checks) => checks.streamed(&tx, generate),
                None => generate(&tx),
            };
            #[cfg(not(feature = "eval"))]
            let ended: anyhow::Result<()> = generate(&tx);
            if let Err(e) = ended {
                let _ = tx.send(AiResponse::Error(e.to_string()));
            }
        });
    }

    /// Send a message with images and no extra knowledge context.
    #[cfg(feature = "vision")]
    pub fn send_message_simple_with_images(
        &mut self,
        user_message: String,
        images: Vec<crate::vision::ImageInput>,
    ) {
        self.send_message_with_images(user_message, images, "");
    }

    /// Send a message with images using the internal knowledge context.
    #[cfg(feature = "vision")]
    pub fn send_message_auto_with_images(
        &mut self,
        user_message: String,
        images: Vec<crate::vision::ImageInput>,
    ) {
        let context = self.knowledge_context.clone();
        self.send_message_with_images(user_message, images, &context);
    }

    /// Synchronous vision response. Validates primary provider supports
    /// vision, falls back to first vision-capable fallback provider on
    /// failure, returns assembled response.
    #[cfg(feature = "vision")]
    pub fn generate_sync_with_images(
        &mut self,
        user_message: String,
        images: Vec<crate::vision::ImageInput>,
        knowledge_context: &str,
    ) -> AiResult<String> {
        let user_message = self.take_in(user_message);
        self.conversation
            .push(ChatMessage::user(&user_message).with_images(images));

        let intent = self.classify_intent_for_budget(&user_message);
        let allocated_context =
            self.build_allocated_context(&user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };
        let system_prompt =
            build_system_prompt(&self.system_prompt_base, &self.preferences, knowledge_ref);

        let fresh_conv: Vec<ChatMessage>;
        let conversation: &[ChatMessage] = match self.context_mode {
            ContextMode::Conversation => &self.conversation,
            ContextMode::FreshContext => {
                fresh_conv = vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()];
                &fresh_conv
            }
        };

        let vision_messages = crate::vision::agent_bridge::chat_messages_to_vision(conversation);
        let conversation = conversation.to_vec();
        self.hold_to_budget(&self.config.clone(), &conversation, &system_prompt)?;

        let primary_attempt = if crate::vision::agent_bridge::vision_supported_for(&self.config) {
            crate::vision::generate_vision_response(&self.config, &vision_messages, &system_prompt)
        } else {
            Err(anyhow::anyhow!(
                "Provider {} does not support vision",
                self.config.provider.display_name()
            ))
        };

        let response = match primary_attempt {
            Ok(r) => {
                self.fallback
                    .record_winner(self.config.provider.display_name());
                r
            }
            Err(primary_err) => {
                if !self.fallback.is_active() {
                    return self.or_written_down(Err(primary_err));
                }
                let mut last_err = primary_err;
                let mut found = None;
                for (provider, model) in self.fallback.active_providers() {
                    let mut fb_config = self.config.clone();
                    fb_config.provider = provider.clone();
                    fb_config.selected_model = model.clone();
                    if !crate::vision::agent_bridge::vision_supported_for(&fb_config) {
                        continue;
                    }
                    match crate::vision::generate_vision_response(
                        &fb_config,
                        &vision_messages,
                        &system_prompt,
                    ) {
                        Ok(r) => {
                            self.fallback.record_winner(provider.display_name());
                            found = Some(r);
                            break;
                        }
                        Err(e) => last_err = e,
                    }
                }
                self.or_written_down(found.ok_or(last_err))?
            }
        };
        self.settle_cost(&response);
        #[cfg(feature = "eval")]
        let response = match self.checks(&self.config, knowledge_ref) {
            Some(checks) => checks.check(&response)?,
            None => response,
        };

        self.conversation.push(ChatMessage::assistant(&response));
        self.extract_preferences_from_response(&response);
        Ok(response)
    }

    /// Send a message with images and automatic RAG context lookup.
    #[cfg(all(feature = "vision", feature = "rag"))]
    pub fn send_message_with_images_rag(
        &mut self,
        user_message: String,
        images: Vec<crate::vision::ImageInput>,
    ) {
        let (knowledge_ctx, _conversation_ctx) = self.build_rag_context(&user_message);
        self.send_message_with_images(user_message, images, &knowledge_ctx);
    }

    /// Send a message using internal knowledge context with additional session notes
    ///
    /// Combines the internal knowledge context with session-specific notes.
    pub fn send_message_auto_with_notes(
        &mut self,
        user_message: String,
        session_notes: &str,
        knowledge_notes: &str,
    ) {
        let context = self.knowledge_context.clone();
        // Debug: Log context size to verify knowledge is being used
        log::debug!(
            "[AI] send_message_auto_with_notes: knowledge_context size = {} bytes",
            context.len()
        );
        if context.is_empty() {
            log::warn!("[AI] knowledge_context is EMPTY");
        } else {
            // Show first 300 chars of context
            let preview: String = context.chars().take(300).collect();
            log::debug!("[AI] Context preview: {}...", preview);

            // Count how many knowledge sections
            let section_count = context.matches("# ").count();
            log::debug!("[AI] Knowledge sections: {}", section_count);
        }
        self.send_message_with_notes(user_message, &context, session_notes, knowledge_notes);
    }

    /// Send a message with full context including user notes
    ///
    /// # Arguments
    /// * `user_message` - The user's message
    /// * `knowledge_context` - Optional knowledge/context to include
    /// * `session_notes` - Session-specific notes
    /// * `knowledge_notes` - Notes about knowledge documents being used
    pub fn send_message_with_notes(
        &mut self,
        user_message: String,
        knowledge_context: &str,
        session_notes: &str,
        knowledge_notes: &str,
    ) {
        crate::diag_debug!(
            "[assistant] send_message_with_notes: mode={:?}, conversation_len={}, knowledge={} chars, session_notes={} chars",
            self.context_mode, self.conversation.len(), knowledge_context.len(), session_notes.len()
        );
        let user_message = self.take_in(user_message);
        self.conversation.push(ChatMessage::user(&user_message));
        let conversation = match self.context_mode {
            ContextMode::Conversation => {
                self.maybe_compact_conversation();
                self.conversation.clone()
            }
            ContextMode::FreshContext => {
                vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()]
            }
        };
        self.is_generating = true;
        self.current_response.clear();

        let (tx, rx) = mpsc::channel();
        self.rx_response = Some(rx);

        // Build context using the adaptive budget allocator
        let intent = self.classify_intent_for_budget(&user_message);
        let allocated_context =
            self.build_allocated_context(&user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };

        let system_prompt = build_system_prompt_with_notes(
            &self.system_prompt_base,
            &self.preferences,
            knowledge_ref,
            session_notes,
            knowledge_notes,
        );

        let (system_prompt, config) = self.apply_adaptive_thinking(&user_message, system_prompt);

        if let Err(e) = self.hold_to_budget(&config, &conversation, &system_prompt) {
            let _ = tx.send(AiResponse::Error(e.to_string()));
            return;
        }

        // Hexagonal port (F5): resolve through the port using the adaptive-thinking
        // config as the base (an injected provider still wins when present).
        let provider = self.provider_to_answer(&config, &user_message, knowledge_ref);

        thread::spawn(move || {
            if let Err(e) = provider.generate_streaming(&conversation, &system_prompt, &tx) {
                let _ = tx.send(crate::messages::AiResponse::Error(e.to_string()));
            }
        });
    }

    /// Generate a response synchronously (blocking).
    ///
    /// Supports provider fallback: if the primary provider fails and fallback
    /// is enabled, tries each fallback provider in order.
    pub fn generate_sync(
        &mut self,
        user_message: String,
        knowledge_context: &str,
    ) -> AiResult<String> {
        crate::diag_debug!(
            "[assistant] generate_sync: mode={:?}, conversation_len={}, knowledge={} chars",
            self.context_mode,
            self.conversation.len(),
            knowledge_context.len()
        );
        let user_message = self.take_in(user_message);
        self.conversation.push(ChatMessage::user(&user_message));

        // Build context using the adaptive budget allocator
        let intent = self.classify_intent_for_budget(&user_message);
        let allocated_context =
            self.build_allocated_context(&user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };

        let system_prompt =
            build_system_prompt(&self.system_prompt_base, &self.preferences, knowledge_ref);
        let (system_prompt, config) = self.apply_adaptive_thinking(&user_message, system_prompt);

        // In FreshContext mode, only send the current message
        let fresh_conv: Vec<ChatMessage>;
        let conversation: &[ChatMessage] = match self.context_mode {
            ContextMode::Conversation => &self.conversation,
            ContextMode::FreshContext => {
                fresh_conv = vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()];
                &fresh_conv
            }
        };

        let conversation = conversation.to_vec();
        self.hold_to_budget(&config, &conversation, &system_prompt)?;

        // Route generation through the resolved provider (F5): an injected custom
        // provider if present, otherwise the config-dispatch fallback chain, which
        // records the winning provider's display name through `ProviderFallback`.
        let provider = self.provider_to_answer(&config, &user_message, knowledge_ref);
        let response = provider.generate(&conversation, &system_prompt);
        let response = self.or_written_down(response)?;
        self.settle_cost(&response);
        self.settle_own_calls();
        let response = match self.thinking_parser.take() {
            Some(_) => {
                let parsed = self.without_thinking(&response);
                let visible = parsed.visible_response.clone();
                self.last_thinking_result = Some(parsed);
                visible
            }
            None => response,
        };

        self.conversation.push(ChatMessage::assistant(&response));
        self.extract_preferences_from_response(&response);

        Ok(response)
    }

    // === Cancellable Streaming ===

    /// Send a message with cancellation support
    ///
    /// Returns a CancellationToken that can be used to cancel the generation
    pub fn send_message_cancellable(
        &mut self,
        user_message: String,
        knowledge_context: &str,
    ) -> CancellationToken {
        let user_message = self.take_in(user_message);
        let message = ChatMessage::user(&user_message);
        self.start_cancellable(message, &user_message, knowledge_context)
    }

    /// Send a message with images, streamed and cancellable (V521).
    ///
    /// Until V521 a picture could only take [`send_message_with_images`],
    /// which waits for the whole answer and cannot be stopped: the request
    /// builder of the streaming paths dropped the images. They carry them
    /// now, for the providers whose streaming request is built here: Ollama
    /// and the OpenAI-compatible family that runs locally or is OpenAI
    /// itself.
    ///
    /// `None` means it took the non-streaming vision path instead, and there
    /// is nothing to cancel: a provider outside that set, an injected
    /// provider (which may not read images), or a fallback outside the set
    /// (which would lose the picture in silence if it answered).
    ///
    /// [`send_message_with_images`]: Self::send_message_with_images
    #[cfg(feature = "vision")]
    pub fn send_message_with_images_cancellable(
        &mut self,
        user_message: String,
        images: Vec<crate::vision::ImageInput>,
        knowledge_context: &str,
    ) -> Option<CancellationToken> {
        if !self.images_stream_here() {
            self.send_message_with_images(user_message, images, knowledge_context);
            return None;
        }
        self.turn_counter += 1;
        let user_message = self.take_in(user_message);
        let message = ChatMessage::user(&user_message).with_images(images);
        Some(self.start_cancellable(message, &user_message, knowledge_context))
    }

    /// Whether every provider that could answer builds its streaming request
    /// in `providers::build_messages_array`, which carries images (V521).
    #[cfg(feature = "vision")]
    fn images_stream_here(&self) -> bool {
        use crate::config::AiProvider;
        fn streams_images(p: &AiProvider) -> bool {
            matches!(
                p,
                AiProvider::Ollama
                    | AiProvider::LlamaCpp
                    | AiProvider::LMStudio
                    | AiProvider::LocalAI
                    | AiProvider::VLLM
                    | AiProvider::TextGenWebUI
                    | AiProvider::OpenAICompatible { .. }
                    | AiProvider::OpenAI
            )
        }
        self.llm_provider.is_none()
            && streams_images(&self.config.provider)
            && self
                .fallback
                .active_providers()
                .iter()
                .all(|(p, _)| streams_images(p))
    }

    fn start_cancellable(
        &mut self,
        message: ChatMessage,
        user_message: &str,
        knowledge_context: &str,
    ) -> CancellationToken {
        crate::diag_debug!(
            "[assistant] send_message_cancellable: mode={:?}, conversation_len={}, knowledge={} chars",
            self.context_mode, self.conversation.len(), knowledge_context.len()
        );
        self.conversation.push(message);
        let conversation = match self.context_mode {
            ContextMode::Conversation => {
                self.maybe_compact_conversation();
                self.conversation.clone()
            }
            ContextMode::FreshContext => {
                vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()]
            }
        };
        self.is_generating = true;
        self.current_response.clear();

        let (tx, rx) = mpsc::channel();
        self.rx_response = Some(rx);

        let cancel_token = CancellationToken::new();
        self.cancel_token = Some(cancel_token.clone());

        // Build context using the adaptive budget allocator
        let intent = self.classify_intent_for_budget(user_message);
        let allocated_context =
            self.build_allocated_context(user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };

        let system_prompt =
            build_system_prompt(&self.system_prompt_base, &self.preferences, knowledge_ref);
        let (system_prompt, config) = self.apply_adaptive_thinking(user_message, system_prompt);

        if let Err(e) = self.hold_to_budget(&config, &conversation, &system_prompt) {
            let _ = tx.send(AiResponse::Error(e.to_string()));
            return cancel_token;
        }

        let token = cancel_token.clone();
        // Hexagonal port (F5): the resolved provider (injected or the default
        // config-dispatch fallback chain) drives cancellable streaming.
        let provider = self.provider_to_answer(&config, user_message, knowledge_ref);

        thread::spawn(move || {
            if let Err(e) =
                provider.generate_streaming_cancellable(&conversation, &system_prompt, &tx, &token)
            {
                let _ = tx.send(crate::messages::AiResponse::Error(e.to_string()));
            }
        });

        cancel_token
    }

    /// Send a message with cancellation support (no knowledge context)
    pub fn send_message_cancellable_simple(&mut self, user_message: String) -> CancellationToken {
        self.send_message_cancellable(user_message, "")
    }

    /// Send a message with cancellation support using internal knowledge context
    ///
    /// Uses the knowledge context set via `set_knowledge_context()`.
    pub fn send_message_cancellable_auto(&mut self, user_message: String) -> CancellationToken {
        let context = self.knowledge_context.clone();
        self.send_message_cancellable(user_message, &context)
    }

    /// Send a message with cancellation support using internal context and notes
    pub fn send_message_cancellable_auto_with_notes(
        &mut self,
        user_message: String,
        session_notes: &str,
        knowledge_notes: &str,
    ) -> CancellationToken {
        let context = self.knowledge_context.clone();
        self.send_message_cancellable_with_notes(
            user_message,
            &context,
            session_notes,
            knowledge_notes,
        )
    }

    /// Send a message with full context and cancellation support
    pub fn send_message_cancellable_with_notes(
        &mut self,
        user_message: String,
        knowledge_context: &str,
        session_notes: &str,
        knowledge_notes: &str,
    ) -> CancellationToken {
        crate::diag_debug!(
            "[assistant] send_message_cancellable_with_notes: mode={:?}, conversation_len={}, knowledge={} chars",
            self.context_mode, self.conversation.len(), knowledge_context.len()
        );
        // Emit message sent event
        self.event_bus.emit(crate::events::AiEvent::MessageSent {
            content_length: user_message.len(),
            has_knowledge: !knowledge_context.is_empty(),
        });

        let user_message = self.take_in(user_message);
        let msg = ChatMessage::user(&user_message);
        self.conversation.push(msg.clone());

        // Auto-store user message in RAG if enabled
        #[cfg(feature = "rag")]
        if self.knowledge.config.auto_store_messages {
            if let Err(e) = self.store_message_in_rag(&msg, true) {
                log::warn!("[AI RAG] The message was not stored: {}", e);
            }
        }

        let conversation = match self.context_mode {
            ContextMode::Conversation => {
                self.maybe_compact_conversation();
                self.conversation.clone()
            }
            ContextMode::FreshContext => {
                vec![self
                    .conversation
                    .last()
                    .expect("message was just pushed")
                    .clone()]
            }
        };

        self.is_generating = true;
        self.current_response.clear();

        let (tx, rx) = mpsc::channel();
        self.rx_response = Some(rx);

        let cancel_token = CancellationToken::new();
        self.cancel_token = Some(cancel_token.clone());

        // Build context using the adaptive budget allocator
        let intent = self.classify_intent_for_budget(&user_message);
        let allocated_context =
            self.build_allocated_context(&user_message, knowledge_context, intent.as_ref());
        let effective_knowledge: String;
        let knowledge_ref = if allocated_context.is_empty() {
            knowledge_context
        } else {
            effective_knowledge = allocated_context;
            &effective_knowledge
        };

        let system_prompt = build_system_prompt_with_notes(
            &self.system_prompt_base,
            &self.preferences,
            knowledge_ref,
            session_notes,
            knowledge_notes,
        );

        let (system_prompt, config) = self.apply_adaptive_thinking(&user_message, system_prompt);

        if let Err(e) = self.hold_to_budget(&config, &conversation, &system_prompt) {
            let _ = tx.send(AiResponse::Error(e.to_string()));
            return cancel_token;
        }

        // Emit provider attempt event
        self.event_bus
            .emit(crate::events::AiEvent::ProviderAttempt {
                provider: config.provider.display_name().to_string(),
                model: config.selected_model.clone(),
            });
        let token = cancel_token.clone();
        // Hexagonal port (F5): resolve through the port using the adaptive config
        // (an injected provider still wins) for cancellable streaming.
        let provider = self.provider_to_answer(&config, &user_message, knowledge_ref);

        thread::spawn(move || {
            if let Err(e) =
                provider.generate_streaming_cancellable(&conversation, &system_prompt, &tx, &token)
            {
                let _ = tx.send(crate::messages::AiResponse::Error(e.to_string()));
            }
        });

        cancel_token
    }

    /// Cancel the current generation if in progress
    ///
    /// Returns true if there was an active generation to cancel
    pub fn cancel_generation(&mut self) -> bool {
        if let Some(ref token) = self.cancel_token {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Check if generation can be cancelled
    pub fn can_cancel(&self) -> bool {
        self.is_generating && self.cancel_token.is_some()
    }

    /// Get the current cancellation token if generating
    pub fn get_cancel_token(&self) -> Option<CancellationToken> {
        self.cancel_token.clone()
    }

    /// Poll for response chunks/completion.
    ///
    /// When adaptive thinking is enabled with `transparent_thinking_parse`, thinking
    /// tags (`<think>...</think>`) are automatically stripped from chunks. The extracted
    /// thinking content is available via `last_thinking_result` after the response completes.
    pub fn poll_response(&mut self) -> Option<AiResponse> {
        if let Some(ref rx) = self.rx_response {
            match rx.try_recv() {
                Ok(response) => {
                    match response {
                        AiResponse::Complete(text) => {
                            // Finalize thinking parser if active
                            if self.thinking_parser.is_some() {
                                // From the start: `text` is the whole answer, and the
                                // parser of the chunks has already read most of it.
                                let parse_result = self.without_thinking(&text);
                                self.current_response = parse_result.visible_response.clone();
                                self.last_thinking_result = Some(parse_result);
                            } else {
                                self.current_response = text;
                            }

                            let msg = ChatMessage::assistant(&self.current_response);
                            crate::diag_debug!(
                                "[assistant] poll_response: complete, response={} chars, conversation now {} messages",
                                self.current_response.len(), self.conversation.len() + 1
                            );
                            crate::safe_diag_trace!(
                                "[assistant] poll_response: response_preview={:.500}",
                                self.current_response
                            );
                            self.conversation.push(msg.clone());
                            self.is_generating = false;
                            self.rx_response = None;
                            self.cancel_token = None;
                            self.thinking_parser = None;
                            self.extract_preferences_from_response(&self.current_response.clone());

                            // Auto-store assistant message in RAG if enabled
                            #[cfg(feature = "rag")]
                            if self.knowledge.config.auto_store_messages {
                                if let Err(e) = self.store_message_in_rag(&msg, true) {
                                    log::warn!("[AI RAG] The message was not stored: {}", e);
                                }
                            }

                            // Process messages into memory if enabled
                            if let (Some(dashboard), Some((provider, model))) =
                                (&self.cost_dashboard, &self.fact_extractor)
                            {
                                let asked = self.conversation.iter().rev().nth(1);
                                let tokens = asked.map_or(0, |m| estimate_tokens(&m.content));
                                let who = (provider.as_str(), model.as_str());
                                dashboard.let_own_calls(&self.own_calls, who, tokens);
                            }
                            if let Some(ref mut mm) = self.memory_manager {
                                if self.conversation.len() >= 2 {
                                    let user_msg =
                                        self.conversation[self.conversation.len() - 2].clone();
                                    mm.process_message(&user_msg);
                                }
                                mm.process_message(&msg);
                            }
                            self.settle_own_calls();

                            // No outcome is recorded for the procedures in the
                            // prompt here (V541). Until V541 this called an answer
                            // longer than 20 characters a success, which is almost
                            // every answer, and wrote it to the store and to an
                            // evolver nobody read. Not knowing is not "it went
                            // well": the ids stay in `procedural.active_ids` for
                            // whoever does know to say so.

                            // Auto-track lists in LLM response for reference resolution
                            let topic = self
                                .conversation
                                .iter()
                                .rev()
                                .find(|m| m.role == "user")
                                .map(|m| {
                                    let words: Vec<&str> =
                                        m.content.split_whitespace().take(8).collect();
                                    words.join(" ")
                                })
                                .unwrap_or_default();
                            self.reference_resolver.track_lists_in_message(
                                &self.current_response,
                                &topic,
                                self.turn_counter,
                            );

                            let answer = self.current_response.clone();
                            self.settle_cost(&answer);

                            self.event_bus
                                .emit(crate::events::AiEvent::ResponseComplete {
                                    response_length: self.current_response.len(),
                                });
                            return Some(AiResponse::Complete(self.current_response.clone()));
                        }
                        AiResponse::Cancelled(partial) => {
                            self.current_response = partial.clone();
                            // Stopping it does not give back what was generated.
                            self.settle_cost(&partial);
                            // Save partial response to conversation so the user
                            // can later send "continue" and the model sees context.
                            if !partial.is_empty() {
                                let partial_msg = ChatMessage::assistant(&format!(
                                    "{}\n\n[... response interrupted]",
                                    partial
                                ));
                                self.conversation.push(partial_msg);
                            }
                            self.is_generating = false;
                            self.rx_response = None;
                            self.cancel_token = None;
                            self.thinking_parser = None;
                            self.event_bus
                                .emit(crate::events::AiEvent::ResponseCancelled {
                                    partial_length: partial.len(),
                                });
                            return Some(AiResponse::Cancelled(partial));
                        }
                        AiResponse::Chunk(chunk) => {
                            // Route through thinking tag parser if active
                            if let Some(ref mut parser) = self.thinking_parser {
                                let visible = parser.process_chunk(&chunk);
                                if !visible.is_empty() {
                                    self.current_response.push_str(&visible);
                                    return Some(AiResponse::Chunk(visible));
                                }
                                // Chunk was entirely thinking content — don't emit anything
                                return None;
                            } else {
                                self.current_response.push_str(&chunk);
                                return Some(AiResponse::Chunk(chunk));
                            }
                        }
                        AiResponse::Error(e) => {
                            #[cfg(feature = "security")]
                            self.not_answered(&e);
                            self.settle_own_calls();
                            self.is_generating = false;
                            self.rx_response = None;
                            self.cancel_token = None;
                            self.thinking_parser = None;
                            self.event_bus
                                .emit(crate::events::AiEvent::ResponseError { error: e.clone() });
                            return Some(AiResponse::Error(e));
                        }
                        other => {
                            return Some(other);
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.is_generating = false;
                    self.rx_response = None;
                    self.cancel_token = None;
                    self.thinking_parser = None;
                }
            }
        }
        None
    }

    /// Extract preferences from conversation (basic implementation)
    pub(super) fn extract_preferences_from_response(&mut self, _response: &str) {
        // From the oldest to the newest, so that the last one said is the one that stays
        let recent = self.conversation.len().saturating_sub(5);
        for msg in &self.conversation[recent..] {
            if msg.role == "user" {
                let content_lower = msg.content.to_lowercase();

                // Detect response style preference
                if content_lower.contains("be brief") || content_lower.contains("short answer") {
                    self.preferences.response_style = ResponseStyle::Concise;
                } else if content_lower.contains("explain in detail")
                    || content_lower.contains("detailed")
                {
                    self.preferences.response_style = ResponseStyle::Detailed;
                } else if content_lower.contains("technical") {
                    self.preferences.response_style = ResponseStyle::Technical;
                }
            }
        }
    }

    /// Add a custom preference extractor
    /// This allows domain-specific preference extraction
    pub fn extract_preferences_with<F>(&mut self, extractor: F)
    where
        F: FnOnce(&[ChatMessage], &mut UserPreferences),
    {
        extractor(&self.conversation, &mut self.preferences);
    }
}

// V521: cuando una foto puede ir por la via que transmite y se para, y
// cuando no. Se prueba la regla, sin mandar nada: la via sin transmision a
// un proveedor de nube saldria a la red.
#[cfg(all(test, feature = "vision"))]
mod images_stream_tests {
    use crate::config::AiProvider;
    use crate::AiAssistant;

    fn on(provider: AiProvider) -> AiAssistant {
        let mut a = AiAssistant::new();
        a.config.provider = provider;
        a
    }

    #[test]
    fn local_servers_and_openai_stream_pictures() {
        for p in [
            AiProvider::LlamaCpp,
            AiProvider::Ollama,
            AiProvider::LMStudio,
            AiProvider::OpenAI,
            AiProvider::OpenAICompatible {
                base_url: "http://127.0.0.1:9".to_string(),
            },
        ] {
            assert!(on(p.clone()).images_stream_here(), "{p:?}");
        }
    }

    #[test]
    fn a_provider_whose_request_is_built_elsewhere_does_not() {
        for p in [AiProvider::Anthropic, AiProvider::Gemini] {
            assert!(!on(p.clone()).images_stream_here(), "{p:?}");
        }
    }

    #[test]
    fn an_injected_provider_or_a_fallback_that_would_drop_the_picture_does_not() {
        let mut injected = on(AiProvider::LlamaCpp);
        injected.set_llm_provider(std::sync::Arc::new(
            crate::llm_provider::MockLlmProvider::new("x"),
        ));
        assert!(!injected.images_stream_here());

        let mut with_fallback = on(AiProvider::LlamaCpp);
        with_fallback
            .fallback
            .configure(vec![(AiProvider::Anthropic, "claude".to_string())]);
        with_fallback.fallback.enable();
        assert!(!with_fallback.images_stream_here());

        let mut local_fallback = on(AiProvider::LlamaCpp);
        local_fallback
            .fallback
            .configure(vec![(AiProvider::Ollama, "llava".to_string())]);
        local_fallback.fallback.enable();
        assert!(local_fallback.images_stream_here());
    }
}
