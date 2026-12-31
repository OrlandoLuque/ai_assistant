use super::*;

impl AiAssistant {
    // === Memory Integration ===

    /// Enable the memory system with the given configuration.
    pub fn enable_memory(&mut self, config: MemoryConfig) {
        self.memory_manager = Some(MemoryManager::new(config));
    }

    /// Disable the memory system and discard stored memories.
    pub fn disable_memory(&mut self) {
        self.memory_manager = None;
    }

    /// Attach an LLM fact extractor to the memory manager (enabling memory first
    /// if needed). The extractor may be backed by a **different, more capable**
    /// model/endpoint than the chat model — e.g.
    /// `SelfChatEnhancer::new(stronger_config)` pointing at a stronger model on
    /// another machine — so a cheap local chat model is "rescued" by an
    /// occasional capable extraction pass. The deterministic heuristic stays
    /// authoritative, so a slow/absent/wrong extractor can only add facts, never
    /// corrupt a known one.
    pub fn set_fact_extractor(&mut self, llm: Box<dyn crate::llm_enhance::LlmEnhancer>) {
        if self.memory_manager.is_none() {
            self.enable_memory(MemoryConfig::default());
        }
        if let Some(mm) = self.memory_manager.as_mut() {
            mm.set_fact_extractor(llm);
        }
    }

    /// Whether the memory system is enabled.
    pub fn has_memory(&self) -> bool {
        self.memory_manager.is_some()
    }

    /// Access the memory manager (read-only).
    pub fn memory_manager(&self) -> Option<&MemoryManager> {
        self.memory_manager.as_ref()
    }

    /// Access the memory manager (mutable).
    pub fn memory_manager_mut(&mut self) -> Option<&mut MemoryManager> {
        self.memory_manager.as_mut()
    }

    /// Build context using the Adaptive Context Budget Allocator.
    ///
    /// Collects items from all available sources (RAG, Memory, Procedural,
    /// References), assigns scores, and packs into the available token budget
    /// using score-based greedy allocation.
    ///
    /// Falls back to simple concatenation if allocator would add no benefit
    /// (e.g., total context is small enough to fit without allocation).
    pub fn build_allocated_context(
        &mut self,
        user_message: &str,
        knowledge_context: &str,
        intent: Option<&crate::intent::IntentResult>,
    ) -> String {
        use crate::context_budget::{ContextBudgetAllocator, ContextItem, ContextSourceType};

        // Clone config to avoid borrow conflicts with &mut self methods below
        let cfg = self.context_budget_config.clone();
        let mut items: Vec<ContextItem> = Vec::new();

        // Use model-aware token counting for all budget calculations
        let model = self.config.selected_model.clone();
        let count =
            |text: &str| -> usize { crate::context::estimate_tokens_for_model(text, &model) };

        // 1. RAG/knowledge context (passed in from caller or build_rag_context)
        if !knowledge_context.is_empty() {
            let tokens = count(knowledge_context);
            let score = cfg.effective_score(cfg.rag_base_score, ContextSourceType::Rag, intent);
            items.push(
                ContextItem::new(knowledge_context, tokens, score, ContextSourceType::Rag)
                    .with_label("knowledge_context"),
            );
        }

        // 2. Memory context
        {
            let query = self
                .conversation
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default();
            let memory_ctx = self.build_memory_context(&query, cfg.memory_max_tokens);
            if !memory_ctx.is_empty() {
                let tokens = count(&memory_ctx);
                let score =
                    cfg.effective_score(cfg.memory_base_score, ContextSourceType::Memory, intent);
                items.push(
                    ContextItem::new(memory_ctx, tokens, score, ContextSourceType::Memory)
                        .with_label("memory"),
                );
            }
        }

        // 3. Procedural context
        #[cfg(feature = "advanced-memory")]
        {
            let proc_ctx = self.build_procedural_context(
                user_message,
                cfg.procedural_max_items,
                cfg.procedural_max_tokens,
            );
            if !proc_ctx.is_empty() {
                let tokens = count(&proc_ctx);
                let score = cfg.effective_score(
                    cfg.procedural_base_score,
                    ContextSourceType::Procedural,
                    intent,
                );
                items.push(
                    ContextItem::new(proc_ctx, tokens, score, ContextSourceType::Procedural)
                        .with_label("procedural"),
                );
            }
        }

        // 4. Resolved references
        let resolved_refs = self.reference_resolver.resolve_reference(user_message);
        if let Some(ref refs) = resolved_refs {
            let tokens = count(refs);
            let score = cfg.effective_score(
                cfg.reference_base_score,
                ContextSourceType::Reference,
                intent,
            );
            items.push(
                ContextItem::new(refs.clone(), tokens, score, ContextSourceType::Reference)
                    .with_label("references"),
            );
        }

        // 5. Knowledge graph context (separate from RAG to allow independent scoring)
        #[cfg(feature = "multi-agent")]
        {
            let graph_ctx = self.build_graph_context_string(user_message);
            if !graph_ctx.is_empty() {
                let tokens = count(&graph_ctx);
                let score =
                    cfg.effective_score(cfg.graph_base_score, ContextSourceType::Graph, intent);
                items.push(
                    ContextItem::new(graph_ctx, tokens, score, ContextSourceType::Graph)
                        .with_label("knowledge_graph"),
                );
            }
        }

        // If nothing to allocate, return empty
        if items.is_empty() {
            return String::new();
        }

        // Calculate available budget with model-aware counting + dynamic reserve
        let model_ctx = self
            .context_size
            .get(&self.config.selected_model)
            .unwrap_or_else(|| {
                crate::context::get_model_context_size_cached(&self.config.selected_model, |_| None)
            });
        let system_tokens = count(&self.system_prompt_base);
        let conversation_tokens: usize = self.conversation.iter().map(|m| count(&m.content)).sum();
        let user_tokens = count(user_message);
        let precision = self.token_precision();
        let response_reserve = (model_ctx as f64 * precision.reserve_factor())
            .max(cfg.min_response_reserve as f64) as usize;

        let budget = ContextBudgetAllocator::available_budget(
            model_ctx,
            system_tokens,
            conversation_tokens,
            user_tokens,
            response_reserve,
        );

        // Select overflow strategy: bandit (if learning) or configured
        let (strategy, bandit_arm) = if let Some(ref bandit) = self.strategy_bandit {
            let arm = bandit.select().to_string();
            let compressor_model = match &cfg.overflow_strategy {
                crate::context_budget::OverflowStrategy::LlmCompression {
                    compressor_model,
                    ..
                } => Some(compressor_model.as_str()),
                crate::context_budget::OverflowStrategy::Hybrid {
                    compressor_model, ..
                } => Some(compressor_model.as_str()),
                _ => None,
            };
            let strat =
                crate::context_budget::StrategyBandit::arm_to_strategy(&arm, compressor_model);
            (strat, Some(arm))
        } else {
            (cfg.overflow_strategy.clone(), None)
        };

        let allocator = ContextBudgetAllocator::new(strategy);
        let result = allocator.build_from_items(items, budget);

        // Update bandit reward based on utilization
        if let Some(arm) = bandit_arm {
            if let Some(ref mut bandit) = self.strategy_bandit {
                bandit.update(&arm, result.utilization() as f64);
            }
        }

        crate::diag_debug!(
            "[context-budget] allocated: {} tokens used / {} budget ({:.0}% utilization), {} included, {} dropped, scoring={:?}",
            result.tokens_used, result.budget, result.utilization() * 100.0,
            result.included.len(), result.dropped.len(), cfg.scoring_mode
        );

        result.context
    }

    /// Classify intent for context budget scoring (returns None if Static mode).
    ///
    /// `LlmEnhanced` asks the model in use, before the message is sent; `Hybrid`
    /// only when the heuristic is less sure than its threshold.
    pub(crate) fn classify_intent_for_budget(
        &self,
        user_message: &str,
    ) -> Option<crate::intent::IntentResult> {
        use crate::context_budget::ScoringMode;
        use crate::intent::{IntentClassifier, IntentConfig};
        let ask_the_model = || {
            let model = crate::self_enhancer::SelfChatEnhancer::new(self.config.clone());
            IntentClassifier::with_config(IntentConfig { llm_enhanced: true })
                .classify_with_llm(user_message, Some(&model))
        };
        let heuristic = || IntentClassifier::new().classify(user_message);
        match &self.context_budget_config.scoring_mode {
            ScoringMode::Static => None,
            ScoringMode::Heuristic => Some(heuristic()),
            ScoringMode::LlmEnhanced => Some(ask_the_model()),
            ScoringMode::Hybrid {
                confidence_threshold,
            } => {
                let guess = heuristic();
                let sure = guess.confidence >= f64::from(*confidence_threshold);
                Some(if sure { guess } else { ask_the_model() })
            }
        }
    }

    /// Build memory-based context for a query (empty string if memory disabled).
    pub fn build_memory_context(&mut self, query: &str, max_tokens: usize) -> String {
        crate::diag_debug!(
            "[memory-context] build_memory_context: max_tokens={}, memory_enabled={}",
            max_tokens,
            self.memory_manager.is_some()
        );
        match self.memory_manager.as_mut() {
            Some(mm) => {
                let result = mm.build_context(query, max_tokens);
                crate::diag_debug!("[memory-context] result: {} chars", result.len());
                crate::diag_trace!("[memory-context] content={:.500}", result);
                result
            }
            None => String::new(),
        }
    }

    /// Build graph context string from the knowledge graph for a query.
    ///
    /// Extracts matching entities and their relations from the multi-layer
    /// knowledge graph. Returns an empty string if no graph is available or
    /// no entities match.
    #[cfg(feature = "multi-agent")]
    pub fn build_graph_context_string(&self, query: &str) -> String {
        let graph = match self.graph.as_ref() {
            Some(g) => g,
            None => return String::new(),
        };

        let session_id = self.current_session.as_ref().map(|s| s.id.as_str());

        // Extract entity names from the query for graph lookup
        let query_words: Vec<String> = query
            .split_whitespace()
            .filter(|w| w.len() > 2)
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();

        // Query unified view for matching entities
        let unified = graph.query_unified(session_id);
        let matching: Vec<&crate::multi_layer_graph::UnifiedEntity> = unified
            .entities
            .iter()
            .filter(|e| {
                let name_lower = e.name.to_lowercase();
                query_words.iter().any(|w| name_lower.contains(w))
            })
            .collect();

        if matching.is_empty() {
            return String::new();
        }

        let mut result = String::from("--- GRAPH CONTEXT ---\n");
        for entity in matching.iter().take(10) {
            result.push_str(&format!(
                "- {} ({}): confidence {:.0}%",
                entity.name,
                entity.entity_type,
                entity.confidence * 100.0
            ));
            for (key, val) in &entity.merged_attributes {
                result.push_str(&format!(", {}={}", key, val));
            }
            result.push('\n');
        }

        // Add relevant relations
        let matching_names: Vec<&str> = matching.iter().map(|e| e.name.as_str()).collect();
        for rel in &unified.relations {
            if matching_names.contains(&rel.source.as_str())
                || matching_names.contains(&rel.target.as_str())
            {
                result.push_str(&format!(
                    "- {} --[{}]--> {}\n",
                    rel.source, rel.relation_type, rel.target
                ));
            }
        }
        result.push_str("--- END GRAPH ---\n");

        crate::diag_debug!(
            "[graph-context] enrichment: {} entities, {} relations",
            matching.len(),
            unified.relations.len()
        );

        result
    }

    // === Procedural Memory Integration ===

    /// Enable procedural memory with the given capacity.
    ///
    /// Once enabled, matching procedures are automatically injected into the
    /// system prompt as `--- WORKFLOW GUIDELINES ---` when their condition
    /// keywords match the user's message.
    #[cfg(feature = "advanced-memory")]
    pub fn enable_procedural_memory(&mut self, max_procedures: usize) {
        self.procedural.enable(max_procedures);
    }

    /// Disable procedural memory and discard all procedures.
    #[cfg(feature = "advanced-memory")]
    pub fn disable_procedural_memory(&mut self) {
        self.procedural.disable();
    }

    /// Whether procedural memory is enabled.
    #[cfg(feature = "advanced-memory")]
    pub fn has_procedural_memory(&self) -> bool {
        self.procedural.is_enabled()
    }

    /// Use `store` for this conversation's procedures, sharing it with whoever
    /// else holds it (V536).
    ///
    /// Pass `MemoryServiceHandle::procedural_store()` and the procedures the
    /// service learns by consolidation are offered in this conversation's
    /// prompt, while the outcomes this conversation records move the counts
    /// the service ranks by --- one store, one confidence, instead of two
    /// stores of the same type that never saw each other. Enables procedural memory if it was
    /// off; a store this conversation had before is let go, not emptied.
    #[cfg(feature = "advanced-memory")]
    pub fn share_procedural_store(&mut self, store: crate::advanced_memory::SharedProceduralStore) {
        self.procedural.share(store);
    }

    /// The store this conversation uses, to share it with another
    /// conversation or keep a handle to it. `None` when procedural memory is
    /// off. This is the store itself, not a copy: see
    /// [`procedural_snapshot`](Self::procedural_snapshot) for that.
    #[cfg(feature = "advanced-memory")]
    pub fn shared_procedural_store(&self) -> Option<crate::advanced_memory::SharedProceduralStore> {
        self.procedural.store.clone()
    }

    /// Add a procedure to the procedural store.
    #[cfg(feature = "advanced-memory")]
    pub fn add_procedure(&mut self, procedure: crate::advanced_memory::Procedure) {
        if let Some(store) = &self.procedural.store {
            store.lock().add(procedure);
        }
    }

    /// All procedures, copied.
    ///
    /// Until V536 this lent a slice of the store. The store can now be shared
    /// with a memory service's thread, behind a lock, and a borrow cannot
    /// outlive the lock.
    #[cfg(feature = "advanced-memory")]
    pub fn list_procedures(&self) -> Vec<crate::advanced_memory::Procedure> {
        match &self.procedural.store {
            Some(store) => store.lock().all().to_vec(),
            None => Vec::new(),
        }
    }

    /// Remove a procedure by ID. Returns the removed procedure if found.
    #[cfg(feature = "advanced-memory")]
    pub fn remove_procedure(&mut self, id: &str) -> Option<crate::advanced_memory::Procedure> {
        match &self.procedural.store {
            Some(store) => store.lock().remove(id),
            None => None,
        }
    }

    /// Find procedures matching a query string, copied (V536; see
    /// [`list_procedures`](Self::list_procedures) for why not borrowed). The
    /// same rule the prompt uses to pick them, for this conversation's model.
    #[cfg(feature = "advanced-memory")]
    pub fn find_procedures(&self, query: &str) -> Vec<crate::advanced_memory::Procedure> {
        let model = self.procedure_model();
        match &self.procedural.store {
            Some(store) => {
                let mut store = store.lock();
                store.revisit_archived(chrono::Utc::now());
                store
                    .find_applicable(
                        query,
                        Some(&model),
                        crate::advanced_memory::ProceduralStore::FIND_LIMIT,
                    )
                    .into_iter()
                    .cloned()
                    .collect()
            }
            None => Vec::new(),
        }
    }

    /// The model procedures learn against: `provider/model` from this
    /// conversation's configuration (V541). What fails with one model may
    /// work with another, so each keeps its own count.
    #[cfg(feature = "advanced-memory")]
    pub fn procedure_model(&self) -> String {
        format!(
            "{}/{}",
            self.config.provider.display_name(),
            self.config.selected_model
        )
    }

    /// Say whether following procedure `procedure_id` worked, for this
    /// conversation's model. See
    /// [`record_procedure_feedback`](Self::record_procedure_feedback) for a
    /// partial outcome, a weight or a context. Nothing happens with
    /// procedural memory off.
    #[cfg(feature = "advanced-memory")]
    pub fn record_procedure_outcome(
        &mut self,
        procedure_id: &str,
        success: bool,
    ) -> Result<(), crate::error::AiError> {
        if self.procedural.store.is_none() {
            return Ok(());
        }
        self.record_procedure_feedback(crate::advanced_memory::ProcedureFeedback::new(
            procedure_id,
            success.into(),
        ))
        .map(|_| ())
    }

    /// Record how following a procedure went (V541). A report that names no
    /// model ([`UNKNOWN_MODEL`](crate::advanced_memory::UNKNOWN_MODEL)) is
    /// taken as this conversation's model. Errors when procedural memory is
    /// off, for an id the store does not have, and for a score or weight out
    /// of range.
    #[cfg(feature = "advanced-memory")]
    pub fn record_procedure_feedback(
        &mut self,
        mut feedback: crate::advanced_memory::ProcedureFeedback,
    ) -> Result<crate::advanced_memory::RecordEffect, crate::error::AiError> {
        if feedback.model == crate::advanced_memory::UNKNOWN_MODEL {
            feedback.model = self.procedure_model();
        }
        match &self.procedural.store {
            Some(store) => store.lock().record(feedback),
            None => Err(crate::error::AiError::AdvancedMemory(
                crate::error::AdvancedMemoryError::StoreFailed {
                    memory_type: "procedural".to_string(),
                    reason: "procedural memory is not enabled".to_string(),
                },
            )),
        }
    }

    /// The procedures put in the prompt for the last answer, so whoever
    /// knows how it went can say so with
    /// [`record_procedure_outcome`](Self::record_procedure_outcome). Nothing
    /// records it by itself (V541): an answer that merely arrived is not one
    /// that worked.
    #[cfg(feature = "advanced-memory")]
    pub fn last_procedures_used(&self) -> Vec<String> {
        self.procedural.active_ids.clone()
    }

    /// Say how the last answer went, from 0.0 (useless) to 1.0 (exactly
    /// right): the person's rating (V542).
    ///
    /// Every procedure that was in the prompt for it gets the score, weighed
    /// by how well it fit the question ([`Procedure::condition_match`](crate::advanced_memory::Procedure::condition_match)):
    /// one that matched every word of its condition counts a whole
    /// observation, one that matched a third counts a third. Returns one
    /// effect per procedure; empty when the last answer used none.
    ///
    /// Rating the same answer twice is an error: the second would count it
    /// again.
    #[cfg(feature = "advanced-memory")]
    pub fn rate_last_answer(
        &mut self,
        score: f64,
    ) -> Result<Vec<crate::advanced_memory::RecordEffect>, crate::error::AiError> {
        self.record_for_last_answer(score, crate::advanced_memory::OutcomeSource::Explicit, 1.0)
    }

    /// Ask `judge` how well the last answer served the question, and record
    /// its score for every procedure in that prompt, at
    /// [`JUDGE_WEIGHT`](crate::advanced_memory::JUDGE_WEIGHT) of an
    /// observation times how well each fit (V542).
    ///
    /// `Ok(None)` when the last answer used no procedure, the judge is not
    /// available, or its score cannot be read --- and then nothing is
    /// recorded: not knowing is not "it went well". Audit a judge with
    /// [`audit_judge`](crate::advanced_memory::audit_judge) before trusting
    /// it: one that approves wrong answers teaches the store the wrong thing.
    #[cfg(feature = "advanced-memory")]
    pub fn judge_last_answer(
        &mut self,
        judge: &dyn crate::llm_enhance::LlmEnhancer,
    ) -> Result<Option<f64>, crate::error::AiError> {
        if self.procedural.active_ids.is_empty() || !judge.is_available() {
            return Ok(None);
        }
        let Some(answer) = self
            .conversation
            .iter()
            .rev()
            .find(|m| m.role == "assistant")
            .map(|m| m.content.clone())
        else {
            return Ok(None);
        };
        let procedures: Vec<crate::advanced_memory::Procedure> = match &self.procedural.store {
            Some(store) => {
                let store = store.lock();
                self.procedural
                    .active_ids
                    .iter()
                    .filter_map(|id| store.get(id).cloned())
                    .collect()
            }
            None => return Ok(None),
        };
        let prompt = crate::advanced_memory::judge_prompt(
            &self.procedural.last_question,
            &answer,
            &procedures,
        );
        let Some(score) = judge
            .generate(&prompt, 200)
            .ok()
            .and_then(|r| crate::advanced_memory::parse_judge_score(&r))
        else {
            return Ok(None);
        };
        self.record_for_last_answer(
            score,
            crate::advanced_memory::OutcomeSource::Judge,
            crate::advanced_memory::JUDGE_WEIGHT,
        )?;
        Ok(Some(score))
    }

    /// The one place an answer's outcome reaches the procedures that were in
    /// its prompt: credit by fit, once per source.
    #[cfg(feature = "advanced-memory")]
    fn record_for_last_answer(
        &mut self,
        score: f64,
        source: crate::advanced_memory::OutcomeSource,
        weight: f64,
    ) -> Result<Vec<crate::advanced_memory::RecordEffect>, crate::error::AiError> {
        if self.procedural.rated_by.contains(&source) {
            return Err(crate::error::AiError::AdvancedMemory(
                crate::error::AdvancedMemoryError::StoreFailed {
                    memory_type: "procedural".to_string(),
                    reason: "the last answer was already rated by this source".to_string(),
                },
            ));
        }
        let Some(store) = self.procedural.store.clone() else {
            return Ok(Vec::new());
        };
        let model = self.procedure_model();
        let question = &self.procedural.last_question;
        let excerpt: String = question.chars().take(200).collect();
        let mut effects = Vec::new();
        let mut store = store.lock();
        for id in &self.procedural.active_ids {
            let Some(fit) = store.get(id).map(|p| p.condition_match(question)) else {
                continue; // removed since: nothing to credit
            };
            if fit <= 0.0 {
                continue;
            }
            effects.push(
                store.record(
                    crate::advanced_memory::ProcedureFeedback::new(
                        id.clone(),
                        crate::advanced_memory::FeedbackOutcome::Partial { score },
                    )
                    .with_model(model.clone())
                    .with_source(source)
                    .with_weight(weight * fit)
                    .with_context(excerpt.clone()),
                )?,
            );
        }
        drop(store);
        if !self.procedural.active_ids.is_empty() {
            self.procedural.rated_by.push(source);
        }
        Ok(effects)
    }

    /// Freeze or unfreeze what procedures learn: the runtime switch of
    /// `LearningFreezeConfig::freeze_procedures` (V541). Frozen, outcomes are
    /// written to the history as ignored and change nothing. A shared store is
    /// frozen for everyone holding it. Nothing happens with procedural memory
    /// off.
    #[cfg(feature = "advanced-memory")]
    pub fn set_procedure_learning_frozen(&mut self, frozen: bool) {
        if let Some(store) = &self.procedural.store {
            store.lock().set_frozen(frozen);
        }
    }

    /// Whether what procedures learn is frozen. `false` with procedural
    /// memory off.
    #[cfg(feature = "advanced-memory")]
    pub fn is_procedure_learning_frozen(&self) -> bool {
        self.procedural
            .store
            .as_ref()
            .is_some_and(|s| s.lock().is_frozen())
    }

    /// The recent history of procedure `id`: outcomes, ignored outcomes,
    /// archives and restores, oldest first (V541).
    #[cfg(feature = "advanced-memory")]
    pub fn procedure_history(&self, id: &str) -> Vec<crate::advanced_memory::HistoryEntry> {
        match &self.procedural.store {
            Some(store) => store.lock().history(id),
            None => Vec::new(),
        }
    }

    /// How learning has gone in the procedural store (V541). `None` with
    /// procedural memory off.
    #[cfg(feature = "advanced-memory")]
    pub fn procedure_statistics(&self) -> Option<crate::advanced_memory::ProcedureStatistics> {
        self.procedural
            .store
            .as_ref()
            .map(|s| s.lock().statistics())
    }

    /// Offer procedure `id` to this conversation's model again after it was
    /// archived for it, on trial: the next outcomes decide (V543).
    /// `Ok(false)` when it was not archived.
    #[cfg(feature = "advanced-memory")]
    pub fn restore_procedure(
        &mut self,
        id: &str,
        reason: &str,
    ) -> Result<bool, crate::error::AiError> {
        let model = self.procedure_model();
        match &self.procedural.store {
            Some(store) => store.lock().restore(id, &model, reason),
            None => Ok(false),
        }
    }

    /// Stop offering procedure `id` to this conversation's model, by hand
    /// (V543). Nothing is deleted. `Ok(false)` when it already was archived.
    #[cfg(feature = "advanced-memory")]
    pub fn archive_procedure(
        &mut self,
        id: &str,
        reason: &str,
    ) -> Result<bool, crate::error::AiError> {
        let model = self.procedure_model();
        match &self.procedural.store {
            Some(store) => store.lock().archive(id, &model, reason),
            None => Ok(false),
        }
    }

    /// Propose new steps for procedure `id` (V543). Nothing changes until
    /// [`accept_procedure_proposal`](Self::accept_procedure_proposal).
    /// Returns the proposal's id.
    #[cfg(feature = "advanced-memory")]
    pub fn propose_procedure_steps(
        &mut self,
        id: &str,
        steps: Vec<String>,
        rationale: &str,
        by: &str,
    ) -> Result<String, crate::error::AiError> {
        self.with_procedures(|store| store.propose(id, steps, rationale, by))
    }

    /// Ask `llm` for new steps for procedure `id`, from its recorded
    /// failures, and keep the answer as a proposal by this conversation's
    /// model (V543). `Ok(None)` when there is nothing to read or the answer
    /// has no usable steps.
    #[cfg(feature = "advanced-memory")]
    pub fn propose_procedure_steps_with(
        &mut self,
        id: &str,
        llm: &dyn crate::llm_enhance::LlmEnhancer,
    ) -> Result<Option<String>, crate::error::AiError> {
        let by = self.procedure_model();
        let context = self.procedural.last_question.clone();
        self.with_procedures(|store| store.propose_from_failures(id, &context, llm, &by))
    }

    /// Every proposal with the id of its procedure; `pending_only` leaves
    /// out the decided ones (V543).
    #[cfg(feature = "advanced-memory")]
    pub fn procedure_proposals(
        &self,
        pending_only: bool,
    ) -> Vec<(String, crate::advanced_memory::ProcedureProposal)> {
        self.procedural
            .store
            .as_ref()
            .map(|s| s.lock().proposals(pending_only))
            .unwrap_or_default()
    }

    /// Make a proposal the procedure's steps: a new version, with the old
    /// one and its outcomes kept (V543). Returns the new version number.
    #[cfg(feature = "advanced-memory")]
    pub fn accept_procedure_proposal(
        &mut self,
        proposal_id: &str,
    ) -> Result<u32, crate::error::AiError> {
        self.with_procedures(|store| store.accept_proposal(proposal_id))
    }

    /// Turn a proposal down (V543).
    #[cfg(feature = "advanced-memory")]
    pub fn reject_procedure_proposal(
        &mut self,
        proposal_id: &str,
        reason: &str,
    ) -> Result<(), crate::error::AiError> {
        self.with_procedures(|store| store.reject_proposal(proposal_id, reason))
    }

    #[cfg(feature = "advanced-memory")]
    fn with_procedures<T>(
        &self,
        f: impl FnOnce(&mut crate::advanced_memory::ProceduralStore) -> Result<T, crate::error::AiError>,
    ) -> Result<T, crate::error::AiError> {
        match &self.procedural.store {
            Some(store) => f(&mut store.lock()),
            None => Err(crate::error::AiError::AdvancedMemory(
                crate::error::AdvancedMemoryError::StoreFailed {
                    memory_type: "procedural".to_string(),
                    reason: "procedural memory is not enabled".to_string(),
                },
            )),
        }
    }

    /// Save the procedural store to a file. Returns error if not enabled.
    ///
    /// From then on the store's history is appended beside it, at
    /// [`ProceduralStore::history_path_for`](crate::advanced_memory::ProceduralStore::history_path_for),
    /// unless it already had a history file (V541).
    #[cfg(feature = "advanced-memory")]
    pub fn save_procedures(&self, path: &std::path::Path) -> Result<(), String> {
        match &self.procedural.store {
            Some(store) => {
                let mut store = store.lock();
                if store.history_file().is_none() {
                    store.set_history_file(
                        crate::advanced_memory::ProceduralStore::history_path_for(path),
                    );
                }
                store.save_to_file(path).map(|_| ())
            }
            None => Err("Procedural memory not enabled".to_string()),
        }
    }

    /// Load procedures from a file. Enables procedural memory if not already enabled.
    ///
    /// The file's procedures **replace** what the store held. If the store is
    /// shared (see [`share_procedural_store`](Self::share_procedural_store)),
    /// it stays shared and everyone holding it sees the file's procedures.
    #[cfg(feature = "advanced-memory")]
    pub fn load_procedures(
        &mut self,
        path: &std::path::Path,
        max_procedures: usize,
    ) -> Result<(), String> {
        let store = crate::advanced_memory::ProceduralStore::load_from_file(path, max_procedures)?;
        self.procedural.adopt(store);
        Ok(())
    }

    /// A copy of the procedural store as it is now; `None` when procedural
    /// memory is off.
    ///
    /// Replaces `procedural_store()`, which lent the store itself (V536). The
    /// store can now be shared with a memory service's thread behind a lock, so
    /// a borrow could not outlive it --- and the name says what this is: a
    /// photograph, which later changes do not reach. For the store itself, see
    /// [`shared_procedural_store`](Self::shared_procedural_store).
    #[cfg(feature = "advanced-memory")]
    pub fn procedural_snapshot(&self) -> Option<crate::advanced_memory::ProceduralStore> {
        self.procedural.store.as_ref().map(|s| s.snapshot())
    }

    /// Load default builtin procedures (skip any whose ID already exists).
    #[cfg(feature = "advanced-memory")]
    pub fn load_default_procedures(&mut self) {
        if self.procedural.store.is_none() {
            self.enable_procedural_memory(50);
        }
        if let Some(store) = &self.procedural.store {
            store.lock().load_defaults();
        }
    }

    /// Create a versioned export of all procedures.
    #[cfg(feature = "advanced-memory")]
    pub fn export_procedures(&self) -> crate::advanced_memory::ProcedureExport {
        match &self.procedural.store {
            Some(store) => store.lock().export("user"),
            None => crate::advanced_memory::ProcedureExport::default(),
        }
    }

    /// Export procedures to a JSON file.
    #[cfg(feature = "advanced-memory")]
    pub fn export_procedures_to_file(&self, path: &std::path::Path) -> Result<(), String> {
        match &self.procedural.store {
            Some(store) => store.lock().export_to_file(path, "user"),
            None => Err("Procedural memory not enabled".to_string()),
        }
    }

    /// Import procedures from a versioned export.
    #[cfg(feature = "advanced-memory")]
    pub fn import_procedures(
        &mut self,
        export: &crate::advanced_memory::ProcedureExport,
        options: &crate::advanced_memory::ProcedureImportOptions,
    ) -> crate::advanced_memory::ProcedureImportResult {
        if self.procedural.store.is_none() {
            self.enable_procedural_memory(50);
        }
        match &self.procedural.store {
            Some(store) => store.lock().import(export, options),
            None => crate::advanced_memory::ProcedureImportResult::default(),
        }
    }

    /// Import procedures from a JSON file.
    #[cfg(feature = "advanced-memory")]
    pub fn import_procedures_from_file(
        &mut self,
        path: &std::path::Path,
        options: &crate::advanced_memory::ProcedureImportOptions,
    ) -> Result<crate::advanced_memory::ProcedureImportResult, String> {
        if self.procedural.store.is_none() {
            self.enable_procedural_memory(50);
        }
        match &self.procedural.store {
            Some(store) => store.lock().import_from_file(path, options),
            None => Err("Procedural memory not enabled".to_string()),
        }
    }

    /// Build a `--- WORKFLOW GUIDELINES ---` section from procedures matching the
    /// user message. Returns an empty string if no procedures match or if
    /// procedural memory is disabled.
    #[cfg(feature = "advanced-memory")]
    pub(crate) fn build_procedural_context(
        &mut self,
        user_message: &str,
        max_procedures: usize,
        max_tokens: usize,
    ) -> String {
        // A turn that injects nothing used nothing: what the last answer used
        // must not be carried into this one.
        self.procedural.active_ids.clear();
        self.procedural.rated_by.clear();
        self.procedural.last_question = user_message.to_string();
        let model = self.procedure_model();
        // Copied out so the lock is released before formatting: a shared
        // store's other holders wait on it (V536).
        let matches: Vec<crate::advanced_memory::Procedure> = match &self.procedural.store {
            Some(s) => {
                let mut store = s.lock();
                // What was archived long enough ago goes back on trial
                // before the lookup, so this very turn can offer it (V543).
                store.revisit_archived(chrono::Utc::now());
                store
                    .find_applicable(user_message, Some(&model), max_procedures)
                    .into_iter()
                    .cloned()
                    .collect()
            }
            None => return String::new(),
        };
        if matches.is_empty() {
            return String::new();
        }

        let mut result = String::from(
            "--- WORKFLOW GUIDELINES ---\n\
             The following workflow procedures are relevant. Follow these steps where applicable.\n",
        );

        let mut token_count = crate::context::estimate_tokens(&result);
        let mut used_ids = Vec::new();

        for proc in &matches {
            // Format this procedure
            // The confidence for the model that will read it, not the
            // average over every model (V541).
            let mut section = format!(
                "\n## {} (confidence: {:.0}%)\n",
                proc.name,
                proc.standing(Some(&model)).mean * 100.0
            );
            for (i, step) in proc.steps.iter().enumerate() {
                section.push_str(&format!("{}. {}\n", i + 1, step));
            }

            let section_tokens = crate::context::estimate_tokens(&section);
            if token_count + section_tokens > max_tokens {
                break;
            }

            result.push_str(&section);
            token_count += section_tokens;
            used_ids.push(proc.id.clone());
        }

        if used_ids.is_empty() {
            return String::new();
        }

        result.push_str("--- END WORKFLOW GUIDELINES ---");
        self.procedural.active_ids = used_ids;
        result
    }
}
