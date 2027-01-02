use super::*;

/// The chunks of this machine and the ones that the others share, the best of each in turn,
/// while there is room. The notes of one and another search cannot be compared.
#[cfg(all(feature = "rag", feature = "distributed-network"))]
fn with_what_others_share(
    ours: Vec<crate::rag::KnowledgeChunk>,
    theirs: Vec<crate::distributed_rag::SharedChunkMeta>,
    max_tokens: usize,
) -> Vec<crate::rag::KnowledgeChunk> {
    let theirs = theirs.into_iter().map(|meta| crate::rag::KnowledgeChunk {
        id: 0,
        token_count: crate::estimate_tokens(&meta.content),
        source: meta.source,
        section: meta.section,
        content: meta.content,
    });
    let (mut ours, mut theirs) = (ours.into_iter(), theirs);
    let (mut all, mut tokens) = (Vec::new(), 0);
    loop {
        let pair = [ours.next(), theirs.next()];
        if pair.iter().all(Option::is_none) {
            return all;
        }
        for chunk in pair.into_iter().flatten() {
            if tokens + chunk.token_count <= max_tokens {
                tokens += chunk.token_count;
                all.push(chunk);
            }
        }
    }
}

impl AiAssistant {
    // === RAG Support (optional feature) ===

    #[cfg(feature = "rag")]
    /// Set the path for the RAG database (lazy initialization)
    ///
    /// The database will be created automatically when first needed (e.g., when
    /// a document is registered or when RAG context is requested).
    ///
    /// # Example
    /// ```no_run
    /// use ai_assistant::AiAssistant;
    /// use std::path::Path;
    ///
    /// let mut assistant = AiAssistant::new();
    /// assistant.set_rag_path(Path::new("./app_data/ai_rag.db"));
    ///
    /// // Register documents - RAG will initialize automatically
    /// assistant.register_knowledge_document("guide", "# Guide\nContent here...");
    /// ```
    pub fn set_rag_path(&mut self, db_path: &Path) {
        self.knowledge.db_path = Some(db_path.to_path_buf());
    }

    #[cfg(feature = "rag")]
    /// Initialize RAG database at the specified path (explicit initialization)
    ///
    /// Note: You can also use `set_rag_path()` for lazy initialization, which
    /// will create the database automatically when first needed.
    pub fn init_rag(&mut self, db_path: &Path) -> AiResult<()> {
        self.knowledge.db_path = Some(db_path.to_path_buf());
        self.knowledge.db = Some(RagDb::open(db_path)?);
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Ensure RAG database is initialized (lazy initialization)
    ///
    /// This is called internally before any RAG operation. If a path has been
    /// set via `set_rag_path()`, the database will be created automatically.
    ///
    /// Returns true if RAG is available, false otherwise.
    pub(crate) fn ensure_rag_initialized(&mut self) -> bool {
        self.knowledge.ensure_initialized()
    }

    #[cfg(feature = "rag")]
    /// Register a knowledge document for indexing
    ///
    /// The document will be indexed automatically when needed (e.g., before
    /// the first message is sent or when RAG context is requested).
    ///
    /// If the document content hasn't changed since last indexing, it will
    /// be skipped automatically.
    ///
    /// # Arguments
    /// * `source` - Unique identifier for the document (e.g., filename without extension)
    /// * `content` - The full text content of the document
    ///
    /// # Example
    /// ```no_run
    /// use ai_assistant::AiAssistant;
    /// use std::path::Path;
    ///
    /// let mut assistant = AiAssistant::new();
    /// assistant.set_rag_path(Path::new("./ai_rag.db"));
    ///
    /// // Register documents from files
    /// let content = std::fs::read_to_string("knowledge/guide.md").unwrap();
    /// assistant.register_knowledge_document("guide", &content);
    ///
    /// // Documents are indexed automatically before first use
    /// assistant.send_message("Help me understand the guide".to_string(), "");
    /// ```
    pub fn register_knowledge_document(&mut self, source: &str, content: &str) {
        self.knowledge
            .pending_documents
            .insert(source.to_string(), content.to_string());
        if !self
            .knowledge
            .registered_sources
            .contains(&source.to_string())
        {
            self.knowledge.registered_sources.push(source.to_string());
        }
    }

    #[cfg(feature = "rag")]
    /// Unregister a knowledge document
    ///
    /// Removes the document from the pending list and registered sources.
    /// Note: This does not delete the document from the database if already indexed.
    /// Use `delete_knowledge_document()` to also remove from database.
    ///
    /// Returns `Err` if `append_only_mode` is enabled in `RagConfig`.
    pub fn unregister_knowledge_document(&mut self, source: &str) -> AiResult<()> {
        self.only_adds("unregister", source)?;
        self.knowledge.pending_documents.remove(source);
        self.knowledge.registered_sources.retain(|s| s != source);
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Delete a knowledge document from the database
    ///
    /// Removes the document from both the pending list and the database.
    ///
    /// Returns `Err` if `append_only_mode` is enabled in `RagConfig`, or if there is a
    /// database and the document cannot be deleted from it.
    pub fn delete_knowledge_document(&mut self, source: &str) -> AiResult<()> {
        self.only_adds("delete", source)?;
        if self.has_rag() {
            self.knowledge.open()?.delete_document(source)?;
            self.knowledge.changed();
        }
        self.knowledge.pending_documents.remove(source);
        self.knowledge.registered_sources.retain(|s| s != source);
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Refuse what would remove knowledge when it can only be added.
    fn only_adds(&self, operation: &str, source: &str) -> AiResult<()> {
        if self.knowledge.config.append_only_mode {
            return Err(AiError::append_only_violation(operation, source));
        }
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Enable or disable append-only mode for knowledge
    ///
    /// When enabled, knowledge documents can only be added, not removed: deleting one,
    /// clearing them all and importing over them are errors.
    /// This protects against accidental deletion of important knowledge.
    pub fn set_append_only_mode(&mut self, enabled: bool) {
        self.knowledge.config.append_only_mode = enabled;
    }

    #[cfg(feature = "rag")]
    /// Check if append-only mode is enabled
    pub fn is_append_only_mode(&self) -> bool {
        self.knowledge.config.append_only_mode
    }

    #[cfg(feature = "rag")]
    /// Get list of registered knowledge sources
    pub fn get_registered_sources(&self) -> &[String] {
        &self.knowledge.registered_sources
    }

    #[cfg(feature = "rag")]
    /// Process all pending documents (index them into RAG database)
    ///
    /// This is called automatically before RAG operations, but can be called
    /// manually to force indexing.
    ///
    /// Returns a vector of (source_name, chunks_indexed) for documents that were indexed.
    /// Documents that were already up-to-date return 0 chunks. One that cannot be
    /// indexed is not in the vector: it is logged, and it goes on pending.
    pub fn process_pending_documents(&mut self) -> Vec<(String, usize)> {
        if self.knowledge.pending_documents.is_empty() {
            return Vec::new();
        }

        if !self.ensure_rag_initialized() {
            return Vec::new();
        }

        let mut results = Vec::new();

        // Take ownership of pending documents to process them
        let documents: Vec<(String, String)> = self.knowledge.pending_documents.drain().collect();

        if let Some(ref db) = self.knowledge.db {
            for (source, content) in documents {
                match db.index_document(&source, &content) {
                    Ok(chunks) => {
                        results.push((source, chunks));
                    }
                    Err(e) => {
                        log::error!("[AI RAG] Failed to index '{}': {}", source, e);
                        self.knowledge.pending_documents.insert(source, content);
                    }
                }
            }
        }
        self.knowledge.changed();

        results
    }

    #[cfg(feature = "rag")]
    /// Check if there are pending documents to index
    pub fn has_pending_documents(&self) -> bool {
        !self.knowledge.pending_documents.is_empty()
    }

    #[cfg(feature = "rag")]
    /// Get the number of pending documents
    pub fn pending_document_count(&self) -> usize {
        self.knowledge.pending_documents.len()
    }

    #[cfg(feature = "rag")]
    /// Register multiple documents at once (batch registration)
    ///
    /// More efficient than calling `register_knowledge_document` multiple times.
    pub fn register_documents(&mut self, documents: Vec<DocumentInfo>) {
        for doc in documents {
            self.knowledge
                .pending_documents
                .insert(doc.source.clone(), doc.content);
            if !self.knowledge.registered_sources.contains(&doc.source) {
                self.knowledge.registered_sources.push(doc.source);
            }
        }
    }

    #[cfg(feature = "rag")]
    /// Start background indexing of all pending documents
    ///
    /// Returns immediately. Use `poll_indexing()` to check progress.
    /// When complete, `is_indexing` will be false, and the documents that could not be
    /// indexed will be pending again.
    pub fn start_background_indexing(&mut self) {
        if self.knowledge.pending_documents.is_empty() || self.knowledge.is_indexing {
            return;
        }

        if !self.ensure_rag_initialized() {
            return;
        }

        let db_path = match &self.knowledge.db_path {
            Some(p) => p.clone(),
            None => return,
        };

        let documents: Vec<(String, String)> = self.knowledge.pending_documents.drain().collect();
        let (tx, rx) = mpsc::channel();

        self.knowledge.indexing = documents.iter().cloned().collect();
        self.knowledge.is_indexing = true;
        self.knowledge.rx_indexing = Some(rx);

        thread::spawn(move || {
            let db = match RagDb::open(&db_path) {
                Ok(db) => db,
                Err(e) => {
                    let _ = tx.send(IndexingProgress::Error {
                        source: "database".to_string(),
                        error: e.to_string(),
                    });
                    return;
                }
            };

            let total = documents.len();
            let mut results = Vec::new();

            for (i, (source, content)) in documents.into_iter().enumerate() {
                let _ = tx.send(IndexingProgress::Starting {
                    source: source.clone(),
                    total_documents: total,
                    current: i + 1,
                });

                match db.index_document(&source, &content) {
                    Ok(chunks) => {
                        let tokens = content.len() / 4; // Rough estimate
                        let result = IndexingResult {
                            source: source.clone(),
                            chunks,
                            tokens,
                            was_cached: chunks == 0,
                        };
                        let _ = tx.send(IndexingProgress::Completed(result.clone()));
                        results.push(result);
                    }
                    Err(e) => {
                        let _ = tx.send(IndexingProgress::Error {
                            source,
                            error: e.to_string(),
                        });
                    }
                }
            }

            let _ = tx.send(IndexingProgress::AllComplete { results });
        });
    }

    #[cfg(feature = "rag")]
    /// Poll for indexing progress updates
    ///
    /// Returns the latest progress update, if any.
    pub fn poll_indexing(&mut self) -> Option<IndexingProgress> {
        if let Some(ref rx) = self.knowledge.rx_indexing {
            match rx.try_recv() {
                Ok(progress) => {
                    match &progress {
                        IndexingProgress::Completed(result) => {
                            self.knowledge.indexing.remove(&result.source);
                            self.knowledge.changed();
                        }
                        IndexingProgress::AllComplete { .. } => self.knowledge.indexing_is_over(),
                        _ => {}
                    }
                    return Some(progress);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.knowledge.indexing_is_over();
                }
            }
        }
        None
    }

    #[cfg(feature = "rag")]
    /// Process pending documents with a progress callback
    ///
    /// Blocks until all documents are indexed, but calls the callback for each. One
    /// that cannot be indexed goes on pending.
    pub fn process_with_callback<F>(&mut self, mut on_progress: F) -> Vec<IndexingResult>
    where
        F: FnMut(IndexingProgress),
    {
        if self.knowledge.pending_documents.is_empty() {
            return Vec::new();
        }

        if let Err(e) = self.knowledge.open() {
            on_progress(IndexingProgress::Error {
                source: "database".to_string(),
                error: e.to_string(),
            });
            return Vec::new();
        }

        let documents: Vec<(String, String)> = self.knowledge.pending_documents.drain().collect();
        let total = documents.len();
        let mut results = Vec::new();

        if let Some(ref db) = self.knowledge.db {
            for (i, (source, content)) in documents.into_iter().enumerate() {
                on_progress(IndexingProgress::Starting {
                    source: source.clone(),
                    total_documents: total,
                    current: i + 1,
                });

                match db.index_document(&source, &content) {
                    Ok(chunks) => {
                        let tokens = content.len() / 4;
                        let result = IndexingResult {
                            source: source.clone(),
                            chunks,
                            tokens,
                            was_cached: chunks == 0,
                        };
                        on_progress(IndexingProgress::Completed(result.clone()));
                        results.push(result);
                    }
                    Err(e) => {
                        on_progress(IndexingProgress::Error {
                            source: source.clone(),
                            error: e.to_string(),
                        });
                        self.knowledge.pending_documents.insert(source, content);
                    }
                }
            }
        }
        self.knowledge.changed();

        on_progress(IndexingProgress::AllComplete {
            results: results.clone(),
        });
        results
    }

    #[cfg(feature = "rag")]
    /// Get detailed information about a specific indexed document
    pub fn get_document_info(&mut self, source: &str) -> Option<DocumentStats> {
        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                if let Ok(Some((hash, chunks, tokens, indexed_at))) = db.get_source_info(source) {
                    return Some(DocumentStats {
                        source: source.to_string(),
                        chunk_count: chunks,
                        total_tokens: tokens,
                        content_hash: hash,
                        indexed_at,
                        is_pending: self.knowledge.pending_documents.contains_key(source),
                    });
                }
            }
        }
        // Check if it's pending
        if self.knowledge.pending_documents.contains_key(source) {
            return Some(DocumentStats {
                source: source.to_string(),
                chunk_count: 0,
                total_tokens: 0,
                content_hash: String::new(),
                indexed_at: String::new(),
                is_pending: true,
            });
        }
        None
    }

    #[cfg(feature = "rag")]
    /// Get statistics for all indexed documents
    pub fn get_all_document_stats(&mut self) -> Vec<DocumentStats> {
        let mut stats = Vec::new();

        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                if let Ok(sources) = db.list_indexed_sources() {
                    for (source, chunks, tokens, indexed_at) in sources {
                        stats.push(DocumentStats {
                            source: source.clone(),
                            chunk_count: chunks,
                            total_tokens: tokens,
                            content_hash: String::new(), // Not needed for listing
                            indexed_at,
                            is_pending: self.knowledge.pending_documents.contains_key(&source),
                        });
                    }
                }
            }
        }

        // Add pending documents that aren't indexed yet
        for source in self.knowledge.pending_documents.keys() {
            if !stats.iter().any(|s| &s.source == source) {
                stats.push(DocumentStats {
                    source: source.clone(),
                    chunk_count: 0,
                    total_tokens: 0,
                    content_hash: String::new(),
                    indexed_at: String::new(),
                    is_pending: true,
                });
            }
        }

        stats
    }

    #[cfg(feature = "rag")]
    /// Set the current user ID for RAG operations
    pub fn set_user_id(&mut self, user_id: &str) {
        if self.knowledge.user_id != user_id {
            self.forget_stored_message_ids();
        }
        self.knowledge.user_id = user_id.to_string();
    }

    #[cfg(feature = "rag")]
    /// Get the current user ID
    pub fn get_user_id(&self) -> &str {
        &self.knowledge.user_id
    }

    #[cfg(feature = "rag")]
    /// Get or create user in RAG database, returns global notes. If there are any,
    /// they are the ones that go in the prompt from now on.
    pub fn ensure_user(&mut self) -> AiResult<String> {
        let user = self.knowledge.user_id.clone();
        let user = self.knowledge.open()?.get_or_create_user(&user)?;
        if !user.global_notes.is_empty() {
            self.preferences.global_notes = user.global_notes.clone();
        }
        Ok(user.global_notes)
    }

    #[cfg(feature = "rag")]
    /// Check if RAG is initialized or can be initialized
    pub fn has_rag(&self) -> bool {
        self.knowledge.has_rag()
    }

    #[cfg(feature = "rag")]
    /// Check if RAG database is currently open
    pub fn is_rag_initialized(&self) -> bool {
        self.knowledge.db.is_some()
    }

    // === Accessors for the knowledge state ===
    //
    // These five replace five `pub` fields that Phase 5 moved into
    // `KnowledgeStore`: `rag_db`, `rag_config`, `user_id` (which already had
    // `get_user_id`/`set_user_id`), `is_indexing` and `last_knowledge_usage`.
    // Callers outside the crate change `assistant.rag_db` to
    // `assistant.rag_db()`; `docs/GUIDE.md:723` had been documenting the method
    // form since before one existed.

    #[cfg(feature = "rag")]
    /// The open RAG database, if there is one.
    ///
    /// `None` means no database is open *yet*: a path may still be set, in
    /// which case the next RAG operation opens it. Use `has_rag()` to ask the
    /// configured-or-not question and `is_rag_initialized()` for open-or-not.
    ///
    /// # Example
    /// ```no_run
    /// use ai_assistant::AiAssistant;
    /// use std::path::Path;
    ///
    /// let mut assistant = AiAssistant::new();
    /// assistant.init_rag(Path::new("./app_data/ai_rag.db")).unwrap();
    /// assert!(assistant.rag_db().is_some());
    /// ```
    pub fn rag_db(&self) -> Option<&RagDb> {
        self.knowledge.db.as_ref()
    }

    #[cfg(feature = "rag")]
    /// Mutable access to the open RAG database, if there is one.
    ///
    /// Kept because the field this replaces was `pub`, so callers could already
    /// take `&mut` to it. To *install* a database use `init_rag()` or
    /// `set_rag_path()`, which is what the field assignment was for.
    pub fn rag_db_mut(&mut self) -> Option<&mut RagDb> {
        self.knowledge.db.as_mut()
    }

    #[cfg(feature = "rag")]
    /// The RAG configuration in force.
    pub fn rag_config(&self) -> &RagConfig {
        &self.knowledge.config
    }

    #[cfg(feature = "rag")]
    /// Mutable access to the RAG configuration.
    ///
    /// This is how the HTTP servers apply a per-request RAG override, and it is
    /// the reason this accessor exists in `_mut` form rather than a setter per
    /// field: `RagConfig` has eight of them.
    pub fn rag_config_mut(&mut self) -> &mut RagConfig {
        &mut self.knowledge.config
    }

    #[cfg(feature = "rag")]
    /// True while background indexing is running.
    pub fn is_indexing(&self) -> bool {
        self.knowledge.is_indexing
    }

    #[cfg(feature = "rag")]
    /// Knowledge usage from the most recent RAG context build, if any.
    pub fn last_knowledge_usage(&self) -> Option<&KnowledgeUsage> {
        self.knowledge.last_usage.as_ref()
    }

    #[cfg(feature = "rag")]
    /// Index a document into the knowledge base (direct method)
    ///
    /// Note: Prefer using `register_knowledge_document()` for automatic
    /// management of document indexing.
    pub fn index_knowledge_document(&mut self, source: &str, content: &str) -> AiResult<usize> {
        let chunks = self.knowledge.open()?.index_document(source, content)?;
        self.knowledge.changed();
        Ok(chunks)
    }

    #[cfg(all(feature = "rag", feature = "distributed-network"))]
    /// Shares the knowledge with the cluster of `shared`, and answers also with what the
    /// other nodes share. Which documents are shared is up to `shared`; what changes from now
    /// on in the ones that are, changes in the cluster too.
    ///
    /// What the others share goes to the model with yours, each from its source: it was
    /// written by whoever has a node in the cluster.
    pub fn share_knowledge(
        &mut self,
        shared: std::sync::Arc<crate::shared_rag::SharedRag>,
    ) -> AiResult<usize> {
        self.knowledge.open()?;
        self.knowledge.shared = Some(shared);
        self.knowledge.share().map_err(crate::error::AiError::Other)
    }

    #[cfg(feature = "rag")]
    /// Clear all knowledge: what is in the database and what was registered.
    ///
    /// Returns `Err` if `append_only_mode` is enabled in `RagConfig`.
    pub fn clear_knowledge(&mut self) -> AiResult<()> {
        self.only_adds("clear", "*")?;
        if self.has_rag() {
            self.knowledge.open()?.clear_knowledge()?;
            self.knowledge.changed();
        }
        self.knowledge.pending_documents.clear();
        self.knowledge.registered_sources.clear();
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Get knowledge base statistics (chunk count, total tokens)
    pub fn get_knowledge_stats(&mut self) -> AiResult<(usize, usize)> {
        Ok(self.knowledge.open()?.get_knowledge_stats()?)
    }

    #[cfg(feature = "rag")]
    /// Build context using RAG retrieval based on the user's query
    ///
    /// This automatically processes any pending documents before searching.
    /// Also tracks which knowledge sources were used (accessible via `last_knowledge_usage`).
    ///
    /// Returns (knowledge_context, conversation_context) if RAG is enabled
    pub fn build_rag_context(&mut self, query: &str) -> (String, String) {
        crate::diag_debug!(
            "[rag-context] build_rag_context: query_len={} chars",
            query.len()
        );
        crate::safe_diag_trace!("[rag-context] query={:.300}", query);

        // Ensure RAG is initialized (lazy initialization if path was set)
        if !self.ensure_rag_initialized() {
            crate::diag_debug!("[rag-context] RAG not available, returning empty contexts");
            // RAG not available, return empty contexts
            return (String::new(), String::new());
        }

        // Process pending documents first
        if self.has_pending_documents() {
            let results = self.process_pending_documents();
            for (source, chunks) in results {
                if chunks > 0 {
                    log::info!("[AI RAG] Indexed '{}': {} chunks", source, chunks);
                } else {
                    log::debug!("[AI RAG] '{}' up-to-date (skipped)", source);
                }
            }
        }

        let mut knowledge_context = String::new();
        let mut conversation_context = String::new();
        self.knowledge.last_usage = None;

        // Calculate effective max tokens for knowledge
        // If dynamic context is enabled, use the available space; otherwise use configured max
        let effective_max_knowledge_tokens = if self.knowledge.config.dynamic_context_enabled {
            self.calculate_available_knowledge_tokens(query)
        } else {
            self.knowledge.config.max_knowledge_tokens
        };
        crate::diag_debug!(
            "[rag-context] effective_max_knowledge_tokens={}, dynamic={}",
            effective_max_knowledge_tokens,
            self.knowledge.config.dynamic_context_enabled
        );

        if let Some(ref db) = self.knowledge.db {
            // Knowledge RAG with caching
            if self.knowledge.config.knowledge_rag_enabled {
                // Check cache first (what the search depends on is in the key)
                let cache_key = format!(
                    "{}_{}_{}",
                    query, effective_max_knowledge_tokens, self.knowledge.config.top_k_chunks
                );
                let cached = self
                    .knowledge
                    .cache
                    .as_mut()
                    .and_then(|c| c.get(&cache_key));

                let chunks = if let Some(cached_chunks) = cached {
                    self.metrics.record_cache_hit();
                    cached_chunks
                } else {
                    self.metrics.record_cache_miss();
                    match db.search_knowledge(
                        query,
                        effective_max_knowledge_tokens,
                        self.knowledge.config.top_k_chunks,
                    ) {
                        Ok(search_chunks) => {
                            // Cache the result
                            if let Some(ref mut cache) = self.knowledge.cache {
                                cache.insert(cache_key, search_chunks.clone());
                            }
                            search_chunks
                        }
                        Err(e) => {
                            log::error!("[AI RAG] The search failed: {}", e);
                            Vec::new()
                        }
                    }
                };

                crate::diag_debug!(
                    "[rag-context] retrieved {} knowledge chunks, top_k={}",
                    chunks.len(),
                    self.knowledge.config.top_k_chunks
                );
                #[cfg(feature = "diagnostic-logging")]
                for (i, chunk) in chunks.iter().enumerate() {
                    crate::diag_trace!(
                        "[rag-context] chunk[{}]: source={}, section={}, tokens={}",
                        i,
                        chunk.source,
                        chunk.section,
                        chunk.token_count
                    );
                }

                #[cfg(feature = "distributed-network")]
                let chunks = match &self.knowledge.shared {
                    Some(shared) => {
                        let (theirs, _) = shared.search(query, &chunks, None);
                        with_what_others_share(chunks, theirs, effective_max_knowledge_tokens)
                    }
                    None => chunks,
                };

                // Record source access for metrics
                for chunk in &chunks {
                    self.metrics.record_source_access(&chunk.source);
                }

                // Track knowledge usage
                if !chunks.is_empty() {
                    let usage = KnowledgeUsage::from_chunks(query, &chunks);
                    self.knowledge.last_usage = Some(usage.clone());
                    self.knowledge.usage_history.insert(0, usage);
                    // Keep history limited to last 100 entries
                    if self.knowledge.usage_history.len() > 100 {
                        self.knowledge.usage_history.truncate(100);
                    }
                }

                knowledge_context = build_knowledge_context(&chunks);
            }

            // Knowledge Graph context — extracted to build_graph_context_string()
            // Graph is now added as a separate ContextItem via build_allocated_context()
            // to prevent double-counting and allow independent scoring.

            // Conversation RAG
            if self.knowledge.config.conversation_rag_enabled {
                let session_id = self
                    .current_session
                    .as_ref()
                    .map(|s| s.id.as_str())
                    .unwrap_or("default");

                // First try semantic search on archived messages
                if let Ok(messages) = db.search_conversation(
                    &self.knowledge.user_id,
                    session_id,
                    query,
                    self.knowledge.config.max_conversation_tokens / 2,
                    true, // exclude in-context messages
                ) {
                    if !messages.is_empty() {
                        conversation_context.push_str(&build_conversation_context(&messages));
                    }
                }

                // Also get recent archived messages for continuity
                if let Ok(recent) = db.get_recent_archived_messages(
                    &self.knowledge.user_id,
                    session_id,
                    self.knowledge.config.max_conversation_tokens / 2,
                ) {
                    if !recent.is_empty() {
                        let recent_context = build_conversation_context(&recent);
                        if !conversation_context.contains(&recent_context) {
                            conversation_context.push_str(&recent_context);
                        }
                    }
                }
            }
        }

        // Context overflow truncation: if knowledge exceeds budget, trim to fit
        let knowledge_tokens = crate::estimate_tokens(&knowledge_context);
        if knowledge_tokens > effective_max_knowledge_tokens && effective_max_knowledge_tokens > 0 {
            let ratio = effective_max_knowledge_tokens as f64 / knowledge_tokens as f64;
            let target_chars = (knowledge_context.len() as f64 * ratio * 0.95) as usize;
            if target_chars < knowledge_context.len() {
                // Truncate at a clean line boundary
                let truncated = crate::text_util::truncate_str(&knowledge_context, target_chars);
                // Fall back to the already-floored `truncated` length (not the raw
                // `target_chars`, which can be mid-char and panic `String::truncate`).
                let last_newline = truncated.rfind('\n').unwrap_or(truncated.len());
                knowledge_context.truncate(last_newline);
                knowledge_context.push_str("\n[... truncated to fit context window ...]\n");
                crate::diag_debug!(
                    "[rag-context] overflow truncation: {} -> {} tokens",
                    knowledge_tokens,
                    crate::estimate_tokens(&knowledge_context)
                );
            }
        }

        crate::diag_debug!(
            "[rag-context] result: knowledge={} chars, conversation={} chars",
            knowledge_context.len(),
            conversation_context.len()
        );
        crate::safe_diag_trace!(
            "[rag-context] knowledge_context_preview={:.500}",
            knowledge_context
        );

        (knowledge_context, conversation_context)
    }

    #[cfg(feature = "rag")]
    /// Build context with tracking and return usage information
    ///
    /// Similar to `build_rag_context`, but returns the knowledge usage tracking
    /// as a third element of the tuple.
    ///
    /// Returns (knowledge_context, conversation_context, knowledge_usage)
    pub fn build_rag_context_with_tracking(
        &mut self,
        query: &str,
    ) -> (String, String, Option<KnowledgeUsage>) {
        let (knowledge_context, conversation_context) = self.build_rag_context(query);
        let usage = self.knowledge.last_usage.clone();
        (knowledge_context, conversation_context, usage)
    }

    #[cfg(feature = "rag")]
    /// Get the last knowledge usage information
    ///
    /// This is updated after each call to `build_rag_context`.
    pub fn get_last_knowledge_usage(&self) -> Option<&KnowledgeUsage> {
        self.knowledge.last_usage.as_ref()
    }

    #[cfg(feature = "rag")]
    /// Get the knowledge usage history (most recent first)
    ///
    /// Limited to the last 100 entries.
    pub fn get_knowledge_usage_history(&self) -> &[KnowledgeUsage] {
        &self.knowledge.usage_history
    }

    #[cfg(feature = "rag")]
    /// Clear the knowledge usage history
    pub fn clear_knowledge_usage_history(&mut self) {
        self.knowledge.usage_history.clear();
        self.knowledge.last_usage = None;
    }

    #[cfg(feature = "rag")]
    /// Get a summary of knowledge sources most frequently used
    ///
    /// Returns a list of (source, usage_count) sorted by count descending.
    pub fn get_knowledge_source_frequency(&self) -> Vec<(String, usize)> {
        use std::collections::HashMap;

        let mut frequency: HashMap<String, usize> = HashMap::new();
        for usage in &self.knowledge.usage_history {
            for source in &usage.sources {
                *frequency.entry(source.source.clone()).or_default() += 1;
            }
        }

        let mut result: Vec<_> = frequency.into_iter().collect();
        result.sort_by_key(|e| std::cmp::Reverse(e.1));
        result
    }

    #[cfg(feature = "rag")]
    /// Build RAG context filtering by specific knowledge sources
    ///
    /// Only retrieves chunks from the specified sources.
    /// Useful when the user has selected specific knowledge documents to use.
    ///
    /// Returns (knowledge_context, conversation_context, knowledge_usage)
    pub fn build_rag_context_filtered(
        &mut self,
        query: &str,
        sources: &[String],
    ) -> (String, String, Option<KnowledgeUsage>) {
        // Ensure RAG is initialized (lazy initialization if path was set)
        if !self.ensure_rag_initialized() {
            return (String::new(), String::new(), None);
        }

        // Process pending documents first
        if self.has_pending_documents() {
            let results = self.process_pending_documents();
            for (source, chunks) in results {
                if chunks > 0 {
                    log::info!("[AI RAG] Indexed '{}': {} chunks", source, chunks);
                } else {
                    log::debug!("[AI RAG] '{}' up-to-date (skipped)", source);
                }
            }
        }

        let mut knowledge_context = String::new();
        let mut conversation_context = String::new();
        self.knowledge.last_usage = None;

        // Calculate effective max tokens for knowledge (dynamic or fixed)
        let effective_max_knowledge_tokens = if self.knowledge.config.dynamic_context_enabled {
            self.calculate_available_knowledge_tokens(query)
        } else {
            self.knowledge.config.max_knowledge_tokens
        };

        if let Some(ref db) = self.knowledge.db {
            // Knowledge RAG with source filtering
            if self.knowledge.config.knowledge_rag_enabled && !sources.is_empty() {
                // No caching for filtered searches (cache key would need to include sources)
                self.metrics.record_cache_miss();

                if let Ok(chunks) = db.search_knowledge_filtered(
                    query,
                    sources,
                    effective_max_knowledge_tokens,
                    self.knowledge.config.top_k_chunks,
                ) {
                    // Record source access for metrics
                    for chunk in &chunks {
                        self.metrics.record_source_access(&chunk.source);
                    }

                    // Track knowledge usage
                    if !chunks.is_empty() {
                        let usage = KnowledgeUsage::from_chunks(query, &chunks);
                        self.knowledge.last_usage = Some(usage.clone());
                        self.knowledge.usage_history.insert(0, usage);
                        if self.knowledge.usage_history.len() > 100 {
                            self.knowledge.usage_history.truncate(100);
                        }
                    }

                    knowledge_context = build_knowledge_context(&chunks);
                }
            }

            // Conversation RAG (same as regular build_rag_context)
            if self.knowledge.config.conversation_rag_enabled {
                let session_id = self
                    .current_session
                    .as_ref()
                    .map(|s| s.id.as_str())
                    .unwrap_or("default");

                if let Ok(messages) = db.search_conversation(
                    &self.knowledge.user_id,
                    session_id,
                    query,
                    self.knowledge.config.max_conversation_tokens / 2,
                    true,
                ) {
                    if !messages.is_empty() {
                        conversation_context.push_str(&build_conversation_context(&messages));
                    }
                }

                if let Ok(recent) = db.get_recent_archived_messages(
                    &self.knowledge.user_id,
                    session_id,
                    self.knowledge.config.max_conversation_tokens / 2,
                ) {
                    if !recent.is_empty() {
                        let recent_context = build_conversation_context(&recent);
                        if !conversation_context.contains(&recent_context) {
                            conversation_context.push_str(&recent_context);
                        }
                    }
                }
            }
        }

        let usage = self.knowledge.last_usage.clone();
        (knowledge_context, conversation_context, usage)
    }

    #[cfg(feature = "rag")]
    /// Get all available knowledge sources
    ///
    /// Returns a list of all document sources in the knowledge base.
    pub fn get_all_knowledge_sources(&self) -> Vec<String> {
        if let Some(ref db) = self.knowledge.db {
            db.get_knowledge_sources().unwrap_or_default()
        } else {
            self.knowledge.registered_sources.clone()
        }
    }

    #[cfg(feature = "rag")]
    /// Get knowledge source statistics for UI display
    ///
    /// Returns stats (source_name, chunk_count, token_count) for each source.
    pub fn get_knowledge_source_stats(&self) -> Vec<(String, usize, usize)> {
        if let Some(ref db) = self.knowledge.db {
            let sources = db.get_knowledge_sources().unwrap_or_default();
            let mut stats = Vec::new();
            for source in sources {
                if let Ok(Some((_, chunk_count, token_count, _))) = db.get_source_info(&source) {
                    stats.push((source, chunk_count, token_count));
                }
            }
            return stats;
        }
        Vec::new()
    }

    #[cfg(feature = "rag")]
    /// Whose messages and notes are read and written.
    fn rag_user_and_session(&self) -> (String, String) {
        let session = self.current_session.as_ref();
        let session = session.map_or("default", |s| s.id.as_str());
        (self.knowledge.user_id.clone(), session.to_string())
    }

    #[cfg(feature = "rag")]
    /// Store a message in the RAG database
    pub fn store_message_in_rag(&mut self, msg: &ChatMessage, in_context: bool) -> AiResult<()> {
        let (user, session) = self.rag_user_and_session();
        let db = self.knowledge.open()?;
        let id = db.store_message(&user, &session, msg, in_context)?;
        if in_context {
            self.knowledge.message_ids.push(id);
        }
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Archive old messages from context to RAG storage
    /// This marks messages as out-of-context but keeps them searchable
    pub fn archive_messages_to_rag(&mut self, count: usize) -> AiResult<()> {
        let Some(oldest) = self.knowledge.message_ids.get(..count) else {
            return Ok(());
        };
        let oldest = oldest.to_vec();
        let (user, session) = self.rag_user_and_session();
        let db = self.knowledge.open()?;
        db.mark_messages_out_of_context(&user, &session, &oldest)?;
        self.knowledge.message_ids.drain(..count);
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Get conversation stats from RAG database
    pub fn get_conversation_rag_stats(&mut self) -> AiResult<(usize, usize, usize)> {
        let (user, session) = self.rag_user_and_session();
        Ok(self
            .knowledge
            .open()?
            .get_conversation_stats(&user, &session)?)
    }

    #[cfg(feature = "rag")]
    /// Enable or disable knowledge RAG, returning whether the change was successful
    pub fn set_knowledge_rag_enabled(&mut self, enabled: bool) -> bool {
        if self.ensure_rag_initialized() {
            self.knowledge.config.knowledge_rag_enabled = enabled;
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rag")]
    /// Enable or disable conversation RAG, returning whether the change was successful
    pub fn set_conversation_rag_enabled(&mut self, enabled: bool) -> bool {
        if self.ensure_rag_initialized() {
            self.knowledge.config.conversation_rag_enabled = enabled;
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rag")]
    /// Enable or disable auto-storage of messages in RAG
    /// When enabled, messages are automatically indexed as they are sent/received
    pub fn set_auto_store_messages(&mut self, enabled: bool) -> bool {
        if self.ensure_rag_initialized() {
            self.knowledge.config.auto_store_messages = enabled;
            true
        } else {
            false
        }
    }

    #[cfg(feature = "rag")]
    /// Check if auto-store messages is enabled
    pub fn is_auto_store_messages_enabled(&self) -> bool {
        self.knowledge.config.auto_store_messages
    }

    #[cfg(feature = "rag")]
    /// Check if enabling RAG would help with context overflow
    /// Returns (can_help_with_knowledge, can_help_with_conversation)
    pub fn can_rag_help_with_context(&self) -> (bool, bool) {
        let has_rag = self.knowledge.db.is_some() || self.knowledge.db_path.is_some();
        let can_knowledge = has_rag && !self.knowledge.config.knowledge_rag_enabled;
        let can_conversation = has_rag && !self.knowledge.config.conversation_rag_enabled;
        (can_knowledge, can_conversation)
    }

    #[cfg(feature = "rag")]
    /// Estimate context savings if RAG were enabled
    /// Returns estimated tokens that would be saved
    pub fn estimate_rag_savings(&self, current_knowledge: &str) -> usize {
        let mut savings = 0;

        if !self.knowledge.config.knowledge_rag_enabled {
            // Full knowledge vs RAG-retrieved subset
            let full_tokens = estimate_tokens(current_knowledge);
            let rag_tokens = self.knowledge.config.max_knowledge_tokens;
            if full_tokens > rag_tokens {
                savings += full_tokens - rag_tokens;
            }
        }

        if !self.knowledge.config.conversation_rag_enabled && self.conversation.len() > 4 {
            // Estimate savings from archiving old messages
            let archive_count = self.conversation.len().saturating_sub(4);
            let archive_tokens: usize = self.conversation[..archive_count]
                .iter()
                .map(|m| estimate_tokens(&m.content))
                .sum();
            let rag_retrieval_tokens = self.knowledge.config.max_conversation_tokens;
            if archive_tokens > rag_retrieval_tokens {
                savings += archive_tokens - rag_retrieval_tokens;
            }
        }

        savings
    }

    #[cfg(feature = "rag")]
    /// Get notes for a specific knowledge source/guide
    pub fn get_knowledge_notes(&mut self, source: &str) -> Option<String> {
        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                return db
                    .get_knowledge_notes(&self.knowledge.user_id, source)
                    .ok()
                    .flatten();
            }
        }
        None
    }

    #[cfg(feature = "rag")]
    /// Set notes for a specific knowledge source/guide
    pub fn set_knowledge_notes(&mut self, source: &str, notes: &str) -> AiResult<()> {
        let user = self.knowledge.user_id.clone();
        let db = self.knowledge.open()?;
        if notes.is_empty() {
            db.delete_knowledge_notes(&user, source)?;
        } else {
            db.set_knowledge_notes(&user, source, notes)?;
        }
        Ok(())
    }

    #[cfg(feature = "rag")]
    /// Get all knowledge sources (guides) that have been indexed
    ///
    /// Returns both registered sources and any additional indexed sources from database.
    pub fn get_knowledge_sources(&mut self) -> Vec<String> {
        let mut sources = self.knowledge.registered_sources.clone();

        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                if let Ok(db_sources) = db.get_knowledge_sources() {
                    for s in db_sources {
                        if !sources.contains(&s) {
                            sources.push(s);
                        }
                    }
                }
            }
        }
        sources
    }

    #[cfg(feature = "rag")]
    /// Build combined knowledge notes string from all sources with notes
    pub fn build_knowledge_notes_context(&mut self) -> String {
        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                if let Ok(all_notes) = db.get_all_knowledge_notes(&self.knowledge.user_id) {
                    if all_notes.is_empty() {
                        return String::new();
                    }

                    let mut context = String::new();
                    for (source, notes) in all_notes {
                        context.push_str(&format!("Notes for '{}':\n{}\n\n", source, notes));
                    }
                    return context;
                }
            }
        }
        String::new()
    }

    // === RAG Global Notes (stored in database per user) ===

    #[cfg(feature = "rag")]
    /// Get global notes from RAG database for current user
    pub fn get_rag_global_notes(&mut self) -> String {
        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                return db
                    .get_user_global_notes(&self.knowledge.user_id)
                    .unwrap_or_default();
            }
        }
        String::new()
    }

    #[cfg(feature = "rag")]
    /// Save the notes of the current user in the RAG database and use them: they go
    /// in the prompt of every message, as with
    /// [`set_global_notes`](Self::set_global_notes). In another session,
    /// [`ensure_user`](Self::ensure_user) brings them back. Without a database it is
    /// an error, and nothing changes.
    pub fn set_rag_global_notes(&mut self, notes: &str) -> AiResult<()> {
        let user = self.knowledge.user_id.clone();
        self.knowledge.open()?.set_user_global_notes(&user, notes)?;
        self.preferences.global_notes = notes.to_string();
        Ok(())
    }

    // === RAG Session Notes (stored in database per user) ===

    #[cfg(feature = "rag")]
    /// Get session notes from RAG database for current user and session
    pub fn get_rag_session_notes(&mut self) -> String {
        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                let session_id = self
                    .current_session
                    .as_ref()
                    .map(|s| s.id.as_str())
                    .unwrap_or("default");
                return db
                    .get_session_notes(&self.knowledge.user_id, session_id)
                    .ok()
                    .flatten()
                    .unwrap_or_default();
            }
        }
        String::new()
    }

    #[cfg(feature = "rag")]
    /// Set session notes in RAG database for current user and session
    pub fn set_rag_session_notes(&mut self, notes: &str) -> AiResult<()> {
        let (user, session) = self.rag_user_and_session();
        let db = self.knowledge.open()?;
        if notes.is_empty() {
            db.delete_session_notes(&user, &session)?;
        } else {
            db.set_session_notes(&user, &session, notes)?;
        }
        Ok(())
    }

    // === Knowledge Base Export/Import ===

    #[cfg(feature = "rag")]
    /// Export the knowledge base to a file
    ///
    /// Exports all indexed documents and their chunks to a JSON file that can
    /// be imported later or shared between installations.
    pub fn export_knowledge_to_file(&mut self, path: &std::path::Path) -> AiResult<()> {
        Ok(self.knowledge.open()?.export_knowledge_to_file(path)?)
    }

    #[cfg(feature = "rag")]
    /// Import knowledge base from a file
    ///
    /// # Arguments
    /// * `path` - Path to the JSON export file
    /// * `replace` - If true, clears existing knowledge first. If false, merges.
    ///
    /// Returns the number of chunks imported.
    pub fn import_knowledge_from_file(
        &mut self,
        path: &std::path::Path,
        replace: bool,
    ) -> AiResult<usize> {
        if replace {
            self.only_adds("import over", "*")?;
        }
        let db = self.knowledge.open()?;
        let chunks = db.import_knowledge_from_file(path, replace)?;
        self.knowledge.changed();
        Ok(chunks)
    }

    #[cfg(feature = "rag")]
    /// Export knowledge base to a serializable format
    ///
    /// Use this when you need to handle the export data programmatically
    /// rather than writing directly to a file.
    pub fn export_knowledge(&mut self) -> Option<crate::rag::KnowledgeExport> {
        if self.ensure_rag_initialized() {
            if let Some(ref db) = self.knowledge.db {
                return db.export_knowledge().ok();
            }
        }
        None
    }

    #[cfg(feature = "rag")]
    /// Import knowledge from a serializable format
    ///
    /// # Arguments
    /// * `data` - The knowledge export data
    /// * `replace` - If true, clears existing knowledge first. If false, merges.
    pub fn import_knowledge(
        &mut self,
        data: &crate::rag::KnowledgeExport,
        replace: bool,
    ) -> AiResult<usize> {
        if replace {
            self.only_adds("import over", "*")?;
        }
        let chunks = self.knowledge.open()?.import_knowledge(data, replace)?;
        self.knowledge.changed();
        Ok(chunks)
    }

    // =========================================================================
    // KPKG -> Knowledge Layer Bridge (v4 roadmap item 8.1)
    // =========================================================================

    /// Extract named entities from text content.
    ///
    /// Identifies capitalized proper nouns and quoted terms that are not at the
    /// start of a sentence. Returns a deduplicated list of entity names.
    #[cfg(all(feature = "rag", feature = "multi-agent"))]
    pub fn extract_entities_from_text(text: &str) -> Vec<String> {
        let mut entities = Vec::new();
        let mut seen = std::collections::HashSet::new();

        // Common words that should not be treated as entities even when capitalized
        let stop_words: std::collections::HashSet<&str> = [
            "The", "This", "That", "These", "Those", "It", "Its", "They", "Their", "He", "She",
            "His", "Her", "We", "Our", "You", "Your", "My", "I", "A", "An", "And", "Or", "But",
            "Not", "No", "If", "When", "Where", "How", "What", "Who", "Which", "Why", "Is", "Are",
            "Was", "Were", "Be", "Been", "Being", "Have", "Has", "Had", "Do", "Does", "Did",
            "Will", "Would", "Could", "Should", "May", "Might", "Can", "Shall", "For", "From",
            "With", "About", "Into", "Through", "During", "Before", "After", "Above", "Below",
            "To", "Of", "In", "On", "At", "By", "As", "So", "Then", "Than", "Also", "Just", "Only",
            "Each", "Every", "All", "Any", "Both", "Few", "More", "Most", "Other", "Some", "Such",
            "Very", "Much", "Many", "Here", "There", "Now", "Still", "Already", "El", "La", "Los",
            "Las", "Un", "Una", "De", "En", "Por", "Para", "Con", "Sin", "Sobre", "Entre", "Es",
            "Son", "Fue", "Era",
        ]
        .iter()
        .copied()
        .collect();

        // Extract quoted terms (single and double quotes)
        for cap in text.split('"').enumerate() {
            // Odd indices are inside quotes
            if cap.0 % 2 == 1 {
                let term = cap.1.trim();
                if !term.is_empty() && term.len() <= 80 {
                    let key = term.to_lowercase();
                    if !seen.contains(&key) {
                        seen.insert(key);
                        entities.push(term.to_string());
                    }
                }
            }
        }

        // Split into sentences and extract capitalized words not at sentence start
        let sentences: Vec<&str> = text
            .split(|c: char| c == '.' || c == '!' || c == '?' || c == '\n')
            .filter(|s| !s.trim().is_empty())
            .collect();

        for sentence in &sentences {
            let trimmed = sentence.trim();
            let words: Vec<&str> = trimmed.split_whitespace().collect();

            // Skip the first word (it's capitalized because it starts the sentence)
            for (idx, word) in words.iter().enumerate() {
                // Strip trailing punctuation for analysis
                let clean: String = word
                    .chars()
                    .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '\'')
                    .collect();

                if clean.is_empty() {
                    continue;
                }

                let first_char = clean.chars().next().unwrap_or('a');

                // Check if it starts with uppercase and is not at the very start of the sentence
                if idx > 0 && first_char.is_uppercase() && clean.len() >= 2 {
                    // Skip common stop words
                    if stop_words.contains(clean.as_str()) {
                        continue;
                    }

                    // Check it's not ALL uppercase (likely an acronym like "API" or "USA")
                    // — we still include those as entities
                    let key = clean.to_lowercase();
                    if !seen.contains(&key) {
                        seen.insert(key);
                        entities.push(clean);
                    }
                }
            }
        }

        entities
    }

    /// Load a .kpkg encrypted knowledge package and bridge its contents into
    /// the multi-layer knowledge graph.
    ///
    /// This method:
    /// 1. Reads and decrypts the kpkg file using `KpkgReader`
    /// 2. Extracts the manifest metadata (title, description, system_prompt, persona)
    /// 3. Parses document content for named entities (capitalized proper nouns, quoted terms)
    /// 4. Creates `LayeredEntity` entries on the Knowledge layer
    /// 5. Inserts entities into the `MultiLayerGraph` (if present)
    /// 6. Injects manifest system_prompt / persona into the assistant's system prompt
    /// 7. Returns the number of entities extracted
    ///
    /// # Errors
    ///
    /// Returns `AiError` if the kpkg file cannot be read, decrypted, or parsed.
    ///
    /// # Feature gates
    ///
    /// Requires both `rag` (for kpkg support) and `multi-agent` (for MultiLayerGraph).
    #[cfg(all(feature = "rag", feature = "multi-agent"))]
    pub fn load_kpkg_to_graph(&mut self, kpkg_path: &str) -> Result<usize, crate::error::AiError> {
        use crate::encrypted_knowledge::{AppKeyProvider, KpkgReader};
        use crate::multi_layer_graph::{ConfidenceLevel, GraphLayer, LayerConfig, LayeredEntity};
        use std::time::{SystemTime, UNIX_EPOCH};

        // 1. Read the kpkg file from disk
        let data = std::fs::read(kpkg_path).map_err(|e| {
            crate::error::AiError::Io(crate::error::IoError {
                operation: "read_kpkg".to_string(),
                path: Some(kpkg_path.to_string()),
                reason: format!("Failed to read kpkg file: {}", e),
            })
        })?;

        // 2. Decrypt and extract documents + manifest
        let reader = KpkgReader::<AppKeyProvider>::with_app_key();
        let (documents, manifest) = reader.read_with_manifest(&data).map_err(|e| {
            crate::error::AiError::Other(format!("Failed to decrypt kpkg '{}': {}", kpkg_path, e))
        })?;

        // 3. Extract entities from all document content
        let mut all_content = String::new();
        for doc in &documents {
            all_content.push_str(&doc.content);
            all_content.push('\n');
        }

        // Also include manifest metadata in entity extraction
        if !manifest.name.is_empty() {
            all_content.push_str(&manifest.name);
            all_content.push('\n');
        }
        if !manifest.description.is_empty() {
            all_content.push_str(&manifest.description);
            all_content.push('\n');
        }

        let entity_names = Self::extract_entities_from_text(&all_content);
        let entity_count = entity_names.len();

        // 4. Create LayeredEntity entries and insert into graph
        if let Some(ref mut graph) = self.graph {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            // Ensure the knowledge custom layer exists
            let layer_name = "kpkg_knowledge";
            let layer = graph.add_custom_layer(layer_name);
            // A layer of one's own is worth 0 unless told otherwise, and with it
            // what was read here reached the model with a confidence of 0 %.
            if graph.get_layer_config(&layer).is_none() {
                let config = LayerConfig {
                    priority: GraphLayer::Knowledge.priority(),
                    ..LayerConfig::default()
                };
                graph.configure_layer(layer, config);
            }

            for name in &entity_names {
                let entity = LayeredEntity {
                    name: name.clone(),
                    entity_type: "KpkgEntity".to_string(),
                    layer: GraphLayer::Knowledge,
                    confidence: ConfidenceLevel::Verified,
                    source: kpkg_path.to_string(),
                    timestamp: now,
                    ttl_seconds: None,
                };
                // Ignore errors from duplicate entities or full layers
                let _ = graph.add_to_custom_layer(layer_name, entity);
            }
        }

        // 5. Inject manifest system_prompt and persona into assistant context
        let mut injected_parts = Vec::new();

        if let Some(ref system_prompt) = manifest.system_prompt {
            if !system_prompt.is_empty() {
                injected_parts.push(format!("[KPKG System Prompt]: {}", system_prompt));
            }
        }

        if let Some(ref persona) = manifest.persona {
            if !persona.is_empty() {
                injected_parts.push(format!("[KPKG Persona]: {}", persona));
            }
        }

        // Inject examples as context hints
        if !manifest.examples.is_empty() {
            let mut examples_text = String::from("[KPKG Examples]:");
            for (i, example) in manifest.examples.iter().enumerate() {
                examples_text.push_str(&format!(
                    "\n  Example {}: Input: {} -> Output: {}",
                    i + 1,
                    example.input,
                    example.output
                ));
            }
            injected_parts.push(examples_text);
        }

        if !injected_parts.is_empty() {
            let injection = injected_parts.join("\n");
            if self.system_prompt_base.is_empty() {
                self.system_prompt_base = injection;
            } else {
                self.system_prompt_base
                    .push_str(&format!("\n\n{}", injection));
            }
        }

        Ok(entity_count)
    }
}

#[cfg(all(test, feature = "rag"))]
mod tests {
    use super::*;

    /// An assistant with its knowledge in memory.
    fn with_knowledge() -> AiAssistant {
        let mut ai = AiAssistant::new();
        ai.init_rag(Path::new(":memory:")).unwrap();
        ai.set_knowledge_rag_enabled(true);
        ai
    }

    /// One with its knowledge in a file, which another connection can open.
    fn in_a_file(name: &str) -> (AiAssistant, std::path::PathBuf) {
        let file = format!("ai_assistant_{name}_{}.db", std::process::id());
        let path = std::env::temp_dir().join(file);
        let _ = std::fs::remove_file(&path);
        let mut ai = AiAssistant::new();
        ai.set_rag_path(&path);
        (ai, path)
    }

    const TEA: &str =
        "# Tea\nThe kettle whistles when the water boils.\n\n# Cups\nCups are on the shelf.";
    const RAIN: &str = "# Rain\nThe umbrella is behind the door.";

    #[test]
    fn a_registered_document_is_found_until_it_is_deleted() {
        let mut ai = with_knowledge();
        ai.register_knowledge_document("tea", TEA);
        ai.register_documents(vec![DocumentInfo::new("rain", RAIN)]);
        assert_eq!(ai.pending_document_count(), 2);
        assert!(ai.get_document_info("tea").unwrap().is_pending);

        // To ask is to index what was waiting
        let (found, _, usage) = ai.build_rag_context_with_tracking("kettle whistles");
        assert!(found.contains("water boils"), "{found}");
        assert_eq!(usage.unwrap().sources[0].source, "tea");
        assert!(!ai.has_pending_documents());
        assert_eq!(ai.get_all_document_stats().len(), 2);
        assert!(ai.get_document_info("tea").unwrap().chunk_count > 0);

        // The same question, which had its answer kept
        ai.delete_knowledge_document("tea").unwrap();
        assert_eq!(ai.build_rag_context("kettle whistles").0, "");
        assert!(ai.get_document_info("tea").is_none());
        assert_eq!(ai.get_knowledge_sources(), ["rain"]);
        assert_eq!(
            ai.get_knowledge_source_frequency(),
            [("tea".to_string(), 1)]
        );
        ai.clear_knowledge_usage_history();
        assert!(ai.get_knowledge_usage_history().is_empty());
    }

    #[test]
    fn a_question_asked_before_the_document_came_finds_it_after() {
        let mut ai = with_knowledge();
        assert_eq!(ai.build_rag_context("umbrella").0, "");
        ai.index_knowledge_document("rain", RAIN).unwrap();
        assert!(ai
            .build_rag_context("umbrella")
            .0
            .contains("behind the door"));
    }

    #[test]
    fn only_the_sources_that_are_asked_for_are_looked_at() {
        let mut ai = with_knowledge();
        ai.register_knowledge_document("tea", TEA);
        ai.register_knowledge_document("other", "# Other\nAnother kettle, of copper.");
        let only = ["other".to_string()];
        let (found, _, _) = ai.build_rag_context_filtered("kettle", &only);
        assert!(
            found.contains("copper") && !found.contains("boils"),
            "{found}"
        );
        assert_eq!(ai.build_rag_context_filtered("kettle", &[]).0, "");
    }

    #[test]
    fn what_can_only_grow_is_not_deleted_nor_cleared_nor_replaced() {
        let mut ai = with_knowledge();
        ai.index_knowledge_document("tea", TEA).unwrap();
        let copy = ai.export_knowledge().unwrap();
        ai.set_append_only_mode(true);
        assert!(ai.is_append_only_mode());
        for refused in [
            ai.unregister_knowledge_document("tea"),
            ai.delete_knowledge_document("tea"),
            ai.clear_knowledge(),
            ai.import_knowledge(&copy, true).map(|_| ()),
        ] {
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("append-only"), "{why}");
        }
        assert!(ai.get_knowledge_stats().unwrap().0 > 0);
        assert!(ai.import_knowledge(&copy, false).is_ok());

        ai.set_append_only_mode(false);
        ai.clear_knowledge().unwrap();
        assert_eq!(ai.get_knowledge_stats().unwrap(), (0, 0));
        assert!(ai.get_registered_sources().is_empty());
    }

    #[test]
    fn without_a_database_nothing_is_said_to_be_saved() {
        let mut ai = AiAssistant::new();
        let nowhere = std::env::temp_dir().join("ai_assistant_no_such_export.json");
        let message = ChatMessage::user("hello");
        for (what, result) in [
            ("index", ai.index_knowledge_document("a", "b").map(|_| ())),
            ("notes", ai.set_knowledge_notes("a", "b")),
            ("session notes", ai.set_rag_session_notes("a")),
            ("global notes", ai.set_rag_global_notes("a")),
            ("message", ai.store_message_in_rag(&message, true)),
            ("export", ai.export_knowledge_to_file(&nowhere)),
            ("user", ai.ensure_user().map(|_| ())),
            ("stats", ai.get_knowledge_stats().map(|_| ())),
        ] {
            assert!(result.is_err(), "{what}");
        }
        // What waits needs no database to stop waiting
        ai.register_knowledge_document("a", "b");
        ai.delete_knowledge_document("a").unwrap();
        assert!(!ai.has_pending_documents());
    }

    #[test]
    fn a_document_that_cannot_be_indexed_goes_on_waiting() {
        let (mut ai, path) = in_a_file("goes_on_waiting");
        ai.set_knowledge_rag_enabled(true);
        let refuse = "CREATE TRIGGER full BEFORE INSERT ON knowledge_sources
            BEGIN SELECT RAISE(ABORT, 'full'); END";
        rusqlite::Connection::open(&path)
            .and_then(|db| db.execute_batch(refuse))
            .unwrap();
        ai.register_knowledge_document("tea", TEA);

        assert!(ai.process_pending_documents().is_empty());
        assert_eq!(ai.pending_document_count(), 1);

        let mut errors = 0;
        let done = ai.process_with_callback(|step| {
            errors += usize::from(matches!(step, IndexingProgress::Error { .. }));
        });
        assert_eq!((done.len(), errors), (0, 1));
        assert_eq!(ai.pending_document_count(), 1);

        ai.start_background_indexing();
        assert_eq!(ai.pending_document_count(), 0);
        while ai.is_indexing() {
            ai.poll_indexing();
            thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(ai.pending_document_count(), 1);
        drop(ai);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn indexing_in_the_background_tells_each_step() {
        let (mut ai, path) = in_a_file("in_the_background");
        ai.set_knowledge_rag_enabled(true);
        assert_eq!(ai.build_rag_context("umbrella").0, "");
        ai.register_knowledge_document("tea", TEA);
        ai.register_knowledge_document("rain", RAIN);
        ai.start_background_indexing();
        let (mut started, mut all) = (Vec::new(), Vec::new());
        while ai.is_indexing() {
            match ai.poll_indexing() {
                Some(IndexingProgress::Starting { source, .. }) => started.push(source),
                Some(IndexingProgress::AllComplete { results }) => all = results,
                Some(_) => {}
                None => thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
        started.sort();
        assert_eq!(started, ["rain", "tea"]);
        assert!(all.len() == 2 && all.iter().all(|r| r.chunks > 0 && !r.was_cached));
        assert!(!ai.has_pending_documents());
        assert!(ai
            .build_rag_context("umbrella")
            .0
            .contains("behind the door"));
        drop(ai);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_notes_are_of_one_user_and_an_empty_one_deletes_them() {
        let mut ai = with_knowledge();
        ai.set_user_id("ana");
        ai.set_rag_global_notes("likes tea").unwrap();
        ai.set_rag_session_notes("about cups").unwrap();
        ai.set_knowledge_notes("tea", "only the kettle").unwrap();
        assert_eq!(ai.ensure_user().unwrap(), "likes tea");
        assert_eq!(ai.get_rag_session_notes(), "about cups");
        assert_eq!(ai.get_knowledge_notes("tea").unwrap(), "only the kettle");
        let context = ai.build_knowledge_notes_context();
        assert_eq!(context, "Notes for 'tea':\nonly the kettle\n\n");

        ai.set_user_id("luis");
        assert_eq!(ai.get_rag_global_notes(), "");
        assert_eq!(ai.get_knowledge_notes("tea"), None);

        ai.set_user_id("ana");
        ai.set_rag_session_notes("").unwrap();
        ai.set_knowledge_notes("tea", "").unwrap();
        assert_eq!(ai.get_rag_session_notes(), "");
        assert_eq!(ai.build_knowledge_notes_context(), "");
    }

    #[test]
    fn a_copy_brings_the_whole_document_to_another_assistant() {
        let mut ai = with_knowledge();
        let long = "The kettle whistles when the water boils. ".repeat(200);
        let content = format!("# One\n{long}\n# Two\n{long}\n# Three\nCopper.");
        let chunks = ai.index_knowledge_document("tea", &content).unwrap();
        assert!(chunks > 1, "{chunks}");
        let file = format!("ai_assistant_copy_{}.json", std::process::id());
        let file = std::env::temp_dir().join(file);
        ai.export_knowledge_to_file(&file).unwrap();

        let mut other = with_knowledge();
        other.index_knowledge_document("rain", RAIN).unwrap();
        assert_eq!(other.build_rag_context("copper").0, "");
        let imported = other.import_knowledge_from_file(&file, false).unwrap();
        assert_eq!(imported, chunks);
        assert!(other.build_rag_context("copper").0.contains("Copper"));
        assert_eq!(other.get_all_document_stats().len(), 2);
        // What is already there is not brought twice
        assert_eq!(other.import_knowledge_from_file(&file, false).unwrap(), 0);
        assert_eq!(
            other.import_knowledge_from_file(&file, true).unwrap(),
            chunks
        );
        assert_eq!(other.get_all_knowledge_sources(), ["tea"]);
        let _ = std::fs::remove_file(&file);
    }

    #[cfg(feature = "distributed-network")]
    #[test]
    fn an_answer_has_what_another_machine_shares() {
        use crate::distributed_network::tests::{a_cluster, eventually};
        use crate::{DistributedRagConfig, DocumentScope, SharedRag};
        let (nodes, _dirs) = a_cluster([|c| c, |c| c]);
        let [a, b] = nodes.map(std::sync::Arc::new);
        a.connect(b.local_addr()).unwrap();
        eventually("each has the other", || b.peer_count() == 1);
        let start = |node, scope| {
            let config = DistributedRagConfig::default()
                .with_enabled(true)
                .with_default_scope(scope);
            SharedRag::start(node, config, None).unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let assistant = |name: &str| {
            let mut ai = AiAssistant::new();
            ai.set_rag_path(&dir.path().join(name));
            ai.rag_config_mut().knowledge_rag_enabled = true;
            ai
        };
        let (mut ours, mut theirs) = (assistant("a.db"), assistant("b.db"));
        theirs
            .share_knowledge(start(b, DocumentScope::Shared))
            .unwrap();
        // After sharing: what is added is shared too
        let text = "# Pump\n\nThe pump needs oil every ninety days.\n";
        theirs.index_knowledge_document("manual", text).unwrap();
        ours.index_knowledge_document("mine", "# Mine\n\nMy pump is green.\n")
            .unwrap();
        ours.share_knowledge(start(a, DocumentScope::Private))
            .unwrap();
        let (context, _) = ours.build_rag_context("pump oil green");
        assert!(context.contains("ninety days"), "{context}");
        assert!(context.contains("My pump is green"), "{context}");
        // And what is private stays at home
        let (context, _) = theirs.build_rag_context("pump oil green");
        assert!(!context.contains("green"), "{context}");
    }

    #[cfg(feature = "distributed-network")]
    #[test]
    fn what_others_share_takes_turns_and_has_no_more_room() {
        let ours = |n: i64| crate::rag::KnowledgeChunk {
            id: n,
            source: "ours".to_string(),
            section: String::new(),
            content: format!("o{n}"),
            token_count: 4,
        };
        let theirs = |n: usize| crate::distributed_rag::SharedChunkMeta {
            chunk_hash: n.to_string(),
            source: "theirs".to_string(),
            document_id: String::new(),
            owner_node: String::new(),
            content: format!("t{n}"),
            section: String::new(),
            base_score: 0.0,
            tokens: 1_000_000,
            ttl_secs: 0,
            created_at: 0,
        };
        let one = crate::estimate_tokens("t1");
        let all = with_what_others_share(vec![ours(1), ours(2), ours(3)], vec![theirs(1)], 8 + one);
        let texts: Vec<&str> = all.iter().map(|c| c.content.as_str()).collect();
        assert_eq!(texts, ["o1", "t1", "o2"]);
    }
}
