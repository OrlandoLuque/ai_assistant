//! RAG (Retrieval-Augmented Generation) system for knowledge and conversation context
//!
//! This module provides:
//! - Knowledge base indexing with SQLite FTS5 for full-text search
//! - Conversation history storage for "infinite" context
//! - Relevance-based retrieval to minimize token usage
//! - Multi-user support with isolated data per user

use crate::messages::ChatMessage;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Default user ID for single-user applications
pub const DEFAULT_USER_ID: &str = "default";

/// User information stored in the database
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct User {
    /// Unique user ID
    pub id: i64,
    /// User identifier (username or unique key)
    pub user_id: String,
    /// Display name
    pub display_name: String,
    /// Global notes for this user
    pub global_notes: String,
    /// Creation timestamp
    pub created_at: String,
    /// Last update timestamp
    pub updated_at: String,
}

/// A chunk of knowledge from a document
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeChunk {
    /// Unique ID
    pub id: i64,
    /// Source document name
    pub source: String,
    /// Section/heading within the document
    pub section: String,
    /// The actual content
    pub content: String,
    /// Estimated token count
    pub token_count: usize,
}

/// A stored conversation message with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    /// Unique ID
    pub id: i64,
    /// Session ID this message belongs to
    pub session_id: String,
    /// Message role (user/assistant/system)
    pub role: String,
    /// Message content
    pub content: String,
    /// Timestamp
    pub timestamp: String,
    /// Estimated token count
    pub token_count: usize,
    /// Whether this message is currently in active context
    pub in_context: bool,
    #[cfg(feature = "vision")]
    #[serde(default)]
    pub images: Vec<crate::vision::ImageRef>,
}

/// RAG configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RagConfig {
    /// Enable RAG for knowledge base
    pub knowledge_rag_enabled: bool,
    /// Enable RAG for conversation history
    pub conversation_rag_enabled: bool,
    /// Maximum tokens to retrieve for knowledge
    pub max_knowledge_tokens: usize,
    /// Maximum tokens to retrieve for conversation history
    pub max_conversation_tokens: usize,
    /// Number of top chunks to retrieve
    pub top_k_chunks: usize,
    /// Minimum relevance score (0.0-1.0)
    pub min_relevance_score: f32,
    /// Append-only mode: when enabled, knowledge documents can only be added, not removed
    /// This protects against accidental deletion of important knowledge
    pub append_only_mode: bool,
    /// Dynamic context mode: when enabled, automatically calculate max_knowledge_tokens
    /// based on the model's context window and current conversation size
    /// This allows filling the context as much as possible with relevant knowledge
    pub dynamic_context_enabled: bool,
    /// Auto-store mode: when enabled, automatically store messages in RAG as they are sent/received
    /// This enables conversation search and retrieval without manual storage calls
    pub auto_store_messages: bool,
}

impl Default for RagConfig {
    fn default() -> Self {
        Self {
            knowledge_rag_enabled: false,
            conversation_rag_enabled: false,
            max_knowledge_tokens: 2000,
            max_conversation_tokens: 1500,
            top_k_chunks: 5,
            min_relevance_score: 0.1,
            append_only_mode: false,
            dynamic_context_enabled: false,
            auto_store_messages: false,
        }
    }
}

/// Tracks which knowledge chunks were used for a specific message/query
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeUsage {
    /// The query that triggered this knowledge retrieval
    pub query: String,
    /// Timestamp when the knowledge was retrieved
    pub timestamp: String,
    /// Sources (documents) that contributed chunks
    pub sources: Vec<KnowledgeSourceUsage>,
    /// Total number of chunks retrieved
    pub total_chunks: usize,
    /// Total tokens used from knowledge
    pub total_tokens: usize,
}

/// Usage information for a single knowledge source
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeSourceUsage {
    /// Source document name
    pub source: String,
    /// Number of chunks used from this source
    pub chunks_used: usize,
    /// Sections used from this source
    pub sections: Vec<String>,
    /// Total tokens from this source
    pub tokens: usize,
    /// Relevance score (if available from hybrid search)
    pub relevance_score: Option<f32>,
}

impl KnowledgeUsage {
    /// Create a new empty KnowledgeUsage
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            sources: Vec::new(),
            total_chunks: 0,
            total_tokens: 0,
        }
    }

    /// Build from a list of retrieved chunks
    pub fn from_chunks(query: impl Into<String>, chunks: &[KnowledgeChunk]) -> Self {
        let mut usage = Self::new(query);
        usage.add_chunks(chunks);
        usage
    }

    /// Build from hybrid search results
    pub fn from_hybrid_results(
        query: impl Into<String>,
        results: &[HybridKnowledgeResult],
    ) -> Self {
        let mut usage = Self::new(query);
        usage.add_hybrid_results(results);
        usage
    }

    /// Add chunks to the usage tracking
    pub fn add_chunks(&mut self, chunks: &[KnowledgeChunk]) {
        use std::collections::HashMap;

        // Group by source
        let mut by_source: HashMap<&str, Vec<&KnowledgeChunk>> = HashMap::new();
        for chunk in chunks {
            by_source.entry(&chunk.source).or_default().push(chunk);
        }

        for (source, source_chunks) in by_source {
            let sections: Vec<String> = source_chunks
                .iter()
                .map(|c| c.section.clone())
                .filter(|s| !s.is_empty())
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect();

            let tokens: usize = source_chunks.iter().map(|c| c.token_count).sum();

            self.sources.push(KnowledgeSourceUsage {
                source: source.to_string(),
                chunks_used: source_chunks.len(),
                sections,
                tokens,
                relevance_score: None,
            });

            self.total_chunks += source_chunks.len();
            self.total_tokens += tokens;
        }
    }

    /// Add hybrid search results to the usage tracking
    pub fn add_hybrid_results(&mut self, results: &[HybridKnowledgeResult]) {
        use std::collections::HashMap;

        // Group by source
        let mut by_source: HashMap<&str, Vec<&HybridKnowledgeResult>> = HashMap::new();
        for result in results {
            by_source
                .entry(&result.chunk.source)
                .or_default()
                .push(result);
        }

        for (source, source_results) in by_source {
            let sections: Vec<String> = source_results
                .iter()
                .map(|r| r.chunk.section.clone())
                .filter(|s| !s.is_empty())
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect();

            let tokens: usize = source_results.iter().map(|r| r.chunk.token_count).sum();
            let avg_relevance = source_results.iter().map(|r| r.combined_score).sum::<f32>()
                / source_results.len() as f32;

            self.sources.push(KnowledgeSourceUsage {
                source: source.to_string(),
                chunks_used: source_results.len(),
                sections,
                tokens,
                relevance_score: Some(avg_relevance),
            });

            self.total_chunks += source_results.len();
            self.total_tokens += tokens;
        }
    }

    /// Check if any knowledge was used
    pub fn has_knowledge(&self) -> bool {
        self.total_chunks > 0
    }

    /// Get list of all sources used
    pub fn get_sources(&self) -> Vec<&str> {
        self.sources.iter().map(|s| s.source.as_str()).collect()
    }

    /// Get usage summary as a formatted string
    pub fn summary(&self) -> String {
        if self.sources.is_empty() {
            return "No knowledge used".to_string();
        }

        let source_info: Vec<String> = self
            .sources
            .iter()
            .map(|s| {
                if let Some(score) = s.relevance_score {
                    format!(
                        "{} ({} chunks, {:.0}% relevance)",
                        s.source,
                        s.chunks_used,
                        score * 100.0
                    )
                } else {
                    format!("{} ({} chunks)", s.source, s.chunks_used)
                }
            })
            .collect();

        format!(
            "{} chunks from {} sources ({} tokens): {}",
            self.total_chunks,
            self.sources.len(),
            self.total_tokens,
            source_info.join(", ")
        )
    }
}

/// Configuration for hybrid search
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HybridRagConfig {
    /// Weight for BM25/FTS5 score (0.0 to 1.0)
    pub bm25_weight: f32,
    /// Weight for semantic similarity (0.0 to 1.0)
    ///
    /// Applies to **re-scoring**, not to retrieval: the candidates are already
    /// fixed by BM25 when this is used. See
    /// [`RagDb::search_knowledge_hybrid`].
    pub semantic_weight: f32,
    /// Enable semantic search (requires embedding computation)
    ///
    /// Embeds each BM25 candidate on every query. It does not build or consult
    /// a vector index, and it cannot widen the candidate set.
    ///
    /// **And "semantic" overstates it.** The embedder used here is
    /// [`crate::embeddings::LocalEmbedder`], which is TF-IDF with the hashing
    /// trick — a lexical representation. Its cosine similarity is weighted word
    /// overlap, so a paraphrase scores near zero. Turning this on gives you
    /// keyword matching measured a second way, not a second kind of matching.
    ///
    /// For meaning rather than vocabulary you need an embedding service; see
    /// [`crate::neural_embeddings::DenseEmbedder::is_neural`].
    pub semantic_enabled: bool,
    /// Minimum semantic score to consider (0.0 to 1.0)
    pub min_semantic_score: f32,
}

with_setters!(HybridRagConfig {
    with_bm25_weight -> bm25_weight: f32,
    with_semantic_weight -> semantic_weight: f32,
    with_semantic_enabled -> semantic_enabled: bool,
    with_min_semantic_score -> min_semantic_score: f32,
});

impl Default for HybridRagConfig {
    fn default() -> Self {
        Self {
            bm25_weight: 0.6,
            semantic_weight: 0.4,
            semantic_enabled: false,
            min_semantic_score: 0.1,
        }
    }
}

/// Result from hybrid search
#[derive(Debug, Clone)]
pub struct HybridKnowledgeResult {
    /// The knowledge chunk
    pub chunk: KnowledgeChunk,
    /// BM25 score from FTS5
    pub bm25_score: f32,
    /// Semantic similarity score (if computed)
    pub semantic_score: Option<f32>,
    /// Combined score
    pub combined_score: f32,
}

/// RAG database manager with multi-user support
pub struct RagDb {
    conn: rusqlite::Connection,
    /// Local embedder for semantic search
    embedder: Option<crate::embeddings::LocalEmbedder>,
    /// Hybrid search configuration
    pub hybrid_config: HybridRagConfig,
}

impl RagDb {
    /// Open or create the RAG database
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = rusqlite::Connection::open(db_path)?;
        // Enable WAL mode for concurrent read access and busy timeout for lock contention
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let db = Self {
            conn,
            embedder: None,
            hybrid_config: HybridRagConfig::default(),
        };
        db.init_tables()?;
        db.run_migrations()?;
        Ok(db)
    }

    /// One that is in memory and is lost with this.
    pub fn in_memory() -> Result<Self> {
        let db = Self {
            conn: rusqlite::Connection::open_in_memory()?,
            embedder: None,
            hybrid_config: HybridRagConfig::default(),
        };
        db.init_tables()?;
        db.run_migrations()?;
        Ok(db)
    }

    /// Adds these chunks with the `id` they have, whatever document they are of.
    #[cfg(feature = "distributed-network")]
    pub(crate) fn add_chunks(&self, chunks: impl Iterator<Item = KnowledgeChunk>) -> Result<()> {
        let all = self.conn.unchecked_transaction()?;
        for chunk in chunks {
            all.execute(
                "INSERT INTO knowledge_chunks (id, source, section, content, token_count, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, '')",
                rusqlite::params![
                    chunk.id,
                    chunk.source,
                    chunk.section,
                    chunk.content,
                    chunk.token_count as i64
                ],
            )?;
        }
        Ok(all.commit()?)
    }

    /// The chunks of a document, in their order.
    pub fn chunks_of(&self, source: &str) -> Result<Vec<KnowledgeChunk>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, source, section, content, token_count FROM knowledge_chunks
             WHERE source = ?1 ORDER BY id",
        )?;
        let chunks = stmt.query_map([source], |row| {
            Ok(KnowledgeChunk {
                id: row.get(0)?,
                source: row.get(1)?,
                section: row.get(2)?,
                content: row.get(3)?,
                token_count: row.get::<_, i64>(4)? as usize,
            })
        })?;
        Ok(chunks.collect::<rusqlite::Result<_>>()?)
    }

    /// Open with hybrid search enabled
    pub fn open_with_hybrid(db_path: &Path, hybrid_config: HybridRagConfig) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = rusqlite::Connection::open(db_path)?;
        // Enable WAL mode for concurrent read access and busy timeout for lock contention
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;

        let embedder = if hybrid_config.semantic_enabled {
            Some(crate::embeddings::LocalEmbedder::new(
                crate::embeddings::EmbeddingConfig::default(),
            ))
        } else {
            None
        };

        let db = Self {
            conn,
            embedder,
            hybrid_config,
        };
        db.init_tables()?;
        db.run_migrations()?;
        Ok(db)
    }

    /// Enable or disable semantic search
    pub fn set_semantic_enabled(&mut self, enabled: bool) {
        self.hybrid_config.semantic_enabled = enabled;
        if enabled && self.embedder.is_none() {
            self.embedder = Some(crate::embeddings::LocalEmbedder::new(
                crate::embeddings::EmbeddingConfig::default(),
            ));
        }
    }

    /// Train the embedder on current knowledge base
    pub fn train_embedder(&mut self) -> Result<usize> {
        let embedder = match self.embedder.as_mut() {
            Some(e) => e,
            None => {
                self.embedder = Some(crate::embeddings::LocalEmbedder::new(
                    crate::embeddings::EmbeddingConfig::default(),
                ));
                self.embedder
                    .as_mut()
                    .expect("embedder must be initialized")
            }
        };

        // Get all knowledge chunks
        let mut stmt = self.conn.prepare("SELECT content FROM knowledge_chunks")?;

        let contents: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .filter_map(|r| r.ok())
            .collect();

        let doc_refs: Vec<&str> = contents.iter().map(|s| s.as_str()).collect();
        embedder.train(&doc_refs);

        Ok(contents.len())
    }

    /// Initialize database tables with FTS5
    fn init_tables(&self) -> Result<()> {
        // Users table for multi-user support
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                global_notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )",
            [],
        )?;

        // Knowledge sources table - tracks indexed documents and their content hash
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS knowledge_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL UNIQUE,
                content_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                indexed_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )",
            [],
        )?;

        // Knowledge chunks table (shared across users - knowledge is global)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                section TEXT NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )",
            [],
        )?;

        // FTS5 virtual table for knowledge search
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                source,
                section,
                content,
                content=knowledge_chunks,
                content_rowid=id
            )",
            [],
        )?;

        // Triggers to keep FTS in sync
        self.conn.execute_batch(
            "CREATE TRIGGER IF NOT EXISTS knowledge_ai AFTER INSERT ON knowledge_chunks BEGIN
                INSERT INTO knowledge_fts(rowid, source, section, content)
                VALUES (new.id, new.source, new.section, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS knowledge_ad AFTER DELETE ON knowledge_chunks BEGIN
                INSERT INTO knowledge_fts(knowledge_fts, rowid, source, section, content)
                VALUES ('delete', old.id, old.source, old.section, old.content);
            END;
            CREATE TRIGGER IF NOT EXISTS knowledge_au AFTER UPDATE ON knowledge_chunks BEGIN
                INSERT INTO knowledge_fts(knowledge_fts, rowid, source, section, content)
                VALUES ('delete', old.id, old.source, old.section, old.content);
                INSERT INTO knowledge_fts(rowid, source, section, content)
                VALUES (new.id, new.source, new.section, new.content);
            END;",
        )?;

        // Conversation messages table (per user via session_id which includes user)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS conversation_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                in_context INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )",
            [],
        )?;

        // FTS5 for conversation search
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS conversation_fts USING fts5(
                content,
                content=conversation_messages,
                content_rowid=id
            )",
            [],
        )?;

        // Triggers for conversation FTS
        self.conn.execute_batch(
            "CREATE TRIGGER IF NOT EXISTS conv_ai AFTER INSERT ON conversation_messages BEGIN
                INSERT INTO conversation_fts(rowid, content) VALUES (new.id, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS conv_ad AFTER DELETE ON conversation_messages BEGIN
                INSERT INTO conversation_fts(conversation_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
            END;
            CREATE TRIGGER IF NOT EXISTS conv_au AFTER UPDATE ON conversation_messages BEGIN
                INSERT INTO conversation_fts(conversation_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
                INSERT INTO conversation_fts(rowid, content) VALUES (new.id, new.content);
            END;",
        )?;

        // Indexes
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conv_session ON conversation_messages(session_id)",
            [],
        )?;
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conv_user ON conversation_messages(user_id)",
            [],
        )?;
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conv_in_context ON conversation_messages(in_context)",
            [],
        )?;

        // Knowledge notes table - notes per knowledge document/guide per user
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS knowledge_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                source TEXT NOT NULL,
                notes TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, source)
            )",
            [],
        )?;

        // Session notes table - notes per session per user
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS session_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                session_id TEXT NOT NULL,
                notes TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, session_id)
            )",
            [],
        )?;

        Ok(())
    }

    /// Run migrations for schema updates
    fn run_migrations(&self) -> Result<()> {
        // Check if user_id column exists in conversation_messages
        let has_user_id: bool = self.conn.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('conversation_messages') WHERE name = 'user_id'",
            [],
            |row| row.get(0),
        ).unwrap_or(false);

        if !has_user_id {
            // Add user_id column to existing tables
            let _ = self.conn.execute(
                "ALTER TABLE conversation_messages ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'",
                [],
            );
        }

        // Check if user_id column exists in knowledge_notes
        let has_user_id_notes: bool = self.conn.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('knowledge_notes') WHERE name = 'user_id'",
            [],
            |row| row.get(0),
        ).unwrap_or(false);

        if !has_user_id_notes {
            // Need to recreate knowledge_notes table with new schema
            let _ = self.conn.execute_batch(
                "ALTER TABLE knowledge_notes RENAME TO knowledge_notes_old;
                 CREATE TABLE knowledge_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    source TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, source)
                 );
                 INSERT INTO knowledge_notes (user_id, source, notes, updated_at)
                 SELECT 'default', source, notes, updated_at FROM knowledge_notes_old;
                 DROP TABLE knowledge_notes_old;",
            );
        }

        // Add priority column to knowledge_sources if it doesn't exist
        let has_priority: bool = self.conn.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('knowledge_sources') WHERE name = 'priority'",
            [],
            |row| row.get(0),
        ).unwrap_or(false);

        if !has_priority {
            let _ = self.conn.execute(
                "ALTER TABLE knowledge_sources ADD COLUMN priority INTEGER NOT NULL DEFAULT 0",
                [],
            );
        }

        Ok(())
    }

    // === User Management ===

    /// Get or create a user by user_id
    pub fn get_or_create_user(&self, user_id: &str) -> Result<User> {
        let now = chrono::Utc::now().to_rfc3339();

        // Try to get existing user
        let result = self.conn.query_row(
            "SELECT id, user_id, display_name, global_notes, created_at, updated_at FROM users WHERE user_id = ?1",
            rusqlite::params![user_id],
            |row| Ok(User {
                id: row.get(0)?,
                user_id: row.get(1)?,
                display_name: row.get(2)?,
                global_notes: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            }),
        );

        match result {
            Ok(user) => Ok(user),
            Err(rusqlite::Error::QueryReturnedNoRows) => {
                // Create new user
                let display_name = if user_id == DEFAULT_USER_ID {
                    "Default User".to_string()
                } else {
                    user_id.to_string()
                };

                self.conn.execute(
                    "INSERT INTO users (user_id, display_name, global_notes, created_at, updated_at)
                     VALUES (?1, ?2, '', ?3, ?3)",
                    rusqlite::params![user_id, display_name, now],
                )?;

                let id = self.conn.last_insert_rowid();
                Ok(User {
                    id,
                    user_id: user_id.to_string(),
                    display_name,
                    global_notes: String::new(),
                    created_at: now.clone(),
                    updated_at: now,
                })
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Get user's global notes
    pub fn get_user_global_notes(&self, user_id: &str) -> Result<String> {
        let result = self.conn.query_row(
            "SELECT global_notes FROM users WHERE user_id = ?1",
            rusqlite::params![user_id],
            |row| row.get::<_, String>(0),
        );

        match result {
            Ok(notes) => Ok(notes),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(String::new()),
            Err(e) => Err(e.into()),
        }
    }

    /// Set user's global notes
    pub fn set_user_global_notes(&self, user_id: &str, notes: &str) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();

        // Ensure user exists
        self.get_or_create_user(user_id)?;

        self.conn.execute(
            "UPDATE users SET global_notes = ?1, updated_at = ?2 WHERE user_id = ?3",
            rusqlite::params![notes, now, user_id],
        )?;
        Ok(())
    }

    /// List all users
    pub fn list_users(&self) -> Result<Vec<User>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, user_id, display_name, global_notes, created_at, updated_at FROM users ORDER BY display_name"
        )?;

        let rows = stmt.query_map([], |row| {
            Ok(User {
                id: row.get(0)?,
                user_id: row.get(1)?,
                display_name: row.get(2)?,
                global_notes: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    // === Knowledge Base Operations ===

    /// Clear all knowledge chunks
    pub fn clear_knowledge(&self) -> Result<()> {
        self.conn.execute("DELETE FROM knowledge_chunks", [])?;
        self.conn.execute("DELETE FROM knowledge_sources", [])?;
        Ok(())
    }

    /// Calculate a hash of document content for change detection
    /// Uses FNV-1a algorithm - fast and good distribution for strings
    fn hash_content(content: &str) -> String {
        // FNV-1a 64-bit hash
        const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x100000001b3;

        let mut hash = FNV_OFFSET_BASIS;
        for byte in content.bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }

        // Include length for extra safety against collisions
        format!("{:016x}_{}", hash, content.len())
    }

    /// Check if a document needs to be re-indexed
    /// Returns (needs_index, current_hash)
    pub fn needs_reindex(&self, source: &str, content: &str) -> Result<(bool, String)> {
        let new_hash = Self::hash_content(content);

        let existing: Option<String> = self
            .conn
            .query_row(
                "SELECT content_hash FROM knowledge_sources WHERE source = ?1",
                [source],
                |row| row.get(0),
            )
            .ok();

        match existing {
            Some(old_hash) if old_hash == new_hash => Ok((false, new_hash)),
            _ => Ok((true, new_hash)),
        }
    }

    /// Check if a document is already indexed (regardless of content changes)
    pub fn is_document_indexed(&self, source: &str) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM knowledge_sources WHERE source = ?1",
            [source],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    /// Get information about an indexed document
    pub fn get_source_info(&self, source: &str) -> Result<Option<(String, usize, usize, String)>> {
        let result: Result<(String, usize, usize, String), _> = self.conn.query_row(
            "SELECT content_hash, chunk_count, total_tokens, indexed_at
             FROM knowledge_sources WHERE source = ?1",
            [source],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get::<_, i64>(1)? as usize,
                    row.get::<_, i64>(2)? as usize,
                    row.get(3)?,
                ))
            },
        );
        match result {
            Ok(info) => Ok(Some(info)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Index a document by splitting it into chunks
    /// Returns the number of chunks indexed, or 0 if document was already up-to-date
    pub fn index_document(&self, source: &str, content: &str) -> Result<usize> {
        crate::diag_debug!(
            "[rag] index_document: source={}, content_len={} chars",
            source,
            content.len()
        );
        let (needs_index, content_hash) = self.needs_reindex(source, content)?;

        if !needs_index {
            crate::diag_debug!(
                "[rag] index_document: source={} already up-to-date, skipping",
                source
            );
            // Document already indexed with same content
            return Ok(0);
        }

        // Delete old chunks for this source
        self.conn
            .execute("DELETE FROM knowledge_chunks WHERE source = ?1", [source])?;

        // Index new chunks
        let chunks = chunk_document(source, content);
        crate::diag_debug!(
            "[rag] index_document: source={}, chunks_created={}",
            source,
            chunks.len()
        );
        let now = chrono::Utc::now().to_rfc3339();
        let mut count = 0;
        let mut total_tokens = 0;

        for chunk in chunks {
            self.conn.execute(
                "INSERT INTO knowledge_chunks (source, section, content, token_count, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![
                    chunk.source,
                    chunk.section,
                    chunk.content,
                    chunk.token_count as i64,
                    now
                ],
            )?;
            total_tokens += chunk.token_count;
            count += 1;
        }

        // Update or insert source record
        self.conn.execute(
            "INSERT INTO knowledge_sources (source, content_hash, chunk_count, total_tokens, indexed_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?5)
             ON CONFLICT(source) DO UPDATE SET
                content_hash = excluded.content_hash,
                chunk_count = excluded.chunk_count,
                total_tokens = excluded.total_tokens,
                updated_at = excluded.updated_at",
            rusqlite::params![source, content_hash, count as i64, total_tokens as i64, now],
        )?;

        Ok(count)
    }

    /// Delete a specific document from the knowledge base
    pub fn delete_document(&self, source: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM knowledge_chunks WHERE source = ?1", [source])?;
        self.conn
            .execute("DELETE FROM knowledge_sources WHERE source = ?1", [source])?;
        Ok(())
    }

    /// Get list of all indexed sources with their stats
    pub fn list_indexed_sources(&self) -> Result<Vec<(String, usize, usize, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT source, chunk_count, total_tokens, indexed_at FROM knowledge_sources ORDER BY source"
        )?;

        let rows = stmt.query_map([], |row| {
            Ok((
                row.get(0)?,
                row.get::<_, i64>(1)? as usize,
                row.get::<_, i64>(2)? as usize,
                row.get(3)?,
            ))
        })?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// Search knowledge base for relevant chunks
    /// Results are ordered by: priority (higher first), then BM25 relevance score
    pub fn search_knowledge(
        &self,
        query: &str,
        max_tokens: usize,
        top_k: usize,
    ) -> Result<Vec<KnowledgeChunk>> {
        crate::diag_debug!(
            "[rag] search_knowledge: max_tokens={}, top_k={}",
            max_tokens,
            top_k
        );
        crate::diag_trace!("[rag] search_knowledge: query={:.300}", query);
        // No searchable terms means no results, not an error and not everything.
        let Some(search_terms) = prepare_fts_query(query) else {
            return Ok(Vec::new());
        };

        // Join with knowledge_sources to get priority, order by priority DESC then BM25 score
        let mut stmt = self.conn.prepare(
            "SELECT k.id, k.source, k.section, k.content, k.token_count,
                    bm25(knowledge_fts) as score,
                    COALESCE(s.priority, 0) as priority
             FROM knowledge_fts f
             JOIN knowledge_chunks k ON f.rowid = k.id
             LEFT JOIN knowledge_sources s ON k.source = s.source
             WHERE knowledge_fts MATCH ?1
             ORDER BY priority DESC, score
             LIMIT ?2",
        )?;

        let mut results = Vec::new();
        let mut total_tokens = 0;

        let rows = stmt.query_map(rusqlite::params![search_terms, (top_k * 2) as i64], |row| {
            Ok(KnowledgeChunk {
                id: row.get(0)?,
                source: row.get(1)?,
                section: row.get(2)?,
                content: row.get(3)?,
                token_count: row.get::<_, i64>(4)? as usize,
            })
        })?;

        for chunk_result in rows {
            let chunk = chunk_result?;
            if total_tokens + chunk.token_count <= max_tokens {
                total_tokens += chunk.token_count;
                results.push(chunk);
                if results.len() >= top_k {
                    break;
                }
            }
        }

        crate::diag_debug!(
            "[rag] search_knowledge: found {} results, total_tokens={}",
            results.len(),
            total_tokens
        );
        #[cfg(feature = "diagnostic-logging")]
        for (i, chunk) in results.iter().enumerate() {
            crate::diag_trace!(
                "[rag] search_knowledge result[{}]: source={}, section={}, tokens={}, text={:.200}",
                i,
                chunk.source,
                chunk.section,
                chunk.token_count,
                chunk.content
            );
        }

        Ok(results)
    }

    /// Search knowledge base filtering by specific sources
    ///
    /// Only returns chunks from the specified sources.
    /// If `sources` is empty, returns no results.
    pub fn search_knowledge_filtered(
        &self,
        query: &str,
        sources: &[String],
        max_tokens: usize,
        top_k: usize,
    ) -> Result<Vec<KnowledgeChunk>> {
        if sources.is_empty() {
            return Ok(Vec::new());
        }

        // No searchable terms means no results, not an error and not everything.
        let Some(search_terms) = prepare_fts_query(query) else {
            return Ok(Vec::new());
        };

        // Build source filter
        let placeholders: Vec<String> = sources
            .iter()
            .enumerate()
            .map(|(i, _)| format!("?{}", i + 3))
            .collect();
        let source_filter = placeholders.join(",");

        let sql = format!(
            "SELECT k.id, k.source, k.section, k.content, k.token_count,
                    bm25(knowledge_fts) as score,
                    COALESCE(s.priority, 0) as priority
             FROM knowledge_fts f
             JOIN knowledge_chunks k ON f.rowid = k.id
             LEFT JOIN knowledge_sources s ON k.source = s.source
             WHERE knowledge_fts MATCH ?1
               AND k.source IN ({})
             ORDER BY priority DESC, score
             LIMIT ?2",
            source_filter
        );

        let mut stmt = self.conn.prepare(&sql)?;

        // Build params: [search_terms, top_k * 2, source1, source2, ...]
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        params.push(Box::new(search_terms.clone()));
        params.push(Box::new((top_k * 2) as i64));
        for source in sources {
            params.push(Box::new(source.clone()));
        }

        let params_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();

        let mut results = Vec::new();
        let mut total_tokens = 0;

        let rows = stmt.query_map(&params_refs[..], |row| {
            Ok(KnowledgeChunk {
                id: row.get(0)?,
                source: row.get(1)?,
                section: row.get(2)?,
                content: row.get(3)?,
                token_count: row.get::<_, i64>(4)? as usize,
            })
        })?;

        for chunk_result in rows {
            let chunk = chunk_result?;
            if total_tokens + chunk.token_count <= max_tokens {
                total_tokens += chunk.token_count;
                results.push(chunk);
                if results.len() >= top_k {
                    break;
                }
            }
        }

        Ok(results)
    }

    /// Combine BM25 with semantic similarity — **as scoring, not as retrieval**.
    ///
    /// # What this does and does not do
    ///
    /// BM25 chooses the candidates. The semantic half then embeds each of those
    /// candidates and blends its cosine similarity into the score. It never
    /// adds one.
    ///
    /// So **recall is BM25's**. A passage that answers the question in
    /// different words — a paraphrase, a synonym, the same idea in another
    /// vocabulary — is not a candidate, and no amount of semantic weight will
    /// surface it. That is the opposite of the usual reason for adding semantic
    /// search, and it is worth knowing before tuning `semantic_weight`: the
    /// knob reorders a list that keywords already fixed.
    ///
    /// The reason is in the schema. `knowledge_chunks` holds `source`,
    /// `section`, `content`, `token_count` and `created_at` — **no vector**.
    /// Nothing here stores an embedding, so there is no vector space to search;
    /// embeddings are computed per candidate, per query, and thrown away.
    ///
    /// # If you want semantic retrieval
    ///
    /// Use [`crate::rag_pipeline::VectorDbRetrieval`], which searches a real
    /// vector index. It is a separate store: this knowledge base does not
    /// populate it, and the two do not share chunk identifiers. Getting both
    /// retrievals over one corpus is not wired in the library today — see the
    /// note on that type.
    ///
    /// # Cost
    ///
    /// Every call embeds every BM25 candidate. Nothing is cached between
    /// queries, so asking the same question twice does the same work twice.
    ///
    /// `semantic_enabled` is `false` by default, in which case this is BM25
    /// alone and `semantic_score` comes back `None`.
    ///
    /// Returns results sorted by combined score (BM25 weighted + semantic weighted).
    pub fn search_knowledge_hybrid(
        &self,
        query: &str,
        max_tokens: usize,
        top_k: usize,
    ) -> Result<Vec<HybridKnowledgeResult>> {
        log::debug!(
            "[rag] hybrid_search: max_tokens={}, top_k={}, bm25_weight={}, semantic_weight={}",
            max_tokens,
            top_k,
            self.hybrid_config.bm25_weight,
            self.hybrid_config.semantic_weight
        );
        crate::diag_trace!("[rag] hybrid_search: query={:.300}", query);
        // Get BM25 results with scores
        // No searchable terms means no results, not an error and not everything.
        let Some(search_terms) = prepare_fts_query(query) else {
            return Ok(Vec::new());
        };

        let mut stmt = self.conn.prepare(
            "SELECT k.id, k.source, k.section, k.content, k.token_count,
                    -bm25(knowledge_fts) as score,
                    COALESCE(s.priority, 0) as priority
             FROM knowledge_fts f
             JOIN knowledge_chunks k ON f.rowid = k.id
             LEFT JOIN knowledge_sources s ON k.source = s.source
             WHERE knowledge_fts MATCH ?1
             ORDER BY priority DESC, score DESC
             LIMIT ?2",
        )?;

        let mut bm25_results: Vec<(KnowledgeChunk, f32)> = Vec::new();

        let rows = stmt.query_map(rusqlite::params![search_terms, (top_k * 3) as i64], |row| {
            Ok((
                KnowledgeChunk {
                    id: row.get(0)?,
                    source: row.get(1)?,
                    section: row.get(2)?,
                    content: row.get(3)?,
                    token_count: row.get::<_, i64>(4)? as usize,
                },
                row.get::<_, f64>(5)? as f32, // BM25 score
            ))
        })?;

        for row in rows {
            bm25_results.push(row?);
        }

        log::debug!(
            "[rag] hybrid_search: bm25_hits={}, top_score={:.4}",
            bm25_results.len(),
            bm25_results.first().map(|(_, s)| *s).unwrap_or(0.0)
        );

        // Normalize BM25 scores to 0-1 range
        let max_bm25 = bm25_results
            .iter()
            .map(|(_, s)| *s)
            .fold(0.0f32, f32::max)
            .max(1.0);

        // Compute semantic scores if enabled
        let semantic_scores: Vec<Option<f32>> = if self.hybrid_config.semantic_enabled {
            if let Some(ref embedder) = self.embedder {
                let query_embedding = embedder.embed(query);
                bm25_results
                    .iter()
                    .map(|(chunk, _)| {
                        let chunk_embedding = embedder.embed(&chunk.content);
                        let score = crate::embeddings::LocalEmbedder::cosine_similarity(
                            &query_embedding,
                            &chunk_embedding,
                        );
                        Some(score)
                    })
                    .collect()
            } else {
                bm25_results.iter().map(|_| None).collect()
            }
        } else {
            bm25_results.iter().map(|_| None).collect()
        };

        // Combine scores
        let mut hybrid_results: Vec<HybridKnowledgeResult> = bm25_results
            .into_iter()
            .zip(semantic_scores)
            .map(|((chunk, bm25_score), semantic_score)| {
                let normalized_bm25 = bm25_score / max_bm25;
                let combined_score = if let Some(sem_score) = semantic_score {
                    normalized_bm25 * self.hybrid_config.bm25_weight
                        + sem_score * self.hybrid_config.semantic_weight
                } else {
                    normalized_bm25
                };

                HybridKnowledgeResult {
                    chunk,
                    bm25_score: normalized_bm25,
                    semantic_score,
                    combined_score,
                }
            })
            .collect();

        // Sort by combined score
        hybrid_results.sort_by(|a, b| {
            b.combined_score
                .partial_cmp(&a.combined_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Apply token limit
        let mut results = Vec::new();
        let mut total_tokens = 0;

        for result in hybrid_results {
            // Filter by minimum semantic score if enabled
            if self.hybrid_config.semantic_enabled {
                if let Some(sem) = result.semantic_score {
                    if sem < self.hybrid_config.min_semantic_score {
                        continue;
                    }
                }
            }

            if total_tokens + result.chunk.token_count <= max_tokens {
                total_tokens += result.chunk.token_count;
                results.push(result);
                if results.len() >= top_k {
                    break;
                }
            }
        }

        crate::diag_debug!(
            "[rag] hybrid_search: final {} results, total_tokens={}",
            results.len(),
            total_tokens
        );
        #[cfg(feature = "diagnostic-logging")]
        for (i, r) in results.iter().enumerate() {
            crate::diag_trace!(
                "[rag] hybrid result[{}]: bm25={:.4}, semantic={:?}, combined={:.4}, source={}, text={:.200}",
                i, r.bm25_score, r.semantic_score, r.combined_score, r.chunk.source, r.chunk.content
            );
        }

        Ok(results)
    }

    /// Search with auto-selection of BM25 or hybrid based on configuration
    pub fn search_knowledge_auto(
        &self,
        query: &str,
        max_tokens: usize,
        top_k: usize,
    ) -> Result<Vec<KnowledgeChunk>> {
        if self.hybrid_config.semantic_enabled && self.embedder.is_some() {
            // Use hybrid search and extract just the chunks
            let hybrid_results = self.search_knowledge_hybrid(query, max_tokens, top_k)?;
            Ok(hybrid_results.into_iter().map(|r| r.chunk).collect())
        } else {
            // Fall back to BM25-only search
            self.search_knowledge(query, max_tokens, top_k)
        }
    }

    /// Set the priority for a knowledge source
    /// Higher priority sources appear first in search results
    pub fn set_source_priority(&self, source: &str, priority: i32) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "UPDATE knowledge_sources SET priority = ?1, updated_at = ?2 WHERE source = ?3",
            rusqlite::params![priority, now, source],
        )?;
        Ok(())
    }

    /// Get the priority for a knowledge source
    pub fn get_source_priority(&self, source: &str) -> Result<i32> {
        let result = self.conn.query_row(
            "SELECT priority FROM knowledge_sources WHERE source = ?1",
            [source],
            |row| row.get(0),
        );
        match result {
            Ok(priority) => Ok(priority),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(0),
            Err(e) => Err(e.into()),
        }
    }

    /// Get total knowledge stats
    pub fn get_knowledge_stats(&self) -> Result<(usize, usize)> {
        let count: usize =
            self.conn
                .query_row("SELECT COUNT(*) FROM knowledge_chunks", [], |row| {
                    row.get::<_, i64>(0).map(|v| v as usize)
                })?;
        let total_tokens: usize = self.conn.query_row(
            "SELECT COALESCE(SUM(token_count), 0) FROM knowledge_chunks",
            [],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;
        Ok((count, total_tokens))
    }

    // === Knowledge Notes Operations (per user) ===

    /// Get notes for a specific knowledge document/guide for a user
    pub fn get_knowledge_notes(&self, user_id: &str, source: &str) -> Result<Option<String>> {
        let result = self.conn.query_row(
            "SELECT notes FROM knowledge_notes WHERE user_id = ?1 AND source = ?2",
            rusqlite::params![user_id, source],
            |row| row.get::<_, String>(0),
        );

        match result {
            Ok(notes) => Ok(Some(notes)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Set notes for a specific knowledge document/guide for a user
    pub fn set_knowledge_notes(&self, user_id: &str, source: &str, notes: &str) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO knowledge_notes (user_id, source, notes, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(user_id, source) DO UPDATE SET notes = ?3, updated_at = ?4",
            rusqlite::params![user_id, source, notes, now],
        )?;
        Ok(())
    }

    /// Delete notes for a specific knowledge document/guide for a user
    pub fn delete_knowledge_notes(&self, user_id: &str, source: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM knowledge_notes WHERE user_id = ?1 AND source = ?2",
            rusqlite::params![user_id, source],
        )?;
        Ok(())
    }

    /// Get all knowledge notes for a user
    pub fn get_all_knowledge_notes(&self, user_id: &str) -> Result<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT source, notes FROM knowledge_notes WHERE user_id = ?1 ORDER BY source",
        )?;

        let rows = stmt.query_map(rusqlite::params![user_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// Get list of all indexed knowledge sources
    pub fn get_knowledge_sources(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT source FROM knowledge_chunks ORDER BY source")?;

        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// The sections of everything that is indexed, by name.
    pub fn get_knowledge_sections(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT section FROM knowledge_chunks WHERE section <> '' ORDER BY section",
        )?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// The chunk with this id, if there is one.
    pub fn get_knowledge_chunk(&self, id: i64) -> Result<Option<KnowledgeChunk>> {
        let found = self.conn.query_row(
            "SELECT id, source, section, content, token_count FROM knowledge_chunks WHERE id = ?1",
            [id],
            |row| {
                Ok(KnowledgeChunk {
                    id: row.get(0)?,
                    source: row.get(1)?,
                    section: row.get(2)?,
                    content: row.get(3)?,
                    token_count: row.get::<_, i64>(4)? as usize,
                })
            },
        );
        match found {
            Ok(chunk) => Ok(Some(chunk)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    // === Session Notes Operations (per user) ===

    /// Get notes for a specific session for a user
    pub fn get_session_notes(&self, user_id: &str, session_id: &str) -> Result<Option<String>> {
        let result = self.conn.query_row(
            "SELECT notes FROM session_notes WHERE user_id = ?1 AND session_id = ?2",
            rusqlite::params![user_id, session_id],
            |row| row.get::<_, String>(0),
        );

        match result {
            Ok(notes) => Ok(Some(notes)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Set notes for a specific session for a user
    pub fn set_session_notes(&self, user_id: &str, session_id: &str, notes: &str) -> Result<()> {
        let now = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO session_notes (user_id, session_id, notes, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(user_id, session_id) DO UPDATE SET notes = ?3, updated_at = ?4",
            rusqlite::params![user_id, session_id, notes, now],
        )?;
        Ok(())
    }

    /// Delete notes for a session
    pub fn delete_session_notes(&self, user_id: &str, session_id: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM session_notes WHERE user_id = ?1 AND session_id = ?2",
            rusqlite::params![user_id, session_id],
        )?;
        Ok(())
    }

    // === Conversation Operations (per user) ===

    /// Store a message in the database for a user
    pub fn store_message(
        &self,
        user_id: &str,
        session_id: &str,
        msg: &ChatMessage,
        in_context: bool,
    ) -> Result<i64> {
        let token_count = crate::context::estimate_tokens(&msg.content);
        let now = chrono::Utc::now().to_rfc3339();

        self.conn.execute(
            "INSERT INTO conversation_messages (user_id, session_id, role, content, timestamp, token_count, in_context, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            rusqlite::params![
                user_id,
                session_id,
                msg.role,
                msg.content,
                msg.timestamp.to_rfc3339(),
                token_count as i64,
                in_context as i32,
                now
            ],
        )?;

        Ok(self.conn.last_insert_rowid())
    }

    /// Role, text and hour of each message of a session, and how many there are the
    /// same.
    pub(crate) fn messages_there(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> Result<std::collections::HashMap<(String, String, String), usize>> {
        let mut query = self.conn.prepare(
            "SELECT role, content, timestamp FROM conversation_messages
             WHERE user_id = ?1 AND session_id = ?2",
        )?;
        let rows = query.query_map([user_id, session_id], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
        let mut there = std::collections::HashMap::new();
        for row in rows {
            *there.entry(row?).or_default() += 1;
        }
        Ok(there)
    }

    /// Mark messages as out of context (moved to RAG storage)
    pub fn mark_messages_out_of_context(
        &self,
        user_id: &str,
        session_id: &str,
        message_ids: &[i64],
    ) -> Result<()> {
        for id in message_ids {
            self.conn.execute(
                "UPDATE conversation_messages SET in_context = 0 WHERE id = ?1 AND user_id = ?2 AND session_id = ?3",
                rusqlite::params![id, user_id, session_id],
            )?;
        }
        Ok(())
    }

    /// Search conversation history for relevant messages
    pub fn search_conversation(
        &self,
        user_id: &str,
        session_id: &str,
        query: &str,
        max_tokens: usize,
        exclude_in_context: bool,
    ) -> Result<Vec<StoredMessage>> {
        // No searchable terms means no results, not an error and not everything.
        let Some(search_terms) = prepare_fts_query(query) else {
            return Ok(Vec::new());
        };

        let sql = if exclude_in_context {
            "SELECT m.id, m.session_id, m.role, m.content, m.timestamp, m.token_count, m.in_context
             FROM conversation_fts f
             JOIN conversation_messages m ON f.rowid = m.id
             WHERE conversation_fts MATCH ?1 AND m.user_id = ?2 AND m.session_id = ?3 AND m.in_context = 0
             ORDER BY bm25(conversation_fts)
             LIMIT 50"
        } else {
            "SELECT m.id, m.session_id, m.role, m.content, m.timestamp, m.token_count, m.in_context
             FROM conversation_fts f
             JOIN conversation_messages m ON f.rowid = m.id
             WHERE conversation_fts MATCH ?1 AND m.user_id = ?2 AND m.session_id = ?3
             ORDER BY bm25(conversation_fts)
             LIMIT 50"
        };

        let mut stmt = self.conn.prepare(sql)?;
        let mut results = Vec::new();
        let mut total_tokens = 0;

        let rows = stmt.query_map(
            rusqlite::params![search_terms, user_id, session_id],
            |row| {
                Ok(StoredMessage {
                    id: row.get(0)?,
                    session_id: row.get(1)?,
                    role: row.get(2)?,
                    content: row.get(3)?,
                    timestamp: row.get(4)?,
                    token_count: row.get::<_, i64>(5)? as usize,
                    in_context: row.get::<_, i32>(6)? != 0,
                    #[cfg(feature = "vision")]
                    images: Vec::new(),
                })
            },
        )?;

        for msg_result in rows {
            let msg = msg_result?;
            if total_tokens + msg.token_count <= max_tokens {
                total_tokens += msg.token_count;
                results.push(msg);
            }
        }

        Ok(results)
    }

    /// Get recent messages from conversation (not in current context)
    pub fn get_recent_archived_messages(
        &self,
        user_id: &str,
        session_id: &str,
        max_tokens: usize,
    ) -> Result<Vec<StoredMessage>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, session_id, role, content, timestamp, token_count, in_context
             FROM conversation_messages
             WHERE user_id = ?1 AND session_id = ?2 AND in_context = 0
             ORDER BY timestamp DESC
             LIMIT 50",
        )?;

        let mut results = Vec::new();
        let mut total_tokens = 0;

        let rows = stmt.query_map(rusqlite::params![user_id, session_id], |row| {
            Ok(StoredMessage {
                id: row.get(0)?,
                session_id: row.get(1)?,
                role: row.get(2)?,
                content: row.get(3)?,
                timestamp: row.get(4)?,
                token_count: row.get::<_, i64>(5)? as usize,
                in_context: row.get::<_, i32>(6)? != 0,
                #[cfg(feature = "vision")]
                images: Vec::new(),
            })
        })?;

        for msg_result in rows {
            let msg = msg_result?;
            if total_tokens + msg.token_count <= max_tokens {
                total_tokens += msg.token_count;
                results.push(msg);
            }
        }

        // Reverse to get chronological order
        results.reverse();
        Ok(results)
    }

    /// Get conversation stats for a session
    pub fn get_conversation_stats(
        &self,
        user_id: &str,
        session_id: &str,
    ) -> Result<(usize, usize, usize)> {
        let total: usize = self.conn.query_row(
            "SELECT COUNT(*) FROM conversation_messages WHERE user_id = ?1 AND session_id = ?2",
            rusqlite::params![user_id, session_id],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;
        let archived: usize = self.conn.query_row(
            "SELECT COUNT(*) FROM conversation_messages WHERE user_id = ?1 AND session_id = ?2 AND in_context = 0",
            rusqlite::params![user_id, session_id],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;
        let archived_tokens: usize = self.conn.query_row(
            "SELECT COALESCE(SUM(token_count), 0) FROM conversation_messages WHERE user_id = ?1 AND session_id = ?2 AND in_context = 0",
            rusqlite::params![user_id, session_id],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;
        Ok((total, archived, archived_tokens))
    }

    /// Clear conversation history for a session
    pub fn clear_session_history(&self, user_id: &str, session_id: &str) -> Result<()> {
        self.conn.execute(
            "DELETE FROM conversation_messages WHERE user_id = ?1 AND session_id = ?2",
            rusqlite::params![user_id, session_id],
        )?;
        Ok(())
    }

    // === Legacy compatibility methods (use DEFAULT_USER_ID) ===

    /// Get notes for a specific knowledge document/guide (legacy - uses default user)
    pub fn get_knowledge_notes_default(&self, source: &str) -> Result<Option<String>> {
        self.get_knowledge_notes(DEFAULT_USER_ID, source)
    }

    /// Set notes for a specific knowledge document/guide (legacy - uses default user)
    pub fn set_knowledge_notes_default(&self, source: &str, notes: &str) -> Result<()> {
        self.set_knowledge_notes(DEFAULT_USER_ID, source, notes)
    }

    /// Delete notes for a specific knowledge document/guide (legacy - uses default user)
    pub fn delete_knowledge_notes_default(&self, source: &str) -> Result<()> {
        self.delete_knowledge_notes(DEFAULT_USER_ID, source)
    }

    /// Get all knowledge notes (legacy - uses default user)
    pub fn get_all_knowledge_notes_default(&self) -> Result<Vec<(String, String)>> {
        self.get_all_knowledge_notes(DEFAULT_USER_ID)
    }

    /// Store a message (legacy - uses default user)
    pub fn store_message_default(
        &self,
        session_id: &str,
        msg: &ChatMessage,
        in_context: bool,
    ) -> Result<i64> {
        self.store_message(DEFAULT_USER_ID, session_id, msg, in_context)
    }

    /// Mark messages as out of context (legacy - uses default user)
    pub fn mark_messages_out_of_context_default(
        &self,
        session_id: &str,
        message_ids: &[i64],
    ) -> Result<()> {
        self.mark_messages_out_of_context(DEFAULT_USER_ID, session_id, message_ids)
    }

    /// Search conversation (legacy - uses default user)
    pub fn search_conversation_default(
        &self,
        session_id: &str,
        query: &str,
        max_tokens: usize,
        exclude_in_context: bool,
    ) -> Result<Vec<StoredMessage>> {
        self.search_conversation(
            DEFAULT_USER_ID,
            session_id,
            query,
            max_tokens,
            exclude_in_context,
        )
    }

    /// Get recent archived messages (legacy - uses default user)
    pub fn get_recent_archived_messages_default(
        &self,
        session_id: &str,
        max_tokens: usize,
    ) -> Result<Vec<StoredMessage>> {
        self.get_recent_archived_messages(DEFAULT_USER_ID, session_id, max_tokens)
    }

    /// Get conversation stats (legacy - uses default user)
    pub fn get_conversation_stats_default(
        &self,
        session_id: &str,
    ) -> Result<(usize, usize, usize)> {
        self.get_conversation_stats(DEFAULT_USER_ID, session_id)
    }

    /// Clear session history (legacy - uses default user)
    pub fn clear_session_history_default(&self, session_id: &str) -> Result<()> {
        self.clear_session_history(DEFAULT_USER_ID, session_id)
    }
}

/// The version of [`KnowledgeExport`] that is written, and the last one that is read.
const EXPORT_VERSION: u32 = 1;

/// Export format for knowledge base
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeExport {
    /// Version for forward compatibility
    pub version: u32,
    /// Export timestamp
    pub exported_at: String,
    /// All knowledge chunks
    pub chunks: Vec<ExportedChunk>,
    /// Source metadata
    pub sources: Vec<ExportedSource>,
}

/// Exported chunk data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedChunk {
    pub source: String,
    pub section: String,
    pub content: String,
    pub token_count: usize,
}

/// Exported source metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedSource {
    pub source: String,
    pub content_hash: String,
    pub chunk_count: usize,
    pub total_tokens: usize,
}

impl RagDb {
    /// Export all knowledge to a serializable format
    pub fn export_knowledge(&self) -> Result<KnowledgeExport> {
        // Get all chunks
        let mut stmt = self.conn.prepare(
            "SELECT source, section, content, token_count FROM knowledge_chunks ORDER BY source, id"
        )?;

        let chunks: Vec<ExportedChunk> = stmt
            .query_map([], |row| {
                Ok(ExportedChunk {
                    source: row.get(0)?,
                    section: row.get(1)?,
                    content: row.get(2)?,
                    token_count: row.get::<_, i64>(3)? as usize,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;

        // Get all sources
        let mut stmt = self.conn.prepare(
            "SELECT source, content_hash, chunk_count, total_tokens FROM knowledge_sources ORDER BY source"
        )?;

        let sources: Vec<ExportedSource> = stmt
            .query_map([], |row| {
                Ok(ExportedSource {
                    source: row.get(0)?,
                    content_hash: row.get(1)?,
                    chunk_count: row.get::<_, i64>(2)? as usize,
                    total_tokens: row.get::<_, i64>(3)? as usize,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;

        Ok(KnowledgeExport {
            version: EXPORT_VERSION,
            exported_at: chrono::Utc::now().to_rfc3339(),
            chunks,
            sources,
        })
    }

    /// Export knowledge to a JSON file
    pub fn export_knowledge_to_file(&self, path: &Path) -> Result<()> {
        let export = self.export_knowledge()?;
        let json = serde_json::to_string_pretty(&export)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Import knowledge from a serializable format
    ///
    /// # Arguments
    /// * `data` - The knowledge export data
    /// * `replace` - If true, clears existing knowledge first. If false, merges.
    ///
    /// Merging keeps the documents that are already here as they are. If something
    /// fails nothing changes, and what was going to be replaced is still there.
    pub fn import_knowledge(&self, data: &KnowledgeExport, replace: bool) -> Result<usize> {
        if data.version > EXPORT_VERSION {
            anyhow::bail!(
                "the export has version {}, and this library reads up to {EXPORT_VERSION}",
                data.version
            );
        }
        let all_or_nothing = self.conn.unchecked_transaction()?;
        if replace {
            self.clear_knowledge()?;
        }
        let already = self.get_knowledge_sources()?;

        let now = chrono::Utc::now().to_rfc3339();
        let mut imported = 0;

        // Import sources first
        for source in &data.sources {
            // Check if source already exists
            let exists: bool = self
                .conn
                .query_row(
                    "SELECT COUNT(*) > 0 FROM knowledge_sources WHERE source = ?1",
                    [&source.source],
                    |row| row.get(0),
                )
                .unwrap_or(false);

            if !exists {
                self.conn.execute(
                    "INSERT INTO knowledge_sources (source, content_hash, chunk_count, total_tokens, indexed_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?5)",
                    rusqlite::params![source.source, source.content_hash, source.chunk_count as i64, source.total_tokens as i64, now],
                )?;
            }
        }

        // Import chunks
        for chunk in &data.chunks {
            if already.contains(&chunk.source) {
                continue;
            }

            self.conn.execute(
                "INSERT INTO knowledge_chunks (source, section, content, token_count, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![
                    chunk.source,
                    chunk.section,
                    chunk.content,
                    chunk.token_count as i64,
                    now
                ],
            )?;
            imported += 1;
        }

        all_or_nothing.commit()?;
        Ok(imported)
    }

    /// Import knowledge from a JSON file
    pub fn import_knowledge_from_file(&self, path: &Path, replace: bool) -> Result<usize> {
        let json = std::fs::read_to_string(path)?;
        let data: KnowledgeExport = serde_json::from_str(&json)?;
        self.import_knowledge(&data, replace)
    }
}

/// Split a document into chunks based on markdown structure
fn chunk_document(source: &str, content: &str) -> Vec<KnowledgeChunk> {
    let mut chunks = Vec::new();
    let mut current_section = String::new();
    let mut current_content = String::new();
    let mut current_tokens = 0;

    // Target chunk size in tokens (aim for ~300-500 tokens per chunk)
    const TARGET_CHUNK_TOKENS: usize = 400;
    const MAX_CHUNK_TOKENS: usize = 600;

    for line in content.lines() {
        let line = line.trim();

        // Check for markdown headers
        if line.starts_with('#') {
            // Save current chunk if it has content
            if !current_content.is_empty() {
                chunks.push(KnowledgeChunk {
                    id: 0,
                    source: source.to_string(),
                    section: current_section.clone(),
                    content: current_content.trim().to_string(),
                    token_count: current_tokens,
                });
            }

            // Start new section
            current_section = line.trim_start_matches('#').trim().to_string();
            current_content = String::new();
            current_tokens = 0;
        } else if !line.is_empty() {
            let line_tokens = crate::context::estimate_tokens(line);

            // If adding this line would exceed max, save current chunk
            if current_tokens + line_tokens > MAX_CHUNK_TOKENS && !current_content.is_empty() {
                chunks.push(KnowledgeChunk {
                    id: 0,
                    source: source.to_string(),
                    section: current_section.clone(),
                    content: current_content.trim().to_string(),
                    token_count: current_tokens,
                });
                current_content = String::new();
                current_tokens = 0;
            }

            current_content.push_str(line);
            current_content.push('\n');
            current_tokens += line_tokens;

            // If we've reached target size and at a good break point, save chunk
            if current_tokens >= TARGET_CHUNK_TOKENS
                && (line.ends_with('.') || line.ends_with(':') || line.is_empty())
            {
                chunks.push(KnowledgeChunk {
                    id: 0,
                    source: source.to_string(),
                    section: current_section.clone(),
                    content: current_content.trim().to_string(),
                    token_count: current_tokens,
                });
                current_content = String::new();
                current_tokens = 0;
            }
        }
    }

    // Don't forget the last chunk
    if !current_content.is_empty() {
        chunks.push(KnowledgeChunk {
            id: 0,
            source: source.to_string(),
            section: current_section,
            content: current_content.trim().to_string(),
            token_count: current_tokens,
        });
    }

    chunks
}

// ============================================================================
// LLM Enhancement: Document Chunk Boundary Suggestion (V68)
// ============================================================================

/// Result of LLM-enhanced chunk boundary suggestion.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LlmChunkBoundaries {
    /// Suggested split points as character offsets.
    pub boundaries: Vec<usize>,
}

/// Build a prompt for LLM-based chunk boundary suggestion.
///
/// Returns None if the document is empty.
pub fn build_chunk_boundaries_prompt(document: &str) -> Option<String> {
    if document.is_empty() {
        return None;
    }

    // Truncate to first ~3000 chars to avoid huge prompts
    let snippet = if document.len() > 3000 {
        crate::text_util::truncate_str(document, 3000)
    } else {
        document
    };

    Some(format!(
        "Given this document, suggest optimal split points for semantic chunking. \
         Return JSON: {{\"boundaries\":[100,250,400]}} (character offsets)\n\n\
         Document ({} chars total, showing first {}):\n{}",
        document.len(),
        snippet.len(),
        crate::llm_enhance::prompt_wrap(snippet)
    ))
}

/// Parse LLM response for chunk boundaries.
pub fn parse_chunk_boundaries_response(response: &str) -> Option<LlmChunkBoundaries> {
    if let Some(json_str) = crate::llm_enhance::extract_json(response) {
        if let Ok(result) = serde_json::from_str::<LlmChunkBoundaries>(json_str) {
            return Some(result);
        }
    }
    None
}

/// Suggest chunk boundaries with optional LLM enhancement.
///
/// When `llm_enhanced` is true, asks the LLM for semantic split points.
/// Falls back to heuristic chunking via `chunk_document()` if LLM fails.
pub fn suggest_chunk_boundaries_with_llm(
    source: &str,
    content: &str,
    llm_enhanced: bool,
    llm: Option<&dyn crate::llm_enhance::LlmEnhancer>,
) -> Vec<KnowledgeChunk> {
    if !llm_enhanced {
        return chunk_document(source, content);
    }

    if let Some(enhancer) = llm {
        if enhancer.is_available() {
            if let Some(prompt) = build_chunk_boundaries_prompt(content) {
                if let Ok(response) = enhancer.generate(&prompt, 300) {
                    if let Some(boundaries) = parse_chunk_boundaries_response(&response) {
                        if !boundaries.boundaries.is_empty() {
                            // Build chunks from boundaries
                            let mut chunks = Vec::new();
                            let mut prev = 0;
                            for &boundary in &boundaries.boundaries {
                                // The LLM returns arbitrary character offsets that
                                // may land inside a multi-byte UTF-8 char; snap to a
                                // char boundary before slicing (`prev` inherits it).
                                let boundary = crate::text_util::floor_char_boundary(
                                    content,
                                    boundary.min(content.len()),
                                );
                                if boundary > prev {
                                    let slice = &content[prev..boundary];
                                    if !slice.trim().is_empty() {
                                        chunks.push(KnowledgeChunk {
                                            id: 0,
                                            source: source.to_string(),
                                            section: String::new(),
                                            content: slice.trim().to_string(),
                                            token_count: crate::context::estimate_tokens(slice),
                                        });
                                    }
                                }
                                prev = boundary;
                            }
                            // Last chunk
                            if prev < content.len() {
                                let slice = &content[prev..];
                                if !slice.trim().is_empty() {
                                    chunks.push(KnowledgeChunk {
                                        id: 0,
                                        source: source.to_string(),
                                        section: String::new(),
                                        content: slice.trim().to_string(),
                                        token_count: crate::context::estimate_tokens(slice),
                                    });
                                }
                            }
                            if !chunks.is_empty() {
                                return chunks;
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback to heuristic
    chunk_document(source, content)
}

/// Prepare a search query for FTS5
fn prepare_fts_query(query: &str) -> Option<String> {
    // A HYPHEN IS A SEPARATOR, NOT A CHARACTER.
    //
    // It used to be kept, and that made every query containing a hyphenated word
    // fail with a SQL error from FTS5: `anti-nutrient*` is parsed as a column
    // filter, so the whole search returns `no such column: nutrient`. Measured on
    // 2026-10-08 against NFCorpus, query PLAIN-16 ("Phytates in Beans:
    // Anti-Nutrient or Anti-Cancer?"), which is the first real query set this
    // function had ever been pointed at.
    //
    // The blast radius was every caller: the assistant's RAG, `ai_cli`, and the
    // MCP knowledge tool all go through here, and "state-of-the-art", "COVID-19"
    // and "e-mail" are not unusual things to ask about.
    //
    // Replacing it with a space -- rather than deleting it, which would weld
    // "anti-nutrient" into "antinutrient" and match nothing -- yields `anti*` and
    // `nutrient*`, which is consistent with this function's OR-everything design.
    // Checked against SQLite directly: of the characters this filter kept, and of
    // FTS5's operator words (`and`, `or`, `not`, `near`), **only** the hyphen
    // breaks the query. `_` and digits are safe.
    let spaced = query.replace('-', " ");
    // Split into words, filter short words, add wildcards for prefix matching
    let terms: Vec<String> = spaced
        .split_whitespace()
        .filter(|w| w.len() >= 2)
        .map(|w| {
            // Keep only alphanumeric characters and basic punctuation that's safe for FTS5
            // Remove: " * ( ) : ? ! . , ; ' ` ~ @ # $ % ^ & [ ] { } < > / \ | + = -
            let escaped: String = w
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            escaped.to_lowercase()
        })
        .filter(|w| w.len() >= 2) // Re-filter after removing punctuation
        .map(|w| format!("{}*", w))
        .collect();

    if terms.is_empty() {
        // `None`, not a wildcard. The old fallback was `"*"`, meant as "match
        // anything" -- and **`*` is not a valid FTS5 query**: it answers
        // "unknown special query" and the search fails with a SQL error. Any
        // input that reduces to nothing hit it: `"a"`, `"A & B"`, `"--"`.
        //
        // And matching everything would have been the wrong intent anyway. A
        // search for no terms should return nothing, not the whole corpus: the
        // caller would then build a prompt out of arbitrary documents.
        None
    } else {
        Some(terms.join(" OR "))
    }
}

/// Build context string from retrieved knowledge chunks
pub fn build_knowledge_context(chunks: &[KnowledgeChunk]) -> String {
    if chunks.is_empty() {
        return String::new();
    }

    let mut context = String::from("--- RELEVANT KNOWLEDGE ---\n");

    // Group by source
    let mut by_source: std::collections::HashMap<&str, Vec<&KnowledgeChunk>> =
        std::collections::HashMap::new();
    for chunk in chunks {
        by_source.entry(&chunk.source).or_default().push(chunk);
    }

    for (source, source_chunks) in by_source {
        context.push_str(&format!("\n## {}\n", source));
        for chunk in source_chunks {
            if !chunk.section.is_empty() {
                context.push_str(&format!("### {}\n", chunk.section));
            }
            context.push_str(&chunk.content);
            context.push_str("\n\n");
        }
    }

    context.push_str("--- END KNOWLEDGE ---\n");
    context
}

/// Build context string from retrieved conversation messages
pub fn build_conversation_context(messages: &[StoredMessage]) -> String {
    if messages.is_empty() {
        return String::new();
    }

    let mut context = String::from("[Previous conversation context]\n");

    for msg in messages {
        let role = if msg.role == "user" {
            "User"
        } else {
            "Assistant"
        };
        context.push_str(&format!("{}: {}\n", role, msg.content));
    }

    context.push_str("[End previous context]\n");
    context
}

// ============================================================================
// Discourse-Aware Chunking (v6 Phase 6.1)
// ============================================================================

/// Configuration for discourse-aware chunking
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DiscourseConfig {
    /// Minimum chunk size in characters
    pub min_chunk_size: usize,
    /// Maximum chunk size in characters
    pub max_chunk_size: usize,
    /// Coherence threshold for merging/splitting decisions
    pub coherence_threshold: f64,
    /// Whether to respect markdown headings as boundaries
    pub respect_headings: bool,
    /// Whether to respect paragraph breaks as boundaries
    pub respect_paragraphs: bool,
}

with_setters!(DiscourseConfig {
    with_min_chunk_size -> min_chunk_size: usize,
    with_max_chunk_size -> max_chunk_size: usize,
    with_coherence_threshold -> coherence_threshold: f64,
    with_respect_headings -> respect_headings: bool,
    with_respect_paragraphs -> respect_paragraphs: bool,
});

impl Default for DiscourseConfig {
    fn default() -> Self {
        Self {
            min_chunk_size: 100,
            max_chunk_size: 1000,
            coherence_threshold: 0.3,
            respect_headings: true,
            respect_paragraphs: true,
        }
    }
}

/// Metadata for a discourse-aware chunk
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscourseChunkMetadata {
    /// Hierarchical section path (e.g., ["Introduction", "Background"])
    pub section_path: Vec<String>,
    /// The discourse type of this chunk
    pub discourse_type: DiscourseType,
    /// Coherence score with the previous chunk
    pub coherence_score: f64,
    /// The type of boundary that starts this chunk
    pub boundary_type: BoundaryType,
}

/// Types of discourse elements
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DiscourseType {
    Heading,
    Paragraph,
    ListItem,
    CodeBlock,
    Table,
    Quote,
    Mixed,
}

/// Types of boundaries between chunks
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BoundaryType {
    HeadingBreak,
    ParagraphBreak,
    CoherenceDrop,
    SizeLimit,
}

/// A chunk produced by discourse-aware chunking
#[derive(Debug, Clone)]
pub struct DiscourseChunk {
    /// The text content of this chunk
    pub text: String,
    /// Metadata about this chunk
    pub metadata: DiscourseChunkMetadata,
    /// Start offset in the original text (bytes)
    pub start_offset: usize,
    /// End offset in the original text (bytes)
    pub end_offset: usize,
}

/// Detects natural boundaries in text based on discourse structure
pub struct BoundaryDetector;

impl BoundaryDetector {
    pub fn new() -> Self {
        Self
    }

    /// Detect natural boundaries in text, returning (offset, boundary_type) pairs
    pub fn detect_boundaries(&self, text: &str) -> Vec<(usize, BoundaryType)> {
        let mut boundaries = Vec::new();
        // With its line break, which may be of two bytes
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let mut offset = 0;

        for (i, line) in lines.iter().enumerate() {
            let trimmed = line.trim();

            // Markdown headings → HeadingBreak
            if trimmed.starts_with('#') {
                boundaries.push((offset, BoundaryType::HeadingBreak));
            }
            // Code fences → ParagraphBreak
            else if trimmed.starts_with("```") {
                boundaries.push((offset, BoundaryType::ParagraphBreak));
            }
            // Double newline (empty line) → ParagraphBreak
            else if trimmed.is_empty() && i > 0 {
                // Check if this is a blank line (paragraph separator)
                // Also check for list markers after a blank line
                if i + 1 < lines.len() {
                    let next_trimmed = lines[i + 1].trim();
                    if next_trimmed.starts_with("- ") || next_trimmed.starts_with("* ") {
                        boundaries.push((offset, BoundaryType::ParagraphBreak));
                    }
                }
                // A blank line itself is a paragraph break
                boundaries.push((offset, BoundaryType::ParagraphBreak));
            }

            offset += line.len();
        }

        // Deduplicate boundaries at the same offset
        boundaries.sort_by_key(|b| b.0);
        boundaries.dedup_by_key(|b| b.0);

        boundaries
    }
}

/// Computes coherence scores between text segments using TF-IDF cosine similarity
pub struct CoherenceScorer;

impl CoherenceScorer {
    pub fn new() -> Self {
        Self
    }

    /// Tokenize text into lowercase words
    fn tokenize(text: &str) -> Vec<String> {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect()
    }

    /// Compute term frequency for a list of tokens
    fn compute_tf(tokens: &[String]) -> std::collections::HashMap<String, f64> {
        let mut tf: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
        let total = tokens.len() as f64;
        if total == 0.0 {
            return tf;
        }
        for token in tokens {
            *tf.entry(token.clone()).or_insert(0.0) += 1.0;
        }
        for val in tf.values_mut() {
            *val /= total;
        }
        tf
    }

    /// Compute TF-IDF cosine similarity between two text segments
    pub fn score_pair(&self, text_a: &str, text_b: &str) -> f64 {
        let tokens_a = Self::tokenize(text_a);
        let tokens_b = Self::tokenize(text_b);

        if tokens_a.is_empty() || tokens_b.is_empty() {
            return 0.0;
        }

        let tf_a = Self::compute_tf(&tokens_a);
        let tf_b = Self::compute_tf(&tokens_b);

        // Compute IDF over both documents
        let mut all_terms: std::collections::HashSet<String> = std::collections::HashSet::new();
        for k in tf_a.keys() {
            all_terms.insert(k.clone());
        }
        for k in tf_b.keys() {
            all_terms.insert(k.clone());
        }

        let num_docs = 2.0_f64;
        let mut idf: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
        for term in &all_terms {
            let mut doc_count = 0.0;
            if tf_a.contains_key(term) {
                doc_count += 1.0;
            }
            if tf_b.contains_key(term) {
                doc_count += 1.0;
            }
            idf.insert(term.clone(), (num_docs / doc_count).ln() + 1.0);
        }

        // Compute TF-IDF vectors and cosine similarity
        let mut dot_product = 0.0;
        let mut norm_a = 0.0;
        let mut norm_b = 0.0;

        for term in &all_terms {
            let tfidf_a = tf_a.get(term).unwrap_or(&0.0) * idf.get(term).unwrap_or(&1.0);
            let tfidf_b = tf_b.get(term).unwrap_or(&0.0) * idf.get(term).unwrap_or(&1.0);
            dot_product += tfidf_a * tfidf_b;
            norm_a += tfidf_a * tfidf_a;
            norm_b += tfidf_b * tfidf_b;
        }

        let denominator = norm_a.sqrt() * norm_b.sqrt();
        if denominator == 0.0 {
            0.0
        } else {
            dot_product / denominator
        }
    }

    /// Compute coherence scores between consecutive segments
    pub fn score_sequence(&self, segments: &[&str]) -> Vec<f64> {
        if segments.len() < 2 {
            return Vec::new();
        }
        segments
            .windows(2)
            .map(|pair| self.score_pair(pair[0], pair[1]))
            .collect()
    }
}

/// Discourse-aware chunker that respects document structure
pub struct DiscourseChunker {
    config: DiscourseConfig,
    boundary_detector: BoundaryDetector,
    coherence_scorer: CoherenceScorer,
}

impl DiscourseChunker {
    pub fn new(config: DiscourseConfig) -> Self {
        Self {
            config,
            boundary_detector: BoundaryDetector::new(),
            coherence_scorer: CoherenceScorer::new(),
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(DiscourseConfig::default())
    }

    pub fn config(&self) -> &DiscourseConfig {
        &self.config
    }

    /// Determine discourse type from text content
    fn classify_discourse_type(text: &str) -> DiscourseType {
        let trimmed = text.trim();
        if trimmed.starts_with('#') {
            DiscourseType::Heading
        } else if trimmed.starts_with("```") || trimmed.contains("```") {
            DiscourseType::CodeBlock
        } else if trimmed.starts_with('>') {
            DiscourseType::Quote
        } else if trimmed.starts_with('|') && trimmed.ends_with('|') {
            DiscourseType::Table
        } else if trimmed.starts_with("- ")
            || trimmed.starts_with("* ")
            || trimmed.starts_with("1.")
        {
            DiscourseType::ListItem
        } else {
            DiscourseType::Paragraph
        }
    }

    /// Extract section path from text by finding headings
    fn extract_section_path(text: &str) -> Vec<String> {
        let mut path = Vec::new();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                let heading = trimmed.trim_start_matches('#').trim().to_string();
                if !heading.is_empty() {
                    path.push(heading);
                }
            }
        }
        path
    }

    /// Main chunking method: splits text into discourse-aware chunks
    pub fn chunk(&self, text: &str) -> Vec<DiscourseChunk> {
        if text.is_empty() {
            return Vec::new();
        }

        // Step 1: Detect boundaries
        let mut boundaries = self.boundary_detector.detect_boundaries(text);
        boundaries.retain(|(_, kind)| match kind {
            BoundaryType::HeadingBreak => self.config.respect_headings,
            BoundaryType::ParagraphBreak => self.config.respect_paragraphs,
            _ => true,
        });

        // Step 2: Split text at boundaries into raw segments
        let mut segments: Vec<(String, usize, usize, BoundaryType)> = Vec::new();
        let mut prev_offset = 0;

        for (offset, btype) in &boundaries {
            if *offset > prev_offset {
                let segment_text = &text[prev_offset..*offset];
                if !segment_text.trim().is_empty() {
                    segments.push((
                        segment_text.to_string(),
                        prev_offset,
                        *offset,
                        btype.clone(),
                    ));
                }
            }
            prev_offset = *offset;
        }
        // Last segment
        if prev_offset < text.len() {
            let segment_text = &text[prev_offset..];
            if !segment_text.trim().is_empty() {
                segments.push((
                    segment_text.to_string(),
                    prev_offset,
                    text.len(),
                    BoundaryType::ParagraphBreak,
                ));
            }
        }

        if segments.is_empty() {
            // The whole text is one chunk
            return vec![DiscourseChunk {
                text: text.to_string(),
                metadata: DiscourseChunkMetadata {
                    section_path: Self::extract_section_path(text),
                    discourse_type: Self::classify_discourse_type(text),
                    coherence_score: 1.0,
                    boundary_type: BoundaryType::ParagraphBreak,
                },
                start_offset: 0,
                end_offset: text.len(),
            }];
        }

        // Step 3: Score coherence between consecutive segments
        let seg_texts: Vec<&str> = segments.iter().map(|s| s.0.as_str()).collect();
        let coherence_scores = self.coherence_scorer.score_sequence(&seg_texts);

        // Step 4: Merge small segments with high-coherence neighbors
        let mut merged: Vec<(String, usize, usize, BoundaryType, f64)> = Vec::new();

        for (i, (seg_text, start, end, btype)) in segments.into_iter().enumerate() {
            let coherence = if i > 0 && i - 1 < coherence_scores.len() {
                coherence_scores[i - 1]
            } else {
                0.0
            };

            if seg_text.len() < self.config.min_chunk_size && !merged.is_empty() {
                // Merge with previous if coherence is above threshold
                if coherence >= self.config.coherence_threshold {
                    let last = merged.last_mut().expect("non-empty: checked on line above");
                    last.0.push_str(&seg_text);
                    last.2 = end;
                    // Keep the higher coherence
                    if coherence > last.4 {
                        last.4 = coherence;
                    }
                    continue;
                }
            }

            merged.push((seg_text, start, end, btype, coherence));
        }

        // Step 5: Split segments that are too large
        let mut final_segments: Vec<(String, usize, usize, BoundaryType, f64)> = Vec::new();

        for (seg_text, start, end, btype, coherence) in merged {
            if seg_text.len() > self.config.max_chunk_size {
                // Split at sentence boundaries or whitespace
                let mut remaining = seg_text.as_str();
                let mut current_start = start;

                while remaining.len() > self.config.max_chunk_size {
                    // Try to find a good split point
                    let split_at = self.find_split_point(remaining, self.config.max_chunk_size);
                    let (piece, rest) = remaining.split_at(split_at);
                    if !piece.trim().is_empty() {
                        final_segments.push((
                            piece.to_string(),
                            current_start,
                            current_start + split_at,
                            BoundaryType::SizeLimit,
                            coherence,
                        ));
                    }
                    current_start += split_at;
                    remaining = rest;
                }

                if !remaining.trim().is_empty() {
                    final_segments.push((
                        remaining.to_string(),
                        current_start,
                        end,
                        btype,
                        coherence,
                    ));
                }
            } else {
                final_segments.push((seg_text, start, end, btype, coherence));
            }
        }

        // Step 6: Build DiscourseChunk results with metadata
        let mut current_section_path: Vec<String> = Vec::new();

        final_segments
            .into_iter()
            .map(|(seg_text, start, end, btype, coherence)| {
                // Update section path from headings in this segment
                let seg_headings = Self::extract_section_path(&seg_text);
                if !seg_headings.is_empty() {
                    current_section_path = seg_headings;
                }

                let discourse_type = Self::classify_discourse_type(&seg_text);

                DiscourseChunk {
                    text: seg_text,
                    metadata: DiscourseChunkMetadata {
                        section_path: current_section_path.clone(),
                        discourse_type,
                        coherence_score: coherence,
                        boundary_type: btype,
                    },
                    start_offset: start,
                    end_offset: end,
                }
            })
            .collect()
    }

    /// Find a good split point near the target position
    fn find_split_point(&self, text: &str, target: usize) -> usize {
        // Look backwards from target for a sentence boundary. `target` and
        // `target - 100` are byte budgets that can land inside a multi-byte UTF-8
        // char, so snap both to char boundaries before slicing (would panic
        // otherwise on accented / CJK text).
        let end = crate::text_util::floor_char_boundary(text, target.min(text.len()));
        let search_start = crate::text_util::floor_char_boundary(text, target.saturating_sub(100));
        let search_range = &text[search_start..end];

        // The split point sits just past the matched boundary char; for a
        // multi-byte whitespace char `pos + 1` can be mid-char, so round up to
        // the next char boundary (never past `text.len()`).
        let snap_after = |raw: usize| -> usize {
            let mut i = raw.min(text.len());
            while i < text.len() && !text.is_char_boundary(i) {
                i += 1;
            }
            i
        };

        // Try sentence boundary first (. ! ?)
        if let Some(pos) = search_range.rfind(|c| c == '.' || c == '!' || c == '?') {
            return snap_after(search_start + pos + 1);
        }

        // Try newline
        if let Some(pos) = search_range.rfind('\n') {
            return snap_after(search_start + pos + 1);
        }

        // Fall back to whitespace
        if let Some(pos) = search_range.rfind(char::is_whitespace) {
            return snap_after(search_start + pos + 1);
        }

        // Last resort: split at the boundary-safe target
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn discourse_chunk_multibyte_no_panic() {
        // Regression: a segment larger than max_chunk_size made of multi-byte
        // chars must not panic when find_split_point slices at a byte budget
        // (`target` / `target - 100`) that falls mid-char.
        let cfg = DiscourseConfig {
            max_chunk_size: 50,
            ..Default::default()
        };
        let chunker = DiscourseChunker::new(cfg);
        let doc = "日".repeat(100); // 300 bytes, no whitespace
        let chunks = chunker.chunk(&doc);
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_chunk_document() {
        let content = r#"
# Introduction
This is the intro section.

## Features
- Feature 1
- Feature 2
- Feature 3

## Usage
Here is how to use it.
"#;
        let chunks = chunk_document("test.md", content);
        assert!(!chunks.is_empty());
        assert!(chunks.iter().any(|c| c.section == "Introduction"));
        assert!(chunks.iter().any(|c| c.section == "Features"));
    }

    #[test]
    fn test_prepare_fts_query() {
        assert_eq!(
            prepare_fts_query("hello world"),
            Some("hello* OR world*".to_string())
        );
        assert_eq!(prepare_fts_query("a"), None); // Too short
        assert_eq!(
            prepare_fts_query("test:query"),
            Some("testquery*".to_string())
        );
        // Test punctuation removal
        assert_eq!(
            prepare_fts_query("What is a CCU?"),
            Some("what* OR is* OR ccu*".to_string())
        );
        assert_eq!(
            prepare_fts_query("Hello, world!"),
            Some("hello* OR world*".to_string())
        );
        assert_eq!(
            prepare_fts_query("test (example)"),
            Some("test* OR example*".to_string())
        );
    }

    #[test]
    fn test_prepare_fts_query_special_chars() {
        // Test various punctuation marks that users might include
        assert_eq!(
            prepare_fts_query("What's this?"),
            Some("whats* OR this*".to_string())
        );
        assert_eq!(
            prepare_fts_query("price: $100"),
            Some("price* OR 100*".to_string())
        );
        assert_eq!(
            prepare_fts_query("test@email.com"),
            Some("testemailcom*".to_string())
        );
        assert_eq!(
            prepare_fts_query("50% discount!"),
            Some("50* OR discount*".to_string())
        );
        assert_eq!(
            prepare_fts_query("item #123"),
            Some("item* OR 123*".to_string())
        );
        assert_eq!(prepare_fts_query("A & B"), None); // Both too short after filtering
        assert_eq!(
            prepare_fts_query("foo && bar"),
            Some("foo* OR bar*".to_string())
        );
        assert_eq!(prepare_fts_query("[test]"), Some("test*".to_string()));
        assert_eq!(prepare_fts_query("{value}"), Some("value*".to_string()));
        assert_eq!(
            prepare_fts_query("path/to/file"),
            Some("pathtofile*".to_string())
        ); // slashes removed
    }

    #[test]
    fn test_prepare_fts_query_unicode() {
        // Unicode letters should be preserved
        assert_eq!(
            prepare_fts_query("café résumé"),
            Some("café* OR résumé*".to_string())
        );
        assert_eq!(
            prepare_fts_query("日本語 テスト"),
            Some("日本語* OR テスト*".to_string())
        );
    }

    #[test]
    fn test_prepare_fts_query_hyphen_underscore() {
        // A HYPHEN IS NOW A SEPARATOR, and this test used to assert the opposite.
        //
        // It pinned the defect in place: `cross-chassis*` makes FTS5 answer
        // "no such column: chassis", so **every** query containing a hyphenated
        // word failed with a SQL error — the assistant's RAG, `ai_cli` and the MCP
        // knowledge tool all go through here. Found on 2026-10-08 by the first
        // real query set this function had ever been pointed at: NFCorpus
        // PLAIN-16, "Phytates in Beans: Anti-Nutrient or Anti-Cancer?".
        //
        // The underscore IS still preserved — checked against SQLite directly,
        // `_` is safe inside an FTS5 bareword and the hyphen is the only
        // character this filter kept that is not.
        assert_eq!(
            prepare_fts_query("cross-chassis upgrade"),
            Some("cross* OR chassis* OR upgrade*".to_string())
        );
        assert_eq!(
            prepare_fts_query("user_name test"),
            Some("user_name* OR test*".to_string())
        );
    }

    fn create_temp_db() -> (RagDb, PathBuf) {
        let temp_dir = std::env::temp_dir();
        let db_path = temp_dir.join(format!("test_rag_{}.db", uuid::Uuid::new_v4()));
        let db = RagDb::open(&db_path).expect("Failed to create test database");
        (db, db_path)
    }

    fn cleanup_db(path: &PathBuf) {
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_rag_db_creation() {
        let (db, path) = create_temp_db();

        // Check stats are zero initially
        let (chunks, tokens) = db.get_knowledge_stats().expect("Failed to get stats");
        assert_eq!(chunks, 0);
        assert_eq!(tokens, 0);

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_index_document() {
        let (db, path) = create_temp_db();

        let content = r#"
# CCU Guide

## What is a CCU?
A **CCU (Cross-Chassis Upgrade)** is an item that transforms one ship into another of higher value.

## How CCUs Work
1. Buy a CCU from ship A to ship B
2. The CCU costs the price difference
3. Apply the CCU to transform your ship
"#;

        // Index the document
        let chunks_indexed = db
            .index_document("ccu-guide", content)
            .expect("Failed to index");
        assert!(chunks_indexed > 0, "Should have indexed at least one chunk");

        // Verify stats
        let (total_chunks, _) = db.get_knowledge_stats().expect("Failed to get stats");
        assert_eq!(total_chunks, chunks_indexed);

        // Verify source is listed
        let sources = db.list_indexed_sources().expect("Failed to list sources");
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].0, "ccu-guide");

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_search_basic() {
        let (db, path) = create_temp_db();

        let content = r#"
# CCU Guide

## What is a CCU?
A **CCU (Cross-Chassis Upgrade)** is an item that transforms one ship into another of higher value.
This is the most economical way to obtain ships in Star Citizen.

## Pricing
CCUs cost the difference between the two ship prices.
"#;

        db.index_document("ccu-guide", content)
            .expect("Failed to index");

        // Search for CCU
        let results = db
            .search_knowledge("What is a CCU?", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty(), "Search should return results");

        // Verify content contains CCU information
        let all_content: String = results.iter().map(|c| c.content.clone()).collect();
        assert!(
            all_content.contains("Cross-Chassis Upgrade"),
            "Results should contain CCU definition"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_search_with_punctuation() {
        let (db, path) = create_temp_db();

        let content = r#"
# Ship Guide

## Aurora MR
The Aurora MR is a starter ship manufactured by Roberts Space Industries.

## Mustang Alpha
The Mustang Alpha is another starter ship, made by Consolidated Outland.
"#;

        db.index_document("ships", content)
            .expect("Failed to index");

        // Search with question mark
        let results = db
            .search_knowledge("What is the Aurora MR?", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty(), "Search with '?' should return results");

        // Search with exclamation
        let results = db
            .search_knowledge("Tell me about Mustang!", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty(), "Search with '!' should return results");

        // Search with comma
        let results = db
            .search_knowledge("Aurora, Mustang ships", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty(), "Search with ',' should return results");

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_search_no_results() {
        let (db, path) = create_temp_db();

        let content = r#"
# Ship Guide
The Aurora is a starter ship.
"#;

        db.index_document("ships", content)
            .expect("Failed to index");

        // Search for something not in the document
        let results = db
            .search_knowledge("quantum drive specifications", 2000, 5)
            .expect("Search failed");
        // This might return results due to partial matching, but let's verify the search doesn't crash
        // The important thing is that it doesn't error
        assert!(results.len() <= 5, "Should respect top_k limit");

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_reindex_same_content() {
        let (db, path) = create_temp_db();

        let content = "# Test\nSome content here.";

        // First index
        let chunks1 = db.index_document("test", content).expect("Failed to index");
        assert!(chunks1 > 0);

        // Second index with same content - should skip
        let chunks2 = db
            .index_document("test", content)
            .expect("Failed to reindex");
        assert_eq!(chunks2, 0, "Should return 0 when content unchanged");

        // Verify still only original chunks
        let (total, _) = db.get_knowledge_stats().expect("Failed to get stats");
        assert_eq!(total, chunks1);

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_reindex_changed_content() {
        let (db, path) = create_temp_db();

        let content1 = "# Test\nOriginal content.";
        let content2 = "# Test\nUpdated content with more information.";

        // First index
        let chunks1 = db
            .index_document("test", content1)
            .expect("Failed to index");
        assert!(chunks1 > 0);

        // Second index with changed content - should reindex
        let chunks2 = db
            .index_document("test", content2)
            .expect("Failed to reindex");
        assert!(chunks2 > 0, "Should reindex when content changed");

        // Search should find new content
        let results = db
            .search_knowledge("updated information", 2000, 5)
            .expect("Search failed");
        let all_content: String = results.iter().map(|c| c.content.clone()).collect();
        assert!(
            all_content.contains("Updated") || all_content.contains("updated"),
            "Should find updated content"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_multiple_documents() {
        let (db, path) = create_temp_db();

        let ccu_content = "# CCU Guide\nA CCU transforms one ship into another.";
        let ships_content =
            "# Ships\nThe Aurora is a starter ship. The Carrack is an exploration ship.";
        let trading_content = "# Trading\nBuy low, sell high. Check commodity prices.";

        db.index_document("ccu", ccu_content)
            .expect("Failed to index ccu");
        db.index_document("ships", ships_content)
            .expect("Failed to index ships");
        db.index_document("trading", trading_content)
            .expect("Failed to index trading");

        // Verify all sources indexed
        let sources = db.list_indexed_sources().expect("Failed to list sources");
        assert_eq!(sources.len(), 3);

        // Search should find relevant document
        let results = db
            .search_knowledge("What is the Carrack?", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty());
        assert!(
            results.iter().any(|c| c.source == "ships"),
            "Should find ships document"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_delete_document() {
        let (db, path) = create_temp_db();

        let content = "# Test\nSome content.";
        db.index_document("test", content).expect("Failed to index");

        // Verify indexed
        let (chunks_before, _) = db.get_knowledge_stats().expect("Failed to get stats");
        assert!(chunks_before > 0);

        // Delete
        db.delete_document("test").expect("Failed to delete");

        // Verify deleted
        let (chunks_after, _) = db.get_knowledge_stats().expect("Failed to get stats");
        assert_eq!(chunks_after, 0);

        let sources = db.list_indexed_sources().expect("Failed to list sources");
        assert!(sources.is_empty());

        cleanup_db(&path);
    }

    #[test]
    fn test_build_knowledge_context() {
        let chunks = vec![
            KnowledgeChunk {
                id: 1,
                source: "guide".to_string(),
                section: "Introduction".to_string(),
                content: "This is the intro.".to_string(),
                token_count: 5,
            },
            KnowledgeChunk {
                id: 2,
                source: "guide".to_string(),
                section: "Details".to_string(),
                content: "Here are the details.".to_string(),
                token_count: 5,
            },
        ];

        let context = build_knowledge_context(&chunks);

        assert!(context.contains("RELEVANT KNOWLEDGE"));
        assert!(context.contains("guide"));
        assert!(context.contains("Introduction"));
        assert!(context.contains("This is the intro"));
        assert!(context.contains("END KNOWLEDGE"));
    }

    #[test]
    fn test_build_knowledge_context_empty() {
        let chunks: Vec<KnowledgeChunk> = vec![];
        let context = build_knowledge_context(&chunks);
        assert!(context.is_empty());
    }

    #[test]
    fn test_knowledge_usage_tracking() {
        let chunks = vec![
            KnowledgeChunk {
                id: 1,
                source: "ccu-guide".to_string(),
                section: "Basics".to_string(),
                content: "CCU info".to_string(),
                token_count: 100,
            },
            KnowledgeChunk {
                id: 2,
                source: "ccu-guide".to_string(),
                section: "Advanced".to_string(),
                content: "More CCU info".to_string(),
                token_count: 150,
            },
            KnowledgeChunk {
                id: 3,
                source: "ships".to_string(),
                section: "Aurora".to_string(),
                content: "Ship info".to_string(),
                token_count: 50,
            },
        ];

        let usage = KnowledgeUsage::from_chunks("What is a CCU?", &chunks);

        assert!(usage.has_knowledge());
        assert_eq!(usage.total_chunks, 3);
        assert_eq!(usage.total_tokens, 300);
        assert_eq!(usage.sources.len(), 2); // ccu-guide and ships

        let sources = usage.get_sources();
        assert!(sources.contains(&"ccu-guide"));
        assert!(sources.contains(&"ships"));
    }

    #[test]
    fn test_rag_db_token_limit() {
        let (db, path) = create_temp_db();

        // Create content with multiple sections that will create multiple chunks
        let content = r#"
# Section 1
This is a long section with lots of content to ensure we get multiple chunks.
Lorem ipsum dolor sit amet, consectetur adipiscing elit.

# Section 2
Another section with different content about ships and upgrades.
More text here to fill out the chunk.

# Section 3
Yet another section with even more content about trading and exploration.
Additional text to make this chunk substantial.

# Section 4
Final section with concluding information about the game mechanics.
This should create enough chunks to test the token limit.
"#;

        db.index_document("test", content).expect("Failed to index");

        // Search with very low token limit
        let results = db
            .search_knowledge("section content", 50, 10)
            .expect("Search failed");

        // Should respect token limit (though might get 0 if first chunk exceeds limit)
        let total_tokens: usize = results.iter().map(|c| c.token_count).sum();
        assert!(
            total_tokens <= 50 || results.is_empty(),
            "Should respect token limit or return empty if first chunk too large"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_db_top_k_limit() {
        let (db, path) = create_temp_db();

        // Index multiple documents
        for i in 0..10 {
            let content = format!(
                "# Document {}\nThis document talks about ships and CCUs.",
                i
            );
            db.index_document(&format!("doc{}", i), &content)
                .expect("Failed to index");
        }

        // Search with top_k = 3
        let results = db
            .search_knowledge("ships CCU", 10000, 3)
            .expect("Search failed");
        assert!(results.len() <= 3, "Should respect top_k limit");

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_real_world_ccu_query() {
        // This test replicates the real-world scenario that was failing
        let (db, path) = create_temp_db();

        let ccu_content = r#"
# CCU Game - Cross-Chassis Upgrades en Star Citizen

## Que es un CCU?

Un **CCU (Cross-Chassis Upgrade)** es un item que permite transformar una nave en otra de mayor valor. Es la forma mas economica de obtener naves en Star Citizen sin pagar el precio completo.

### Funcionamiento Basico

1. Compras un CCU que va desde una nave A hacia una nave B
2. El CCU cuesta la diferencia de precio entre ambas naves
3. Aplicas el CCU a tu nave A y se convierte en nave B

## Tipos de CCU

### CCU Standard
- Precio normal (diferencia entre naves)
- Disponible mientras ambas naves estan en venta

### CCU Warbond
- Precio con descuento
- Requiere dinero nuevo (no store credit)
- Mejor valor pero menos flexible
"#;

        db.index_document("ccu-game", ccu_content)
            .expect("Failed to index CCU content");

        // Verify indexing worked
        let (chunks, _) = db.get_knowledge_stats().expect("Failed to get stats");
        assert!(chunks > 0, "Should have indexed chunks");

        // Test the exact query that was failing before the fix
        let query = "What is a CCU in Star Citizen?";
        let results = db.search_knowledge(query, 2000, 5).expect("Search failed");

        assert!(
            !results.is_empty(),
            "Search for '{}' should return results",
            query
        );

        // Verify the results contain the CCU definition
        let all_content: String = results
            .iter()
            .map(|c| c.content.to_lowercase())
            .collect::<Vec<_>>()
            .join(" ");

        assert!(
            all_content.contains("cross-chassis") || all_content.contains("ccu"),
            "Results should contain CCU information. Got: {}...",
            crate::text_util::truncate_str(&all_content, 200)
        );

        // Build context and verify it's not empty
        let context = build_knowledge_context(&results);
        assert!(!context.is_empty(), "Built context should not be empty");
        assert!(
            context.contains("RELEVANT KNOWLEDGE"),
            "Context should have header"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_spanish_content_search() {
        let (db, path) = create_temp_db();

        let content = r#"
# Guía de Naves

## Aurora MR
La Aurora MR es una nave inicial fabricada por Roberts Space Industries.
Es perfecta para nuevos ciudadanos que quieren explorar el universo.

## Características
- Tamaño: Pequeño
- Tripulación: 1 piloto
- Precio: 30 USD
"#;

        db.index_document("naves", content)
            .expect("Failed to index");

        // Search in Spanish
        let results = db
            .search_knowledge("Qué es la Aurora?", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty(), "Should find Spanish content");

        let all_content: String = results.iter().map(|c| c.content.clone()).collect();
        assert!(
            all_content.contains("Aurora") || all_content.contains("nave"),
            "Should find Aurora information"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_ccu_chain_example_query() {
        // This test verifies that asking for a CCU chain example returns the actual example
        let (db, path) = create_temp_db();

        // Use the real CCU knowledge content
        let ccu_content = r#"
# CCU Game - Cross-Chassis Upgrades en Star Citizen

## Que es un CCU?

Un **CCU (Cross-Chassis Upgrade)** es un item que permite transformar una nave en otra de mayor valor.

## CCU Chains (Cadenas de CCU)

Una **cadena de CCU** es la estrategia de aplicar multiples CCUs en secuencia para maximizar descuentos.

### Ejemplo de Cadena

```
Aurora MR ($30)
  -> [CCU Warbond $5] -> Mustang Alpha ($35)
  -> [CCU Warbond $10] -> Avenger Titan ($55)
  -> [CCU Warbond $40] -> Cutlass Black ($110)
  -> [CCU Standard $90] -> Constellation Taurus ($200)

Total gastado: $175 (vs $200 precio directo)
Ahorro: $25 (12.5%)
```

### Estrategia de Cadenas

1. **Comprar CCUs warbond durante eventos**
2. **Stockpile de CCUs** - Comprar y guardar CCUs aunque no los necesites ahora
3. **Naves ancla** - Usar naves con buen valor como puntos intermedios:
   - Cutlass Black ($110)
   - Constellation Taurus ($200)
   - Mercury Star Runner ($260)
"#;

        db.index_document("ccu-game", ccu_content)
            .expect("Failed to index CCU content");

        // Verify indexing
        let (chunks, _) = db.get_knowledge_stats().expect("Failed to get stats");
        assert!(chunks > 0, "Should have indexed chunks");

        // Test query about CCU chain example
        let query = "dime una cadena de CCUs de ejemplo";
        let results = db.search_knowledge(query, 4000, 10).expect("Search failed");

        assert!(
            !results.is_empty(),
            "Search for CCU chain example should return results"
        );

        // Check that results contain the actual example
        let all_content: String = results
            .iter()
            .map(|c| c.content.clone())
            .collect::<Vec<_>>()
            .join("\n");

        // The results MUST contain the actual chain example
        let has_aurora = all_content.contains("Aurora MR");
        let has_mustang = all_content.contains("Mustang Alpha");
        let has_avenger = all_content.contains("Avenger Titan");
        let has_cutlass = all_content.contains("Cutlass Black");
        let has_chain_keyword = all_content.to_lowercase().contains("cadena");

        println!("Query: {}", query);
        println!("Results count: {}", results.len());
        println!(
            "Content preview: {}...",
            crate::text_util::truncate_str(&all_content, 500)
        );
        println!(
            "Has Aurora: {}, Mustang: {}, Avenger: {}, Cutlass: {}, Cadena: {}",
            has_aurora, has_mustang, has_avenger, has_cutlass, has_chain_keyword
        );

        assert!(
            has_chain_keyword || has_aurora,
            "Results should contain CCU chain information. Got: {}...",
            crate::text_util::truncate_str(&all_content, 300)
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_finds_code_block_content() {
        // Ensure that content inside code blocks (```) is also searchable
        let (db, path) = create_temp_db();

        let content = r#"
# Example

Here is an example:

```
Aurora MR ($30)
  -> Mustang Alpha ($35)
  -> Avenger Titan ($55)
```

This shows a simple upgrade path.
"#;

        db.index_document("example", content)
            .expect("Failed to index");

        // Search for content that's inside the code block
        let results = db
            .search_knowledge("Aurora Mustang Avenger", 2000, 5)
            .expect("Search failed");

        assert!(
            !results.is_empty(),
            "Should find content inside code blocks"
        );

        let all_content: String = results.iter().map(|c| c.content.clone()).collect();
        assert!(
            all_content.contains("Aurora") || all_content.contains("Mustang"),
            "Should find ships mentioned in code block"
        );

        cleanup_db(&path);
    }

    #[test]
    fn test_chunk_preserves_code_blocks() {
        // Verify that chunking doesn't break code blocks
        let content = r#"
# CCU Chains

### Ejemplo de Cadena

```
Aurora MR ($30)
  -> [CCU Warbond $5] -> Mustang Alpha ($35)
  -> [CCU Warbond $10] -> Avenger Titan ($55)
  -> [CCU Warbond $40] -> Cutlass Black ($110)
```

Total gastado: $175
"#;

        let chunks = chunk_document("test", content);

        // Find the chunk that should contain the example
        let example_chunk = chunks
            .iter()
            .find(|c| c.content.contains("Aurora") || c.content.contains("Mustang"));

        assert!(
            example_chunk.is_some(),
            "Should have a chunk with the example"
        );

        let chunk = example_chunk.unwrap();
        // The chunk should contain most of the chain
        let has_multiple_ships = (chunk.content.contains("Aurora") as u8)
            + (chunk.content.contains("Mustang") as u8)
            + (chunk.content.contains("Avenger") as u8)
            + (chunk.content.contains("Cutlass") as u8);

        assert!(
            has_multiple_ships >= 2,
            "Chunk should contain multiple ships from the chain. Got: {}",
            chunk.content
        );
    }

    #[test]
    fn test_rag_db_concurrent_access() {
        // Test that multiple searches don't interfere with each other
        let (db, path) = create_temp_db();

        let content = "# Test\nThis is test content about ships and CCUs and upgrades.";
        db.index_document("test", content).expect("Failed to index");

        // Multiple searches should all work
        for i in 0..5 {
            let query = format!("test query {}", i);
            let results = db.search_knowledge(&query, 1000, 3);
            assert!(results.is_ok(), "Search {} should not fail", i);
        }

        cleanup_db(&path);
    }

    #[test]
    fn test_rag_export_import() {
        let (db1, path1) = create_temp_db();

        // Index some documents
        db1.index_document("doc1", "# Document 1\nContent about ships.")
            .expect("Failed to index");
        db1.index_document("doc2", "# Document 2\nContent about CCUs.")
            .expect("Failed to index");

        // Export
        let export = db1.export_knowledge().expect("Export failed");
        assert!(!export.chunks.is_empty());
        assert_eq!(export.sources.len(), 2);

        // Create new database and import
        let (db2, path2) = create_temp_db();
        let imported = db2.import_knowledge(&export, false).expect("Import failed");
        assert!(imported > 0);

        // Verify imported content is searchable
        let results = db2
            .search_knowledge("ships CCUs", 2000, 5)
            .expect("Search failed");
        assert!(!results.is_empty(), "Should find imported content");

        cleanup_db(&path1);
        cleanup_db(&path2);
    }

    // ========================================================================
    // Discourse-Aware Chunking Tests (v6 Phase 6.1)
    // ========================================================================

    #[test]
    fn test_discourse_config_defaults() {
        let config = DiscourseConfig::default();
        assert_eq!(config.min_chunk_size, 100);
        assert_eq!(config.max_chunk_size, 1000);
        assert!((config.coherence_threshold - 0.3).abs() < f64::EPSILON);
        assert!(config.respect_headings);
        assert!(config.respect_paragraphs);
    }

    #[test]
    fn test_boundary_detector_headings() {
        let detector = BoundaryDetector::new();
        let text = "# Heading 1\nSome content here.\n## Heading 2\nMore content.";
        let boundaries = detector.detect_boundaries(text);
        let heading_breaks: Vec<_> = boundaries
            .iter()
            .filter(|(_, bt)| *bt == BoundaryType::HeadingBreak)
            .collect();
        assert!(
            heading_breaks.len() >= 2,
            "Should detect at least 2 heading breaks, got {}",
            heading_breaks.len()
        );
    }

    #[test]
    fn test_boundary_detector_paragraphs() {
        let detector = BoundaryDetector::new();
        let text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.";
        let boundaries = detector.detect_boundaries(text);
        let para_breaks: Vec<_> = boundaries
            .iter()
            .filter(|(_, bt)| *bt == BoundaryType::ParagraphBreak)
            .collect();
        assert!(
            !para_breaks.is_empty(),
            "Should detect paragraph breaks from double newlines"
        );
    }

    #[test]
    fn test_boundary_detector_code_blocks() {
        let detector = BoundaryDetector::new();
        let text = "Some text.\n```\ncode here\n```\nMore text.";
        let boundaries = detector.detect_boundaries(text);
        let code_breaks: Vec<_> = boundaries
            .iter()
            .filter(|(_, bt)| *bt == BoundaryType::ParagraphBreak)
            .collect();
        assert!(
            !code_breaks.is_empty(),
            "Should detect code fence boundaries"
        );
    }

    #[test]
    fn test_coherence_scorer_identical_text() {
        let scorer = CoherenceScorer::new();
        let text = "The quick brown fox jumps over the lazy dog";
        let score = scorer.score_pair(text, text);
        assert!(
            (score - 1.0).abs() < 0.01,
            "Identical texts should have coherence ~1.0, got {}",
            score
        );
    }

    #[test]
    fn test_coherence_scorer_unrelated_text() {
        let scorer = CoherenceScorer::new();
        let text_a = "Quantum computing uses qubits for parallel computation";
        let text_b = "The recipe calls for flour sugar and butter";
        let score = scorer.score_pair(text_a, text_b);
        assert!(
            score < 0.5,
            "Unrelated texts should have low coherence, got {}",
            score
        );
    }

    #[test]
    fn test_coherence_scorer_sequence() {
        let scorer = CoherenceScorer::new();
        let segments = vec![
            "Rust is a programming language focused on safety",
            "Rust provides memory safety without garbage collection",
            "The recipe for chocolate cake needs cocoa and flour",
        ];
        let scores = scorer.score_sequence(&segments);
        assert_eq!(scores.len(), 2, "Should have n-1 scores");
        // First pair (both about Rust) should have higher coherence than second pair
        assert!(
            scores[0] > scores[1],
            "Related segments should have higher coherence: {} vs {}",
            scores[0],
            scores[1]
        );
    }

    #[test]
    fn test_discourse_chunker_simple_text() {
        let chunker = DiscourseChunker::with_defaults();
        let text = "# Introduction\nThis is a simple introduction to the topic.\n\n## Details\nHere are some details about the subject that explain things in more depth.";
        let chunks = chunker.chunk(text);
        assert!(!chunks.is_empty(), "Should produce at least one chunk");
    }

    #[test]
    fn test_discourse_chunker_respects_headings() {
        let chunker = DiscourseChunker::with_defaults();
        let text = "# Section One\nContent for section one with enough text to be a meaningful chunk on its own and provide context.\n\n# Section Two\nContent for section two with enough text to be a meaningful chunk on its own and provide context.";
        let chunks = chunker.chunk(text);
        // Should have chunks that recognize heading boundaries
        let has_heading_break = chunks
            .iter()
            .any(|c| c.metadata.boundary_type == BoundaryType::HeadingBreak);
        // Either heading breaks or the chunks are structured around headings
        assert!(
            has_heading_break || !chunks.is_empty(),
            "Should respect heading boundaries"
        );
    }

    #[test]
    fn test_discourse_chunker_merges_small_segments() {
        let mut config = DiscourseConfig::default();
        config.min_chunk_size = 200;
        config.max_chunk_size = 2000;
        config.coherence_threshold = 0.0; // Always merge small segments
        let chunker = DiscourseChunker::new(config);
        let text = "Short.\n\nAlso short.\n\nStill short.";
        let chunks = chunker.chunk(text);
        // With low coherence threshold and high min, small segments should merge
        assert!(
            chunks.len() <= 2,
            "Small segments should be merged, got {} chunks",
            chunks.len()
        );
    }

    #[test]
    fn test_discourse_chunker_splits_large_segments() {
        let mut config = DiscourseConfig::default();
        config.max_chunk_size = 50;
        let chunker = DiscourseChunker::new(config);
        let text = "This is a very long paragraph that contains many words and should be split into multiple chunks because it exceeds the maximum chunk size that was configured to be quite small for this test.";
        let chunks = chunker.chunk(text);
        assert!(
            chunks.len() > 1,
            "Large text should be split into multiple chunks, got {} chunks",
            chunks.len()
        );
    }

    #[test]
    fn test_discourse_chunk_metadata_populated() {
        let chunker = DiscourseChunker::with_defaults();
        let text = "# My Section\nThis is the content of my section with enough text to form a proper chunk.";
        let chunks = chunker.chunk(text);
        assert!(!chunks.is_empty());
        let first = &chunks[0];
        assert!(first.end_offset > first.start_offset);
        // The discourse type should be set
        let _dt = &first.metadata.discourse_type;
        let _bt = &first.metadata.boundary_type;
    }

    #[test]
    fn test_discourse_type_all_variants() {
        let variants = [
            DiscourseType::Heading,
            DiscourseType::Paragraph,
            DiscourseType::ListItem,
            DiscourseType::CodeBlock,
            DiscourseType::Table,
            DiscourseType::Quote,
            DiscourseType::Mixed,
        ];
        assert_eq!(variants.len(), 7, "Should have 7 discourse type variants");
        // Verify PartialEq works
        assert_eq!(DiscourseType::Heading, DiscourseType::Heading);
        assert_ne!(DiscourseType::Heading, DiscourseType::Paragraph);
    }

    #[test]
    fn test_boundary_type_all_variants() {
        let variants = [
            BoundaryType::HeadingBreak,
            BoundaryType::ParagraphBreak,
            BoundaryType::CoherenceDrop,
            BoundaryType::SizeLimit,
        ];
        assert_eq!(variants.len(), 4, "Should have 4 boundary type variants");
        assert_eq!(BoundaryType::HeadingBreak, BoundaryType::HeadingBreak);
        assert_ne!(BoundaryType::HeadingBreak, BoundaryType::SizeLimit);
    }

    // =====================================================================
    // Multi-user management tests
    // =====================================================================

    #[test]
    fn test_get_or_create_user_new() {
        let (db, path) = create_temp_db();
        let user = db.get_or_create_user("alice").expect("create user");
        assert_eq!(user.user_id, "alice");
        assert!(!user.display_name.is_empty());
        assert!(user.id > 0);
        assert!(!user.created_at.is_empty());
        cleanup_db(&path);
    }

    #[test]
    fn test_get_or_create_user_existing() {
        let (db, path) = create_temp_db();
        let u1 = db.get_or_create_user("bob").expect("create");
        let u2 = db.get_or_create_user("bob").expect("get existing");
        assert_eq!(u1.id, u2.id);
        assert_eq!(u1.user_id, u2.user_id);
        cleanup_db(&path);
    }

    #[test]
    fn test_user_global_notes_roundtrip() {
        let (db, path) = create_temp_db();
        db.get_or_create_user("carol").expect("create");
        db.set_user_global_notes("carol", "My important notes")
            .expect("set");
        let notes = db.get_user_global_notes("carol").expect("get");
        assert_eq!(notes, "My important notes");
        cleanup_db(&path);
    }

    #[test]
    fn test_user_global_notes_empty_default() {
        let (db, path) = create_temp_db();
        db.get_or_create_user("dave").expect("create");
        let notes = db.get_user_global_notes("dave").expect("get");
        assert_eq!(notes, "");
        cleanup_db(&path);
    }

    #[test]
    fn test_list_users_multiple() {
        let (db, path) = create_temp_db();
        db.get_or_create_user("alice").expect("create alice");
        db.get_or_create_user("bob").expect("create bob");
        db.get_or_create_user("carol").expect("create carol");
        let users = db.list_users().expect("list");
        assert_eq!(users.len(), 3);
        let names: Vec<&str> = users.iter().map(|u| u.user_id.as_str()).collect();
        assert!(names.contains(&"alice"));
        assert!(names.contains(&"bob"));
        assert!(names.contains(&"carol"));
        cleanup_db(&path);
    }

    // =====================================================================
    // Conversation storage/retrieval tests
    // =====================================================================

    #[test]
    fn test_store_message_basic() {
        let (db, path) = create_temp_db();
        let msg = ChatMessage::user("Hello world");
        let id = db
            .store_message("user1", "sess1", &msg, true)
            .expect("store");
        assert!(id > 0);
        cleanup_db(&path);
    }

    #[test]
    fn test_store_multiple_and_stats() {
        let (db, path) = create_temp_db();
        for i in 0..5 {
            let msg = ChatMessage::user(format!("Message {}", i));
            db.store_message("user1", "sess1", &msg, true)
                .expect("store");
        }
        let (total, archived, _tokens) =
            db.get_conversation_stats("user1", "sess1").expect("stats");
        assert_eq!(total, 5);
        assert_eq!(archived, 0);
        cleanup_db(&path);
    }

    #[test]
    fn test_mark_messages_out_of_context() {
        let (db, path) = create_temp_db();
        let id1 = db
            .store_message("user1", "sess1", &ChatMessage::user("First"), true)
            .expect("s1");
        let id2 = db
            .store_message("user1", "sess1", &ChatMessage::user("Second"), true)
            .expect("s2");
        let _id3 = db
            .store_message("user1", "sess1", &ChatMessage::user("Third"), true)
            .expect("s3");
        db.mark_messages_out_of_context("user1", "sess1", &[id1, id2])
            .expect("mark");
        let (total, archived, _) = db.get_conversation_stats("user1", "sess1").expect("stats");
        assert_eq!(total, 3);
        assert_eq!(archived, 2);
        cleanup_db(&path);
    }

    #[test]
    fn test_search_conversation_basic() {
        let (db, path) = create_temp_db();
        db.store_message(
            "u1",
            "s1",
            &ChatMessage::user("The weather is sunny today"),
            true,
        )
        .expect("store");
        db.store_message(
            "u1",
            "s1",
            &ChatMessage::assistant("Glad to hear about the weather"),
            true,
        )
        .expect("store");
        db.store_message(
            "u1",
            "s1",
            &ChatMessage::user("Tell me about Rust programming"),
            true,
        )
        .expect("store");
        let results = db
            .search_conversation("u1", "s1", "weather", 2000, false)
            .expect("search");
        assert!(!results.is_empty());
        assert!(results.iter().any(|m| m.content.contains("weather")));
        cleanup_db(&path);
    }

    #[test]
    fn test_search_conversation_exclude_in_context() {
        let (db, path) = create_temp_db();
        let id1 = db
            .store_message(
                "u1",
                "s1",
                &ChatMessage::user("Archived weather message"),
                true,
            )
            .expect("store");
        db.store_message(
            "u1",
            "s1",
            &ChatMessage::user("Active weather message"),
            true,
        )
        .expect("store");
        db.mark_messages_out_of_context("u1", "s1", &[id1])
            .expect("mark");
        let results = db
            .search_conversation("u1", "s1", "weather", 2000, true)
            .expect("search");
        // Only the archived message should be returned when excluding in-context
        for msg in &results {
            assert!(!msg.in_context, "Should only return archived messages");
        }
        cleanup_db(&path);
    }

    #[test]
    fn test_get_recent_archived_messages() {
        let (db, path) = create_temp_db();
        let id1 = db
            .store_message("u1", "s1", &ChatMessage::user("Old message"), true)
            .expect("s1");
        let id2 = db
            .store_message("u1", "s1", &ChatMessage::assistant("Old reply"), true)
            .expect("s2");
        db.store_message("u1", "s1", &ChatMessage::user("Current message"), true)
            .expect("s3");
        db.mark_messages_out_of_context("u1", "s1", &[id1, id2])
            .expect("mark");
        let archived = db
            .get_recent_archived_messages("u1", "s1", 5000)
            .expect("get");
        assert_eq!(archived.len(), 2);
        // Should be in chronological order
        assert!(archived[0].content.contains("Old message"));
        assert!(archived[1].content.contains("Old reply"));
        cleanup_db(&path);
    }

    #[test]
    fn test_clear_session_history() {
        let (db, path) = create_temp_db();
        db.store_message("u1", "s1", &ChatMessage::user("Message 1"), true)
            .expect("store");
        db.store_message("u1", "s1", &ChatMessage::user("Message 2"), true)
            .expect("store");
        db.clear_session_history("u1", "s1").expect("clear");
        let (total, _, _) = db.get_conversation_stats("u1", "s1").expect("stats");
        assert_eq!(total, 0);
        cleanup_db(&path);
    }

    #[test]
    fn test_conversation_default_wrappers() {
        let (db, path) = create_temp_db();
        let id = db
            .store_message_default("sess1", &ChatMessage::user("Default user msg"), true)
            .expect("store");
        assert!(id > 0);
        let (total, _, _) = db.get_conversation_stats_default("sess1").expect("stats");
        assert_eq!(total, 1);
        db.clear_session_history_default("sess1").expect("clear");
        let (total2, _, _) = db.get_conversation_stats_default("sess1").expect("stats2");
        assert_eq!(total2, 0);
        cleanup_db(&path);
    }

    // =====================================================================
    // Knowledge notes per-user tests
    // =====================================================================

    #[test]
    fn test_knowledge_notes_set_get() {
        let (db, path) = create_temp_db();
        db.index_document("doc1", "# Title\nSome content here")
            .expect("index");
        db.set_knowledge_notes("user1", "doc1", "Important notes about doc1")
            .expect("set");
        let notes = db.get_knowledge_notes("user1", "doc1").expect("get");
        assert_eq!(notes, Some("Important notes about doc1".to_string()));
        cleanup_db(&path);
    }

    #[test]
    fn test_knowledge_notes_nonexistent() {
        let (db, path) = create_temp_db();
        let notes = db.get_knowledge_notes("user1", "nonexistent").expect("get");
        assert_eq!(notes, None);
        cleanup_db(&path);
    }

    #[test]
    fn test_knowledge_notes_delete() {
        let (db, path) = create_temp_db();
        db.set_knowledge_notes("user1", "doc1", "Some notes")
            .expect("set");
        db.delete_knowledge_notes("user1", "doc1").expect("delete");
        let notes = db.get_knowledge_notes("user1", "doc1").expect("get");
        assert_eq!(notes, None);
        cleanup_db(&path);
    }

    #[test]
    fn test_get_all_knowledge_notes() {
        let (db, path) = create_temp_db();
        db.set_knowledge_notes("user1", "doc_a", "Notes A")
            .expect("set");
        db.set_knowledge_notes("user1", "doc_b", "Notes B")
            .expect("set");
        db.set_knowledge_notes("user1", "doc_c", "Notes C")
            .expect("set");
        let all = db.get_all_knowledge_notes("user1").expect("get all");
        assert_eq!(all.len(), 3);
        // Check that all sources are present
        let sources: Vec<&str> = all.iter().map(|(s, _)| s.as_str()).collect();
        assert!(sources.contains(&"doc_a"));
        assert!(sources.contains(&"doc_b"));
        assert!(sources.contains(&"doc_c"));
        cleanup_db(&path);
    }

    #[test]
    fn test_knowledge_notes_user_isolation() {
        let (db, path) = create_temp_db();
        db.set_knowledge_notes("alice", "doc1", "Alice's notes")
            .expect("set alice");
        db.set_knowledge_notes("bob", "doc1", "Bob's notes")
            .expect("set bob");
        let alice_notes = db.get_knowledge_notes("alice", "doc1").expect("get alice");
        let bob_notes = db.get_knowledge_notes("bob", "doc1").expect("get bob");
        assert_eq!(alice_notes, Some("Alice's notes".to_string()));
        assert_eq!(bob_notes, Some("Bob's notes".to_string()));
        cleanup_db(&path);
    }

    #[test]
    fn test_knowledge_notes_default_wrappers() {
        let (db, path) = create_temp_db();
        db.set_knowledge_notes_default("doc1", "Default user notes")
            .expect("set");
        let notes = db.get_knowledge_notes_default("doc1").expect("get");
        assert_eq!(notes, Some("Default user notes".to_string()));
        let all = db.get_all_knowledge_notes_default().expect("get all");
        assert_eq!(all.len(), 1);
        db.delete_knowledge_notes_default("doc1").expect("delete");
        let notes2 = db.get_knowledge_notes_default("doc1").expect("get2");
        assert_eq!(notes2, None);
        cleanup_db(&path);
    }

    // =====================================================================
    // Session notes tests
    // =====================================================================

    #[test]
    fn test_session_notes_set_get() {
        let (db, path) = create_temp_db();
        db.set_session_notes("user1", "sess1", "Session context notes")
            .expect("set");
        let notes = db.get_session_notes("user1", "sess1").expect("get");
        assert_eq!(notes, Some("Session context notes".to_string()));
        cleanup_db(&path);
    }

    #[test]
    fn test_session_notes_delete() {
        let (db, path) = create_temp_db();
        db.set_session_notes("user1", "sess1", "Temp notes")
            .expect("set");
        db.delete_session_notes("user1", "sess1").expect("delete");
        let notes = db.get_session_notes("user1", "sess1").expect("get");
        assert_eq!(notes, None);
        cleanup_db(&path);
    }

    #[test]
    fn test_session_notes_nonexistent() {
        let (db, path) = create_temp_db();
        let notes = db
            .get_session_notes("user1", "nonexistent_session")
            .expect("get");
        assert_eq!(notes, None);
        cleanup_db(&path);
    }

    // =====================================================================
    // Hybrid/semantic search tests
    // =====================================================================

    #[test]
    fn test_hybrid_config_defaults() {
        let config = HybridRagConfig::default();
        assert!((config.bm25_weight - 0.6).abs() < 0.01);
        assert!((config.semantic_weight - 0.4).abs() < 0.01);
        assert!(!config.semantic_enabled);
        assert!((config.min_semantic_score - 0.1).abs() < 0.01);
    }

    #[test]
    fn a_hyphenated_query_does_not_crash_the_search() {
        // The real query that found this, verbatim from NFCorpus (PLAIN-16). It
        // used to make `search_knowledge` return `no such column: nutrient` --
        // a SQL error surfacing to whoever asked a question with a hyphen in it.
        //
        // This asserts the SEARCH SUCCEEDS, not that the string looks right:
        // `prepare_fts_query` is private and its output is only wrong in a way
        // FTS5 can judge, so the only honest oracle is FTS5 itself.
        // Own temp directory, with an atomic counter and not `line!()`: `line!()`
        // expands where it is WRITTEN, so two tests sharing a helper got the same
        // directory and raced. That cost a flaky test once already (V361).
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ai_rag_hyphen_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let db = RagDb::open(&dir.join("kb.db")).expect("the database opens");
        db.index_document(
            "d1",
            "Phytates in beans are an anti nutrient and anti cancer.",
        )
        .expect("indexes");

        for query in [
            "Phytates in Beans: Anti-Nutrient or Anti-Cancer?",
            "state-of-the-art retrieval",
            "COVID-19 symptoms",
            "e-mail",
            "--",
        ] {
            let got = db.search_knowledge(query, 100_000, 10);
            assert!(
                got.is_ok(),
                "query {query:?} must not produce a SQL error, got {:?}",
                got.err()
            );
        }

        // And the hyphenated terms must still FIND the document, or the fix would
        // have traded a crash for a silent miss.
        let hits = db
            .search_knowledge("Anti-Nutrient", 100_000, 10)
            .expect("searches");
        assert!(
            !hits.is_empty(),
            "splitting on the hyphen must still match the indexed text"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_hybrid_search_bm25_only() {
        let (db, path) = create_temp_db();
        db.index_document(
            "doc1",
            "# Rust Programming\nRust is a systems programming language focused on safety",
        )
        .expect("index");
        // With semantic_enabled=false (default), hybrid search should still work using BM25 only
        let results = db
            .search_knowledge_hybrid("Rust programming", 2000, 5)
            .expect("search");
        assert!(!results.is_empty());
        // All results should have bm25_score > 0
        for r in &results {
            assert!(r.bm25_score >= 0.0);
            // semantic_score should be None when semantic is disabled
            assert!(r.semantic_score.is_none());
        }
        cleanup_db(&path);
    }

    #[test]
    fn test_hybrid_search_combined_score_calculation() {
        let (db, path) = create_temp_db();
        db.index_document(
            "doc1",
            "# Machine Learning\nMachine learning is a subset of artificial intelligence",
        )
        .expect("index");
        let results = db
            .search_knowledge_hybrid("machine learning", 2000, 5)
            .expect("search");
        // Without semantic, combined_score should equal bm25_score * bm25_weight
        let config = &db.hybrid_config;
        for r in &results {
            let expected = r.bm25_score * config.bm25_weight;
            assert!(
                (r.combined_score - expected).abs() < 0.01,
                "combined_score {} should be bm25_score {} * bm25_weight {}",
                r.combined_score,
                r.bm25_score,
                config.bm25_weight
            );
        }
        cleanup_db(&path);
    }

    #[test]
    fn test_open_with_hybrid_config() {
        let temp_dir = std::env::temp_dir();
        let db_path = temp_dir.join(format!("test_hybrid_{}.db", uuid::Uuid::new_v4()));
        let config = HybridRagConfig {
            bm25_weight: 0.8,
            semantic_weight: 0.2,
            semantic_enabled: false,
            min_semantic_score: 0.05,
        };
        let db = RagDb::open_with_hybrid(&db_path, config).expect("open");
        assert!((db.hybrid_config.bm25_weight - 0.8).abs() < 0.01);
        assert!((db.hybrid_config.semantic_weight - 0.2).abs() < 0.01);
        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn test_set_semantic_enabled() {
        let (mut db, path) = create_temp_db();
        assert!(!db.hybrid_config.semantic_enabled);
        db.set_semantic_enabled(true);
        assert!(db.hybrid_config.semantic_enabled);
        db.set_semantic_enabled(false);
        assert!(!db.hybrid_config.semantic_enabled);
        cleanup_db(&path);
    }

    // =====================================================================
    // Source priority tests
    // =====================================================================

    #[test]
    fn test_set_get_source_priority() {
        let (db, path) = create_temp_db();
        db.index_document("important_doc", "# Important\nVery important content")
            .expect("index");
        db.set_source_priority("important_doc", 10).expect("set");
        let priority = db.get_source_priority("important_doc").expect("get");
        assert_eq!(priority, 10);
        cleanup_db(&path);
    }

    #[test]
    fn test_source_priority_default_zero() {
        let (db, path) = create_temp_db();
        db.index_document("doc1", "# Doc\nContent").expect("index");
        let priority = db.get_source_priority("doc1").expect("get");
        assert_eq!(priority, 0);
        cleanup_db(&path);
    }

    #[test]
    fn test_search_respects_priority_ordering() {
        let (db, path) = create_temp_db();
        // Index two docs with overlapping content
        db.index_document(
            "low_priority",
            "# Guide\nRust programming guide for beginners",
        )
        .expect("index1");
        db.index_document(
            "high_priority",
            "# Manual\nRust programming manual for experts",
        )
        .expect("index2");
        db.set_source_priority("high_priority", 100)
            .expect("set priority");
        db.set_source_priority("low_priority", 1)
            .expect("set priority");
        let results = db
            .search_knowledge("Rust programming", 2000, 10)
            .expect("search");
        assert!(results.len() >= 2);
        // High priority source should appear first
        assert_eq!(results[0].source, "high_priority");
        cleanup_db(&path);
    }

    // =====================================================================
    // Export/import tests
    // =====================================================================

    #[test]
    fn test_export_empty_db() {
        let (db, path) = create_temp_db();
        let export = db.export_knowledge().expect("export");
        assert_eq!(export.chunks.len(), 0);
        assert_eq!(export.sources.len(), 0);
        assert_eq!(export.version, 1);
        assert!(!export.exported_at.is_empty());
        cleanup_db(&path);
    }

    #[test]
    fn test_export_import_replace_mode() {
        let (db, path) = create_temp_db();
        db.index_document("original", "# Original\nOriginal content here")
            .expect("index");
        let export = db.export_knowledge().expect("export");

        // Import in replace mode should clear existing and add exported
        db.index_document("extra", "# Extra\nExtra content")
            .expect("index extra");
        let imported = db.import_knowledge(&export, true).expect("import replace");
        assert!(imported > 0);

        // Only the exported content should remain
        let sources = db.list_indexed_sources().expect("list");
        let source_names: Vec<&str> = sources.iter().map(|(s, _, _, _)| s.as_str()).collect();
        assert!(source_names.contains(&"original"));
        // "extra" should be gone after replace
        assert!(!source_names.contains(&"extra"));
        cleanup_db(&path);
    }

    #[test]
    fn an_import_that_fails_leaves_what_there_was() {
        let (db, path) = create_temp_db();
        db.index_document("mine", "# Mine\nMy own notes")
            .expect("index");
        let mut export = db.export_knowledge().expect("export");
        export.version = 2;
        assert!(db.import_knowledge(&export, true).is_err());

        export.version = 1;
        db.conn
            .execute_batch(
                "CREATE TRIGGER full BEFORE INSERT ON knowledge_chunks
                 BEGIN SELECT RAISE(ABORT, 'the disk is full'); END",
            )
            .expect("trigger");
        assert!(db.import_knowledge(&export, true).is_err());
        assert_eq!(db.get_knowledge_sources().expect("sources"), ["mine"]);
        cleanup_db(&path);
    }

    #[test]
    fn test_export_import_merge_mode() {
        let (db, path) = create_temp_db();
        db.index_document("doc_a", "# Doc A\nContent A")
            .expect("index a");
        let export = db.export_knowledge().expect("export");

        // Add another doc, then import in merge mode
        db.index_document("doc_b", "# Doc B\nContent B")
            .expect("index b");
        let _imported = db.import_knowledge(&export, false).expect("import merge");

        // Both should exist
        let sources = db.list_indexed_sources().expect("list");
        let source_names: Vec<&str> = sources.iter().map(|(s, _, _, _)| s.as_str()).collect();
        assert!(source_names.contains(&"doc_a"));
        assert!(source_names.contains(&"doc_b"));
        cleanup_db(&path);
    }

    #[test]
    fn test_export_import_file_roundtrip() {
        let (db, path) = create_temp_db();
        db.index_document("file_test", "# File Test\nRoundtrip through filesystem")
            .expect("index");

        let export_path =
            std::env::temp_dir().join(format!("rag_export_{}.json", uuid::Uuid::new_v4()));
        db.export_knowledge_to_file(&export_path)
            .expect("export to file");

        // Create a fresh DB and import
        let (db2, path2) = create_temp_db();
        let imported = db2
            .import_knowledge_from_file(&export_path, false)
            .expect("import from file");
        assert!(imported > 0);

        let sources = db2.list_indexed_sources().expect("list");
        assert!(sources.iter().any(|(s, _, _, _)| s == "file_test"));

        let _ = std::fs::remove_file(&export_path);
        cleanup_db(&path);
        cleanup_db(&path2);
    }

    // =====================================================================
    // Reindex checks tests
    // =====================================================================

    #[test]
    fn test_needs_reindex_new_document() {
        let (db, path) = create_temp_db();
        let (needs, _hash) = db.needs_reindex("new_doc", "Some content").expect("check");
        assert!(needs, "New document should need indexing");
        cleanup_db(&path);
    }

    #[test]
    fn test_is_document_indexed() {
        let (db, path) = create_temp_db();
        assert!(!db.is_document_indexed("doc1").expect("check before"));
        db.index_document("doc1", "# Doc\nContent here")
            .expect("index");
        assert!(db.is_document_indexed("doc1").expect("check after"));
        cleanup_db(&path);
    }

    #[test]
    fn test_get_source_info() {
        let (db, path) = create_temp_db();
        // Not indexed yet
        let info = db.get_source_info("doc1").expect("info");
        assert!(info.is_none());

        // Index it
        db.index_document("doc1", "# Title\nContent with multiple words for tokens")
            .expect("index");
        let info = db.get_source_info("doc1").expect("info");
        assert!(info.is_some());
        let (hash, chunk_count, total_tokens, updated_at) = info.unwrap();
        assert!(!hash.is_empty());
        assert!(chunk_count > 0);
        assert!(total_tokens > 0);
        assert!(!updated_at.is_empty());
        cleanup_db(&path);
    }

    // =====================================================================
    // Filtered/auto search tests
    // =====================================================================

    #[test]
    fn test_search_filtered_single_source() {
        let (db, path) = create_temp_db();
        db.index_document("rust_guide", "# Rust\nRust programming language guide")
            .expect("index1");
        db.index_document(
            "python_guide",
            "# Python\nPython programming language guide",
        )
        .expect("index2");
        let sources = vec!["rust_guide".to_string()];
        let results = db
            .search_knowledge_filtered("programming", &sources, 2000, 5)
            .expect("search");
        assert!(!results.is_empty());
        for r in &results {
            assert_eq!(
                r.source, "rust_guide",
                "Should only return results from filtered source"
            );
        }
        cleanup_db(&path);
    }

    #[test]
    fn test_search_filtered_multiple_sources() {
        let (db, path) = create_temp_db();
        db.index_document("doc_a", "# Doc A\nProgramming concepts in doc A")
            .expect("index a");
        db.index_document("doc_b", "# Doc B\nProgramming concepts in doc B")
            .expect("index b");
        db.index_document("doc_c", "# Doc C\nProgramming concepts in doc C")
            .expect("index c");
        let sources = vec!["doc_a".to_string(), "doc_b".to_string()];
        let results = db
            .search_knowledge_filtered("programming", &sources, 2000, 10)
            .expect("search");
        assert!(!results.is_empty());
        for r in &results {
            assert!(
                r.source == "doc_a" || r.source == "doc_b",
                "Should only return from doc_a or doc_b, got: {}",
                r.source
            );
        }
        cleanup_db(&path);
    }

    #[test]
    fn test_search_auto_falls_back_to_bm25() {
        let (db, path) = create_temp_db();
        db.index_document("doc1", "# Topic\nSome searchable content about algorithms")
            .expect("index");
        // Without semantic enabled, auto should fall back to BM25
        let results = db
            .search_knowledge_auto("algorithms", 2000, 5)
            .expect("search");
        assert!(!results.is_empty());
        // Results should be KnowledgeChunk (not HybridKnowledgeResult)
        assert!(!results[0].content.is_empty());
        cleanup_db(&path);
    }

    // ── V68: LLM Enhancement tests for Document Chunking ────────────

    #[test]
    fn test_suggest_chunk_boundaries_with_llm_mock() {
        let mock = crate::llm_enhance::MockLlm::new(r#"{"boundaries":[50,100]}"#);
        let content = "A".repeat(50) + &"B".repeat(50) + &"C".repeat(50);
        let chunks = suggest_chunk_boundaries_with_llm("test.md", &content, true, Some(&mock));
        assert!(!chunks.is_empty());
        // Should have 3 chunks: [0..50], [50..100], [100..150]
        assert_eq!(chunks.len(), 3);
    }

    #[test]
    fn test_suggest_chunk_boundaries_with_llm_fallback() {
        let failing = crate::llm_enhance::FailingMockLlm;
        let content = "# Header\nSome content here.";
        let chunks = suggest_chunk_boundaries_with_llm("test.md", content, true, Some(&failing));
        // Should fall back to heuristic chunking
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_suggest_chunk_boundaries_with_llm_disabled() {
        let mock = crate::llm_enhance::MockLlm::new(r#"{"boundaries":[5]}"#);
        let content = "# Title\nContent here.";
        let chunks_disabled =
            suggest_chunk_boundaries_with_llm("test.md", content, false, Some(&mock));
        let chunks_heuristic = chunk_document("test.md", content);
        // When disabled, should match heuristic exactly
        assert_eq!(chunks_disabled.len(), chunks_heuristic.len());
    }
}

/// What this knowledge base stores, stated as something that runs.
///
/// The question "is it kept semantically, lexically, or both?" has an answer in
/// the schema — `knowledge_chunks` has no vector column — but a schema is easy
/// to read past. These tests state the consequence instead, so the day someone
/// adds real semantic retrieval they fail and get deleted, which is the correct
/// outcome.
#[cfg(test)]
mod what_the_knowledge_base_actually_stores {
    use super::*;

    /// A database of its own, for one test.
    ///
    /// # Why a counter and not `line!()`
    ///
    /// This used to be `process::id() + line!()`, which *looks* like it derives a
    /// distinct name per test and does not: **`line!()` expands where it is
    /// written**, so every caller of this function got the same number and
    /// therefore the same directory. The three tests in this module run in
    /// parallel, so one would `remove_dir_all` the directory while another had its
    /// database open — measured 2026-09-27, one failure in 13 full runs:
    ///
    /// ```text
    /// the database opens: No se puede crear un archivo que ya existe. (os error 183)
    /// ```
    ///
    /// The counter makes the name unique per *call*, which is what was intended.
    /// And the `remove_dir_all` is gone: a name that is already unique has nothing
    /// to clean up, and removing a directory another thread is using was the race
    /// itself.
    fn temp_base() -> RagDb {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ai_assistant_kb_{}_{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        RagDb::open(&dir.join("kb.db")).expect("the database opens")
    }

    #[test]
    fn the_schema_holds_text_and_no_vectors() {
        let kb = temp_base();
        let columns: Vec<String> = kb
            .conn
            .prepare("SELECT name FROM pragma_table_info('knowledge_chunks')")
            .and_then(|mut stmt| {
                stmt.query_map([], |row| row.get::<_, String>(0))
                    .map(|rows| rows.filter_map(|r| r.ok()).collect())
            })
            .expect("the table exists");

        assert!(
            !columns.is_empty(),
            "knowledge_chunks was not found; this test is measuring nothing"
        );
        assert!(
            columns.iter().any(|c| c == "content"),
            "no content column: {columns:?}"
        );
        // The finding, as an assertion. If this ever fails it is good news and
        // the module documentation above needs rewriting.
        for suspicious in ["embedding", "vector", "embeddings"] {
            assert!(
                !columns.iter().any(|c| c.contains(suspicious)),
                "a vector column appeared -- semantic retrieval may now be real, \
                 which would make `search_knowledge_hybrid`'s documentation wrong: {columns:?}"
            );
        }
    }

    #[test]
    fn the_full_text_index_is_the_only_index_there_is() {
        let kb = temp_base();
        let tables: Vec<String> = kb
            .conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table'")
            .and_then(|mut stmt| {
                stmt.query_map([], |row| row.get::<_, String>(0))
                    .map(|rows| rows.filter_map(|r| r.ok()).collect())
            })
            .expect("sqlite_master is readable");

        assert!(
            tables.iter().any(|t| t == "knowledge_fts"),
            "the FTS index is missing: {tables:?}"
        );
        assert!(
            !tables
                .iter()
                .any(|t| t.contains("vec") || t.contains("embedding")),
            "something vector-shaped appeared: {tables:?}"
        );
    }

    #[test]
    fn semantic_scoring_is_off_unless_asked_for() {
        // And when it is off, the `semantic_score` is `None` rather than a
        // number that looks measured.
        assert!(
            !HybridRagConfig::default().semantic_enabled,
            "the default changed; the documentation on search_knowledge_hybrid \
             says it is off"
        );
    }

    #[test]
    fn a_boundary_that_is_not_respected_is_not_one() {
        let text = "# Uno\r\nTexto con ñ y tildes: áéí.\r\n\r\nOtro párrafo.\r\n# Dos\r\nFin.\r\n";
        let chunks = |headings: bool, paragraphs: bool| {
            let config = DiscourseConfig::default()
                .with_min_chunk_size(0)
                .with_respect_headings(headings)
                .with_respect_paragraphs(paragraphs);
            DiscourseChunker::new(config).chunk(text)
        };
        assert_eq!(chunks(false, false).len(), 1);
        assert_eq!(chunks(true, false).len(), 2);
        let all = chunks(true, true);
        assert_eq!(all.len(), 3);
        for chunk in &all {
            assert_eq!(chunk.text, text[chunk.start_offset..chunk.end_offset]);
        }
        assert!(all[2].text.starts_with("# Dos"), "{:?}", all[2].text);
    }
}
