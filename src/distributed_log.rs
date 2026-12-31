//! Distributed log correlation and remote log collection.
//!
//! Provides a unified logging format that correlates log entries across
//! distributed nodes using a shared `trace_id`. When node A distributes
//! work to nodes B and C, each node logs with the same `trace_id` and
//! can return its logs alongside the response. Node A merges all logs
//! into a single, time-sorted unified view.
//!
//! # Architecture
//!
//! ```text
//! User → Node A (generates trace_id)
//!   ├─ logs locally [trace=abc, node=A]
//!   ├─ sends to B with TraceContext{trace_id: abc, collect_logs: true}
//!   │   └─ B logs [trace=abc, node=B], returns logs in response
//!   ├─ sends to C with TraceContext{trace_id: abc, collect_logs: true}
//!   │   └─ C logs [trace=abc, node=C], returns logs in response
//!   └─ A merges all → unified log sorted by timestamp
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

// ============================================================================
// Log entry types
// ============================================================================

/// Log severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LogLevel {
    Trace = 0,
    Debug = 1,
    Info = 2,
    Warn = 3,
    Error = 4,
}

impl Default for LogLevel {
    fn default() -> Self {
        Self::Info
    }
}

impl std::fmt::Display for LogLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LogLevel::Trace => write!(f, "TRACE"),
            LogLevel::Debug => write!(f, "DEBUG"),
            LogLevel::Info => write!(f, "INFO"),
            LogLevel::Warn => write!(f, "WARN"),
            LogLevel::Error => write!(f, "ERROR"),
        }
    }
}

/// A log entry that can be correlated across distributed nodes.
///
/// Every field is always written: the nodes send each other these entries in a
/// binary format, which has no way to say that one is missing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct DistributedLogEntry {
    /// Global trace ID shared across all nodes for this request.
    pub trace_id: String,
    /// ID of the node that generated this entry.
    pub node_id: String,
    /// Span ID within this node (local operation identifier).
    pub span_id: String,
    /// Parent span ID (for nested operations).
    #[serde(default)]
    pub parent_span_id: Option<String>,
    /// Timestamp in milliseconds since Unix epoch.
    pub timestamp_ms: u64,
    /// Log severity level.
    pub level: LogLevel,
    /// Human-readable log message.
    pub message: String,
    /// Operation being performed (e.g., "llm.generate", "rag.query").
    pub operation: String,
    /// Duration in milliseconds (set when operation completes).
    #[serde(default)]
    pub duration_ms: Option<u64>,
    /// Additional key-value attributes.
    #[serde(default)]
    pub attributes: HashMap<String, String>,
}

with_setters!(DistributedLogEntry {
    with_level -> level: LogLevel,
    with_message -> message: String,
    with_node_id -> node_id: String,
    with_operation -> operation: String,
    with_span_id -> span_id: String,
    with_timestamp_ms -> timestamp_ms: u64,
    with_trace_id -> trace_id: String,
});

impl DistributedLogEntry {
    /// Create a new log entry with the current timestamp.
    pub fn new(
        trace_id: &str,
        node_id: &str,
        level: LogLevel,
        operation: &str,
        message: &str,
    ) -> Self {
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let span_id = uuid::Uuid::new_v4().to_string()[..8].to_string();

        Self {
            trace_id: trace_id.to_string(),
            node_id: node_id.to_string(),
            span_id,
            parent_span_id: None,
            timestamp_ms,
            level,
            message: message.to_string(),
            operation: operation.to_string(),
            duration_ms: None,
            attributes: HashMap::new(),
        }
    }

    /// Add a key-value attribute.
    pub fn with_attr(mut self, key: &str, value: &str) -> Self {
        self.attributes.insert(key.to_string(), value.to_string());
        self
    }

    /// Set the parent span ID.
    pub fn with_parent(mut self, parent_span_id: &str) -> Self {
        self.parent_span_id = Some(parent_span_id.to_string());
        self
    }

    /// Set the duration.
    pub fn with_duration(mut self, duration_ms: u64) -> Self {
        self.duration_ms = Some(duration_ms);
        self
    }

    /// Format as a human-readable single line.
    pub fn to_text(&self) -> String {
        let dur = self
            .duration_ms
            .map(|d| format!(" ({}ms)", d))
            .unwrap_or_default();
        format!(
            "[{}] {} | {} | {} | {}{}",
            self.timestamp_ms, self.level, self.node_id, self.operation, self.message, dur
        )
    }
}

// ============================================================================
// Trace context (propagated across nodes)
// ============================================================================

/// Context that travels with every distributed request to enable log correlation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TraceContext {
    /// Global trace ID (generated at the entry point, propagated to all nodes).
    pub trace_id: String,
    /// Node that originated the request.
    pub origin_node: String,
    /// Parent span ID in the calling node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_span_id: Option<String>,
    /// Whether remote nodes should include their logs in the response.
    pub collect_logs: bool,
    /// Maximum log entries to return (0 = unlimited).
    pub max_log_entries: usize,
    /// Minimum log level to collect from remote nodes.
    pub min_log_level: LogLevel,
}

impl TraceContext {
    /// Create a new trace context with a generated trace_id.
    pub fn new(origin_node: &str) -> Self {
        Self {
            trace_id: generate_trace_id(),
            origin_node: origin_node.to_string(),
            parent_span_id: None,
            collect_logs: false,
            max_log_entries: 0,
            min_log_level: LogLevel::Info,
        }
    }

    /// Create with log collection enabled.
    pub fn with_log_collection(origin_node: &str) -> Self {
        Self {
            trace_id: generate_trace_id(),
            origin_node: origin_node.to_string(),
            parent_span_id: None,
            collect_logs: true,
            max_log_entries: 100,
            min_log_level: LogLevel::Info,
        }
    }

    /// Create from an existing trace_id (for child requests).
    pub fn child(trace_id: &str, origin_node: &str, parent_span_id: &str) -> Self {
        Self {
            trace_id: trace_id.to_string(),
            origin_node: origin_node.to_string(),
            parent_span_id: Some(parent_span_id.to_string()),
            collect_logs: true,
            max_log_entries: 100,
            min_log_level: LogLevel::Info,
        }
    }

    /// Set maximum log entries to collect.
    pub fn max_entries(mut self, max: usize) -> Self {
        self.max_log_entries = max;
        self
    }

    /// Set minimum log level.
    pub fn min_level(mut self, level: LogLevel) -> Self {
        self.min_log_level = level;
        self
    }
}

impl Default for TraceContext {
    fn default() -> Self {
        Self::new("unknown")
    }
}

/// Generate a cryptographically random trace ID.
pub fn generate_trace_id() -> String {
    uuid::Uuid::new_v4().to_string().replace('-', "")
}

// ============================================================================
// Log collector
// ============================================================================

/// Configuration for the distributed log collector.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct LogCollectorConfig {
    /// Enable log collection.
    pub enabled: bool,
    /// Maximum entries per trace.
    pub max_entries_per_trace: usize,
    /// Maximum active traces to track simultaneously.
    pub max_active_traces: usize,
    /// Trace retention in seconds (after last entry).
    pub retention_secs: u64,
    /// Share logs with remote nodes when they request them.
    pub share_logs: bool,
    /// Minimum level to collect.
    pub min_level: LogLevel,
}

with_setters!(LogCollectorConfig {
    with_enabled -> enabled: bool,
    with_max_entries_per_trace -> max_entries_per_trace: usize,
    with_max_active_traces -> max_active_traces: usize,
    with_retention_secs -> retention_secs: u64,
    with_share_logs -> share_logs: bool,
    with_min_level -> min_level: LogLevel,
});

impl Default for LogCollectorConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_entries_per_trace: 500,
            max_active_traces: 100,
            retention_secs: 300, // 5 minutes
            share_logs: true,
            min_level: LogLevel::Info,
        }
    }
}

/// Collects and stores log entries indexed by trace_id.
///
/// Supports merging logs from remote nodes to create a unified view
/// of a distributed operation.
pub struct LogCollector {
    /// Entries indexed by trace_id.
    entries: HashMap<String, Vec<DistributedLogEntry>>,
    /// Last activity timestamp per trace (for expiration).
    last_activity: HashMap<String, u64>,
    /// Configuration.
    config: LogCollectorConfig,
    /// This node's ID.
    node_id: String,
}

impl std::fmt::Debug for LogCollector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogCollector")
            .field("node_id", &self.node_id)
            .field("active_traces", &self.entries.len())
            .field("config", &self.config)
            .finish()
    }
}

impl LogCollector {
    /// Create a new log collector for the given node.
    pub fn new(node_id: &str, config: LogCollectorConfig) -> Self {
        Self {
            entries: HashMap::new(),
            last_activity: HashMap::new(),
            config,
            node_id: node_id.to_string(),
        }
    }

    /// Log an entry for a trace.
    pub fn log(&mut self, trace_id: &str, level: LogLevel, operation: &str, message: &str) {
        if !self.config.enabled || level < self.config.min_level {
            return;
        }

        let entry = DistributedLogEntry::new(trace_id, &self.node_id, level, operation, message);
        self.add_entry(trace_id, entry);
    }

    /// Log an entry with attributes.
    pub fn log_with_attrs(
        &mut self,
        trace_id: &str,
        level: LogLevel,
        operation: &str,
        message: &str,
        attrs: &[(&str, &str)],
    ) {
        if !self.config.enabled || level < self.config.min_level {
            return;
        }

        let mut entry =
            DistributedLogEntry::new(trace_id, &self.node_id, level, operation, message);
        for (k, v) in attrs {
            entry.attributes.insert(k.to_string(), v.to_string());
        }
        self.add_entry(trace_id, entry);
    }

    /// Add a pre-built entry.
    pub fn add_entry(&mut self, trace_id: &str, entry: DistributedLogEntry) {
        if !self.config.enabled {
            return;
        }

        // Enforce max active traces
        if !self.entries.contains_key(trace_id)
            && self.entries.len() >= self.config.max_active_traces
        {
            self.evict_oldest_trace();
        }

        let entries = self.entries.entry(trace_id.to_string()).or_default();

        // Enforce max entries per trace
        if entries.len() >= self.config.max_entries_per_trace {
            entries.remove(0); // Remove oldest
        }

        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        self.last_activity.insert(trace_id.to_string(), now_ms);

        entries.push(entry);
    }

    /// Get all log entries for a trace (this node only).
    pub fn get_trace_logs(&self, trace_id: &str) -> Vec<&DistributedLogEntry> {
        self.entries
            .get(trace_id)
            .map(|e| e.iter().collect())
            .unwrap_or_default()
    }

    /// Get entries for a trace, filtered for sharing with a remote node.
    ///
    /// Returns `None` if log sharing is disabled.
    pub fn get_shareable_logs(
        &self,
        trace_id: &str,
        max_entries: usize,
        min_level: LogLevel,
    ) -> Option<Vec<DistributedLogEntry>> {
        if !self.config.share_logs {
            return None;
        }

        let entries = self.entries.get(trace_id)?;
        let filtered: Vec<DistributedLogEntry> = entries
            .iter()
            .filter(|e| e.level >= min_level)
            .take(if max_entries > 0 {
                max_entries
            } else {
                usize::MAX
            })
            .cloned()
            .collect();

        Some(filtered)
    }

    /// The answer to a [`LogRequest`](crate::distributed::NodeMessage::LogRequest)
    /// of a peer, for `NetworkNode::set_answers`. `None` if it asks for something
    /// else, or if `share_logs` is off.
    pub fn answer(
        &self,
        question: &crate::distributed::NodeMessage,
    ) -> Option<crate::distributed::NodeMessage> {
        let crate::distributed::NodeMessage::LogRequest {
            trace_id,
            since_ms,
            max_entries,
            min_level,
        } = question
        else {
            return None;
        };
        if !self.config.share_logs {
            return None;
        }
        let mut entries: Vec<DistributedLogEntry> = self
            .get_trace_logs(trace_id)
            .into_iter()
            .filter(|e| e.level as u8 >= *min_level)
            .filter(|e| since_ms.is_none_or(|since| e.timestamp_ms >= since))
            .cloned()
            .collect();
        // The last ones, if they do not all fit.
        if *max_entries > 0 && entries.len() > *max_entries {
            entries.drain(..entries.len() - max_entries);
        }
        Some(crate::distributed::NodeMessage::LogResponse {
            trace_id: trace_id.clone(),
            entries,
        })
    }

    /// Ask every connected peer for its part of a trace and merge it here. Gives
    /// the peers that did not answer, and why: without them it is not whole.
    pub fn ask_peers(
        &mut self,
        network: &crate::distributed_network::NetworkNode,
        trace_id: &str,
    ) -> Vec<(crate::distributed::NodeId, String)> {
        use crate::distributed::NodeMessage;
        let mut silent = Vec::new();
        for (peer, _, _) in network.peers() {
            let question = NodeMessage::LogRequest {
                trace_id: trace_id.to_string(),
                since_ms: None,
                max_entries: self.config.max_entries_per_trace,
                min_level: self.config.min_level as u8,
            };
            match network.request(&peer, question) {
                Ok(NodeMessage::LogResponse { entries, .. }) => {
                    self.merge_remote_logs(trace_id, entries);
                }
                Ok(NodeMessage::NotServed { reason, .. }) => silent.push((peer, reason)),
                Ok(_) => silent.push((peer, "it answered something else".to_string())),
                Err(e) => silent.push((peer, e)),
            }
        }
        silent
    }

    /// Merge log entries received from a remote node. One that is already here
    /// is not repeated.
    pub fn merge_remote_logs(&mut self, trace_id: &str, remote_logs: Vec<DistributedLogEntry>) {
        if !self.config.enabled || remote_logs.is_empty() {
            return;
        }

        let entries = self.entries.entry(trace_id.to_string()).or_default();
        for new in remote_logs {
            let same = |old: &DistributedLogEntry| {
                (&old.node_id, &old.span_id, old.timestamp_ms, &old.message)
                    == (&new.node_id, &new.span_id, new.timestamp_ms, &new.message)
            };
            if !entries.iter().any(same) {
                entries.push(new);
            }
        }

        // Sort by timestamp after merge
        entries.sort_by_key(|e| e.timestamp_ms);

        // Trim if over limit
        while entries.len() > self.config.max_entries_per_trace {
            entries.remove(0);
        }

        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        self.last_activity.insert(trace_id.to_string(), now_ms);
    }

    /// Get the unified log for a trace (all nodes, sorted by timestamp).
    pub fn get_unified_log(&self, trace_id: &str) -> Vec<&DistributedLogEntry> {
        let mut entries: Vec<&DistributedLogEntry> = self
            .entries
            .get(trace_id)
            .map(|e| e.iter().collect())
            .unwrap_or_default();
        entries.sort_by_key(|e| e.timestamp_ms);
        entries
    }

    /// Remove expired traces based on retention_secs.
    pub fn cleanup_expired(&mut self) {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let retention_ms = self.config.retention_secs * 1000;

        let expired: Vec<String> = self
            .last_activity
            .iter()
            .filter(|(_, &last)| now_ms.saturating_sub(last) > retention_ms)
            .map(|(k, _)| k.clone())
            .collect();

        for trace_id in &expired {
            self.entries.remove(trace_id);
            self.last_activity.remove(trace_id);
        }
    }

    /// Export a trace's unified log in the given format.
    pub fn export_trace(&self, trace_id: &str, format: ExportFormat) -> String {
        self.export_trace_filtered(trace_id, format, None)
    }

    /// Like [`Self::export_trace`], but drops entries below `min_level` when
    /// `min_level` is `Some`. `None` exports every entry (identical to
    /// `export_trace`). Wired to the `min_level` query param of
    /// `GET /v1/logs/traces/{trace_id}`.
    pub fn export_trace_filtered(
        &self,
        trace_id: &str,
        format: ExportFormat,
        min_level: Option<LogLevel>,
    ) -> String {
        let mut entries = self.get_unified_log(trace_id);
        if let Some(threshold) = min_level {
            entries.retain(|e| e.level >= threshold);
        }

        write_entries(&entries, format)
    }

    /// The name of this node in its entries.
    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    /// The traces it has, the most recent first.
    pub fn summaries(&self) -> Vec<TraceSummary> {
        LogReader::summarize(self.entries.values().flatten())
    }

    /// Number of active traces being tracked.
    pub fn active_trace_count(&self) -> usize {
        self.entries.len()
    }

    /// Total number of log entries across all traces.
    pub fn total_entry_count(&self) -> usize {
        self.entries.values().map(|v| v.len()).sum()
    }

    /// Evict the oldest trace to make room for a new one.
    fn evict_oldest_trace(&mut self) {
        if let Some(oldest) = self
            .last_activity
            .iter()
            .min_by_key(|(_, &ts)| ts)
            .map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest);
            self.last_activity.remove(&oldest);
        }
    }
}

/// Entries in a format to take away, in the order they come in.
pub fn write_entries(entries: &[&DistributedLogEntry], format: ExportFormat) -> String {
    match format {
        ExportFormat::Json => {
            serde_json::to_string_pretty(entries).unwrap_or_else(|_| "[]".to_string())
        }
        ExportFormat::Text => {
            let lines: Vec<String> = entries.iter().map(|e| e.to_text()).collect();
            lines.join("\n")
        }
        ExportFormat::Csv => {
            use crate::text_util::csv_field;
            let mut csv = String::from(
                "timestamp_ms,level,node_id,operation,message,duration_ms,trace_id,span_id\n",
            );
            for e in entries {
                csv.push_str(&format!(
                    "{},{},{},{},{},{},{},{}\n",
                    e.timestamp_ms,
                    e.level,
                    csv_field(&e.node_id),
                    csv_field(&e.operation),
                    csv_field(&e.message),
                    e.duration_ms.map(|d| d.to_string()).unwrap_or_default(),
                    csv_field(&e.trace_id),
                    csv_field(&e.span_id),
                ));
            }
            csv
        }
    }
}

/// Export format for trace logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExportFormat {
    /// Pretty-printed JSON array.
    Json,
    /// Human-readable text lines.
    Text,
    /// Comma-separated values.
    Csv,
}

impl std::str::FromStr for ExportFormat {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name.to_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "csv" => Ok(Self::Csv),
            _ => Err(format!("unknown format '{name}': json, text or csv")),
        }
    }
}

// ============================================================================
// File persistence: LogWriter + LogReader + LogTailer
// ============================================================================

/// Summary of a trace found in log files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSummary {
    /// Trace ID.
    pub trace_id: String,
    /// Number of log entries.
    pub entry_count: usize,
    /// Earliest timestamp.
    pub first_timestamp_ms: u64,
    /// Latest timestamp.
    pub last_timestamp_ms: u64,
    /// Unique node IDs seen.
    pub nodes: Vec<String>,
    /// Count per log level.
    pub levels: HashMap<String, usize>,
}

/// Writes log entries to a JSONL file (one JSON object per line).
pub struct LogWriter {
    path: std::path::PathBuf,
    file: std::fs::File,
}

impl LogWriter {
    /// Create or open a JSONL log file for appending.
    pub fn new(path: &std::path::Path) -> Result<Self, std::io::Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
        })
    }

    /// Write a single log entry as a JSON line.
    pub fn write_entry(&mut self, entry: &DistributedLogEntry) -> Result<(), std::io::Error> {
        use std::io::Write;
        let json = serde_json::to_string(entry)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        writeln!(self.file, "{}", json)?;
        Ok(())
    }

    /// Flush buffered writes to disk.
    pub fn flush(&mut self) -> Result<(), std::io::Error> {
        use std::io::Write;
        self.file.flush()
    }

    /// Path of the log file.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

/// What a log file or a folder of them has.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct LogContents {
    /// The entries, from the oldest to the newest.
    pub entries: Vec<DistributedLogEntry>,
    /// What could not be read, in words: a file that does not open, or the lines
    /// of one that are not entries.
    pub problems: Vec<String>,
}

/// Reads log entries from JSONL files.
pub struct LogReader;

impl LogReader {
    /// Read a file, or every `.jsonl` file of a folder, and say what could not be
    /// read. Only a path that cannot be opened is an error.
    pub fn read(path: &std::path::Path) -> Result<LogContents, std::io::Error> {
        let mut contents = LogContents::default();
        if path.is_dir() {
            for file in jsonl_files(path)? {
                if let Err(e) = Self::read_into(&file, &mut contents) {
                    contents.problems.push(format!("{}: {e}", file.display()));
                }
            }
        } else {
            Self::read_into(path, &mut contents)?;
        }
        contents.entries.sort_by_key(|e| e.timestamp_ms);
        Ok(contents)
    }

    fn read_into(path: &std::path::Path, contents: &mut LogContents) -> Result<(), std::io::Error> {
        let (entries, unread) = parse_lines(&std::fs::read(path)?);
        contents.entries.extend(entries);
        if unread > 0 {
            contents.problems.push(not_entries(path, unread));
        }
        Ok(())
    }

    /// Read the entries of a single JSONL file, in the order of the file. Lines
    /// that are not entries are left out; [`Self::read`] says how many there are.
    pub fn read_file(path: &std::path::Path) -> Result<Vec<DistributedLogEntry>, std::io::Error> {
        Ok(parse_lines(&std::fs::read(path)?).0)
    }

    /// The entries of every `.jsonl` file of a folder, sorted by timestamp. What
    /// cannot be read is left out; [`Self::read`] says it.
    pub fn read_dir(dir: &std::path::Path) -> Result<Vec<DistributedLogEntry>, std::io::Error> {
        Ok(Self::read(dir)?.entries)
    }

    /// The traces of a file or a folder, the most recent first.
    pub fn list_traces(path: &std::path::Path) -> Result<Vec<TraceSummary>, std::io::Error> {
        Ok(Self::summarize(&Self::read(path)?.entries))
    }

    /// The traces of some entries, the most recent first.
    pub fn summarize<'a>(
        entries: impl IntoIterator<Item = &'a DistributedLogEntry>,
    ) -> Vec<TraceSummary> {
        let mut traces: HashMap<String, TraceSummary> = HashMap::new();

        for entry in entries {
            let summary = traces
                .entry(entry.trace_id.clone())
                .or_insert_with(|| TraceSummary {
                    trace_id: entry.trace_id.clone(),
                    entry_count: 0,
                    first_timestamp_ms: entry.timestamp_ms,
                    last_timestamp_ms: entry.timestamp_ms,
                    nodes: Vec::new(),
                    levels: HashMap::new(),
                });

            summary.entry_count += 1;
            if entry.timestamp_ms < summary.first_timestamp_ms {
                summary.first_timestamp_ms = entry.timestamp_ms;
            }
            if entry.timestamp_ms > summary.last_timestamp_ms {
                summary.last_timestamp_ms = entry.timestamp_ms;
            }
            if !summary.nodes.contains(&entry.node_id) {
                summary.nodes.push(entry.node_id.clone());
            }
            *summary.levels.entry(entry.level.to_string()).or_insert(0) += 1;
        }

        let mut result: Vec<TraceSummary> = traces.into_values().collect();
        result.sort_by_key(|e| std::cmp::Reverse(e.last_timestamp_ms));
        result
    }
}

/// The `.jsonl` files of a folder, in order.
fn jsonl_files(dir: &std::path::Path) -> Result<Vec<std::path::PathBuf>, std::io::Error> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "jsonl") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn not_entries(path: &std::path::Path, lines: usize) -> String {
    format!("{}: lines that are not entries: {lines}", path.display())
}

/// The entries of some lines, and how many lines are not entries.
fn parse_lines(bytes: &[u8]) -> (Vec<DistributedLogEntry>, usize) {
    let mut entries = Vec::new();
    let mut unread = 0;
    for line in bytes.split(|b| *b == b'\n') {
        if line.trim_ascii().is_empty() {
            continue;
        }
        match serde_json::from_slice(line) {
            Ok(entry) => entries.push(entry),
            Err(_) => unread += 1,
        }
    }
    (entries, unread)
}

/// Tails a JSONL log file, yielding new entries as they are appended.
pub struct LogTailer {
    path: std::path::PathBuf,
    last_pos: u64,
}

impl LogTailer {
    /// Start tailing a JSONL file from the current end.
    pub fn new(path: &std::path::Path) -> Result<Self, std::io::Error> {
        let metadata = std::fs::metadata(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            last_pos: metadata.len(),
        })
    }

    /// Start tailing from the beginning of the file.
    pub fn from_start(path: &std::path::Path) -> Result<Self, std::io::Error> {
        let _ = std::fs::metadata(path)?; // verify exists
        Ok(Self {
            path: path.to_path_buf(),
            last_pos: 0,
        })
    }

    /// Check for new entries appended since last call. A line still being written
    /// waits for its end, and a file that is shorter than it was is another one,
    /// read from its start.
    pub fn next_entries(&mut self) -> Result<Vec<DistributedLogEntry>, std::io::Error> {
        Ok(self.next_lines()?.0)
    }

    /// The new entries, and how many of the new lines are not entries.
    fn next_lines(&mut self) -> Result<(Vec<DistributedLogEntry>, usize), std::io::Error> {
        use std::io::{Read, Seek, SeekFrom};

        let mut file = std::fs::File::open(&self.path)?;
        let len = file.metadata()?.len();
        if len < self.last_pos {
            self.last_pos = 0;
        }
        if len == self.last_pos {
            return Ok((Vec::new(), 0));
        }

        file.seek(SeekFrom::Start(self.last_pos))?;
        let mut new = Vec::new();
        file.read_to_end(&mut new)?;
        let whole = new.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        self.last_pos += whole as u64;
        Ok(parse_lines(&new[..whole]))
    }
}

/// Follows a log file, or every `.jsonl` file of a folder, those that appear later
/// included: in a folder each node has its own.
pub struct LogFollower {
    source: std::path::PathBuf,
    tailers: std::collections::BTreeMap<std::path::PathBuf, LogTailer>,
}

impl LogFollower {
    /// Follow from now on.
    pub fn new(source: &std::path::Path) -> Result<Self, std::io::Error> {
        Self::open(source, LogTailer::new)
    }

    /// Follow with what is already there: the first call to
    /// [`Self::next_entries`] gives it.
    pub fn from_start(source: &std::path::Path) -> Result<Self, std::io::Error> {
        Self::open(source, LogTailer::from_start)
    }

    fn open(
        source: &std::path::Path,
        tail: impl Fn(&std::path::Path) -> Result<LogTailer, std::io::Error>,
    ) -> Result<Self, std::io::Error> {
        let files = if source.is_dir() {
            jsonl_files(source)?
        } else {
            vec![source.to_path_buf()]
        };
        let mut tailers = std::collections::BTreeMap::new();
        for file in files {
            let tailer = tail(&file)?;
            tailers.insert(file, tailer);
        }
        Ok(Self {
            source: source.to_path_buf(),
            tailers,
        })
    }

    /// How many files are followed.
    pub fn files(&self) -> usize {
        self.tailers.len()
    }

    /// What has been written since the last call, from the oldest to the newest,
    /// and what could not be read.
    pub fn next_entries(&mut self) -> LogContents {
        let mut new = LogContents::default();
        if self.source.is_dir() {
            match jsonl_files(&self.source) {
                Ok(files) => {
                    for file in files {
                        self.tailers.entry(file.clone()).or_insert(LogTailer {
                            path: file,
                            last_pos: 0,
                        });
                    }
                }
                Err(e) => new.problems.push(format!("{}: {e}", self.source.display())),
            }
        }
        for (path, tailer) in &mut self.tailers {
            match tailer.next_lines() {
                Ok((entries, unread)) => {
                    new.entries.extend(entries);
                    if unread > 0 {
                        new.problems.push(not_entries(path, unread));
                    }
                }
                Err(e) => new.problems.push(format!("{}: {e}", path.display())),
            }
        }
        new.entries.sort_by_key(|e| e.timestamp_ms);
        new
    }
}

/// Colorize a log line for terminal output based on level.
pub fn colorize_level(level: LogLevel, text: &str) -> String {
    match level {
        LogLevel::Error => format!("\x1b[31m{}\x1b[0m", text),
        LogLevel::Warn => format!("\x1b[33m{}\x1b[0m", text),
        LogLevel::Info => text.to_string(),
        LogLevel::Debug => format!("\x1b[90m{}\x1b[0m", text),
        LogLevel::Trace => format!("\x1b[90m{}\x1b[0m", text),
    }
}

/// Parse a log level from a string (case-insensitive).
pub fn parse_log_level(s: &str) -> Option<LogLevel> {
    match s.to_lowercase().as_str() {
        "trace" => Some(LogLevel::Trace),
        "debug" => Some(LogLevel::Debug),
        "info" => Some(LogLevel::Info),
        "warn" | "warning" => Some(LogLevel::Warn),
        "error" => Some(LogLevel::Error),
        _ => None,
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(
        trace_id: &str,
        node: &str,
        level: LogLevel,
        op: &str,
        msg: &str,
        ts: u64,
    ) -> DistributedLogEntry {
        DistributedLogEntry {
            trace_id: trace_id.to_string(),
            node_id: node.to_string(),
            span_id: format!("span-{}", ts),
            parent_span_id: None,
            timestamp_ms: ts,
            level,
            message: msg.to_string(),
            operation: op.to_string(),
            duration_ms: None,
            attributes: HashMap::new(),
        }
    }

    #[test]
    fn test_distributed_log_entry_serialize() {
        let entry =
            DistributedLogEntry::new("trace-1", "node-A", LogLevel::Info, "test.op", "hello")
                .with_attr("key", "value")
                .with_duration(42);

        let json = serde_json::to_string(&entry).unwrap();
        let parsed: DistributedLogEntry = serde_json::from_str(&json).unwrap();

        assert_eq!(parsed.trace_id, "trace-1");
        assert_eq!(parsed.node_id, "node-A");
        assert_eq!(parsed.level, LogLevel::Info);
        assert_eq!(parsed.duration_ms, Some(42));
        assert_eq!(parsed.attributes.get("key").unwrap(), "value");
    }

    #[test]
    fn test_trace_context_propagation() {
        let ctx = TraceContext::with_log_collection("node-A");
        assert!(!ctx.trace_id.is_empty());
        assert_eq!(ctx.origin_node, "node-A");
        assert!(ctx.collect_logs);
        assert_eq!(ctx.max_log_entries, 100);

        let child = TraceContext::child(&ctx.trace_id, "node-B", "parent-span");
        assert_eq!(child.trace_id, ctx.trace_id);
        assert_eq!(child.origin_node, "node-B");
        assert_eq!(child.parent_span_id.as_deref(), Some("parent-span"));
    }

    #[test]
    fn test_log_collector_basic() {
        let mut config = LogCollectorConfig::default();
        config.min_level = LogLevel::Debug; // include Debug entries
        let mut collector = LogCollector::new("node-A", config);

        collector.log("trace-1", LogLevel::Info, "test.op", "message 1");
        collector.log("trace-1", LogLevel::Debug, "test.op", "message 2");
        collector.log("trace-1", LogLevel::Warn, "test.op", "message 3");

        let logs = collector.get_trace_logs("trace-1");
        assert_eq!(logs.len(), 3);
        assert_eq!(logs[0].message, "message 1");

        assert_eq!(collector.active_trace_count(), 1);
        assert_eq!(collector.total_entry_count(), 3);
    }

    #[test]
    fn test_log_collector_merge_remote() {
        let mut collector = LogCollector::new("node-A", LogCollectorConfig::default());

        // Local log
        collector.add_entry(
            "trace-1",
            make_entry("trace-1", "node-A", LogLevel::Info, "op", "local", 100),
        );

        // Remote logs from node B
        let remote = vec![
            make_entry("trace-1", "node-B", LogLevel::Info, "op", "remote 1", 50),
            make_entry("trace-1", "node-B", LogLevel::Info, "op", "remote 2", 150),
        ];
        collector.merge_remote_logs("trace-1", remote);

        let logs = collector.get_trace_logs("trace-1");
        assert_eq!(logs.len(), 3);
    }

    #[test]
    fn test_log_collector_unified_sorted() {
        let mut collector = LogCollector::new("node-A", LogCollectorConfig::default());

        collector.add_entry(
            "t1",
            make_entry("t1", "A", LogLevel::Info, "op", "third", 300),
        );
        collector.add_entry(
            "t1",
            make_entry("t1", "A", LogLevel::Info, "op", "first", 100),
        );

        let remote = vec![make_entry("t1", "B", LogLevel::Info, "op", "second", 200)];
        collector.merge_remote_logs("t1", remote);

        let unified = collector.get_unified_log("t1");
        assert_eq!(unified.len(), 3);
        assert_eq!(unified[0].message, "first");
        assert_eq!(unified[1].message, "second");
        assert_eq!(unified[2].message, "third");
    }

    #[test]
    fn test_log_collector_max_entries() {
        let mut config = LogCollectorConfig::default();
        config.max_entries_per_trace = 3;
        let mut collector = LogCollector::new("A", config);

        for i in 0..5 {
            collector.add_entry(
                "t1",
                make_entry(
                    "t1",
                    "A",
                    LogLevel::Info,
                    "op",
                    &format!("msg {}", i),
                    i as u64,
                ),
            );
        }

        let logs = collector.get_trace_logs("t1");
        assert_eq!(logs.len(), 3);
        // Oldest should have been evicted
        assert_eq!(logs[0].message, "msg 2");
    }

    #[test]
    fn test_log_collector_retention() {
        let mut config = LogCollectorConfig::default();
        config.retention_secs = 0; // Expire immediately
        let mut collector = LogCollector::new("A", config);

        collector.log("t1", LogLevel::Info, "op", "old");
        // Force last_activity to be in the past
        collector.last_activity.insert("t1".to_string(), 0);

        collector.cleanup_expired();
        assert_eq!(collector.active_trace_count(), 0);
    }

    #[test]
    fn test_log_collector_share_disabled() {
        let mut config = LogCollectorConfig::default();
        config.share_logs = false;
        let mut collector = LogCollector::new("A", config);

        collector.log("t1", LogLevel::Info, "op", "private");

        let shareable = collector.get_shareable_logs("t1", 10, LogLevel::Info);
        assert!(shareable.is_none());
    }

    #[test]
    fn test_log_collector_share_enabled_filtered() {
        let mut collector = LogCollector::new("A", LogCollectorConfig::default());

        collector.add_entry(
            "t1",
            make_entry("t1", "A", LogLevel::Debug, "op", "debug msg", 100),
        );
        collector.add_entry(
            "t1",
            make_entry("t1", "A", LogLevel::Info, "op", "info msg", 200),
        );
        collector.add_entry(
            "t1",
            make_entry("t1", "A", LogLevel::Error, "op", "error msg", 300),
        );

        // Request only Warn+ level
        let shareable = collector
            .get_shareable_logs("t1", 10, LogLevel::Warn)
            .unwrap();
        assert_eq!(shareable.len(), 1);
        assert_eq!(shareable[0].message, "error msg");
    }

    #[test]
    fn test_export_json() {
        let mut collector = LogCollector::new("A", LogCollectorConfig::default());
        collector.add_entry(
            "t1",
            make_entry("t1", "A", LogLevel::Info, "op", "test", 100),
        );

        let json = collector.export_trace("t1", ExportFormat::Json);
        assert!(json.contains("\"trace_id\""));
        assert!(json.contains("\"test\""));

        // Should be valid JSON
        let parsed: Vec<DistributedLogEntry> = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.len(), 1);
    }

    #[test]
    fn test_export_text() {
        let mut collector = LogCollector::new("A", LogCollectorConfig::default());
        collector.add_entry(
            "t1",
            make_entry(
                "t1",
                "node-A",
                LogLevel::Warn,
                "rag.query",
                "slow query",
                100,
            ),
        );

        let text = collector.export_trace("t1", ExportFormat::Text);
        assert!(text.contains("WARN"));
        assert!(text.contains("node-A"));
        assert!(text.contains("rag.query"));
        assert!(text.contains("slow query"));
    }

    #[test]
    fn test_generate_trace_id_unique() {
        let id1 = generate_trace_id();
        let id2 = generate_trace_id();
        assert_ne!(id1, id2);
        assert_eq!(id1.len(), 32); // 2x 16 hex chars
    }

    #[test]
    fn test_log_level_ordering() {
        assert!(LogLevel::Trace < LogLevel::Debug);
        assert!(LogLevel::Debug < LogLevel::Info);
        assert!(LogLevel::Info < LogLevel::Warn);
        assert!(LogLevel::Warn < LogLevel::Error);
    }

    // ── File I/O tests ──────────────────────────────────────────────

    #[test]
    fn test_log_writer_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.jsonl");

        // Write
        let mut writer = LogWriter::new(&path).unwrap();
        writer
            .write_entry(&make_entry("t1", "A", LogLevel::Info, "op1", "hello", 100))
            .unwrap();
        writer
            .write_entry(&make_entry(
                "t1",
                "B",
                LogLevel::Warn,
                "op2",
                "warning",
                200,
            ))
            .unwrap();
        writer.flush().unwrap();

        // Read
        let entries = LogReader::read_file(&path).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].message, "hello");
        assert_eq!(entries[1].message, "warning");
        assert_eq!(entries[1].node_id, "B");
    }

    #[test]
    fn test_log_reader_dir() {
        let dir = tempfile::tempdir().unwrap();

        // Write two files
        let mut w1 = LogWriter::new(&dir.path().join("a.jsonl")).unwrap();
        w1.write_entry(&make_entry(
            "t1",
            "A",
            LogLevel::Info,
            "op",
            "from file a",
            300,
        ))
        .unwrap();
        w1.flush().unwrap();

        let mut w2 = LogWriter::new(&dir.path().join("b.jsonl")).unwrap();
        w2.write_entry(&make_entry(
            "t1",
            "B",
            LogLevel::Info,
            "op",
            "from file b",
            100,
        ))
        .unwrap();
        w2.flush().unwrap();

        let entries = LogReader::read_dir(dir.path()).unwrap();
        assert_eq!(entries.len(), 2);
        // Sorted by timestamp
        assert_eq!(entries[0].message, "from file b"); // ts=100
        assert_eq!(entries[1].message, "from file a"); // ts=300
    }

    #[test]
    fn test_list_traces() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.jsonl");

        let mut writer = LogWriter::new(&path).unwrap();
        writer
            .write_entry(&make_entry("t1", "A", LogLevel::Info, "op", "msg1", 100))
            .unwrap();
        writer
            .write_entry(&make_entry("t1", "B", LogLevel::Error, "op", "msg2", 200))
            .unwrap();
        writer
            .write_entry(&make_entry("t2", "A", LogLevel::Warn, "op", "msg3", 150))
            .unwrap();
        writer.flush().unwrap();

        let traces = LogReader::list_traces(&path).unwrap();
        assert_eq!(traces.len(), 2);

        // Most recent first (t1 has last_ts=200, t2 has last_ts=150)
        assert_eq!(traces[0].trace_id, "t1");
        assert_eq!(traces[0].entry_count, 2);
        assert_eq!(traces[0].nodes.len(), 2);
        assert_eq!(traces[1].trace_id, "t2");
        assert_eq!(traces[1].entry_count, 1);
    }

    #[test]
    fn test_tail_new_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tail.jsonl");

        // Write initial data
        let mut writer = LogWriter::new(&path).unwrap();
        writer
            .write_entry(&make_entry("t1", "A", LogLevel::Info, "op", "initial", 100))
            .unwrap();
        writer.flush().unwrap();

        // Start tailing from current end
        let mut tailer = LogTailer::new(&path).unwrap();

        // No new entries yet
        let new = tailer.next_entries().unwrap();
        assert!(new.is_empty());

        // Append more data
        writer
            .write_entry(&make_entry("t1", "A", LogLevel::Info, "op", "new1", 200))
            .unwrap();
        writer
            .write_entry(&make_entry("t1", "A", LogLevel::Info, "op", "new2", 300))
            .unwrap();
        writer.flush().unwrap();

        // Should see the 2 new entries
        let new = tailer.next_entries().unwrap();
        assert_eq!(new.len(), 2);
        assert_eq!(new[0].message, "new1");
        assert_eq!(new[1].message, "new2");

        // No more new entries
        let new = tailer.next_entries().unwrap();
        assert!(new.is_empty());
    }

    #[test]
    fn a_line_is_read_when_it_is_whole_and_only_once() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("half.jsonl");
        let line = serde_json::to_string(&make_entry("t1", "A", LogLevel::Info, "op", "whole", 1));
        let line = line.unwrap();
        let mut file = std::fs::File::create(&path).unwrap();
        let mut tailer = LogTailer::from_start(&path).unwrap();

        file.write_all(&line.as_bytes()[..20]).unwrap();
        assert!(tailer.next_entries().unwrap().is_empty());
        file.write_all(&line.as_bytes()[20..]).unwrap();
        file.write_all(b"\n").unwrap();
        assert_eq!(tailer.next_entries().unwrap()[0].message, "whole");
        assert!(tailer.next_entries().unwrap().is_empty());

        // Another file with the same name, and shorter.
        std::fs::write(&path, format!("{}\n", line.replace("whole", "new"))).unwrap();
        assert_eq!(tailer.next_entries().unwrap()[0].message, "new");
    }

    #[test]
    fn a_folder_is_followed_whole() {
        let dir = tempfile::tempdir().unwrap();
        let write = |node: &str, at: u64| {
            let mut writer = LogWriter::new(&dir.path().join(format!("{node}.jsonl"))).unwrap();
            let entry = make_entry("t1", node, LogLevel::Info, "op", "hello", at);
            writer.write_entry(&entry).unwrap();
        };
        write("A", 1);
        write("B", 2);
        let mut follower = LogFollower::new(dir.path()).unwrap();
        assert_eq!(follower.files(), 2);
        assert!(follower.next_entries().entries.is_empty());

        // The second, a node that was not there, and the first.
        write("B", 5);
        write("C", 4);
        write("A", 3);
        let new = follower.next_entries();
        let nodes: Vec<&str> = new.entries.iter().map(|e| e.node_id.as_str()).collect();
        assert_eq!(nodes, ["A", "C", "B"]);
        assert!(new.problems.is_empty());
        assert!(LogFollower::new(&dir.path().join("none")).is_err());
        let all = LogFollower::from_start(dir.path()).unwrap().next_entries();
        assert_eq!(all.entries.len(), 5);
    }

    #[test]
    fn what_a_log_has_that_is_not_an_entry_is_told() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.jsonl");
        let entry = make_entry("t1", "A", LogLevel::Info, "op", "good", 1);
        let line = serde_json::to_string(&entry).unwrap();
        std::fs::write(&path, format!("{line}\nnot an entry\n\n{{}}\n")).unwrap();

        let read = LogReader::read(dir.path()).unwrap();
        assert_eq!(read.entries.len(), 1);
        assert_eq!(read.problems.len(), 1);
        assert!(read.problems[0].ends_with("not entries: 2"));
        assert_eq!(LogReader::summarize(&read.entries)[0].entry_count, 1);
    }

    #[test]
    fn an_exported_message_keeps_its_commas_and_its_lines() {
        let entry = make_entry("t1", "A", LogLevel::Info, "op", "a, \"b\"\nc", 1);
        let csv = write_entries(&[&entry], ExportFormat::Csv);
        assert!(csv.contains(",op,\"a, \"\"b\"\"\nc\",,t1,"));
        assert!("xml".parse::<ExportFormat>().is_err());
    }

    #[test]
    fn test_trace_summary_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("summary.jsonl");

        let mut writer = LogWriter::new(&path).unwrap();
        writer
            .write_entry(&make_entry("t1", "node-A", LogLevel::Info, "op", "a", 100))
            .unwrap();
        writer
            .write_entry(&make_entry("t1", "node-A", LogLevel::Info, "op", "b", 200))
            .unwrap();
        writer
            .write_entry(&make_entry("t1", "node-B", LogLevel::Error, "op", "c", 300))
            .unwrap();
        writer.flush().unwrap();

        let traces = LogReader::list_traces(&path).unwrap();
        assert_eq!(traces.len(), 1);

        let t = &traces[0];
        assert_eq!(t.entry_count, 3);
        assert_eq!(t.first_timestamp_ms, 100);
        assert_eq!(t.last_timestamp_ms, 300);
        assert!(t.nodes.contains(&"node-A".to_string()));
        assert!(t.nodes.contains(&"node-B".to_string()));
        assert_eq!(*t.levels.get("INFO").unwrap(), 2);
        assert_eq!(*t.levels.get("ERROR").unwrap(), 1);
    }

    #[test]
    fn test_parse_log_level() {
        assert_eq!(parse_log_level("info"), Some(LogLevel::Info));
        assert_eq!(parse_log_level("WARN"), Some(LogLevel::Warn));
        assert_eq!(parse_log_level("Error"), Some(LogLevel::Error));
        assert_eq!(parse_log_level("warning"), Some(LogLevel::Warn));
        assert_eq!(parse_log_level("unknown"), None);
    }
}
