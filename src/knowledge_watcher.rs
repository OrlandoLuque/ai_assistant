//! Knowledge Watcher — auto-reindex when source documents change on disk.
//!
//! Monitors files and directories that have been indexed into the RAG
//! knowledge base. When a file is modified, it triggers re-indexing
//! of that specific document (re-chunk + re-embed).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

/// Configuration for the knowledge watcher.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct WatcherConfig {
    /// How often you want to call [`KnowledgeWatcher::poll`]: this type has no clock.
    pub poll_interval: Duration,
    /// Whether [`KnowledgeWatcher::poll_and_reindex`] indexes what has changed again,
    /// or only says it.
    pub auto_reindex: bool,
    /// File extensions to watch (empty = all).
    pub watch_extensions: Vec<String>,
    /// Paths to exclude from watching.
    pub exclude_paths: Vec<PathBuf>,
    /// Maximum file size to auto-reindex (bytes). 0 = unlimited.
    pub max_file_size: u64,
}

with_setters!(WatcherConfig {
    with_poll_interval -> poll_interval: Duration,
    with_auto_reindex -> auto_reindex: bool,
    with_watch_extensions -> watch_extensions: Vec<String>,
    with_exclude_paths -> exclude_paths: Vec<PathBuf>,
    with_max_file_size -> max_file_size: u64,
});

impl Default for WatcherConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_secs(30),
            auto_reindex: true,
            watch_extensions: vec![
                "md".into(),
                "txt".into(),
                "pdf".into(),
                "docx".into(),
                "html".into(),
                "rs".into(),
                "py".into(),
                "js".into(),
                "json".into(),
                "toml".into(),
                "yaml".into(),
                "yml".into(),
            ],
            exclude_paths: Vec::new(),
            max_file_size: 50 * 1024 * 1024, // 50 MB
        }
    }
}

/// State of a watched file.
#[derive(Debug, Clone)]
struct WatchedFile {
    path: PathBuf,
    last_modified: SystemTime,
    last_size: u64,
    last_indexed: SystemTime,
}

/// Event emitted when a watched file changes.
#[derive(Debug, Clone)]
pub enum WatchEvent {
    /// File was modified (content changed).
    Modified(PathBuf),
    /// File was created (new file in watched directory).
    Created(PathBuf),
    /// File was deleted.
    Deleted(PathBuf),
}

impl WatchEvent {
    /// The file that it is about.
    pub fn path(&self) -> &Path {
        match self {
            Self::Modified(path) | Self::Created(path) | Self::Deleted(path) => path,
        }
    }
}

/// What [`KnowledgeWatcher::poll_and_reindex`] found and did.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct WatchReport {
    /// All the changes.
    pub events: Vec<WatchEvent>,
    /// The files that have been indexed again, or taken away.
    pub reindexed: Vec<PathBuf>,
    /// The files that could not be, and why. They are still stale, and are tried
    /// again the next time, unless they were deleted.
    pub failed: Vec<(PathBuf, String)>,
}

/// Watches indexed knowledge sources for changes and triggers re-indexing.
pub struct KnowledgeWatcher {
    config: WatcherConfig,
    /// Tracked files: path → state.
    tracked: HashMap<PathBuf, WatchedFile>,
    /// The folders where new files are looked for.
    folders: Vec<PathBuf>,
    /// Pending events to process.
    pending_events: Vec<WatchEvent>,
}

impl KnowledgeWatcher {
    /// Create a new watcher with the given configuration.
    pub fn new(config: WatcherConfig) -> Self {
        Self {
            config,
            tracked: HashMap::new(),
            folders: Vec::new(),
            pending_events: Vec::new(),
        }
    }

    /// Register a file or directory to watch. In a directory, the files that appear
    /// later are watched too; the ones of its subdirectories are not.
    pub fn watch(&mut self, path: &Path) {
        if path.is_file() {
            self.track_file(path);
        } else if path.is_dir() {
            self.track_directory(path);
            if !self.folders.iter().any(|f| f == path) {
                self.folders.push(path.to_path_buf());
            }
        }
    }

    /// Check all tracked files and, with `auto_reindex`, call `reindex` for each one
    /// that has changed, is new or is no longer there, and for the ones that could
    /// not be indexed the last time.
    pub fn poll_and_reindex<F>(&mut self, mut reindex: F) -> WatchReport
    where
        F: FnMut(&WatchEvent) -> Result<(), String>,
    {
        let stale: Vec<PathBuf> = self.stale_files().iter().map(|p| p.to_path_buf()).collect();
        let events = self.poll();
        let mut report = WatchReport {
            events: events.clone(),
            ..Default::default()
        };
        if !self.config.auto_reindex {
            return report;
        }
        self.pending_events.clear();
        let known = |path: &PathBuf| events.iter().any(|e| e.path() == path.as_path());
        let again = stale.into_iter().filter(|path| !known(path));
        let again: Vec<WatchEvent> = again.map(WatchEvent::Modified).collect();
        for event in events.iter().chain(&again) {
            let path = event.path().to_path_buf();
            match reindex(event) {
                Ok(()) => {
                    self.mark_indexed(&path);
                    report.reindexed.push(path);
                }
                Err(e) => report.failed.push((path, e)),
            }
        }
        report
    }

    /// Check all tracked files for changes. Returns events for changed files.
    pub fn poll(&mut self) -> Vec<WatchEvent> {
        let mut events = Vec::new();

        // Check existing tracked files
        let paths: Vec<PathBuf> = self.tracked.keys().cloned().collect();
        for path in &paths {
            if !path.exists() {
                // File was deleted
                events.push(WatchEvent::Deleted(path.clone()));
                self.tracked.remove(path);
                continue;
            }

            if let Ok(metadata) = std::fs::metadata(path) {
                if let Ok(modified) = metadata.modified() {
                    let tracked = self.tracked.get(path).unwrap();
                    let size = metadata.len();

                    // Check if modified since last check
                    if modified > tracked.last_modified || size != tracked.last_size {
                        events.push(WatchEvent::Modified(path.clone()));

                        // Update tracking
                        if let Some(entry) = self.tracked.get_mut(path) {
                            entry.last_modified = modified;
                            entry.last_size = size;
                            // Whatever its date says
                            entry.last_indexed = SystemTime::UNIX_EPOCH;
                        }
                    }
                }
            }
        }

        // Check for new files in tracked directories
        for folder in self.folders.clone() {
            let before: std::collections::HashSet<PathBuf> = self.tracked.keys().cloned().collect();
            self.track_directory(&folder);
            for (path, entry) in &mut self.tracked {
                if !before.contains(path) {
                    entry.last_indexed = SystemTime::UNIX_EPOCH;
                    events.push(WatchEvent::Created(path.clone()));
                }
            }
        }

        self.pending_events.extend(events.clone());
        events
    }

    /// Drain pending events (consumed by the indexer).
    pub fn drain_events(&mut self) -> Vec<WatchEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Number of files being watched.
    pub fn watched_count(&self) -> usize {
        self.tracked.len()
    }

    /// Mark a file as successfully re-indexed.
    pub fn mark_indexed(&mut self, path: &Path) {
        if let Some(entry) = self.tracked.get_mut(path) {
            entry.last_indexed = SystemTime::now();
        }
    }

    /// List files that need re-indexing (modified since last indexed).
    pub fn stale_files(&self) -> Vec<&Path> {
        self.tracked
            .values()
            .filter(|f| f.last_modified > f.last_indexed)
            .map(|f| f.path.as_path())
            .collect()
    }

    /// Check if a path should be watched (extension filter + exclusions).
    fn should_watch(&self, path: &Path) -> bool {
        // Check exclusions
        for excluded in &self.config.exclude_paths {
            if path.starts_with(excluded) {
                return false;
            }
        }

        // Check extension filter
        if !self.config.watch_extensions.is_empty() {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                return self
                    .config
                    .watch_extensions
                    .iter()
                    .any(|w| w.eq_ignore_ascii_case(ext));
            }
            return false;
        }

        true
    }

    /// Track a single file.
    fn track_file(&mut self, path: &Path) {
        if !self.should_watch(path) {
            return;
        }

        if let Ok(metadata) = std::fs::metadata(path) {
            // Check max file size
            if self.config.max_file_size > 0 && metadata.len() > self.config.max_file_size {
                return;
            }

            let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            self.tracked.insert(
                path.to_path_buf(),
                WatchedFile {
                    path: path.to_path_buf(),
                    last_modified: modified,
                    last_size: metadata.len(),
                    last_indexed: SystemTime::now(),
                },
            );
        }
    }

    /// Track all matching files in a directory.
    fn track_directory(&mut self, dir: &Path) {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && !self.tracked.contains_key(&path) {
                    self.track_file(&path);
                }
            }
        }
    }
}

impl Default for KnowledgeWatcher {
    fn default() -> Self {
        Self::new(WatcherConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ai_assistant_test_watcher_{}",
            uuid::Uuid::new_v4()
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn test_watch_file() {
        let dir = test_dir();
        let file = dir.join("test.md");
        std::fs::write(&file, "content").unwrap();

        let mut watcher = KnowledgeWatcher::default();
        watcher.watch(&file);
        assert_eq!(watcher.watched_count(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_watch_directory() {
        let dir = test_dir();
        std::fs::write(dir.join("a.md"), "a").unwrap();
        std::fs::write(dir.join("b.txt"), "b").unwrap();
        std::fs::write(dir.join("c.exe"), "c").unwrap(); // excluded by extension

        let mut watcher = KnowledgeWatcher::default();
        watcher.watch(&dir);
        assert_eq!(watcher.watched_count(), 2); // .md and .txt, not .exe

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_poll_detects_modification() {
        let dir = test_dir();
        let file = dir.join("watched.md");
        std::fs::write(&file, "original").unwrap();

        let mut watcher = KnowledgeWatcher::default();
        watcher.watch(&file);

        // No changes yet
        let events = watcher.poll();
        assert!(events.is_empty());

        // Modify file (need to change timestamp)
        std::thread::sleep(Duration::from_millis(50));
        std::fs::write(&file, "modified content").unwrap();

        let events = watcher.poll();
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], WatchEvent::Modified(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_poll_detects_deletion() {
        let dir = test_dir();
        let file = dir.join("to_delete.md");
        std::fs::write(&file, "data").unwrap();

        let mut watcher = KnowledgeWatcher::default();
        watcher.watch(&file);

        std::fs::remove_file(&file).unwrap();

        let events = watcher.poll();
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], WatchEvent::Deleted(_)));
        assert_eq!(watcher.watched_count(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_stale_files() {
        let dir = test_dir();
        let file = dir.join("stale.md");
        std::fs::write(&file, "v1").unwrap();

        let mut watcher = KnowledgeWatcher::default();
        watcher.watch(&file);

        // Initially not stale (just indexed)
        assert!(watcher.stale_files().is_empty());

        // Simulate modification
        std::thread::sleep(Duration::from_millis(50));
        std::fs::write(&file, "v2").unwrap();
        watcher.poll();

        assert_eq!(watcher.stale_files().len(), 1);

        // Mark as indexed
        watcher.mark_indexed(&file);
        assert!(watcher.stale_files().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_extension_filter() {
        let config = WatcherConfig {
            watch_extensions: vec!["md".into(), "txt".into()],
            ..Default::default()
        };
        let watcher = KnowledgeWatcher::new(config);
        assert!(watcher.should_watch(Path::new("doc.md")));
        assert!(watcher.should_watch(Path::new("readme.txt")));
        assert!(!watcher.should_watch(Path::new("binary.exe")));
    }

    #[test]
    fn test_exclude_paths() {
        let config = WatcherConfig {
            exclude_paths: vec![PathBuf::from("/tmp/secret")],
            ..Default::default()
        };
        let watcher = KnowledgeWatcher::new(config);
        assert!(!watcher.should_watch(Path::new("/tmp/secret/doc.md")));
        assert!(watcher.should_watch(Path::new("/tmp/public/doc.md")));
    }

    #[test]
    fn a_new_file_is_indexed_if_the_configuration_says_so() {
        for auto in [true, false] {
            let dir = test_dir();
            std::fs::write(dir.join("a.md"), "a").unwrap();
            let config = WatcherConfig::default().with_auto_reindex(auto);
            let mut watcher = KnowledgeWatcher::new(config);
            watcher.watch(&dir);
            std::fs::write(dir.join("b.md"), "b").unwrap();
            let mut asked = 0;
            let report = watcher.poll_and_reindex(|event| {
                asked += 1;
                assert!(matches!(event, WatchEvent::Created(_)));
                Err("busy".to_string())
            });
            assert_eq!((report.events.len(), asked), (1, usize::from(auto)));
            assert_eq!(report.failed.len(), usize::from(auto));

            // It is tried again, and then it is done
            let report = watcher.poll_and_reindex(|_| Ok(()));
            assert!(report.events.is_empty());
            let done: Vec<PathBuf> = auto.then(|| dir.join("b.md")).into_iter().collect();
            assert_eq!(report.reindexed, done);
            assert_eq!(watcher.stale_files().is_empty(), auto);
            assert!(
                watcher
                    .poll_and_reindex(|_| Err(String::new()))
                    .failed
                    .len()
                    < 2
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
