//! Unified Storage Context — persist and restore all subsystem state.
//!
//! Inspired by LlamaIndex's StorageContext pattern: a single object that
//! coordinates persistence of all subsystems to a configurable data directory.
//!
//! # Design
//!
//! - JSON files for config-like data (tiers, bandit, watcher, snapshots)
//! - SQLite (via UnifiedDb) for write-heavy data (audit, graph layers)
//! - Auto-save with configurable intervals and dirty-flag batching
//! - drain_writes() guarantee for error paths and shutdown

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Configuration for the storage context.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StorageConfig {
    /// Root directory for all persisted data.
    pub data_dir: PathBuf,
    /// How often [`StorageContext::save_if_due`] saves, in seconds (0 = never: only
    /// [`StorageContext::drain_writes`] does).
    pub auto_save_interval_secs: u64,
    /// Whether [`StorageContext::restore_json`] reads what was saved.
    pub restore_on_startup: bool,
    /// Whether what has changes is saved when the context goes away, with the
    /// function given to [`StorageContext::set_saver`].
    pub persist_on_shutdown: bool,
    /// Version of what is saved. A folder of another version is neither read nor
    /// written until [`StorageContext::adopt_schema`].
    pub schema_version: u32,
}

with_setters!(StorageConfig {
    with_data_dir -> data_dir: PathBuf,
    with_auto_save_interval_secs -> auto_save_interval_secs: u64,
    with_restore_on_startup -> restore_on_startup: bool,
    with_persist_on_shutdown -> persist_on_shutdown: bool,
    with_schema_version -> schema_version: u32,
});

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from(".ai_assistant_data"),
            auto_save_interval_secs: 30,
            restore_on_startup: true,
            persist_on_shutdown: true,
            schema_version: 1,
        }
    }
}

/// Tracks which subsystems have unsaved changes.
#[derive(Debug, Default)]
pub struct DirtyFlags {
    pub bandit: AtomicBool,
    pub tiers: AtomicBool,
    pub procedures: AtomicBool,
    pub snapshots: AtomicBool,
    pub watcher: AtomicBool,
    pub audit: AtomicBool,
    pub graph_layers: AtomicBool,
}

impl DirtyFlags {
    /// Mark a subsystem as dirty (has unsaved changes).
    pub fn mark(&self, subsystem: Subsystem) {
        match subsystem {
            Subsystem::Bandit => self.bandit.store(true, Ordering::Relaxed),
            Subsystem::Tiers => self.tiers.store(true, Ordering::Relaxed),
            Subsystem::Procedures => self.procedures.store(true, Ordering::Relaxed),
            Subsystem::Snapshots => self.snapshots.store(true, Ordering::Relaxed),
            Subsystem::Watcher => self.watcher.store(true, Ordering::Relaxed),
            Subsystem::Audit => self.audit.store(true, Ordering::Relaxed),
            Subsystem::GraphLayers => self.graph_layers.store(true, Ordering::Relaxed),
        }
    }

    /// Check and clear a dirty flag. Returns true if it was dirty.
    pub fn take(&self, subsystem: Subsystem) -> bool {
        match subsystem {
            Subsystem::Bandit => self.bandit.swap(false, Ordering::Relaxed),
            Subsystem::Tiers => self.tiers.swap(false, Ordering::Relaxed),
            Subsystem::Procedures => self.procedures.swap(false, Ordering::Relaxed),
            Subsystem::Snapshots => self.snapshots.swap(false, Ordering::Relaxed),
            Subsystem::Watcher => self.watcher.swap(false, Ordering::Relaxed),
            Subsystem::Audit => self.audit.swap(false, Ordering::Relaxed),
            Subsystem::GraphLayers => self.graph_layers.swap(false, Ordering::Relaxed),
        }
    }

    /// Check if any subsystem is dirty.
    pub fn any_dirty(&self) -> bool {
        self.bandit.load(Ordering::Relaxed)
            || self.tiers.load(Ordering::Relaxed)
            || self.procedures.load(Ordering::Relaxed)
            || self.snapshots.load(Ordering::Relaxed)
            || self.watcher.load(Ordering::Relaxed)
            || self.audit.load(Ordering::Relaxed)
            || self.graph_layers.load(Ordering::Relaxed)
    }
}

/// Identifiers for persistable subsystems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subsystem {
    Bandit,
    Tiers,
    Procedures,
    Snapshots,
    Watcher,
    Audit,
    GraphLayers,
}

/// Unified storage context that coordinates persistence of all subsystems.
pub struct StorageContext {
    config: StorageConfig,
    dirty: DirtyFlags,
    last_save: Mutex<Instant>,
    saver: Mutex<Option<Saver>>,
}

/// Saves the data of a subsystem.
type Saver = Box<dyn FnMut(Subsystem) -> Result<(), String> + Send>;

/// The file with the version of what is saved. It has no `.json`: it is of no
/// subsystem.
const SCHEMA_FILE: &str = "schema_version";

impl StorageContext {
    /// Create a new storage context with the given configuration.
    /// Creates the data directory if it doesn't exist.
    pub fn new(config: StorageConfig) -> Self {
        let _ = std::fs::create_dir_all(&config.data_dir);
        Self {
            config,
            dirty: DirtyFlags::default(),
            last_save: Mutex::new(Instant::now()),
            saver: Mutex::new(None),
        }
    }

    /// Give the function that saves a subsystem, for
    /// [`save_if_due`](Self::save_if_due) and for when the context goes away.
    pub fn set_saver<F>(&self, saver: F)
    where
        F: FnMut(Subsystem) -> Result<(), String> + Send + 'static,
    {
        *self.saver.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(saver));
    }

    /// Save what has changes if `auto_save_interval_secs` have passed since the last
    /// time. Your program calls it now and then: there is no clock here. Returns
    /// whether it was time.
    pub fn save_if_due(&self) -> bool {
        let interval = self.config.auto_save_interval_secs;
        {
            let mut last = self.last_save.lock().unwrap_or_else(|e| e.into_inner());
            if interval == 0 || last.elapsed().as_secs() < interval {
                return false;
            }
            *last = Instant::now();
        }
        self.save_with_saver()
    }

    fn save_with_saver(&self) -> bool {
        let mut saver = self.saver.lock().unwrap_or_else(|e| e.into_inner());
        match saver.as_mut() {
            Some(saver) => self.drain_writes(saver),
            None if self.dirty.any_dirty() => {
                log::warn!("there are changes, and no function to save them");
                return false;
            }
            None => {}
        }
        true
    }

    /// The version of what the folder has. `None` if nothing says it: a new folder,
    /// or one from before they said it.
    pub fn stored_schema(&self) -> Option<u32> {
        let text = std::fs::read_to_string(self.config.data_dir.join(SCHEMA_FILE)).ok()?;
        text.trim().parse().ok()
    }

    /// Say that the folder has the version of the configuration: you have converted
    /// what it had, or it does not matter.
    pub fn adopt_schema(&self) -> Result<(), String> {
        let path = self.config.data_dir.join(SCHEMA_FILE);
        std::fs::write(&path, self.config.schema_version.to_string())
            .map_err(|e| format!("Write {}: {e}", path.display()))
    }

    fn check_schema(&self) -> Result<Option<u32>, String> {
        let stored = self.stored_schema();
        match stored {
            Some(stored) if stored != self.config.schema_version => Err(format!(
                "{} has the version {stored} of the data, and this is the {}",
                self.config.data_dir.display(),
                self.config.schema_version
            )),
            _ => Ok(stored),
        }
    }

    /// Like [`load_json`](Self::load_json), for when the program starts. `None` if
    /// there is nothing saved or the configuration says that it is not restored.
    pub fn restore_json<T: for<'de> Deserialize<'de>>(
        &self,
        name: &str,
    ) -> Result<Option<T>, String> {
        if !self.config.restore_on_startup || !self.exists(name) {
            return Ok(None);
        }
        self.load_json(name).map(Some)
    }

    /// Create with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(StorageConfig::default())
    }

    /// Get the data directory path.
    pub fn data_dir(&self) -> &Path {
        &self.config.data_dir
    }

    /// Get the path for a specific subsystem's data file.
    pub fn subsystem_path(&self, name: &str) -> PathBuf {
        self.config.data_dir.join(format!("{}.json", name))
    }

    /// Get the dirty flags (for subsystems to mark themselves).
    pub fn dirty(&self) -> &DirtyFlags {
        &self.dirty
    }

    /// Save a serializable value to a JSON file in the data directory.
    /// Uses atomic write (temp file + rename) for crash safety.
    pub fn save_json<T: Serialize>(&self, name: &str, data: &T) -> Result<(), String> {
        if self.check_schema()?.is_none() {
            self.adopt_schema()?;
        }
        let path = self.subsystem_path(name);
        let json =
            serde_json::to_string_pretty(data).map_err(|e| format!("Serialize {}: {}", name, e))?;
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &json).map_err(|e| format!("Write {}: {}", name, e))?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("Rename {}: {}", name, e))?;
        Ok(())
    }

    /// Load a deserializable value from a JSON file in the data directory.
    pub fn load_json<T: for<'de> Deserialize<'de>>(&self, name: &str) -> Result<T, String> {
        self.check_schema()?;
        let path = self.subsystem_path(name);
        let data = std::fs::read_to_string(&path).map_err(|e| format!("Read {}: {}", name, e))?;
        serde_json::from_str(&data).map_err(|e| format!("Deserialize {}: {}", name, e))
    }

    /// Check if a subsystem's data file exists.
    pub fn exists(&self, name: &str) -> bool {
        self.subsystem_path(name).exists()
    }

    /// Drain all dirty writes — flush every subsystem that has pending changes. One
    /// that cannot be saved still has them.
    /// Call this in error paths, shutdown handlers, and Drop.
    ///
    /// Takes closures for each subsystem's save logic since StorageContext
    /// doesn't own the subsystem data.
    pub fn drain_writes<F>(&self, mut save_fn: F)
    where
        F: FnMut(Subsystem) -> Result<(), String>,
    {
        let subsystems = [
            Subsystem::Bandit,
            Subsystem::Tiers,
            Subsystem::Procedures,
            Subsystem::Snapshots,
            Subsystem::Watcher,
            Subsystem::Audit,
            Subsystem::GraphLayers,
        ];

        for sub in &subsystems {
            if self.dirty.take(*sub) {
                if let Err(e) = save_fn(*sub) {
                    self.dirty.mark(*sub);
                    log::error!("{sub:?} was not saved: {e}");
                }
            }
        }
    }

    /// List all persisted subsystem files in the data directory.
    pub fn list_persisted(&self) -> Vec<String> {
        let mut names = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&self.config.data_dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.path().file_stem() {
                    if entry
                        .path()
                        .extension()
                        .map(|e| e == "json")
                        .unwrap_or(false)
                    {
                        names.push(name.to_string_lossy().to_string());
                    }
                }
            }
        }
        names.sort();
        names
    }

    /// Total size of all persisted data in bytes.
    pub fn total_size_bytes(&self) -> u64 {
        let mut total = 0u64;
        if let Ok(entries) = std::fs::read_dir(&self.config.data_dir) {
            for entry in entries.flatten() {
                if let Ok(meta) = entry.metadata() {
                    total += meta.len();
                }
            }
        }
        total
    }
}

impl Drop for StorageContext {
    fn drop(&mut self) {
        if self.config.persist_on_shutdown {
            self.save_with_saver();
        }
    }
}

impl Default for StorageContext {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ai_assistant_test_storage_{}",
            uuid::Uuid::new_v4()
        ));
        dir
    }

    #[test]
    fn test_storage_context_creates_dir() {
        let dir = test_dir();
        let config = StorageConfig {
            data_dir: dir.clone(),
            ..Default::default()
        };
        let _ctx = StorageContext::new(config);
        assert!(dir.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_load_json_roundtrip() {
        let dir = test_dir();
        let ctx = StorageContext::new(StorageConfig {
            data_dir: dir.clone(),
            ..Default::default()
        });

        // Save
        let data = serde_json::json!({"key": "value", "count": 42});
        ctx.save_json("test_data", &data).unwrap();

        // Load
        let loaded: serde_json::Value = ctx.load_json("test_data").unwrap();
        assert_eq!(loaded["key"], "value");
        assert_eq!(loaded["count"], 42);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dirty_flags() {
        let flags = DirtyFlags::default();
        assert!(!flags.any_dirty());

        flags.mark(Subsystem::Bandit);
        assert!(flags.any_dirty());

        let was_dirty = flags.take(Subsystem::Bandit);
        assert!(was_dirty);
        assert!(!flags.any_dirty());
    }

    #[test]
    fn test_drain_writes() {
        let dir = test_dir();
        let ctx = StorageContext::new(StorageConfig {
            data_dir: dir.clone(),
            ..Default::default()
        });

        ctx.dirty().mark(Subsystem::Bandit);
        ctx.dirty().mark(Subsystem::Tiers);

        let mut saved = Vec::new();
        ctx.drain_writes(|sub| {
            saved.push(sub);
            Ok(())
        });

        assert!(saved.contains(&Subsystem::Bandit));
        assert!(saved.contains(&Subsystem::Tiers));
        assert!(!ctx.dirty().any_dirty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_exists_and_list() {
        let dir = test_dir();
        let ctx = StorageContext::new(StorageConfig {
            data_dir: dir.clone(),
            ..Default::default()
        });

        assert!(!ctx.exists("bandit"));
        ctx.save_json("bandit", &serde_json::json!({})).unwrap();
        assert!(ctx.exists("bandit"));

        let listed = ctx.list_persisted();
        assert!(listed.contains(&"bandit".to_string()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_total_size() {
        let dir = test_dir();
        let ctx = StorageContext::new(StorageConfig {
            data_dir: dir.clone(),
            ..Default::default()
        });

        assert_eq!(ctx.total_size_bytes(), 0);
        ctx.save_json("test", &serde_json::json!({"data": "hello"}))
            .unwrap();
        assert!(ctx.total_size_bytes() > 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_subsystem_path() {
        let ctx = StorageContext::new(StorageConfig {
            data_dir: PathBuf::from("/tmp/test"),
            ..Default::default()
        });
        let path = ctx.subsystem_path("bandit");
        assert_eq!(path, PathBuf::from("/tmp/test/bandit.json"));
    }

    #[test]
    fn what_changed_is_saved_when_the_configuration_says() {
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let config = StorageConfig::default().with_data_dir(dir.path().to_path_buf());
        let saved = Arc::new(Mutex::new(Vec::new()));
        let context = |config: StorageConfig| {
            let context = StorageContext::new(config);
            let saved = Arc::clone(&saved);
            context.set_saver(move |s| {
                saved.lock().unwrap().push(s);
                if s == Subsystem::Audit {
                    return Err("full".to_string());
                }
                Ok(())
            });
            context.dirty().mark(Subsystem::Tiers);
            context
        };
        let count = || std::mem::take(&mut *saved.lock().unwrap()).len();
        drop(context(config.clone()));
        assert_eq!(count(), 1);
        drop(context(config.clone().with_persist_on_shutdown(false)));
        assert_eq!(count(), 0);

        let config = config.with_persist_on_shutdown(false);
        for (seconds, waited, due) in [(0, 9, false), (5, 1, false), (5, 9, true)] {
            let context = context(config.clone().with_auto_save_interval_secs(seconds));
            let before = std::time::Duration::from_secs(waited);
            if let Some(before) = Instant::now().checked_sub(before) {
                *context.last_save.lock().unwrap() = before;
                assert_eq!(context.save_if_due(), due);
                assert_eq!(count(), usize::from(due));
                assert!(!context.save_if_due());
            }
        }

        // What could not be saved is not forgotten
        let context = context(config);
        context.dirty().mark(Subsystem::Audit);
        assert!(context.save_with_saver());
        assert!(context.dirty().take(Subsystem::Audit));
        assert!(!context.dirty().any_dirty());
    }

    #[test]
    fn a_folder_of_another_version_is_left_as_it_is() {
        let dir = tempfile::tempdir().unwrap();
        let config = StorageConfig::default().with_data_dir(dir.path().to_path_buf());
        let first = StorageContext::new(config.clone());
        assert_eq!(first.restore_json::<u32>("n"), Ok(None));
        first.save_json("n", &7u32).unwrap();
        assert_eq!(first.restore_json("n"), Ok(Some(7u32)));
        assert_eq!(first.list_persisted(), ["n"]);

        let quiet = StorageContext::new(config.clone().with_restore_on_startup(false));
        assert_eq!(quiet.restore_json::<u32>("n"), Ok(None));

        let second = StorageContext::new(config.with_schema_version(2));
        assert_eq!(second.stored_schema(), Some(1));
        assert!(second.restore_json::<u32>("n").is_err());
        assert!(second.save_json("n", &8u32).is_err());
        assert_eq!(first.load_json("n"), Ok(7u32));
        second.adopt_schema().unwrap();
        assert_eq!(second.load_json("n"), Ok(7u32));
    }
}
