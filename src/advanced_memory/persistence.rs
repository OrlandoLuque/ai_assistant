//! Auto-persistence: configuration for automatic memory persistence with
//! compressed snapshots and checksum verification.
//!
//! # This is one of two snapshot stores
//!
//! The other is `unified_persistence::SqliteMemoryStore` (feature `rag`), which keeps
//! snapshots as rows in `unified.db`. Its documentation described itself as
//! *replacing* this one, which was overstated: this path is public, tested and
//! fully usable. The two differ in storage and in what they are good at — see
//! that module for the comparison.
//!
//! What each is for: files here are inspectable and copyable on their own, which
//! is what you want for backups and for moving a memory store between machines;
//! SQLite is what you want when snapshots should live with sessions and be
//! queryable. `SqliteMemoryStore::import_json_snapshots` reads the files this
//! module writes, so choosing one is not a one-way door.

/// Configuration for automatic memory persistence.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct AutoPersistenceConfig {
    /// Base directory for persistence files.
    pub base_dir: std::path::PathBuf,
    /// How often you want to save, in seconds. This type has no clock: your program
    /// reads it and calls [`save_compressed`](Self::save_compressed).
    pub save_interval_secs: u64,
    /// Maximum number of snapshot files to keep (older ones are rotated out).
    pub max_snapshots: usize,
    /// Whether you want to save at the end. Nothing here has the data to do it: your
    /// program reads it and saves.
    pub save_on_drop: bool,
}

impl Default for AutoPersistenceConfig {
    fn default() -> Self {
        Self {
            base_dir: std::path::PathBuf::from("."),
            save_interval_secs: 300,
            max_snapshots: 5,
            save_on_drop: true,
        }
    }
}

impl AutoPersistenceConfig {
    /// Create a new config with the given base directory.
    pub fn new(base_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
            ..Default::default()
        }
    }

    /// Generate a timestamped snapshot filename for the given store name.
    pub fn snapshot_path(&self, store_name: &str) -> std::path::PathBuf {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.base_dir
            .join(format!("{}_{}.json", store_name, timestamp))
    }

    /// List existing snapshots for a store, sorted oldest first.
    ///
    /// Matches both `.json` and `.json.gz`, which is the whole point: until V315
    /// this filtered on `extension() == "json"`, and [`Self::save_compressed`]
    /// writes `{store}_{ts}.json.gz`, whose extension is `gz`. So **this listed
    /// nothing that this module had written** — and since
    /// [`Self::rotate_snapshots`] is built on it, `max_snapshots` never removed
    /// anything and snapshots accumulated without bound.
    pub fn list_snapshots(&self, store_name: &str) -> Vec<std::path::PathBuf> {
        let prefix = format!("{}_", store_name);
        let mut snapshots: Vec<std::path::PathBuf> = std::fs::read_dir(&self.base_dir)
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                // Matched on the whole file name, not `extension()`, because for
                // `a_1.json.gz` that returns `gz` and the stem is `a_1.json`.
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        n.starts_with(&prefix) && (n.ends_with(".json") || n.ends_with(".json.gz"))
                    })
                    .unwrap_or(false)
            })
            .collect();
        snapshots.sort();
        snapshots
    }

    /// Rotate snapshots: remove oldest files if more than max_snapshots exist.
    pub fn rotate_snapshots(&self, store_name: &str) {
        let mut snapshots = self.list_snapshots(store_name);
        while snapshots.len() > self.max_snapshots {
            if let Some(oldest) = snapshots.first() {
                let _ = std::fs::remove_file(oldest);
            }
            snapshots.remove(0);
        }
    }

    // ============================================================
    // Compressed Snapshots (7.1)
    // ============================================================

    /// Save data as a gzip-compressed JSON snapshot.
    pub fn save_compressed(&self, store_name: &str, data: &[u8]) -> Result<(), String> {
        use std::io::Write;
        let path = self.snapshot_path(store_name).with_extension("json.gz");
        let tmp = path.with_extension("tmp.gz");
        let file = std::fs::File::create(&tmp).map_err(|e| format!("Create error: {}", e))?;
        let mut encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        encoder
            .write_all(data)
            .map_err(|e| format!("Compress error: {}", e))?;
        encoder
            .finish()
            .map_err(|e| format!("Flush error: {}", e))?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("Rename error: {}", e))?;
        Ok(())
    }

    /// Load and decompress a gzip JSON snapshot.
    pub fn load_compressed(path: &std::path::Path) -> Result<Vec<u8>, String> {
        use std::io::Read;
        let file = std::fs::File::open(path).map_err(|e| format!("Open error: {}", e))?;
        let mut decoder = flate2::read::GzDecoder::new(file);
        let mut data = Vec::new();
        decoder
            .read_to_end(&mut data)
            .map_err(|e| format!("Decompress error: {}", e))?;
        Ok(data)
    }

    // ============================================================
    // Checksum Verification (7.2)
    // ============================================================

    /// Compute a simple checksum (FNV-1a hash) of data.
    pub fn compute_checksum(data: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf29ce484222325;
        for &byte in data {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash
    }

    /// The file of the checksum of `path`: its whole name and `.checksum`, so that
    /// `a.json` and `a.toml` do not share one.
    fn checksum_path(path: &std::path::Path) -> std::path::PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(".checksum");
        name.into()
    }

    /// Save data with its checksum in another file: `memory.json` has it in
    /// `memory.json.checksum`.
    pub fn save_with_checksum(path: &std::path::Path, data: &[u8]) -> Result<(), String> {
        let checksum = Self::compute_checksum(data);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, data).map_err(|e| format!("Write error: {}", e))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("Rename error: {}", e))?;
        let checksum_path = Self::checksum_path(path);
        std::fs::write(&checksum_path, checksum.to_string())
            .map_err(|e| format!("Checksum write error: {}", e))?;
        Ok(())
    }

    /// Load data and verify its checksum. Without the file of the checksum there
    /// is nothing to verify it with, and that is an error: a file that was never
    /// saved with one is read with `std::fs::read`.
    pub fn load_with_checksum(path: &std::path::Path) -> Result<Vec<u8>, String> {
        let data = std::fs::read(path).map_err(|e| format!("Read error: {}", e))?;
        let mut checksum_path = Self::checksum_path(path);
        let old_name = path.with_extension("checksum");
        if !checksum_path.exists() && old_name.exists() {
            checksum_path = old_name;
        }
        let stored = std::fs::read_to_string(&checksum_path)
            .map_err(|e| format!("Checksum read error: {}: {}", checksum_path.display(), e))?;
        let stored_checksum: u64 = stored
            .trim()
            .parse()
            .map_err(|e| format!("Checksum parse error: {}", e))?;
        let computed = Self::compute_checksum(&data);
        if stored_checksum != computed {
            return Err(format!(
                "Checksum mismatch: stored={}, computed={}",
                stored_checksum, computed
            ));
        }
        Ok(data)
    }
}

#[cfg(test)]
mod rotation_tests {
    //! `max_snapshots` is a documented limit that removed nothing until V315:
    //! `list_snapshots` filtered on `extension() == "json"` while
    //! `save_compressed` writes `.json.gz`, whose extension is `gz`. The lister
    //! could not see what the writer wrote, so rotation had nothing to rotate
    //! and snapshots grew without bound.
    use super::*;

    #[test]
    fn compressed_snapshots_are_listed_at_all() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cfg = AutoPersistenceConfig::new(dir.path());
        cfg.save_compressed("episodic", b"one").expect("save");

        let found = cfg.list_snapshots("episodic");
        assert_eq!(
            found.len(),
            1,
            "the lister must see what save_compressed writes: {found:?}"
        );
    }

    #[test]
    fn rotation_enforces_the_documented_limit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut cfg = AutoPersistenceConfig::new(dir.path());
        cfg.max_snapshots = 2;

        // Written by hand rather than through save_compressed: its filename
        // carries a whole-second timestamp, so three quick calls would collide
        // on one name and the test would pass for the wrong reason.
        for name in [
            "episodic_1.json.gz",
            "episodic_2.json.gz",
            "episodic_3.json.gz",
        ] {
            std::fs::write(dir.path().join(name), b"x").expect("write");
        }
        assert_eq!(cfg.list_snapshots("episodic").len(), 3);

        cfg.rotate_snapshots("episodic");

        let left = cfg.list_snapshots("episodic");
        assert_eq!(left.len(), 2, "max_snapshots must actually cap: {left:?}");
        assert!(
            left.iter().all(|p| !p.ends_with("episodic_1.json.gz")),
            "the oldest is the one that should go: {left:?}"
        );
    }

    #[test]
    fn snapshots_of_other_stores_are_left_alone() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut cfg = AutoPersistenceConfig::new(dir.path());
        cfg.max_snapshots = 1;

        std::fs::write(dir.path().join("episodic_1.json.gz"), b"x").expect("write");
        std::fs::write(dir.path().join("episodic_2.json.gz"), b"x").expect("write");
        std::fs::write(dir.path().join("procedural_1.json.gz"), b"x").expect("write");

        cfg.rotate_snapshots("episodic");

        assert_eq!(cfg.list_snapshots("episodic").len(), 1);
        assert_eq!(
            cfg.list_snapshots("procedural").len(),
            1,
            "rotating one store must not touch another"
        );
    }
}
