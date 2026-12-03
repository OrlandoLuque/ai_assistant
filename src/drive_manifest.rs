//! What a portable drive carries, where each file came from, and whether it is
//! still the file that was recorded.
//!
//! # The question this answers
//!
//! A file sitting in `models/` on a USB stick has no provenance. Nothing says
//! whether whoever assembled the drive copied it there or whether the kit
//! downloaded it later, nor when, nor from where, nor whether the bytes are
//! still the ones that arrived. Four separate operations need that answer and
//! none of them can be written without it:
//!
//! - **listing** what the drive carries cannot say where anything came from;
//! - **removing** cannot tell «take away what you brought» from «take away
//!   what came with the drive», which is the difference between freeing space
//!   and handing back a drive that no longer boots;
//! - **updating** does not know what it is replacing;
//! - **verifying** is impossible outright.
//!
//! So this module owns one file, [`FILE_NAME`], written **on the drive beside
//! the binary**, and the two operations over it: fill it in by discovery, and
//! check it against what is actually on disk.
//!
//! # Why discovery, and what it refuses to invent
//!
//! The first manifest is written for a drive that was assembled before any
//! manifest existed, so there is no record to read. Discovery therefore
//! records everything it finds as [`Origin::CameOnTheDrive`] — not as a guess
//! about where it came from, but as the strongest true statement available:
//! *it was here before anything kept track*. Nothing in this module ever
//! writes [`Origin::Downloaded`] on its own; only a caller that performed the
//! download can say that, and it says it by putting the entry in the manifest
//! it passes back as `previous`.
//!
//! A re-run keeps what it already knew. An entry whose file is unchanged is
//! carried over untouched, so a downloaded file does not get relabelled as
//! having come on the drive the second time the drive is scanned — which is the
//! one way this module could quietly destroy the only record of provenance
//! that exists.
//!
//! # What this module is NOT
//!
//! It is not an integrity check of this program
//! ([`crate::binary_integrity`] does that), and it is not a downloader. It
//! makes no judgement about whether a file *should* be on the drive: a
//! licence-redistribution verdict lives with the catalogue, in
//! [`crate::curated_models`]. This module reports; the caller decides.
//!
//! It also does not trust the manifest it reads. A manifest arrives on
//! removable media, which means it arrives from outside: see
//! [`DriveManifest::load`].
//!
//! # Example
//!
//! ```no_run
//! use ai_assistant::drive_manifest::{Area, DriveManifest, EntryKind};
//! use std::path::Path;
//!
//! let root = Path::new("E:/");
//! let areas = [
//!     Area::new(EntryKind::Model, "models"),
//!     Area::new(EntryKind::Engine, "engine"),
//! ];
//!
//! let previous = DriveManifest::load(root)?;
//! let (manifest, report) = DriveManifest::discover(
//!     root,
//!     &areas,
//!     previous.as_ref(),
//!     &mut |path| println!("hashing {path}"),
//! )?;
//! println!("{} new, {} gone", report.added.len(), report.gone.len());
//! manifest.save(root)?;
//! # Ok::<(), ai_assistant::drive_manifest::ManifestError>(())
//! ```

use crate::sha256::sha256_file_hex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

/// The manifest's file name, as written on the drive beside the binary.
pub const FILE_NAME: &str = "drive_manifest.json";

/// The format version this module writes, and the highest it will read.
pub const FORMAT_VERSION: u32 = 1;

/// What a recorded file is.
///
/// Deliberately **not** `#[non_exhaustive]`. The design has a third class
/// coming (a GPU runtime shipped beside the engine), and when it arrives every
/// consumer that groups entries for display should stop compiling until it
/// decides where the new class goes. A wildcard arm here would swallow it in
/// silence, which for a presentation enum is the worse failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    /// Model weights.
    Model,
    /// The inference engine and the files it needs to run.
    Engine,
}

impl EntryKind {
    /// A lowercase word for a table column.
    pub fn label(self) -> &'static str {
        match self {
            EntryKind::Model => "model",
            EntryKind::Engine => "engine",
        }
    }
}

/// Where a recorded file came from.
///
/// Serialised as a tagged object (`{"from": "..."}`) so a later class of
/// provenance can be added without changing the shape of the entries that are
/// already written on somebody's drive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "from", rename_all = "snake_case")]
pub enum Origin {
    /// It was on the drive before anything kept a record. This is what
    /// discovery writes, and it is a statement about the record rather than
    /// about the file's history.
    CameOnTheDrive,
    /// A caller downloaded it from `url`.
    Downloaded {
        /// Where it was fetched from.
        url: String,
    },
}

impl Origin {
    /// Whether removing this file would leave the drive worse than it arrived.
    ///
    /// This is the predicate `remove --all` needs in order to stop promising
    /// something it cannot do: a file that came on the drive was never
    /// installed by the kit, so «remove everything this kit installed» must
    /// leave it alone.
    pub fn came_with_the_drive(&self) -> bool {
        matches!(self, Origin::CameOnTheDrive)
    }
}

/// One recorded file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// What it is.
    pub kind: EntryKind,
    /// Where it is, relative to the drive root, always `/`-separated.
    pub path: String,
    /// Its size in bytes when it was recorded.
    pub bytes: u64,
    /// Its SHA-256, lowercase hex, when it was recorded.
    pub sha256: String,
    /// Where it came from.
    pub origin: Origin,
    /// When this entry was written, RFC 3339 in UTC.
    pub recorded: String,
}

/// A directory on the drive to scan, and what the files in it are.
///
/// Scanning is recursive, because the engine lives one level down in a
/// per-platform directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Area {
    /// What files found here are.
    pub kind: EntryKind,
    /// The directory, relative to the drive root.
    pub dir: String,
}

impl Area {
    /// An area to scan.
    pub fn new(kind: EntryKind, dir: impl Into<String>) -> Self {
        Self {
            kind,
            dir: dir.into(),
        }
    }
}

/// Everything the drive carries, with provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriveManifest {
    /// The format version. See [`FORMAT_VERSION`].
    pub version: u32,
    /// One entry per recorded file.
    pub entries: Vec<ManifestEntry>,
}

/// What a discovery pass changed.
///
/// Every field is a stored path, so the caller can print them. A manifest that
/// disagrees with the disk shows up here on the first run, which is the whole
/// safety argument for filling it in by discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscoveryReport {
    /// Files with no previous entry, now recorded as having come on the drive.
    pub added: Vec<String>,
    /// Files whose previous entry still describes them exactly.
    pub unchanged: Vec<String>,
    /// Files whose bytes no longer match their entry. The provenance is kept —
    /// a downloaded file that changed on disk was still downloaded — and the
    /// size, digest and timestamp are re-recorded.
    pub rerecorded: Vec<String>,
    /// Entries inside a scanned area whose file is no longer there. They are
    /// dropped from the new manifest.
    pub gone: Vec<String>,
    /// Entries outside every scanned area, carried over untouched. Scanning
    /// one area must not forget what another one recorded.
    pub untouched: Vec<String>,
    /// Directory entries that are neither a regular file nor a directory, so
    /// neither hashed nor descended into.
    pub skipped: Vec<String>,
}

/// What verification found for one entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EntryStatus {
    /// The file is there and its digest is the recorded one.
    Matches,
    /// The file is there and its digest is not the recorded one.
    Changed {
        /// The digest in the manifest.
        expected: String,
        /// The digest on disk.
        found: String,
    },
    /// The file named by the entry is not on the drive.
    Missing,
    /// The file could not be read. The manifest is not wrong and the file is
    /// not absent; the drive would not answer.
    Unreadable(String),
}

impl EntryStatus {
    /// Whether this status needs no attention.
    pub fn is_ok(&self) -> bool {
        matches!(self, EntryStatus::Matches)
    }
}

/// The result of checking a manifest against the drive.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyReport {
    /// One `(stored path, status)` per manifest entry, in manifest order.
    pub checked: Vec<(String, EntryStatus)>,
    /// Files present in a scanned area with no entry in the manifest.
    pub unlisted: Vec<String>,
}

impl VerifyReport {
    /// Whether every entry matched and nothing on the drive was unlisted.
    pub fn is_clean(&self) -> bool {
        self.unlisted.is_empty() && self.checked.iter().all(|(_, s)| s.is_ok())
    }

    /// The entries that did not match, for a caller that only reports problems.
    pub fn problems(&self) -> impl Iterator<Item = &(String, EntryStatus)> {
        self.checked.iter().filter(|(_, s)| !s.is_ok())
    }
}

/// What can go wrong reading, writing or walking a manifest.
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    /// The drive would not answer.
    #[error("drive manifest i/o: {0}")]
    Io(#[from] io::Error),
    /// The file is not the JSON this module writes.
    #[error("drive manifest at {path}: {message}")]
    Malformed {
        /// The file that could not be parsed.
        path: String,
        /// What the parser said.
        message: String,
    },
    /// The manifest was written by a newer format than this module reads.
    #[error("drive manifest is format version {found}, and this build reads up to {supported}")]
    UnsupportedVersion {
        /// The version in the file.
        found: u32,
        /// The highest version this build understands.
        supported: u32,
    },
    /// An entry names something that is not a plain path inside the drive.
    #[error("drive manifest entry {0:?} does not name a file inside the drive")]
    UnsafePath(String),
}

impl DriveManifest {
    /// An empty manifest of the current format version.
    pub fn empty() -> Self {
        Self {
            version: FORMAT_VERSION,
            entries: Vec::new(),
        }
    }

    /// Read the manifest beside `root`, or `Ok(None)` when the drive has none
    /// yet.
    ///
    /// # This input comes from outside
    ///
    /// A manifest arrives on a drive somebody else assembled, so its contents
    /// are data, not instructions, and in particular its paths are not to be
    /// trusted. Every entry's path is checked here, at the boundary, and a
    /// single bad one rejects the whole file rather than being skipped: a
    /// manifest containing `../../etc/passwd` or `C:/Windows/System32` is not a
    /// manifest with one odd row, it is a file that was built to make this
    /// program read or report on something off the drive. Failing closed means
    /// every path in a loaded `DriveManifest` is known to stay inside the root
    /// it was loaded from, and nothing downstream has to re-check.
    pub fn load(root: &Path) -> Result<Option<Self>, ManifestError> {
        let path = root.join(FILE_NAME);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(ManifestError::Io(e)),
        };
        let manifest: DriveManifest =
            serde_json::from_str(&text).map_err(|e| ManifestError::Malformed {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
        if manifest.version > FORMAT_VERSION {
            return Err(ManifestError::UnsupportedVersion {
                found: manifest.version,
                supported: FORMAT_VERSION,
            });
        }
        for entry in &manifest.entries {
            checked_relative(&entry.path)?;
        }
        Ok(Some(manifest))
    }

    /// Write the manifest beside `root`, replacing any previous one.
    ///
    /// The only thing this module ever writes, and it writes it inside `root`.
    pub fn save(&self, root: &Path) -> Result<(), ManifestError> {
        let text = serde_json::to_string_pretty(self).map_err(|e| ManifestError::Malformed {
            path: FILE_NAME.to_string(),
            message: e.to_string(),
        })?;
        fs::write(root.join(FILE_NAME), text + "\n")?;
        Ok(())
    }

    /// The entry for a stored path, if there is one.
    pub fn entry(&self, stored_path: &str) -> Option<&ManifestEntry> {
        self.entries.iter().find(|e| e.path == stored_path)
    }

    /// Fill a manifest in from what is on the drive, keeping what `previous`
    /// already knew.
    ///
    /// `on_file` is called with each stored path just before its contents are
    /// read. Model weights are hundreds of megabytes on a bus that is usually
    /// the slowest part of the machine, so a caller with a user in front of it
    /// needs to be able to say what is happening; a caller that does not can
    /// pass `&mut |_| {}`.
    pub fn discover(
        root: &Path,
        areas: &[Area],
        previous: Option<&DriveManifest>,
        on_file: &mut dyn FnMut(&str),
    ) -> Result<(Self, DiscoveryReport), ManifestError> {
        let mut report = DiscoveryReport::default();
        let mut entries: Vec<ManifestEntry> = Vec::new();
        let mut seen: Vec<String> = Vec::new();

        for area in areas {
            let area_root = checked_relative(&area.dir)?;
            let mut found = Vec::new();
            walk(
                &root.join(&area_root),
                root,
                &mut found,
                &mut report.skipped,
            )?;
            found.sort();
            for stored in found {
                seen.push(stored.clone());
                on_file(&stored);
                let path = root.join(checked_relative(&stored)?);
                let bytes = fs::metadata(&path)?.len();
                let sha256 = sha256_file_hex(&path)?;
                match previous.and_then(|p| p.entry(&stored)) {
                    Some(known) if known.bytes == bytes && known.sha256 == sha256 => {
                        report.unchanged.push(stored);
                        entries.push(known.clone());
                    }
                    Some(known) => {
                        report.rerecorded.push(stored.clone());
                        entries.push(ManifestEntry {
                            kind: area.kind,
                            path: stored,
                            bytes,
                            sha256,
                            origin: known.origin.clone(),
                            recorded: now_rfc3339(),
                        });
                    }
                    None => {
                        report.added.push(stored.clone());
                        entries.push(ManifestEntry {
                            kind: area.kind,
                            path: stored,
                            bytes,
                            sha256,
                            origin: Origin::CameOnTheDrive,
                            recorded: now_rfc3339(),
                        });
                    }
                }
            }
        }

        if let Some(previous) = previous {
            for known in &previous.entries {
                if seen.iter().any(|s| s == &known.path) {
                    continue;
                }
                if areas.iter().any(|a| inside_area(&known.path, &a.dir)) {
                    report.gone.push(known.path.clone());
                } else {
                    report.untouched.push(known.path.clone());
                    entries.push(known.clone());
                }
            }
        }

        Ok((
            Self {
                version: FORMAT_VERSION,
                entries,
            },
            report,
        ))
    }

    /// Check the manifest against the drive.
    ///
    /// `areas` is only used to find files the manifest does not list; the
    /// entries themselves are checked wherever they say they are. `on_file`
    /// works as in [`DriveManifest::discover`].
    pub fn verify(
        &self,
        root: &Path,
        areas: &[Area],
        on_file: &mut dyn FnMut(&str),
    ) -> Result<VerifyReport, ManifestError> {
        let mut report = VerifyReport::default();

        for entry in &self.entries {
            let path = root.join(checked_relative(&entry.path)?);
            if !path.is_file() {
                report
                    .checked
                    .push((entry.path.clone(), EntryStatus::Missing));
                continue;
            }
            on_file(&entry.path);
            let status = match sha256_file_hex(&path) {
                Ok(found) if found == entry.sha256 => EntryStatus::Matches,
                Ok(found) => EntryStatus::Changed {
                    expected: entry.sha256.clone(),
                    found,
                },
                Err(e) => EntryStatus::Unreadable(e.to_string()),
            };
            report.checked.push((entry.path.clone(), status));
        }

        let mut skipped = Vec::new();
        for area in areas {
            let area_root = checked_relative(&area.dir)?;
            let mut found = Vec::new();
            walk(&root.join(&area_root), root, &mut found, &mut skipped)?;
            for stored in found {
                if self.entry(&stored).is_none() {
                    report.unlisted.push(stored);
                }
            }
        }
        report.unlisted.sort();

        Ok(report)
    }
}

/// `true` when `stored` is inside the area directory `dir`.
///
/// Compared component-wise on the stored form, so `models` does not claim
/// `models_backup/x.gguf`.
fn inside_area(stored: &str, dir: &str) -> bool {
    // An empty area directory never reaches here: `checked_relative` refuses
    // it, because the drive root holds the binary and `site.json`, which this
    // manifest does not manage.
    let dir = dir.trim_end_matches('/');
    stored
        .strip_prefix(dir)
        .is_some_and(|rest| rest.starts_with('/'))
}

/// Collect every regular file under `dir`, as paths stored relative to `root`.
///
/// Symbolic links are neither followed nor recorded: `DirEntry::file_type`
/// does not follow links, so a link is neither `is_file` nor `is_dir` and ends
/// up in `skipped`. That is deliberate — following one would take the walk off
/// the drive — and it is the one behaviour here with no test, because creating
/// a link needs privileges this project's test machine does not have.
///
/// A missing directory is not an error. A drive with no `engine/` is exactly
/// the drive this whole feature exists to describe.
fn walk(
    dir: &Path,
    root: &Path,
    out: &mut Vec<String>,
    skipped: &mut Vec<String>,
) -> Result<(), ManifestError> {
    let read = match fs::read_dir(dir) {
        Ok(read) => read,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(ManifestError::Io(e)),
    };
    for entry in read {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            walk(&path, root, out, skipped)?;
        } else if kind.is_file() {
            out.push(store_path(&path, root)?);
        } else {
            skipped.push(store_path(&path, root)?);
        }
    }
    Ok(())
}

/// A path under `root`, in the manifest's stored form.
fn store_path(path: &Path, root: &Path) -> Result<String, ManifestError> {
    let rel = path
        .strip_prefix(root)
        .map_err(|_| ManifestError::UnsafePath(path.display().to_string()))?;
    let mut parts = Vec::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => parts.push(
                part.to_str()
                    .ok_or_else(|| ManifestError::UnsafePath(path.display().to_string()))?
                    .to_string(),
            ),
            _ => return Err(ManifestError::UnsafePath(path.display().to_string())),
        }
    }
    Ok(parts.join("/"))
}

/// Turn a stored path into a relative path, refusing anything that would not
/// stay inside the drive.
///
/// Only `/`-separated plain components are accepted. A backslash is rejected
/// everywhere rather than only where the platform happens to treat it as a
/// separator, because the stored form is `/`-separated by definition, so a
/// backslash in it is malformed on every platform — and a manifest written on
/// one platform is read on the other, which is the point of a portable drive.
/// A colon goes the same way: it introduces a drive letter or an alternate
/// data stream on Windows.
fn checked_relative(stored: &str) -> Result<PathBuf, ManifestError> {
    let bad = |_: ()| ManifestError::UnsafePath(stored.to_string());
    if stored.is_empty() || stored.contains('\\') || stored.contains(':') {
        return Err(bad(()));
    }
    let path = Path::new(stored);
    for component in path.components() {
        match component {
            Component::Normal(_) => {}
            _ => return Err(bad(())),
        }
    }
    Ok(path.to_path_buf())
}

/// The current instant, RFC 3339 in UTC.
fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drive with a model and an engine one directory down, which is the
    /// real shape: the engine lives under a per-platform directory.
    fn drive() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        fs::create_dir_all(root.join("models")).expect("models");
        fs::create_dir_all(root.join("engine/windows-x64")).expect("engine");
        fs::write(root.join("models/small.gguf"), b"weights").expect("model");
        fs::write(root.join("engine/windows-x64/llama-server.exe"), b"server").expect("server");
        dir
    }

    fn areas() -> Vec<Area> {
        vec![
            Area::new(EntryKind::Model, "models"),
            Area::new(EntryKind::Engine, "engine"),
        ]
    }

    fn discover(root: &Path, previous: Option<&DriveManifest>) -> (DriveManifest, DiscoveryReport) {
        DriveManifest::discover(root, &areas(), previous, &mut |_| {}).expect("discover")
    }

    #[test]
    fn discovery_records_what_it_finds_as_having_come_on_the_drive() {
        let dir = drive();
        let (manifest, report) = discover(dir.path(), None);

        assert_eq!(manifest.version, FORMAT_VERSION);
        assert_eq!(
            report.added,
            vec![
                "models/small.gguf".to_string(),
                "engine/windows-x64/llama-server.exe".to_string(),
            ],
            "both areas must be walked, and the engine's platform subdirectory descended into"
        );
        assert!(report.gone.is_empty() && report.unchanged.is_empty());

        let model = manifest.entry("models/small.gguf").expect("model entry");
        assert_eq!(model.kind, EntryKind::Model);
        assert_eq!(model.bytes, 7);
        assert_eq!(model.sha256, crate::sha256::sha256_hex(b"weights"));
        assert_eq!(
            model.origin,
            Origin::CameOnTheDrive,
            "discovery must not invent provenance it cannot know"
        );
        assert!(
            model.origin.came_with_the_drive(),
            "and `remove --all` reads that through this predicate"
        );
        let engine = manifest
            .entry("engine/windows-x64/llama-server.exe")
            .expect("engine entry");
        assert_eq!(engine.kind, EntryKind::Engine);
        assert!(
            !engine.path.contains('\\'),
            "the stored form is /-separated on every platform, and this is a Windows machine"
        );
    }

    #[test]
    fn a_second_pass_does_not_relabel_a_downloaded_file() {
        // The one way this module could destroy the only record of provenance
        // there is: re-run discovery and overwrite `Downloaded` with
        // `CameOnTheDrive`, which reads as success because the manifest still
        // describes the disk perfectly.
        let dir = drive();
        let (mut manifest, _) = discover(dir.path(), None);
        let url = "https://example.invalid/small.gguf";
        let recorded_before = {
            let entry = manifest
                .entries
                .iter_mut()
                .find(|e| e.path == "models/small.gguf")
                .expect("model entry");
            entry.origin = Origin::Downloaded {
                url: url.to_string(),
            };
            entry.recorded.clone()
        };

        let (again, report) = discover(dir.path(), Some(&manifest));
        let model = again.entry("models/small.gguf").expect("model entry");
        assert_eq!(
            model.origin,
            Origin::Downloaded {
                url: url.to_string()
            },
            "an unchanged file keeps the provenance the previous manifest recorded"
        );
        assert_eq!(
            model.recorded, recorded_before,
            "and keeps when it was recorded, because nothing about it changed"
        );
        assert!(!model.origin.came_with_the_drive());
        assert_eq!(report.unchanged.len(), 2);
        assert!(report.added.is_empty());
    }

    #[test]
    fn a_changed_file_keeps_its_provenance_and_is_re_recorded() {
        let dir = drive();
        let (mut manifest, _) = discover(dir.path(), None);
        manifest
            .entries
            .iter_mut()
            .find(|e| e.path == "models/small.gguf")
            .expect("model entry")
            .origin = Origin::Downloaded {
            url: "https://example.invalid/small.gguf".to_string(),
        };
        fs::write(dir.path().join("models/small.gguf"), b"different weights").expect("rewrite");

        let (again, report) = discover(dir.path(), Some(&manifest));
        assert_eq!(report.rerecorded, vec!["models/small.gguf".to_string()]);
        let model = again.entry("models/small.gguf").expect("model entry");
        assert_eq!(model.bytes, 17, "the new size must be the one recorded");
        assert_eq!(
            model.sha256,
            crate::sha256::sha256_hex(b"different weights")
        );
        assert!(
            matches!(model.origin, Origin::Downloaded { .. }),
            "a downloaded file that changed on disk was still downloaded"
        );
    }

    #[test]
    fn an_entry_whose_file_is_gone_is_reported_and_dropped() {
        let dir = drive();
        let (manifest, _) = discover(dir.path(), None);
        fs::remove_file(dir.path().join("engine/windows-x64/llama-server.exe")).expect("remove");

        let (again, report) = discover(dir.path(), Some(&manifest));
        assert_eq!(
            report.gone,
            vec!["engine/windows-x64/llama-server.exe".to_string()]
        );
        assert!(again.entry("engine/windows-x64/llama-server.exe").is_none());
        assert_eq!(again.entries.len(), 1);
    }

    #[test]
    fn scanning_one_area_does_not_forget_the_other() {
        // Dropping an entry just because this pass did not look for it would
        // lose the provenance of everything outside the area being scanned,
        // and the manifest would still agree with the disk it was shown.
        let dir = drive();
        let (manifest, _) = discover(dir.path(), None);

        let only_models = [Area::new(EntryKind::Model, "models")];
        let (again, report) =
            DriveManifest::discover(dir.path(), &only_models, Some(&manifest), &mut |_| {})
                .expect("discover");

        assert_eq!(
            report.untouched,
            vec!["engine/windows-x64/llama-server.exe".to_string()]
        );
        assert!(
            report.gone.is_empty(),
            "it was not looked for, so it is not gone"
        );
        assert_eq!(again.entries.len(), 2);
    }

    #[test]
    fn the_area_prefix_is_matched_by_component() {
        assert!(inside_area("models/a.gguf", "models"));
        assert!(inside_area("engine/win/x.exe", "engine"));
        assert!(
            !inside_area("models_backup/a.gguf", "models"),
            "a textual prefix would claim a sibling directory's files"
        );
        assert!(
            !inside_area("models", "models"),
            "the directory is not a file in it"
        );
    }

    #[test]
    fn verification_tells_changed_from_missing_from_unlisted() {
        let dir = drive();
        let (manifest, _) = discover(dir.path(), None);
        assert!(
            manifest
                .verify(dir.path(), &areas(), &mut |_| {})
                .expect("verify")
                .is_clean(),
            "the manifest was just written from this disk"
        );

        fs::write(dir.path().join("models/small.gguf"), b"tampered").expect("tamper");
        fs::remove_file(dir.path().join("engine/windows-x64/llama-server.exe")).expect("remove");
        fs::write(dir.path().join("models/extra.gguf"), b"unlisted").expect("extra");

        let report = manifest
            .verify(dir.path(), &areas(), &mut |_| {})
            .expect("verify");
        assert!(!report.is_clean());
        assert_eq!(report.unlisted, vec!["models/extra.gguf".to_string()]);
        assert_eq!(report.problems().count(), 2);

        let status = |path: &str| {
            report
                .checked
                .iter()
                .find(|(p, _)| p == path)
                .map(|(_, s)| s.clone())
                .expect("status")
        };
        assert_eq!(
            status("models/small.gguf"),
            EntryStatus::Changed {
                expected: crate::sha256::sha256_hex(b"weights"),
                found: crate::sha256::sha256_hex(b"tampered"),
            },
            "a file that is there with other bytes is changed, not missing"
        );
        assert_eq!(
            status("engine/windows-x64/llama-server.exe"),
            EntryStatus::Missing
        );
    }

    #[test]
    fn a_clean_verification_hashes_every_entry_through_the_hook() {
        // The progress hook is the only reason `discover` and `verify` take a
        // callback at all, and a dead callback is invisible: everything else
        // still passes.
        let dir = drive();
        let (manifest, _) = discover(dir.path(), None);
        let mut seen = Vec::new();
        manifest
            .verify(dir.path(), &areas(), &mut |p| seen.push(p.to_string()))
            .expect("verify");
        assert_eq!(
            seen.len(),
            2,
            "both entries must be announced before being read"
        );

        let mut announced = Vec::new();
        DriveManifest::discover(dir.path(), &areas(), None, &mut |p| {
            announced.push(p.to_string())
        })
        .expect("discover");
        assert_eq!(announced.len(), 2);
    }

    #[test]
    fn the_manifest_survives_a_round_trip_through_the_drive() {
        let dir = drive();
        let (manifest, _) = discover(dir.path(), None);
        manifest.save(dir.path()).expect("save");

        let loaded = DriveManifest::load(dir.path())
            .expect("load")
            .expect("a manifest was just saved");
        assert_eq!(loaded, manifest);
        assert!(
            dir.path().join(FILE_NAME).is_file(),
            "the manifest goes on the drive, beside the binary"
        );
    }

    #[test]
    fn no_manifest_yet_is_not_an_error() {
        let dir = drive();
        assert!(
            DriveManifest::load(dir.path()).expect("load").is_none(),
            "every drive assembled before this existed has no manifest, and that is the normal case"
        );
    }

    #[test]
    fn the_stored_shape_is_the_documented_one() {
        // This file is read by other builds of the kit, off a removable disk,
        // so its field names are a contract rather than an implementation
        // detail.
        let dir = drive();
        let (manifest, _) = discover(dir.path(), None);
        manifest.save(dir.path()).expect("save");
        let text = fs::read_to_string(dir.path().join(FILE_NAME)).expect("read");

        for needle in [
            "\"version\": 1",
            "\"kind\": \"model\"",
            "\"kind\": \"engine\"",
            "\"path\": \"models/small.gguf\"",
            "\"bytes\": 7",
            "\"sha256\"",
            "\"from\": \"came_on_the_drive\"",
            "\"recorded\"",
        ] {
            assert!(
                text.contains(needle),
                "the written manifest does not contain {needle}:\n{text}"
            );
        }
        assert!(
            text.ends_with('\n'),
            "a text file on a shared drive ends with a newline"
        );
    }

    #[test]
    fn a_downloaded_entry_round_trips_with_its_url() {
        let entry = ManifestEntry {
            kind: EntryKind::Model,
            path: "models/x.gguf".to_string(),
            bytes: 1,
            sha256: "ab".to_string(),
            origin: Origin::Downloaded {
                url: "https://example.invalid/x".to_string(),
            },
            recorded: now_rfc3339(),
        };
        let manifest = DriveManifest {
            version: FORMAT_VERSION,
            entries: vec![entry.clone()],
        };
        let text = serde_json::to_string(&manifest).expect("serialise");
        assert!(text.contains("\"from\":\"downloaded\""), "{text}");
        assert!(
            text.contains("\"url\":\"https://example.invalid/x\""),
            "{text}"
        );
        let back: DriveManifest = serde_json::from_str(&text).expect("deserialise");
        assert_eq!(back.entries, vec![entry]);
    }

    #[test]
    fn the_recorded_timestamp_is_an_rfc3339_instant() {
        let stamp = now_rfc3339();
        assert!(
            chrono::DateTime::parse_from_rfc3339(&stamp).is_ok(),
            "{stamp} is not an instant anything else can read"
        );
        assert!(
            stamp.ends_with('Z'),
            "{stamp} must be UTC, not this machine's zone"
        );
    }

    #[test]
    fn a_manifest_naming_a_path_off_the_drive_is_refused_whole() {
        // The input arrives on removable media. A row pointing off the drive
        // is not an odd row to skip; it is the reason this check exists.
        let dir = drive();
        for off_drive in [
            "../../../etc/passwd",
            "/etc/passwd",
            "C:/Windows/System32/drivers/etc/hosts",
            "models\\..\\..\\secret",
            "models/../../secret",
            "./models/small.gguf",
            "",
        ] {
            let json = format!(
                concat!(
                    r#"{{"version":1,"entries":[{{"kind":"model","path":{},"bytes":1,"#,
                    r#""sha256":"ab","origin":{{"from":"came_on_the_drive"}},"#,
                    r#""recorded":"2026-12-03T00:00:00Z"}}]}}"#
                ),
                serde_json::to_string(off_drive).expect("quote")
            );
            fs::write(dir.path().join(FILE_NAME), &json).expect("write");
            let err = DriveManifest::load(dir.path()).expect_err(off_drive);
            assert!(
                matches!(err, ManifestError::UnsafePath(_)),
                "{off_drive} was accepted as a path inside the drive: {err}"
            );
        }
    }

    #[test]
    fn a_plain_path_is_still_accepted() {
        // The polarity of the test above: a check that rejects everything
        // passes it just as well.
        assert_eq!(
            checked_relative("engine/windows-x64/llama-server.exe").expect("plain path"),
            Path::new("engine/windows-x64/llama-server.exe")
        );
    }

    #[test]
    fn a_newer_format_is_refused_rather_than_half_understood() {
        let dir = drive();
        fs::write(
            dir.path().join(FILE_NAME),
            format!(r#"{{"version":{},"entries":[]}}"#, FORMAT_VERSION + 1),
        )
        .expect("write");
        match DriveManifest::load(dir.path()) {
            Err(ManifestError::UnsupportedVersion { found, supported }) => {
                assert_eq!(found, FORMAT_VERSION + 1);
                assert_eq!(supported, FORMAT_VERSION);
            }
            other => panic!("a newer manifest must be refused, got {other:?}"),
        }
    }

    #[test]
    fn a_file_that_is_not_json_says_where_it_is() {
        let dir = drive();
        fs::write(dir.path().join(FILE_NAME), "not json at all").expect("write");
        match DriveManifest::load(dir.path()) {
            Err(ManifestError::Malformed { path, .. }) => {
                assert!(path.contains(FILE_NAME), "{path} does not name the file");
            }
            other => panic!("expected a malformed-file error, got {other:?}"),
        }
    }

    #[test]
    fn a_drive_with_nothing_on_it_discovers_nothing_and_does_not_fail() {
        // A drive missing `engine/` is exactly the drive this feature exists
        // to describe, so a missing directory cannot be an error.
        let dir = tempfile::tempdir().expect("tempdir");
        let (manifest, report) = discover(dir.path(), None);
        assert!(manifest.entries.is_empty());
        assert_eq!(report, DiscoveryReport::default());
    }

    #[test]
    fn the_kind_labels_are_the_words_the_table_prints() {
        assert_eq!(EntryKind::Model.label(), "model");
        assert_eq!(EntryKind::Engine.label(), "engine");
    }
}
