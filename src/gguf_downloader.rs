//! V102: generic GGUF weight auto-downloader.
//!
//! Downloads GGUF model files from Hugging Face (or any HTTPS source)
//! with resume, progress callback, SHA256 verification, and optional
//! bearer token for gated models. Designed to feed any local provider
//! that loads GGUF:
//!
//! - `llama.cpp` / `llama-server` (primary target)
//! - LM Studio (drop file into its models directory)
//! - Kobold.cpp, LocalAI, text-gen-webui (same format)
//! - Ollama via the `write_ollama_modelfile()` helper
//!
//! Feature-gated under `auto-download` so callers who only need the
//! existing provider dispatch keep a minimal dependency surface.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::http_client::{HttpClient, HttpRequest, UreqClient};

/// What a download may take in all: as much as it needs, while it moves.
const NO_LIMIT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

/// Progress callback: `(bytes_downloaded_so_far, total_bytes_if_known)`.
pub type ProgressFn = dyn FnMut(u64, Option<u64>) + Send;

/// Download request.
pub struct DownloadRequest {
    /// Direct HTTPS URL to the GGUF file. Hugging Face pattern:
    /// `https://huggingface.co/<repo>/resolve/main/<file>.gguf`.
    pub url: String,
    /// Where to write the final file (parent dir is created if missing).
    pub dest: PathBuf,
    /// Optional SHA256 hex (64 chars). When set, the download fails if
    /// the computed hash does not match after transfer.
    pub sha256: Option<String>,
    /// Optional bearer token (HF: from `HF_TOKEN` env var or user input)
    /// required for gated repos.
    pub bearer_token: Option<String>,
    /// If true, attempt `Range`-based resume when the destination
    /// already exists and is smaller than the remote file.
    pub resume: bool,
    /// Plazo de **ATASCO**: cuanto se espera sin recibir un byte, no cuanto
    /// dura la descarga. Por defecto 60 s.
    ///
    /// Lo que este campo dice es lo que siempre quiso decir --- "la peticion
    /// inicial y cada trozo" --- pero hasta V440 se aplicaba como
    /// `timeout_global`, que en `ureq` 3 es de punta a punta y **sigue contando
    /// mientras se lee el cuerpo**. O sea: 60 segundos para bajar un GGUF
    /// entero. Un modelo de 5 GB a 100 Mb/s tarda siete minutos, asi que la
    /// descarga moria siempre; con `resume: true` el `.part` sobrevivia y el
    /// reintento avanzaba otro minuto, lo que hace que el fallo se lea como una
    /// red mala en vez de como un plazo mal puesto.
    pub timeout: Duration,
}

impl DownloadRequest {
    pub fn new(url: impl Into<String>, dest: impl Into<PathBuf>) -> Self {
        Self {
            url: url.into(),
            dest: dest.into(),
            sha256: None,
            bearer_token: None,
            resume: true,
            timeout: Duration::from_secs(60),
        }
    }

    pub fn with_sha256(mut self, sha: impl Into<String>) -> Self {
        self.sha256 = Some(sha.into());
        self
    }

    pub fn with_bearer_token(mut self, tok: impl Into<String>) -> Self {
        self.bearer_token = Some(tok.into());
        self
    }

    pub fn with_resume(mut self, resume: bool) -> Self {
        self.resume = resume;
        self
    }

    pub fn with_timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self
    }
}

/// Result of a successful download.
#[derive(Debug, Clone)]
pub struct DownloadedFile {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: Option<String>,
    pub resumed: bool,
}

/// Download a GGUF. Writes to `<dest>.part` and atomically renames to
/// `<dest>` on success.
///
/// Returns `Err(String)` with a human-readable message. On failure the
/// `.part` file is left in place so the next call can resume.
pub fn download(
    req: &DownloadRequest,
    mut progress: Option<Box<ProgressFn>>,
) -> Result<DownloadedFile, String> {
    if let Some(parent) = req.dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {}", parent.display(), e))?;
    }

    // If the final file already exists and hash matches (or no hash
    // given), skip the download entirely.
    if req.dest.exists() {
        let size = std::fs::metadata(&req.dest).map(|m| m.len()).unwrap_or(0);
        if size > 0 {
            if let Some(expected) = &req.sha256 {
                let got = hash_file(&req.dest)?;
                if &got == expected {
                    return Ok(DownloadedFile {
                        path: req.dest.clone(),
                        bytes: size,
                        sha256: Some(got),
                        resumed: false,
                    });
                }
            } else {
                return Ok(DownloadedFile {
                    path: req.dest.clone(),
                    bytes: size,
                    sha256: None,
                    resumed: false,
                });
            }
        }
    }

    let part = part_path(&req.dest);
    let existing_bytes = if req.resume && part.exists() {
        std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    // A GGUF has no known limit in size --- there are models of 70 GB --- so
    // what is watched is the silence: see [`DownloadRequest::timeout`].
    let ask = |from: u64| {
        let mut request = HttpRequest::get(&req.url).long_lived(NO_LIMIT, req.timeout);
        if let Some(tok) = &req.bearer_token {
            request = request.header("Authorization", format!("Bearer {}", tok));
        }
        if from > 0 {
            request = request.header("Range", format!("bytes={}-", from));
        }
        UreqClient
            .send_streaming(&request)
            .map_err(|e| format!("GET {}: {e:#}", req.url))
    };
    let mut resp = ask(existing_bytes)?;
    // There is nothing from there on: what was left is not a piece of this file.
    if existing_bytes > 0 && resp.status == 416 {
        resp = ask(0)?;
    }
    resp.error_for_status()
        .map_err(|e| format!("GET {}: {e}", req.url))?;

    // A server that does not do ranges answers 200 with the whole file, and
    // written after what there was it would be neither one nor the other.
    let start = match resp.status {
        206 => existing_bytes,
        200 => 0,
        status => return Err(format!("unexpected HTTP status {} for {}", status, req.url)),
    };
    if let Some(range) = resp.header("Content-Range").filter(|_| start > 0) {
        if !range.trim().starts_with(&format!("bytes {start}-")) {
            return Err(format!("asked from byte {start} and got '{range}'"));
        }
    }

    // Total = what there was + Content-Length (206 reports remaining length).
    let content_length: Option<u64> = resp.header("Content-Length").and_then(|v| v.parse().ok());
    let total_expected: Option<u64> = content_length.map(|cl| cl + start);

    // Open .part in append-or-create mode (do not truncate — we may be resuming).
    let mut out = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .read(true)
        .open(&part)
        .map_err(|e| format!("open {}: {}", part.display(), e))?;
    out.set_len(start)
        .map_err(|e| format!("truncate {}: {}", part.display(), e))?;
    out.seek(SeekFrom::Start(start))
        .map_err(|e| format!("seek {}: {}", part.display(), e))?;

    let mut buf = [0u8; 64 * 1024];
    let mut written: u64 = start;
    loop {
        let n = resp
            .body
            .read(&mut buf)
            .map_err(|e| format!("read from {}: {}", req.url, e))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("write {}: {}", part.display(), e))?;
        written += n as u64;
        if let Some(cb) = progress.as_mut() {
            cb(written, total_expected);
        }
    }
    out.flush()
        .map_err(|e| format!("flush {}: {}", part.display(), e))?;
    drop(out);
    if let Some(total) = total_expected.filter(|total| *total != written) {
        return Err(format!(
            "{} of {total} bytes arrived from {}",
            written, req.url
        ));
    }

    // Verify hash if requested.
    let computed_hash = if req.sha256.is_some() {
        Some(hash_file(&part)?)
    } else {
        None
    };
    if let (Some(expected), Some(got)) = (&req.sha256, &computed_hash) {
        if expected != got {
            // Kept, the next call would resume from its end for ever.
            let _ = std::fs::remove_file(&part);
            return Err(format!(
                "sha256 mismatch for {}: expected {}, got {}",
                req.url, expected, got
            ));
        }
    }

    // Atomic rename.
    std::fs::rename(&part, &req.dest)
        .map_err(|e| format!("rename {} -> {}: {}", part.display(), req.dest.display(), e))?;

    Ok(DownloadedFile {
        path: req.dest.clone(),
        bytes: written,
        sha256: computed_hash,
        resumed: start > 0,
    })
}

/// Default cache directory for downloaded GGUFs.
///
/// - Windows: `%LOCALAPPDATA%\ai_assistant\models\`
/// - Linux/macOS: `$XDG_CACHE_HOME/ai_assistant/models/` or
///   `~/.cache/ai_assistant/models/`
pub fn default_cache_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Ok(p) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(p).join("ai_assistant").join("models");
        }
    }
    if let Ok(p) = std::env::var("XDG_CACHE_HOME") {
        return PathBuf::from(p).join("ai_assistant").join("models");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("ai_assistant")
            .join("models");
    }
    PathBuf::from("./ai_assistant_models")
}

/// Build the Hugging Face direct-download URL from a repo + file.
///
/// Example: `huggingface_resolve_url("prism-ml/Bonsai-8B-gguf",
/// "Bonsai-8B-Q1_0.gguf", None)` →
/// `https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B-Q1_0.gguf`
pub fn huggingface_resolve_url(repo: &str, filename: &str, revision: Option<&str>) -> String {
    format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        repo.trim_matches('/'),
        revision.unwrap_or("main"),
        filename.trim_start_matches('/')
    )
}

/// Write an Ollama `Modelfile` pointing at a local GGUF, so users can
/// register the downloaded weights with Ollama via
/// `ollama create <name> -f <modelfile>`.
///
/// The `Modelfile` is the minimum viable entry: a single `FROM` line.
/// Callers who need templates, stop sequences, or parameters should
/// extend the returned file.
pub fn write_ollama_modelfile(modelfile_path: &Path, gguf_path: &Path) -> Result<(), String> {
    if let Some(parent) = modelfile_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {}", parent.display(), e))?;
    }
    let contents = format!("FROM {}\n", gguf_path.display());
    std::fs::write(modelfile_path, contents)
        .map_err(|e| format!("write {}: {}", modelfile_path.display(), e))?;
    Ok(())
}

/// Default Ollama models directory.
///
/// - `$OLLAMA_MODELS` if set
/// - Windows: `%USERPROFILE%\.ollama\models`
/// - Linux/macOS: `$HOME/.ollama/models`
pub fn default_ollama_models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("OLLAMA_MODELS") {
        return PathBuf::from(p);
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(up) = std::env::var("USERPROFILE") {
            return PathBuf::from(up).join(".ollama").join("models");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".ollama").join("models");
    }
    PathBuf::from(".ollama/models")
}

/// Zero-copy registration with Ollama via hard-link.
///
/// Instead of letting Ollama copy the GGUF into its blob store
/// (duplicating 8+ GB on disk), this pre-creates the blob entry as a
/// **hard link** to the existing file. When Ollama processes `FROM
/// <path>` it hashes the file, finds the matching blob already in its
/// store, and skips the copy.
///
/// Result: the GGUF bytes exist once on disk; both our cache path and
/// Ollama's blob path reference the same on-disk data.
///
/// # Constraints
///
/// - **Same volume**: hard links require the source and the Ollama
///   blob directory to live on the same filesystem. If they don't,
///   this function returns an error; fall back to
///   [`register_with_ollama`].
/// - **Manifest still written by Ollama**: we never touch the
///   manifest; Ollama writes it through `/api/create` as usual.
/// - **Blob already present**: if a blob with the matching SHA256 is
///   already in Ollama's store, this function leaves it untouched.
///
/// `ollama_models_dir` overrides the auto-detected location (see
/// [`default_ollama_models_dir`]).
pub fn register_with_ollama_hardlink(
    ollama_url: &str,
    model_name: &str,
    gguf_path: &Path,
    ollama_models_dir: Option<&Path>,
) -> Result<(), String> {
    let hash = hash_file(gguf_path)?;
    let ollama_dir = ollama_models_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_ollama_models_dir);
    let blob_dir = ollama_dir.join("blobs");
    std::fs::create_dir_all(&blob_dir)
        .map_err(|e| format!("create_dir_all {}: {}", blob_dir.display(), e))?;
    let blob_path = blob_dir.join(format!("sha256-{}", hash));

    if !blob_path.exists() {
        std::fs::hard_link(gguf_path, &blob_path).map_err(|e| {
            format!(
                "hard_link {} -> {}: {} (hard links require the source and \
                 Ollama's blob dir to be on the same volume; fall back to \
                 register_with_ollama)",
                gguf_path.display(),
                blob_path.display(),
                e
            )
        })?;
    }

    // Ollama still writes the manifest + small config blob via
    // /api/create. When it hashes `gguf_path` it finds our pre-seeded
    // blob and skips the copy.
    register_with_ollama(ollama_url, model_name, gguf_path)
}

/// Register a downloaded GGUF with a running Ollama daemon.
///
/// Hits `POST {ollama_url}/api/create` with a synthetic `Modelfile`
/// body — equivalent to `ollama create <name> -f Modelfile` but
/// without requiring the `ollama` CLI on the caller's machine.
///
/// `ollama_url` defaults to `http://localhost:11434` (Ollama's standard
/// port). Returns `Ok(())` once the daemon has finished streaming
/// progress events. Any error from the daemon (missing file, malformed
/// Modelfile, IO failure) surfaces as `Err(String)`.
pub fn register_with_ollama(
    ollama_url: &str,
    model_name: &str,
    gguf_path: &Path,
) -> Result<(), String> {
    let url = format!("{}/api/create", ollama_url.trim_end_matches('/'));
    let modelfile = format!("FROM {}\n", gguf_path.display());
    let body = serde_json::json!({
        "name": model_name,
        "modelfile": modelfile,
        "stream": false,
    });
    let created = || {
        let request = HttpRequest::post_json(&url, &body)?.timeout(Duration::from_secs(600));
        UreqClient.send(&request)?.error_for_status()
    };
    created().map_err(|e: anyhow::Error| format!("POST {url}: {e:#}"))?;
    Ok(())
}

// --- helpers ---------------------------------------------------------

fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

fn hash_file(p: &Path) -> Result<String, String> {
    // Era una copia en flujo, y la unica de las tres del crate que lo hacia
    // bien. V501 la movio a `crate::sha256`, que es el modulo que dice tener
    // SHA-256 en un solo sitio y no era dueno del caso fichero.
    crate::sha256::sha256_file_hex(p).map_err(|e| format!("hash {}: {}", p.display(), e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::MockHttpServer;

    #[test]
    fn a_download_that_goes_on_ends_up_with_the_file_and_not_with_two() {
        let server = MockHttpServer::start();
        let dir = tempfile::tempdir().unwrap();
        let mut request = DownloadRequest::new(server.url(), dir.path().join("m.gguf"));
        request.sha256 = Some(crate::sha256::sha256_hex(b"whole file"));
        request.resume = true;
        let part = part_path(&request.dest);
        let from_the_middle = |range: &str| vec![("Content-Range".to_string(), range.to_string())];
        let get = |left: &[u8]| {
            let _ = std::fs::remove_file(&request.dest);
            std::fs::write(&part, left).unwrap();
            let got = download(&request, None);
            got.map(|got| (got.resumed, got.bytes, std::fs::read(&got.path).unwrap()))
        };

        server.enqueue_with_headers(206, from_the_middle("bytes 6-9/10"), "file");
        assert_eq!(get(b"whole "), Ok((true, 10, b"whole file".to_vec())));
        let head = server.last_request_head().unwrap().to_ascii_lowercase();
        assert!(head.contains("range: bytes=6-"), "{head}");

        server.enqueue_text(200, "whole file");
        let whole = Ok((false, 10, b"whole file".to_vec()));
        assert_eq!(get(b"whole "), whole, "the server does not do ranges");

        server.enqueue_text(416, "");
        server.enqueue_text(200, "whole file");
        assert_eq!(get(b"something longer than that"), whole);

        server.enqueue_with_headers(206, from_the_middle("bytes 0-9/10"), "whole file");
        let other = get(b"whole ").unwrap_err();
        assert!(other.contains("asked from byte 6"), "{other}");

        server.enqueue_text(200, "another file");
        assert!(get(b"").unwrap_err().contains("sha256 mismatch"));
        assert!(!part.exists());

        server.enqueue_text(403, "you must accept the licence");
        assert!(get(b"").unwrap_err().contains("accept the licence"));
    }

    #[test]
    fn hf_url_default_main_revision() {
        let u = huggingface_resolve_url("prism-ml/Bonsai-8B-gguf", "Bonsai-8B-Q1_0.gguf", None);
        assert_eq!(
            u,
            "https://huggingface.co/prism-ml/Bonsai-8B-gguf/resolve/main/Bonsai-8B-Q1_0.gguf"
        );
    }

    #[test]
    fn hf_url_custom_revision() {
        let u = huggingface_resolve_url("foo/bar", "model.gguf", Some("v1.2"));
        assert_eq!(u, "https://huggingface.co/foo/bar/resolve/v1.2/model.gguf");
    }

    #[test]
    fn hf_url_strips_slashes() {
        let u = huggingface_resolve_url("/foo/bar/", "/model.gguf", None);
        assert_eq!(u, "https://huggingface.co/foo/bar/resolve/main/model.gguf");
    }

    #[test]
    fn part_path_adds_part_suffix() {
        let p = part_path(Path::new("/tmp/x.gguf"));
        assert_eq!(p.to_string_lossy(), "/tmp/x.gguf.part");
    }

    #[test]
    fn default_cache_dir_is_under_ai_assistant() {
        let d = default_cache_dir();
        let s = d.to_string_lossy();
        assert!(s.contains("ai_assistant"), "{}", s);
        assert!(s.ends_with("models") || s.contains("models"), "{}", s);
    }

    #[test]
    fn ollama_modelfile_single_from_line() {
        let dir =
            std::env::temp_dir().join(format!("ai_assistant_v102_mfile_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let gguf = dir.join("Bonsai-8B-Q1_0.gguf");
        std::fs::write(&gguf, b"fake-gguf").unwrap();
        let mf = dir.join("Modelfile");
        write_ollama_modelfile(&mf, &gguf).unwrap();
        let body = std::fs::read_to_string(&mf).unwrap();
        assert!(body.starts_with("FROM "));
        assert!(body.contains("Bonsai-8B-Q1_0.gguf"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn hash_file_matches_known_vector() {
        let dir =
            std::env::temp_dir().join(format!("ai_assistant_v102_hash_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("abc.bin");
        std::fs::write(&p, b"abc").unwrap();
        let h = hash_file(&p).unwrap();
        assert_eq!(
            h,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn default_ollama_models_dir_contains_dot_ollama() {
        let d = default_ollama_models_dir();
        let s = d.to_string_lossy();
        assert!(s.contains(".ollama"), "{}", s);
        assert!(s.ends_with("models") || s.contains("models"), "{}", s);
    }

    /// Simulates the hard-link step without calling Ollama: verifies
    /// that a blob named `sha256-<hex>` is created and that it points
    /// at the same on-disk bytes as the source (both are writable via
    /// either path — the defining property of a hard link).
    #[test]
    fn hardlink_creates_blob_at_expected_path() {
        let dir = std::env::temp_dir().join(format!("ai_assistant_v102_hl_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("source.gguf");
        std::fs::write(&src, b"same-bytes").unwrap();
        let hash = hash_file(&src).unwrap();

        let ollama_dir = dir.join("ollama_models");
        let blob_dir = ollama_dir.join("blobs");
        std::fs::create_dir_all(&blob_dir).unwrap();
        let blob = blob_dir.join(format!("sha256-{}", hash));

        std::fs::hard_link(&src, &blob).unwrap();
        assert!(blob.exists());
        let via_blob = std::fs::read(&blob).unwrap();
        assert_eq!(&via_blob, b"same-bytes");
        // Mutate through blob; source should reflect it (same inode).
        std::fs::write(&blob, b"other-bytes").unwrap();
        let via_src = std::fs::read(&src).unwrap();
        assert_eq!(&via_src, b"other-bytes");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn download_request_builder_sets_fields() {
        let req = DownloadRequest::new("http://x/y.gguf", "/tmp/y.gguf")
            .with_sha256("deadbeef")
            .with_bearer_token("hf_xxx")
            .with_resume(false)
            .with_timeout(Duration::from_secs(10));
        assert_eq!(req.url, "http://x/y.gguf");
        assert_eq!(req.sha256.as_deref(), Some("deadbeef"));
        assert_eq!(req.bearer_token.as_deref(), Some("hf_xxx"));
        assert!(!req.resume);
        assert_eq!(req.timeout, Duration::from_secs(10));
    }
    /// Una descarga LENTA pero viva tiene que llegar entera.
    ///
    /// Es el test que faltaba, y lo pidio la mutacion M25: `DownloadRequest`
    /// documentaba su plazo como "la peticion inicial y cada trozo", y se
    /// aplicaba como `timeout_global`, que es de punta a punta. O sea 60 s para
    /// bajar un GGUF entero --- un modelo de 5 GB a 100 Mb/s tarda siete
    /// minutos. Con `resume: true` el `.part` sobrevivia y el reintento avanzaba
    /// otro minuto, que es lo que disfrazaba el plazo de red mala.
    ///
    /// Aqui son doce bytes con 120 ms entre cada uno: casi segundo y medio de
    /// transferencia con un plazo de 400 ms. Pasa porque el plazo es por
    /// lectura; con `timeout_global` fallaria.
    #[test]
    fn test_a_slow_download_is_not_a_timeout() {
        let server = crate::http_client::StallingServer::dribbling(12, Duration::from_millis(120));
        let dir = std::env::temp_dir().join(format!("gguf_slow_{}", std::process::id()));
        let dest = dir.join("model.gguf");
        let _ = std::fs::remove_dir_all(&dir);

        let req =
            DownloadRequest::new(server.url(), &dest).with_timeout(Duration::from_millis(400));
        let started = std::time::Instant::now();
        let got = download(&req, None).expect("una descarga lenta no es un plazo agotado");
        let elapsed = started.elapsed();

        assert_eq!(got.bytes, 12, "llego el fichero entero");
        assert_eq!(std::fs::read(&dest).expect("escrito").len(), 12);
        // Y de verdad goteo: si hubiera acabado al instante, el test no separa
        // un plazo por lectura de un plazo total.
        assert!(
            elapsed >= Duration::from_millis(800),
            "acabo en {:?}, asi que el servidor no goteo",
            elapsed
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
