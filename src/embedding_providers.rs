//! Embedding providers for generating text embeddings.
//!
//! Provides a unified `EmbeddingProvider` trait with implementations for:
//! - Local TF-IDF (wraps `LocalEmbedder`)
//! - Ollama (local LLM server)
//! - OpenAI (cloud API)
//! - HuggingFace (Inference API)

use anyhow::{Context, Result};
use std::sync::Arc;
use std::time::Duration;

use crate::embeddings::{numbers, EmbeddingConfig, LocalEmbedder};
use crate::http_client::{HttpClient, HttpRequest, UreqClient};

/// Asks an embedding service for its JSON, with what it says if it refuses.
fn ask(client: &dyn HttpClient, request: HttpRequest, who: &str) -> Result<serde_json::Value> {
    let answer = client.send(&request.timeout(Duration::from_secs(30)));
    let json = answer.and_then(|response| {
        response.error_for_status()?;
        response.json()
    });
    json.with_context(|| format!("{who} embeddings request failed"))
}

/// The vectors of an answer: one for each text that was sent, whole, or an
/// error. One less would leave every text after it with somebody else's.
fn vectors<'a>(
    items: impl Iterator<Item = &'a serde_json::Value>,
    texts: usize,
    who: &str,
) -> Result<Vec<Vec<f32>>> {
    let found: Option<Vec<_>> = items.map(numbers).collect();
    let found =
        found.ok_or_else(|| anyhow::anyhow!("Invalid embedding format in {who} response"))?;
    if found.len() != texts {
        anyhow::bail!(
            "{who} answered {} embeddings for {texts} texts",
            found.len()
        );
    }
    Ok(found)
}

// ============================================================================
// EmbeddingProvider Trait
// ============================================================================

/// Trait for embedding providers — both local and remote API-based.
///
/// # Stability
///
/// New methods may be added to this trait in minor versions with default
/// implementations. Required methods will only change in major versions.
pub trait EmbeddingProvider: Send + Sync {
    /// Provider name
    fn name(&self) -> &str;
    /// Vector dimensions
    fn dimensions(&self) -> usize;
    /// Maximum input tokens per text
    fn max_tokens(&self) -> usize;
    /// Embed multiple texts at once (batch)
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
    /// Embed a single text (default: delegates to batch embed)
    fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        let mut results = self.embed(&[text])?;
        results
            .pop()
            .ok_or_else(|| anyhow::anyhow!("Empty embedding result"))
    }
}

// ============================================================================
// LocalTfIdfEmbedding
// ============================================================================

/// Local TF-IDF embedding provider wrapping `LocalEmbedder`.
pub struct LocalTfIdfEmbedding {
    embedder: LocalEmbedder,
    config: EmbeddingConfig,
}

impl LocalTfIdfEmbedding {
    /// Create with default `EmbeddingConfig`.
    pub fn new() -> Self {
        let config = EmbeddingConfig::default();
        Self {
            embedder: LocalEmbedder::new(config.clone()),
            config,
        }
    }

    /// Create with a custom `EmbeddingConfig`.
    pub fn with_config(config: EmbeddingConfig) -> Self {
        Self {
            embedder: LocalEmbedder::new(config.clone()),
            config,
        }
    }

    /// Train the embedder on a corpus of documents.
    pub fn train(&mut self, documents: &[&str]) {
        self.embedder.train(documents);
    }
}

impl EmbeddingProvider for LocalTfIdfEmbedding {
    fn name(&self) -> &str {
        "local-tfidf"
    }

    fn dimensions(&self) -> usize {
        self.config.dimensions
    }

    fn max_tokens(&self) -> usize {
        8192
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(self.embedder.embed_batch(texts))
    }
}

// ============================================================================
// OllamaEmbeddings
// ============================================================================

/// Embedding provider using the Ollama `/api/embed` endpoint.
///
/// `dimensions` is what the model is known to give, or 768 for one that is not
/// known, until its first answer: from then on, what it gave.
pub struct OllamaEmbeddings {
    base_url: String,
    model: String,
    dimensions: std::sync::atomic::AtomicUsize,
    client: Arc<dyn HttpClient>,
}

impl OllamaEmbeddings {
    /// Create a new Ollama embedding provider.
    pub fn new(base_url: &str, model: &str) -> Self {
        // Infer dimensions based on known models, default to 768
        let dimensions = match model.split(':').next().unwrap_or(model) {
            "nomic-embed-text" => 768,
            "mxbai-embed-large" => 1024,
            "all-minilm" => 384,
            _ => 768,
        };
        Self {
            base_url: base_url.to_string(),
            model: model.to_string(),
            dimensions: dimensions.into(),
            client: Arc::new(UreqClient),
        }
    }

    /// Create with default settings (localhost:11434, nomic-embed-text, 768 dims).
    pub fn default() -> Self {
        Self {
            base_url: "http://localhost:11434".to_string(),
            model: "nomic-embed-text".to_string(),
            dimensions: 768.into(),
            client: Arc::new(UreqClient),
        }
    }

    /// Get the base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The same provider over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.client = client;
        self
    }

    /// Get the model name.
    pub fn model(&self) -> &str {
        &self.model
    }
}

impl EmbeddingProvider for OllamaEmbeddings {
    fn name(&self) -> &str {
        "ollama"
    }

    fn dimensions(&self) -> usize {
        self.dimensions.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn max_tokens(&self) -> usize {
        8192
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/api/embed", self.base_url);

        let input: Vec<&str> = texts.to_vec();
        let body = serde_json::json!({
            "model": self.model,
            "input": input,
        });

        let request = HttpRequest::post_json(&url, &body)?;
        let json = ask(self.client.as_ref(), request, "Ollama")?;
        let embeddings = json
            .get("embeddings")
            .and_then(|e| e.as_array())
            .ok_or_else(|| anyhow::anyhow!("Ollama response missing 'embeddings' field"))?;
        let found = vectors(embeddings.iter(), texts.len(), "Ollama")?;
        if let Some(first) = found.first() {
            let given = std::sync::atomic::Ordering::Relaxed;
            self.dimensions.store(first.len(), given);
        }
        Ok(found)
    }
}

// ============================================================================
// OpenAIEmbeddings
// ============================================================================

/// Embedding provider using OpenAI's `/v1/embeddings` endpoint.
///
/// Also compatible with Azure OpenAI and other OpenAI-compatible APIs
/// via `with_base_url`.
pub struct OpenAIEmbeddings {
    api_key: String,
    base_url: String,
    model: String,
    dimensions: usize,
    client: Arc<dyn HttpClient>,
}

/// Without the key.
impl std::fmt::Debug for OpenAIEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAIEmbeddings")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("dimensions", &self.dimensions)
            .finish_non_exhaustive()
    }
}

impl OpenAIEmbeddings {
    /// Create a new OpenAI embedding provider with defaults.
    ///
    /// Defaults: base_url="https://api.openai.com", model="text-embedding-3-small", dims=1536.
    pub fn new(api_key: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            base_url: "https://api.openai.com".to_string(),
            model: "text-embedding-3-small".to_string(),
            dimensions: 1536,
            client: Arc::new(UreqClient),
        }
    }

    /// Create from the `OPENAI_API_KEY` environment variable.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .context("OPENAI_API_KEY environment variable not set")?;
        Ok(Self::new(&api_key))
    }

    /// Change the model and dimensions.
    pub fn with_model(mut self, model: &str, dimensions: usize) -> Self {
        self.model = model.to_string();
        self.dimensions = dimensions;
        self
    }

    /// Change the base URL (for Azure OpenAI or compatible APIs).
    pub fn with_base_url(mut self, base_url: &str) -> Self {
        self.base_url = base_url.to_string();
        self
    }

    /// The same provider over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.client = client;
        self
    }

    /// Get the model name.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Get the base URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}

impl EmbeddingProvider for OpenAIEmbeddings {
    fn name(&self) -> &str {
        "openai"
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn max_tokens(&self) -> usize {
        8191
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/v1/embeddings", self.base_url);

        let input: Vec<&str> = texts.to_vec();
        let body = serde_json::json!({
            "model": self.model,
            "input": input,
        });

        let request = HttpRequest::post_json(&url, &body)?
            .header("Authorization", format!("Bearer {}", self.api_key));
        let json = ask(self.client.as_ref(), request, "OpenAI")?;
        let data = json
            .get("data")
            .and_then(|d| d.as_array())
            .ok_or_else(|| anyhow::anyhow!("OpenAI response missing 'data' field"))?;
        // In the order they were asked, each with an "embedding" field.
        vectors(
            data.iter().map(|item| &item["embedding"]),
            texts.len(),
            "OpenAI",
        )
    }
}

// ============================================================================
// HuggingFaceEmbeddings
// ============================================================================

/// Embedding provider using the HuggingFace Inference API.
pub struct HuggingFaceEmbeddings {
    api_key: String,
    model: String,
    dimensions: usize,
    client: Arc<dyn HttpClient>,
}

impl HuggingFaceEmbeddings {
    /// Create a new HuggingFace embedding provider.
    pub fn new(api_key: &str, model: &str, dimensions: usize) -> Self {
        Self {
            api_key: api_key.to_string(),
            model: model.to_string(),
            dimensions,
            client: Arc::new(UreqClient),
        }
    }

    /// Create from environment variable (`HF_API_KEY` or `HUGGING_FACE_HUB_TOKEN`).
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("HF_API_KEY")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .context("Neither HF_API_KEY nor HUGGING_FACE_HUB_TOKEN environment variable is set")?;
        Ok(Self::default_model(&api_key))
    }

    /// Create with the default model (sentence-transformers/all-MiniLM-L6-v2, 384 dims).
    pub fn default_model(api_key: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            dimensions: 384,
            client: Arc::new(UreqClient),
        }
    }

    /// The same provider over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.client = client;
        self
    }

    /// Get the model name.
    pub fn model(&self) -> &str {
        &self.model
    }
}

impl EmbeddingProvider for HuggingFaceEmbeddings {
    fn name(&self) -> &str {
        "huggingface"
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn max_tokens(&self) -> usize {
        512
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!(
            "https://api-inference.huggingface.co/pipeline/feature-extraction/{}",
            self.model
        );

        let inputs: Vec<&str> = texts.to_vec();
        let body = serde_json::json!({
            "inputs": inputs,
        });

        let request = HttpRequest::post_json(&url, &body)?
            .header("Authorization", format!("Bearer {}", self.api_key));
        let json = ask(self.client.as_ref(), request, "HuggingFace")?;
        // [[f32...], ...]. A model without pooling answers a vector per token,
        // which is not an embedding of the text.
        let outer = json
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("HuggingFace response is not an array"))?;
        vectors(outer.iter(), texts.len(), "HuggingFace")
    }
}

// ============================================================================
// Factory Function
// ============================================================================

/// Create an embedding provider by name.
///
/// Supported names:
/// - `"local"` or `"tfidf"` — Local TF-IDF embeddings
/// - `"ollama"` — Ollama (default: localhost:11434, nomic-embed-text)
/// - `"openai"` — OpenAI (requires `OPENAI_API_KEY` env var)
/// - `"huggingface"` or `"hf"` — HuggingFace (requires `HF_API_KEY` or `HUGGING_FACE_HUB_TOKEN`)
pub fn create_embedding_provider(name: &str) -> Result<Box<dyn EmbeddingProvider>> {
    match name {
        "local" | "tfidf" => Ok(Box::new(LocalTfIdfEmbedding::new())),
        "ollama" => Ok(Box::new(OllamaEmbeddings::default())),
        "openai" => OpenAIEmbeddings::from_env().map(|e| Box::new(e) as Box<dyn EmbeddingProvider>),
        "huggingface" | "hf" => {
            HuggingFaceEmbeddings::from_env().map(|e| Box::new(e) as Box<dyn EmbeddingProvider>)
        }
        _ => anyhow::bail!("Unknown embedding provider: {}", name),
    }
}

// ============================================================================
// VisionEmbeddingProvider — embed images into vectors
// ============================================================================

/// Trait for vision embedding providers — produce vectors from raw image
/// bytes (encoded PNG/JPEG/WebP). Vectors are commonly used for:
/// - Cross-modal retrieval (image-by-image, image-by-text via CLIP-like).
/// - Near-duplicate detection in caches.
/// - RAG indices that mix text and image artifacts.
///
/// All inputs are validated by `vision::ImagePreprocessor::validate_bytes`
/// before any embedding work to gate decompression bombs / unsupported
/// formats.
#[cfg(feature = "vision")]
pub trait VisionEmbeddingProvider: Send + Sync {
    /// Provider name (stable identifier).
    fn name(&self) -> &str;
    /// Vector dimensionality.
    fn dimensions(&self) -> usize;
    /// Embed multiple images at once (batch).
    fn embed_images(&self, images: &[&[u8]]) -> Result<Vec<Vec<f32>>>;
    /// Embed a single image.
    fn embed_image(&self, image: &[u8]) -> Result<Vec<f32>> {
        let mut v = self.embed_images(&[image])?;
        v.pop()
            .ok_or_else(|| anyhow::anyhow!("Empty image embedding result"))
    }
}

/// Local hash-based image embedder. Produces a deterministic
/// fixed-dimension vector from SHA-256 of the validated image bytes.
/// Useful as a baseline / dedup oracle when no neural backend is wired.
#[cfg(feature = "vision")]
pub struct LocalHashImageEmbedding {
    dim: usize,
}

#[cfg(feature = "vision")]
impl LocalHashImageEmbedding {
    pub fn new() -> Self {
        Self { dim: 256 }
    }
    pub fn with_dim(dim: usize) -> Self {
        Self { dim: dim.max(32) }
    }
}

#[cfg(feature = "vision")]
impl Default for LocalHashImageEmbedding {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "vision")]
impl VisionEmbeddingProvider for LocalHashImageEmbedding {
    fn name(&self) -> &str {
        "local-hash"
    }
    fn dimensions(&self) -> usize {
        self.dim
    }
    fn embed_images(&self, images: &[&[u8]]) -> Result<Vec<Vec<f32>>> {
        let pre = crate::vision::ImagePreprocessor::default();
        let mut out = Vec::with_capacity(images.len());
        for img in images {
            pre.validate_bytes(img)
                .map_err(|e| anyhow::anyhow!("image validation: {e}"))?;
            let mut hasher = sha2_simple_hash(img);
            let mut vec = vec![0f32; self.dim];
            for i in 0..self.dim {
                let byte = hasher[i % hasher.len()];
                vec[i] = (byte as f32) / 255.0 - 0.5;
                hasher[i % hasher.len()] = byte.wrapping_add(31);
            }
            // L2-normalize.
            let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for v in &mut vec {
                    *v /= norm;
                }
            }
            out.push(vec);
        }
        Ok(out)
    }
}

#[cfg(feature = "vision")]
fn sha2_simple_hash(bytes: &[u8]) -> [u8; 32] {
    // FNV-1a 64-bit folded into 32 bytes — avoids pulling sha2 unless the
    // `security` feature is on. Deterministic and good enough for the
    // local-baseline embedder.
    let mut out = [0u8; 32];
    let mut h: u64 = 0xcbf29ce484222325;
    for (i, b) in bytes.iter().enumerate() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
        out[i % 32] ^= ((h >> ((i % 8) * 8)) & 0xff) as u8;
    }
    out
}

/// Construct a vision embedding provider by name.
///
/// Currently supported: `"local-hash"` (dedup baseline). Cloud providers
/// (OpenAI CLIP, HuggingFace) are exposed via dedicated constructors and
/// will land in this factory in a follow-up batch.
#[cfg(feature = "vision")]
pub fn create_vision_embedding_provider(name: &str) -> Result<Box<dyn VisionEmbeddingProvider>> {
    match name {
        "local-hash" | "local" => Ok(Box::new(LocalHashImageEmbedding::new())),
        _ => anyhow::bail!("Unknown vision embedding provider: {}", name),
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::CannedHttpClient;

    fn each_answers(status: u16, body: &str) -> [Result<Vec<Vec<f32>>>; 3] {
        let served: Arc<dyn HttpClient> = Arc::new(CannedHttpClient::new(status, body));
        let ollama = OllamaEmbeddings::default().with_http_client(served.clone());
        let openai = OpenAIEmbeddings::new("k").with_http_client(served.clone());
        let hf = HuggingFaceEmbeddings::default_model("k").with_http_client(served);
        let texts = ["a", "b"];
        [ollama.embed(&texts), openai.embed(&texts), hf.embed(&texts)]
    }

    #[test]
    fn the_dimensions_are_those_of_the_answer() {
        let served = Arc::new(CannedHttpClient::new(200, r#"{"embeddings":[[1,2,3]]}"#));
        let unknown = OllamaEmbeddings::new("http://o.test", "mine").with_http_client(served);
        assert_eq!(unknown.dimensions(), 768);
        unknown.embed(&["a"]).unwrap();
        assert_eq!(unknown.dimensions(), 3);
        let tagged = OllamaEmbeddings::new("http://o.test", "mxbai-embed-large:latest");
        assert_eq!(tagged.dimensions(), 1024);
    }

    #[test]
    fn a_vector_for_each_text_or_an_error() {
        let whole =
            r#"{"embeddings":[[1,2],[3,4]],"data":[{"embedding":[1,2]},{"embedding":[3,4]}]}"#;
        let [ollama, openai, _] = each_answers(200, whole);
        let expected = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert_eq!(
            (ollama.unwrap(), openai.unwrap()),
            (expected.clone(), expected.clone())
        );
        let [_, _, hf] = each_answers(200, "[[1,2],[3,4]]");
        assert_eq!(hf.unwrap(), expected);

        let one = r#"{"embeddings":[[1,2]],"data":[{"embedding":[1,2]}]}"#;
        let [ollama, openai, _] = each_answers(200, one);
        assert!(ollama.is_err() && openai.is_err());
        let hole = r#"{"embeddings":[[1,2],[3,null]],"data":[{"embedding":[1,2]},{}]}"#;
        let [ollama, openai, _] = each_answers(200, hole);
        assert!(ollama.is_err() && openai.is_err());
        let empty = r#"{"embeddings":[[1,2],[]],"data":[{"embedding":[1,2]},{"embedding":[]}]}"#;
        let [ollama, openai, _] = each_answers(200, empty);
        assert!(ollama.is_err() && openai.is_err());
        let [_, _, per_token] = each_answers(200, "[[[1,2]],[[3,4]]]");
        assert!(per_token.is_err());
    }

    #[test]
    fn a_refusal_says_why() {
        for refused in each_answers(400, "input is too long") {
            let error = format!("{:#}", refused.unwrap_err());
            assert!(error.contains("input is too long"), "{error}");
        }
    }

    #[test]
    fn the_key_is_not_printed() {
        let shown = format!("{:?}", OpenAIEmbeddings::new("sk-secret"));
        assert!(!shown.contains("sk-secret"), "{shown}");
    }

    #[test]
    fn test_local_tfidf_creation() {
        let provider = LocalTfIdfEmbedding::new();
        assert_eq!(provider.name(), "local-tfidf");
        assert_eq!(provider.dimensions(), 256);
        assert_eq!(provider.max_tokens(), 8192);
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_local_hash_image_embedding_deterministic() {
        // Smallest valid PNG (1x1 transparent).
        let png: &[u8] = &[
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9c, 0x62, 0x00, 0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00,
            0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        let p = LocalHashImageEmbedding::new();
        let a = p.embed_image(png).expect("embed");
        let b = p.embed_image(png).expect("embed");
        assert_eq!(a.len(), 256);
        assert_eq!(a, b, "hash embedding must be deterministic");
    }

    #[test]
    fn test_local_tfidf_embed() {
        let mut provider = LocalTfIdfEmbedding::new();
        let docs = vec![
            "The quick brown fox jumps over the lazy dog",
            "A fast brown fox leaps above a sleepy canine",
            "Hello world this is a test document",
        ];
        provider.train(&docs);

        let result = provider.embed(&["The quick brown fox"]).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].len(), 256);
    }

    #[test]
    fn test_local_tfidf_embed_batch() {
        let mut provider = LocalTfIdfEmbedding::new();
        let docs = vec![
            "Machine learning algorithms are powerful",
            "Deep neural networks transform data",
            "Natural language processing understands text",
        ];
        provider.train(&docs);

        let texts: Vec<&str> = vec![
            "machine learning models",
            "neural network architecture",
            "text processing pipeline",
        ];
        let result = provider.embed(&texts).unwrap();
        assert_eq!(result.len(), 3);
        for emb in &result {
            assert_eq!(emb.len(), 256);
        }
    }

    #[test]
    fn test_local_tfidf_embed_single() {
        let mut provider = LocalTfIdfEmbedding::new();
        let docs = vec![
            "Rust is a systems programming language",
            "Python is great for scripting",
        ];
        provider.train(&docs);

        let result = provider.embed_single("Rust programming").unwrap();
        assert_eq!(result.len(), 256);
    }

    #[test]
    fn test_local_tfidf_with_config() {
        let config = EmbeddingConfig {
            dimensions: 512,
            min_word_freq: 1,
            max_vocab_size: 5000,
            use_subwords: false,
            ngram_range: (1, 1),
        };
        let provider = LocalTfIdfEmbedding::with_config(config);
        assert_eq!(provider.dimensions(), 512);
        assert_eq!(provider.name(), "local-tfidf");
    }

    #[test]
    fn test_ollama_creation() {
        let provider = OllamaEmbeddings::new("http://myhost:1234", "mxbai-embed-large");
        assert_eq!(provider.name(), "ollama");
        assert_eq!(provider.dimensions(), 1024);
        assert_eq!(provider.base_url(), "http://myhost:1234");
        assert_eq!(provider.model(), "mxbai-embed-large");
    }

    #[test]
    fn test_ollama_default() {
        let provider = OllamaEmbeddings::default();
        assert_eq!(provider.base_url(), "http://localhost:11434");
        assert_eq!(provider.model(), "nomic-embed-text");
        assert_eq!(provider.dimensions(), 768);
        assert_eq!(provider.max_tokens(), 8192);
    }

    #[test]
    fn test_openai_creation() {
        let provider = OpenAIEmbeddings::new("test-key-123");
        assert_eq!(provider.name(), "openai");
        assert_eq!(provider.model(), "text-embedding-3-small");
        assert_eq!(provider.dimensions(), 1536);
        assert_eq!(provider.base_url(), "https://api.openai.com");
        assert_eq!(provider.max_tokens(), 8191);
    }

    #[test]
    fn test_openai_with_model() {
        let provider = OpenAIEmbeddings::new("test-key").with_model("text-embedding-3-large", 3072);
        assert_eq!(provider.model(), "text-embedding-3-large");
        assert_eq!(provider.dimensions(), 3072);
    }

    #[test]
    fn test_openai_with_base_url() {
        let provider = OpenAIEmbeddings::new("test-key")
            .with_base_url("https://my-azure-endpoint.openai.azure.com");
        assert_eq!(
            provider.base_url(),
            "https://my-azure-endpoint.openai.azure.com"
        );
    }

    #[test]
    fn test_openai_from_env_missing() {
        // Temporarily clear the env var if it happens to be set
        let original = std::env::var("OPENAI_API_KEY").ok();
        std::env::remove_var("OPENAI_API_KEY");

        let result = OpenAIEmbeddings::from_env();
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("OPENAI_API_KEY"));

        // Restore if it was set
        if let Some(key) = original {
            std::env::set_var("OPENAI_API_KEY", key);
        }
    }

    #[test]
    fn test_huggingface_creation() {
        let provider = HuggingFaceEmbeddings::new("hf-key-123", "custom/model", 768);
        assert_eq!(provider.name(), "huggingface");
        assert_eq!(provider.model(), "custom/model");
        assert_eq!(provider.dimensions(), 768);
        assert_eq!(provider.max_tokens(), 512);
    }

    #[test]
    fn test_huggingface_default_model() {
        let provider = HuggingFaceEmbeddings::default_model("hf-key");
        assert_eq!(provider.model(), "sentence-transformers/all-MiniLM-L6-v2");
        assert_eq!(provider.dimensions(), 384);
        assert_eq!(provider.name(), "huggingface");
    }

    #[test]
    fn test_create_embedding_provider_local() {
        let provider = create_embedding_provider("local").unwrap();
        assert_eq!(provider.name(), "local-tfidf");
        assert_eq!(provider.dimensions(), 256);

        let provider2 = create_embedding_provider("tfidf").unwrap();
        assert_eq!(provider2.name(), "local-tfidf");
    }

    #[test]
    fn test_create_embedding_provider_unknown() {
        let result = create_embedding_provider("nonexistent");
        assert!(result.is_err());
        let err_msg = result.err().unwrap().to_string();
        assert!(
            err_msg.contains("Unknown embedding provider"),
            "Expected 'Unknown embedding provider' in error, got: {}",
            err_msg
        );
    }
}
