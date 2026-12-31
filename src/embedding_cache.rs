//! Embedding Cache - Caching for embedding vectors
//!
//! This module provides caching functionality for embedding vectors
//! to avoid redundant computation of embeddings.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant, SystemTime};

/// Cache configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EmbeddingCacheConfig {
    /// Maximum number of entries
    pub max_entries: usize,
    /// Maximum total memory in bytes for cached embeddings (0 = unlimited).
    pub max_memory_bytes: usize,
    /// Time-to-live for entries
    pub ttl: Duration,
    /// Enable LRU eviction
    pub enable_lru: bool,
    /// Read the entries of `cache_path` when the cache is made, and write them there
    /// when it goes away or [`EmbeddingCache::save`] is called
    pub persist: bool,
    /// Cache file path (if persist is true)
    pub cache_path: Option<String>,
}

with_setters!(EmbeddingCacheConfig {
    with_max_entries -> max_entries: usize,
    with_max_memory_bytes -> max_memory_bytes: usize,
    with_ttl -> ttl: Duration,
    with_enable_lru -> enable_lru: bool,
    with_persist -> persist: bool,
    with_cache_path -> cache_path: Option<String>,
});

impl Default for EmbeddingCacheConfig {
    fn default() -> Self {
        Self {
            max_entries: 10000,
            max_memory_bytes: 500 * 1024 * 1024, // 500 MB
            ttl: Duration::from_secs(3600 * 24), // 24 hours
            enable_lru: true,
            persist: false,
            cache_path: None,
        }
    }
}

/// The file of a cache.
#[derive(serde::Serialize, serde::Deserialize)]
struct CacheFile {
    /// The key of a known text. If it is another one, the keys were made in another
    /// way and none of them would be found.
    probe: u64,
    entries: Vec<(u64, CacheEntry)>,
}

/// A cached embedding entry
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CacheEntry {
    /// The embedding vector
    embedding: Vec<f32>,
    /// When this entry was created
    created_at: SystemTime,
    /// Last access time (for LRU)
    #[serde(skip, default = "Instant::now")]
    last_accessed: Instant,
    /// Access count
    access_count: usize,
    /// Model used to generate this embedding
    model: String,
}

impl CacheEntry {
    fn new(embedding: Vec<f32>, model: String) -> Self {
        Self {
            embedding,
            created_at: SystemTime::now(),
            last_accessed: Instant::now(),
            access_count: 1,
            model,
        }
    }

    fn touch(&mut self) {
        self.last_accessed = Instant::now();
        self.access_count += 1;
    }

    fn is_expired(&self, ttl: Duration) -> bool {
        self.created_at.elapsed().unwrap_or_default() > ttl
    }
}

/// Statistics for the embedding cache
#[derive(Debug, Clone, Default)]
pub struct EmbeddingCacheStats {
    /// Number of cache hits
    pub hits: usize,
    /// Number of cache misses
    pub misses: usize,
    /// Number of entries
    pub entries: usize,
    /// Number of evictions
    pub evictions: usize,
    /// Total memory used (estimated bytes)
    pub memory_bytes: usize,
}

impl EmbeddingCacheStats {
    /// Calculate hit rate
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// In-memory embedding cache
pub struct EmbeddingCache {
    /// Configuration
    config: EmbeddingCacheConfig,
    /// Cache entries (key is hash of text + model)
    entries: HashMap<u64, CacheEntry>,
    /// Statistics
    stats: EmbeddingCacheStats,
}

impl EmbeddingCache {
    /// Create a new embedding cache.
    ///
    /// With `persist` it starts with what its file has. If the file cannot be read
    /// it starts empty, and a line of the log says why.
    pub fn new(config: EmbeddingCacheConfig) -> Self {
        let mut cache = Self {
            config,
            entries: HashMap::new(),
            stats: EmbeddingCacheStats::default(),
        };
        if cache.config.persist {
            if let Err(e) = cache.load() {
                log::warn!("the embedding cache starts empty: {e}");
            }
        }
        cache
    }

    fn file(&self) -> std::io::Result<&std::path::Path> {
        let path = self.config.cache_path.as_deref().map(std::path::Path::new);
        path.ok_or_else(|| std::io::Error::other("it persists and has no cache_path"))
    }

    fn probe() -> u64 {
        Self::compute_key("a known text", "a known model")
    }

    fn load(&mut self) -> std::io::Result<()> {
        let bytes = match std::fs::read(self.file()?) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let file: CacheFile = serde_json::from_slice(&bytes)?;
        if file.probe != Self::probe() {
            return Err(std::io::Error::other("its file has keys of another kind"));
        }
        self.entries = file.entries.into_iter().collect();
        self.entries
            .retain(|_, entry| !entry.is_expired(self.config.ttl));
        self.count();
        self.make_room();
        Ok(())
    }

    /// Write the entries in the file of the cache. It is an error if the cache does
    /// not persist.
    pub fn save(&self) -> std::io::Result<()> {
        if !self.config.persist {
            return Err(std::io::Error::other("this cache does not persist"));
        }
        let path = self.file()?;
        let entries = self
            .entries
            .iter()
            .map(|(key, entry)| (*key, entry.clone()));
        let file = CacheFile {
            probe: Self::probe(),
            entries: entries.collect(),
        };
        // In another file first: what is there is whole until the new one is
        let tag = crate::unique_name::tag_at(crate::unique_name::now_nanos());
        let mut new = path.as_os_str().to_owned();
        new.push(format!(".{tag}.tmp"));
        std::fs::write(&new, serde_json::to_vec(&file)?)?;
        std::fs::rename(&new, path).inspect_err(|_| {
            let _ = std::fs::remove_file(&new);
        })
    }

    /// Count again the entries and their memory.
    fn count(&mut self) {
        let sizes = self
            .entries
            .values()
            .map(|e| std::mem::size_of_val(&e.embedding[..]));
        self.stats.memory_bytes = sizes.sum();
        self.stats.entries = self.entries.len();
    }

    /// Evict what does not fit.
    fn make_room(&mut self) {
        let limit = self.config.max_memory_bytes;
        while self.entries.len() > self.config.max_entries
            || (limit > 0 && self.stats.memory_bytes > limit)
        {
            if !self.evict_one() {
                break;
            }
        }
        self.stats.entries = self.entries.len();
    }

    /// Keep an entry, instead of the one that had its key.
    fn keep(&mut self, key: u64, entry: CacheEntry) {
        let size = |entry: &CacheEntry| std::mem::size_of_val(&entry.embedding[..]);
        self.stats.memory_bytes += size(&entry);
        if let Some(old) = self.entries.insert(key, entry) {
            self.stats.memory_bytes = self.stats.memory_bytes.saturating_sub(size(&old));
        }
        self.make_room();
    }

    /// Create with default config
    pub fn with_defaults() -> Self {
        Self::new(EmbeddingCacheConfig::default())
    }

    /// Compute cache key for text + model
    fn compute_key(text: &str, model: &str) -> u64 {
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        model.hash(&mut hasher);
        hasher.finish()
    }

    /// Compute cache key for an image embedding (sha256 + media_type + model).
    ///
    /// Used by callers that embed images instead of text. The key folds in the
    /// content-addressed image hash so duplicate images share cache entries
    /// regardless of how they were sourced (file/URL/bytes).
    #[cfg(feature = "vision")]
    pub fn embed_key_image(image: &crate::vision::ImageInput, model: &str) -> u64 {
        let sha = crate::vision::image_sha256(image);
        let mut hasher = DefaultHasher::new();
        "image:".hash(&mut hasher);
        sha.hash(&mut hasher);
        image.media_type.hash(&mut hasher);
        model.hash(&mut hasher);
        hasher.finish()
    }

    /// Get a cached embedding by raw key (for image-keyed entries).
    pub fn get_by_key(&mut self, key: u64) -> Option<Vec<f32>> {
        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.is_expired(self.config.ttl) {
                self.entries.remove(&key);
                self.stats.misses += 1;
                self.count();
                return None;
            }
            entry.touch();
            self.stats.hits += 1;
            Some(entry.embedding.clone())
        } else {
            self.stats.misses += 1;
            None
        }
    }

    /// Insert an embedding under a raw key (for image-keyed entries).
    pub fn put_by_key(&mut self, key: u64, embedding: Vec<f32>, model: String) {
        self.keep(key, CacheEntry::new(embedding, model));
    }

    /// Get an embedding from cache
    pub fn get(&mut self, text: &str, model: &str) -> Option<Vec<f32>> {
        let key = Self::compute_key(text, model);

        if let Some(entry) = self.entries.get_mut(&key) {
            // Check if expired
            if entry.is_expired(self.config.ttl) {
                self.entries.remove(&key);
                self.stats.misses += 1;
                self.count();
                return None;
            }

            // Update LRU info
            entry.touch();
            self.stats.hits += 1;
            Some(entry.embedding.clone())
        } else {
            self.stats.misses += 1;
            None
        }
    }

    /// Store an embedding in cache
    pub fn set(&mut self, text: &str, model: &str, embedding: Vec<f32>) {
        let key = Self::compute_key(text, model);

        self.keep(key, CacheEntry::new(embedding, model.to_string()));

        #[cfg(feature = "analytics")]
        crate::scalability_monitor::check_scalability(
            crate::scalability_monitor::Subsystem::EmbeddingCache,
            self.entries.len(),
        );
    }

    /// Evict one entry based on LRU. Returns true if an entry was evicted.
    fn evict_one(&mut self) -> bool {
        if self.entries.is_empty() {
            return false;
        }

        let key_to_remove = if self.config.enable_lru {
            self.entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_accessed)
                .map(|(k, _)| *k)
        } else {
            self.entries.keys().next().copied()
        };

        if let Some(key) = key_to_remove {
            if let Some(entry) = self.entries.remove(&key) {
                self.stats.memory_bytes = self
                    .stats
                    .memory_bytes
                    .saturating_sub(entry.embedding.len() * std::mem::size_of::<f32>());
                self.stats.evictions += 1;
                return true;
            }
        }
        false
    }

    /// Clear all entries
    pub fn clear(&mut self) {
        self.entries.clear();
        self.stats.entries = 0;
        self.stats.memory_bytes = 0;
    }

    /// Remove expired entries
    pub fn cleanup_expired(&mut self) -> usize {
        let ttl = self.config.ttl;
        let before_len = self.entries.len();

        self.entries.retain(|_, entry| !entry.is_expired(ttl));

        let removed = before_len - self.entries.len();
        self.stats.evictions += removed;
        self.count();

        removed
    }

    /// Get statistics
    pub fn stats(&self) -> &EmbeddingCacheStats {
        &self.stats
    }

    /// Check if text is cached
    pub fn contains(&self, text: &str, model: &str) -> bool {
        let key = Self::compute_key(text, model);
        if let Some(entry) = self.entries.get(&key) {
            !entry.is_expired(self.config.ttl)
        } else {
            false
        }
    }

    /// Get all cached texts (for debugging)
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }
}

impl Drop for EmbeddingCache {
    fn drop(&mut self) {
        if self.config.persist {
            if let Err(e) = self.save() {
                log::warn!("the embedding cache was not saved: {e}");
            }
        }
    }
}

/// Thread-safe embedding cache
pub struct SharedEmbeddingCache {
    inner: Arc<RwLock<EmbeddingCache>>,
}

impl SharedEmbeddingCache {
    /// Create a new shared cache
    pub fn new(config: EmbeddingCacheConfig) -> Self {
        Self {
            inner: Arc::new(RwLock::new(EmbeddingCache::new(config))),
        }
    }

    /// Create with defaults
    pub fn with_defaults() -> Self {
        Self::new(EmbeddingCacheConfig::default())
    }

    /// Get an embedding
    pub fn get(&self, text: &str, model: &str) -> Option<Vec<f32>> {
        self.inner.write().ok()?.get(text, model)
    }

    /// Set an embedding
    pub fn set(&self, text: &str, model: &str, embedding: Vec<f32>) {
        if let Ok(mut cache) = self.inner.write() {
            cache.set(text, model, embedding);
        }
    }

    /// Clear the cache
    pub fn clear(&self) {
        if let Ok(mut cache) = self.inner.write() {
            cache.clear();
        }
    }

    /// Write the entries in the file of the cache, as [`EmbeddingCache::save`] does.
    /// The last copy of the cache does it when it goes away.
    pub fn save(&self) -> std::io::Result<()> {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).save()
    }

    /// Cleanup expired entries
    pub fn cleanup_expired(&self) -> usize {
        self.inner
            .write()
            .ok()
            .map(|mut c| c.cleanup_expired())
            .unwrap_or(0)
    }

    /// Get statistics
    pub fn stats(&self) -> Option<EmbeddingCacheStats> {
        self.inner.read().ok().map(|c| c.stats().clone())
    }

    /// Check if cached
    pub fn contains(&self, text: &str, model: &str) -> bool {
        self.inner
            .read()
            .ok()
            .map(|c| c.contains(text, model))
            .unwrap_or(false)
    }

    /// Clone the Arc
    pub fn clone_ref(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Clone for SharedEmbeddingCache {
    fn clone(&self) -> Self {
        self.clone_ref()
    }
}

/// Batch embedding cache for efficient batch operations
pub struct BatchEmbeddingCache {
    cache: SharedEmbeddingCache,
    pending: Vec<(String, String)>, // (text, model)
}

impl BatchEmbeddingCache {
    /// Create a new batch cache
    pub fn new(cache: SharedEmbeddingCache) -> Self {
        Self {
            cache,
            pending: Vec::new(),
        }
    }

    /// Queue a text for embedding (returns cached if available)
    pub fn queue(&mut self, text: &str, model: &str) -> Option<Vec<f32>> {
        if let Some(embedding) = self.cache.get(text, model) {
            Some(embedding)
        } else {
            self.pending.push((text.to_string(), model.to_string()));
            None
        }
    }

    /// Get pending texts that need embedding
    pub fn get_pending(&self) -> Vec<(String, String)> {
        self.pending.clone()
    }

    /// Store batch results
    pub fn store_batch(&mut self, results: Vec<(String, String, Vec<f32>)>) {
        for (text, model, embedding) in results {
            self.cache.set(&text, &model, embedding);
        }
        self.pending.clear();
    }

    /// Clear pending
    pub fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Number of pending texts
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

/// Embedding cache with similarity search
pub struct SimilarityEmbeddingCache {
    /// Base cache
    cache: EmbeddingCache,
    /// Store text alongside hash for similarity search
    text_index: HashMap<u64, String>,
    /// Similarity threshold
    similarity_threshold: f32,
}

impl SimilarityEmbeddingCache {
    /// Create a new similarity cache
    pub fn new(config: EmbeddingCacheConfig, similarity_threshold: f32) -> Self {
        Self {
            cache: EmbeddingCache::new(config),
            text_index: HashMap::new(),
            similarity_threshold,
        }
    }

    /// Get embedding, or find similar cached embedding
    pub fn get_or_similar(&mut self, text: &str, model: &str) -> Option<(Vec<f32>, bool)> {
        // Try exact match first
        if let Some(embedding) = self.cache.get(text, model) {
            return Some((embedding, true)); // exact match
        }

        // No exact match - would need to compute embedding to find similar
        // Return None to indicate computation needed
        None
    }

    /// Store embedding with text index
    pub fn set(&mut self, text: &str, model: &str, embedding: Vec<f32>) {
        let key = EmbeddingCache::compute_key(text, model);
        self.text_index.insert(key, text.to_string());
        self.cache.set(text, model, embedding);
    }

    /// Find similar cached embeddings
    pub fn find_similar(&self, embedding: &[f32], model: &str, top_k: usize) -> Vec<(String, f32)> {
        let mut similarities: Vec<(String, f32)> = Vec::new();

        for (key, entry) in &self.cache.entries {
            if entry.model != model {
                continue;
            }

            let similarity = cosine_similarity(embedding, &entry.embedding);
            if similarity >= self.similarity_threshold {
                if let Some(text) = self.text_index.get(key) {
                    similarities.push((text.clone(), similarity));
                }
            }
        }

        // Sort by similarity (descending)
        similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        similarities.truncate(top_k);
        similarities
    }

    /// Get stats
    pub fn stats(&self) -> &EmbeddingCacheStats {
        self.cache.stats()
    }

    /// Clear cache
    pub fn clear(&mut self) {
        self.cache.clear();
        self.text_index.clear();
    }
}

/// Calculate cosine similarity between two vectors
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

/// Normalize a vector to unit length
pub fn normalize_vector(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedding_cache_basic() {
        let mut cache = EmbeddingCache::with_defaults();

        let embedding = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        cache.set("hello world", "test-model", embedding.clone());

        let retrieved = cache.get("hello world", "test-model");
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap(), embedding);
    }

    #[test]
    fn test_cache_miss() {
        let mut cache = EmbeddingCache::with_defaults();

        let result = cache.get("not cached", "test-model");
        assert!(result.is_none());
        assert_eq!(cache.stats().misses, 1);
    }

    #[test]
    fn test_cache_different_models() {
        let mut cache = EmbeddingCache::with_defaults();

        let embedding1 = vec![0.1, 0.2, 0.3];
        let embedding2 = vec![0.4, 0.5, 0.6];

        cache.set("text", "model1", embedding1.clone());
        cache.set("text", "model2", embedding2.clone());

        assert_eq!(cache.get("text", "model1").unwrap(), embedding1);
        assert_eq!(cache.get("text", "model2").unwrap(), embedding2);
    }

    #[test]
    fn test_cache_eviction() {
        let config = EmbeddingCacheConfig {
            max_entries: 2,
            ..Default::default()
        };
        let mut cache = EmbeddingCache::new(config);

        cache.set("text1", "model", vec![0.1]);
        cache.set("text2", "model", vec![0.2]);
        cache.set("text3", "model", vec![0.3]); // Should evict one

        assert_eq!(cache.entry_count(), 2);
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn test_cache_stats() {
        let mut cache = EmbeddingCache::with_defaults();

        cache.set("text", "model", vec![0.1, 0.2, 0.3]);
        cache.get("text", "model"); // hit
        cache.get("other", "model"); // miss

        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 1);
        assert!((cache.stats().hit_rate() - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_shared_cache() {
        let cache = SharedEmbeddingCache::with_defaults();

        cache.set("text", "model", vec![0.1, 0.2]);
        let result = cache.get("text", "model");

        assert!(result.is_some());
        assert_eq!(result.unwrap(), vec![0.1, 0.2]);
    }

    #[test]
    fn test_batch_cache() {
        let shared = SharedEmbeddingCache::with_defaults();
        shared.set("cached", "model", vec![0.1]);

        let mut batch = BatchEmbeddingCache::new(shared);

        // This should return cached
        let result = batch.queue("cached", "model");
        assert!(result.is_some());

        // This should add to pending
        let result = batch.queue("not_cached", "model");
        assert!(result.is_none());

        assert_eq!(batch.pending_count(), 1);
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &c)).abs() < 0.001);

        let d = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &d) + 1.0).abs() < 0.001);
    }

    #[test]
    fn test_normalize_vector() {
        let mut v = vec![3.0, 4.0];
        normalize_vector(&mut v);

        // Should be unit length
        let length: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_similarity_cache() {
        let mut cache = SimilarityEmbeddingCache::new(EmbeddingCacheConfig::default(), 0.9);

        cache.set("hello", "model", vec![1.0, 0.0, 0.0]);
        cache.set("world", "model", vec![0.0, 1.0, 0.0]);

        let similar = cache.find_similar(&[0.9, 0.1, 0.0], "model", 5);
        assert!(!similar.is_empty());
        assert_eq!(similar[0].0, "hello");
    }

    #[test]
    fn test_cache_contains() {
        let mut cache = EmbeddingCache::with_defaults();

        assert!(!cache.contains("text", "model"));
        cache.set("text", "model", vec![0.1]);
        assert!(cache.contains("text", "model"));
    }

    #[test]
    fn test_cache_clear() {
        let mut cache = EmbeddingCache::with_defaults();

        cache.set("text1", "model", vec![0.1]);
        cache.set("text2", "model", vec![0.2]);

        assert_eq!(cache.entry_count(), 2);
        cache.clear();
        assert_eq!(cache.entry_count(), 0);
    }

    #[test]
    fn test_embedding_cache_memory_limit() {
        let config = EmbeddingCacheConfig {
            max_entries: 100,
            max_memory_bytes: 24, // Very small: only ~6 floats (24 bytes)
            ttl: Duration::from_secs(3600),
            enable_lru: true,
            persist: false,
            cache_path: None,
        };
        let mut cache = EmbeddingCache::new(config);

        // Insert several large embeddings to exceed memory limit
        for i in 0..10 {
            cache.set(&format!("text{}", i), "model", vec![i as f32; 4]); // 16 bytes each
        }

        // With 24-byte limit and 16 bytes per entry, should only keep ~1-2 entries
        let stats = cache.stats();
        assert!(
            stats.entries <= 3,
            "Should have limited entries: got {}",
            stats.entries
        );
    }

    #[test]
    fn test_embedding_cache_memory_tracking() {
        let config = EmbeddingCacheConfig::default();
        let mut cache = EmbeddingCache::new(config);

        cache.set("a", "model", vec![1.0, 2.0, 3.0]); // 3 floats = 12 bytes
        cache.set("b", "model", vec![4.0, 5.0]); // 2 floats = 8 bytes

        let stats = cache.stats();
        assert_eq!(stats.memory_bytes, 20); // 12 + 8
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_embed_key_image_dedup_and_model_split() {
        use crate::vision::ImageInput;

        let img_a = ImageInput::from_bytes(&[0xCA, 0xFE, 0xBA, 0xBE], "image/png");
        let img_a_copy = ImageInput::from_bytes(&[0xCA, 0xFE, 0xBA, 0xBE], "image/png");
        let img_b = ImageInput::from_bytes(&[0xDE, 0xAD, 0xBE, 0xEF], "image/png");

        let k_a = EmbeddingCache::embed_key_image(&img_a, "clip-vit-b32");
        let k_a2 = EmbeddingCache::embed_key_image(&img_a_copy, "clip-vit-b32");
        let k_b = EmbeddingCache::embed_key_image(&img_b, "clip-vit-b32");
        let k_a_other_model = EmbeddingCache::embed_key_image(&img_a, "siglip");

        assert_eq!(k_a, k_a2, "identical bytes + model must share cache key");
        assert_ne!(k_a, k_b, "different bytes must not collide");
        assert_ne!(k_a, k_a_other_model, "model must split the key");
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_embed_key_image_roundtrip_via_get_put() {
        use crate::vision::ImageInput;

        let mut cache = EmbeddingCache::with_defaults();
        let img = ImageInput::from_bytes(&[1, 2, 3, 4], "image/jpeg");
        let key = EmbeddingCache::embed_key_image(&img, "clip");

        assert!(cache.get_by_key(key).is_none());
        cache.put_by_key(key, vec![0.1, 0.2, 0.3], "clip".to_string());
        let got = cache
            .get_by_key(key)
            .expect("inserted entry must round-trip");
        assert_eq!(got, vec![0.1, 0.2, 0.3]);
    }

    #[test]
    fn a_cache_that_persists_starts_with_what_it_had() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cache.json");
        let config = EmbeddingCacheConfig::default()
            .with_persist(true)
            .with_cache_path(Some(path.to_string_lossy().into_owned()));
        let mut first = EmbeddingCache::new(config.clone());
        first.set("a", "m", vec![0.1, 0.2]);
        first.set("b", "m", vec![0.3]);
        drop(first);

        let mut second = EmbeddingCache::new(config.clone());
        assert_eq!(second.get("a", "m"), Some(vec![0.1, 0.2]));
        assert_eq!(
            (second.stats().entries, second.stats().memory_bytes),
            (2, 12)
        );
        drop(second);
        let one = EmbeddingCache::new(config.clone().with_max_entries(1));
        assert_eq!(one.entry_count(), 1);
        std::mem::forget(one);
        let old = EmbeddingCache::new(config.clone().with_ttl(Duration::ZERO));
        assert_eq!(old.entry_count(), 0);
        std::mem::forget(old);

        // Keys that this program would never look for
        let text = std::fs::read_to_string(&path).unwrap();
        let probe = EmbeddingCache::probe().to_string();
        std::fs::write(&path, text.replace(&probe, "1")).unwrap();
        assert_eq!(EmbeddingCache::new(config).entry_count(), 0);

        let quiet = EmbeddingCache::new(EmbeddingCacheConfig::default());
        assert!(quiet.save().is_err());
    }

    #[test]
    fn the_memory_is_the_one_of_what_is_there() {
        let config = EmbeddingCacheConfig::default().with_max_memory_bytes(16);
        let mut cache = EmbeddingCache::new(config);
        for _ in 0..5 {
            cache.set("a", "m", vec![0.0; 2]);
        }
        assert_eq!((cache.entry_count(), cache.stats().memory_bytes), (1, 8));
        cache.put_by_key(7, vec![0.0; 2], "m".to_string());
        assert_eq!((cache.entry_count(), cache.stats().memory_bytes), (2, 16));
        cache.set("b", "m", vec![0.0; 2]);
        assert_eq!((cache.entry_count(), cache.stats().memory_bytes), (2, 16));
    }
}
