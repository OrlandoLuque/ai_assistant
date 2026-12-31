//! API key rotation
//!
//! Automatic rotation and management of API keys.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// API key status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyStatus {
    Active,
    RateLimited,
    Expired,
    Revoked,
    Rotating,
}

/// API key entry
#[derive(Clone)]
pub struct ApiKey {
    pub id: String,
    pub key: String,
    pub provider: String,
    pub status: KeyStatus,
    pub created_at: Instant,
    pub expires_at: Option<Instant>,
    pub last_used: Option<Instant>,
    pub use_count: u64,
    pub error_count: u64,
    pub rate_limit_until: Option<Instant>,
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKey")
            .field("id", &self.id)
            .field("key", &"<REDACTED>")
            .field("provider", &self.provider)
            .field("status", &self.status)
            .field("use_count", &self.use_count)
            .field("error_count", &self.error_count)
            .finish()
    }
}

impl ApiKey {
    pub fn new(id: &str, key: &str, provider: &str) -> Self {
        Self {
            id: id.to_string(),
            key: key.to_string(),
            provider: provider.to_string(),
            status: KeyStatus::Active,
            created_at: Instant::now(),
            expires_at: None,
            last_used: None,
            use_count: 0,
            error_count: 0,
            rate_limit_until: None,
        }
    }

    pub fn with_expiry(mut self, duration: Duration) -> Self {
        self.expires_at = Some(Instant::now() + duration);
        self
    }

    pub fn is_usable(&self) -> bool {
        if self.status != KeyStatus::Active {
            return false;
        }

        if let Some(expires) = self.expires_at {
            if Instant::now() >= expires {
                return false;
            }
        }

        if let Some(until) = self.rate_limit_until {
            if Instant::now() < until {
                return false;
            }
        }

        true
    }

    pub fn mark_used(&mut self) {
        self.last_used = Some(Instant::now());
        self.use_count += 1;
    }

    pub fn mark_error(&mut self) {
        self.error_count += 1;
    }

    pub fn mark_rate_limited(&mut self, duration: Duration) {
        // A key that was withdrawn does not come back when the limit is over.
        if matches!(self.status, KeyStatus::Revoked | KeyStatus::Expired) {
            return;
        }
        self.status = KeyStatus::RateLimited;
        self.rate_limit_until = Some(Instant::now() + duration);
    }
}

/// Key rotation configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RotationConfig {
    /// Go to the next key by itself: on errors, on a rate limit and with time.
    pub auto_rotate: bool,
    /// How long a key is the current one before the next takes its place.
    /// Nothing is renewed at the provider: with one key it goes on being that one.
    pub rotation_interval: Option<Duration>,
    pub max_errors_before_rotation: u64,
    pub rate_limit_recovery_time: Duration,
}

with_setters!(RotationConfig {
    with_auto_rotate -> auto_rotate: bool,
    with_rotation_interval -> rotation_interval: Option<Duration>,
    with_max_errors_before_rotation -> max_errors_before_rotation: u64,
    with_rate_limit_recovery_time -> rate_limit_recovery_time: Duration,
});

impl Default for RotationConfig {
    fn default() -> Self {
        Self {
            auto_rotate: true,
            rotation_interval: Some(Duration::from_secs(86400 * 30)), // 30 days
            max_errors_before_rotation: 10,
            rate_limit_recovery_time: Duration::from_secs(60),
        }
    }
}

/// API key manager with rotation
pub struct ApiKeyManager {
    keys: HashMap<String, Vec<ApiKey>>, // provider -> keys
    current_index: HashMap<String, usize>,
    current_since: HashMap<String, Instant>,
    config: RotationConfig,
}

impl ApiKeyManager {
    pub fn new(config: RotationConfig) -> Self {
        Self {
            keys: HashMap::new(),
            current_index: HashMap::new(),
            current_since: HashMap::new(),
            config,
        }
    }

    pub fn add_key(&mut self, key: ApiKey) {
        let provider = key.provider.clone();
        self.keys.entry(provider.clone()).or_default().push(key);
        self.current_index.entry(provider).or_insert(0);
    }

    pub fn get_key(&mut self, provider: &str) -> Option<&ApiKey> {
        self.cleanup_rate_limits(provider);
        let since = *self
            .current_since
            .entry(provider.to_string())
            .or_insert_with(Instant::now);
        if self.config.auto_rotate
            && self
                .config
                .rotation_interval
                .is_some_and(|interval| since.elapsed() >= interval)
        {
            self.rotate(provider);
        }

        let keys = self.keys.get(provider)?;
        let index = self.current_index.get(provider).copied().unwrap_or(0);

        // Find next usable key starting from current index
        for i in 0..keys.len() {
            let idx = (index + i) % keys.len();
            if keys[idx].is_usable() {
                if self.current_index.insert(provider.to_string(), idx) != Some(idx) {
                    self.current_since
                        .insert(provider.to_string(), Instant::now());
                }
                return Some(&keys[idx]);
            }
        }

        None
    }

    pub fn mark_used(&mut self, provider: &str, key_id: &str) {
        if let Some(keys) = self.keys.get_mut(provider) {
            if let Some(key) = keys.iter_mut().find(|k| k.id == key_id) {
                key.mark_used();
            }
        }
    }

    pub fn mark_error(&mut self, provider: &str, key_id: &str) {
        if let Some(keys) = self.keys.get_mut(provider) {
            if let Some(key) = keys.iter_mut().find(|k| k.id == key_id) {
                key.mark_error();

                if self.config.auto_rotate
                    && key.error_count >= self.config.max_errors_before_rotation
                {
                    self.rotate(provider);
                }
            }
        }
    }

    pub fn mark_rate_limited(&mut self, provider: &str, key_id: &str) {
        if let Some(keys) = self.keys.get_mut(provider) {
            if let Some(key) = keys.iter_mut().find(|k| k.id == key_id) {
                key.mark_rate_limited(self.config.rate_limit_recovery_time);
            }
        }

        // Auto-rotate to next key
        if self.config.auto_rotate {
            self.rotate(provider);
        }
    }

    pub fn rotate(&mut self, provider: &str) {
        if let Some(keys) = self.keys.get(provider) {
            if let Some(index) = self.current_index.get_mut(provider) {
                *index = (*index + 1) % keys.len();
                self.current_since
                    .insert(provider.to_string(), Instant::now());
            }
        }
    }

    pub fn revoke_key(&mut self, provider: &str, key_id: &str) {
        if let Some(keys) = self.keys.get_mut(provider) {
            if let Some(key) = keys.iter_mut().find(|k| k.id == key_id) {
                key.status = KeyStatus::Revoked;
            }
        }
    }

    pub fn get_stats(&self, provider: &str) -> Option<KeyStats> {
        let keys = self.keys.get(provider)?;

        Some(KeyStats {
            total: keys.len(),
            active: keys
                .iter()
                .filter(|k| k.status == KeyStatus::Active)
                .count(),
            rate_limited: keys
                .iter()
                .filter(|k| k.status == KeyStatus::RateLimited)
                .count(),
            total_uses: keys.iter().map(|k| k.use_count).sum(),
            total_errors: keys.iter().map(|k| k.error_count).sum(),
        })
    }

    fn cleanup_rate_limits(&mut self, provider: &str) {
        if let Some(keys) = self.keys.get_mut(provider) {
            let now = Instant::now();
            for key in keys.iter_mut() {
                if key.status == KeyStatus::RateLimited {
                    if let Some(until) = key.rate_limit_until {
                        if now > until {
                            key.status = KeyStatus::Active;
                            key.rate_limit_until = None;
                        }
                    }
                }
            }
        }
    }
}

impl Default for ApiKeyManager {
    fn default() -> Self {
        Self::new(RotationConfig::default())
    }
}

/// Key statistics
#[derive(Debug, Clone)]
pub struct KeyStats {
    pub total: usize,
    pub active: usize,
    pub rate_limited: usize,
    pub total_uses: u64,
    pub total_errors: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_key_rotation() {
        let mut manager = ApiKeyManager::default();

        manager.add_key(ApiKey::new("key1", "secret1", "openai"));
        manager.add_key(ApiKey::new("key2", "secret2", "openai"));

        let key = manager.get_key("openai").unwrap();
        assert_eq!(key.id, "key1");

        manager.mark_rate_limited("openai", "key1");

        let key = manager.get_key("openai").unwrap();
        assert_eq!(key.id, "key2");
    }

    #[test]
    fn a_key_leaves_its_place_when_its_time_is_over() {
        let two = |config: RotationConfig| {
            let mut manager = ApiKeyManager::new(config);
            manager.add_key(ApiKey::new("a", "s1", "p"));
            manager.add_key(ApiKey::new("b", "s2", "p"));
            manager
        };
        let next = |manager: &mut ApiKeyManager| manager.get_key("p").unwrap().id.clone();
        let at_once = RotationConfig::default().with_rotation_interval(Some(Duration::ZERO));
        let mut manager = two(at_once.clone());
        assert_eq!(next(&mut manager), "b");
        assert_eq!(next(&mut manager), "a");

        for quiet in [
            RotationConfig::default(),
            at_once.clone().with_rotation_interval(None),
            at_once.with_auto_rotate(false),
        ] {
            let mut manager = two(quiet);
            assert_eq!(next(&mut manager), "a");
            assert_eq!(next(&mut manager), "a");
        }
    }

    #[test]
    fn a_revoked_key_does_not_come_back_with_the_end_of_a_rate_limit() {
        let config = RotationConfig::default().with_rate_limit_recovery_time(Duration::ZERO);
        let mut manager = ApiKeyManager::new(config);
        manager.add_key(ApiKey::new("a", "s1", "p"));
        manager.revoke_key("p", "a");
        manager.mark_rate_limited("p", "a");
        std::thread::sleep(Duration::from_millis(2));
        assert!(manager.get_key("p").is_none());
        assert!(!format!("{:?}", ApiKey::new("a", "s1", "p")).contains("s1"));
    }

    #[test]
    fn test_key_expiry() {
        // Create a key that expires immediately (zero duration)
        let mut key = ApiKey::new("k1", "secret", "openai");
        // Set expires_at to a time already in the past by using a very short duration
        // and then waiting, or more reliably, set it directly.
        // with_expiry sets expires_at to now + duration, so Duration::ZERO means it expires at now.
        key = key.with_expiry(Duration::from_secs(0));
        // Instant::now() >= expires_at, so is_usable should return false
        assert!(
            !key.is_usable(),
            "Key with zero-duration expiry should not be usable"
        );

        // Also verify a key with a long expiry IS usable
        let long_key =
            ApiKey::new("k2", "secret2", "openai").with_expiry(Duration::from_secs(3600));
        assert!(
            long_key.is_usable(),
            "Key with future expiry should be usable"
        );
    }

    #[test]
    fn test_status_transitions() {
        let mut key = ApiKey::new("k1", "secret", "openai");
        assert_eq!(key.status, KeyStatus::Active);

        // Active -> RateLimited
        key.mark_rate_limited(Duration::from_secs(60));
        assert_eq!(key.status, KeyStatus::RateLimited);

        // RateLimited -> Revoked (via direct status set, as revoke_key does)
        key.status = KeyStatus::Revoked;
        assert_eq!(key.status, KeyStatus::Revoked);
        assert!(!key.is_usable(), "Revoked key should not be usable");
    }

    #[test]
    fn test_use_and_error_counting() {
        let mut key = ApiKey::new("k1", "secret", "openai");
        assert_eq!(key.use_count, 0);
        assert_eq!(key.error_count, 0);

        key.mark_used();
        key.mark_used();
        key.mark_used();
        assert_eq!(key.use_count, 3);
        assert!(key.last_used.is_some());

        key.mark_error();
        key.mark_error();
        assert_eq!(key.error_count, 2);
    }

    #[test]
    fn test_get_stats() {
        let mut manager = ApiKeyManager::default();

        manager.add_key(ApiKey::new("k1", "s1", "openai"));
        manager.add_key(ApiKey::new("k2", "s2", "openai"));
        manager.add_key(ApiKey::new("k3", "s3", "openai"));

        // Record some usage and errors
        manager.mark_used("openai", "k1");
        manager.mark_used("openai", "k1");
        manager.mark_used("openai", "k2");
        manager.mark_error("openai", "k3");

        // Revoke one key
        manager.revoke_key("openai", "k3");

        let stats = manager.get_stats("openai").unwrap();
        assert_eq!(stats.total, 3);
        assert_eq!(stats.active, 2); // k1 and k2 active, k3 revoked
        assert_eq!(stats.total_uses, 3); // k1 used 2x, k2 used 1x
        assert_eq!(stats.total_errors, 1); // k3 had 1 error

        // No stats for unknown provider
        assert!(manager.get_stats("anthropic").is_none());
    }

    #[test]
    fn test_default_config() {
        let config = RotationConfig::default();
        assert!(config.auto_rotate);
        assert!(config.rotation_interval.is_some());
        assert_eq!(config.max_errors_before_rotation, 10);
        assert_eq!(config.rate_limit_recovery_time, Duration::from_secs(60));
    }

    #[test]
    fn test_default_manager() {
        let mut manager = ApiKeyManager::default();
        assert!(manager.get_key("openai").is_none());
    }

    #[test]
    fn test_no_key_for_unknown_provider() {
        let mut manager = ApiKeyManager::default();
        manager.add_key(ApiKey::new("k1", "s1", "openai"));
        assert!(manager.get_key("anthropic").is_none());
    }

    #[test]
    fn test_revoke_key() {
        let mut manager = ApiKeyManager::default();
        manager.add_key(ApiKey::new("k1", "s1", "openai"));
        manager.revoke_key("openai", "k1");
        // Revoked key should not be returned by get_key
        assert!(manager.get_key("openai").is_none());
    }

    #[test]
    fn test_auto_rotate_on_errors() {
        let config = RotationConfig {
            auto_rotate: true,
            max_errors_before_rotation: 2,
            ..Default::default()
        };
        let mut manager = ApiKeyManager::new(config);
        manager.add_key(ApiKey::new("k1", "s1", "openai"));
        manager.add_key(ApiKey::new("k2", "s2", "openai"));

        // First key should be active initially
        assert_eq!(manager.get_key("openai").unwrap().id, "k1");
        // Cause enough errors to trigger auto-rotation
        manager.mark_error("openai", "k1");
        manager.mark_error("openai", "k1"); // This triggers rotation (2 >= max_errors=2)
                                            // After rotation, next get_key should return k2
        let key = manager.get_key("openai").unwrap();
        assert_eq!(key.id, "k2");
    }
}
