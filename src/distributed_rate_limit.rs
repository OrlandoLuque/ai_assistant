//! Distributed rate limiting for multi-instance deployments
//!
//! Share rate limits across multiple application instances.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Distributed rate limit state
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RateLimitState {
    pub requests: usize,
    pub tokens: usize,
    pub window_start: u64,
    pub last_update: u64,
}

/// Backend trait for distributed storage
pub trait RateLimitBackend: Send + Sync {
    fn get(&self, key: &str) -> Option<RateLimitState>;
    /// `ttl` later it is as if it had not been set.
    fn set(&self, key: &str, state: RateLimitState, ttl: Duration);
    /// Adds to what there is and says how it ends up. If there is nothing, a
    /// window starts now.
    fn increment(&self, key: &str, requests: usize, tokens: usize) -> RateLimitState;
}

/// In-memory backend (for single instance)
pub struct InMemoryBackend {
    /// Each state, and when it stops being worth anything if it ever does.
    data: Arc<Mutex<HashMap<String, (RateLimitState, Option<Instant>)>>>,
}

fn expired(until: Option<Instant>) -> bool {
    until.is_some_and(|until| Instant::now() >= until)
}

impl InMemoryBackend {
    pub fn new() -> Self {
        Self {
            data: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

impl Default for InMemoryBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl RateLimitBackend for InMemoryBackend {
    fn get(&self, key: &str) -> Option<RateLimitState> {
        let data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let (state, until) = data.get(key)?;
        (!expired(*until)).then(|| state.clone())
    }

    fn set(&self, key: &str, state: RateLimitState, ttl: Duration) {
        let mut data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        // What was left there by who does not come back goes away too.
        data.retain(|_, (_, until)| !expired(*until));
        data.insert(key.to_string(), (state, Instant::now().checked_add(ttl)));
    }

    fn increment(&self, key: &str, requests: usize, tokens: usize) -> RateLimitState {
        let mut data = self.data.lock().unwrap_or_else(|e| e.into_inner());
        let now = seconds_now();
        if data.get(key).is_some_and(|(_, until)| expired(*until)) {
            data.remove(key);
        }

        let entry = data.entry(key.to_string()).or_insert_with(|| {
            (
                RateLimitState {
                    requests: 0,
                    tokens: 0,
                    window_start: now,
                    last_update: now,
                },
                None,
            )
        });

        entry.0.requests += requests;
        entry.0.tokens += tokens;
        entry.0.last_update = now;
        entry.0.clone()
    }
}

fn seconds_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Distributed rate limiter
///
/// The window of a key starts with its first request, and the first one after
/// it ends starts another. Instances that start it at the same time may lose
/// one another's first request of it.
pub struct DistributedRateLimiter {
    backend: Box<dyn RateLimitBackend>,
    requests_per_minute: usize,
    tokens_per_minute: usize,
    window_seconds: u64,
}

impl DistributedRateLimiter {
    pub fn new(backend: Box<dyn RateLimitBackend>, rpm: usize, tpm: usize) -> Self {
        Self {
            backend,
            requests_per_minute: rpm,
            tokens_per_minute: tpm,
            window_seconds: 60,
        }
    }

    pub fn check(&self, key: &str) -> DistributedRateLimitResult {
        self.check_at(key, seconds_now())
    }

    pub fn record(&self, key: &str, tokens: usize) {
        self.record_at(key, tokens, seconds_now());
    }

    /// How much is left of the window of `state`, if it has not ended.
    fn left(&self, state: &RateLimitState, now: u64) -> Option<Duration> {
        let age = now.checked_sub(state.window_start)?;
        let left = self.window_seconds.checked_sub(age)?;
        (left > 0).then(|| Duration::from_secs(left))
    }

    fn check_at(&self, key: &str, now: u64) -> DistributedRateLimitResult {
        let state = self.backend.get(key);
        let current = state.and_then(|state| Some((self.left(&state, now)?, state)));
        let (mut requests, mut tokens) = (0, 0);
        if let Some((retry_after, state)) = current {
            let over = if state.requests >= self.requests_per_minute {
                Some("Too many requests")
            } else if state.tokens >= self.tokens_per_minute {
                Some("Token limit exceeded")
            } else {
                None
            };
            if let Some(reason) = over {
                let reason = reason.into();
                return DistributedRateLimitResult::Denied {
                    reason,
                    retry_after,
                };
            }
            (requests, tokens) = (state.requests, state.tokens);
        }

        DistributedRateLimitResult::Allowed {
            remaining_requests: self.requests_per_minute.saturating_sub(requests),
            remaining_tokens: self.tokens_per_minute.saturating_sub(tokens),
        }
    }

    fn record_at(&self, key: &str, tokens: usize, now: u64) {
        let state = self.backend.get(key);
        if state.is_some_and(|state| self.left(&state, now).is_none()) {
            let fresh = RateLimitState {
                requests: 0,
                tokens: 0,
                window_start: now,
                last_update: now,
            };
            let ttl = Duration::from_secs(self.window_seconds);
            self.backend.set(key, fresh, ttl);
        }
        self.backend.increment(key, 1, tokens);
    }
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DistributedRateLimitResult {
    Allowed {
        remaining_requests: usize,
        remaining_tokens: usize,
    },
    Denied {
        reason: String,
        retry_after: Duration,
    },
}

impl DistributedRateLimitResult {
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allowed { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_goes_on_limiting_after_the_first_window() {
        let limiter = DistributedRateLimiter::new(Box::new(InMemoryBackend::new()), 2, 1000);
        let start = seconds_now();
        for window in 0..3 {
            // A minute and a second later each time: the first window may have
            // started a second after `start`.
            let now = start + window * 62;
            for used in 0..2 {
                match limiter.check_at("k", now) {
                    DistributedRateLimitResult::Allowed {
                        remaining_requests,
                        remaining_tokens,
                    } => assert_eq!(
                        (remaining_requests, remaining_tokens),
                        (2 - used, 1000 - 10 * used),
                        "window {window}"
                    ),
                    denied => panic!("window {window}: {denied:?}"),
                }
                limiter.record_at("k", 10, now);
            }
            let denied = limiter.check_at("k", now + 1);
            assert!(!denied.is_allowed(), "window {window}");
        }
    }

    #[test]
    fn what_has_expired_is_not_there() {
        let backend = InMemoryBackend::new();
        let state = backend.increment("k", 5, 0);
        backend.set("k", state.clone(), Duration::ZERO);
        assert!(backend.get("k").is_none());
        assert_eq!(backend.increment("k", 1, 0).requests, 1);
        backend.set("k", state, Duration::from_secs(60));
        assert_eq!(backend.increment("k", 1, 0).requests, 6);
    }

    #[test]
    fn test_in_memory_backend() {
        let backend = InMemoryBackend::new();
        let limiter = DistributedRateLimiter::new(Box::new(backend), 10, 1000);

        assert!(limiter.check("user1").is_allowed());
        limiter.record("user1", 100);
        assert!(limiter.check("user1").is_allowed());
    }

    #[test]
    fn test_in_memory_backend_default() {
        let backend = InMemoryBackend::default();
        assert!(backend.get("nonexistent").is_none());
    }

    #[test]
    fn test_backend_get_set() {
        let backend = InMemoryBackend::new();
        let state = RateLimitState {
            requests: 5,
            tokens: 100,
            window_start: 1000,
            last_update: 1001,
        };
        backend.set("k1", state.clone(), Duration::from_secs(60));
        let retrieved = backend.get("k1").expect("Should find key");
        assert_eq!(retrieved.requests, 5);
        assert_eq!(retrieved.tokens, 100);
    }

    #[test]
    fn test_backend_increment() {
        let backend = InMemoryBackend::new();
        let s1 = backend.increment("user1", 1, 50);
        assert_eq!(s1.requests, 1);
        assert_eq!(s1.tokens, 50);
        let s2 = backend.increment("user1", 1, 30);
        assert_eq!(s2.requests, 2);
        assert_eq!(s2.tokens, 80);
    }

    #[test]
    fn test_separate_keys() {
        let backend = InMemoryBackend::new();
        let limiter = DistributedRateLimiter::new(Box::new(backend), 5, 1000);
        limiter.record("user_a", 100);
        limiter.record("user_b", 200);
        assert!(limiter.check("user_a").is_allowed());
        assert!(limiter.check("user_b").is_allowed());
    }

    #[test]
    fn test_result_is_allowed() {
        let allowed = DistributedRateLimitResult::Allowed {
            remaining_requests: 5,
            remaining_tokens: 100,
        };
        assert!(allowed.is_allowed());
        let denied = DistributedRateLimitResult::Denied {
            reason: "test".into(),
            retry_after: Duration::from_secs(10),
        };
        assert!(!denied.is_allowed());
    }

    #[test]
    fn test_token_limit() {
        let backend = InMemoryBackend::new();
        let limiter = DistributedRateLimiter::new(Box::new(backend), 100, 50);
        limiter.record("u1", 60);
        let result = limiter.check("u1");
        assert!(!result.is_allowed());
        match result {
            DistributedRateLimitResult::Denied { reason, .. } => {
                assert!(reason.contains("Token"));
            }
            _ => panic!("Expected Denied"),
        }
    }

    #[test]
    fn test_rate_limit_state_fields() {
        let state = RateLimitState {
            requests: 10,
            tokens: 500,
            window_start: 123456,
            last_update: 123460,
        };
        assert_eq!(state.requests, 10);
        assert_eq!(state.tokens, 500);
        assert_eq!(state.window_start, 123456);
        assert_eq!(state.last_update, 123460);
    }

    #[test]
    fn test_fresh_key_allowed() {
        let backend = InMemoryBackend::new();
        let limiter = DistributedRateLimiter::new(Box::new(backend), 1, 1);
        assert!(limiter.check("brand_new_key").is_allowed());
    }

    #[test]
    fn test_distributed_rpm_limit() {
        let backend = InMemoryBackend::new();
        let limiter = DistributedRateLimiter::new(Box::new(backend), 2, 100_000);

        // First request - allowed
        assert!(limiter.check("api_user").is_allowed());
        limiter.record("api_user", 10);

        // Second request - allowed (at limit)
        assert!(limiter.check("api_user").is_allowed());
        limiter.record("api_user", 10);

        // Third request - denied (rpm=2 exceeded)
        let result = limiter.check("api_user");
        assert!(!result.is_allowed());
        match result {
            DistributedRateLimitResult::Denied {
                reason,
                retry_after,
            } => {
                assert!(
                    reason.contains("requests"),
                    "Expected 'requests' in reason, got: {}",
                    reason
                );
                assert!(retry_after.as_secs() > 0);
            }
            _ => panic!("Expected Denied result"),
        }
    }
}
