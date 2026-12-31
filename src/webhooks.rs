//! Webhook notifications
//!
//! Send event notifications via webhooks.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::http_client::{HttpClient, HttpMethod, HttpRequest, UreqClient};
use crate::request_signing::sha256;

/// Webhook event types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WebhookEvent {
    MessageReceived,
    MessageSent,
    ErrorOccurred,
    RateLimitHit,
    ModelChanged,
    SessionStarted,
    SessionEnded,
    Custom,
}

/// Webhook configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WebhookConfig {
    pub url: String,
    pub events: Vec<WebhookEvent>,
    pub secret: Option<String>,
    pub timeout: Duration,
    /// How many times it is sent in all, and not how many after the first. It is
    /// always sent once.
    pub retry_count: u32,
    pub retry_delay: Duration,
    pub headers: HashMap<String, String>,
}

with_setters!(WebhookConfig {
    with_retry_count -> retry_count: u32,
    with_retry_delay -> retry_delay: Duration,
    with_timeout -> timeout: Duration,
    with_url -> url: String,
});

impl WebhookConfig {
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            events: vec![],
            secret: None,
            timeout: Duration::from_secs(10),
            retry_count: 3,
            retry_delay: Duration::from_secs(1),
            headers: HashMap::new(),
        }
    }

    pub fn with_events(mut self, events: Vec<WebhookEvent>) -> Self {
        self.events = events;
        self
    }

    pub fn with_secret(mut self, secret: &str) -> Self {
        self.secret = Some(secret.to_string());
        self
    }

    pub fn with_header(mut self, key: &str, value: &str) -> Self {
        self.headers.insert(key.to_string(), value.to_string());
        self
    }
}

/// Webhook payload
#[derive(Debug, Clone)]
pub struct WebhookPayload {
    pub event: WebhookEvent,
    pub timestamp: u64,
    pub data: serde_json::Value,
}

impl WebhookPayload {
    pub fn new(event: WebhookEvent, data: serde_json::Value) -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};

        Self {
            event,
            timestamp: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            data,
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::json!({
            "event": format!("{:?}", self.event),
            "timestamp": self.timestamp,
            "data": self.data,
        })
        .to_string()
    }
}

/// Webhook delivery result
#[derive(Debug, Clone)]
pub struct DeliveryResult {
    pub success: bool,
    /// What the receiver answered the last time, if it answered.
    pub status_code: Option<u16>,
    pub attempts: u32,
    pub duration: Duration,
    pub error: Option<String>,
}

/// Webhook manager
pub struct WebhookManager {
    webhooks: Vec<WebhookConfig>,
    delivery_history: Vec<(Instant, DeliveryResult)>,
    max_history: usize,
    client: Arc<dyn HttpClient>,
}

impl WebhookManager {
    pub fn new() -> Self {
        Self {
            webhooks: Vec::new(),
            delivery_history: Vec::new(),
            max_history: 1000,
            client: Arc::new(UreqClient),
        }
    }

    /// The same manager over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.client = client;
        self
    }

    pub fn register(&mut self, config: WebhookConfig) {
        self.webhooks.push(config);
    }

    pub fn unregister(&mut self, url: &str) {
        self.webhooks.retain(|w| w.url != url);
    }

    /// Send webhook for an event
    pub fn send(&mut self, payload: WebhookPayload) -> Vec<DeliveryResult> {
        // Clone webhooks to avoid borrow issues
        let webhooks_to_call: Vec<WebhookConfig> = self
            .webhooks
            .iter()
            .filter(|w| w.events.is_empty() || w.events.contains(&payload.event))
            .cloned()
            .collect();

        let mut results = Vec::new();
        for webhook in &webhooks_to_call {
            let result = self.deliver(webhook, &payload);
            self.record_delivery(result.clone());
            results.push(result);
        }

        results
    }

    fn deliver(&self, webhook: &WebhookConfig, payload: &WebhookPayload) -> DeliveryResult {
        let start = Instant::now();
        let json = payload.to_json();

        // No redirects: followed, the POST becomes a GET without the event, and
        // the 200 of whatever page it ends at would count as delivered.
        let mut request = HttpRequest::new(HttpMethod::Post, &webhook.url)
            .body(json.clone().into_bytes())
            .timeout(webhook.timeout)
            .max_redirects(0)
            .header("Content-Type", "application/json");
        for (key, value) in &webhook.headers {
            request = request.header(key, value);
        }
        if let Some(secret) = &webhook.secret {
            let mac = sha256::hmac_sha256(secret.as_bytes(), json.as_bytes());
            request = request.header("X-Webhook-Signature", sha256::hex_encode(&mac));
        }

        let mut attempts = 0;
        loop {
            attempts += 1;
            let (status_code, error) = match self.client.send(&request) {
                Ok(response) => {
                    let refused = response.error_for_status().err();
                    (Some(response.status), refused.map(|e| e.to_string()))
                }
                Err(e) => (None, Some(format!("{e:#}"))),
            };
            // What the receiver refuses today it refuses in a second too, unless
            // it is asking for time or it is its own failure.
            let may_change =
                status_code.is_none_or(|status| status >= 500 || matches!(status, 408 | 425 | 429));
            if error.is_none() || !may_change || attempts >= webhook.retry_count {
                return DeliveryResult {
                    success: error.is_none(),
                    status_code,
                    attempts,
                    duration: start.elapsed(),
                    error,
                };
            }
            std::thread::sleep(webhook.retry_delay);
        }
    }

    fn record_delivery(&mut self, result: DeliveryResult) {
        if self.delivery_history.len() >= self.max_history {
            self.delivery_history.remove(0);
        }
        self.delivery_history.push((Instant::now(), result));
    }

    pub fn stats(&self) -> WebhookStats {
        let total = self.delivery_history.len();
        let successful = self
            .delivery_history
            .iter()
            .filter(|(_, r)| r.success)
            .count();

        WebhookStats {
            total_deliveries: total,
            successful_deliveries: successful,
            failed_deliveries: total - successful,
            success_rate: if total > 0 {
                successful as f64 / total as f64
            } else {
                0.0
            },
            registered_webhooks: self.webhooks.len(),
        }
    }
}

/// Verify a webhook signature using constant-time comparison.
///
/// Computes HMAC-SHA256 of `payload` with `secret` and compares against
/// the provided `signature` (hex-encoded).
pub fn verify_webhook_signature(payload: &str, secret: &str, signature: &str) -> bool {
    let expected = sha256::hex_encode(&sha256::hmac_sha256(secret.as_bytes(), payload.as_bytes()));
    // Constant-time comparison to prevent timing attacks
    if expected.len() != signature.len() {
        return false;
    }
    let mut result = 0u8;
    for (x, y) in expected.bytes().zip(signature.bytes()) {
        result |= x ^ y;
    }
    result == 0
}

impl Default for WebhookManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Webhook statistics
#[derive(Debug, Clone)]
pub struct WebhookStats {
    pub total_deliveries: usize,
    pub successful_deliveries: usize,
    pub failed_deliveries: usize,
    pub success_rate: f64,
    pub registered_webhooks: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_payload() {
        let payload = WebhookPayload::new(
            WebhookEvent::MessageReceived,
            serde_json::json!({"message": "test"}),
        );

        let json = payload.to_json();
        assert!(json.contains("MessageReceived"));
    }

    fn delivered(client: Arc<dyn HttpClient>, retry_count: u32) -> DeliveryResult {
        let hook = WebhookConfig::new("http://hook.test/x").with_retry_count(retry_count);
        let hook = hook.with_retry_delay(Duration::ZERO).with_secret("s");
        let mut manager = WebhookManager::new().with_http_client(client);
        manager.register(hook);
        let payload = WebhookPayload::new(WebhookEvent::Custom, serde_json::json!({"a": 1}));
        manager.send(payload).remove(0)
    }

    #[test]
    fn a_refusal_keeps_its_status_and_is_repeated_only_if_it_may_change() {
        use crate::http_client::{CannedHttpClient, FailingHttpClient};
        let gone = Arc::new(CannedHttpClient::new(410, "gone"));
        let result = delivered(gone.clone(), 3);
        assert_eq!((result.success, result.status_code), (false, Some(410)));
        assert_eq!((result.attempts, gone.calls()), (1, 1));
        assert!(result.error.unwrap().contains("gone"));

        let busy = CannedHttpClient::sequence(vec![(503, vec![]), (429, vec![]), (204, vec![])]);
        let busy = Arc::new(busy);
        let result = delivered(busy.clone(), 3);
        assert_eq!((result.success, result.attempts), (true, 3));
        assert_eq!((result.status_code, result.error), (Some(204), None));
        let signed = busy.seen();
        let mut names = signed.headers.iter().map(|(name, _)| name.as_str());
        assert!(names.any(|name| name == "X-Webhook-Signature"));

        let down = Arc::new(CannedHttpClient::new(500, ""));
        let result = delivered(down.clone(), 2);
        assert_eq!((result.attempts, result.status_code), (2, Some(500)));
        let result = delivered(Arc::new(FailingHttpClient), 0);
        assert_eq!((result.attempts, result.status_code), (1, None));
        assert!(result.error.is_some());
    }

    #[test]
    fn a_redirect_is_not_a_delivery() {
        let server = crate::http_client::MockHttpServer::start();
        let to = vec![("Location".to_string(), server.url())];
        server.enqueue_with_headers(302, to, "");
        server.enqueue_text(200, "a page");
        let mut manager = WebhookManager::new();
        manager.register(WebhookConfig::new(&server.url()));
        let payload = WebhookPayload::new(WebhookEvent::Custom, serde_json::json!({}));
        let result = manager.send(payload).remove(0);
        assert_eq!((result.success, result.status_code), (false, Some(302)));
        assert_eq!(server.request_count(), 1);
    }

    #[test]
    fn test_manager() {
        let mut manager = WebhookManager::new();

        manager.register(
            WebhookConfig::new("http://example.com/webhook")
                .with_events(vec![WebhookEvent::MessageReceived]),
        );

        assert_eq!(manager.webhooks.len(), 1);
    }

    #[test]
    fn test_webhook_signature_format() {
        // Build a payload and compute signature the same way deliver() does
        let payload = WebhookPayload::new(
            WebhookEvent::MessageReceived,
            serde_json::json!({"message": "hello"}),
        );
        let json = payload.to_json();
        let secret = "my_webhook_secret";
        let sig = sha256::hex_encode(&sha256::hmac_sha256(secret.as_bytes(), json.as_bytes()));

        // HMAC-SHA256 hex-encoded is always 64 hex characters
        assert_eq!(sig.len(), 64, "signature must be 64 hex chars");
        // Every character must be a valid hex digit
        assert!(
            sig.chars().all(|c| c.is_ascii_hexdigit()),
            "signature must be all hex"
        );
        // Must NOT match the old length-based format
        let old_sig = format!("{:x}", json.len().wrapping_mul(secret.len()));
        assert_ne!(
            sig, old_sig,
            "signature must not match old length-based format"
        );
    }

    #[test]
    fn test_webhook_signature_consistency() {
        let secret = "consistent_secret";
        let payload_json = r#"{"event":"MessageReceived","data":{"k":"v"}}"#;

        let sig1 = sha256::hex_encode(&sha256::hmac_sha256(
            secret.as_bytes(),
            payload_json.as_bytes(),
        ));
        let sig2 = sha256::hex_encode(&sha256::hmac_sha256(
            secret.as_bytes(),
            payload_json.as_bytes(),
        ));

        assert_eq!(
            sig1, sig2,
            "same payload + secret must produce identical signatures"
        );

        // Different secret produces different signature
        let sig3 = sha256::hex_encode(&sha256::hmac_sha256(
            b"other_secret",
            payload_json.as_bytes(),
        ));
        assert_ne!(
            sig1, sig3,
            "different secrets must produce different signatures"
        );
    }

    #[test]
    fn test_verify_webhook_signature() {
        let secret = "verify_test_secret";
        let payload = r#"{"event":"SessionStarted","timestamp":1234567890}"#;

        // Compute the expected signature
        let sig = sha256::hex_encode(&sha256::hmac_sha256(secret.as_bytes(), payload.as_bytes()));

        // Valid verification
        assert!(verify_webhook_signature(payload, secret, &sig));

        // Wrong signature
        assert!(!verify_webhook_signature(
            payload,
            secret,
            "0000000000000000000000000000000000000000000000000000000000000000"
        ));

        // Wrong secret
        assert!(!verify_webhook_signature(payload, "wrong_secret", &sig));

        // Wrong payload
        assert!(!verify_webhook_signature("tampered payload", secret, &sig));

        // Wrong length signature
        assert!(!verify_webhook_signature(payload, secret, "tooshort"));
    }

    #[test]
    fn test_config_builders() {
        let config = WebhookConfig::new("http://example.com")
            .with_events(vec![WebhookEvent::MessageSent, WebhookEvent::ErrorOccurred])
            .with_secret("s3cr3t")
            .with_header("X-Custom", "value");
        assert_eq!(config.url, "http://example.com");
        assert_eq!(config.events.len(), 2);
        assert_eq!(config.secret.as_deref(), Some("s3cr3t"));
        assert_eq!(config.headers.get("X-Custom").unwrap(), "value");
    }

    #[test]
    fn test_unregister() {
        let mut manager = WebhookManager::new();
        manager.register(WebhookConfig::new("http://a.com"));
        manager.register(WebhookConfig::new("http://b.com"));
        assert_eq!(manager.webhooks.len(), 2);
        manager.unregister("http://a.com");
        assert_eq!(manager.webhooks.len(), 1);
        assert_eq!(manager.webhooks[0].url, "http://b.com");
    }

    #[test]
    fn test_stats_empty() {
        let manager = WebhookManager::new();
        let stats = manager.stats();
        assert_eq!(stats.total_deliveries, 0);
        assert_eq!(stats.successful_deliveries, 0);
        assert_eq!(stats.failed_deliveries, 0);
        assert!((stats.success_rate - 0.0).abs() < f64::EPSILON);
        assert_eq!(stats.registered_webhooks, 0);
    }

    #[test]
    fn test_webhook_event_equality() {
        assert_eq!(WebhookEvent::MessageReceived, WebhookEvent::MessageReceived);
        assert_ne!(WebhookEvent::MessageReceived, WebhookEvent::MessageSent);
        assert_ne!(WebhookEvent::SessionStarted, WebhookEvent::SessionEnded);
    }

    #[test]
    fn test_payload_json_format() {
        let payload = WebhookPayload::new(
            WebhookEvent::ErrorOccurred,
            serde_json::json!({"code": 500, "msg": "fail"}),
        );
        let json = payload.to_json();
        assert!(json.contains("ErrorOccurred"));
        assert!(json.contains("500"));
        assert!(json.contains("timestamp"));
    }
}
