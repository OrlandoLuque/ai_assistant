//! Log redaction module for stripping sensitive data before output.
//!
//! Provides pattern-based redaction of API keys, Bearer tokens, passwords
//! in URLs, PEM keys, and other sensitive patterns. Always available (no
//! feature flag required).
//!
//! # Example
//!
//! ```rust
//! use ai_assistant::log_redaction::redact;
//!
//! let text = "Authorization: Bearer sk-abc123xyz";
//! let safe = redact(text);
//! assert!(!safe.contains("sk-abc123xyz"));
//! assert!(safe.contains("***"));
//! ```

use regex::{NoExpand, Regex};
use std::sync::OnceLock;

/// Configuration for log redaction behavior.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RedactionConfig {
    /// Whether redaction is enabled. Default: true.
    pub enabled: bool,
    /// Redact API keys: those of known providers by their shape (`sk-`, `ghp_`,
    /// `AKIA`, `AIza`, JWT...), and whatever follows `api_key`, `password`,
    /// `secret` or `token`, in a URL, in a header or in JSON. Default: true.
    pub redact_api_keys: bool,
    /// Redact Bearer/Basic auth tokens. Default: true.
    pub redact_auth_tokens: bool,
    /// Redact passwords in URLs (://user:pass@host). Default: true.
    pub redact_url_passwords: bool,
    /// Redact PEM-encoded keys, of any kind and even if the block was cut short.
    /// Certificates are public and stay. Default: true.
    pub redact_pem_blocks: bool,
    /// Redact email addresses. Default: false (usually not sensitive in logs).
    pub redact_emails: bool,
    /// Custom patterns to redact (regular expressions). If one does not compile
    /// the whole text is withheld: see [`check`](Self::check).
    pub custom_patterns: Vec<String>,
    /// Replacement text for redacted content. Default: "***REDACTED***".
    pub replacement: String,
}

with_setters!(RedactionConfig {
    with_enabled -> enabled: bool,
    with_redact_api_keys -> redact_api_keys: bool,
    with_redact_auth_tokens -> redact_auth_tokens: bool,
    with_redact_url_passwords -> redact_url_passwords: bool,
    with_redact_pem_blocks -> redact_pem_blocks: bool,
    with_redact_emails -> redact_emails: bool,
    with_custom_patterns -> custom_patterns: Vec<String>,
    with_replacement -> replacement: String,
});

impl RedactionConfig {
    /// Which custom pattern does not compile, and why.
    pub fn check(&self) -> Result<(), String> {
        self.compiled().map(|_| ())
    }

    fn compiled(&self) -> Result<Vec<Regex>, String> {
        self.custom_patterns
            .iter()
            .map(|p| Regex::new(p).map_err(|e| format!("the pattern `{p}` does not compile: {e}")))
            .collect()
    }
}

impl Default for RedactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            redact_api_keys: true,
            redact_auth_tokens: true,
            redact_url_passwords: true,
            redact_pem_blocks: true,
            redact_emails: false,
            custom_patterns: Vec::new(),
            replacement: "***REDACTED***".to_string(),
        }
    }
}

// ============================================================================
// Compiled regex patterns (initialized once)
// ============================================================================

struct RedactionPatterns {
    api_keys: Vec<Regex>,
    auth_tokens: Vec<Regex>,
    url_passwords: Vec<Regex>,
    pem_blocks: Regex,
    emails: Regex,
}

fn patterns() -> &'static RedactionPatterns {
    static PATTERNS: OnceLock<RedactionPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        RedactionPatterns {
            api_keys: vec![
                // OpenAI, Anthropic, OpenRouter, DeepSeek: sk-..., sk-proj-..., sk-ant-...
                // With a digit in it or in one piece: `sk-learn-contributors` is not one.
                Regex::new(r"(?i)\bsk-(?:[a-zA-Z_-]*[0-9][a-zA-Z0-9_-]{8,}|[a-zA-Z0-9]{20,})").expect("valid regex"),
                // GitHub, Hugging Face, Groq, AWS, Google, Slack
                Regex::new(
                    r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|gsk_[A-Za-z0-9]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|xox[abeoprs]-[A-Za-z0-9-]{10,})",
                )
                .expect("valid regex"),
                // JWT: two parts of base64url JSON and a signature
                Regex::new(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*").expect("valid regex"),
                // "password": "VALUE", also inside a string of JSON
                Regex::new(r#"(?i)((?:api[_-]?key|secret|token|password|passwd|pwd)\\?["']?\s*[=:]\s*\\?")(?:[^"\\]|\\.)*"#).expect("valid regex"),
                Regex::new(r#"(?i)((?:api[_-]?key|secret|token|password|passwd|pwd)["']?\s*[=:]\s*')[^']*"#).expect("valid regex"),
                // ...?key=VALUE, as Gemini wants it
                Regex::new(r"(?i)([?&]key=)[^\s&]+").expect("valid regex"),
                // Generic key-...
                Regex::new(r"(?i)\bkey-[a-zA-Z0-9]{10,}").expect("valid regex"),
                // api_key=VALUE or api-key=VALUE in query strings or headers
                Regex::new(r#"(?i)(api[_-]?key\s*[=:]\s*)[^\s&"',]+"#).expect("valid regex"),
                // x-api-key: VALUE header
                Regex::new(r"(?i)(x-api-key:\s*)[^\s]+").expect("valid regex"),
                // Generic secret/token assignment patterns
                Regex::new(r#"(?i)((?:secret|token|password|passwd|pwd)\s*[=:]\s*)"?[^\s&"',]+"#).expect("valid regex"),
            ],
            auth_tokens: vec![
                // Bearer TOKEN
                Regex::new(r"(?i)(Bearer\s+)[^\s]+").expect("valid regex"),
                // Basic BASE64
                Regex::new(r"(?i)(Basic\s+)[^\s]+").expect("valid regex"),
                // Authorization: ...
                Regex::new(r"(?i)(Authorization:\s*(?:Bearer|Basic|Token)\s+)[^\s]+").expect("valid regex"),
            ],
            // ://user:password@host, with no user (redis) and with an `@` in the
            // password; the second one, with a `/` in it.
            url_passwords: vec![
                Regex::new(r"(://[^:@\s/]*:)[^\s/]*(@)").expect("valid regex"),
                Regex::new(r"(://[^:@\s]*:)[^@\s]+(@)").expect("valid regex"),
            ],
            // PEM blocks
            pem_blocks: Regex::new(
                r"-----BEGIN [A-Z0-9 ]*(?:PRIVATE|PUBLIC) KEY(?: BLOCK)?-----[\s\S]*?(?:-----END [A-Z0-9 ]*KEY(?: BLOCK)?-----|\z)"
            ).expect("valid regex"),
            // Emails (from pii_detection.rs pattern)
            emails: Regex::new(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}").expect("valid regex"),
        }
    })
}

// ============================================================================
// Public API
// ============================================================================

/// Redact sensitive patterns from text using default configuration.
///
/// Replaces API keys, Bearer tokens, URL passwords, and PEM keys with
/// `***REDACTED***`. This is the most common entry point for log safety.
pub fn redact(text: &str) -> String {
    redact_with_config(text, &RedactionConfig::default())
}

/// Redact sensitive patterns from text using custom configuration.
///
/// Allows fine-grained control over which patterns are redacted and what
/// replacement string is used.
pub fn redact_with_config(text: &str, config: &RedactionConfig) -> String {
    if !config.enabled || text.is_empty() {
        return text.to_string();
    }
    let custom_patterns = match config.compiled() {
        Ok(patterns) => patterns,
        // What it had to hide cannot be told from the rest.
        Err(why) => return format!("[text withheld: {why}]"),
    };

    let p = patterns();
    let mut result = text.to_string();
    let replacement = &config.replacement;

    if config.redact_pem_blocks {
        result = p
            .pem_blocks
            .replace_all(&result, "***PEM_KEY***")
            .to_string();
    }

    if config.redact_api_keys {
        for pattern in &p.api_keys {
            // For patterns with capture groups (prefix + value), keep prefix
            if pattern.captures_len() > 1 {
                result = pattern
                    .replace_all(&result, |caps: &regex::Captures| {
                        format!("{}{}", &caps[1], replacement)
                    })
                    .to_string();
            } else {
                result = pattern
                    .replace_all(&result, NoExpand(replacement))
                    .to_string();
            }
        }
    }

    if config.redact_auth_tokens {
        for pattern in &p.auth_tokens {
            result = pattern
                .replace_all(&result, |caps: &regex::Captures| {
                    format!("{}{}", &caps[1], replacement)
                })
                .to_string();
        }
    }

    if config.redact_url_passwords {
        for pattern in &p.url_passwords {
            result = pattern
                .replace_all(&result, |caps: &regex::Captures| {
                    format!("{}***{}", &caps[1], &caps[2])
                })
                .to_string();
        }
    }

    if config.redact_emails {
        result = p
            .emails
            .replace_all(&result, NoExpand(replacement))
            .to_string();
    }

    // Custom patterns
    for pattern in &custom_patterns {
        result = pattern
            .replace_all(&result, NoExpand(replacement))
            .to_string();
    }

    result
}

/// Check if a text contains any sensitive patterns that would be redacted.
///
/// Useful for conditional logging: only call `redact()` when needed.
pub fn contains_sensitive(text: &str) -> bool {
    let p = patterns();
    for pattern in &p.api_keys {
        if pattern.is_match(text) {
            return true;
        }
    }
    for pattern in &p.auth_tokens {
        if pattern.is_match(text) {
            return true;
        }
    }
    if p.url_passwords.iter().any(|re| re.is_match(text)) || p.pem_blocks.is_match(text) {
        return true;
    }
    false
}

/// Macro for safe logging that automatically redacts sensitive data.
///
/// Uses `log::warn!` internally and passes output through `redact()` first.
///
/// # Example
///
/// ```rust
/// use ai_assistant::safe_log;
///
/// let api_key = "sk-abc123xyz456";
/// safe_log!("Connecting with key: {}", api_key);
/// // Logs at warn level: "Connecting with key: ***REDACTED***"
/// ```
#[macro_export]
macro_rules! safe_log {
    ($($arg:tt)*) => {
        log::warn!("{}", $crate::log_redaction::redact(&format!($($arg)*)));
    };
}

/// Macro for safe debug-level logging with automatic PII/key redaction.
///
/// Same as `safe_log!` but uses `log::debug!` level.
#[macro_export]
macro_rules! safe_log_debug {
    ($($arg:tt)*) => {
        log::debug!("{}", $crate::log_redaction::redact(&format!($($arg)*)));
    };
}

/// Macro for safe trace-level logging with automatic PII/key redaction.
///
/// Same as `safe_log!` but uses `log::trace!` level. Use this for logging
/// prompts, system prompts, and other content that may contain sensitive data.
#[macro_export]
macro_rules! safe_log_trace {
    ($($arg:tt)*) => {
        log::trace!("{}", $crate::log_redaction::redact(&format!($($arg)*)));
    };
}

// ============================================================================
// Diagnostic logging macros (compile-time gated)
// ============================================================================

/// Diagnostic debug-level logging. Compiles to nothing without `diagnostic-logging` feature.
///
/// Use for: RAG scores, token budgets, chunk counts, entity counts, relation counts.
#[cfg(feature = "diagnostic-logging")]
#[macro_export]
macro_rules! diag_debug {
    ($($arg:tt)*) => { log::debug!($($arg)*) };
}

/// Diagnostic debug-level logging. Compiles to nothing without `diagnostic-logging` feature.
#[cfg(not(feature = "diagnostic-logging"))]
#[macro_export]
macro_rules! diag_debug {
    ($($arg:tt)*) => {};
}

/// Diagnostic trace-level logging. Compiles to nothing without `diagnostic-logging` feature.
///
/// Use for: full prompt text, search result contents, context previews.
#[cfg(feature = "diagnostic-logging")]
#[macro_export]
macro_rules! diag_trace {
    ($($arg:tt)*) => { log::trace!($($arg)*) };
}

/// Diagnostic trace-level logging. Compiles to nothing without `diagnostic-logging` feature.
#[cfg(not(feature = "diagnostic-logging"))]
#[macro_export]
macro_rules! diag_trace {
    ($($arg:tt)*) => {};
}

/// Diagnostic trace-level logging with PII redaction.
/// Compiles to nothing without `diagnostic-logging` feature.
///
/// Use for: system prompts, user messages, LLM responses — anything that may
/// contain API keys, tokens, or other sensitive data.
#[cfg(feature = "diagnostic-logging")]
#[macro_export]
macro_rules! safe_diag_trace {
    ($($arg:tt)*) => {
        log::trace!("{}", $crate::log_redaction::redact(&format!($($arg)*)));
    };
}

/// Diagnostic trace-level logging with PII redaction.
/// Compiles to nothing without `diagnostic-logging` feature.
#[cfg(not(feature = "diagnostic-logging"))]
#[macro_export]
macro_rules! safe_diag_trace {
    ($($arg:tt)*) => {};
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_redact_openai_api_key() {
        let text = "Using key sk-abc123456789012345678901234567890";
        let result = redact(text);
        assert!(!result.contains("sk-abc123456789012345678901234567890"));
        assert!(result.contains("***REDACTED***"));
    }

    /// The secret is put together here so that no scanner takes this file for a leak.
    #[test]
    fn the_keys_people_really_have_are_redacted() {
        let secret = "a1B2".repeat(10);
        let upper = "A1B2".repeat(4);
        for shown in [
            format!("sk-proj-{secret}"),
            format!("sk-ant-api03-{secret}"),
            format!("ghp_{secret}"),
            format!("github_pat_{secret}"),
            format!("hf_{secret}"),
            format!("gsk_{secret}"),
            format!("AKIA{upper}"),
            format!("AIza{secret}"),
            format!("xoxb-{secret}"),
            format!("eyJ{secret}.eyJ{secret}.{secret}"),
        ] {
            let line = redact(&format!("sent with {shown} today"));
            assert_eq!(line, "sent with ***REDACTED*** today", "{shown}");
            assert!(contains_sensitive(&shown), "{shown}");
        }
    }

    #[test]
    fn a_secret_is_redacted_wherever_it_is_written() {
        for (line, left) in [
            (
                r#"{"api_key": "hun ter2", "model": "x"}"#,
                r#""model": "x""#,
            ),
            (r#"{"body":"{\"password\":\"hunter2\"}"}"#, "body"),
            ("{'token': 'hunter2'}", "'token'"),
            ("GET /v1/models?key=hunter2&alt=sse", "&alt=sse"),
            ("redis://:hunter2@cache:6379", "@cache:6379"),
            ("amqp://bob:hun@hunter2@mq/x", "@mq/x"),
            ("pg://bob:hun/hunter2@db/x", "@db/x"),
            (
                "-----BEGIN EC PRIVATE KEY-----\nhunter2\n-----END EC PRIVATE KEY-----ok",
                "ok",
            ),
            ("-----BEGIN OPENSSH PRIVATE KEY-----\nhunter2", ""),
        ] {
            let shown = redact(line);
            assert!(
                !shown.contains("hunter2") && !shown.contains("ter2"),
                "{shown}"
            );
            assert!(shown.contains(left), "{shown}");
            assert!(contains_sensitive(line), "{line}");
        }
    }

    #[test]
    fn what_only_looks_like_a_secret_stays() {
        for line in [
            "installed sk-learn-contributors-extra",
            "max_tokens: 4096",
            "GET http://127.0.0.1:8090/health",
        ] {
            assert_eq!(redact(line), line);
        }
    }

    #[test]
    fn a_custom_pattern_that_does_not_compile_withholds_the_text() {
        let config = RedactionConfig::default().with_custom_patterns(vec!["session=[".to_string()]);
        assert!(config.check().unwrap_err().contains("session=["));
        let shown = redact_with_config("session=hunter2", &config);
        assert!(
            shown.contains("withheld") && !shown.contains("hunter2"),
            "{shown}"
        );
        assert!(RedactionConfig::default().check().is_ok());
    }

    #[test]
    fn a_dollar_in_the_replacement_is_a_dollar() {
        let config = RedactionConfig::default()
            .with_replacement("$0".to_string())
            .with_redact_emails(true)
            .with_custom_patterns(vec!["id-[0-9]+".to_string()]);
        let shown = redact_with_config("id-77 from bob@example.com", &config);
        assert_eq!(shown, "$0 from $0");
    }

    #[test]
    fn test_redact_generic_key() {
        let text = "api_key=mySecretKeyValue1234";
        let result = redact(text);
        assert!(!result.contains("mySecretKeyValue1234"));
    }

    #[test]
    fn test_redact_bearer_token() {
        let text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.signature";
        let result = redact(text);
        assert!(!result.contains("eyJhbGciOiJ"));
        assert!(result.contains("Bearer"));
        assert!(result.contains("***REDACTED***"));
    }

    #[test]
    fn test_redact_basic_auth() {
        let text = "Basic dXNlcjpwYXNzd29yZA==";
        let result = redact(text);
        assert!(!result.contains("dXNlcjpwYXNzd29yZA=="));
        assert!(result.contains("Basic"));
    }

    #[test]
    fn test_redact_url_password() {
        let text = "Connecting to https://admin:supersecret123@db.example.com:5432/mydb";
        let result = redact(text);
        assert!(!result.contains("supersecret123"));
        assert!(result.contains("admin:***@db.example.com"));
    }

    #[test]
    fn test_redact_pem_key() {
        let text = "Key: -----BEGIN PRIVATE KEY-----\nMIIEvgIBADANBg...\n-----END PRIVATE KEY-----";
        let result = redact(text);
        assert!(!result.contains("MIIEvgIBADANBg"));
        assert!(result.contains("***PEM_KEY***"));
    }

    #[test]
    fn test_redact_x_api_key_header() {
        let text = "x-api-key: my-secret-api-key-12345";
        let result = redact(text);
        assert!(!result.contains("my-secret-api-key-12345"));
    }

    #[test]
    fn test_no_sensitive_data_unchanged() {
        let text = "Hello, this is a normal log message about model llama-3.2";
        let result = redact(text);
        assert_eq!(text, result);
    }

    #[test]
    fn test_empty_string() {
        assert_eq!(redact(""), "");
    }

    #[test]
    fn test_disabled_config() {
        let config = RedactionConfig {
            enabled: false,
            ..Default::default()
        };
        let text = "Bearer secret123";
        let result = redact_with_config(text, &config);
        assert_eq!(text, result);
    }

    #[test]
    fn test_custom_replacement() {
        let config = RedactionConfig {
            replacement: "[HIDDEN]".to_string(),
            ..Default::default()
        };
        let text = "sk-abc123456789012345678901";
        let result = redact_with_config(text, &config);
        assert!(result.contains("[HIDDEN]"));
    }

    #[test]
    fn test_custom_patterns() {
        let config = RedactionConfig {
            custom_patterns: vec![r"session_id=[a-f0-9]+".to_string()],
            ..Default::default()
        };
        let text = "Request with session_id=abc123def456";
        let result = redact_with_config(text, &config);
        assert!(!result.contains("abc123def456"));
    }

    #[test]
    fn test_email_redaction_opt_in() {
        let text = "Contact user@example.com for details";

        // Default: emails NOT redacted
        let result = redact(text);
        assert!(result.contains("user@example.com"));

        // Opt-in: emails redacted
        let config = RedactionConfig {
            redact_emails: true,
            ..Default::default()
        };
        let result = redact_with_config(text, &config);
        assert!(!result.contains("user@example.com"));
    }

    #[test]
    fn test_contains_sensitive_true() {
        assert!(contains_sensitive("Bearer mytoken123"));
        assert!(contains_sensitive("sk-abc12345678901234567890"));
        assert!(contains_sensitive("https://user:pass@host.com"));
    }

    #[test]
    fn test_contains_sensitive_false() {
        assert!(!contains_sensitive("Hello world"));
        assert!(!contains_sensitive("Just a normal URL https://example.com"));
    }

    #[test]
    fn test_multiple_sensitive_items_in_one_string() {
        let text = "Bearer token123 and api_key=secret456 with sk-keyvalue78901234567890";
        let result = redact(text);
        assert!(!result.contains("token123"));
        assert!(!result.contains("secret456"));
        assert!(!result.contains("keyvalue789"));
    }

    #[test]
    fn test_password_secret_token_patterns() {
        let text = "password=mypass123 and secret=topsecret and token=abc123";
        let result = redact(text);
        assert!(!result.contains("mypass123"));
        assert!(!result.contains("topsecret"));
        assert!(!result.contains("abc123"));
    }
}
