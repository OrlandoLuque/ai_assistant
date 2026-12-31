//! MCP v2 OAuth 2.1 + PKCE + Dynamic Client Registration.

use crate::http_client::{HttpClient, HttpRequest, UreqClient};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// SHA-256 and base64url helpers (private to this module)
// ---------------------------------------------------------------------------

/// SHA-256 hash (FIPS 180-4). Returns 32-byte digest.
///
/// Delegates to [`crate::sha256::sha256`] (N141), which is `sha2`.
///
/// Two sentences stood here until V505 and both were false, next to the line
/// that contradicts them: «Pure-Rust implementation so we do not require the
/// `sha2` crate (which is only available behind the `distributed-network`
/// feature flag)». It is not an implementation, it is a delegation; and
/// `sha2` has been an **unconditional** dependency since V404, measured there
/// at one added crate and 0.57 s of compile time. A reason to avoid a
/// dependency, kept after the dependency arrived, is how the next person
/// re-derives a constraint that no longer exists.
///
/// PKCE's `S256` challenge is a SHA-256, so this is the same function the rest
/// of the crate uses and not a protocol-specific variant.
pub(crate) fn sha256_hash(data: &[u8]) -> [u8; 32] {
    crate::sha256::sha256(data)
}

/// Base64url-encode (RFC 4648 section 5) without padding.
pub(crate) fn base64url_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(ALPHABET[((triple >> 18) & 0x3F) as usize] as char);
        out.push(ALPHABET[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(triple & 0x3F) as usize] as char);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// MCP v2 OAuth configuration (simplified for the v2 flow with PKCE).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct McpV2OAuthConfig {
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    pub client_id: Option<String>,
    pub client_secret: Option<String>,
    pub scopes: Vec<String>,
    pub redirect_uri: String,
}

impl McpV2OAuthConfig {
    /// Create a new MCP v2 OAuth config with the given client credentials.
    pub fn new(client_id: impl Into<String>, client_secret: impl Into<String>) -> Self {
        Self {
            authorization_endpoint: String::new(),
            token_endpoint: String::new(),
            client_id: Some(client_id.into()),
            client_secret: Some(client_secret.into()),
            scopes: Vec::new(),
            redirect_uri: String::new(),
        }
    }
}

/// OAuth 2.1 token with expiry tracking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OAuthToken {
    pub access_token: String,
    pub token_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// PKCE challenge (RFC 7636) with S256 method.
#[derive(Debug, Clone)]
pub struct PkceChallenge {
    pub verifier: String,
    pub challenge: String,
    pub method: String,
}

impl PkceChallenge {
    /// Generate a PKCE challenge pair.
    ///
    /// The verifier is a 43-character random base64url string (matching the
    /// RFC 7636 minimum of 43 characters). The challenge is the base64url-
    /// encoded SHA-256 hash of the verifier.
    pub fn generate() -> Self {
        // Generate a pseudo-random verifier combining multiple entropy sources:
        // system time (nanosecond precision), process ID, and thread ID hash.
        // Not a true CSPRNG but avoids adding a `rand` dependency while providing
        // substantially better entropy than time-only seeding.
        let time_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let pid = std::process::id() as u128;
        let thread_id = {
            let tid = format!("{:?}", std::thread::current().id());
            let mut h: u128 = 0xcbf29ce484222325;
            for b in tid.bytes() {
                h ^= b as u128;
                h = h.wrapping_mul(0x100000001b3);
            }
            h
        };
        let seed = time_ns ^ (pid << 64) ^ thread_id;

        // Use two LCG streams seeded differently for 48 bytes of pseudo-random data.
        // 48 bytes -> 64 base64url chars, well within RFC 7636's 43-128 range.
        let mut state_a = seed as u64;
        let mut state_b = (seed >> 64) as u64 ^ 0xa5a5a5a5a5a5a5a5;
        let mut raw = Vec::with_capacity(48);
        for i in 0..48 {
            if i % 2 == 0 {
                state_a = state_a
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                raw.push((state_a >> 33) as u8);
            } else {
                state_b = state_b
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(7046029254386353131);
                raw.push((state_b >> 33) as u8);
            }
        }
        let verifier = base64url_encode(&raw);

        // S256: challenge = BASE64URL(SHA256(ASCII(verifier)))
        let hash = sha256_hash(verifier.as_bytes());
        let challenge = base64url_encode(&hash);

        Self {
            verifier,
            challenge,
            method: "S256".to_string(),
        }
    }

    /// Create a PKCE challenge from a known verifier (useful for testing).
    pub fn from_verifier(verifier: &str) -> Self {
        let hash = sha256_hash(verifier.as_bytes());
        let challenge = base64url_encode(&hash);
        Self {
            verifier: verifier.to_string(),
            challenge,
            method: "S256".to_string(),
        }
    }
}

/// OAuth 2.1 token manager for MCP v2.
pub struct OAuthTokenManager {
    config: McpV2OAuthConfig,
    current_token: Option<OAuthToken>,
}

impl OAuthTokenManager {
    pub fn new(config: McpV2OAuthConfig) -> Self {
        Self {
            config,
            current_token: None,
        }
    }

    /// Build the authorization URL with PKCE parameters.
    ///
    /// Returns `(url, pkce_challenge)`.
    pub fn get_authorization_url(&self) -> (String, PkceChallenge) {
        let pkce = PkceChallenge::generate();
        let scope_str = self.config.scopes.join(" ");

        let mut url = format!(
            "{}?response_type=code&redirect_uri={}&scope={}&code_challenge={}&code_challenge_method={}",
            self.config.authorization_endpoint,
            urlencoding::encode(&self.config.redirect_uri),
            urlencoding::encode(&scope_str),
            urlencoding::encode(&pkce.challenge),
            urlencoding::encode(&pkce.method),
        );

        if let Some(ref client_id) = self.config.client_id {
            url.push_str(&format!("&client_id={}", urlencoding::encode(client_id)));
        }

        (url, pkce)
    }

    /// Exchange an authorization code for a token.
    ///
    /// An HTTP POST to the token endpoint. A server that cannot be reached or
    /// answers with an error is an error here: no token is ever made up.
    pub fn exchange_code(
        &mut self,
        code: &str,
        pkce: &PkceChallenge,
    ) -> Result<OAuthToken, String> {
        if code.is_empty() {
            return Err("Authorization code is empty".to_string());
        }
        if pkce.verifier.is_empty() {
            return Err("PKCE verifier is empty".to_string());
        }

        // Try real HTTP first.
        let body = serde_json::json!({
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.config.redirect_uri,
            "client_id": self.config.client_id,
            "code_verifier": pkce.verifier
        });

        match ureq::post(&self.config.token_endpoint)
            .header("Content-Type", "application/json")
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(30)))
            .build()
            .send_json(&body)
        {
            Ok(mut resp) => {
                let json_str = resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| format!("Failed to read token response: {}", e))?;
                let json: serde_json::Value = serde_json::from_str(&json_str)
                    .map_err(|e| format!("Failed to parse token response: {}", e))?;
                let token = Self::parse_token_response(&json, &self.config.scopes.join(" "))?;
                self.current_token = Some(token.clone());
                Ok(token)
            }
            Err(e) => {
                // SECURITY: never fabricate a token on a network/transport
                // failure — that would hand out a fake Bearer credential to
                // the caller. Fail closed and surface the error instead.
                Err(format!(
                    "OAuth token endpoint unreachable, refusing to fabricate a token: {}",
                    e
                ))
            }
        }
    }

    /// Refresh the current token.
    ///
    /// An HTTP POST to the token endpoint with `grant_type=refresh_token`. An
    /// unreachable server is an error: no token is ever made up.
    pub fn refresh_token(&mut self) -> Result<OAuthToken, String> {
        let refresh = self
            .current_token
            .as_ref()
            .and_then(|t| t.refresh_token.clone())
            .ok_or_else(|| "No refresh token available".to_string())?;

        let scope = self.current_token.as_ref().and_then(|t| t.scope.clone());

        // Try real HTTP first.
        let body = serde_json::json!({
            "grant_type": "refresh_token",
            "refresh_token": refresh,
            "client_id": self.config.client_id
        });

        match ureq::post(&self.config.token_endpoint)
            .header("Content-Type", "application/json")
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(30)))
            .build()
            .send_json(&body)
        {
            Ok(mut resp) => {
                let json_str = resp
                    .body_mut()
                    .read_to_string()
                    .map_err(|e| format!("Failed to read refresh response: {}", e))?;
                let json: serde_json::Value = serde_json::from_str(&json_str)
                    .map_err(|e| format!("Failed to parse refresh response: {}", e))?;
                let scope_str = scope.unwrap_or_default();
                let token = Self::parse_token_response(&json, &scope_str)?;
                self.current_token = Some(token.clone());
                Ok(token)
            }
            Err(e) => {
                // SECURITY: fail closed instead of fabricating a refreshed token.
                let _ = (&refresh, &scope);
                Err(format!(
                    "OAuth refresh endpoint unreachable, refusing to fabricate a token: {}",
                    e
                ))
            }
        }
    }

    /// Parse an OAuth token endpoint JSON response into an `OAuthToken`.
    fn parse_token_response(
        json: &serde_json::Value,
        default_scope: &str,
    ) -> Result<OAuthToken, String> {
        let access_token = json["access_token"]
            .as_str()
            .ok_or_else(|| "Missing access_token in response".to_string())?
            .to_string();
        let token_type = json["token_type"].as_str().unwrap_or("Bearer").to_string();
        let expires_in = json["expires_in"].as_u64();
        let expires_at =
            expires_in.map(|secs| chrono::Utc::now() + chrono::Duration::seconds(secs as i64));
        let refresh_token = json["refresh_token"].as_str().map(|s| s.to_string());
        let scope = json["scope"].as_str().map(|s| s.to_string()).or_else(|| {
            if default_scope.is_empty() {
                None
            } else {
                Some(default_scope.to_string())
            }
        });

        Ok(OAuthToken {
            access_token,
            token_type,
            expires_at,
            refresh_token,
            scope,
        })
    }

    /// Check if the current token is expired.
    pub fn is_token_expired(&self) -> bool {
        match &self.current_token {
            None => true,
            Some(token) => match token.expires_at {
                Some(expires) => chrono::Utc::now() >= expires,
                None => false, // No expiry = never expires
            },
        }
    }

    /// Get the current token if valid, or try to refresh if expired.
    pub fn get_valid_token(&mut self) -> Result<&OAuthToken, String> {
        if self.current_token.is_none() {
            return Err("No token available -- authorization required".to_string());
        }

        if self.is_token_expired() {
            // Try to refresh
            self.refresh_token()?;
        }

        self.current_token
            .as_ref()
            .ok_or_else(|| "Token unavailable after refresh".to_string())
    }

    /// Get a reference to the config.
    pub fn config(&self) -> &McpV2OAuthConfig {
        &self.config
    }

    /// Get the current token without refresh.
    pub fn current_token(&self) -> Option<&OAuthToken> {
        self.current_token.as_ref()
    }

    /// Manually set a token (e.g. after external exchange).
    pub fn set_token(&mut self, token: OAuthToken) {
        self.current_token = Some(token);
    }
}

/// OAuth 2.1 Authorization Server Metadata (RFC 8414).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthorizationServerMetadata {
    pub issuer: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub registration_endpoint: Option<String>,
    #[serde(default)]
    pub scopes_supported: Vec<String>,
}

impl AuthorizationServerMetadata {
    /// Discover metadata from `/.well-known/oauth-authorization-server`.
    ///
    /// A `404` means the server publishes no metadata, and then the MCP
    /// specification names the paths to use: `/authorize`, `/token` and
    /// `/register` under `base_url`. Anything else that is not the document
    /// --- no connection, another status, a document without its endpoints or
    /// issued by somebody else --- is an error.
    ///
    /// Until V586 every failure gave those paths and a list of scopes nobody
    /// had published, so a server that was down looked discovered.
    pub fn discover(base_url: &str) -> Result<Self, String> {
        Self::discover_with(&UreqClient, base_url)
    }

    /// [`discover`](Self::discover) through the HTTP client you hand in.
    pub fn discover_with(client: &dyn HttpClient, base_url: &str) -> Result<Self, String> {
        let base = base_url.trim_end_matches('/');
        let request = HttpRequest::get(format!("{base}/.well-known/oauth-authorization-server"))
            .timeout(std::time::Duration::from_secs(15));
        let response = client
            .send(&request)
            .map_err(|e| format!("OAuth discovery at {base} failed: {e:#}"))?;
        if response.status == 404 {
            return Ok(Self {
                issuer: base.to_string(),
                authorization_endpoint: format!("{base}/authorize"),
                token_endpoint: format!("{base}/token"),
                registration_endpoint: Some(format!("{base}/register")),
                scopes_supported: Vec::new(),
            });
        }
        response
            .error_for_status()
            .map_err(|e| format!("OAuth discovery at {base} failed: {e:#}"))?;
        let metadata: Self = serde_json::from_slice(&response.body)
            .map_err(|e| format!("OAuth metadata of {base} is not valid: {e}"))?;
        // RFC 8414, section 3.3: metadata that names another issuer must not be
        // used. Accepting it would send the user's code to somebody else.
        if metadata.issuer.trim_end_matches('/') != base {
            return Err(format!(
                "OAuth metadata of {base} says it was issued by {}",
                metadata.issuer
            ));
        }
        Ok(metadata)
    }
}

/// Dynamic Client Registration (RFC 7591).
pub struct DynamicClientRegistration;

impl DynamicClientRegistration {
    /// Register a client dynamically at the given registration endpoint.
    ///
    /// Returns `(client_id, Option<client_secret>)`, as the server gave them.
    ///
    /// Until V586 this sent nothing and returned `dyn-client-<name>` and
    /// `dyn-secret-<name>`, which no server knew.
    pub fn register(
        registration_endpoint: &str,
        client_name: &str,
        redirect_uris: &[String],
    ) -> Result<(String, Option<String>), String> {
        Self::register_with(
            &UreqClient,
            registration_endpoint,
            client_name,
            redirect_uris,
        )
    }

    /// [`register`](Self::register) through the HTTP client you hand in.
    pub fn register_with(
        client: &dyn HttpClient,
        registration_endpoint: &str,
        client_name: &str,
        redirect_uris: &[String],
    ) -> Result<(String, Option<String>), String> {
        if registration_endpoint.is_empty() {
            return Err("Registration endpoint is empty".to_string());
        }
        if client_name.is_empty() {
            return Err("Client name is empty".to_string());
        }
        if redirect_uris.is_empty() {
            return Err("At least one redirect URI is required".to_string());
        }

        let body = serde_json::json!({
            "client_name": client_name,
            "redirect_uris": redirect_uris,
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
        });
        let request = HttpRequest::post_json(registration_endpoint, &body)
            .map_err(|e| format!("Client registration failed: {e:#}"))?
            .timeout(std::time::Duration::from_secs(30));
        let response = client
            .send(&request)
            .map_err(|e| format!("Client registration failed: {e:#}"))?;
        response
            .error_for_status()
            .map_err(|e| format!("Client registration was refused: {e:#}"))?;
        let json = response
            .json()
            .map_err(|e| format!("The registration answer is not valid: {e:#}"))?;
        let client_id = json["client_id"]
            .as_str()
            .ok_or("The registration answer has no client_id")?;
        let client_secret = json["client_secret"].as_str().map(str::to_string);
        Ok((client_id.to_string(), client_secret))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // -----------------------------------------------------------------------
    // Helper: create a default test config
    // -----------------------------------------------------------------------
    fn test_config() -> McpV2OAuthConfig {
        McpV2OAuthConfig {
            authorization_endpoint: "https://auth.example.com/authorize".to_string(),
            token_endpoint: "https://auth.example.com/token".to_string(),
            client_id: Some("test-client-id".to_string()),
            client_secret: Some("test-client-secret".to_string()),
            scopes: vec!["mcp:tools".to_string(), "mcp:resources".to_string()],
            redirect_uri: "http://localhost:8080/callback".to_string(),
        }
    }

    // =======================================================================
    // SHA-256 + Base64url (4 tests)
    // =======================================================================

    #[test]
    fn test_sha256_known_vector() {
        // SHA-256 of empty string
        let empty_hash = sha256_hash(b"");
        let expected_empty: [u8; 32] = [
            0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
            0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
            0x78, 0x52, 0xb8, 0x55,
        ];
        assert_eq!(
            empty_hash, expected_empty,
            "SHA-256 of empty string mismatch"
        );

        // SHA-256 of "abc"
        let abc_hash = sha256_hash(b"abc");
        let expected_abc: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(abc_hash, expected_abc, "SHA-256 of 'abc' mismatch");
    }

    #[test]
    fn test_sha256_deterministic() {
        let input = b"deterministic test input";
        let hash1 = sha256_hash(input);
        let hash2 = sha256_hash(input);
        assert_eq!(hash1, hash2, "SHA-256 must be deterministic");
    }

    #[test]
    fn test_base64url_encode_known() {
        // Base64url of [0x00, 0x01, 0x02] = "AAEC"
        let result = base64url_encode(&[0x00, 0x01, 0x02]);
        assert_eq!(result, "AAEC");

        // Base64url of "Hello" (0x48 0x65 0x6c 0x6c 0x6f) = "SGVsbG8"
        let result2 = base64url_encode(b"Hello");
        assert_eq!(result2, "SGVsbG8");

        // Verify no padding characters are present
        assert!(!result.contains('='), "base64url must not contain padding");
        assert!(!result2.contains('='), "base64url must not contain padding");

        // Verify no standard base64 characters (+, /) are used
        assert!(!result2.contains('+'), "base64url must not contain '+'");
        assert!(!result2.contains('/'), "base64url must not contain '/'");
    }

    #[test]
    fn test_base64url_encode_empty() {
        let result = base64url_encode(&[]);
        assert_eq!(result, "", "base64url of empty input must be empty string");
    }

    // =======================================================================
    // PKCE (4 tests)
    // =======================================================================

    #[test]
    fn test_pkce_generate() {
        let pkce = PkceChallenge::generate();
        assert!(
            pkce.verifier.len() >= 43,
            "PKCE verifier must be at least 43 chars (RFC 7636), got {}",
            pkce.verifier.len()
        );
        assert_eq!(pkce.method, "S256", "PKCE method must be S256");
        assert!(
            !pkce.challenge.is_empty(),
            "PKCE challenge must be non-empty"
        );
    }

    #[test]
    fn test_pkce_generate_unique() {
        let pkce1 = PkceChallenge::generate();
        // Small sleep to ensure different time-based seed.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let pkce2 = PkceChallenge::generate();
        assert_ne!(
            pkce1.verifier, pkce2.verifier,
            "Two generated PKCE verifiers must be different"
        );
    }

    #[test]
    fn test_pkce_from_verifier() {
        let verifier = "test_verifier_string";
        let pkce = PkceChallenge::from_verifier(verifier);

        assert_eq!(pkce.verifier, verifier);
        assert_eq!(pkce.method, "S256");
        assert!(!pkce.challenge.is_empty());

        // The challenge must be base64url(sha256(verifier))
        let expected = base64url_encode(&sha256_hash(verifier.as_bytes()));
        assert_eq!(pkce.challenge, expected);
    }

    #[test]
    fn test_pkce_challenge_is_sha256_of_verifier() {
        // Use a different verifier to independently verify the relationship
        let verifier = "another_test_verifier_1234567890abcdefghijklm";
        let pkce = PkceChallenge::from_verifier(verifier);

        let hash = sha256_hash(verifier.as_bytes());
        let expected_challenge = base64url_encode(&hash);

        assert_eq!(
            pkce.challenge, expected_challenge,
            "PKCE challenge must equal base64url(sha256(verifier))"
        );
    }

    // =======================================================================
    // OAuthConfig (2 tests)
    // =======================================================================

    #[test]
    fn test_oauth_config_creation() {
        let config = McpV2OAuthConfig {
            authorization_endpoint: "https://auth.example.com/authorize".to_string(),
            token_endpoint: "https://auth.example.com/token".to_string(),
            client_id: Some("my-client".to_string()),
            client_secret: Some("my-secret".to_string()),
            scopes: vec!["openid".to_string(), "profile".to_string()],
            redirect_uri: "http://localhost:3000/cb".to_string(),
        };

        assert_eq!(
            config.authorization_endpoint,
            "https://auth.example.com/authorize"
        );
        assert_eq!(config.token_endpoint, "https://auth.example.com/token");
        assert_eq!(config.client_id, Some("my-client".to_string()));
        assert_eq!(config.client_secret, Some("my-secret".to_string()));
        assert_eq!(config.scopes, vec!["openid", "profile"]);
        assert_eq!(config.redirect_uri, "http://localhost:3000/cb");
    }

    #[test]
    fn test_oauth_config_serialization() {
        let config = test_config();

        // Serialize to JSON
        let json = serde_json::to_string(&config).expect("Failed to serialize McpV2OAuthConfig");

        // Deserialize back
        let deserialized: McpV2OAuthConfig =
            serde_json::from_str(&json).expect("Failed to deserialize McpV2OAuthConfig");

        assert_eq!(
            config.authorization_endpoint,
            deserialized.authorization_endpoint
        );
        assert_eq!(config.token_endpoint, deserialized.token_endpoint);
        assert_eq!(config.client_id, deserialized.client_id);
        assert_eq!(config.client_secret, deserialized.client_secret);
        assert_eq!(config.scopes, deserialized.scopes);
        assert_eq!(config.redirect_uri, deserialized.redirect_uri);
    }

    // =======================================================================
    // OAuthTokenManager (5 tests)
    // =======================================================================

    #[test]
    fn test_token_manager_new() {
        let config = test_config();
        let manager = OAuthTokenManager::new(config);
        assert!(
            manager.current_token().is_none(),
            "New token manager must have no current token"
        );
    }

    #[test]
    fn test_get_authorization_url() {
        let config = test_config();
        let manager = OAuthTokenManager::new(config);
        let (url, pkce) = manager.get_authorization_url();

        // URL must contain required OAuth parameters
        assert!(
            url.contains("response_type=code"),
            "URL must contain response_type=code"
        );
        assert!(
            url.contains("code_challenge="),
            "URL must contain code_challenge"
        );
        assert!(
            url.contains("code_challenge_method=S256"),
            "URL must contain code_challenge_method=S256"
        );
        assert!(
            url.contains("redirect_uri="),
            "URL must contain redirect_uri"
        );
        assert!(
            url.contains("client_id=test-client-id"),
            "URL must contain client_id"
        );

        // The URL must start with the configured authorization endpoint
        assert!(
            url.starts_with("https://auth.example.com/authorize?"),
            "URL must start with authorization endpoint"
        );

        // The PKCE challenge in the URL must match the returned challenge
        assert!(
            url.contains(&pkce.challenge),
            "URL must contain the PKCE challenge value"
        );
    }

    #[test]
    fn test_exchange_code() {
        let config = test_config();
        let mut manager = OAuthTokenManager::new(config);
        let pkce = PkceChallenge::from_verifier("test_verifier_for_exchange_code");

        // The test token endpoint is unreachable. Post-fix, exchange_code MUST
        // fail closed (return Err) rather than fabricate a fake Bearer token.
        let result = manager.exchange_code("test-auth-code", &pkce);
        assert!(
            result.is_err(),
            "exchange_code must fail closed when the token endpoint is unreachable, not fabricate a token"
        );

        // Nothing should have been stored.
        assert!(manager.current_token().is_none());
    }

    #[test]
    fn test_refresh_token() {
        let config = test_config();
        let mut manager = OAuthTokenManager::new(config);

        // Set a token with a refresh_token
        let token = OAuthToken {
            access_token: "old-access".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: Some(chrono::Utc::now() - chrono::Duration::hours(1)),
            refresh_token: Some("my-refresh-token".to_string()),
            scope: Some("mcp:tools".to_string()),
        };
        manager.set_token(token);

        // Unreachable refresh endpoint: refresh MUST fail closed rather than
        // fabricate a refreshed token.
        let result = manager.refresh_token();
        assert!(
            result.is_err(),
            "refresh_token must fail closed when the refresh endpoint is unreachable, not fabricate a token"
        );

        // Refreshing without a refresh token should fail
        let mut manager2 = OAuthTokenManager::new(test_config());
        manager2.set_token(OAuthToken {
            access_token: "no-refresh".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: None,
            refresh_token: None,
            scope: None,
        });
        let result2 = manager2.refresh_token();
        assert!(
            result2.is_err(),
            "refresh_token without refresh token must fail"
        );
    }

    #[test]
    fn test_is_token_expired() {
        let config = test_config();
        let mut manager = OAuthTokenManager::new(config);

        // No token -> expired
        assert!(
            manager.is_token_expired(),
            "No token should be treated as expired"
        );

        // Token with future expiry -> not expired
        let future_token = OAuthToken {
            access_token: "future".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(1)),
            refresh_token: None,
            scope: None,
        };
        manager.set_token(future_token);
        assert!(
            !manager.is_token_expired(),
            "Future token should not be expired"
        );

        // Token with past expiry -> expired
        let past_token = OAuthToken {
            access_token: "past".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: Some(chrono::Utc::now() - chrono::Duration::hours(1)),
            refresh_token: None,
            scope: None,
        };
        manager.set_token(past_token);
        assert!(manager.is_token_expired(), "Past token should be expired");

        // Token with no expiry -> never expires
        let no_expiry_token = OAuthToken {
            access_token: "no-expiry".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: None,
            refresh_token: None,
            scope: None,
        };
        manager.set_token(no_expiry_token);
        assert!(
            !manager.is_token_expired(),
            "Token with no expires_at should not be treated as expired"
        );
    }

    // =======================================================================
    // Token Management (2 tests)
    // =======================================================================

    #[test]
    fn test_set_and_get_token() {
        let config = test_config();
        let mut manager = OAuthTokenManager::new(config);

        // Initially no token
        assert!(manager.current_token().is_none());

        let token = OAuthToken {
            access_token: "my-access-token".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: Some(chrono::Utc::now() + chrono::Duration::hours(2)),
            refresh_token: Some("my-refresh".to_string()),
            scope: Some("mcp:tools mcp:resources".to_string()),
        };
        manager.set_token(token);

        let retrieved = manager
            .current_token()
            .expect("Token should be present after set_token");
        assert_eq!(retrieved.access_token, "my-access-token");
        assert_eq!(retrieved.token_type, "Bearer");
        assert_eq!(retrieved.refresh_token, Some("my-refresh".to_string()));
        assert_eq!(retrieved.scope, Some("mcp:tools mcp:resources".to_string()));
    }

    #[test]
    fn test_get_valid_token_refreshes_expired() {
        let config = test_config();
        let mut manager = OAuthTokenManager::new(config);

        // Set an expired token with a refresh_token
        let expired_token = OAuthToken {
            access_token: "expired-access".to_string(),
            token_type: "Bearer".to_string(),
            expires_at: Some(chrono::Utc::now() - chrono::Duration::hours(1)),
            refresh_token: Some("auto-refresh-token".to_string()),
            scope: Some("mcp:tools".to_string()),
        };
        manager.set_token(expired_token);

        // get_valid_token detects expiry and attempts a real refresh. With the
        // refresh endpoint unreachable it MUST fail closed (Err) rather than
        // hand back a fabricated token — so an expired token stays expired.
        let result = manager.get_valid_token();
        assert!(
            result.is_err(),
            "get_valid_token must fail closed when the refresh endpoint is unreachable"
        );
        assert!(
            manager.is_token_expired(),
            "The stored token must remain expired (no fabricated refresh)"
        );
    }

    // =======================================================================
    // AuthorizationServerMetadata + DynamicClientRegistration (2 tests)
    // =======================================================================

    use crate::http_client::{CannedHttpClient, FailingHttpClient};

    #[test]
    fn published_metadata_is_read_as_published() {
        let client = CannedHttpClient::new(
            200,
            r#"{"issuer":"https://as.test","authorization_endpoint":"https://as.test/a",
                "token_endpoint":"https://as.test/t","scopes_supported":["mcp:tools"]}"#,
        );
        let metadata = AuthorizationServerMetadata::discover_with(&client, "https://as.test/")
            .expect("published");
        assert_eq!(metadata.authorization_endpoint, "https://as.test/a");
        assert_eq!(metadata.registration_endpoint, None);
        assert_eq!(
            client.seen().url,
            "https://as.test/.well-known/oauth-authorization-server"
        );
    }

    #[test]
    fn only_a_404_means_use_the_default_paths() {
        let discover = |client: &dyn HttpClient| {
            AuthorizationServerMetadata::discover_with(client, "https://as.test")
        };
        let defaults = discover(&CannedHttpClient::new(404, "")).expect("the specification's");
        assert_eq!(defaults.token_endpoint, "https://as.test/token");
        assert!(defaults.scopes_supported.is_empty(), "nobody published any");

        // Down, broken, incomplete or somebody else's: until V586, all "discovered".
        assert!(discover(&FailingHttpClient).is_err());
        assert!(discover(&CannedHttpClient::new(500, "")).is_err());
        assert!(discover(&CannedHttpClient::new(
            200,
            r#"{"issuer":"https://as.test"}"#
        ))
        .is_err());
        let other = r#"{"issuer":"https://evil.test","authorization_endpoint":"https://evil.test/a",
                        "token_endpoint":"https://evil.test/t"}"#;
        let err = discover(&CannedHttpClient::new(200, other)).unwrap_err();
        assert!(err.contains("evil.test"), "{err}");
    }

    #[test]
    fn a_client_is_registered_by_the_server_and_not_here() {
        let uris = ["http://localhost:8080/callback".to_string()];
        let register = |client: &dyn HttpClient| {
            DynamicClientRegistration::register_with(client, "https://as.test/r", "my-app", &uris)
        };
        let client = CannedHttpClient::new(201, r#"{"client_id":"abc","client_secret":"s"}"#);
        assert_eq!(
            register(&client),
            Ok(("abc".to_string(), Some("s".to_string())))
        );
        let sent: serde_json::Value =
            serde_json::from_slice(client.seen().body.as_deref().expect("a body")).expect("json");
        assert_eq!(sent["client_name"], "my-app");
        assert_eq!(sent["redirect_uris"][0], uris[0]);

        assert!(register(&FailingHttpClient).is_err());
        assert!(register(&CannedHttpClient::new(400, "{}")).is_err());
        assert!(
            register(&CannedHttpClient::new(201, "{}")).is_err(),
            "no client_id"
        );
    }
}
