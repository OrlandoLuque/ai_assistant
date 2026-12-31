//! AWS Signature V4 authentication for Amazon Bedrock.
//!
//! Provides [`SigV4Params`], [`AwsCredentials`], [`SignedRequest`], and [`BedrockRequest`]
//! for signing HTTP requests using AWS SigV4 (via hmac + sha2), enabling access to
//! Claude-on-AWS and other foundation models through Amazon Bedrock.
//!
//! Gated behind the `aws-bedrock` feature flag.

#[cfg(feature = "aws-bedrock")]
use hmac::{Hmac, Mac};
#[cfg(feature = "aws-bedrock")]
use sha2::{Digest, Sha256};

use anyhow::{Context, Result};

// ============================================================================
// AWS Credentials
// ============================================================================

/// AWS credentials for Signature V4 signing.
#[derive(Clone)]
pub struct AwsCredentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

impl std::fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"<REDACTED>")
            .field(
                "session_token",
                &self.session_token.as_ref().map(|_| "<REDACTED>"),
            )
            .finish()
    }
}

impl AwsCredentials {
    pub fn new(access_key_id: String, secret_access_key: String) -> Self {
        Self {
            access_key_id,
            secret_access_key,
            session_token: None,
        }
    }

    pub fn with_session_token(mut self, token: String) -> Self {
        self.session_token = Some(token);
        self
    }

    /// Resolve credentials from environment variables.
    /// Checks AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and optionally AWS_SESSION_TOKEN.
    pub fn from_env() -> Result<Self> {
        let access_key = std::env::var("AWS_ACCESS_KEY_ID").context("AWS_ACCESS_KEY_ID not set")?;
        let secret_key =
            std::env::var("AWS_SECRET_ACCESS_KEY").context("AWS_SECRET_ACCESS_KEY not set")?;
        let session_token = std::env::var("AWS_SESSION_TOKEN").ok();
        Ok(Self {
            access_key_id: access_key,
            secret_access_key: secret_key,
            session_token,
        })
    }
}

// ============================================================================
// SigV4 Signing (behind feature flag)
// ============================================================================

/// A signed HTTP request ready to send.
#[derive(Debug, Clone)]
pub struct SignedRequest {
    pub url: String,
    pub method: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

/// Parameters for SigV4 signing.
#[derive(Debug, Clone)]
pub struct SigV4Params {
    pub method: String,
    pub url: String,
    pub region: String,
    pub service: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

#[cfg(feature = "aws-bedrock")]
pub fn sign_request(params: &SigV4Params, credentials: &AwsCredentials) -> Result<SignedRequest> {
    // Implementation of AWS Signature Version 4
    let now = chrono_free_now();
    let date_stamp = &now[..8]; // YYYYMMDD
    let amz_date = &now; // YYYYMMDD'T'HHMMSS'Z'

    // Parse URL to get host and path
    let (host, path, query) = parse_url(&params.url).map_err(|e| anyhow::anyhow!(e))?;

    // Step 1: Create canonical request
    let payload_hash = hex_sha256(&params.body);

    let mut headers_to_sign = params.headers.clone();
    headers_to_sign.push(("host".to_string(), host.clone()));
    headers_to_sign.push(("x-amz-date".to_string(), amz_date.to_string()));
    headers_to_sign.push(("x-amz-content-sha256".to_string(), payload_hash.clone()));
    if let Some(ref token) = credentials.session_token {
        headers_to_sign.push(("x-amz-security-token".to_string(), token.clone()));
    }

    // Sort headers by lowercase name
    headers_to_sign.sort_by_key(|h| h.0.to_lowercase());

    let canonical_headers: String = headers_to_sign
        .iter()
        .map(|(k, v)| format!("{}:{}\n", k.to_lowercase(), v.trim()))
        .collect();

    let signed_headers: String = headers_to_sign
        .iter()
        .map(|(k, _)| k.to_lowercase())
        .collect::<Vec<_>>()
        .join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        params.method,
        uri_encode_path(&path),
        query.as_deref().unwrap_or(""),
        canonical_headers,
        signed_headers,
        payload_hash,
    );

    // Step 2: Create string to sign
    let credential_scope = format!(
        "{}/{}/{}/aws4_request",
        date_stamp, params.region, params.service
    );
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{}\n{}\n{}",
        amz_date,
        credential_scope,
        hex_sha256(canonical_request.as_bytes()),
    );

    // Step 3: Calculate signature
    let signing_key = derive_signing_key(
        &credentials.secret_access_key,
        date_stamp,
        &params.region,
        &params.service,
    );
    let signature = hex_hmac_sha256(&signing_key, string_to_sign.as_bytes());

    // Step 4: Build Authorization header
    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders={}, Signature={}",
        credentials.access_key_id, credential_scope, signed_headers, signature,
    );

    let mut final_headers = headers_to_sign;
    final_headers.push(("authorization".to_string(), authorization));
    // Once: AWS joins the values of a repeated header, and that is not what was
    // signed.
    if !final_headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
    {
        final_headers.push(("content-type".to_string(), "application/json".to_string()));
    }

    Ok(SignedRequest {
        url: params.url.clone(),
        method: params.method.clone(),
        headers: final_headers,
        body: params.body.clone(),
    })
}

#[cfg(not(feature = "aws-bedrock"))]
pub fn sign_request(_params: &SigV4Params, _credentials: &AwsCredentials) -> Result<SignedRequest> {
    anyhow::bail!("AWS SigV4 signing requires the `aws-bedrock` feature flag")
}

// ============================================================================
// Bedrock API
// ============================================================================

/// Bedrock model request configuration.
#[derive(Debug, Clone)]
pub struct BedrockRequest {
    pub model_id: String,
    pub region: String,
    pub messages: Vec<BedrockMessage>,
    pub system_prompt: Option<String>,
    pub max_tokens: u32,
    pub temperature: f32,
}

#[derive(Debug, Clone)]
pub struct BedrockMessage {
    pub role: String,
    pub content: String,
}

/// Generate a response from AWS Bedrock.
///
/// Only Claude models: the request is written in their Messages format, and a
/// `model_id` of another family is an error.
#[cfg(feature = "aws-bedrock")]
pub fn generate_bedrock_response(
    request: &BedrockRequest,
    credentials: &AwsCredentials,
) -> Result<String> {
    generate_bedrock_response_with(&crate::http_client::UreqClient, request, credentials)
}

/// [`generate_bedrock_response`] through the HTTP client of your choice (V574).
///
/// Until V574 this function called `ureq` directly, with the API of ureq 2
/// (`.set`, `.timeout`, `.send_bytes`). The crate moved to ureq 3 and nothing
/// noticed: the `aws-bedrock` feature did not compile under any feature set,
/// and no CI job built it. It goes through the crate's [`HttpClient`] port now,
/// which is also what lets a test see the signed request without a network.
///
/// A status that is not 2xx is an error that carries the status and the start
/// of the body, as it was before.
///
/// [`HttpClient`]: crate::http_client::HttpClient
#[cfg(feature = "aws-bedrock")]
pub fn generate_bedrock_response_with(
    client: &dyn crate::http_client::HttpClient,
    request: &BedrockRequest,
    credentials: &AwsCredentials,
) -> Result<String> {
    let sampling = serde_json::json!({
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
    });
    ask_bedrock(client, request, sampling, credentials).map(|(text, _)| text)
}

/// The text of the answer, and whether it stopped at `max_tokens`. The limit and
/// the sampling go as `body` brings them, and not as `request` does.
#[cfg(feature = "aws-bedrock")]
fn ask_bedrock(
    client: &dyn crate::http_client::HttpClient,
    request: &BedrockRequest,
    mut body: serde_json::Value,
    credentials: &AwsCredentials,
) -> Result<(String, bool)> {
    if !request.model_id.contains("anthropic.") || request.model_id.contains('/') {
        anyhow::bail!(
            "Bedrock model '{}': only the identifiers of Claude models \
             (\"anthropic.claude-...\", with or without a region before) are supported",
            request.model_id
        );
    }
    let url = format!(
        "https://bedrock-runtime.{}.amazonaws.com/model/{}/invoke",
        request.region, request.model_id
    );

    // Build Anthropic Messages API format (used by Claude on Bedrock)
    let messages: Vec<serde_json::Value> = request
        .messages
        .iter()
        .map(|m| {
            serde_json::json!({
                "role": m.role,
                "content": m.content,
            })
        })
        .collect();

    body["anthropic_version"] = serde_json::json!("bedrock-2023-05-31");
    body["messages"] = serde_json::json!(messages);

    if let Some(ref system) = request.system_prompt {
        body["system"] = serde_json::json!(system);
    }

    let body_bytes = serde_json::to_vec(&body)?;

    let sig_params = SigV4Params {
        method: "POST".to_string(),
        url: url.clone(),
        region: request.region.clone(),
        service: "bedrock".to_string(),
        headers: vec![
            ("content-type".to_string(), "application/json".to_string()),
            ("accept".to_string(), "application/json".to_string()),
        ],
        body: body_bytes.clone(),
    };

    let signed = sign_request(&sig_params, credentials)?;

    let mut req = crate::http_client::HttpRequest::new(
        crate::http_client::HttpMethod::Post,
        signed.url.as_str(),
    )
    .body(signed.body.clone())
    .timeout(std::time::Duration::from_secs(120));
    for (key, value) in &signed.headers {
        req = req.header(key.as_str(), value.as_str());
    }

    let response = client.send(&req).context("Bedrock API request failed")?;
    // The port hands back a non-2xx as a response, not as an error.
    response
        .error_for_status()
        .context("Bedrock API returned an error")?;

    let json: serde_json::Value = response
        .json()
        .context("Failed to parse Bedrock response")?;

    let text: String = json
        .get("content")
        .and_then(|c| c.as_array())
        .into_iter()
        .flatten()
        .filter(|block| block.get("type").and_then(|t| t.as_str()) == Some("text"))
        .filter_map(|block| block.get("text").and_then(|t| t.as_str()))
        .collect();
    if text.is_empty() {
        anyhow::bail!("Unexpected Bedrock response format");
    }
    let cut = json.get("stop_reason").and_then(|r| r.as_str()) == Some("max_tokens");
    Ok((text, cut))
}

#[cfg(not(feature = "aws-bedrock"))]
pub fn generate_bedrock_response(
    _request: &BedrockRequest,
    _credentials: &AwsCredentials,
) -> Result<String> {
    anyhow::bail!("AWS Bedrock requires the `aws-bedrock` feature flag")
}

#[cfg(not(feature = "aws-bedrock"))]
fn ask_bedrock(
    _client: &dyn crate::http_client::HttpClient,
    _request: &BedrockRequest,
    _body: serde_json::Value,
    _credentials: &AwsCredentials,
) -> Result<(String, bool)> {
    anyhow::bail!("AWS Bedrock requires the `aws-bedrock` feature flag")
}

/// Most tokens [`BedrockProvider`] asks for in one answer.
const BEDROCK_MAX_TOKENS: u32 = 4096;

/// Claude on AWS Bedrock, as the model of an assistant.
///
/// With `AiProvider::Bedrock` in its configuration an [`AiAssistant`] uses this
/// one by itself, with the credentials of the environment (`AWS_ACCESS_KEY_ID`,
/// `AWS_SECRET_ACCESS_KEY` and, if there is one, `AWS_SESSION_TOKEN`). Build it
/// yourself to give it others, and hand it over with `set_llm_provider`.
///
/// Bedrock answers here all at once: the streaming methods give one `Complete`.
/// Images are not sent, and a conversation that has any is an error.
///
/// [`AiAssistant`]: crate::AiAssistant
pub struct BedrockProvider {
    config: crate::config::AiConfig,
    credentials: Option<AwsCredentials>,
    client: std::sync::Arc<dyn crate::http_client::HttpClient>,
}

impl BedrockProvider {
    /// Ask the model and region of `config`, with the credentials of the
    /// environment.
    pub fn new(config: crate::config::AiConfig) -> Self {
        Self {
            config,
            credentials: None,
            client: std::sync::Arc::new(crate::http_client::UreqClient),
        }
    }

    /// Sign with these credentials and not with those of the environment.
    pub fn with_credentials(mut self, credentials: AwsCredentials) -> Self {
        self.credentials = Some(credentials);
        self
    }

    /// Send through this HTTP client.
    pub fn with_http_client(
        mut self,
        client: std::sync::Arc<dyn crate::http_client::HttpClient>,
    ) -> Self {
        self.client = client;
        self
    }

    fn ask(
        &self,
        conversation: &[crate::messages::ChatMessage],
        system_prompt: &str,
    ) -> Result<(String, bool)> {
        if cfg!(not(feature = "aws-bedrock")) {
            anyhow::bail!("AWS Bedrock requires the `aws-bedrock` feature flag");
        }
        let crate::config::AiProvider::Bedrock { region } = &self.config.provider else {
            anyhow::bail!("{} is not AWS Bedrock", self.config.provider.display_name());
        };
        #[cfg(feature = "vision")]
        if conversation.iter().any(|m| m.has_images()) {
            anyhow::bail!("AWS Bedrock does not support vision here: the images were not sent");
        }
        // Claude takes the system text apart from the turns.
        let (system, turns): (Vec<_>, Vec<_>) =
            conversation.iter().partition(|m| m.role == "system");
        let system: Vec<&str> = std::iter::once(system_prompt)
            .chain(system.iter().map(|m| m.content.as_str()))
            .filter(|text| !text.trim().is_empty())
            .collect();
        let request = BedrockRequest {
            model_id: self.config.selected_model.clone(),
            region: region.clone(),
            messages: turns
                .iter()
                .map(|m| BedrockMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                })
                .collect(),
            system_prompt: (!system.is_empty()).then(|| system.join("\n\n")),
            max_tokens: self.config.max_reply_tokens.unwrap_or(BEDROCK_MAX_TOKENS),
            temperature: self.config.temperature,
        };
        let from_env;
        let credentials = match &self.credentials {
            Some(given) => given,
            None => {
                from_env = AwsCredentials::from_env().context(
                    "AWS Bedrock signs with the two keys of an AWS account, from the \
                     environment; `api_key` is not used",
                )?;
                &from_env
            }
        };
        let mut sampling = serde_json::json!({});
        crate::providers::apply_claude_options(&mut sampling, &self.config);
        ask_bedrock(self.client.as_ref(), &request, sampling, credentials)
    }
}

impl crate::llm_provider::LlmProvider for BedrockProvider {
    fn generate(
        &self,
        conversation: &[crate::messages::ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        self.ask(conversation, system_prompt).map(|(text, _)| text)
    }

    fn generate_streaming(
        &self,
        conversation: &[crate::messages::ChatMessage],
        system_prompt: &str,
        tx: &std::sync::mpsc::Sender<crate::messages::AiResponse>,
    ) -> Result<()> {
        use crate::messages::AiResponse;
        let (text, cut) = self.ask(conversation, system_prompt)?;
        if cut {
            let _ = tx.send(AiResponse::CutAtLimit);
        }
        let _ = tx.send(AiResponse::Complete(text));
        Ok(())
    }

    fn generate_streaming_cancellable(
        &self,
        conversation: &[crate::messages::ChatMessage],
        system_prompt: &str,
        tx: &std::sync::mpsc::Sender<crate::messages::AiResponse>,
        cancel_token: &crate::conversation_control::CancellationToken,
    ) -> Result<()> {
        if cancel_token.is_cancelled() {
            let _ = tx.send(crate::messages::AiResponse::Cancelled(String::new()));
            return Ok(());
        }
        self.generate_streaming(conversation, system_prompt, tx)
    }

    fn backend_name(&self) -> &'static str {
        "bedrock"
    }
}

/// Known Bedrock model IDs that this crate can ask: those of Claude.
pub fn fetch_bedrock_models() -> Vec<String> {
    vec![
        "anthropic.claude-3-5-sonnet-20241022-v2:0".to_string(),
        "anthropic.claude-3-5-haiku-20241022-v1:0".to_string(),
        "anthropic.claude-3-opus-20240229-v1:0".to_string(),
    ]
}

// ============================================================================
// Helper functions
// ============================================================================

#[cfg(feature = "aws-bedrock")]
fn hex_sha256(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex_encode(&hasher.finalize())
}

#[cfg(feature = "aws-bedrock")]
type HmacSha256 = Hmac<Sha256>;

#[cfg(feature = "aws-bedrock")]
fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC can take key of any size");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

#[cfg(feature = "aws-bedrock")]
fn hex_hmac_sha256(key: &[u8], data: &[u8]) -> String {
    hex_encode(&hmac_sha256(key, data))
}

#[cfg(feature = "aws-bedrock")]
fn derive_signing_key(secret: &str, date_stamp: &str, region: &str, service: &str) -> Vec<u8> {
    let k_date = hmac_sha256(format!("AWS4{}", secret).as_bytes(), date_stamp.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    hmac_sha256(&k_service, b"aws4_request")
}

#[cfg(any(feature = "aws-bedrock", test))]
fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

// ============================================================================
// Tests
// ============================================================================

// SigV4 helpers used by `sign_request` (aws-bedrock) and the tests.
// Previously mislocated inside `mod tests`, which broke compilation under
// `--features aws-bedrock` (E0425: cannot find function ...).
#[cfg(any(feature = "aws-bedrock", test))]
fn chrono_free_now() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs();
    let secs_in_day = total_secs % 86400;
    let days = total_secs / 86400;
    let hours = secs_in_day / 3600;
    let minutes = (secs_in_day % 3600) / 60;
    let seconds = secs_in_day % 60;
    let (y, m, d) = days_to_ymd(days);
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}Z",
        y, m, d, hours, minutes, seconds
    )
}

#[cfg(any(feature = "aws-bedrock", test))]
fn days_to_ymd(mut days: u64) -> (u64, u64, u64) {
    // Civil calendar algorithm from Howard Hinnant
    days += 719468;
    let era = days / 146097;
    let doe = days - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

#[cfg(any(feature = "aws-bedrock", test))]
fn parse_url(url: &str) -> std::result::Result<(String, String, Option<String>), String> {
    let stripped = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .ok_or_else(|| "URL must start with http(s)://".to_string())?;
    let (host, rest) = stripped.split_once('/').unwrap_or((stripped, ""));
    let (path, query) = if let Some((p, q)) = rest.split_once('?') {
        (format!("/{}", p), Some(q.to_string()))
    } else if rest.is_empty() {
        ("/".to_string(), None)
    } else {
        (format!("/{}", rest), None)
    };
    Ok((host.to_string(), path, query))
}

#[cfg(any(feature = "aws-bedrock", test))]
fn uri_encode_path(path: &str) -> String {
    path.split('/')
        .map(|segment| {
            segment
                .bytes()
                .map(|b| {
                    if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.' || b == b'~'
                    {
                        (b as char).to_string()
                    } else {
                        format!("%{:02X}", b)
                    }
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aws_credentials_new() {
        let creds = AwsCredentials::new("AKIAEXAMPLE".to_string(), "wJalrXUtnFEMI".to_string());
        assert_eq!(creds.access_key_id, "AKIAEXAMPLE");
        assert_eq!(creds.secret_access_key, "wJalrXUtnFEMI");
        assert!(creds.session_token.is_none());
    }

    #[test]
    fn test_aws_credentials_with_session_token() {
        let creds = AwsCredentials::new("AKIAEXAMPLE".to_string(), "secret".to_string())
            .with_session_token("token123".to_string());
        assert_eq!(creds.session_token.as_deref(), Some("token123"));
    }

    #[test]
    fn test_hex_encode() {
        assert_eq!(hex_encode(&[0x00, 0xff, 0x0a, 0xbc]), "00ff0abc");
        assert_eq!(hex_encode(&[]), "");
        assert_eq!(hex_encode(&[0x48, 0x65, 0x6c, 0x6c, 0x6f]), "48656c6c6f");
    }

    #[test]
    fn test_chrono_free_now_format() {
        let ts = chrono_free_now();
        // Should be in format YYYYMMDDTHHMMSSZ
        assert_eq!(ts.len(), 16);
        assert!(ts.ends_with('Z'));
        assert_eq!(&ts[8..9], "T");
        // Year should be reasonable
        let year: u64 = ts[..4].parse().unwrap();
        assert!(year >= 2024 && year <= 2100);
    }

    #[test]
    fn test_days_to_ymd_epoch() {
        // 1970-01-01
        let (y, m, d) = days_to_ymd(0);
        assert_eq!((y, m, d), (1970, 1, 1));
    }

    #[test]
    fn test_days_to_ymd_known_date() {
        // 2024-01-01 = 19723 days since epoch
        let (y, m, d) = days_to_ymd(19723);
        assert_eq!((y, m, d), (2024, 1, 1));
    }

    #[test]
    fn test_days_to_ymd_leap_year() {
        // 2024-02-29 = 19723 + 31 + 28 = 19782 (2024 is leap year, so Feb has 29 days)
        let (y, m, d) = days_to_ymd(19782);
        assert_eq!(y, 2024);
        assert_eq!(m, 2);
        assert_eq!(d, 29);
    }

    #[test]
    fn test_parse_url_basic() {
        let (host, path, query) = parse_url(
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-3/invoke",
        )
        .unwrap();
        assert_eq!(host, "bedrock-runtime.us-east-1.amazonaws.com");
        assert_eq!(path, "/model/anthropic.claude-3/invoke");
        assert!(query.is_none());
    }

    #[test]
    fn test_parse_url_with_query() {
        let (host, path, query) = parse_url("https://example.com/path?key=value&foo=bar").unwrap();
        assert_eq!(host, "example.com");
        assert_eq!(path, "/path");
        assert_eq!(query.as_deref(), Some("key=value&foo=bar"));
    }

    #[test]
    fn test_parse_url_no_path() {
        let (host, path, _) = parse_url("https://example.com").unwrap();
        assert_eq!(host, "example.com");
        assert_eq!(path, "/");
    }

    #[test]
    fn test_parse_url_invalid_scheme() {
        assert!(parse_url("ftp://example.com").is_err());
    }

    #[test]
    fn test_uri_encode_path() {
        assert_eq!(uri_encode_path("/model/invoke"), "/model/invoke");
        assert_eq!(
            uri_encode_path("/path with spaces"),
            "/path%20with%20spaces"
        );
        assert_eq!(uri_encode_path("/"), "/");
    }

    #[test]
    fn test_fetch_bedrock_models() {
        let models = fetch_bedrock_models();
        assert!(!models.is_empty());
        // The others were on this list and could never be asked anything.
        assert!(models.iter().all(|m| m.starts_with("anthropic.claude")));
    }

    #[test]
    fn test_bedrock_request_creation() {
        let req = BedrockRequest {
            model_id: "anthropic.claude-3-5-sonnet-20241022-v2:0".to_string(),
            region: "us-east-1".to_string(),
            messages: vec![BedrockMessage {
                role: "user".to_string(),
                content: "Hello".to_string(),
            }],
            system_prompt: Some("You are helpful.".to_string()),
            max_tokens: 4096,
            temperature: 0.7,
        };
        assert_eq!(req.region, "us-east-1");
        assert_eq!(req.messages.len(), 1);
        assert!(req.system_prompt.is_some());
    }

    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn test_hex_sha256() {
        // SHA256("") = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
        assert_eq!(
            hex_sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn test_derive_signing_key() {
        // Known test: derive key for a specific date/region/service
        let key = derive_signing_key(
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            "20150830",
            "us-east-1",
            "iam",
        );
        assert_eq!(key.len(), 32); // HMAC-SHA256 output is 32 bytes
    }

    #[cfg(feature = "aws-bedrock")]
    fn a_bedrock_request() -> (BedrockRequest, AwsCredentials) {
        (
            BedrockRequest {
                model_id: "anthropic.claude-test".to_string(),
                region: "eu-west-1".to_string(),
                messages: vec![BedrockMessage {
                    role: "user".to_string(),
                    content: "What is Rust?".to_string(),
                }],
                system_prompt: Some("Be brief.".to_string()),
                max_tokens: 64,
                temperature: 0.2,
            },
            AwsCredentials::new(
                "AKIDEXAMPLE".to_string(),
                "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".to_string(),
            ),
        )
    }

    /// V574. This function did not compile under any feature set until then
    /// (it spoke ureq 2 to ureq 3), so nothing had ever run it. Through the
    /// HTTP port a test can see what it sends and choose what comes back.
    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn a_bedrock_call_is_signed_sent_to_the_models_endpoint_and_its_text_returned() {
        use crate::http_client::{CannedHttpClient, HttpMethod};
        let client = CannedHttpClient::new(
            200,
            r#"{"content":[{"type":"tool_use","id":"x"},{"type":"text","text":"A language."}]}"#,
        );
        let (request, credentials) = a_bedrock_request();
        let answer =
            generate_bedrock_response_with(&client, &request, &credentials).expect("answered");
        assert_eq!(answer, "A language.", "the text, and not the tool call");

        let sent = client.seen();
        assert_eq!(sent.method, HttpMethod::Post);
        assert_eq!(
            sent.url,
            "https://bedrock-runtime.eu-west-1.amazonaws.com/model/anthropic.claude-test/invoke"
        );
        let header = |name: &str| {
            sent.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.clone())
        };
        let authorization = header("authorization").expect("signed");
        assert!(
            authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"),
            "{authorization}"
        );
        assert!(
            authorization.contains("/eu-west-1/bedrock/aws4_request"),
            "{authorization}"
        );
        assert!(
            !authorization.contains("wJalrXUtnFEMI"),
            "the secret key is in the header"
        );
        assert!(header("x-amz-date").is_some());
        let times = |name: &str| {
            let same = |k: &str| k.eq_ignore_ascii_case(name);
            sent.headers.iter().filter(|(k, _)| same(k)).count()
        };
        assert_eq!(times("content-type"), 1, "what was signed is what is sent");

        let body: serde_json::Value =
            serde_json::from_slice(sent.body.as_deref().expect("a body")).expect("json");
        assert_eq!(body["system"], "Be brief.");
        assert_eq!(body["messages"][0]["content"], "What is Rust?");
        assert_eq!(body["max_tokens"], 64);
    }

    #[cfg(feature = "aws-bedrock")]
    fn a_bedrock_config() -> crate::config::AiConfig {
        crate::config::AiConfig {
            provider: crate::config::AiProvider::Bedrock {
                region: "eu-west-1".to_string(),
            },
            selected_model: "eu.anthropic.claude-test-v1:0".to_string(),
            top_p: Some(0.5),
            max_reply_tokens: Some(99),
            ..Default::default()
        }
    }

    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn an_assistant_talks_to_claude_on_bedrock() {
        use crate::http_client::CannedHttpClient;
        use crate::messages::{AiResponse, ChatMessage};
        let client = std::sync::Arc::new(CannedHttpClient::new(
            200,
            r#"{"content":[{"type":"text","text":"Four"},{"type":"text","text":"."}],"stop_reason":"max_tokens"}"#,
        ));
        let mut ai = crate::AiAssistant::new();
        ai.config = a_bedrock_config();
        ai.set_llm_provider(std::sync::Arc::new(
            BedrockProvider::new(a_bedrock_config())
                .with_credentials(a_bedrock_request().1)
                .with_http_client(client.clone()),
        ));
        ai.conversation
            .push(ChatMessage::system("They spoke of sums."));
        ai.send_message("Two and two?".to_string(), "");
        let mut got = Vec::new();
        for _ in 0..500 {
            match ai.poll_response() {
                Some(response) => {
                    let last = matches!(response, AiResponse::Complete(_) | AiResponse::Error(_));
                    got.push(response);
                    if last {
                        break;
                    }
                }
                None => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        }
        assert!(
            matches!(&got[..], [AiResponse::CutAtLimit, AiResponse::Complete(t)] if t == "Four."),
            "{got:?}"
        );
        let sent = client.seen();
        assert_eq!(
            sent.url,
            "https://bedrock-runtime.eu-west-1.amazonaws.com/model/eu.anthropic.claude-test-v1:0/invoke"
        );
        let body: serde_json::Value =
            serde_json::from_slice(sent.body.as_deref().unwrap()).unwrap();
        assert_eq!(
            (&body["top_p"], &body["max_tokens"]),
            (&0.5.into(), &99.into())
        );
        assert_eq!(body.get("temperature"), None, "one of the two");
        // Claude has no "system" turn: it would refuse the request.
        assert_eq!(
            body["messages"],
            serde_json::json!([{"role": "user", "content": "Two and two?"}])
        );
        assert!(body["system"]
            .as_str()
            .unwrap()
            .contains("They spoke of sums."));
    }

    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn a_model_that_is_not_claude_is_refused_before_it_is_asked() {
        let (mut request, credentials) = a_bedrock_request();
        request.model_id = "meta.llama3-1-70b-instruct-v1:0".to_string();
        let client = crate::http_client::CannedHttpClient::new(200, "{}");
        let err = generate_bedrock_response_with(&client, &request, &credentials).unwrap_err();
        assert!(err.to_string().contains("meta.llama3"), "{err}");
    }

    #[test]
    fn the_bedrock_provider_is_the_one_of_a_bedrock_configuration() {
        let config = crate::config::AiConfig {
            provider: crate::config::AiProvider::Bedrock {
                region: "eu-west-1".to_string(),
            },
            ..Default::default()
        };
        let provider = crate::llm_provider::raw_provider_from_config(config);
        assert_eq!(provider.backend_name(), "bedrock");
    }

    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn a_bedrock_status_that_is_not_2xx_is_an_error_with_the_status_and_the_body() {
        use crate::http_client::CannedHttpClient;
        let (request, credentials) = a_bedrock_request();
        // The port hands back a 403 as a response. Taken for an answer, its
        // JSON has no `content` and the caller would be told the format was
        // unexpected, not that it was refused.
        let client = CannedHttpClient::new(403, r#"{"message":"The security token is invalid"}"#);
        let err =
            generate_bedrock_response_with(&client, &request, &credentials).expect_err("refused");
        let chain = format!("{err:#}");
        assert!(chain.contains("403"), "{chain}");
        assert!(chain.contains("security token is invalid"), "{chain}");

        // A 2xx that is not the Messages format says so.
        let client = CannedHttpClient::new(200, r#"{"content":[]}"#);
        let err =
            generate_bedrock_response_with(&client, &request, &credentials).expect_err("no text");
        assert!(format!("{err:#}").contains("Unexpected Bedrock response format"));

        // And a transport failure is an error too, not a panic.
        let err = generate_bedrock_response_with(
            &crate::http_client::FailingHttpClient,
            &request,
            &credentials,
        )
        .expect_err("no network");
        assert!(format!("{err:#}").contains("Bedrock API request failed"));
    }

    #[cfg(feature = "aws-bedrock")]
    #[test]
    fn test_sign_request_produces_authorization() {
        let creds = AwsCredentials::new(
            "AKIDEXAMPLE".to_string(),
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".to_string(),
        );
        let params = SigV4Params {
            method: "POST".to_string(),
            url: "https://bedrock-runtime.us-east-1.amazonaws.com/model/test/invoke".to_string(),
            region: "us-east-1".to_string(),
            service: "bedrock".to_string(),
            headers: vec![],
            body: b"{}".to_vec(),
        };
        let signed = sign_request(&params, &creds).unwrap();
        // Should have an authorization header
        let auth = signed.headers.iter().find(|(k, _)| k == "authorization");
        assert!(auth.is_some());
        let auth_value = &auth.unwrap().1;
        assert!(auth_value.starts_with("AWS4-HMAC-SHA256"));
        assert!(auth_value.contains("AKIDEXAMPLE"));
        assert!(auth_value.contains("us-east-1/bedrock/aws4_request"));
    }

    #[cfg(not(feature = "aws-bedrock"))]
    #[test]
    fn test_sign_request_without_feature() {
        let creds = AwsCredentials::new("AKID".to_string(), "secret".to_string());
        let params = SigV4Params {
            method: "POST".to_string(),
            url: "https://example.com".to_string(),
            region: "us-east-1".to_string(),
            service: "bedrock".to_string(),
            headers: vec![],
            body: vec![],
        };
        let result = sign_request(&params, &creds);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("aws-bedrock"));
    }

    #[cfg(not(feature = "aws-bedrock"))]
    #[test]
    fn test_generate_bedrock_without_feature() {
        let creds = AwsCredentials::new("AKID".to_string(), "secret".to_string());
        let req = BedrockRequest {
            model_id: "anthropic.claude-3".to_string(),
            region: "us-east-1".to_string(),
            messages: vec![],
            system_prompt: None,
            max_tokens: 4096,
            temperature: 0.7,
        };
        let result = generate_bedrock_response(&req, &creds);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("aws-bedrock"));
    }
}
