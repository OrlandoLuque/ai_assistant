//! OpenAI API adapter
//!
//! Adapter for OpenAI-compatible APIs (OpenAI, Azure OpenAI, local proxies).

use std::sync::Arc;
use std::time::Duration;

use crate::http_client::{HttpClient, HttpMethod, HttpRequest, UreqClient};

/// OpenAI model
#[derive(Debug, Clone)]
pub struct OpenAIModel {
    pub id: String,
    pub name: String,
    pub context_length: usize,
    pub supports_vision: bool,
    pub supports_functions: bool,
}

impl OpenAIModel {
    /// GPT-4 Turbo
    pub fn gpt4_turbo() -> Self {
        Self {
            id: "gpt-4-turbo-preview".to_string(),
            name: "GPT-4 Turbo".to_string(),
            context_length: 128000,
            supports_vision: true,
            supports_functions: true,
        }
    }

    /// GPT-4
    pub fn gpt4() -> Self {
        Self {
            id: "gpt-4".to_string(),
            name: "GPT-4".to_string(),
            context_length: 8192,
            supports_vision: false,
            supports_functions: true,
        }
    }

    /// GPT-3.5 Turbo
    pub fn gpt35_turbo() -> Self {
        Self {
            id: "gpt-3.5-turbo".to_string(),
            name: "GPT-3.5 Turbo".to_string(),
            context_length: 16385,
            supports_vision: false,
            supports_functions: true,
        }
    }
}

/// OpenAI request message
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAIMessage {
    pub role: String,
    pub content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<serde_json::Value>,
}

impl OpenAIMessage {
    pub fn system(content: &str) -> Self {
        Self {
            role: "system".to_string(),
            content: serde_json::Value::String(content.to_string()),
            name: None,
            function_call: None,
        }
    }

    pub fn user(content: &str) -> Self {
        Self {
            role: "user".to_string(),
            content: serde_json::Value::String(content.to_string()),
            name: None,
            function_call: None,
        }
    }

    pub fn assistant(content: &str) -> Self {
        Self {
            role: "assistant".to_string(),
            content: serde_json::Value::String(content.to_string()),
            name: None,
            function_call: None,
        }
    }

    pub fn user_with_image(text: &str, image_url: &str) -> Self {
        Self {
            role: "user".to_string(),
            content: serde_json::json!([
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image_url}}
            ]),
            name: None,
            function_call: None,
        }
    }
}

/// OpenAI request
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAIRequest {
    pub model: String,
    pub messages: Vec<OpenAIMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub functions: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<serde_json::Value>,
    pub stream: bool,
}

impl OpenAIRequest {
    pub fn new(model: &str, messages: Vec<OpenAIMessage>) -> Self {
        Self {
            model: model.to_string(),
            messages,
            temperature: None,
            max_tokens: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            functions: None,
            function_call: None,
            stream: false,
        }
    }

    pub fn with_temperature(mut self, temp: f64) -> Self {
        self.temperature = Some(temp);
        self
    }

    pub fn with_max_tokens(mut self, tokens: usize) -> Self {
        self.max_tokens = Some(tokens);
        self
    }

    pub fn streaming(mut self) -> Self {
        self.stream = true;
        self
    }
}

/// OpenAI response
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OpenAIResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAIChoice>,
    pub usage: Option<OpenAIUsage>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OpenAIChoice {
    pub index: usize,
    pub message: OpenAIResponseMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OpenAIResponseMessage {
    pub role: String,
    pub content: Option<String>,
    pub function_call: Option<serde_json::Value>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OpenAIUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// OpenAI error response
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OpenAIError {
    pub error: OpenAIErrorDetail,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OpenAIErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: Option<String>,
}

/// OpenAI client configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OpenAIConfig {
    pub api_key: String,
    pub base_url: String,
    pub organization: Option<String>,
    pub timeout: Duration,
    pub max_retries: usize,
}

impl OpenAIConfig {
    pub fn new(api_key: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            base_url: "https://api.openai.com/v1".to_string(),
            organization: None,
            timeout: Duration::from_secs(60),
            max_retries: 3,
        }
    }

    pub fn azure(endpoint: &str, api_key: &str, deployment: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            base_url: format!("{}/openai/deployments/{}", endpoint, deployment),
            organization: None,
            timeout: Duration::from_secs(60),
            max_retries: 3,
        }
    }

    pub fn local(base_url: &str) -> Self {
        Self {
            api_key: String::new(),
            base_url: base_url.to_string(),
            organization: None,
            timeout: Duration::from_secs(120),
            max_retries: 1,
        }
    }
}

/// OpenAI client
pub struct OpenAIClient {
    config: OpenAIConfig,
    client: Arc<dyn HttpClient>,
}

impl OpenAIClient {
    pub fn new(config: OpenAIConfig) -> Self {
        Self {
            config,
            client: Arc::new(UreqClient),
        }
    }

    /// The same client over another transport.
    pub fn with_http_client(mut self, client: Arc<dyn HttpClient>) -> Self {
        self.client = client;
        self
    }

    fn with_credentials(&self, request: HttpRequest) -> HttpRequest {
        let mut request = request.timeout(self.config.timeout);
        if !self.config.api_key.is_empty() {
            let bearer = format!("Bearer {}", self.config.api_key);
            request = request.header("Authorization", bearer);
        }
        if let Some(org) = &self.config.organization {
            request = request.header("OpenAI-Organization", org);
        }
        request
    }

    fn chat_request(&self, request: &OpenAIRequest) -> Result<HttpRequest, OpenAIAdapterError> {
        let url = format!("{}/chat/completions", self.config.base_url);
        let body = serde_json::to_vec(request)
            .map_err(|e| OpenAIAdapterError::Serialization(e.to_string()))?;
        let request = HttpRequest::new(HttpMethod::Post, url)
            .header("Content-Type", "application/json")
            .body(body);
        Ok(self.with_credentials(request))
    }

    fn read<T: serde::de::DeserializeOwned>(
        &self,
        request: &HttpRequest,
    ) -> Result<T, OpenAIAdapterError> {
        let answer = self.client.send(request);
        let response = answer.map_err(|e| OpenAIAdapterError::Network(format!("{e:#}")))?;
        if !response.is_success() {
            let wait = response.header("retry-after");
            return Err(refusal(response.status, wait, &response.body));
        }
        serde_json::from_slice(&response.body).map_err(|e| {
            let text = String::from_utf8_lossy(&response.body);
            OpenAIAdapterError::Deserialization(format!("{e}: {text}"))
        })
    }

    /// Create a chat completion
    pub fn chat(&self, request: OpenAIRequest) -> Result<OpenAIResponse, OpenAIAdapterError> {
        self.read(&self.chat_request(&request)?)
    }

    /// Create a streaming chat completion
    ///
    /// An error that arrives in the middle is an error, and not a shorter
    /// answer: what `on_chunk` had received until then is not all of it.
    pub fn chat_stream<F>(
        &self,
        request: OpenAIRequest,
        mut on_chunk: F,
    ) -> Result<String, OpenAIAdapterError>
    where
        F: FnMut(&str),
    {
        use std::io::{BufRead, Read};
        let mut streaming_request = request;
        streaming_request.stream = true;
        let request = self.chat_request(&streaming_request)?;
        let answer = self.client.send_streaming(&request);
        let mut stream = answer.map_err(|e| OpenAIAdapterError::Network(format!("{e:#}")))?;
        if !stream.is_success() {
            let mut said = Vec::new();
            let _ = (&mut stream.body).take(64 * 1024).read_to_end(&mut said);
            return Err(refusal(stream.status, stream.header("retry-after"), &said));
        }
        let buf_reader = std::io::BufReader::new(stream.body);

        let mut full_response = String::new();

        for line in buf_reader.lines() {
            let line = line.map_err(|e| OpenAIAdapterError::Network(e.to_string()))?;

            if line.starts_with("data: ") {
                let data = &line[6..];
                if data == "[DONE]" {
                    break;
                }

                if serde_json::from_str::<OpenAIError>(data).is_ok() {
                    return Err(refusal(200, None, data.as_bytes()));
                }
                if let Ok(chunk) = serde_json::from_str::<StreamChunk>(data) {
                    if let Some(choice) = chunk.choices.first() {
                        if let Some(content) = &choice.delta.content {
                            on_chunk(content);
                            full_response.push_str(content);
                        }
                    }
                }
            }
        }

        Ok(full_response)
    }

    /// List available models
    pub fn list_models(&self) -> Result<Vec<String>, OpenAIAdapterError> {
        let url = format!("{}/models", self.config.base_url);

        let request = self.with_credentials(HttpRequest::get(url));
        let models: ModelsResponse = self.read(&request)?;

        Ok(models.data.into_iter().map(|m| m.id).collect())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamChunk {
    pub id: Option<String>,
    pub object: Option<String>,
    pub created: Option<u64>,
    pub model: Option<String>,
    pub choices: Vec<StreamChoice>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamChoice {
    pub index: Option<usize>,
    pub delta: StreamDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct ModelsResponse {
    data: Vec<ModelInfo>,
}

#[derive(Debug, serde::Deserialize)]
struct ModelInfo {
    id: String,
}

/// How long the server asks to be left alone, when it says it in seconds.
fn asked_to_wait(retry_after: Option<&str>) -> Option<Duration> {
    let seconds = retry_after?.trim().parse().ok()?;
    Some(Duration::from_secs(seconds))
}

/// The error of an answer that is not a 2xx, with what it says.
fn refusal(code: u16, retry_after: Option<&str>, body: &[u8]) -> OpenAIAdapterError {
    if code == 429 {
        return OpenAIAdapterError::RateLimit {
            retry_after: asked_to_wait(retry_after),
        };
    }
    let (message, error_type) = match serde_json::from_slice::<OpenAIError>(body) {
        Ok(said) => (said.error.message, said.error.error_type),
        Err(_) => (
            String::from_utf8_lossy(body).into_owned(),
            "unknown".to_string(),
        ),
    };
    OpenAIAdapterError::Api {
        code,
        message,
        error_type,
    }
}

/// OpenAI adapter error
#[derive(Debug)]
#[non_exhaustive]
pub enum OpenAIAdapterError {
    Network(String),
    Serialization(String),
    Deserialization(String),
    Api {
        code: u16,
        message: String,
        error_type: String,
    },
    RateLimit {
        retry_after: Option<Duration>,
    },
}

impl std::fmt::Display for OpenAIAdapterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Network(e) => write!(f, "Network error: {}", e),
            Self::Serialization(e) => write!(f, "Serialization error: {}", e),
            Self::Deserialization(e) => write!(f, "Deserialization error: {}", e),
            Self::Api { code, message, .. } => write!(f, "API error {}: {}", code, message),
            Self::RateLimit { retry_after } => {
                if let Some(d) = retry_after {
                    write!(f, "Rate limited, retry after {:?}", d)
                } else {
                    write!(f, "Rate limited")
                }
            }
        }
    }
}

impl std::error::Error for OpenAIAdapterError {}

impl crate::error_taxonomy::ErrorCode for OpenAIAdapterError {
    fn code(&self) -> &'static str {
        match self {
            OpenAIAdapterError::Network(_) => "OPENAI_NETWORK",
            OpenAIAdapterError::Serialization(_) => "OPENAI_SERIALIZATION",
            OpenAIAdapterError::Deserialization(_) => "OPENAI_DESERIALIZATION",
            OpenAIAdapterError::Api { .. } => "OPENAI_API",
            OpenAIAdapterError::RateLimit { .. } => "OPENAI_RATE_LIMITED",
        }
    }

    fn fields(&self) -> Vec<(&'static str, String)> {
        match self {
            OpenAIAdapterError::Network(s)
            | OpenAIAdapterError::Serialization(s)
            | OpenAIAdapterError::Deserialization(s) => vec![("reason", s.clone())],
            OpenAIAdapterError::Api {
                code,
                message,
                error_type,
            } => vec![
                ("status_code", code.to_string()),
                ("error_type", error_type.clone()),
                ("message", message.clone()),
            ],
            OpenAIAdapterError::RateLimit { retry_after } => retry_after
                .map(|d| vec![("retry_after_ms", d.as_millis().to_string())])
                .unwrap_or_default(),
        }
    }
}

/// Simple chat helper
pub fn simple_chat(
    api_key: &str,
    model: &str,
    messages: Vec<(&str, &str)>,
) -> Result<String, OpenAIAdapterError> {
    let client = OpenAIClient::new(OpenAIConfig::new(api_key));

    let openai_messages: Vec<OpenAIMessage> = messages
        .into_iter()
        .map(|(role, content)| OpenAIMessage {
            role: role.to_string(),
            content: serde_json::Value::String(content.to_string()),
            name: None,
            function_call: None,
        })
        .collect();

    let request = OpenAIRequest::new(model, openai_messages);
    let response = client.chat(request)?;

    Ok(response
        .choices
        .first()
        .and_then(|c| c.message.content.clone())
        .unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_client::{CannedHttpClient, MockHttpServer};

    const REFUSED: &str =
        r#"{"error":{"message":"no such model","type":"invalid_request_error","code":null}}"#;

    #[test]
    fn a_refusal_is_the_same_with_and_without_a_stream() {
        let server = MockHttpServer::start();
        let mut config = OpenAIConfig::new("k");
        config.base_url = server.url();
        config.organization = Some("org-1".to_string());
        let client = OpenAIClient::new(config);
        let request = || OpenAIRequest::new("m", vec![]);

        server.enqueue_text(404, REFUSED);
        server.enqueue_text(404, REFUSED);
        server.enqueue_text(404, REFUSED);
        for error in [
            client.chat(request()).unwrap_err(),
            client.chat_stream(request(), |_| ()).unwrap_err(),
            client.list_models().unwrap_err(),
        ] {
            let OpenAIAdapterError::Api { code, message, .. } = error else {
                panic!("{error}");
            };
            assert_eq!((code, message.as_str()), (404, "no such model"));
            let head = server.last_request_head().unwrap().to_ascii_lowercase();
            assert!(head.contains("openai-organization: org-1"), "{head}");
        }

        let wait = vec![("Retry-After".to_string(), "7".to_string())];
        server.enqueue_with_headers(429, wait, "");
        let error = client.chat(request()).unwrap_err();
        let OpenAIAdapterError::RateLimit { retry_after } = error else {
            panic!("{error}");
        };
        assert_eq!(retry_after, Some(Duration::from_secs(7)));
    }

    #[test]
    fn an_error_in_the_middle_of_a_stream_is_not_a_short_answer() {
        let server = MockHttpServer::start();
        let mut config = OpenAIConfig::new("");
        config.base_url = server.url();
        let client = OpenAIClient::new(config);
        let chunk = r#"data: {"choices":[{"delta":{"content":"half"}}]}"#;
        let ask = |heard: &mut String| {
            client.chat_stream(OpenAIRequest::new("m", vec![]), |text| heard.push_str(text))
        };
        server.enqueue_text(200, &format!("{chunk}\n\ndata: {REFUSED}\n\n"));
        let mut heard = String::new();
        assert!(ask(&mut heard).is_err());
        assert_eq!(heard, "half");
        server.enqueue_text(200, &format!("{chunk}\n\n{chunk}\n\ndata: [DONE]\n\n"));
        assert_eq!(ask(&mut String::new()).unwrap(), "halfhalf");
    }

    #[test]
    fn an_answer_that_is_not_json_shows_what_it_was() {
        let page = Arc::new(CannedHttpClient::new(200, "<html>"));
        let client = OpenAIClient::new(OpenAIConfig::new("k")).with_http_client(page);
        let error = client.list_models().unwrap_err();
        assert!(matches!(error, OpenAIAdapterError::Deserialization(e) if e.contains("<html>")));
    }

    #[test]
    fn test_errorcode_openai() {
        use crate::error_taxonomy::ErrorCode;

        let e = OpenAIAdapterError::Network("timeout".into());
        assert_eq!(e.code(), "OPENAI_NETWORK");
        assert_eq!(e.fields()[0], ("reason", "timeout".to_string()));

        let e = OpenAIAdapterError::RateLimit { retry_after: None };
        assert_eq!(e.code(), "OPENAI_RATE_LIMITED");
        assert!(e.fields().is_empty());
    }

    #[test]
    fn test_message_creation() {
        let msg = OpenAIMessage::user("Hello");
        assert_eq!(msg.role, "user");
    }

    #[test]
    fn test_request_builder() {
        let messages = vec![
            OpenAIMessage::system("You are helpful"),
            OpenAIMessage::user("Hello"),
        ];

        let request = OpenAIRequest::new("gpt-3.5-turbo", messages)
            .with_temperature(0.7)
            .with_max_tokens(100);

        assert_eq!(request.model, "gpt-3.5-turbo");
        assert_eq!(request.temperature, Some(0.7));
    }

    #[test]
    fn test_config() {
        let config = OpenAIConfig::new("sk-test");
        assert_eq!(config.base_url, "https://api.openai.com/v1");

        let local = OpenAIConfig::local("http://localhost:8000");
        assert!(local.api_key.is_empty());
    }

    #[test]
    fn test_model_presets() {
        let turbo = OpenAIModel::gpt4_turbo();
        assert_eq!(turbo.id, "gpt-4-turbo-preview");
        assert_eq!(turbo.name, "GPT-4 Turbo");
        assert_eq!(turbo.context_length, 128000);
        assert!(turbo.supports_vision);
        assert!(turbo.supports_functions);

        let gpt4 = OpenAIModel::gpt4();
        assert_eq!(gpt4.id, "gpt-4");
        assert_eq!(gpt4.name, "GPT-4");
        assert_eq!(gpt4.context_length, 8192);
        assert!(!gpt4.supports_vision);
        assert!(gpt4.supports_functions);

        let gpt35 = OpenAIModel::gpt35_turbo();
        assert_eq!(gpt35.id, "gpt-3.5-turbo");
        assert_eq!(gpt35.name, "GPT-3.5 Turbo");
        assert_eq!(gpt35.context_length, 16385);
        assert!(!gpt35.supports_vision);
        assert!(gpt35.supports_functions);
    }

    #[test]
    fn test_message_types() {
        let sys = OpenAIMessage::system("Be helpful");
        assert_eq!(sys.role, "system");
        assert_eq!(
            sys.content,
            serde_json::Value::String("Be helpful".to_string())
        );
        assert!(sys.name.is_none());
        assert!(sys.function_call.is_none());

        let usr = OpenAIMessage::user("Hello");
        assert_eq!(usr.role, "user");
        assert_eq!(usr.content, serde_json::Value::String("Hello".to_string()));

        let asst = OpenAIMessage::assistant("Hi there");
        assert_eq!(asst.role, "assistant");
        assert_eq!(
            asst.content,
            serde_json::Value::String("Hi there".to_string())
        );
    }

    #[test]
    fn test_user_with_image_message() {
        let msg = OpenAIMessage::user_with_image("Describe this", "https://example.com/img.png");
        assert_eq!(msg.role, "user");

        let content = msg.content.as_array().expect("content should be an array");
        assert_eq!(content.len(), 2);

        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "Describe this");

        assert_eq!(content[1]["type"], "image_url");
        assert_eq!(
            content[1]["image_url"]["url"],
            "https://example.com/img.png"
        );
    }

    #[test]
    fn test_request_options() {
        let messages = vec![OpenAIMessage::user("Hi")];
        let req = OpenAIRequest::new("gpt-4", messages)
            .with_temperature(0.5)
            .with_max_tokens(200)
            .streaming();

        assert_eq!(req.model, "gpt-4");
        assert_eq!(req.temperature, Some(0.5));
        assert_eq!(req.max_tokens, Some(200));
        assert!(req.stream);

        // Verify defaults for unset fields
        assert!(req.top_p.is_none());
        assert!(req.frequency_penalty.is_none());
        assert!(req.presence_penalty.is_none());
        assert!(req.stop.is_none());
        assert!(req.functions.is_none());
        assert!(req.function_call.is_none());
    }

    #[test]
    fn test_azure_config() {
        let config = OpenAIConfig::azure(
            "https://myresource.openai.azure.com",
            "az-key-123",
            "my-deployment",
        );
        assert_eq!(
            config.base_url,
            "https://myresource.openai.azure.com/openai/deployments/my-deployment"
        );
        assert_eq!(config.api_key, "az-key-123");
        assert!(config.organization.is_none());
        assert_eq!(config.timeout, Duration::from_secs(60));
        assert_eq!(config.max_retries, 3);
    }

    #[test]
    fn test_response_deserialization() {
        let json = r#"{
            "id": "chatcmpl-abc123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello! How can I help?"
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 7,
                "total_tokens": 17
            }
        }"#;

        let resp: OpenAIResponse = serde_json::from_str(json).expect("should deserialize");
        assert_eq!(resp.id, "chatcmpl-abc123");
        assert_eq!(resp.object, "chat.completion");
        assert_eq!(resp.created, 1700000000);
        assert_eq!(resp.model, "gpt-4");
        assert_eq!(resp.choices.len(), 1);
        assert_eq!(resp.choices[0].index, 0);
        assert_eq!(resp.choices[0].message.role, "assistant");
        assert_eq!(
            resp.choices[0].message.content.as_deref(),
            Some("Hello! How can I help?")
        );
        assert_eq!(resp.choices[0].finish_reason.as_deref(), Some("stop"));

        let usage = resp.usage.expect("usage should be present");
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 7);
        assert_eq!(usage.total_tokens, 17);
    }

    #[test]
    fn test_error_display_formatting() {
        let network_err = OpenAIAdapterError::Network("timeout".to_string());
        assert_eq!(format!("{}", network_err), "Network error: timeout");

        let serial_err = OpenAIAdapterError::Serialization("bad payload".to_string());
        assert_eq!(
            format!("{}", serial_err),
            "Serialization error: bad payload"
        );

        let deser_err = OpenAIAdapterError::Deserialization("missing field".to_string());
        assert_eq!(
            format!("{}", deser_err),
            "Deserialization error: missing field"
        );

        let api_err = OpenAIAdapterError::Api {
            code: 401,
            message: "Invalid API key".to_string(),
            error_type: "authentication_error".to_string(),
        };
        assert_eq!(format!("{}", api_err), "API error 401: Invalid API key");

        let rate_err_with = OpenAIAdapterError::RateLimit {
            retry_after: Some(Duration::from_secs(60)),
        };
        let display = format!("{}", rate_err_with);
        assert!(display.contains("Rate limited"));
        assert!(display.contains("retry after"));

        let rate_err_without = OpenAIAdapterError::RateLimit { retry_after: None };
        assert_eq!(format!("{}", rate_err_without), "Rate limited");
    }
}
