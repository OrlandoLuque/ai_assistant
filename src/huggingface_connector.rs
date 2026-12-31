//! Hugging Face connector
//!
//! Connect to Hugging Face Inference API and local models.

use std::sync::Arc;
use std::time::Duration;

use crate::http_client::{HttpClient, HttpMethod, HttpRequest, UreqClient};

/// Hugging Face model info
#[derive(Debug, Clone)]
pub struct HfModel {
    pub id: String,
    pub task: HfTask,
    pub pipeline_tag: Option<String>,
    pub downloads: usize,
    pub likes: usize,
}

/// Hugging Face task types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HfTask {
    TextGeneration,
    Text2TextGeneration,
    Conversational,
    Summarization,
    Translation,
    QuestionAnswering,
    FeatureExtraction,
    FillMask,
    TokenClassification,
    TextClassification,
    ZeroShotClassification,
    SentenceSimilarity,
    ImageClassification,
    ObjectDetection,
    ImageSegmentation,
    ImageToText,
    TextToImage,
    AudioClassification,
    AutomaticSpeechRecognition,
}

impl HfTask {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TextGeneration => "text-generation",
            Self::Text2TextGeneration => "text2text-generation",
            Self::Conversational => "conversational",
            Self::Summarization => "summarization",
            Self::Translation => "translation",
            Self::QuestionAnswering => "question-answering",
            Self::FeatureExtraction => "feature-extraction",
            Self::FillMask => "fill-mask",
            Self::TokenClassification => "token-classification",
            Self::TextClassification => "text-classification",
            Self::ZeroShotClassification => "zero-shot-classification",
            Self::SentenceSimilarity => "sentence-similarity",
            Self::ImageClassification => "image-classification",
            Self::ObjectDetection => "object-detection",
            Self::ImageSegmentation => "image-segmentation",
            Self::ImageToText => "image-to-text",
            Self::TextToImage => "text-to-image",
            Self::AudioClassification => "audio-classification",
            Self::AutomaticSpeechRecognition => "automatic-speech-recognition",
        }
    }
}

/// Hugging Face generation parameters
#[derive(Debug, Clone, serde::Serialize)]
pub struct GenerationParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_full_text: Option<bool>,
}

with_setters!(GenerationParams {
    with_max_new_tokens -> max_new_tokens: Option<usize>,
    with_temperature -> temperature: Option<f64>,
    with_top_p -> top_p: Option<f64>,
    with_top_k -> top_k: Option<usize>,
    with_repetition_penalty -> repetition_penalty: Option<f64>,
    with_do_sample -> do_sample: Option<bool>,
    with_return_full_text -> return_full_text: Option<bool>,
});

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            max_new_tokens: Some(256),
            temperature: Some(0.7),
            top_p: Some(0.95),
            top_k: Some(50),
            repetition_penalty: Some(1.1),
            do_sample: Some(true),
            return_full_text: Some(false),
        }
    }
}

/// Hugging Face request
#[derive(Debug, Clone, serde::Serialize)]
pub struct HfRequest {
    pub inputs: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<GenerationParams>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<HfOptions>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct HfOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wait_for_model: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub use_cache: Option<bool>,
}

impl HfRequest {
    pub fn text_generation(text: &str) -> Self {
        Self {
            inputs: serde_json::Value::String(text.to_string()),
            parameters: Some(GenerationParams::default()),
            options: Some(HfOptions {
                wait_for_model: Some(true),
                use_cache: Some(true),
            }),
        }
    }

    pub fn conversational(messages: Vec<(&str, &str)>) -> Self {
        let past_user_inputs: Vec<_> = messages
            .iter()
            .filter(|(role, _)| *role == "user")
            .map(|(_, content)| content.to_string())
            .collect();

        let generated_responses: Vec<_> = messages
            .iter()
            .filter(|(role, _)| *role == "assistant")
            .map(|(_, content)| content.to_string())
            .collect();

        let text = messages
            .last()
            .map(|(_, c)| c.to_string())
            .unwrap_or_default();

        Self {
            inputs: serde_json::json!({
                "text": text,
                "past_user_inputs": past_user_inputs,
                "generated_responses": generated_responses
            }),
            parameters: None,
            options: Some(HfOptions {
                wait_for_model: Some(true),
                use_cache: Some(false),
            }),
        }
    }

    pub fn question_answering(question: &str, context: &str) -> Self {
        Self {
            inputs: serde_json::json!({
                "question": question,
                "context": context
            }),
            parameters: None,
            options: None,
        }
    }

    pub fn summarization(text: &str) -> Self {
        Self {
            inputs: serde_json::Value::String(text.to_string()),
            parameters: Some(GenerationParams {
                max_new_tokens: Some(150),
                ..Default::default()
            }),
            options: None,
        }
    }

    pub fn embeddings(texts: Vec<&str>) -> Self {
        Self {
            inputs: serde_json::json!(texts),
            parameters: None,
            options: Some(HfOptions {
                wait_for_model: Some(true),
                use_cache: Some(true),
            }),
        }
    }

    pub fn with_params(mut self, params: GenerationParams) -> Self {
        self.parameters = Some(params);
        self
    }
}

/// Hugging Face response
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum HfResponse {
    TextGeneration(Vec<TextGenerationResult>),
    Conversational(ConversationalResult),
    QuestionAnswering(QAResult),
    Embeddings(Vec<Vec<f32>>),
    Classification(Vec<ClassificationResult>),
    Raw(serde_json::Value),
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct TextGenerationResult {
    pub generated_text: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ConversationalResult {
    pub generated_text: String,
    pub conversation: ConversationHistory,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ConversationHistory {
    pub past_user_inputs: Vec<String>,
    pub generated_responses: Vec<String>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct QAResult {
    pub answer: String,
    pub score: f64,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct ClassificationResult {
    pub label: String,
    pub score: f64,
}

/// Hugging Face client configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HfConfig {
    pub api_token: Option<String>,
    pub base_url: String,
    pub timeout: Duration,
}

with_setters!(HfConfig {
    with_base_url -> base_url: String,
    with_timeout -> timeout: Duration,
});

impl HfConfig {
    pub fn new() -> Self {
        Self {
            api_token: None,
            base_url: "https://api-inference.huggingface.co/models".to_string(),
            timeout: Duration::from_secs(120),
        }
    }

    pub fn with_token(mut self, token: &str) -> Self {
        self.api_token = Some(token.to_string());
        self
    }

    pub fn local(base_url: &str) -> Self {
        Self {
            api_token: None,
            base_url: base_url.to_string(),
            timeout: Duration::from_secs(300),
        }
    }
}

impl Default for HfConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Hugging Face client
pub struct HfClient {
    config: HfConfig,
    client: Arc<dyn HttpClient>,
}

impl HfClient {
    pub fn new(config: HfConfig) -> Self {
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

    /// Make an inference request
    pub fn infer(&self, model: &str, request: HfRequest) -> Result<HfResponse, HfError> {
        let url = format!("{}/{}", self.config.base_url, model);

        let body =
            serde_json::to_vec(&request).map_err(|e| HfError::Serialization(e.to_string()))?;
        let mut request = HttpRequest::new(HttpMethod::Post, url)
            .header("Content-Type", "application/json")
            .timeout(self.config.timeout)
            .body(body);
        if let Some(token) = &self.config.api_token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }

        let answer = self.client.send(&request);
        let response = answer.map_err(|e| HfError::Network(format!("{e:#}")))?;
        let text = String::from_utf8_lossy(&response.body);
        // While it loads a model the service answers this, with how long it
        // thinks it will take.
        if response.status == 503 && text.contains("estimated_time") {
            return Err(HfError::ModelLoading);
        }
        if !response.is_success() {
            return Err(HfError::Api {
                code: response.status,
                message: text.into_owned(),
            });
        }
        self.parse_response(&text)
    }

    fn parse_response(&self, text: &str) -> Result<HfResponse, HfError> {
        // Try different response formats
        if let Ok(results) = serde_json::from_str::<Vec<TextGenerationResult>>(text) {
            return Ok(HfResponse::TextGeneration(results));
        }

        if let Ok(result) = serde_json::from_str::<ConversationalResult>(text) {
            return Ok(HfResponse::Conversational(result));
        }

        if let Ok(result) = serde_json::from_str::<QAResult>(text) {
            return Ok(HfResponse::QuestionAnswering(result));
        }

        if let Ok(embeddings) = serde_json::from_str::<Vec<Vec<f32>>>(text) {
            return Ok(HfResponse::Embeddings(embeddings));
        }

        if let Ok(results) = serde_json::from_str::<Vec<Vec<ClassificationResult>>>(text) {
            return Ok(HfResponse::Classification(
                results.into_iter().flatten().collect(),
            ));
        }

        // Fall back to raw JSON
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| HfError::Deserialization(e.to_string()))?;

        Ok(HfResponse::Raw(value))
    }

    /// Generate text
    pub fn generate(&self, model: &str, prompt: &str) -> Result<String, HfError> {
        let request = HfRequest::text_generation(prompt);
        let response = self.infer(model, request)?;

        match response {
            HfResponse::TextGeneration(results) => Ok(results
                .first()
                .map(|r| r.generated_text.clone())
                .unwrap_or_default()),
            _ => Err(HfError::UnexpectedResponse),
        }
    }

    /// Get embeddings
    pub fn embed(&self, model: &str, texts: Vec<&str>) -> Result<Vec<Vec<f32>>, HfError> {
        let request = HfRequest::embeddings(texts);
        let response = self.infer(model, request)?;

        match response {
            HfResponse::Embeddings(embeds) => Ok(embeds),
            _ => Err(HfError::UnexpectedResponse),
        }
    }

    /// Answer a question
    pub fn answer(&self, model: &str, question: &str, context: &str) -> Result<QAResult, HfError> {
        let request = HfRequest::question_answering(question, context);
        let response = self.infer(model, request)?;

        match response {
            HfResponse::QuestionAnswering(result) => Ok(result),
            _ => Err(HfError::UnexpectedResponse),
        }
    }

    /// Summarize text
    pub fn summarize(&self, model: &str, text: &str) -> Result<String, HfError> {
        let request = HfRequest::summarization(text);
        let response = self.infer(model, request)?;

        match response {
            HfResponse::TextGeneration(results) => Ok(results
                .first()
                .map(|r| r.generated_text.clone())
                .unwrap_or_default()),
            HfResponse::Raw(v) => {
                // Handle summary_text format
                if let Some(arr) = v.as_array() {
                    if let Some(obj) = arr.first().and_then(|v| v.as_object()) {
                        if let Some(text) = obj.get("summary_text").and_then(|v| v.as_str()) {
                            return Ok(text.to_string());
                        }
                    }
                }
                Err(HfError::UnexpectedResponse)
            }
            _ => Err(HfError::UnexpectedResponse),
        }
    }
}

impl Default for HfClient {
    fn default() -> Self {
        Self::new(HfConfig::default())
    }
}

/// Hugging Face error
#[derive(Debug)]
#[non_exhaustive]
pub enum HfError {
    Network(String),
    Serialization(String),
    Deserialization(String),
    Api { code: u16, message: String },
    ModelLoading,
    UnexpectedResponse,
}

impl std::fmt::Display for HfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Network(e) => write!(f, "Network error: {}", e),
            Self::Serialization(e) => write!(f, "Serialization error: {}", e),
            Self::Deserialization(e) => write!(f, "Deserialization error: {}", e),
            Self::Api { code, message } => write!(f, "API error {}: {}", code, message),
            Self::ModelLoading => write!(f, "Model is loading, try again"),
            Self::UnexpectedResponse => write!(f, "Unexpected response format"),
        }
    }
}

impl std::error::Error for HfError {}

impl crate::error_taxonomy::ErrorCode for HfError {
    fn code(&self) -> &'static str {
        match self {
            HfError::Network(_) => "HF_NETWORK",
            HfError::Serialization(_) => "HF_SERIALIZATION",
            HfError::Deserialization(_) => "HF_DESERIALIZATION",
            HfError::Api { .. } => "HF_API",
            HfError::ModelLoading => "HF_MODEL_LOADING",
            HfError::UnexpectedResponse => "HF_UNEXPECTED_RESPONSE",
        }
    }

    fn fields(&self) -> Vec<(&'static str, String)> {
        match self {
            HfError::Network(s) | HfError::Serialization(s) | HfError::Deserialization(s) => {
                vec![("reason", s.clone())]
            }
            HfError::Api { code, message } => vec![
                ("status_code", code.to_string()),
                ("message", message.clone()),
            ],
            HfError::ModelLoading | HfError::UnexpectedResponse => Vec::new(),
        }
    }
}

/// Popular models
pub mod popular_models {
    pub const LLAMA2_7B: &str = "meta-llama/Llama-2-7b-chat-hf";
    pub const MISTRAL_7B: &str = "mistralai/Mistral-7B-Instruct-v0.1";
    pub const FALCON_7B: &str = "tiiuae/falcon-7b-instruct";
    pub const FLAN_T5_BASE: &str = "google/flan-t5-base";
    pub const BERT_BASE: &str = "bert-base-uncased";
    pub const ROBERTA_BASE: &str = "roberta-base";
    pub const SENTENCE_TRANSFORMERS: &str = "sentence-transformers/all-MiniLM-L6-v2";
    pub const WHISPER_SMALL: &str = "openai/whisper-small";
    pub const STABLE_DIFFUSION: &str = "stabilityai/stable-diffusion-2-1";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_keeps_its_code_and_a_model_that_loads_is_told_apart() {
        use crate::http_client::CannedHttpClient;
        let ask = |status, body: &str| {
            let served = Arc::new(CannedHttpClient::new(status, body));
            let client = HfClient::new(HfConfig::new()).with_http_client(served);
            client.infer("m", HfRequest::text_generation("hi"))
        };
        let refused = ask(401, "Invalid token").unwrap_err();
        assert!(
            matches!(&refused, HfError::Api { code: 401, message } if message == "Invalid token")
        );
        let loading = r#"{"error":"Model m is currently loading","estimated_time":20.0}"#;
        assert!(matches!(ask(503, loading), Err(HfError::ModelLoading)));
        assert!(matches!(
            ask(503, "busy"),
            Err(HfError::Api { code: 503, .. })
        ));
        let said = ask(200, r#"[{"generated_text":"hey"}]"#).unwrap();
        assert!(matches!(said, HfResponse::TextGeneration(_)));
    }

    #[test]
    fn test_errorcode_hf() {
        use crate::error_taxonomy::ErrorCode;

        let e = HfError::ModelLoading;
        assert_eq!(e.code(), "HF_MODEL_LOADING");
        assert!(e.fields().is_empty());

        let e = HfError::Api {
            code: 503,
            message: "service unavailable".into(),
        };
        assert_eq!(e.code(), "HF_API");
        let f = e.fields();
        assert!(f.iter().any(|(k, v)| *k == "status_code" && v == "503"));
        assert!(f.iter().any(|(k, _)| *k == "message"));
    }

    #[test]
    fn test_request_creation() {
        let req = HfRequest::text_generation("Hello, world!");
        assert!(req.parameters.is_some());
    }

    #[test]
    fn test_qa_request() {
        let req =
            HfRequest::question_answering("What is Python?", "Python is a programming language.");
        assert!(req.inputs.is_object());
    }

    #[test]
    fn test_config() {
        let config = HfConfig::new().with_token("hf_test");
        assert_eq!(config.api_token, Some("hf_test".to_string()));
    }

    #[test]
    fn test_task_as_str() {
        assert_eq!(HfTask::TextGeneration.as_str(), "text-generation");
        assert_eq!(HfTask::Text2TextGeneration.as_str(), "text2text-generation");
        assert_eq!(HfTask::Conversational.as_str(), "conversational");
        assert_eq!(HfTask::Summarization.as_str(), "summarization");
        assert_eq!(HfTask::Translation.as_str(), "translation");
        assert_eq!(HfTask::QuestionAnswering.as_str(), "question-answering");
        assert_eq!(HfTask::FeatureExtraction.as_str(), "feature-extraction");
        assert_eq!(HfTask::FillMask.as_str(), "fill-mask");
        assert_eq!(HfTask::TokenClassification.as_str(), "token-classification");
        assert_eq!(HfTask::TextClassification.as_str(), "text-classification");
        assert_eq!(
            HfTask::ZeroShotClassification.as_str(),
            "zero-shot-classification"
        );
        assert_eq!(HfTask::SentenceSimilarity.as_str(), "sentence-similarity");
        assert_eq!(HfTask::ImageClassification.as_str(), "image-classification");
        assert_eq!(HfTask::ObjectDetection.as_str(), "object-detection");
        assert_eq!(HfTask::ImageSegmentation.as_str(), "image-segmentation");
        assert_eq!(HfTask::ImageToText.as_str(), "image-to-text");
        assert_eq!(HfTask::TextToImage.as_str(), "text-to-image");
        assert_eq!(HfTask::AudioClassification.as_str(), "audio-classification");
        assert_eq!(
            HfTask::AutomaticSpeechRecognition.as_str(),
            "automatic-speech-recognition"
        );
    }

    #[test]
    fn test_text_generation_request() {
        let req = HfRequest::text_generation("Tell me a story");
        assert_eq!(
            req.inputs,
            serde_json::Value::String("Tell me a story".to_string())
        );

        let params = req.parameters.expect("should have parameters");
        assert_eq!(params.max_new_tokens, Some(256));
        assert_eq!(params.temperature, Some(0.7));
        assert_eq!(params.top_p, Some(0.95));
        assert_eq!(params.do_sample, Some(true));
        assert_eq!(params.return_full_text, Some(false));

        let opts = req.options.expect("should have options");
        assert_eq!(opts.wait_for_model, Some(true));
        assert_eq!(opts.use_cache, Some(true));
    }

    #[test]
    fn test_summarization_request() {
        let req = HfRequest::summarization("A long article about Rust programming.");
        assert_eq!(
            req.inputs,
            serde_json::Value::String("A long article about Rust programming.".to_string())
        );

        let params = req.parameters.expect("should have parameters");
        assert_eq!(params.max_new_tokens, Some(150));
        // Inherited defaults from GenerationParams::default()
        assert_eq!(params.temperature, Some(0.7));

        // Summarization sets no options
        assert!(req.options.is_none());
    }

    #[test]
    fn test_generation_params_defaults() {
        let params = GenerationParams::default();
        assert_eq!(params.max_new_tokens, Some(256));
        assert_eq!(params.temperature, Some(0.7));
        assert_eq!(params.top_p, Some(0.95));
        assert_eq!(params.top_k, Some(50));
        assert_eq!(params.repetition_penalty, Some(1.1));
        assert_eq!(params.do_sample, Some(true));
        assert_eq!(params.return_full_text, Some(false));
    }

    #[test]
    fn test_config_builder() {
        // Default config
        let config = HfConfig::new();
        assert!(config.api_token.is_none());
        assert_eq!(
            config.base_url,
            "https://api-inference.huggingface.co/models"
        );
        assert_eq!(config.timeout, Duration::from_secs(120));

        // With token
        let config = HfConfig::new().with_token("hf_abcdef");
        assert_eq!(config.api_token, Some("hf_abcdef".to_string()));

        // Local config
        let local = HfConfig::local("http://localhost:8080");
        assert!(local.api_token.is_none());
        assert_eq!(local.base_url, "http://localhost:8080");
        assert_eq!(local.timeout, Duration::from_secs(300));

        // Default trait
        let default_config = HfConfig::default();
        assert!(default_config.api_token.is_none());
    }

    #[test]
    fn test_qa_request_structure() {
        let req = HfRequest::question_answering(
            "What color is the sky?",
            "The sky is blue on a clear day.",
        );

        let inputs = req.inputs.as_object().expect("inputs should be an object");
        assert_eq!(inputs["question"], "What color is the sky?");
        assert_eq!(inputs["context"], "The sky is blue on a clear day.");

        // QA requests have no generation parameters or options
        assert!(req.parameters.is_none());
        assert!(req.options.is_none());
    }

    #[test]
    fn test_task_variants() {
        assert_eq!(HfTask::TextGeneration.as_str(), "text-generation");
        assert_eq!(HfTask::Summarization.as_str(), "summarization");
        assert_eq!(HfTask::QuestionAnswering.as_str(), "question-answering");
    }
}
