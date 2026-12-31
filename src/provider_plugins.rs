//! Real provider plugin implementations
//!
//! This module provides concrete implementations of the ProviderPlugin trait
//! for popular local LLM providers like Ollama, LM Studio, text-generation-webui,
//! and any OpenAI-compatible API.

use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::mpsc::Sender;
use std::time::Duration;

use crate::config::{AiConfig, AiProvider};
use crate::http_client::{HttpClient, HttpMethod, HttpRequest, HttpResponse, UreqClient};
use crate::messages::{AiResponse, ChatMessage};
use crate::models::ModelInfo;
use crate::providers::{
    event_data, message_json, relay_ollama, relay_openai, text_of_answer, WireFormat,
};
use crate::tools::{ProviderCapabilities, ProviderPlugin, ToolCall, ToolDefinition};

/// The options for Ollama, with a window where all the messages fit: the one that it
/// takes by itself is small, and it leaves out what does not fit without saying so.
fn options_for_all(config: &AiConfig, system_prompt: &str, messages: &[ChatMessage]) -> Value {
    let mut config = config.clone();
    config.max_history_messages = messages.len();
    crate::providers::ollama_chat_options(&config, system_prompt, messages)
}

/// The tools that the message at `message` asks for.
fn tool_calls_of(answer: &Value, message: &str, provider: &str) -> Result<Vec<ToolCall>> {
    let calls = answer.pointer(message).and_then(|m| m.get("tool_calls"));
    let calls = calls.and_then(|calls| calls.as_array());
    let mut found = Vec::new();
    for (i, call) in calls.into_iter().flatten().enumerate() {
        let name = call
            .pointer("/function/name")
            .and_then(|name| name.as_str());
        let name =
            name.with_context(|| format!("The model asks for a tool without a name: {call}"))?;
        let id = call.get("id").and_then(|id| id.as_str());
        found.push(ToolCall {
            name: name.to_string(),
            arguments: arguments_of(call.pointer("/function/arguments"))
                .with_context(|| format!("The arguments for the tool {name} cannot be read"))?,
            id: id.map_or_else(|| format!("{provider}_call_{i}"), String::from),
        });
    }
    Ok(found)
}

/// The arguments of a call, which some servers write as an object and others as a text
/// that has one. With those that cannot be read the tool is not called without them.
fn arguments_of(arguments: Option<&Value>) -> Result<HashMap<String, Value>> {
    Ok(match arguments {
        None | Some(Value::Null) => HashMap::new(),
        Some(Value::String(text)) if text.trim().is_empty() => HashMap::new(),
        Some(Value::String(text)) => serde_json::from_str(text)?,
        Some(arguments) => serde_json::from_value(arguments.clone())?,
    })
}

/// The numbers of an embedding.
fn numbers(embedding: Option<&Value>) -> Result<Vec<f32>> {
    let numbers = embedding
        .and_then(|e| e.as_array())
        .filter(|e| !e.is_empty());
    let numbers = numbers.context("The server gave no embedding for a text")?;
    let number = |n: &Value| n.as_f64().map(|n| n as f32);
    let numbers: Option<Vec<f32>> = numbers.iter().map(number).collect();
    numbers.context("The server gave an embedding that is not of numbers")
}

/// The embeddings of `texts`, that have to be as many: with one less, the ones that
/// follow would be those of another text.
fn one_for_each<'a>(
    texts: &[&str],
    found: impl Iterator<Item = Option<&'a Value>>,
) -> Result<Vec<Vec<f32>>> {
    let found = found.map(numbers).collect::<Result<Vec<_>>>()?;
    let (asked, given) = (texts.len(), found.len());
    anyhow::ensure!(
        asked == given,
        "{asked} texts were sent and {given} embeddings came"
    );
    Ok(found)
}

// ============================================================================
// Ollama Provider
// ============================================================================

/// Manda una peticion por el puerto HTTP y **exige un 2xx**, conservando el
/// `context` que cada sitio ya tenia.
///
/// Las 27 llamadas de este modulo se apoyaban en que `.call()?` y
/// `.send_json(..)?` convertian un no-2xx en `Err`. Detras del puerto un no-2xx
/// vuelve como `Ok` --- con su cuerpo, que es la razon de que el puerto sea asi
/// ---, de modo que la decision hay que decirla. Dicha una vez, aqui.
///
/// Lo que se gana al decirla: el mensaje pasa de «http status: 404» a llevar el
/// texto con el que el servidor explica el rechazo. En un modulo cuyo trabajo
/// es hablar con Ollama, LM Studio, text-generation-webui y cualquier API
/// compatible con OpenAI, ese texto es casi siempre el diagnostico entero ---
/// «model not found», «context length exceeded», «invalid api key».
fn send_expecting_2xx(request: &HttpRequest, context: &'static str) -> Result<HttpResponse> {
    let response = UreqClient.send(request).context(context)?;
    response.error_for_status().context(context)?;
    Ok(response)
}

/// Abre un flujo por el puerto HTTP y **exige un 2xx antes de leer un trozo**.
///
/// Este es el invariante peligroso del modulo, y vive aqui por una razon
/// aprendida dos versiones antes: en V432 la misma comprobacion estaba escrita
/// en linea en los cuatro cierres de streaming de `providers.rs`, la mutacion
/// llevaba `occurrences = 4`, y **tres sobrevivieron** --- no porque fueran
/// inocuas, sino porque tres de las cuatro rutas no tenian ningun test.
///
/// Hay CINCO rutas de streaming en este modulo (cuatro directas y una que
/// construye la peticion por partes, para poner la `Authorization`), asi que
/// escribirlo en linea serian cinco copias y cinco tests. Extraido es **una
/// ocurrencia y un test**.
///
/// Lo que pasa sin el: detras del puerto un no-2xx vuelve como `Ok`, asi que el
/// cuerpo del rechazo se emitiria trozo a trozo **como si fuera lo que dijo el
/// modelo**. El usuario leeria una pagina de error creyendo que es la respuesta
/// del asistente, y nada en el programa se queja.
fn send_streaming_expecting_2xx(
    request: &HttpRequest,
    context: &'static str,
) -> Result<crate::http_client::HttpStream> {
    let mut stream = UreqClient.send_streaming(request).context(context)?;
    stream.error_for_status().context(context)?;
    Ok(stream)
}

/// Igual que [`send_expecting_2xx`] pero sin mensaje propio, para los seis
/// sitios que propagaban con un `?` a secas.
///
/// Se deja sin `context` a proposito: inventarle uno cambiaria el texto del
/// error que ve el llamante, y migrar un modulo detras del puerto no es sitio
/// para eso.
fn send_expecting_2xx_bare(request: &HttpRequest) -> Result<HttpResponse> {
    let response = UreqClient.send(request)?;
    response.error_for_status()?;
    Ok(response)
}

/// Ollama provider plugin
#[derive(Debug)]
pub struct OllamaProvider {
    /// Base URL (e.g., http://localhost:11434)
    pub base_url: String,
    /// Request timeout
    pub timeout: Duration,
    /// Whether the provider is currently available
    available: std::sync::atomic::AtomicBool,
}

impl OllamaProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(120),
            available: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Check if Ollama is running
    pub fn check_health(&self) -> bool {
        self.answers_within(Duration::from_secs(5))
    }

    fn answers_within(&self, wait: Duration) -> bool {
        let url = format!("{}/api/tags", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(wait)) {
            Ok(resp) => {
                let is_ok = resp.status == 200;
                self.available
                    .store(is_ok, std::sync::atomic::Ordering::SeqCst);
                is_ok
            }
            Err(_) => {
                self.available
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                false
            }
        }
    }

    fn build_messages(&self, messages: &[ChatMessage], system_prompt: &str) -> Vec<Value> {
        let mut result = Vec::new();

        // Add system prompt
        if !system_prompt.is_empty() {
            result.push(serde_json::json!({
                "role": "system",
                "content": system_prompt
            }));
        }

        // Add conversation messages
        for msg in messages {
            result.push(message_json(msg, WireFormat::Ollama));
        }

        result
    }
}

impl ProviderPlugin for OllamaProvider {
    fn name(&self) -> &str {
        "ollama"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_calling: true, // Ollama supports tool calling via /api/chat
            vision: true,       // Some models support vision
            embeddings: true,
            json_mode: true,
            system_prompt: true,
        }
    }

    fn is_available(&self) -> bool {
        self.check_health()
    }

    fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/api/tags", self.base_url);
        let resp = send_expecting_2xx(
            &HttpRequest::get(&url).timeout(self.timeout),
            "Failed to connect to Ollama",
        )?;

        let body: Value = resp.json()?;
        let models = body
            .get("models")
            .and_then(|m| m.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let name = m.get("name")?.as_str()?.to_string();
                        let size = m
                            .get("size")
                            .and_then(|s| s.as_u64())
                            .map(|s| format!("{:.1} GB", s as f64 / 1_073_741_824.0));

                        let mut model = ModelInfo::new(name, AiProvider::Ollama);
                        if let Some(s) = size {
                            model = model.with_size(s);
                        }
                        Some(model)
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(models)
    }

    fn generate(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        let url = format!("{}/api/chat", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);
        let options = options_for_all(config, system_prompt, messages);

        let payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "stream": false,
            "options": options,
        });

        let resp = send_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send request to Ollama",
        )?;

        let body: Value = resp.json()?;
        let content = text_of_answer(&body, "/message", "content")?;

        Ok(content)
    }

    fn generate_streaming(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
    ) -> Result<()> {
        let url = format!("{}/api/chat", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);
        let options = options_for_all(config, system_prompt, messages);

        let payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "stream": true,
            "options": options,
        });

        let resp = send_streaming_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send streaming request to Ollama",
        )?;

        relay_ollama(resp.body, tx, None)
    }

    fn generate_with_tools(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tools: &[ToolDefinition],
    ) -> Result<(String, Vec<ToolCall>)> {
        let url = format!("{}/api/chat", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let options = options_for_all(config, system_prompt, messages);
        // Build tool schemas in OpenAI-compatible format
        let tool_schemas: Vec<Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": t.to_openai_function()
                })
            })
            .collect();

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "stream": false,
            "options": options,
        });

        if !tool_schemas.is_empty() {
            payload["tools"] = Value::Array(tool_schemas);
        }

        let resp = send_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send tool request to Ollama",
        )?;

        let body: Value = resp.json()?;

        // Extract content from message (Ollama puts it directly on message, not choices[0])
        let content = text_of_answer(&body, "/message", "content")?;

        let tool_calls = tool_calls_of(&body, "/message", "ollama")?;

        Ok((content, tool_calls))
    }

    fn generate_embeddings(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/api/embed", self.base_url);
        let mut embeddings = Vec::new();

        for text in texts {
            let payload = serde_json::json!({
                "model": "nomic-embed-text",
                "input": text
            });

            let resp = send_expecting_2xx_bare(
                &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            )?;

            let body: Value = resp.json()?;
            embeddings.push(numbers(body.pointer("/embeddings/0"))?);
        }

        Ok(embeddings)
    }
}

// ============================================================================
// LM Studio Provider
// ============================================================================

/// LM Studio provider plugin (OpenAI-compatible API)
#[derive(Debug)]
pub struct LmStudioProvider {
    /// Base URL (e.g., http://localhost:1234)
    pub base_url: String,
    /// Request timeout
    pub timeout: Duration,
    /// Whether the provider is currently available
    available: std::sync::atomic::AtomicBool,
}

impl LmStudioProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(120),
            available: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Check if LM Studio is running
    pub fn check_health(&self) -> bool {
        self.answers_within(Duration::from_secs(5))
    }

    fn answers_within(&self, wait: Duration) -> bool {
        let url = format!("{}/v1/models", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(wait)) {
            Ok(resp) => {
                let is_ok = resp.status == 200;
                self.available
                    .store(is_ok, std::sync::atomic::Ordering::SeqCst);
                is_ok
            }
            Err(_) => {
                self.available
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                false
            }
        }
    }

    fn build_messages(&self, messages: &[ChatMessage], system_prompt: &str) -> Vec<Value> {
        let mut result = Vec::new();

        if !system_prompt.is_empty() {
            result.push(serde_json::json!({
                "role": "system",
                "content": system_prompt
            }));
        }

        for msg in messages {
            result.push(message_json(msg, WireFormat::OpenAi));
        }

        result
    }
}

impl ProviderPlugin for LmStudioProvider {
    fn name(&self) -> &str {
        "lm_studio"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_calling: false,
            vision: false,
            embeddings: false,
            json_mode: true,
            system_prompt: true,
        }
    }

    fn is_available(&self) -> bool {
        self.check_health()
    }

    fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/v1/models", self.base_url);
        let resp = send_expecting_2xx(
            &HttpRequest::get(&url).timeout(self.timeout),
            "Failed to connect to LM Studio",
        )?;

        let body: Value = resp.json()?;
        let models = body
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?.to_string();
                        Some(ModelInfo::new(id, AiProvider::LMStudio))
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(models)
    }

    fn generate(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": false
        });
        crate::providers::apply_openai_options(&mut payload, config);

        let resp = send_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send request to LM Studio",
        )?;

        let body: Value = resp.json()?;
        let content = text_of_answer(&body, "/choices/0/message", "content")?;

        Ok(content)
    }

    fn generate_streaming(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
    ) -> Result<()> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": true
        });
        crate::providers::apply_openai_options(&mut payload, config);

        let resp = send_streaming_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send streaming request to LM Studio",
        )?;

        relay_openai(resp.body, tx, None)
    }
}

// ============================================================================
// Text Generation WebUI Provider (oobabooga)
// ============================================================================

/// Text Generation WebUI (oobabooga) provider plugin
#[derive(Debug)]
pub struct TextGenWebUIProvider {
    /// Base URL (e.g., http://localhost:5000)
    pub base_url: String,
    /// Request timeout
    pub timeout: Duration,
    /// Whether the provider is currently available
    available: std::sync::atomic::AtomicBool,
}

impl TextGenWebUIProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(120),
            available: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Check if text-generation-webui is running
    pub fn check_health(&self) -> bool {
        self.answers_within(Duration::from_secs(5))
    }

    fn answers_within(&self, wait: Duration) -> bool {
        let url = format!("{}/v1/models", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(wait)) {
            Ok(resp) => {
                let is_ok = resp.status == 200;
                self.available
                    .store(is_ok, std::sync::atomic::Ordering::SeqCst);
                is_ok
            }
            Err(_) => {
                self.available
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                false
            }
        }
    }

    fn build_messages(&self, messages: &[ChatMessage], system_prompt: &str) -> Vec<Value> {
        let mut result = Vec::new();

        if !system_prompt.is_empty() {
            result.push(serde_json::json!({
                "role": "system",
                "content": system_prompt
            }));
        }

        for msg in messages {
            result.push(message_json(msg, WireFormat::OpenAi));
        }

        result
    }
}

impl ProviderPlugin for TextGenWebUIProvider {
    fn name(&self) -> &str {
        "text_gen_webui"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_calling: false,
            vision: false,
            embeddings: false,
            json_mode: false,
            system_prompt: true,
        }
    }

    fn is_available(&self) -> bool {
        self.check_health()
    }

    fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/v1/models", self.base_url);
        let resp = send_expecting_2xx(
            &HttpRequest::get(&url).timeout(self.timeout),
            "Failed to connect to text-generation-webui",
        )?;

        let body: Value = resp.json()?;
        let models = body
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?.to_string();
                        Some(ModelInfo::new(id, AiProvider::TextGenWebUI))
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(models)
    }

    fn generate(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": false
        });
        crate::providers::apply_openai_options(&mut payload, config);

        let resp = send_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send request to text-generation-webui",
        )?;

        let body: Value = resp.json()?;
        let content = text_of_answer(&body, "/choices/0/message", "content")?;

        Ok(content)
    }

    fn generate_streaming(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
    ) -> Result<()> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": true
        });
        crate::providers::apply_openai_options(&mut payload, config);

        let resp = send_streaming_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send streaming request to text-generation-webui",
        )?;

        relay_openai(resp.body, tx, None)
    }
}

// ============================================================================
// Prompt-Based Tool Fallback
// ============================================================================

/// Provides tool calling via prompt engineering for providers without native support.
///
/// This helper injects tool definitions into the system prompt and parses
/// JSON-formatted tool calls from the LLM's text output. This allows any
/// text-completion provider to participate in tool-calling workflows.
#[derive(Debug)]
pub struct PromptToolFallback;

impl PromptToolFallback {
    /// Builds an augmented system prompt with tool definitions injected.
    ///
    /// If `tools` is empty the original prompt is returned unchanged.
    pub fn build_tool_prompt(system_prompt: &str, tools: &[ToolDefinition]) -> String {
        if tools.is_empty() {
            return system_prompt.to_string();
        }

        let mut prompt = system_prompt.to_string();
        prompt.push_str("\n\nAvailable tools:\n");

        for tool in tools {
            let schema = tool.to_openai_function();
            if let Ok(pretty) = serde_json::to_string_pretty(&schema) {
                prompt.push_str(&pretty);
                prompt.push('\n');
            }
        }

        prompt.push_str(
            "\nTo call a tool, respond with a JSON block in this exact format:\n\
             ```json\n\
             {\"tool_call\": {\"name\": \"tool_name\", \"arguments\": {\"arg\": \"value\"}}}\n\
             ```\n\
             You may include multiple tool_call blocks if needed. \
             If you do not need to call a tool, respond normally.",
        );

        prompt
    }

    /// Parses tool calls from LLM text output.
    ///
    /// Looks for JSON objects containing a `"tool_call"` key. Accepts JSON
    /// both inline and inside fenced code blocks (````json ... ````).
    pub fn parse_tool_calls_from_text(response: &str) -> Vec<ToolCall> {
        let mut calls = Vec::new();
        let mut search = response;

        // Iterate through potential JSON objects in the response
        while let Some(start) = search.find('{') {
            if let Some(json_str) = Self::extract_json_object(&search[start..]) {
                if let Ok(parsed) = serde_json::from_str::<Value>(&json_str) {
                    if let Some(tc) = parsed.get("tool_call") {
                        if let Some(name) = tc.get("name").and_then(|n| n.as_str()) {
                            let arguments: HashMap<String, Value> = tc
                                .get("arguments")
                                .and_then(|a| serde_json::from_value(a.clone()).ok())
                                .unwrap_or_default();
                            calls.push(ToolCall {
                                name: name.to_string(),
                                arguments,
                                id: format!("fallback_call_{}", calls.len()),
                            });
                        }
                    }
                }
                // Advance past this JSON object
                let consumed = start + json_str.len();
                if consumed < search.len() {
                    search = &search[consumed..];
                } else {
                    break;
                }
            } else {
                // No valid JSON object found starting here, advance past this brace
                if start + 1 < search.len() {
                    search = &search[start + 1..];
                } else {
                    break;
                }
            }
        }

        calls
    }

    /// Extract a balanced JSON object starting from the first `{`.
    fn extract_json_object(s: &str) -> Option<String> {
        let bytes = s.as_bytes();
        if bytes.is_empty() || bytes[0] != b'{' {
            return None;
        }

        let mut depth = 0i32;
        let mut in_string = false;
        let mut escape_next = false;

        for (i, &b) in bytes.iter().enumerate() {
            if escape_next {
                escape_next = false;
                continue;
            }
            if b == b'\\' && in_string {
                escape_next = true;
                continue;
            }
            if b == b'"' {
                in_string = !in_string;
                continue;
            }
            if in_string {
                continue;
            }
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    return Some(s[..=i].to_string());
                }
            }
        }

        None
    }
}

// ============================================================================
// Kobold.cpp Provider
// ============================================================================

/// Kobold.cpp provider plugin
#[derive(Debug)]
pub struct KoboldCppProvider {
    /// Base URL (e.g., http://localhost:5001)
    pub base_url: String,
    /// Request timeout
    pub timeout: Duration,
    /// Whether the provider is currently available
    available: std::sync::atomic::AtomicBool,
}

impl KoboldCppProvider {
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(120),
            available: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Check if Kobold.cpp is running
    pub fn check_health(&self) -> bool {
        self.answers_within(Duration::from_secs(5))
    }

    fn answers_within(&self, wait: Duration) -> bool {
        let url = format!("{}/api/v1/model", self.base_url);
        match UreqClient.send(&HttpRequest::get(&url).timeout(wait)) {
            Ok(resp) => {
                let is_ok = resp.status == 200;
                self.available
                    .store(is_ok, std::sync::atomic::Ordering::SeqCst);
                is_ok
            }
            Err(_) => {
                self.available
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                false
            }
        }
    }

    fn format_prompt(&self, messages: &[ChatMessage], system_prompt: &str) -> String {
        let mut prompt = String::new();

        if !system_prompt.is_empty() {
            prompt.push_str(&format!("System: {}\n\n", system_prompt));
        }

        for msg in messages {
            let role = if msg.is_user() { "User" } else { "Assistant" };
            prompt.push_str(&format!("{}: {}\n\n", role, msg.content));
        }

        prompt.push_str("Assistant:");
        prompt
    }
}

impl ProviderPlugin for KoboldCppProvider {
    fn name(&self) -> &str {
        "kobold_cpp"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_calling: true, // Via prompt-based fallback
            vision: false,
            embeddings: false,
            json_mode: false,
            system_prompt: true,
        }
    }

    fn is_available(&self) -> bool {
        self.check_health()
    }

    fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/api/v1/model", self.base_url);
        let resp = send_expecting_2xx(
            &HttpRequest::get(&url).timeout(self.timeout),
            "Failed to connect to Kobold.cpp",
        )?;

        let body: Value = resp.json()?;
        // «Read Only» is what it says when it has none
        let name = body.get("result").and_then(|r| r.as_str());
        let name = name.filter(|name| !name.is_empty() && *name != "Read Only");
        let model = name.map(|name| ModelInfo::new(name, AiProvider::KoboldCpp));
        Ok(model.into_iter().collect())
    }

    fn generate(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        let url = format!("{}/api/v1/generate", self.base_url);
        let prompt = self.format_prompt(messages, system_prompt);

        let mut payload = serde_json::json!({
            "prompt": prompt,
            "max_length": config
                .max_reply_tokens
                .unwrap_or(crate::providers::KOBOLD_REPLY_TOKENS),
            "temperature": config.temperature,
        });
        if let Some(top_p) = config.top_p {
            payload["top_p"] = serde_json::json!(top_p);
        }
        crate::providers::put_sampling(&mut payload, config, crate::providers::KOBOLD_SAMPLING);

        let resp = send_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send request to Kobold.cpp",
        )?;

        let body: Value = resp.json()?;
        let content = text_of_answer(&body, "/results/0", "text")?;

        Ok(content.trim().to_string())
    }

    fn generate_streaming(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
    ) -> Result<()> {
        let url = format!("{}/api/extra/generate/stream", self.base_url);
        let prompt = self.format_prompt(messages, system_prompt);

        let mut payload = serde_json::json!({
            "prompt": prompt,
            "max_length": config
                .max_reply_tokens
                .unwrap_or(crate::providers::KOBOLD_REPLY_TOKENS),
            "temperature": config.temperature,
        });
        if let Some(top_p) = config.top_p {
            payload["top_p"] = serde_json::json!(top_p);
        }
        crate::providers::put_sampling(&mut payload, config, crate::providers::KOBOLD_SAMPLING);

        let resp = send_streaming_expecting_2xx(
            &HttpRequest::post_json(&url, &payload)?.timeout(self.timeout),
            "Failed to send streaming request to Kobold.cpp",
        )?;

        let reader = std::io::BufReader::new(resp.body);
        let mut full_response = String::new();

        use std::io::BufRead;
        for line in reader.lines() {
            let line = line?;
            let json = event_data(&line).map(serde_json::from_str::<Value>);
            if let Some(Ok(json)) = json {
                if let Some(token) = json.get("token").and_then(|t| t.as_str()) {
                    full_response.push_str(token);
                    let _ = tx.send(AiResponse::Chunk(token.to_string()));
                }
            }
        }

        let _ = tx.send(AiResponse::Complete(full_response));
        Ok(())
    }

    fn generate_with_tools(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tools: &[ToolDefinition],
    ) -> Result<(String, Vec<ToolCall>)> {
        let augmented_prompt = PromptToolFallback::build_tool_prompt(system_prompt, tools);
        let response = self.generate(config, messages, &augmented_prompt)?;
        let tool_calls = PromptToolFallback::parse_tool_calls_from_text(&response);
        Ok((response, tool_calls))
    }
}

// ============================================================================
// Generic OpenAI-Compatible Provider
// ============================================================================

/// Generic OpenAI-compatible provider plugin
#[derive(Debug)]
pub struct OpenAICompatibleProvider {
    /// Provider name
    provider_name: String,
    /// Base URL
    pub base_url: String,
    /// API key (optional for local providers)
    pub api_key: Option<String>,
    /// Request timeout
    pub timeout: Duration,
    /// Whether the provider is currently available
    available: std::sync::atomic::AtomicBool,
}

impl OpenAICompatibleProvider {
    pub fn new(name: &str, base_url: &str) -> Self {
        Self {
            provider_name: name.to_string(),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key: None,
            timeout: Duration::from_secs(120),
            available: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn with_api_key(mut self, api_key: &str) -> Self {
        self.api_key = Some(api_key.to_string());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Check if the provider is running
    pub fn check_health(&self) -> bool {
        self.answers_within(Duration::from_secs(5))
    }

    fn answers_within(&self, wait: Duration) -> bool {
        let url = format!("{}/v1/models", self.base_url);
        let mut req = HttpRequest::get(&url).timeout(wait);

        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        match UreqClient.send(&req) {
            Ok(resp) => {
                let is_ok = resp.status == 200;
                self.available
                    .store(is_ok, std::sync::atomic::Ordering::SeqCst);
                is_ok
            }
            Err(_) => {
                self.available
                    .store(false, std::sync::atomic::Ordering::SeqCst);
                false
            }
        }
    }

    fn build_messages(&self, messages: &[ChatMessage], system_prompt: &str) -> Vec<Value> {
        let mut result = Vec::new();

        if !system_prompt.is_empty() {
            result.push(serde_json::json!({
                "role": "system",
                "content": system_prompt
            }));
        }

        for msg in messages {
            result.push(message_json(msg, WireFormat::OpenAi));
        }

        result
    }
}

impl ProviderPlugin for OpenAICompatibleProvider {
    fn name(&self) -> &str {
        &self.provider_name
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: true,
            tool_calling: true,
            vision: false,
            embeddings: true,
            json_mode: true,
            system_prompt: true,
        }
    }

    fn is_available(&self) -> bool {
        self.check_health()
    }

    fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/v1/models", self.base_url);
        let mut req = HttpRequest::get(&url).timeout(self.timeout);

        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = send_expecting_2xx(&req, "Failed to connect to OpenAI-compatible API")?;

        let body: Value = resp.json()?;
        let base_url = self.base_url.clone();
        let models = body
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?.to_string();
                        Some(ModelInfo::new(
                            id,
                            AiProvider::OpenAICompatible {
                                base_url: base_url.clone(),
                            },
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(models)
    }

    fn generate(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": false
        });
        crate::providers::apply_openai_options(&mut payload, config);

        let mut req = HttpRequest::new(HttpMethod::Post, &url).timeout(self.timeout);

        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = send_expecting_2xx(&req.json(&payload)?, "Failed to send request")?;

        let body: Value = resp.json()?;
        let content = text_of_answer(&body, "/choices/0/message", "content")?;

        Ok(content)
    }

    fn generate_streaming(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tx: &Sender<AiResponse>,
    ) -> Result<()> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": true
        });
        crate::providers::apply_openai_options(&mut payload, config);

        let mut req = HttpRequest::new(HttpMethod::Post, &url).timeout(self.timeout);

        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp =
            send_streaming_expecting_2xx(&req.json(&payload)?, "Failed to send streaming request")?;

        relay_openai(resp.body, tx, None)
    }

    fn generate_with_tools(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tools: &[ToolDefinition],
    ) -> Result<(String, Vec<ToolCall>)> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let msgs = self.build_messages(messages, system_prompt);

        let tool_schemas: Vec<Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": t.to_openai_function()
                })
            })
            .collect();

        let mut payload = serde_json::json!({
            "model": config.selected_model,
            "messages": msgs,
            "temperature": config.temperature,
            "stream": false
        });
        crate::providers::apply_openai_options(&mut payload, config);

        if !tool_schemas.is_empty() {
            payload["tools"] = Value::Array(tool_schemas);
        }

        let mut req = HttpRequest::new(HttpMethod::Post, &url).timeout(self.timeout);

        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = send_expecting_2xx(&req.json(&payload)?, "Failed to send request with tools")?;

        let body: Value = resp.json()?;

        // Extract content
        let content = text_of_answer(&body, "/choices/0/message", "content")?;

        let tool_calls = tool_calls_of(&body, "/choices/0/message", "openai")?;

        Ok((content, tool_calls))
    }

    fn generate_embeddings(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!("{}/v1/embeddings", self.base_url);

        let mut req = HttpRequest::new(HttpMethod::Post, &url).timeout(self.timeout);

        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let payload = serde_json::json!({
            "model": "text-embedding-ada-002",
            "input": texts
        });

        let resp = send_expecting_2xx_bare(&req.json(&payload)?)?;
        let body: Value = resp.json()?;

        let found = body.get("data").and_then(|d| d.as_array());
        let found = found
            .into_iter()
            .flatten()
            .map(|item| item.get("embedding"));
        one_for_each(texts, found)
    }
}

// ============================================================================
// Auto-Discovery
// ============================================================================

/// Provider discovery configuration
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct DiscoveryConfig {
    /// Check Ollama at default port
    pub check_ollama: bool,
    /// Ollama URL
    pub ollama_url: String,
    /// Check LM Studio at default port
    pub check_lm_studio: bool,
    /// LM Studio URL
    pub lm_studio_url: String,
    /// Check text-generation-webui at default port
    pub check_text_gen_webui: bool,
    /// text-generation-webui URL
    pub text_gen_webui_url: String,
    /// Check Kobold.cpp at default port
    pub check_kobold_cpp: bool,
    /// Kobold.cpp URL
    pub kobold_cpp_url: String,
    /// How long each one has to answer that it is there. What it generates later
    /// has the timeout of its own provider.
    pub timeout: Duration,
}

with_setters!(DiscoveryConfig {
    with_check_ollama -> check_ollama: bool,
    with_ollama_url -> ollama_url: String,
    with_check_lm_studio -> check_lm_studio: bool,
    with_lm_studio_url -> lm_studio_url: String,
    with_check_text_gen_webui -> check_text_gen_webui: bool,
    with_text_gen_webui_url -> text_gen_webui_url: String,
    with_check_kobold_cpp -> check_kobold_cpp: bool,
    with_kobold_cpp_url -> kobold_cpp_url: String,
    with_timeout -> timeout: Duration,
});

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            check_ollama: true,
            ollama_url: "http://localhost:11434".to_string(),
            check_lm_studio: true,
            lm_studio_url: "http://localhost:1234".to_string(),
            check_text_gen_webui: true,
            text_gen_webui_url: "http://localhost:5000".to_string(),
            check_kobold_cpp: true,
            kobold_cpp_url: "http://localhost:5001".to_string(),
            timeout: Duration::from_secs(5),
        }
    }
}

/// Discover available LLM providers
pub fn discover_providers(config: &DiscoveryConfig) -> Vec<Box<dyn ProviderPlugin>> {
    let mut providers: Vec<Box<dyn ProviderPlugin>> = Vec::new();

    // Check Ollama
    if config.check_ollama {
        let provider = OllamaProvider::new(&config.ollama_url);
        if provider.answers_within(config.timeout) {
            providers.push(Box::new(provider));
        }
    }

    // Check LM Studio
    if config.check_lm_studio {
        let provider = LmStudioProvider::new(&config.lm_studio_url);
        if provider.answers_within(config.timeout) {
            providers.push(Box::new(provider));
        }
    }

    // Check text-generation-webui
    if config.check_text_gen_webui {
        let provider = TextGenWebUIProvider::new(&config.text_gen_webui_url);
        if provider.answers_within(config.timeout) {
            providers.push(Box::new(provider));
        }
    }

    // Check Kobold.cpp
    if config.check_kobold_cpp {
        let provider = KoboldCppProvider::new(&config.kobold_cpp_url);
        if provider.answers_within(config.timeout) {
            providers.push(Box::new(provider));
        }
    }

    providers
}

/// Create a registry with all discovered providers
pub fn create_registry_with_discovery(config: &DiscoveryConfig) -> crate::tools::ProviderRegistry {
    let mut registry = crate::tools::ProviderRegistry::new();

    for provider in discover_providers(config) {
        registry.register(provider);
    }

    registry
}

// ============================================================================
// Cloud Provider Presets (OpenAI-compatible endpoints)
// ============================================================================

impl OpenAICompatibleProvider {
    /// Create a Groq provider (fast inference, OpenAI-compatible).
    /// API key from `GROQ_API_KEY` env var or provided directly.
    pub fn groq() -> Self {
        let api_key = std::env::var("GROQ_API_KEY").ok();
        let mut provider = Self::new("groq", "https://api.groq.com/openai");
        if let Some(key) = api_key {
            provider.api_key = Some(key);
        }
        provider
    }

    /// Create a Together AI provider (hosted open-source models).
    /// API key from `TOGETHER_API_KEY` env var.
    pub fn together() -> Self {
        let api_key = std::env::var("TOGETHER_API_KEY").ok();
        let mut provider = Self::new("together", "https://api.together.xyz");
        if let Some(key) = api_key {
            provider.api_key = Some(key);
        }
        provider
    }

    /// Create a Fireworks AI provider (optimized inference).
    /// API key from `FIREWORKS_API_KEY` env var.
    pub fn fireworks() -> Self {
        let api_key = std::env::var("FIREWORKS_API_KEY").ok();
        let mut provider = Self::new("fireworks", "https://api.fireworks.ai/inference");
        if let Some(key) = api_key {
            provider.api_key = Some(key);
        }
        provider
    }

    /// Create a DeepSeek provider (strong coding models).
    /// API key from `DEEPSEEK_API_KEY` env var.
    pub fn deepseek() -> Self {
        let api_key = std::env::var("DEEPSEEK_API_KEY").ok();
        let mut provider = Self::new("deepseek", "https://api.deepseek.com");
        if let Some(key) = api_key {
            provider.api_key = Some(key);
        }
        provider
    }

    /// Create a vLLM provider (local high-performance inference server).
    /// No auth required by default.
    pub fn vllm(url: &str) -> Self {
        Self::new("vllm", url)
    }

    /// Create a Mistral AI provider.
    /// API key from `MISTRAL_API_KEY` env var.
    pub fn mistral() -> Self {
        let api_key = std::env::var("MISTRAL_API_KEY").ok();
        let mut provider = Self::new("mistral", "https://api.mistral.ai");
        if let Some(key) = api_key {
            provider.api_key = Some(key);
        }
        provider
    }

    /// Create a Perplexity API provider.
    ///
    /// Uses PERPLEXITY_API_KEY from environment.
    pub fn perplexity() -> Self {
        Self::from_env(
            "Perplexity",
            "https://api.perplexity.ai",
            "PERPLEXITY_API_KEY",
        )
    }

    /// Create an OpenRouter API provider.
    ///
    /// Uses OPENROUTER_API_KEY from environment.
    pub fn openrouter() -> Self {
        Self::from_env(
            "OpenRouter",
            "https://openrouter.ai/api",
            "OPENROUTER_API_KEY",
        )
    }

    /// Create a provider from environment variable name and base URL.
    pub fn from_env(name: &str, base_url: &str, env_var: &str) -> Self {
        let api_key = std::env::var(env_var).ok();
        let mut provider = Self::new(name, base_url);
        if let Some(key) = api_key {
            provider.api_key = Some(key);
        }
        provider
    }
}

/// HuggingFace Inference API provider.
///
/// Uses the HuggingFace Inference API for text generation and embeddings.
/// API key from `HF_TOKEN` env var.
#[derive(Debug)]
pub struct HuggingFaceInferenceProvider {
    api_key: Option<String>,
    model: String,
    timeout: Duration,
    available: std::sync::atomic::AtomicBool,
}

impl HuggingFaceInferenceProvider {
    pub fn new(model: &str) -> Self {
        Self {
            api_key: std::env::var("HF_TOKEN").ok(),
            model: model.to_string(),
            timeout: Duration::from_secs(120),
            available: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn with_api_key(mut self, key: &str) -> Self {
        self.api_key = Some(key.to_string());
        self
    }

    pub fn with_model(mut self, model: &str) -> Self {
        self.model = model.to_string();
        self
    }

    fn base_url(&self) -> String {
        format!("https://api-inference.huggingface.co/models/{}", self.model)
    }
}

impl ProviderPlugin for HuggingFaceInferenceProvider {
    fn name(&self) -> &str {
        "huggingface"
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            streaming: false,
            tool_calling: false,
            vision: false,
            embeddings: true,
            json_mode: false,
            system_prompt: false,
        }
    }

    fn is_available(&self) -> bool {
        self.available.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = "https://huggingface.co/api/models?pipeline_tag=text-generation&sort=downloads&limit=20";
        let mut req = HttpRequest::get(url).timeout(Duration::from_secs(10));
        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = send_expecting_2xx_bare(&req)?;
        let body: Value = resp.json()?;

        let models = body
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let id = m.get("id")?.as_str()?;
                        let downloads = m.get("downloads").and_then(|d| d.as_u64()).unwrap_or(0);
                        Some(ModelInfo {
                            name: id.to_string(),
                            provider: AiProvider::OpenAICompatible {
                                base_url: "https://api-inference.huggingface.co".to_string(),
                            },
                            size: Some(format!("{} downloads", downloads)),
                            modified_at: None,
                            capabilities: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(models)
    }

    fn generate(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
    ) -> Result<String> {
        let url = self.base_url();

        // Build prompt from messages
        let mut prompt = String::new();
        if !system_prompt.is_empty() {
            prompt.push_str(system_prompt);
            prompt.push_str("\n\n");
        }
        for msg in messages {
            let role = if msg.is_user() { "User" } else { "Assistant" };
            prompt.push_str(&format!("{}: {}\n", role, msg.content));
        }
        prompt.push_str("Assistant: ");

        let payload = serde_json::json!({
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": config.max_reply_tokens.unwrap_or(1024),
                "temperature": config.temperature,
                "return_full_text": false
            }
        });

        let mut req = HttpRequest::new(HttpMethod::Post, &url).timeout(self.timeout);
        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = send_expecting_2xx_bare(&req.json(&payload)?)?;
        let body: Value = resp.json()?;

        // HF returns array of generated texts
        let text = text_of_answer(&body, "/0", "generated_text")?;

        self.available
            .store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(text)
    }

    fn generate_streaming(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tx: &std::sync::mpsc::Sender<AiResponse>,
    ) -> Result<()> {
        // HF Inference API doesn't support streaming for most models
        let response = self.generate(config, messages, system_prompt)?;
        let _ = tx.send(AiResponse::Complete(response));
        Ok(())
    }

    fn generate_with_tools(
        &self,
        config: &AiConfig,
        messages: &[ChatMessage],
        system_prompt: &str,
        tools: &[ToolDefinition],
    ) -> Result<(String, Vec<ToolCall>)> {
        // It does not take tools: they are told to the model, as to Kobold.cpp
        let system_prompt = PromptToolFallback::build_tool_prompt(system_prompt, tools);
        let response = self.generate(config, messages, &system_prompt)?;
        let calls = PromptToolFallback::parse_tool_calls_from_text(&response);
        Ok((response, calls))
    }

    fn generate_embeddings(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let url = format!(
            "https://api-inference.huggingface.co/models/sentence-transformers/all-MiniLM-L6-v2"
        );

        let payload = serde_json::json!({
            "inputs": texts
        });

        let mut req = HttpRequest::new(HttpMethod::Post, &url).timeout(self.timeout);
        if let Some(ref key) = self.api_key {
            req = req.header("Authorization", &format!("Bearer {}", key));
        }

        let resp = send_expecting_2xx_bare(&req.json(&payload)?)?;
        let body: Value = resp.json()?;

        one_for_each(texts, body.as_array().into_iter().flatten().map(Some))
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// El invariante peligroso de este modulo: un no-2xx **no se emite como si
    /// fuera lo que dijo el modelo**.
    ///
    /// Antes del puerto lo garantizaba `send_json(..)?`, que convertia el no-2xx
    /// en `Err`. Detras del puerto llega como `Ok`, asi que sin el filtro de
    /// `send_streaming_expecting_2xx` el cuerpo del rechazo se emitiria trozo a
    /// trozo y el usuario leeria una pagina de error creyendo que es la
    /// respuesta del asistente.
    ///
    /// UN test y no cinco porque la comprobacion esta **extraida**: hay cinco
    /// rutas de streaming en el modulo y todas pasan por el mismo ayudante. En
    /// V432, con la misma comprobacion escrita en linea cuatro veces, tres de
    /// las cuatro mutaciones sobrevivieron por falta de test.
    #[test]
    fn test_streaming_does_not_emit_an_error_body_as_model_output() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(500, "model runner crashed");

        let provider = OllamaProvider::new(&server.url());
        let (tx, rx) = std::sync::mpsc::channel();
        let err = provider
            .generate_streaming(
                &AiConfig::default(),
                &[ChatMessage::user("hola")],
                "eres un asistente",
                &tx,
            )
            .expect_err("un 500 es un error, no una respuesta");

        let text = format!("{:#}", err);
        assert!(text.contains("500"), "el estado va en el mensaje: {}", text);
        assert!(
            text.contains("model runner crashed"),
            "y el CUERPO tambien, que es donde el servidor explica el rechazo: {}",
            text
        );
        assert!(
            rx.try_recv().is_err(),
            "no debe emitirse ni un trozo cuando el servidor contesta 500"
        );
    }

    /// Un backend que contesta 500 NO esta disponible.
    ///
    /// Los cinco sondeos de este modulo ya comparaban el estado a mano
    /// (`== 200`), asi que son los unicos del barrido que no cambiaban de
    /// sentido al cruzar el puerto --- y estos tests fijan justo eso, para que
    /// el `== 200` no se relaje a un `Ok(_)` al tocarlo manana.
    ///
    /// **Cinco tests**, uno por proveedor, porque la comparacion esta escrita en
    /// linea cinco veces (la mutacion M17 lleva `occurrences = 5`). Al contrario
    /// que el invariante de streaming, aqui no se puede extraer sin tocar cinco
    /// `impl` ajenos a esta migracion: el sondeo de cada proveedor construye su
    /// propia URL y, en uno, su propia cabecera de autorizacion.
    fn assert_500_is_not_available(make: impl FnOnce(String) -> Box<dyn ProviderPlugin>) {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(500, "internal error");

        let provider = make(server.url());
        assert!(
            !provider.is_available(),
            "un 500 no es un backend disponible"
        );
    }

    #[test]
    fn test_ollama_is_not_available_on_500() {
        assert_500_is_not_available(|url| Box::new(OllamaProvider::new(&url)));
    }

    #[test]
    fn test_lm_studio_is_not_available_on_500() {
        assert_500_is_not_available(|url| Box::new(LmStudioProvider::new(&url)));
    }

    #[test]
    fn test_text_gen_webui_is_not_available_on_500() {
        assert_500_is_not_available(|url| Box::new(TextGenWebUIProvider::new(&url)));
    }

    #[test]
    fn test_kobold_is_not_available_on_500() {
        assert_500_is_not_available(|url| Box::new(KoboldCppProvider::new(&url)));
    }

    #[test]
    fn test_openai_compatible_is_not_available_on_500() {
        assert_500_is_not_available(|url| Box::new(OpenAICompatibleProvider::new("prueba", &url)));
    }

    /// Y el tercer camino: los cinco sitios que propagaban con un `?` a secas.
    ///
    /// Pasan por `send_expecting_2xx_bare`, que no les pone mensaje propio
    /// --- inventarles uno cambiaria el error que ve el llamante --- pero SI
    /// exige el 2xx. Sin eso, `generate_embeddings` devolveria `Ok` con un
    /// vector vacio por cada texto: un embedding que no existe, con el que una
    /// busqueda semantica puntuaria.
    #[test]
    fn test_embeddings_do_not_come_back_empty_from_a_500() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(500, "embedding model not loaded");

        let provider = OllamaProvider::new(&server.url());
        let err = provider
            .generate_embeddings(&["hola"])
            .expect_err("un 500 es un error, no un embedding");

        let text = format!("{:#}", err);
        assert!(text.contains("500"), "el estado va en el mensaje: {}", text);
    }

    /// Lo que se GANA con el puerto, no solo lo que se conserva: el motivo.
    ///
    /// `ureq` 3 mete el no-2xx en un `Error::StatusCode(u16)` que **no lleva la
    /// respuesta**, asi que el texto con el que el servidor explica el rechazo
    /// --- «model not found», «context length exceeded» --- no llegaba a ningun
    /// sitio. Ahora viaja en el mensaje.
    #[test]
    fn test_a_rejection_carries_the_body_that_explains_it() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(404, "model \"llama3.1:8b\" not found, try pulling it first");

        let provider = OllamaProvider::new(&server.url());
        let err = provider
            .generate(
                &AiConfig::default(),
                &[ChatMessage::user("hola")],
                "eres un asistente",
            )
            .expect_err("un 404 sigue siendo un error");

        let text = format!("{:#}", err);
        assert!(text.contains("404"), "el estado: {}", text);
        assert!(
            text.contains("not found, try pulling it first"),
            "el consejo del servidor es casi todo el diagnostico: {}",
            text
        );
    }

    #[test]
    fn test_ollama_provider_creation() {
        let provider = OllamaProvider::new("http://localhost:11434");
        assert_eq!(provider.name(), "ollama");
        assert!(provider.capabilities().streaming);
    }

    #[test]
    fn test_lm_studio_provider_creation() {
        let provider = LmStudioProvider::new("http://localhost:1234");
        assert_eq!(provider.name(), "lm_studio");
        assert!(provider.capabilities().streaming);
    }

    #[test]
    fn test_openai_compatible_provider() {
        let provider = OpenAICompatibleProvider::new("custom", "http://localhost:8080")
            .with_api_key("test-key");
        assert_eq!(provider.name(), "custom");
        assert!(provider.capabilities().tool_calling);
    }

    #[test]
    fn test_discovery_config_default() {
        let config = DiscoveryConfig::default();
        assert!(config.check_ollama);
        assert!(config.check_lm_studio);
        assert_eq!(config.ollama_url, "http://localhost:11434");
    }

    #[test]
    fn test_groq_preset() {
        let provider = OpenAICompatibleProvider::groq();
        assert_eq!(provider.name(), "groq");
        assert_eq!(provider.base_url, "https://api.groq.com/openai");
    }

    #[test]
    fn test_together_preset() {
        let provider = OpenAICompatibleProvider::together();
        assert_eq!(provider.name(), "together");
        assert_eq!(provider.base_url, "https://api.together.xyz");
    }

    #[test]
    fn test_fireworks_preset() {
        let provider = OpenAICompatibleProvider::fireworks();
        assert_eq!(provider.name(), "fireworks");
        assert!(provider.base_url.contains("fireworks.ai"));
    }

    #[test]
    fn test_deepseek_preset() {
        let provider = OpenAICompatibleProvider::deepseek();
        assert_eq!(provider.name(), "deepseek");
        assert!(provider.base_url.contains("deepseek.com"));
    }

    #[test]
    fn test_vllm_preset() {
        let provider = OpenAICompatibleProvider::vllm("http://gpu-server:8000");
        assert_eq!(provider.name(), "vllm");
        assert_eq!(provider.base_url, "http://gpu-server:8000");
        assert!(provider.api_key.is_none());
    }

    #[test]
    fn test_mistral_preset() {
        let provider = OpenAICompatibleProvider::mistral();
        assert_eq!(provider.name(), "mistral");
        assert!(provider.base_url.contains("mistral.ai"));
    }

    #[test]
    fn test_from_env_preset() {
        let provider = OpenAICompatibleProvider::from_env(
            "custom_cloud",
            "https://my-api.example.com",
            "MY_API_KEY_THAT_DOES_NOT_EXIST",
        );
        assert_eq!(provider.name(), "custom_cloud");
        assert_eq!(provider.base_url, "https://my-api.example.com");
        // Env var doesn't exist, so no key
        assert!(provider.api_key.is_none());
    }

    #[test]
    fn test_huggingface_provider_creation() {
        let provider = HuggingFaceInferenceProvider::new("gpt2")
            .with_api_key("test-key")
            .with_model("meta-llama/Llama-2-7b");
        assert_eq!(provider.name(), "huggingface");
        assert!(provider.capabilities().embeddings);
        assert!(!provider.capabilities().streaming);
        assert!(!provider.capabilities().tool_calling);
    }

    // ====================================================================
    // PromptToolFallback tests
    // ====================================================================

    #[test]
    fn test_prompt_tool_fallback_build_prompt() {
        let tool = ToolDefinition::new("get_weather", "Get the current weather");
        let result = PromptToolFallback::build_tool_prompt("You are a helpful assistant.", &[tool]);
        assert!(result.starts_with("You are a helpful assistant."));
        assert!(result.contains("Available tools:"));
        assert!(result.contains("get_weather"));
        assert!(result.contains("tool_call"));
    }

    #[test]
    fn test_prompt_tool_fallback_build_prompt_no_tools() {
        let result = PromptToolFallback::build_tool_prompt("You are a helpful assistant.", &[]);
        assert_eq!(result, "You are a helpful assistant.");
    }

    #[test]
    fn test_prompt_tool_fallback_parse_tool_call() {
        let response = r#"I'll check the weather for you.
{"tool_call": {"name": "get_weather", "arguments": {"city": "London"}}}
"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments.get("city").and_then(|v| v.as_str()),
            Some("London")
        );
        assert_eq!(calls[0].id, "fallback_call_0");
    }

    #[test]
    fn test_prompt_tool_fallback_parse_tool_call_in_code_block() {
        let response = r#"Let me look that up.
```json
{"tool_call": {"name": "search", "arguments": {"query": "rust programming"}}}
```
"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "search");
        assert_eq!(
            calls[0].arguments.get("query").and_then(|v| v.as_str()),
            Some("rust programming")
        );
    }

    #[test]
    fn test_prompt_tool_fallback_parse_no_tool_calls() {
        let response = "The weather in London is currently sunny with a high of 22C.";
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert!(calls.is_empty());
    }

    #[test]
    fn test_prompt_tool_fallback_parse_multiple_tool_calls() {
        let response = r#"I need to check two things.
{"tool_call": {"name": "get_weather", "arguments": {"city": "London"}}}
And also:
{"tool_call": {"name": "get_time", "arguments": {"timezone": "UTC"}}}
"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[0].id, "fallback_call_0");
        assert_eq!(calls[1].id, "fallback_call_1");
    }

    // ====================================================================
    // Ollama tool calling tests
    // ====================================================================

    #[test]
    fn test_ollama_tool_schema_building() {
        let tool = ToolDefinition::new("get_weather", "Get the current weather");
        let schema = tool.to_openai_function();
        assert_eq!(schema.get("name").unwrap().as_str().unwrap(), "get_weather");
        assert_eq!(
            schema.get("description").unwrap().as_str().unwrap(),
            "Get the current weather"
        );
        assert!(schema.get("parameters").is_some());
        assert_eq!(
            schema
                .get("parameters")
                .unwrap()
                .get("type")
                .unwrap()
                .as_str()
                .unwrap(),
            "object"
        );
    }

    #[test]
    fn test_ollama_tool_call_response_parsing() {
        // Simulate Ollama's response format (tool_calls directly on message, not choices)
        let response_json: Value = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Paris", "units": "celsius"}
                        }
                    }
                ]
            },
            "done": true
        });

        // Parse the same way the implementation does
        let tool_calls: Vec<ToolCall> = if let Some(tc_array) = response_json
            .get("message")
            .and_then(|m| m.get("tool_calls"))
            .and_then(|t| t.as_array())
        {
            tc_array
                .iter()
                .enumerate()
                .filter_map(|(i, tc)| {
                    let function = tc.get("function")?;
                    let name = function.get("name")?.as_str()?.to_string();
                    let arguments: HashMap<String, Value> =
                        if let Some(args_obj) = function.get("arguments") {
                            if let Some(s) = args_obj.as_str() {
                                serde_json::from_str(s).unwrap_or_default()
                            } else {
                                serde_json::from_value(args_obj.clone()).unwrap_or_default()
                            }
                        } else {
                            HashMap::new()
                        };
                    Some(ToolCall {
                        name,
                        arguments,
                        id: format!("ollama_call_{}", i),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "get_weather");
        assert_eq!(
            tool_calls[0].arguments.get("city").and_then(|v| v.as_str()),
            Some("Paris")
        );
        assert_eq!(
            tool_calls[0]
                .arguments
                .get("units")
                .and_then(|v| v.as_str()),
            Some("celsius")
        );
        assert_eq!(tool_calls[0].id, "ollama_call_0");
    }

    // ====================================================================
    // Capability flag tests
    // ====================================================================

    #[test]
    fn test_kobold_capabilities_updated() {
        let provider = KoboldCppProvider::new("http://localhost:5001");
        assert!(
            provider.capabilities().tool_calling,
            "KoboldCpp should report tool_calling: true (via prompt fallback)"
        );
    }

    #[test]
    fn test_ollama_capabilities_updated() {
        let provider = OllamaProvider::new("http://localhost:11434");
        assert!(
            provider.capabilities().tool_calling,
            "Ollama should report tool_calling: true"
        );
    }

    // ====================================================================
    // NEW: URL trailing-slash trimming
    // ====================================================================

    #[test]
    fn test_ollama_url_trailing_slash_trimmed() {
        let provider = OllamaProvider::new("http://localhost:11434/");
        assert_eq!(provider.base_url, "http://localhost:11434");
    }

    #[test]
    fn test_lm_studio_url_trailing_slash_trimmed() {
        let provider = LmStudioProvider::new("http://localhost:1234/");
        assert_eq!(provider.base_url, "http://localhost:1234");
    }

    #[test]
    fn test_text_gen_webui_url_trailing_slash_trimmed() {
        let provider = TextGenWebUIProvider::new("http://localhost:5000/");
        assert_eq!(provider.base_url, "http://localhost:5000");
    }

    #[test]
    fn test_kobold_url_trailing_slash_trimmed() {
        let provider = KoboldCppProvider::new("http://localhost:5001/");
        assert_eq!(provider.base_url, "http://localhost:5001");
    }

    #[test]
    fn test_openai_compatible_url_trailing_slash_trimmed() {
        let provider = OpenAICompatibleProvider::new("test", "http://example.com/v1/");
        assert_eq!(provider.base_url, "http://example.com/v1");
    }

    // ====================================================================
    // NEW: with_timeout builder chains
    // ====================================================================

    #[test]
    fn test_ollama_with_timeout() {
        let provider =
            OllamaProvider::new("http://localhost:11434").with_timeout(Duration::from_secs(30));
        assert_eq!(provider.timeout, Duration::from_secs(30));
    }

    #[test]
    fn test_lm_studio_with_timeout() {
        let provider =
            LmStudioProvider::new("http://localhost:1234").with_timeout(Duration::from_secs(60));
        assert_eq!(provider.timeout, Duration::from_secs(60));
    }

    #[test]
    fn test_text_gen_webui_with_timeout() {
        let provider = TextGenWebUIProvider::new("http://localhost:5000")
            .with_timeout(Duration::from_secs(45));
        assert_eq!(provider.timeout, Duration::from_secs(45));
    }

    #[test]
    fn test_kobold_with_timeout() {
        let provider =
            KoboldCppProvider::new("http://localhost:5001").with_timeout(Duration::from_secs(90));
        assert_eq!(provider.timeout, Duration::from_secs(90));
    }

    #[test]
    fn test_openai_compatible_with_timeout() {
        let provider = OpenAICompatibleProvider::new("test", "http://example.com")
            .with_timeout(Duration::from_secs(15));
        assert_eq!(provider.timeout, Duration::from_secs(15));
    }

    // ====================================================================
    // NEW: Default timeout values (should be 120s)
    // ====================================================================

    #[test]
    fn test_default_timeout_all_providers() {
        let expected = Duration::from_secs(120);
        assert_eq!(OllamaProvider::new("http://x").timeout, expected);
        assert_eq!(LmStudioProvider::new("http://x").timeout, expected);
        assert_eq!(TextGenWebUIProvider::new("http://x").timeout, expected);
        assert_eq!(KoboldCppProvider::new("http://x").timeout, expected);
        assert_eq!(
            OpenAICompatibleProvider::new("t", "http://x").timeout,
            expected
        );
    }

    // ====================================================================
    // NEW: TextGenWebUIProvider creation + ProviderPlugin impl
    // ====================================================================

    #[test]
    fn test_text_gen_webui_provider_creation() {
        let provider = TextGenWebUIProvider::new("http://localhost:5000");
        assert_eq!(provider.name(), "text_gen_webui");
        assert_eq!(provider.base_url, "http://localhost:5000");
    }

    #[test]
    fn test_text_gen_webui_capabilities() {
        let caps = TextGenWebUIProvider::new("http://localhost:5000").capabilities();
        assert!(caps.streaming);
        assert!(!caps.tool_calling);
        assert!(!caps.vision);
        assert!(!caps.embeddings);
        assert!(!caps.json_mode);
        assert!(caps.system_prompt);
    }

    // ====================================================================
    // NEW: KoboldCppProvider creation
    // ====================================================================

    #[test]
    fn test_kobold_provider_creation() {
        let provider = KoboldCppProvider::new("http://localhost:5001");
        assert_eq!(provider.name(), "kobold_cpp");
        assert_eq!(provider.base_url, "http://localhost:5001");
    }

    // ====================================================================
    // NEW: Full capability flag coverage per provider
    // ====================================================================

    #[test]
    fn test_ollama_all_capabilities() {
        let caps = OllamaProvider::new("http://localhost:11434").capabilities();
        assert!(caps.streaming);
        assert!(caps.tool_calling);
        assert!(caps.vision);
        assert!(caps.embeddings);
        assert!(caps.json_mode);
        assert!(caps.system_prompt);
    }

    #[test]
    fn test_lm_studio_all_capabilities() {
        let caps = LmStudioProvider::new("http://localhost:1234").capabilities();
        assert!(caps.streaming);
        assert!(!caps.tool_calling);
        assert!(!caps.vision);
        assert!(!caps.embeddings);
        assert!(caps.json_mode);
        assert!(caps.system_prompt);
    }

    #[test]
    fn test_kobold_all_capabilities() {
        let caps = KoboldCppProvider::new("http://localhost:5001").capabilities();
        assert!(caps.streaming);
        assert!(caps.tool_calling);
        assert!(!caps.vision);
        assert!(!caps.embeddings);
        assert!(!caps.json_mode);
        assert!(caps.system_prompt);
    }

    #[test]
    fn test_openai_compatible_all_capabilities() {
        let caps = OpenAICompatibleProvider::new("test", "http://x").capabilities();
        assert!(caps.streaming);
        assert!(caps.tool_calling);
        assert!(!caps.vision);
        assert!(caps.embeddings);
        assert!(caps.json_mode);
        assert!(caps.system_prompt);
    }

    #[test]
    fn test_huggingface_all_capabilities() {
        let caps = HuggingFaceInferenceProvider::new("gpt2").capabilities();
        assert!(!caps.streaming);
        assert!(!caps.tool_calling);
        assert!(!caps.vision);
        assert!(caps.embeddings);
        assert!(!caps.json_mode);
        assert!(!caps.system_prompt);
    }

    // ====================================================================
    // NEW: HuggingFace base_url construction
    // ====================================================================

    #[test]
    fn test_huggingface_base_url() {
        let provider = HuggingFaceInferenceProvider::new("gpt2");
        assert_eq!(
            provider.base_url(),
            "https://api-inference.huggingface.co/models/gpt2"
        );
    }

    #[test]
    fn test_huggingface_base_url_with_model_change() {
        let provider =
            HuggingFaceInferenceProvider::new("gpt2").with_model("meta-llama/Llama-2-7b");
        assert_eq!(
            provider.base_url(),
            "https://api-inference.huggingface.co/models/meta-llama/Llama-2-7b"
        );
    }

    // ====================================================================
    // NEW: DiscoveryConfig full field coverage
    // ====================================================================

    #[test]
    fn test_discovery_config_all_defaults() {
        let config = DiscoveryConfig::default();
        assert!(config.check_ollama);
        assert!(config.check_lm_studio);
        assert!(config.check_text_gen_webui);
        assert!(config.check_kobold_cpp);
        assert_eq!(config.ollama_url, "http://localhost:11434");
        assert_eq!(config.lm_studio_url, "http://localhost:1234");
        assert_eq!(config.text_gen_webui_url, "http://localhost:5000");
        assert_eq!(config.kobold_cpp_url, "http://localhost:5001");
        assert_eq!(config.timeout, Duration::from_secs(5));
    }

    #[test]
    fn test_discovery_config_clone() {
        let config = DiscoveryConfig::default();
        let cloned = config.clone();
        assert_eq!(config.ollama_url, cloned.ollama_url);
        assert_eq!(config.check_ollama, cloned.check_ollama);
        assert_eq!(config.timeout, cloned.timeout);
    }

    #[test]
    fn test_discovery_config_debug() {
        let config = DiscoveryConfig::default();
        let debug_str = format!("{:?}", config);
        assert!(debug_str.contains("DiscoveryConfig"));
        assert!(debug_str.contains("11434"));
    }

    // ====================================================================
    // NEW: build_messages helper (Ollama, LmStudio, TextGenWebUI, OpenAI)
    // ====================================================================

    #[test]
    fn test_ollama_build_messages_with_system_prompt() {
        let provider = OllamaProvider::new("http://localhost:11434");
        let msgs = vec![ChatMessage::user("Hello")];
        let result = provider.build_messages(&msgs, "You are helpful.");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0]["role"], "system");
        assert_eq!(result[0]["content"], "You are helpful.");
        assert_eq!(result[1]["role"], "user");
        assert_eq!(result[1]["content"], "Hello");
    }

    #[test]
    fn test_ollama_build_messages_empty_system_prompt() {
        let provider = OllamaProvider::new("http://localhost:11434");
        let msgs = vec![ChatMessage::user("Hi")];
        let result = provider.build_messages(&msgs, "");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["role"], "user");
    }

    #[test]
    fn test_ollama_build_messages_mixed_roles() {
        let provider = OllamaProvider::new("http://localhost:11434");
        let msgs = vec![
            ChatMessage::user("Q1"),
            ChatMessage::assistant("A1"),
            ChatMessage::user("Q2"),
        ];
        let result = provider.build_messages(&msgs, "Sys");
        assert_eq!(result.len(), 4); // system + 3 messages
        assert_eq!(result[1]["role"], "user");
        assert_eq!(result[2]["role"], "assistant");
        assert_eq!(result[3]["role"], "user");
    }

    #[test]
    fn test_ollama_build_messages_no_messages() {
        let provider = OllamaProvider::new("http://localhost:11434");
        let result = provider.build_messages(&[], "System");
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["role"], "system");
    }

    #[test]
    fn test_lm_studio_build_messages_with_system_prompt() {
        let provider = LmStudioProvider::new("http://localhost:1234");
        let msgs = vec![ChatMessage::user("Test")];
        let result = provider.build_messages(&msgs, "Be concise.");
        assert_eq!(result.len(), 2);
        assert_eq!(result[0]["role"], "system");
        assert_eq!(result[0]["content"], "Be concise.");
    }

    #[test]
    fn test_openai_compatible_build_messages() {
        let provider = OpenAICompatibleProvider::new("test", "http://x");
        let msgs = vec![
            ChatMessage::user("Hello"),
            ChatMessage::assistant("Hi there"),
        ];
        let result = provider.build_messages(&msgs, "System prompt");
        assert_eq!(result.len(), 3);
        assert_eq!(result[0]["role"], "system");
        assert_eq!(result[1]["role"], "user");
        assert_eq!(result[2]["role"], "assistant");
    }

    // ====================================================================
    // NEW: KoboldCpp format_prompt
    // ====================================================================

    #[test]
    fn test_kobold_format_prompt_with_system() {
        let provider = KoboldCppProvider::new("http://localhost:5001");
        let msgs = vec![ChatMessage::user("Hello there")];
        let result = provider.format_prompt(&msgs, "Be nice.");
        assert!(result.starts_with("System: Be nice.\n\n"));
        assert!(result.contains("User: Hello there\n\n"));
        assert!(result.ends_with("Assistant:"));
    }

    #[test]
    fn test_kobold_format_prompt_no_system() {
        let provider = KoboldCppProvider::new("http://localhost:5001");
        let msgs = vec![ChatMessage::user("Hi")];
        let result = provider.format_prompt(&msgs, "");
        assert!(!result.contains("System:"));
        assert!(result.starts_with("User: Hi\n\n"));
        assert!(result.ends_with("Assistant:"));
    }

    #[test]
    fn test_kobold_format_prompt_multi_turn() {
        let provider = KoboldCppProvider::new("http://localhost:5001");
        let msgs = vec![
            ChatMessage::user("What is 2+2?"),
            ChatMessage::assistant("4"),
            ChatMessage::user("And 3+3?"),
        ];
        let result = provider.format_prompt(&msgs, "");
        assert!(result.contains("User: What is 2+2?"));
        assert!(result.contains("Assistant: 4"));
        assert!(result.contains("User: And 3+3?"));
        assert!(result.ends_with("Assistant:"));
    }

    // ====================================================================
    // NEW: PromptToolFallback edge cases
    // ====================================================================

    #[test]
    fn test_prompt_tool_fallback_parse_malformed_json() {
        let response = r#"Here is some text with broken json: {"tool_call": {"name": "broken""#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert!(calls.is_empty());
    }

    #[test]
    fn test_prompt_tool_fallback_parse_json_without_tool_call_key() {
        let response = r#"{"other_key": {"name": "not_a_tool"}}"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert!(calls.is_empty());
    }

    #[test]
    fn test_prompt_tool_fallback_parse_tool_call_empty_arguments() {
        let response = r#"{"tool_call": {"name": "ping", "arguments": {}}}"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert!(calls[0].arguments.is_empty());
    }

    #[test]
    fn test_prompt_tool_fallback_parse_tool_call_no_arguments_key() {
        let response = r#"{"tool_call": {"name": "noop"}}"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "noop");
        assert!(calls[0].arguments.is_empty());
    }

    #[test]
    fn test_prompt_tool_fallback_parse_numeric_argument() {
        let response =
            r#"{"tool_call": {"name": "set_temp", "arguments": {"value": 42, "unit": "C"}}}"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments.get("value").and_then(|v| v.as_i64()),
            Some(42)
        );
        assert_eq!(
            calls[0].arguments.get("unit").and_then(|v| v.as_str()),
            Some("C")
        );
    }

    #[test]
    fn test_prompt_tool_fallback_parse_nested_json_in_response() {
        // Response that has non-tool-call JSON before the actual tool call
        let response = r#"The config is {"model": "gpt-4"}. Now let me call the tool:
{"tool_call": {"name": "lookup", "arguments": {"id": "abc"}}}"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
    }

    #[test]
    fn test_prompt_tool_fallback_parse_escaped_quotes_in_args() {
        let response =
            r#"{"tool_call": {"name": "echo", "arguments": {"text": "hello \"world\""}}}"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "echo");
        assert!(calls[0].arguments.contains_key("text"));
    }

    #[test]
    fn test_prompt_tool_fallback_incremental_ids() {
        let response = r#"
{"tool_call": {"name": "a", "arguments": {}}}
{"tool_call": {"name": "b", "arguments": {}}}
{"tool_call": {"name": "c", "arguments": {}}}
"#;
        let calls = PromptToolFallback::parse_tool_calls_from_text(response);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].id, "fallback_call_0");
        assert_eq!(calls[1].id, "fallback_call_1");
        assert_eq!(calls[2].id, "fallback_call_2");
    }

    // ====================================================================
    // NEW: extract_json_object edge cases
    // ====================================================================

    #[test]
    fn test_extract_json_object_simple() {
        let result = PromptToolFallback::extract_json_object(r#"{"key": "value"}"#);
        assert!(result.is_some());
        assert_eq!(result.unwrap(), r#"{"key": "value"}"#);
    }

    #[test]
    fn test_extract_json_object_nested() {
        let input = r#"{"outer": {"inner": 1}}"#;
        let result = PromptToolFallback::extract_json_object(input);
        assert_eq!(result.unwrap(), input);
    }

    #[test]
    fn test_extract_json_object_empty_string() {
        let result = PromptToolFallback::extract_json_object("");
        assert!(result.is_none());
    }

    #[test]
    fn test_extract_json_object_not_starting_with_brace() {
        let result = PromptToolFallback::extract_json_object("abc{\"key\":1}");
        assert!(result.is_none());
    }

    #[test]
    fn test_extract_json_object_unbalanced() {
        let result = PromptToolFallback::extract_json_object("{\"key\": \"val\"");
        assert!(result.is_none());
    }

    #[test]
    fn test_extract_json_object_with_trailing_text() {
        let result = PromptToolFallback::extract_json_object(r#"{"a": 1} and some more text"#);
        assert_eq!(result.unwrap(), r#"{"a": 1}"#);
    }

    #[test]
    fn test_extract_json_object_brace_inside_string() {
        let input = r#"{"msg": "has { and } inside"}"#;
        let result = PromptToolFallback::extract_json_object(input);
        assert_eq!(result.unwrap(), input);
    }

    // ====================================================================
    // NEW: Perplexity and OpenRouter presets
    // ====================================================================

    #[test]
    fn test_perplexity_preset() {
        let provider = OpenAICompatibleProvider::perplexity();
        assert_eq!(provider.name(), "Perplexity");
        assert!(provider.base_url.contains("perplexity.ai"));
    }

    #[test]
    fn test_openrouter_preset() {
        let provider = OpenAICompatibleProvider::openrouter();
        assert_eq!(provider.name(), "OpenRouter");
        assert!(provider.base_url.contains("openrouter.ai"));
    }

    // ====================================================================
    // NEW: ProviderCapabilities default
    // ====================================================================

    #[test]
    fn test_provider_capabilities_default_all_false() {
        let caps = ProviderCapabilities::default();
        assert!(!caps.streaming);
        assert!(!caps.tool_calling);
        assert!(!caps.vision);
        assert!(!caps.embeddings);
        assert!(!caps.json_mode);
        assert!(!caps.system_prompt);
    }

    // ====================================================================
    // NEW: OpenAICompatible api_key handling
    // ====================================================================

    #[test]
    fn test_openai_compatible_no_api_key_by_default() {
        let provider = OpenAICompatibleProvider::new("test", "http://x");
        assert!(provider.api_key.is_none());
    }

    #[test]
    fn test_openai_compatible_with_api_key_chain() {
        let provider = OpenAICompatibleProvider::new("test", "http://x")
            .with_api_key("sk-abc123")
            .with_timeout(Duration::from_secs(10));
        assert_eq!(provider.api_key.as_deref(), Some("sk-abc123"));
        assert_eq!(provider.timeout, Duration::from_secs(10));
    }

    // ====================================================================
    // NEW: HuggingFace with_api_key and is_available
    // ====================================================================

    #[test]
    fn test_huggingface_with_api_key() {
        let provider = HuggingFaceInferenceProvider::new("gpt2").with_api_key("hf_token123");
        assert_eq!(provider.api_key.as_deref(), Some("hf_token123"));
    }

    #[test]
    fn test_huggingface_is_available_default_false() {
        let provider = HuggingFaceInferenceProvider::new("gpt2");
        // Not available by default since the AtomicBool is initialized to false
        assert!(!provider.is_available());
    }

    // ====================================================================
    // NEW: build_tool_prompt with multiple tools
    // ====================================================================

    #[test]
    fn test_prompt_tool_fallback_build_prompt_multiple_tools() {
        let tools = vec![
            ToolDefinition::new("get_weather", "Get the weather"),
            ToolDefinition::new("get_time", "Get the time"),
            ToolDefinition::new("search", "Search the web"),
        ];
        let result = PromptToolFallback::build_tool_prompt("You are helpful.", &tools);
        assert!(result.contains("get_weather"));
        assert!(result.contains("get_time"));
        assert!(result.contains("search"));
        assert!(result.contains("Available tools:"));
        assert!(result.contains("tool_call"));
    }

    // ====================================================================
    // NEW: Ollama tool call response parsing — edge cases
    // ====================================================================

    #[test]
    fn test_ollama_tool_call_response_no_tool_calls() {
        let response_json: Value = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "The weather is sunny."
            },
            "done": true
        });

        let tool_calls: Vec<ToolCall> = if let Some(tc_array) = response_json
            .get("message")
            .and_then(|m| m.get("tool_calls"))
            .and_then(|t| t.as_array())
        {
            tc_array
                .iter()
                .enumerate()
                .filter_map(|(i, tc)| {
                    let function = tc.get("function")?;
                    let name = function.get("name")?.as_str()?.to_string();
                    let arguments: HashMap<String, Value> =
                        if let Some(args_obj) = function.get("arguments") {
                            serde_json::from_value(args_obj.clone()).unwrap_or_default()
                        } else {
                            HashMap::new()
                        };
                    Some(ToolCall {
                        name,
                        arguments,
                        id: format!("ollama_call_{}", i),
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        assert!(tool_calls.is_empty());
    }

    #[test]
    fn test_ollama_tool_call_response_multiple_calls() {
        let response_json: Value = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "London"}
                        }
                    },
                    {
                        "function": {
                            "name": "get_time",
                            "arguments": {"tz": "UTC"}
                        }
                    }
                ]
            },
            "done": true
        });

        let tool_calls: Vec<ToolCall> = response_json
            .get("message")
            .and_then(|m| m.get("tool_calls"))
            .and_then(|t| t.as_array())
            .map(|tc_array| {
                tc_array
                    .iter()
                    .enumerate()
                    .filter_map(|(i, tc)| {
                        let function = tc.get("function")?;
                        let name = function.get("name")?.as_str()?.to_string();
                        let arguments: HashMap<String, Value> =
                            if let Some(args_obj) = function.get("arguments") {
                                serde_json::from_value(args_obj.clone()).unwrap_or_default()
                            } else {
                                HashMap::new()
                            };
                        Some(ToolCall {
                            name,
                            arguments,
                            id: format!("ollama_call_{}", i),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        assert_eq!(tool_calls.len(), 2);
        assert_eq!(tool_calls[0].name, "get_weather");
        assert_eq!(tool_calls[0].id, "ollama_call_0");
        assert_eq!(tool_calls[1].name, "get_time");
        assert_eq!(tool_calls[1].id, "ollama_call_1");
    }

    #[test]
    fn test_ollama_tool_call_arguments_as_json_string() {
        // Some providers return arguments as a JSON string instead of an object
        let response_json: Value = serde_json::json!({
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "calc",
                            "arguments": "{\"expr\": \"2+2\"}"
                        }
                    }
                ]
            },
            "done": true
        });

        let tc_array = response_json
            .get("message")
            .and_then(|m| m.get("tool_calls"))
            .and_then(|t| t.as_array())
            .unwrap();

        let tc = &tc_array[0];
        let function = tc.get("function").unwrap();
        let name = function.get("name").unwrap().as_str().unwrap().to_string();
        let arguments: HashMap<String, Value> = if let Some(args_obj) = function.get("arguments") {
            if let Some(s) = args_obj.as_str() {
                serde_json::from_str(s).unwrap_or_default()
            } else {
                serde_json::from_value(args_obj.clone()).unwrap_or_default()
            }
        } else {
            HashMap::new()
        };

        assert_eq!(name, "calc");
        assert_eq!(arguments.get("expr").and_then(|v| v.as_str()), Some("2+2"));
    }

    // ====================================================================
    // NEW: discover_providers with all checks disabled
    // ====================================================================

    #[test]
    fn looking_for_a_provider_waits_as_long_as_it_was_told() {
        // It takes the connection and says nothing
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", silent.local_addr().unwrap());
        let wait = Duration::from_millis(200);
        let since = std::time::Instant::now();
        assert!(!OllamaProvider::new(&url).answers_within(wait));
        assert!(!LmStudioProvider::new(&url).answers_within(wait));
        assert!(!TextGenWebUIProvider::new(&url).answers_within(wait));
        assert!(!KoboldCppProvider::new(&url).answers_within(wait));
        assert!(!OpenAICompatibleProvider::new("mine", &url).answers_within(wait));
        assert!(since.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn test_discover_providers_all_disabled() {
        let config = DiscoveryConfig {
            check_ollama: false,
            check_lm_studio: false,
            check_text_gen_webui: false,
            check_kobold_cpp: false,
            ..DiscoveryConfig::default()
        };
        let providers = discover_providers(&config);
        assert!(providers.is_empty());
    }

    // ====================================================================
    // NEW: Provider name consistency
    // ====================================================================

    #[test]
    fn test_all_provider_names_non_empty() {
        assert!(!OllamaProvider::new("http://x").name().is_empty());
        assert!(!LmStudioProvider::new("http://x").name().is_empty());
        assert!(!TextGenWebUIProvider::new("http://x").name().is_empty());
        assert!(!KoboldCppProvider::new("http://x").name().is_empty());
        assert!(!OpenAICompatibleProvider::new("test", "http://x")
            .name()
            .is_empty());
        assert!(!HuggingFaceInferenceProvider::new("gpt2").name().is_empty());
    }

    #[test]
    fn test_provider_names_are_unique() {
        let names = [
            OllamaProvider::new("http://x").name().to_string(),
            LmStudioProvider::new("http://x").name().to_string(),
            TextGenWebUIProvider::new("http://x").name().to_string(),
            KoboldCppProvider::new("http://x").name().to_string(),
            HuggingFaceInferenceProvider::new("gpt2").name().to_string(),
        ];
        let unique: std::collections::HashSet<_> = names.iter().collect();
        assert_eq!(
            names.len(),
            unique.len(),
            "All provider names must be unique"
        );
    }

    // ====================================================================
    // NEW: OpenAICompatible custom name propagation
    // ====================================================================

    #[test]
    fn test_openai_compatible_custom_name() {
        let provider = OpenAICompatibleProvider::new("my_custom_provider", "http://x");
        assert_eq!(provider.name(), "my_custom_provider");
    }

    // ====================================================================
    // NEW: ProviderCapabilities Clone and Debug
    // ====================================================================

    #[test]
    fn test_provider_capabilities_clone() {
        let caps = ProviderCapabilities {
            streaming: true,
            tool_calling: false,
            vision: true,
            embeddings: false,
            json_mode: true,
            system_prompt: false,
        };
        let cloned = caps.clone();
        assert_eq!(caps.streaming, cloned.streaming);
        assert_eq!(caps.tool_calling, cloned.tool_calling);
        assert_eq!(caps.vision, cloned.vision);
        assert_eq!(caps.embeddings, cloned.embeddings);
        assert_eq!(caps.json_mode, cloned.json_mode);
        assert_eq!(caps.system_prompt, cloned.system_prompt);
    }

    #[test]
    fn test_provider_capabilities_debug() {
        let caps = ProviderCapabilities {
            streaming: true,
            tool_calling: true,
            vision: false,
            embeddings: false,
            json_mode: true,
            system_prompt: true,
        };
        let debug_str = format!("{:?}", caps);
        assert!(debug_str.contains("ProviderCapabilities"));
        assert!(debug_str.contains("streaming: true"));
        assert!(debug_str.contains("vision: false"));
    }

    use crate::http_client::MockHttpServer;

    fn config() -> AiConfig {
        let mut config = AiConfig::default();
        config.selected_model = "a-model".to_string();
        config.temperature = 0.25;
        config
    }

    fn sent(server: &MockHttpServer) -> Value {
        let (_, _, body) = server.last_request().expect("a request");
        serde_json::from_str(&body).expect("a JSON")
    }

    fn weather() -> Vec<ToolDefinition> {
        vec![ToolDefinition::new("weather", "Tells the weather")]
    }

    /// Each provider, with what its server answers when the model says «Hi».
    fn each(server: &MockHttpServer) -> Vec<(Box<dyn ProviderPlugin>, Value)> {
        let url = server.url();
        let openai = serde_json::json!({"choices": [{"message": {"content": "Hi"}}]});
        vec![
            (
                Box::new(OllamaProvider::new(&url)),
                serde_json::json!({"message": {"content": "Hi"}, "done": true}),
            ),
            (Box::new(LmStudioProvider::new(&url)), openai.clone()),
            (Box::new(TextGenWebUIProvider::new(&url)), openai.clone()),
            (Box::new(OpenAICompatibleProvider::new("one", &url)), openai),
            (
                Box::new(KoboldCppProvider::new(&url)),
                serde_json::json!({"results": [{"text": " Hi "}]}),
            ),
        ]
    }

    #[test]
    fn what_is_not_an_answer_is_not_an_empty_one() {
        let server = MockHttpServer::start();
        let messages = [ChatMessage::user("hello")];
        for (provider, answer) in each(&server) {
            let name = provider.name().to_string();
            server.enqueue_json(200, answer);
            assert_eq!(
                provider.generate(&config(), &messages, "Be brief").unwrap(),
                "Hi"
            );
            assert!(sent(&server).to_string().contains("Be brief"), "{name}");

            for (body, why) in [
                (
                    serde_json::json!({"error": "out of memory"}),
                    "out of memory",
                ),
                (serde_json::json!({"status": "loading"}), "loading"),
            ] {
                server.enqueue_json(200, body);
                let error = provider.generate(&config(), &messages, "").unwrap_err();
                assert!(format!("{error:#}").contains(why), "{name}: {error:#}");
            }
        }
    }

    #[test]
    fn a_stream_is_passed_on_and_one_that_is_cut_is_an_error() {
        let messages = [ChatMessage::user("hello")];
        let event = |text: &str| {
            format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{text}\"}}}}]}}\n\n")
        };
        let openai = format!(
            "{}{}",
            event("Good "),
            event("day").replace("data: ", "data:")
        );
        let ollama = "{\"message\":{\"content\":\"Good \"}}\n{\"message\":{\"content\":\"day\"}}\n";
        let server = MockHttpServer::start();
        for (provider, _) in each(&server) {
            let name = provider.name().to_string();
            let (start, end, error) = match name.as_str() {
                "ollama" => (ollama, "{\"done\":true}\n", "{\"error\":\"full\"}\n"),
                "kobold_cpp" => {
                    server.enqueue_text(200, "event: message\ndata: {\"token\": \"Good\"}\n\n");
                    let (tx, rx) = std::sync::mpsc::channel();
                    provider
                        .generate_streaming(&config(), &messages, "", &tx)
                        .unwrap();
                    assert!(matches!(rx.iter().next(), Some(AiResponse::Chunk(c)) if c == "Good"));
                    continue;
                }
                _ => (
                    openai.as_str(),
                    "data: [DONE]\n\n",
                    "data: {\"error\":\"full\"}\n\n",
                ),
            };
            let run = |body: String| {
                server.enqueue_text(200, &body);
                let (tx, rx) = std::sync::mpsc::channel();
                let result = provider.generate_streaming(&config(), &messages, "", &tx);
                drop(tx);
                (result, rx.into_iter().collect::<Vec<_>>())
            };
            let (result, got) = run(format!("{start}{end}"));
            result.unwrap();
            assert!(
                matches!(&got[..], [
                AiResponse::Chunk(a), AiResponse::Chunk(b), AiResponse::Complete(all),
            ] if a == "Good " && b == "day" && all == "Good day"),
                "{name}: {got:?}"
            );

            for (body, why) in [
                (start.to_string(), "ended"),
                (format!("{start}{error}"), "full"),
            ] {
                let (result, got) = run(body);
                let error = format!("{:#}", result.unwrap_err());
                assert!(error.contains(why), "{name}: {error}");
                assert!(
                    !got.iter().any(|r| matches!(r, AiResponse::Complete(_))),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn a_tool_is_not_asked_for_without_the_arguments_that_came() {
        let server = MockHttpServer::start();
        let messages = [ChatMessage::user("Is it raining?")];
        let ollama = OllamaProvider::new(&server.url());
        let openai = OpenAICompatibleProvider::new("one", &server.url());
        let providers: [(&dyn ProviderPlugin, &str); 2] =
            [(&ollama, "ollama"), (&openai, "openai")];
        for (provider, name) in providers {
            let ask = |arguments: Value| {
                let calls =
                    serde_json::json!([{"function": {"name": "weather", "arguments": arguments}}]);
                let message = serde_json::json!({"content": null, "tool_calls": calls});
                let answer =
                    serde_json::json!({"message": message, "choices": [{"message": message}]});
                server.enqueue_json(200, answer);
                provider.generate_with_tools(&config(), &messages, "", &weather())
            };
            for arguments in [
                serde_json::json!({"city": "Vigo"}),
                serde_json::json!("{\"city\": \"Vigo\"}"),
            ] {
                let (said, calls) = ask(arguments).unwrap();
                assert_eq!((said.as_str(), calls[0].name.as_str()), ("", "weather"));
                assert_eq!(calls[0].arguments["city"], "Vigo");
                assert_eq!(calls[0].id, format!("{name}_call_0"));
            }
            assert!(ask(serde_json::json!("")).unwrap().1[0]
                .arguments
                .is_empty());
            let error = format!("{:#}", ask(serde_json::json!("{\"city\": ")).unwrap_err());
            assert!(error.contains("weather"), "{error}");
            assert_eq!(sent(&server)["tools"][0]["function"]["name"], "weather");
        }

        let kobold = KoboldCppProvider::new(&server.url());
        let text = r#"{"tool_call": {"name": "weather", "arguments": {"city": "Vigo"}}}"#;
        server.enqueue_json(200, serde_json::json!({"results": [{"text": text}]}));
        let (_, calls) = kobold
            .generate_with_tools(&config(), &messages, "", &weather())
            .unwrap();
        assert_eq!(calls[0].arguments["city"], "Vigo");
    }

    #[test]
    fn ollama_is_told_the_window_and_the_temperature() {
        let server = MockHttpServer::start();
        let ollama = OllamaProvider::new(&server.url());
        let long = "word ".repeat(12_000);
        let mut messages = vec![ChatMessage::user(&long)];
        messages.resize(40, ChatMessage::user("and more"));
        server.enqueue_json(200, serde_json::json!({"message": {"content": "Hi"}}));
        let mut config = config();
        config.selected_model = "llama3.1:8b".to_string();
        ollama.generate(&config, &messages, "").unwrap();
        let options = &sent(&server)["options"];
        assert_eq!(options["temperature"], 0.25);
        // The long one is not among the last ones, and it goes all the same
        assert!(options["num_ctx"].as_u64().unwrap() > 8192, "{options}");
    }

    #[test]
    fn there_is_an_embedding_for_each_text() {
        let server = MockHttpServer::start();
        let ollama = OllamaProvider::new(&server.url());
        server.enqueue_json(200, serde_json::json!({"embeddings": [[1.0, 2.0]]}));
        assert_eq!(ollama.generate_embeddings(&["one"]).unwrap(), [[1.0, 2.0]]);
        server.enqueue_json(200, serde_json::json!({"embeddings": []}));
        assert!(ollama.generate_embeddings(&["one"]).is_err());

        let openai = OpenAICompatibleProvider::new("one", &server.url());
        let one = serde_json::json!({"embedding": [0.5]});
        server.enqueue_json(200, serde_json::json!({"data": [one, one]}));
        assert_eq!(
            openai.generate_embeddings(&["a", "b"]).unwrap(),
            [[0.5], [0.5]]
        );
        server.enqueue_json(200, serde_json::json!({"data": [one]}));
        let error = openai.generate_embeddings(&["a", "b"]).unwrap_err();
        assert!(error.to_string().contains("2 texts"), "{error}");
        server.enqueue_json(200, serde_json::json!({"data": [{"embedding": [null]}]}));
        assert!(openai.generate_embeddings(&["a"]).is_err());
    }

    #[test]
    fn the_models_are_those_that_the_server_has() {
        let server = MockHttpServer::start();
        let gib = 1_073_741_824u64;
        for (provider, _) in each(&server) {
            let answer = match provider.name() {
                "ollama" => serde_json::json!({"models": [{"name": "m", "size": 2 * gib}]}),
                "kobold_cpp" => serde_json::json!({"result": "m"}),
                _ => serde_json::json!({"data": [{"id": "m"}]}),
            };
            server.enqueue_json(200, answer);
            let models = provider.list_models().unwrap();
            assert_eq!((models.len(), models[0].name.as_str()), (1, "m"));
            if provider.name() == "ollama" {
                assert_eq!(models[0].size.as_deref(), Some("2.0 GB"));
            }
        }
        let kobold = KoboldCppProvider::new(&server.url());
        for none in [
            serde_json::json!({"result": "Read Only"}),
            serde_json::json!({}),
        ] {
            server.enqueue_json(200, none);
            assert!(kobold.list_models().unwrap().is_empty());
        }
    }

    #[test]
    fn only_those_that_answer_are_discovered() {
        let server = MockHttpServer::start();
        for _ in 0..4 {
            server.enqueue_json(200, serde_json::json!({"result": "m"}));
        }
        let wait = Duration::from_millis(500);
        let config = DiscoveryConfig::default()
            .with_ollama_url(server.url())
            .with_check_lm_studio(false)
            .with_check_text_gen_webui(false)
            .with_kobold_cpp_url("http://127.0.0.1:1".to_string())
            .with_timeout(wait);
        let found = discover_providers(&config);
        let names: Vec<&str> = found.iter().map(|p| p.name()).collect();
        assert_eq!(names, ["ollama"]);
    }
}
