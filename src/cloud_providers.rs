//! Cloud-based LLM provider integrations (OpenAI, Anthropic, and others).
//!
//! Free functions over [`crate::config::AiConfig`] for direct API
//! integration with cloud LLM services. API keys are resolved from
//! `AiConfig.api_key` first, then from environment variables.
//!
//! Gated behind the `cloud-providers` feature flag.

use crate::config::{AiConfig, AiProvider};
use crate::http_client::{HttpClient, HttpRequest, UreqClient};
use crate::messages::ChatMessage;
use anyhow::{Context, Result};
use std::time::Duration;

/// The JSON of a 2xx, or an error with what the provider says.
fn ask(client: &dyn HttpClient, request: &HttpRequest) -> Result<serde_json::Value> {
    let response = client.send(request)?;
    response.error_for_status()?;
    response.json()
}

// ============================================================================
// API Key Resolution
// ============================================================================

/// Resolve the API key for the current provider.
///
/// Checks `config.api_key` first, then the appropriate environment variable:
/// - `OPENAI_API_KEY` for OpenAI
/// - `ANTHROPIC_API_KEY` for Anthropic
///
/// Returns an error if no key is found for a cloud provider.
pub fn resolve_api_key(config: &AiConfig) -> Result<String> {
    config.get_api_key().ok_or_else(|| {
        let env_var = match &config.provider {
            AiProvider::OpenAI => "OPENAI_API_KEY",
            AiProvider::Anthropic => "ANTHROPIC_API_KEY",
            AiProvider::Gemini => "GOOGLE_API_KEY",
            AiProvider::Bedrock { .. } => "AWS_ACCESS_KEY_ID",
            AiProvider::Groq => "GROQ_API_KEY",
            AiProvider::Together => "TOGETHER_API_KEY",
            AiProvider::Fireworks => "FIREWORKS_API_KEY",
            AiProvider::DeepSeek => "DEEPSEEK_API_KEY",
            AiProvider::Mistral => "MISTRAL_API_KEY",
            AiProvider::Perplexity => "PERPLEXITY_API_KEY",
            AiProvider::OpenRouter => "OPENROUTER_API_KEY",
            AiProvider::AzureOpenAI { .. } => "AZURE_OPENAI_API_KEY",
            _ => "API_KEY",
        };
        anyhow::anyhow!(
            "No API key found for {}. Set config.api_key or {} environment variable.",
            config.provider.display_name(),
            env_var
        )
    })
}

// ============================================================================
// OpenAI Cloud
// ============================================================================

/// Generate a non-streaming response from OpenAI's API.
///
/// Uses the standard /v1/chat/completions endpoint with Bearer token auth.
pub fn generate_openai_cloud(
    config: &AiConfig,
    messages: &[ChatMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let base_url = config.get_base_url();
    let url = format!("{}/v1/chat/completions", base_url);

    let mut api_messages = Vec::new();
    if !system_prompt.is_empty() {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }
    for msg in messages {
        api_messages.push(serde_json::json!({
            "role": msg.role,
            "content": msg.content,
        }));
    }

    let mut body = serde_json::json!({
        "model": config.selected_model,
        "messages": api_messages,
        "temperature": config.temperature,
    });
    crate::providers::apply_openai_options(&mut body, config);

    let request = HttpRequest::post_json(&url, &body)?
        .header("Authorization", format!("Bearer {}", api_key))
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("OpenAI API request failed")?;

    json.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("Unexpected OpenAI response format"))
}

/// Fetch available models from OpenAI's API.
pub fn fetch_openai_cloud_models(config: &AiConfig) -> Result<Vec<String>> {
    let api_key = resolve_api_key(config)?;
    let base_url = config.get_base_url();
    let url = format!("{}/v1/models", base_url);

    let request = HttpRequest::get(&url)
        .header("Authorization", format!("Bearer {}", api_key))
        .timeout(Duration::from_secs(10));
    let json = ask(&UreqClient, &request).context("Failed to fetch OpenAI models")?;

    let models = json
        .get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| {
                    m.get("id")
                        .and_then(|id| id.as_str())
                        .map(|s| s.to_string())
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(models)
}

// ============================================================================
// Anthropic Cloud
// ============================================================================

/// Generate a non-streaming response from Anthropic's Messages API.
///
/// Uses `/v1/messages` with `x-api-key` header and Anthropic-specific format.
/// The system prompt is a top-level parameter, not a message role.
pub fn generate_anthropic_cloud(
    config: &AiConfig,
    messages: &[ChatMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let base_url = config.get_base_url();
    let url = format!("{}/v1/messages", base_url);

    // Anthropic uses alternating user/assistant messages
    let api_messages: Vec<serde_json::Value> = messages
        .iter()
        .map(|msg| {
            let role = match msg.role.as_str() {
                "system" => "user", // Anthropic doesn't support system role in messages
                other => other,
            };
            serde_json::json!({
                "role": role,
                "content": msg.content,
            })
        })
        .collect();

    let mut body = serde_json::json!({
        "model": config.selected_model,
        "messages": api_messages,
    });
    crate::providers::apply_claude_options(&mut body, config);

    // System prompt is a top-level field in Anthropic's API
    if !system_prompt.is_empty() {
        body["system"] = serde_json::json!(system_prompt);
    }

    let request = HttpRequest::post_json(&url, &body)?
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("Anthropic API request failed")?;

    // Anthropic response format: {"content": [{"type": "text", "text": "..."}]}
    json.get("content")
        .and_then(|c| c.as_array())
        .and_then(|arr| {
            arr.iter()
                .filter_map(|block| {
                    if block.get("type").and_then(|t| t.as_str()) == Some("text") {
                        block
                            .get("text")
                            .and_then(|t| t.as_str())
                            .map(|s| s.to_string())
                    } else {
                        None
                    }
                })
                .next()
        })
        .ok_or_else(|| anyhow::anyhow!("Unexpected Anthropic response format"))
}

/// Fetch available models from Anthropic (returns known model list).
///
/// Anthropic doesn't have a public model listing endpoint, so we return
/// the well-known model IDs.
pub fn fetch_anthropic_cloud_models() -> Vec<String> {
    vec![
        "claude-opus-4-6".to_string(),
        "claude-sonnet-4-5-20250929".to_string(),
        "claude-haiku-4-5-20251001".to_string(),
        "claude-3-5-sonnet-20241022".to_string(),
        "claude-3-5-haiku-20241022".to_string(),
        "claude-3-opus-20240229".to_string(),
        "claude-3-sonnet-20240229".to_string(),
        "claude-3-haiku-20240307".to_string(),
    ]
}

// ============================================================================
// Google Gemini Cloud
// ============================================================================

/// Generate a non-streaming response from Google Gemini's API.
///
/// Uses the generateContent endpoint with API key authentication.
pub fn generate_gemini_cloud(
    config: &AiConfig,
    messages: &[ChatMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let model = if config.selected_model.is_empty() {
        "gemini-2.0-flash"
    } else {
        &config.selected_model
    };

    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
        model
    );

    // Build Gemini contents array
    let mut contents = Vec::new();

    // System instruction (Gemini supports it as a separate field)
    if !system_prompt.is_empty() {
        // Gemini uses systemInstruction field
    }

    for msg in messages {
        let role = match msg.role.as_str() {
            "assistant" => "model",
            "system" => "user", // Gemini doesn't have system role in contents
            other => other,
        };
        contents.push(serde_json::json!({
            "role": role,
            "parts": [{ "text": msg.content }]
        }));
    }

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": crate::providers::gemini_generation_config(config),
    });

    if !system_prompt.is_empty() {
        body["systemInstruction"] = serde_json::json!({
            "parts": [{ "text": system_prompt }]
        });
    }

    let request = HttpRequest::post_json(&url, &body)?
        .header("x-goog-api-key", &api_key)
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("Gemini API request failed")?;

    // Gemini response: {"candidates": [{"content": {"parts": [{"text": "..."}]}}]}
    json.get("candidates")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|candidate| candidate.get("content"))
        .and_then(|content| content.get("parts"))
        .and_then(|parts| parts.as_array())
        .and_then(|parts| parts.first())
        .and_then(|part| part.get("text"))
        .and_then(|t| t.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("Unexpected Gemini response format"))
}

/// Fetch available models from Gemini (returns known model list).
pub fn fetch_gemini_cloud_models() -> Vec<String> {
    vec![
        "gemini-2.0-flash".to_string(),
        "gemini-2.0-flash-lite".to_string(),
        "gemini-1.5-pro".to_string(),
        "gemini-1.5-flash".to_string(),
        "gemini-1.5-flash-8b".to_string(),
    ]
}

// ============================================================================
// Azure OpenAI Cloud
// ============================================================================

/// Build the Azure OpenAI chat completions URL.
///
/// Format: `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=2024-10-21`
fn azure_openai_url(endpoint: &str, deployment: &str) -> String {
    format!(
        "{}/openai/deployments/{}/chat/completions?api-version=2024-10-21",
        endpoint.trim_end_matches('/'),
        deployment
    )
}

/// Generate a non-streaming response from Azure OpenAI Service.
///
/// Uses `api-key` header authentication (NOT `Authorization: Bearer`).
/// The request/response JSON format is identical to standard OpenAI.
pub fn generate_azure_openai_cloud(
    config: &AiConfig,
    messages: &[ChatMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let (endpoint, deployment) = match &config.provider {
        AiProvider::AzureOpenAI {
            endpoint,
            deployment,
        } => (endpoint.as_str(), deployment.as_str()),
        _ => anyhow::bail!("generate_azure_openai_cloud called with non-Azure provider"),
    };
    let url = azure_openai_url(endpoint, deployment);

    let mut api_messages = Vec::new();
    if !system_prompt.is_empty() {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }
    for msg in messages {
        api_messages.push(serde_json::json!({
            "role": msg.role,
            "content": msg.content,
        }));
    }

    let mut body = serde_json::json!({
        "model": config.selected_model,
        "messages": api_messages,
        "temperature": config.temperature,
    });
    crate::providers::apply_openai_options(&mut body, config);

    let request = HttpRequest::post_json(&url, &body)?
        .header("api-key", &api_key)
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("Azure OpenAI API request failed")?;

    json.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("Unexpected Azure OpenAI response format"))
}

/// Generate a streaming response from Azure OpenAI Service.
///
/// Uses the same `api-key` header and Azure URL format as the blocking variant.
/// SSE chunks are parsed identically to standard OpenAI streaming.
pub fn generate_azure_openai_streaming(
    config: &AiConfig,
    messages: &[ChatMessage],
    system_prompt: &str,
    tx: &std::sync::mpsc::Sender<crate::messages::AiResponse>,
) -> Result<()> {
    let api_key = resolve_api_key(config)?;
    let (endpoint, deployment) = match &config.provider {
        AiProvider::AzureOpenAI {
            endpoint,
            deployment,
        } => (endpoint.as_str(), deployment.as_str()),
        _ => anyhow::bail!("generate_azure_openai_streaming called with non-Azure provider"),
    };
    let url = azure_openai_url(endpoint, deployment);

    let mut api_messages = Vec::new();
    if !system_prompt.is_empty() {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }
    for msg in messages {
        api_messages.push(serde_json::json!({
            "role": msg.role,
            "content": msg.content,
        }));
    }

    let mut body = serde_json::json!({
        "model": config.selected_model,
        "messages": api_messages,
        "temperature": config.temperature,
        "stream": true,
    });
    crate::providers::apply_openai_options(&mut body, config);

    // As the other streams: what is watched is the silence, not how long it takes.
    let request = HttpRequest::post_json(&url, &body)?
        .header("api-key", &api_key)
        .long_lived(
            config.stream_timeouts.total(),
            config.stream_timeouts.stall(),
        );
    let mut response = UreqClient
        .send_streaming(&request)
        .context("Azure OpenAI streaming request failed")?;
    response
        .error_for_status()
        .context("Azure OpenAI streaming request failed")?;

    let reader = std::io::BufReader::new(response.body);
    let mut cut = false;
    let mut full_response = String::new();

    use std::io::BufRead;
    for line in reader.lines() {
        let line = line.context("Failed to read Azure OpenAI streaming line")?;

        if line.is_empty() || line == "data: [DONE]" {
            continue;
        }

        let json_str = if let Some(stripped) = line.strip_prefix("data: ") {
            stripped
        } else {
            &line
        };

        if let Ok(chunk) = serde_json::from_str::<serde_json::Value>(json_str) {
            // What had arrived is not the answer.
            if let Some(error) = chunk.get("error").filter(|error| !error.is_null()) {
                anyhow::bail!("Azure OpenAI stopped in the middle of the answer: {error}");
            }
            cut |= crate::providers::openai_cut_at_limit(&chunk);
            if let Some(content) = chunk
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(|c| c.as_str())
            {
                if !content.is_empty() {
                    full_response.push_str(content);
                    let _ = tx.send(crate::messages::AiResponse::Chunk(content.to_string()));
                }
            }

            if let Some(finish) = chunk
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("finish_reason"))
            {
                if !finish.is_null() {
                    break;
                }
            }
        }
    }

    if cut {
        let _ = tx.send(crate::messages::AiResponse::CutAtLimit);
    }
    let _ = tx.send(crate::messages::AiResponse::Complete(full_response));
    Ok(())
}

/// Fetch available models for Azure OpenAI (returns known model list).
///
/// Azure doesn't expose a standard `/v1/models` endpoint with `api-key` auth,
/// so we return the well-known deployment model IDs.
pub fn fetch_azure_openai_models() -> Vec<String> {
    vec![
        "gpt-4o".to_string(),
        "gpt-4o-mini".to_string(),
        "gpt-4".to_string(),
        "gpt-4-turbo".to_string(),
        "gpt-35-turbo".to_string(),
        "o1".to_string(),
        "o1-mini".to_string(),
        "o3-mini".to_string(),
    ]
}

// ============================================================================
// Unified Cloud Interface
// ============================================================================

/// Generate a response from any cloud provider.
///
/// Dispatches to the correct cloud API based on the provider type.
/// Returns an error if the provider is not a cloud provider.
pub fn generate_cloud_response(
    config: &AiConfig,
    messages: &[ChatMessage],
    system_prompt: &str,
) -> Result<String> {
    match config.provider {
        AiProvider::OpenAI => generate_openai_cloud(config, messages, system_prompt),
        AiProvider::Anthropic => generate_anthropic_cloud(config, messages, system_prompt),
        AiProvider::Gemini => generate_gemini_cloud(config, messages, system_prompt),
        AiProvider::Groq
        | AiProvider::Together
        | AiProvider::Fireworks
        | AiProvider::DeepSeek
        | AiProvider::Mistral
        | AiProvider::Perplexity
        | AiProvider::OpenRouter => generate_openai_cloud(config, messages, system_prompt),
        AiProvider::AzureOpenAI { .. } => {
            generate_azure_openai_cloud(config, messages, system_prompt)
        }
        AiProvider::Bedrock { .. } => {
            use crate::llm_provider::LlmProvider;
            crate::aws_auth::BedrockProvider::new(config.clone()).generate(messages, system_prompt)
        }
        _ => anyhow::bail!(
            "{} is not a cloud provider. Use the standard provider functions.",
            config.provider.display_name()
        ),
    }
}

/// Fetch models from any cloud provider.
pub fn fetch_cloud_models(config: &AiConfig) -> Result<Vec<String>> {
    match config.provider {
        AiProvider::OpenAI => fetch_openai_cloud_models(config),
        AiProvider::Anthropic => Ok(fetch_anthropic_cloud_models()),
        AiProvider::Gemini => Ok(fetch_gemini_cloud_models()),
        AiProvider::Bedrock { .. } => Ok(crate::aws_auth::fetch_bedrock_models()),
        AiProvider::Groq => Ok(vec![
            "llama-3.3-70b-versatile".to_string(),
            "llama-3.1-8b-instant".to_string(),
            "mixtral-8x7b-32768".to_string(),
            "gemma2-9b-it".to_string(),
        ]),
        AiProvider::Together => Ok(vec![
            "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo".to_string(),
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo".to_string(),
            "mistralai/Mixtral-8x7B-Instruct-v0.1".to_string(),
            "Qwen/Qwen2.5-72B-Instruct-Turbo".to_string(),
        ]),
        AiProvider::Fireworks => Ok(vec![
            "accounts/fireworks/models/llama-v3p1-70b-instruct".to_string(),
            "accounts/fireworks/models/llama-v3p1-8b-instruct".to_string(),
            "accounts/fireworks/models/mixtral-8x7b-instruct".to_string(),
        ]),
        AiProvider::DeepSeek => Ok(vec![
            "deepseek-chat".to_string(),
            "deepseek-coder".to_string(),
            "deepseek-reasoner".to_string(),
        ]),
        AiProvider::Mistral => Ok(vec![
            "mistral-large-latest".to_string(),
            "mistral-medium-latest".to_string(),
            "mistral-small-latest".to_string(),
            "codestral-latest".to_string(),
            "open-mistral-nemo".to_string(),
        ]),
        AiProvider::Perplexity => Ok(vec![
            "sonar-pro".to_string(),
            "sonar".to_string(),
            "sonar-reasoning-pro".to_string(),
            "sonar-reasoning".to_string(),
        ]),
        AiProvider::OpenRouter => Ok(vec![
            "openai/gpt-4o".to_string(),
            "anthropic/claude-3.5-sonnet".to_string(),
            "meta-llama/llama-3.1-70b-instruct".to_string(),
            "google/gemini-2.0-flash-001".to_string(),
        ]),
        AiProvider::AzureOpenAI { .. } => Ok(fetch_azure_openai_models()),
        _ => anyhow::bail!(
            "{} is not a cloud provider.",
            config.provider.display_name()
        ),
    }
}

// ============================================================================
// Vision-aware cloud generation
// ============================================================================
//
// These mirror the text-only helpers above but accept `VisionMessage`
// (text + images) and serialize the multimodal payload in each provider's
// native format. Gated on the `vision` feature.

/// Generate an OpenAI response from vision messages.
///
/// Uses the standard `/v1/chat/completions` endpoint; each message is
/// emitted via `VisionMessage::to_openai_format()` so image_url blocks are
/// included verbatim. Works against any OpenAI-compatible endpoint
/// (Groq/Together/Fireworks/etc.) that accepts the `image_url` content
/// type — providers without vision support will reject the payload.
#[cfg(feature = "vision")]
pub fn generate_openai_cloud_with_images(
    config: &AiConfig,
    messages: &[crate::vision::VisionMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let base_url = config.get_base_url();
    let url = format!("{}/v1/chat/completions", base_url);

    let mut api_messages: Vec<serde_json::Value> = Vec::with_capacity(messages.len() + 1);
    if !system_prompt.is_empty() {
        api_messages.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
    }
    for msg in messages {
        api_messages.push(msg.to_openai_format());
    }

    let mut body = serde_json::json!({
        "model": config.selected_model,
        "messages": api_messages,
        "temperature": config.temperature,
    });
    crate::providers::apply_openai_options(&mut body, config);

    let request = HttpRequest::post_json(&url, &body)?
        .header("Authorization", format!("Bearer {}", api_key))
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("OpenAI vision API request failed")?;

    json.get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("Unexpected OpenAI response format"))
}

/// Generate an Anthropic response from vision messages.
///
/// Routes the system prompt to the top-level `system` field (Anthropic
/// does NOT accept the `system` role inside `messages`). Each message is
/// serialized via `VisionMessage::to_anthropic_format()` which builds the
/// `{"type":"image", "source":{...}}` blocks alongside text.
#[cfg(feature = "vision")]
pub fn generate_anthropic_cloud_with_images(
    config: &AiConfig,
    messages: &[crate::vision::VisionMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let base_url = config.get_base_url();
    let url = format!("{}/v1/messages", base_url);

    let api_messages: Vec<serde_json::Value> = messages
        .iter()
        .filter(|m| m.role != "system") // system must go to top-level field
        .map(|m| m.to_anthropic_format())
        .collect();

    let mut body = serde_json::json!({
        "model": config.selected_model,
        "messages": api_messages,
    });
    crate::providers::apply_claude_options(&mut body, config);

    // Combine explicit system_prompt with any in-message system entries.
    let mut system_parts: Vec<&str> = Vec::new();
    if !system_prompt.is_empty() {
        system_parts.push(system_prompt);
    }
    for m in messages {
        if m.role == "system" && !m.text.is_empty() {
            system_parts.push(&m.text);
        }
    }
    if !system_parts.is_empty() {
        body["system"] = serde_json::json!(system_parts.join("\n\n"));
    }

    let request = HttpRequest::post_json(&url, &body)?
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("Anthropic vision API request failed")?;

    json.get("content")
        .and_then(|c| c.as_array())
        .and_then(|arr| {
            arr.iter()
                .filter_map(|block| {
                    if block.get("type").and_then(|t| t.as_str()) == Some("text") {
                        block
                            .get("text")
                            .and_then(|t| t.as_str())
                            .map(|s| s.to_string())
                    } else {
                        None
                    }
                })
                .next()
        })
        .ok_or_else(|| anyhow::anyhow!("Unexpected Anthropic response format"))
}

/// Generate a Gemini response from vision messages.
///
/// Each message is serialized via `VisionMessage::to_gemini_format()` which
/// emits `inlineData` (base64) or `fileData` (URL) parts. The system
/// prompt is sent in the top-level `systemInstruction` field.
#[cfg(feature = "vision")]
pub fn generate_gemini_cloud_with_images(
    config: &AiConfig,
    messages: &[crate::vision::VisionMessage],
    system_prompt: &str,
) -> Result<String> {
    let api_key = resolve_api_key(config)?;
    let model = if config.selected_model.is_empty() {
        "gemini-2.0-flash"
    } else {
        &config.selected_model
    };

    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
        model
    );

    let contents: Vec<serde_json::Value> = messages
        .iter()
        .filter(|m| m.role != "system")
        .map(|m| m.to_gemini_format())
        .collect();

    let mut body = serde_json::json!({
        "contents": contents,
        "generationConfig": crate::providers::gemini_generation_config(config),
    });

    let mut system_parts: Vec<&str> = Vec::new();
    if !system_prompt.is_empty() {
        system_parts.push(system_prompt);
    }
    for m in messages {
        if m.role == "system" && !m.text.is_empty() {
            system_parts.push(&m.text);
        }
    }
    if !system_parts.is_empty() {
        body["systemInstruction"] = serde_json::json!({
            "parts": [{ "text": system_parts.join("\n\n") }]
        });
    }

    let request = HttpRequest::post_json(&url, &body)?
        .header("x-goog-api-key", &api_key)
        .timeout(Duration::from_secs(120));
    let json = ask(&UreqClient, &request).context("Gemini vision API request failed")?;

    json.get("candidates")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|candidate| candidate.get("content"))
        .and_then(|content| content.get("parts"))
        .and_then(|parts| parts.as_array())
        .and_then(|parts| parts.first())
        .and_then(|part| part.get("text"))
        .and_then(|t| t.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow::anyhow!("Unexpected Gemini response format"))
}

/// Dispatch a vision request to the right cloud provider based on
/// `config.provider`. Returns an error for non-cloud providers and for
/// providers without vision support here (e.g. Bedrock).
#[cfg(feature = "vision")]
pub fn generate_cloud_response_with_images(
    config: &AiConfig,
    messages: &[crate::vision::VisionMessage],
    system_prompt: &str,
) -> Result<String> {
    match config.provider {
        AiProvider::OpenAI
        | AiProvider::Groq
        | AiProvider::Together
        | AiProvider::Fireworks
        | AiProvider::DeepSeek
        | AiProvider::Mistral
        | AiProvider::Perplexity
        | AiProvider::OpenRouter => {
            generate_openai_cloud_with_images(config, messages, system_prompt)
        }
        AiProvider::Anthropic => {
            generate_anthropic_cloud_with_images(config, messages, system_prompt)
        }
        AiProvider::Gemini => generate_gemini_cloud_with_images(config, messages, system_prompt),
        AiProvider::AzureOpenAI { .. } => anyhow::bail!(
            "Azure OpenAI vision requires deployment-specific routing; use \
             generate_openai_cloud_with_images directly with the deployment URL."
        ),
        AiProvider::Bedrock { .. } => {
            anyhow::bail!("AWS Bedrock does not support vision here")
        }
        _ => anyhow::bail!(
            "{} is not a cloud provider with vision support.",
            config.provider.display_name()
        ),
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_from_the_cloud_keeps_what_it_says() {
        use crate::http_client::CannedHttpClient;
        let request = HttpRequest::get("https://api.test/v1/models");
        let refusing = CannedHttpClient::new(400, "max_tokens is too large");
        let error = ask(&refusing, &request).unwrap_err().to_string();
        assert!(error.contains("max_tokens is too large"), "{error}");
        let fine = CannedHttpClient::new(200, r#"{"data":[]}"#);
        assert!(ask(&fine, &request).unwrap()["data"].is_array());
    }

    #[test]
    fn an_azure_stream_that_fails_or_is_cut_says_so() {
        use crate::messages::AiResponse;
        let server = crate::http_client::MockHttpServer::start();
        let config = AiConfig {
            provider: AiProvider::AzureOpenAI {
                endpoint: server.url(),
                deployment: "d".to_string(),
            },
            api_key: "k".to_string(),
            ..Default::default()
        };
        let stream = || {
            let (tx, rx) = std::sync::mpsc::channel();
            let done = generate_azure_openai_streaming(&config, &[], "s", &tx);
            drop(tx);
            (done, rx.iter().collect::<Vec<_>>())
        };
        let half = r#"data: {"choices":[{"delta":{"content":"half"},"finish_reason":null}]}"#;

        server.enqueue_text(
            200,
            &format!("{half}\n\ndata: {{\"error\":{{\"message\":\"overloaded\"}}}}\n\n"),
        );
        let (done, heard) = stream();
        assert!(done.unwrap_err().to_string().contains("overloaded"));
        assert!(!heard
            .iter()
            .any(|said| matches!(said, AiResponse::Complete(_))));

        let end = r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#;
        server.enqueue_text(200, &format!("{half}\n\n{end}\n\ndata: [DONE]\n\n"));
        let (done, heard) = stream();
        done.unwrap();
        assert!(heard
            .iter()
            .any(|said| matches!(said, AiResponse::CutAtLimit)));
        assert!(matches!(heard.last(), Some(AiResponse::Complete(all)) if all == "half"));
        let head = server.last_request_head().unwrap().to_ascii_lowercase();
        assert!(head.contains("api-key: k"), "{head}");

        server.enqueue_text(401, "wrong key");
        let error = format!("{:#}", stream().0.unwrap_err());
        assert!(error.contains("wrong key"), "{error}");
    }

    #[test]
    fn test_resolve_api_key_from_config() {
        let config = AiConfig {
            provider: AiProvider::OpenAI,
            api_key: "sk-test123".to_string(),
            ..Default::default()
        };
        let key = resolve_api_key(&config).unwrap();
        assert_eq!(key, "sk-test123");
    }

    #[test]
    fn test_resolve_api_key_missing() {
        let config = AiConfig {
            provider: AiProvider::OpenAI,
            api_key: String::new(),
            ..Default::default()
        };
        // This may or may not fail depending on env vars
        let result = resolve_api_key(&config);
        if std::env::var("OPENAI_API_KEY").is_err() {
            assert!(result.is_err());
            assert!(result.unwrap_err().to_string().contains("OPENAI_API_KEY"));
        }
    }

    #[test]
    fn test_resolve_api_key_local_provider() {
        let config = AiConfig {
            provider: AiProvider::Ollama,
            api_key: String::new(),
            ..Default::default()
        };
        // Local providers return None from get_api_key(), so resolve fails
        let result = resolve_api_key(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_fetch_anthropic_models() {
        let models = fetch_anthropic_cloud_models();
        assert!(!models.is_empty());
        assert!(models.iter().any(|m| m.contains("claude")));
    }

    #[test]
    fn test_generate_cloud_response_wrong_provider() {
        let config = AiConfig::default(); // Ollama
        let result = generate_cloud_response(&config, &[], "");
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("not a cloud provider"));
    }

    #[test]
    fn test_fetch_cloud_models_wrong_provider() {
        let config = AiConfig::default(); // Ollama
        let result = fetch_cloud_models(&config);
        assert!(result.is_err());
    }

    #[test]
    fn test_cloud_provider_base_urls() {
        let mut config = AiConfig::default();

        config.provider = AiProvider::OpenAI;
        assert_eq!(config.get_base_url(), "https://api.openai.com");

        config.provider = AiProvider::Anthropic;
        assert_eq!(config.get_base_url(), "https://api.anthropic.com");
    }

    #[test]
    fn test_is_cloud() {
        assert!(AiProvider::OpenAI.is_cloud());
        assert!(AiProvider::Anthropic.is_cloud());
        assert!(!AiProvider::Ollama.is_cloud());
        assert!(!AiProvider::LMStudio.is_cloud());
    }

    #[test]
    fn test_cloud_display_names() {
        assert_eq!(AiProvider::OpenAI.display_name(), "OpenAI");
        assert_eq!(AiProvider::Anthropic.display_name(), "Anthropic");
    }

    #[test]
    fn test_gemini_is_cloud() {
        assert!(AiProvider::Gemini.is_cloud());
    }

    #[test]
    fn test_gemini_display_name() {
        assert_eq!(AiProvider::Gemini.display_name(), "Google Gemini");
    }

    #[test]
    fn test_gemini_base_url() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::Gemini;
        assert_eq!(
            config.get_base_url(),
            "https://generativelanguage.googleapis.com"
        );
    }

    #[test]
    fn test_fetch_gemini_models() {
        let models = fetch_gemini_cloud_models();
        assert!(!models.is_empty());
        assert!(models.iter().any(|m| m.contains("gemini")));
        assert!(models.iter().any(|m| m.contains("flash")));
    }

    #[test]
    fn test_fetch_cloud_models_gemini() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::Gemini;
        let models = fetch_cloud_models(&config).unwrap();
        assert!(!models.is_empty());
        assert!(models.iter().any(|m| m.contains("gemini")));
    }

    #[test]
    fn test_bedrock_base_url() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::Bedrock {
            region: "us-east-1".to_string(),
        };
        assert_eq!(
            config.get_base_url(),
            "https://bedrock-runtime.us-east-1.amazonaws.com"
        );
    }

    #[test]
    fn test_bedrock_is_cloud() {
        assert!(AiProvider::Bedrock {
            region: "us-west-2".to_string()
        }
        .is_cloud());
    }

    #[test]
    fn test_bedrock_display_name() {
        assert_eq!(
            AiProvider::Bedrock {
                region: "eu-west-1".to_string()
            }
            .display_name(),
            "AWS Bedrock"
        );
    }

    #[test]
    fn test_fetch_cloud_models_bedrock() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::Bedrock {
            region: "us-east-1".to_string(),
        };
        let models = fetch_cloud_models(&config).unwrap();
        assert!(!models.is_empty());
        assert!(models
            .iter()
            .any(|m| m.contains("claude") || m.contains("anthropic")));
    }

    #[cfg(not(feature = "aws-bedrock"))]
    #[test]
    fn test_generate_cloud_response_bedrock_needs_feature() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::Bedrock {
            region: "us-east-1".to_string(),
        };
        config.api_key = "test-key".to_string();
        let result = generate_cloud_response(&config, &[], "");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("aws-bedrock"));
    }

    #[test]
    fn test_resolve_api_key_gemini() {
        let config = AiConfig {
            provider: AiProvider::Gemini,
            api_key: "gemini-test-key".to_string(),
            ..Default::default()
        };
        let key = resolve_api_key(&config).unwrap();
        assert_eq!(key, "gemini-test-key");
    }

    #[test]
    fn test_resolve_api_key_bedrock() {
        let config = AiConfig {
            provider: AiProvider::Bedrock {
                region: "us-east-1".to_string(),
            },
            api_key: "aws-key".to_string(),
            ..Default::default()
        };
        let key = resolve_api_key(&config).unwrap();
        assert_eq!(key, "aws-key");
    }

    #[test]
    fn test_azure_openai_url_construction() {
        let url = azure_openai_url("https://my-resource.openai.azure.com", "gpt-4o");
        assert_eq!(
            url,
            "https://my-resource.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21"
        );
        // Trailing slash on endpoint should be stripped
        let url2 = azure_openai_url("https://my-resource.openai.azure.com/", "gpt-4o");
        assert_eq!(url, url2);
    }

    #[test]
    fn test_azure_openai_unreachable_returns_err() {
        let config = AiConfig {
            provider: AiProvider::AzureOpenAI {
                endpoint: "http://127.0.0.1:1".to_string(),
                deployment: "gpt-4o".to_string(),
            },
            api_key: "fake-key".to_string(),
            selected_model: "gpt-4o".to_string(),
            ..Default::default()
        };
        let result = generate_azure_openai_cloud(&config, &[], "");
        assert!(result.is_err());
    }

    #[test]
    fn test_fetch_azure_openai_models() {
        let models = fetch_azure_openai_models();
        assert!(!models.is_empty());
        assert!(models.iter().any(|m| m.contains("gpt-4o")));
    }

    // -- Vision-aware cloud generation: payload-only tests (no network) --

    #[cfg(feature = "vision")]
    #[test]
    fn test_openai_vision_returns_error_without_api_key() {
        use crate::vision::{ImageInput, VisionMessage};
        // Clear env so resolve_api_key fails deterministically.
        std::env::remove_var("OPENAI_API_KEY");
        let config = AiConfig {
            provider: AiProvider::OpenAI,
            api_key: String::new(),
            selected_model: "gpt-4o".to_string(),
            ..Default::default()
        };
        let msgs = vec![VisionMessage::user(
            "describe",
            vec![ImageInput::from_url("https://example.com/x.png")],
        )];
        let result = generate_openai_cloud_with_images(&config, &msgs, "");
        assert!(result.is_err(), "expected key-resolution failure");
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_anthropic_vision_returns_error_without_api_key() {
        use crate::vision::{ImageInput, VisionMessage};
        std::env::remove_var("ANTHROPIC_API_KEY");
        let config = AiConfig {
            provider: AiProvider::Anthropic,
            api_key: String::new(),
            selected_model: "claude-3-5-sonnet-20241022".to_string(),
            ..Default::default()
        };
        let msgs = vec![VisionMessage::user(
            "describe",
            vec![ImageInput::from_bytes(&[0xFF], "image/jpeg")],
        )];
        let result = generate_anthropic_cloud_with_images(&config, &msgs, "");
        assert!(result.is_err());
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_gemini_vision_returns_error_without_api_key() {
        use crate::vision::{ImageInput, VisionMessage};
        std::env::remove_var("GOOGLE_API_KEY");
        let config = AiConfig {
            provider: AiProvider::Gemini,
            api_key: String::new(),
            selected_model: "gemini-1.5-flash".to_string(),
            ..Default::default()
        };
        let msgs = vec![VisionMessage::user(
            "describe",
            vec![ImageInput::from_bytes(&[0xFF], "image/png")],
        )];
        let result = generate_gemini_cloud_with_images(&config, &msgs, "");
        assert!(result.is_err());
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_dispatch_with_images_rejects_local_provider() {
        use crate::vision::{ImageInput, VisionMessage};
        let config = AiConfig {
            provider: AiProvider::Ollama,
            selected_model: "llava".to_string(),
            ..Default::default()
        };
        let msgs = vec![VisionMessage::user(
            "x",
            vec![ImageInput::from_url("https://e.com/x.png")],
        )];
        let result = generate_cloud_response_with_images(&config, &msgs, "");
        assert!(
            result.is_err(),
            "Ollama is not a cloud provider — must reject"
        );
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_dispatch_with_images_rejects_bedrock() {
        use crate::vision::{ImageInput, VisionMessage};
        let config = AiConfig {
            provider: AiProvider::Bedrock {
                region: "us-east-1".to_string(),
            },
            selected_model: "anthropic.claude-3-5-sonnet-20241022-v2:0".to_string(),
            ..Default::default()
        };
        let msgs = vec![VisionMessage::user(
            "x",
            vec![ImageInput::from_url("https://e.com/x.png")],
        )];
        let err = generate_cloud_response_with_images(&config, &msgs, "")
            .expect_err("expected bedrock rejection");
        assert!(format!("{:?}", err).contains("does not support vision"));
    }
}
