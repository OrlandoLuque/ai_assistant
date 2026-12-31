//! Configuration types for AI providers

use serde::{Deserialize, Serialize};

use crate::error::{AiError, AiResult, ConfigError};
use crate::retry::RetryConfig;

/// Default URL for `llama.cpp` `llama-server` (matches upstream default).
fn default_llamacpp_url() -> String {
    "http://127.0.0.1:8080".to_string()
}

/// Default URL for vLLM OpenAI-compatible server (matches upstream default).
fn default_vllm_url() -> String {
    "http://127.0.0.1:8000".to_string()
}

/// Available AI provider types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[non_exhaustive]
pub enum AiProvider {
    /// Ollama (native API)
    Ollama,
    /// LM Studio (OpenAI-compatible)
    LMStudio,
    /// oobabooga's text-generation-webui (OpenAI-compatible)
    TextGenWebUI,
    /// Kobold.cpp / KoboldAI
    KoboldCpp,
    /// LocalAI (OpenAI-compatible)
    LocalAI,
    /// llama.cpp `llama-server` (OpenAI-compatible).
    ///
    /// Works with both upstream llama.cpp and forks such as PrismML's
    /// `PrismML-Eng/llama.cpp` (which adds the custom `Q1_0` quantization
    /// type used by the Bonsai 1-bit models).
    LlamaCpp,
    /// vLLM OpenAI-compatible high-throughput server.
    ///
    /// vLLM (<https://github.com/vllm-project/vllm>) is a GPU-optimized LLM
    /// serving engine using PagedAttention + continuous batching for
    /// high-concurrency workloads (multi-agent, eval batches, research
    /// pipelines). Loads any HuggingFace transformer repo by ID and exposes
    /// `/v1/chat/completions`, `/v1/models`, `/version`, `/health`,
    /// `/metrics`, and `/v1/load_lora_adapter` (LoRA hot-swap).
    VLLM,
    /// Custom OpenAI-compatible endpoint
    OpenAICompatible { base_url: String },
    /// OpenAI cloud API (requires API key)
    OpenAI,
    /// Anthropic cloud API (requires API key)
    Anthropic,
    /// Google Gemini API (requires API key)
    Gemini,
    /// AWS Bedrock (requires AWS credentials)
    Bedrock { region: String },
    /// Groq cloud API (OpenAI-compatible, requires API key)
    Groq,
    /// Together AI cloud API (OpenAI-compatible, requires API key)
    Together,
    /// Fireworks AI cloud API (OpenAI-compatible, requires API key)
    Fireworks,
    /// DeepSeek cloud API (OpenAI-compatible, requires API key)
    DeepSeek,
    /// Mistral AI cloud API (OpenAI-compatible, requires API key)
    Mistral,
    /// Perplexity cloud API (OpenAI-compatible, requires API key)
    Perplexity,
    /// OpenRouter cloud API (OpenAI-compatible, requires API key)
    OpenRouter,
    /// Azure OpenAI Service (requires endpoint, deployment name, and API key)
    AzureOpenAI {
        endpoint: String,
        deployment: String,
    },
}

impl Default for AiProvider {
    fn default() -> Self {
        AiProvider::Ollama
    }
}

impl AiProvider {
    /// The provider that a configuration or a command line names, in any case
    /// and with `-`, `_` or neither between its words.
    ///
    /// The address of `openai_compatible` is empty until
    /// [`AiConfig::set_url`]. Bedrock takes its region from `AWS_REGION` and
    /// Azure its endpoint and deployment from `AZURE_OPENAI_ENDPOINT` and
    /// `AZURE_OPENAI_DEPLOYMENT`.
    ///
    /// # Errors
    ///
    /// If no provider has that name.
    pub fn from_name(name: &str) -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).unwrap_or_default();
        let plain = name.trim().to_lowercase().replace(['-', '_', '.'], "");
        Ok(match plain.as_str() {
            "ollama" => Self::Ollama,
            "lmstudio" => Self::LMStudio,
            "textgenwebui" | "textgen" => Self::TextGenWebUI,
            "kobold" | "koboldcpp" => Self::KoboldCpp,
            "localai" => Self::LocalAI,
            "llamacpp" => Self::LlamaCpp,
            "vllm" => Self::VLLM,
            "openaicompatible" | "oaicompatible" | "compatible" | "proxy" | "mesh" => {
                Self::OpenAICompatible {
                    base_url: String::new(),
                }
            }
            "openai" => Self::OpenAI,
            "anthropic" => Self::Anthropic,
            "gemini" | "google" => Self::Gemini,
            "bedrock" | "awsbedrock" => Self::Bedrock {
                region: Some(var("AWS_REGION"))
                    .filter(|region| !region.is_empty())
                    .unwrap_or_else(|| "us-east-1".to_string()),
            },
            "groq" => Self::Groq,
            "together" => Self::Together,
            "fireworks" => Self::Fireworks,
            "deepseek" => Self::DeepSeek,
            "mistral" => Self::Mistral,
            "perplexity" => Self::Perplexity,
            "openrouter" => Self::OpenRouter,
            "azure" | "azureopenai" => Self::AzureOpenAI {
                endpoint: var("AZURE_OPENAI_ENDPOINT"),
                deployment: var("AZURE_OPENAI_DEPLOYMENT"),
            },
            _ => {
                return Err(format!(
                    "unknown provider '{name}': it can be ollama, lm_studio, text_gen_webui, \
                     kobold, local_ai, llamacpp, vllm, openai_compatible, openai, anthropic, \
                     gemini, bedrock, groq, together, fireworks, deepseek, mistral, perplexity, \
                     openrouter or azure"
                ))
            }
        })
    }

    /// Get a human-readable name for the provider
    pub fn display_name(&self) -> &str {
        match self {
            AiProvider::Ollama => "Ollama",
            AiProvider::LMStudio => "LM Studio",
            AiProvider::TextGenWebUI => "text-generation-webui",
            AiProvider::KoboldCpp => "Kobold.cpp",
            AiProvider::LocalAI => "LocalAI",
            AiProvider::LlamaCpp => "llama.cpp",
            AiProvider::VLLM => "vLLM",
            AiProvider::OpenAICompatible { .. } => "OpenAI Compatible",
            AiProvider::OpenAI => "OpenAI",
            AiProvider::Anthropic => "Anthropic",
            AiProvider::Gemini => "Google Gemini",
            AiProvider::Bedrock { .. } => "AWS Bedrock",
            AiProvider::Groq => "Groq",
            AiProvider::Together => "Together AI",
            AiProvider::Fireworks => "Fireworks AI",
            AiProvider::DeepSeek => "DeepSeek",
            AiProvider::Mistral => "Mistral AI",
            AiProvider::Perplexity => "Perplexity",
            AiProvider::OpenRouter => "OpenRouter",
            AiProvider::AzureOpenAI { .. } => "Azure OpenAI",
        }
    }

    /// Get an icon for the provider (emoji)
    pub fn icon(&self) -> &str {
        match self {
            AiProvider::Ollama => "🦙",
            AiProvider::LMStudio => "🎬",
            AiProvider::TextGenWebUI => "🌐",
            AiProvider::KoboldCpp => "🐉",
            AiProvider::LocalAI => "🤖",
            AiProvider::LlamaCpp => "🦫",
            AiProvider::VLLM => "🚀",
            AiProvider::OpenAICompatible { .. } => "🔌",
            AiProvider::OpenAI => "🧠",
            AiProvider::Anthropic => "🏛️",
            AiProvider::Gemini => "💎",
            AiProvider::Bedrock { .. } => "☁️",
            AiProvider::Groq => "⚡",
            AiProvider::Together => "🤝",
            AiProvider::Fireworks => "🎆",
            AiProvider::DeepSeek => "🔍",
            AiProvider::Mistral => "🌬️",
            AiProvider::Perplexity => "🔮",
            AiProvider::OpenRouter => "🔀",
            AiProvider::AzureOpenAI { .. } => "☁️",
        }
    }

    /// Check if this provider uses OpenAI-compatible API
    pub fn is_openai_compatible(&self) -> bool {
        matches!(
            self,
            AiProvider::LMStudio
                | AiProvider::TextGenWebUI
                | AiProvider::LocalAI
                | AiProvider::LlamaCpp
                | AiProvider::VLLM
                | AiProvider::OpenAICompatible { .. }
                | AiProvider::OpenAI
                | AiProvider::Groq
                | AiProvider::Together
                | AiProvider::Fireworks
                | AiProvider::DeepSeek
                | AiProvider::Mistral
                | AiProvider::Perplexity
                | AiProvider::OpenRouter
                | AiProvider::AzureOpenAI { .. }
        )
    }

    /// Check if this is a cloud provider requiring an API key.
    pub fn is_cloud(&self) -> bool {
        matches!(
            self,
            AiProvider::OpenAI
                | AiProvider::Anthropic
                | AiProvider::Gemini
                | AiProvider::Bedrock { .. }
                | AiProvider::Groq
                | AiProvider::Together
                | AiProvider::Fireworks
                | AiProvider::DeepSeek
                | AiProvider::Mistral
                | AiProvider::Perplexity
                | AiProvider::OpenRouter
                | AiProvider::AzureOpenAI { .. }
        )
    }
}

/// AI Assistant configuration
#[derive(Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AiConfig {
    /// Current provider
    pub provider: AiProvider,
    /// Currently selected model name
    pub selected_model: String,
    /// Ollama API URL
    pub ollama_url: String,
    /// LM Studio API URL
    pub lm_studio_url: String,
    /// text-generation-webui API URL
    pub text_gen_webui_url: String,
    /// Kobold.cpp API URL
    pub kobold_url: String,
    /// LocalAI API URL
    pub local_ai_url: String,
    /// llama.cpp `llama-server` URL (and PrismML fork).
    /// Default port for upstream llama-server is 8080.
    #[serde(default = "default_llamacpp_url")]
    pub llamacpp_url: String,
    /// vLLM OpenAI-compatible server URL.
    /// Default port for vLLM is 8000.
    #[serde(default = "default_vllm_url")]
    pub vllm_url: String,
    /// Custom OpenAI-compatible URL
    pub custom_url: String,
    /// API key for cloud providers (OpenAI, Anthropic).
    /// Falls back to env vars OPENAI_API_KEY / ANTHROPIC_API_KEY if empty.
    #[serde(default)]
    pub api_key: String,
    /// Maximum number of history messages to include in context
    pub max_history_messages: usize,
    /// Temperature for generation (0.0 - 2.0).
    ///
    /// Not sent to the cloud models that do not take one: OpenAI's o-series and
    /// GPT-5 on, and Claude from 4.7. Nor to any Claude when `top_p` is set,
    /// because it takes one of the two.
    pub temperature: f32,
    /// Nucleus sampling (0.0 - 1.0), or `None` (default) to leave it to the
    /// server. A model that does not take it answers with its own error.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Pick from the `top_k` likeliest tokens only, or `None` to leave it to the
    /// server.
    ///
    /// Like the two below, it is sent to every provider when it is set, under the
    /// name each one uses. A service that does not have it answers with its own
    /// error, as OpenAI does for this one.
    #[serde(default)]
    pub top_k: Option<u32>,
    /// How much a token that was already used is held back: 1.0 is not at all.
    /// `None` leaves it to the server, except Kobold.cpp, which gets 1.1.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// The reply ends before the first of these texts. Empty by default.
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    /// Retry configuration for network operations.
    /// Skipped during serialization; defaults to `RetryConfig::default()` on deserialization.
    #[serde(skip)]
    pub retry_config: RetryConfig,
    /// Optional path to a multimodal projector (`mmproj.gguf`) that pairs
    /// with the selected base model when running `llama-server` /
    /// `koboldcpp`. The library does not load it itself — the server
    /// must be started with `--mmproj <path>`. The field exists so the
    /// CLI / GUI can persist the user's choice and so future embedded
    /// launchers know which projector to pass through. Validated via
    /// [`crate::mmproj::MultimodalProjector::from_path`] at config load
    /// time when the `vision` feature is enabled.
    #[serde(default)]
    pub mmproj_path: Option<std::path::PathBuf>,
    /// Override for the Ollama context window (`num_ctx`) in tokens.
    ///
    /// `None` (default) auto-sizes `num_ctx` to fit the prompt, capped at a
    /// VRAM-safe ceiling and at the model's real window. Set an explicit value
    /// to request a larger window when you have the VRAM (e.g. to keep a big
    /// injected knowledge document fully in context) — but note that an
    /// over-large `num_ctx` allocates a proportionally large KV cache and can
    /// OOM/crash the Ollama server. Capped at the model's real context size.
    #[serde(default)]
    pub ollama_num_ctx: Option<usize>,
    /// Ollama embedding model for **semantic** knowledge retrieval (e.g.
    /// `"nomic-embed-text"`). When set and reachable, large-knowledge / fresh-
    /// context retrieval ranks passages by embedding similarity (handles
    /// paraphrase / synonyms); when `None` or unreachable it falls back to the
    /// always-available lexical term-overlap ranker.
    #[serde(default)]
    pub embedding_model: Option<String>,
    /// Sampling seed, for **reproducible** generation.
    ///
    /// `None` (default) lets the backend pick a fresh seed per request, so the
    /// same prompt can yield different completions. Setting a seed makes
    /// sampling deterministic: the same prompt, model and options produce
    /// byte-identical output across runs *at any temperature*.
    ///
    /// This is the right way to get reproducibility — reaching for
    /// `temperature = 0.0` instead is both weaker (it only removes the sampling
    /// randomness, not the seed's effect on tie-breaks) and, on some
    /// Ollama/llama.cpp builds, actively dangerous: near-greedy sampling can
    /// abort the runner mid-request (`Assertion failed: found` in
    /// `llama-sampling.cpp`), which surfaces to the caller as a connection
    /// failure. A fixed seed at a normal temperature avoids that path.
    ///
    /// Currently sent to Ollama; providers that do not accept a seed ignore it.
    #[serde(default)]
    pub seed: Option<u64>,

    /// The most one reply may write, in tokens, or `None` to leave it to the
    /// server (V529).
    ///
    /// Sent as `max_tokens` to OpenAI-compatible servers (llama.cpp's
    /// `llama-server`, vLLM, LM Studio, text-generation-webui) and to Claude, as
    /// `max_completion_tokens` to OpenAI and Azure, as `maxOutputTokens` to
    /// Gemini, as `max_length` to Kobold.cpp and as `num_predict` to Ollama.
    /// Claude and Gemini get 4096 with `None`, and Kobold.cpp 2048. To the rest
    /// `None` sends nothing, which is what every request did before V529 --- and what the server then does is its own
    /// default: `-1`, «no limit», on llama-server and Ollama. A model caught
    /// repeating itself then writes until its context is full.
    ///
    /// On llama-server a value here takes priority over the server's own
    /// `--n-predict` (its source: «the per-request limit takes priority over
    /// the global one»), so a caller that also starts the server should pass
    /// the same number in both places.
    #[serde(default)]
    pub max_reply_tokens: Option<u32>,
    /// Plazos de red de las llamadas en streaming.
    ///
    /// Ver [`StreamTimeouts`]. Hasta V440 `AiConfig` no tenia **ni un** campo
    /// de plazo: los 300 s de un stream eran un literal en `providers.rs`, asi
    /// que un llamante con un modelo que carga lento no tenia forma de subirlos
    /// ni de bajarlos.
    #[serde(default)]
    pub stream_timeouts: StreamTimeouts,
}

with_setters!(AiConfig {
    with_custom_url -> custom_url: String,
    with_embedding_model -> embedding_model: Option<String>,
    with_kobold_url -> kobold_url: String,
    with_llamacpp_url -> llamacpp_url: String,
    with_lm_studio_url -> lm_studio_url: String,
    with_local_ai_url -> local_ai_url: String,
    with_mmproj_path -> mmproj_path: Option<std::path::PathBuf>,
    with_ollama_num_ctx -> ollama_num_ctx: Option<usize>,
    with_ollama_url -> ollama_url: String,
    with_repeat_penalty -> repeat_penalty: Option<f32>,
    with_stop_sequences -> stop_sequences: Vec<String>,
    with_stream_timeouts -> stream_timeouts: StreamTimeouts,
    with_text_gen_webui_url -> text_gen_webui_url: String,
    with_top_k -> top_k: Option<u32>,
    with_top_p -> top_p: Option<f32>,
    with_vllm_url -> vllm_url: String,
});

/// Plazos de red de una respuesta en **streaming**, en segundos.
///
/// Dos valores y no uno, porque un stream de tokens no se vigila con un plazo
/// total:
///
/// * `total_secs` es un **tope**, para que una conexion que gotea no se quede
///   para siempre.
/// * `stall_secs` es la politica: tantos segundos **sin recibir un token** y se
///   da por muerto.
///
/// Solo se aplican al streaming. Una generacion NO en streaming no manda nada
/// hasta terminar, asi que para ella un plazo de atasco seria un plazo total
/// disfrazado --- y mataria una respuesta larga legitima. Esa distincion es la
/// razon de que esto no se aplique a los cinco `send` de `providers.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StreamTimeouts {
    /// Tope total de un stream, en segundos. Por defecto 1800 (media hora).
    pub total_secs: u64,
    /// Segundos de silencio tolerados. Por defecto 180.
    ///
    /// Ciento ochenta y no treinta porque la primera ficha puede tardar: en
    /// este repositorio se midio una recarga de Ollama de **166 s** cuando tuvo
    /// que repartir capas con la CPU, y eso cuenta como silencio.
    pub stall_secs: u64,
}

impl Default for StreamTimeouts {
    fn default() -> Self {
        Self {
            total_secs: 1800,
            stall_secs: 180,
        }
    }
}

impl StreamTimeouts {
    /// El tope total como [`std::time::Duration`].
    pub fn total(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.total_secs)
    }

    /// El plazo de atasco como [`std::time::Duration`].
    pub fn stall(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.stall_secs)
    }

    /// Cambia el tope total.
    pub fn with_total_secs(mut self, secs: u64) -> Self {
        self.total_secs = secs;
        self
    }

    /// Cambia el plazo de atasco.
    pub fn with_stall_secs(mut self, secs: u64) -> Self {
        self.stall_secs = secs;
        self
    }
}

impl std::fmt::Debug for AiConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AiConfig")
            .field("provider", &self.provider)
            .field("selected_model", &self.selected_model)
            .field("ollama_url", &self.ollama_url)
            .field("lm_studio_url", &self.lm_studio_url)
            .field("text_gen_webui_url", &self.text_gen_webui_url)
            .field("kobold_url", &self.kobold_url)
            .field("local_ai_url", &self.local_ai_url)
            .field("llamacpp_url", &self.llamacpp_url)
            .field("vllm_url", &self.vllm_url)
            .field("custom_url", &self.custom_url)
            .field(
                "api_key",
                &if self.api_key.is_empty() {
                    "<empty>"
                } else {
                    "<REDACTED>"
                },
            )
            .field("max_history_messages", &self.max_history_messages)
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("repeat_penalty", &self.repeat_penalty)
            .field("stop_sequences", &self.stop_sequences)
            .field(
                "mmproj_path",
                &self
                    .mmproj_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|s| s.to_string_lossy().into_owned()),
            )
            .field("ollama_num_ctx", &self.ollama_num_ctx)
            .field("embedding_model", &self.embedding_model)
            .field("seed", &self.seed)
            .field("stream_timeouts", &self.stream_timeouts)
            .finish()
    }
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            provider: AiProvider::Ollama,
            selected_model: String::new(),
            ollama_url: "http://127.0.0.1:11434".to_string(),
            lm_studio_url: "http://127.0.0.1:1234".to_string(),
            text_gen_webui_url: "http://127.0.0.1:5000".to_string(),
            kobold_url: "http://127.0.0.1:5001".to_string(),
            local_ai_url: "http://127.0.0.1:8080".to_string(),
            llamacpp_url: default_llamacpp_url(),
            vllm_url: default_vllm_url(),
            custom_url: String::new(),
            api_key: String::new(),
            max_history_messages: 20,
            temperature: 0.7,
            top_p: None,
            top_k: None,
            repeat_penalty: None,
            stop_sequences: Vec::new(),
            retry_config: RetryConfig::default(),
            mmproj_path: None,
            ollama_num_ctx: None,
            embedding_model: None,
            seed: None,
            max_reply_tokens: None,
            stream_timeouts: StreamTimeouts::default(),
        }
    }
}

impl AiConfig {
    /// Set the address of the current provider, which is what
    /// [`get_base_url`](Self::get_base_url) gives. Set the provider first.
    ///
    /// # Errors
    ///
    /// If the provider has one address only, as OpenAI: for another service that
    /// speaks its protocol, the provider is `OpenAICompatible`.
    pub fn set_url(&mut self, url: &str) -> Result<(), String> {
        let url = url.to_string();
        match &mut self.provider {
            AiProvider::Ollama => self.ollama_url = url,
            AiProvider::LMStudio => self.lm_studio_url = url,
            AiProvider::TextGenWebUI => self.text_gen_webui_url = url,
            AiProvider::KoboldCpp => self.kobold_url = url,
            AiProvider::LocalAI => self.local_ai_url = url,
            AiProvider::LlamaCpp => self.llamacpp_url = url,
            AiProvider::VLLM => self.vllm_url = url,
            AiProvider::OpenAICompatible { base_url } => {
                self.custom_url.clone_from(&url);
                *base_url = url;
            }
            AiProvider::AzureOpenAI { endpoint, .. } => *endpoint = url,
            fixed => {
                return Err(format!(
                    "the address of {} cannot be changed; for another service that speaks \
                     like OpenAI, the provider is openai_compatible",
                    fixed.display_name()
                ))
            }
        }
        Ok(())
    }

    /// Get the base URL for the current provider
    pub fn get_base_url(&self) -> String {
        self.get_provider_url(&self.provider)
    }

    /// Validate the configured `mmproj_path`, if any. Returns:
    ///
    /// * `None` — no path configured.
    /// * `Some(Ok(_))` — path validated successfully.
    /// * `Some(Err(_))` — path was set but failed validation. Caller
    ///   decides whether to warn-log, surface to UI, or refuse to start.
    ///
    /// Validation is intentionally non-fatal at config load: a stale
    /// path in a config file should not stop the assistant from running
    /// text-only requests. See [`crate::mmproj::MultimodalProjector::from_path`]
    /// for the full check pipeline.
    #[cfg(feature = "vision")]
    pub fn validated_mmproj(
        &self,
    ) -> Option<Result<crate::mmproj::MultimodalProjector, crate::mmproj::MmprojValidationError>>
    {
        self.mmproj_path
            .as_ref()
            .map(crate::mmproj::MultimodalProjector::from_path)
    }

    /// Get URL for a specific provider
    pub fn get_provider_url(&self, provider: &AiProvider) -> String {
        match provider {
            AiProvider::Ollama => self.ollama_url.clone(),
            AiProvider::LMStudio => self.lm_studio_url.clone(),
            AiProvider::TextGenWebUI => self.text_gen_webui_url.clone(),
            AiProvider::KoboldCpp => self.kobold_url.clone(),
            AiProvider::LocalAI => self.local_ai_url.clone(),
            AiProvider::LlamaCpp => self.llamacpp_url.clone(),
            AiProvider::VLLM => self.vllm_url.clone(),
            AiProvider::OpenAICompatible { base_url } => base_url.clone(),
            AiProvider::OpenAI => "https://api.openai.com".to_string(),
            AiProvider::Anthropic => "https://api.anthropic.com".to_string(),
            AiProvider::Gemini => "https://generativelanguage.googleapis.com".to_string(),
            AiProvider::Bedrock { ref region } => {
                format!("https://bedrock-runtime.{}.amazonaws.com", region)
            }
            AiProvider::Groq => "https://api.groq.com/openai".to_string(),
            AiProvider::Together => "https://api.together.xyz".to_string(),
            AiProvider::Fireworks => "https://api.fireworks.ai/inference".to_string(),
            AiProvider::DeepSeek => "https://api.deepseek.com".to_string(),
            AiProvider::Mistral => "https://api.mistral.ai".to_string(),
            AiProvider::Perplexity => "https://api.perplexity.ai".to_string(),
            AiProvider::OpenRouter => "https://openrouter.ai/api".to_string(),
            AiProvider::AzureOpenAI { ref endpoint, .. } => endpoint.clone(),
        }
    }

    /// Get the API key for the current cloud provider.
    ///
    /// Returns the configured `api_key` if non-empty, otherwise falls back
    /// to the appropriate environment variable:
    /// - `OPENAI_API_KEY` for OpenAI
    /// - `ANTHROPIC_API_KEY` for Anthropic
    ///
    /// Returns `None` for local providers or if no key is found.
    pub fn get_api_key(&self) -> Option<String> {
        if !self.api_key.is_empty() {
            return Some(self.api_key.clone());
        }
        match &self.provider {
            AiProvider::OpenAI => std::env::var("OPENAI_API_KEY").ok(),
            AiProvider::Anthropic => std::env::var("ANTHROPIC_API_KEY").ok(),
            AiProvider::Gemini => std::env::var("GOOGLE_API_KEY")
                .or_else(|_| std::env::var("GEMINI_API_KEY"))
                .ok(),
            AiProvider::Bedrock { .. } => {
                // AWS Bedrock uses AWS credentials (access key + secret), not a single API key.
                // Return access key if available.
                std::env::var("AWS_ACCESS_KEY_ID").ok()
            }
            AiProvider::Groq => std::env::var("GROQ_API_KEY").ok(),
            AiProvider::Together => std::env::var("TOGETHER_API_KEY").ok(),
            AiProvider::Fireworks => std::env::var("FIREWORKS_API_KEY").ok(),
            AiProvider::DeepSeek => std::env::var("DEEPSEEK_API_KEY").ok(),
            AiProvider::Mistral => std::env::var("MISTRAL_API_KEY").ok(),
            AiProvider::Perplexity => std::env::var("PERPLEXITY_API_KEY").ok(),
            AiProvider::OpenRouter => std::env::var("OPENROUTER_API_KEY").ok(),
            AiProvider::AzureOpenAI { .. } => std::env::var("AZURE_OPENAI_API_KEY").ok(),
            _ => None,
        }
    }

    // -------------------------------------------------------------------------
    // Fluent builder helpers (V161)
    //
    // `AiConfig` keeps all fields `pub` and its `Default`, so direct field
    // assignment still works exactly as before. These additive, chainable
    // setters make the common "start from default, tweak a few things" path
    // read nicely and pair with `validate()` for a fail-fast check.
    // -------------------------------------------------------------------------

    /// Choose the provider (chainable). Equivalent to assigning `.provider`.
    pub fn with_provider(mut self, provider: AiProvider) -> Self {
        self.provider = provider;
        self
    }

    /// Choose the model name (chainable).
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.selected_model = model.into();
        self
    }

    /// Set the cloud API key (chainable). Overrides the env-var fallback used
    /// by [`get_api_key`](Self::get_api_key).
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = api_key.into();
        self
    }

    /// Set the generation temperature (chainable). Range is checked by
    /// [`validate`](Self::validate), not here.
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set how many history messages to keep in context (chainable).
    pub fn with_max_history_messages(mut self, max_history_messages: usize) -> Self {
        self.max_history_messages = max_history_messages;
        self
    }

    /// Set the retry policy for network operations (chainable).
    pub fn with_retry_config(mut self, retry_config: RetryConfig) -> Self {
        self.retry_config = retry_config;
        self
    }

    /// Pin the sampling seed for reproducible generation (chainable).
    ///
    /// Prefer this over `temperature = 0.0` when you need repeatable output —
    /// see [`seed`](Self::seed) for why.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Cap every reply at `tokens` (chainable). See
    /// [`max_reply_tokens`](Self::max_reply_tokens).
    pub fn with_max_reply_tokens(mut self, tokens: u32) -> Self {
        self.max_reply_tokens = Some(tokens);
        self
    }

    /// Validate the configuration, catching mistakes that would otherwise only
    /// surface as confusing runtime failures:
    ///
    /// * `temperature` outside the documented `0.0..=2.0` range, or `top_p`
    ///   outside `0.0..=1.0`,
    /// * a `repeat_penalty` that is not above zero, or an empty stop sequence,
    /// * a cloud provider selected with no API key (neither configured nor
    ///   reachable via the provider's `*_API_KEY` environment variable),
    /// * a provider that resolves to an empty base URL.
    ///
    /// This is opt-in — call it after building a config if you want a
    /// fail-fast check. Returns `Ok(())` when the config is usable as-is.
    pub fn validate(&self) -> AiResult<()> {
        if !(0.0..=2.0).contains(&self.temperature) {
            return Err(AiError::Config(ConfigError::InvalidValue {
                field: "temperature".to_string(),
                value: self.temperature.to_string(),
                expected: "a value in 0.0..=2.0".to_string(),
            }));
        }
        if let Some(top_p) = self.top_p.filter(|p| !(0.0..=1.0).contains(p)) {
            return Err(AiError::Config(ConfigError::InvalidValue {
                field: "top_p".to_string(),
                value: top_p.to_string(),
                expected: "a value in 0.0..=1.0".to_string(),
            }));
        }
        let above_zero = |p: &f32| p.is_finite() && *p > 0.0;
        if let Some(penalty) = self.repeat_penalty.filter(|p| !above_zero(p)) {
            return Err(AiError::Config(ConfigError::InvalidValue {
                field: "repeat_penalty".to_string(),
                value: penalty.to_string(),
                expected: "a value above 0.0".to_string(),
            }));
        }
        if self.stop_sequences.iter().any(String::is_empty) {
            return Err(AiError::Config(ConfigError::InvalidValue {
                field: "stop_sequences".to_string(),
                value: String::new(),
                expected: "a text that is not empty".to_string(),
            }));
        }
        if self.provider.is_cloud() && self.get_api_key().is_none() {
            return Err(AiError::Config(ConfigError::MissingValue {
                field: "api_key".to_string(),
                description: format!(
                    "provider '{}' is a cloud provider and needs an API key \
                     (set AiConfig.api_key or the provider's *_API_KEY env var)",
                    self.provider.display_name()
                ),
            }));
        }
        if self.get_base_url().trim().is_empty() {
            return Err(AiError::Config(ConfigError::MissingValue {
                field: "base_url".to_string(),
                description: format!(
                    "provider '{}' resolves to an empty base URL",
                    self.provider.display_name()
                ),
            }));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ai_provider_defaults() {
        let provider = AiProvider::default();
        assert_eq!(provider, AiProvider::Ollama);
    }

    #[test]
    fn a_provider_is_known_by_its_name_or_not_at_all() {
        for name in ["lmstudio", "LM-Studio", "lm_studio"] {
            assert_eq!(AiProvider::from_name(name), Ok(AiProvider::LMStudio));
        }
        assert_eq!(AiProvider::from_name("llama.cpp"), Ok(AiProvider::LlamaCpp));
        assert!(AiProvider::from_name("olama")
            .unwrap_err()
            .contains("olama"));
        assert!(AiProvider::from_name("").is_err());
    }

    #[test]
    fn the_address_is_the_one_of_the_provider_in_use() {
        let local = [
            "ollama",
            "lm_studio",
            "text_gen_webui",
            "kobold",
            "local_ai",
            "llamacpp",
            "vllm",
            "openai_compatible",
            "azure",
        ];
        for name in local {
            let mut config = AiConfig {
                provider: AiProvider::from_name(name).unwrap(),
                ..AiConfig::default()
            };
            config.set_url("http://10.0.0.9:77").unwrap();
            assert!(
                config.get_base_url().starts_with("http://10.0.0.9:77"),
                "{name}: {}",
                config.get_base_url()
            );
        }
        let mut config = AiConfig {
            provider: AiProvider::OpenAI,
            ..AiConfig::default()
        };
        assert!(config.set_url("http://10.0.0.9:77").is_err());
        assert_eq!(config.get_base_url(), "https://api.openai.com");
    }

    #[test]
    fn test_config_builder_fluent() {
        let cfg = AiConfig::default()
            .with_provider(AiProvider::Ollama)
            .with_model("llama3")
            .with_temperature(0.5)
            .with_max_history_messages(10);
        assert_eq!(cfg.selected_model, "llama3");
        assert_eq!(cfg.temperature, 0.5);
        assert_eq!(cfg.max_history_messages, 10);
        // A local provider with a default URL validates cleanly.
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn test_config_seed_defaults_to_unset() {
        // Default must stay random-per-request: pinning a seed by accident would
        // make every caller's output silently repeat.
        assert_eq!(AiConfig::default().seed, None);

        let cfg = AiConfig::default().with_seed(42);
        assert_eq!(cfg.seed, Some(42));
        // A seed is orthogonal to temperature — reproducibility does not require
        // giving up sampling.
        assert!(cfg.with_temperature(0.5).validate().is_ok());
    }

    #[test]
    fn a_penalty_of_nothing_and_an_empty_stop_are_refused() {
        let with = |p| AiConfig::default().with_repeat_penalty(Some(p)).validate();
        assert!(with(1.1).is_ok());
        for bad in [0.0, -1.0, f32::NAN] {
            assert!(with(bad).is_err(), "{bad}");
        }
        let stop = |text: &str| AiConfig::default().with_stop_sequences(vec![text.into()]);
        assert!(stop("END").validate().is_ok());
        assert!(stop("").validate().is_err());
    }

    #[test]
    fn test_config_validate_rejects_bad_top_p() {
        let with = |p| AiConfig::default().with_top_p(Some(p)).validate();
        assert!(with(1.5).is_err() && with(f32::NAN).is_err());
        assert!(with(0.9).is_ok());
    }

    #[test]
    fn test_config_validate_rejects_bad_temperature() {
        assert!(AiConfig::default()
            .with_temperature(5.0)
            .validate()
            .is_err());
        assert!(AiConfig::default()
            .with_temperature(-0.1)
            .validate()
            .is_err());
    }

    #[test]
    fn test_config_validate_cloud_requires_key() {
        let cfg = AiConfig::default()
            .with_provider(AiProvider::OpenAI)
            .with_api_key("");
        // Only assert the failure when the developer's env doesn't already
        // provide a key (otherwise the env fallback legitimately satisfies it).
        if std::env::var("OPENAI_API_KEY").is_err() {
            assert!(cfg.validate().is_err());
        }
        // With a key set, it must validate regardless of env.
        let cfg_keyed = AiConfig::default()
            .with_provider(AiProvider::OpenAI)
            .with_api_key("sk-test");
        assert!(cfg_keyed.validate().is_ok());
    }

    #[test]
    fn test_ai_provider_display_names() {
        assert_eq!(AiProvider::Ollama.display_name(), "Ollama");
        assert_eq!(AiProvider::LMStudio.display_name(), "LM Studio");
        assert_eq!(
            AiProvider::TextGenWebUI.display_name(),
            "text-generation-webui"
        );
        assert_eq!(AiProvider::KoboldCpp.display_name(), "Kobold.cpp");
        assert_eq!(AiProvider::LocalAI.display_name(), "LocalAI");
        assert_eq!(AiProvider::LlamaCpp.display_name(), "llama.cpp");
        let custom = AiProvider::OpenAICompatible {
            base_url: "http://custom".to_string(),
        };
        assert_eq!(custom.display_name(), "OpenAI Compatible");
    }

    #[test]
    fn test_ai_provider_openai_compatibility() {
        assert!(!AiProvider::Ollama.is_openai_compatible());
        assert!(AiProvider::LMStudio.is_openai_compatible());
        assert!(AiProvider::TextGenWebUI.is_openai_compatible());
        assert!(!AiProvider::KoboldCpp.is_openai_compatible());
        assert!(AiProvider::LocalAI.is_openai_compatible());
        assert!(AiProvider::LlamaCpp.is_openai_compatible());
        let custom = AiProvider::OpenAICompatible {
            base_url: "http://x".to_string(),
        };
        assert!(custom.is_openai_compatible());
    }

    #[test]
    fn test_llamacpp_default_url() {
        let config = AiConfig::default();
        assert_eq!(config.llamacpp_url, "http://127.0.0.1:8080");
    }

    #[test]
    fn test_llamacpp_get_provider_url() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::LlamaCpp;
        assert_eq!(config.get_base_url(), "http://127.0.0.1:8080");
        config.llamacpp_url = "http://127.0.0.1:9999".to_string();
        assert_eq!(config.get_base_url(), "http://127.0.0.1:9999");
    }

    #[test]
    fn test_llamacpp_not_cloud() {
        assert!(!AiProvider::LlamaCpp.is_cloud());
    }

    #[test]
    fn test_ai_config_defaults() {
        let config = AiConfig::default();
        assert_eq!(config.provider, AiProvider::Ollama);
        assert_eq!(config.ollama_url, "http://127.0.0.1:11434");
        assert_eq!(config.lm_studio_url, "http://127.0.0.1:1234");
        assert_eq!(config.max_history_messages, 20);
        assert!((config.temperature - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn test_ai_config_retry_config_default() {
        let config = AiConfig::default();
        // Default retry: 3 max retries, exponential backoff
        assert_eq!(config.retry_config.max_retries, 3);
        assert!(config.retry_config.add_jitter);
    }

    #[test]
    fn test_ai_config_get_base_url() {
        let config = AiConfig::default();
        assert_eq!(config.get_base_url(), "http://127.0.0.1:11434");

        let mut config2 = AiConfig::default();
        config2.provider = AiProvider::LMStudio;
        assert_eq!(config2.get_base_url(), "http://127.0.0.1:1234");

        let mut config3 = AiConfig::default();
        config3.provider = AiProvider::OpenAICompatible {
            base_url: "http://my-api:9000".to_string(),
        };
        assert_eq!(config3.get_base_url(), "http://my-api:9000");
    }

    #[test]
    fn test_cloud_providers() {
        assert!(AiProvider::OpenAI.is_cloud());
        assert!(AiProvider::Anthropic.is_cloud());
        assert!(!AiProvider::Ollama.is_cloud());
        assert!(!AiProvider::LMStudio.is_cloud());
    }

    #[test]
    fn test_provider_icons() {
        assert!(!AiProvider::Ollama.icon().is_empty());
        assert!(!AiProvider::OpenAI.icon().is_empty());
    }

    #[test]
    fn test_all_providers_have_display_names() {
        let providers = [
            AiProvider::Ollama,
            AiProvider::LMStudio,
            AiProvider::OpenAI,
            AiProvider::Anthropic,
            AiProvider::Gemini,
        ];
        for p in &providers {
            assert!(!p.display_name().is_empty());
        }
    }

    #[test]
    fn test_config_temperature_default() {
        let config = AiConfig::default();
        assert!(config.temperature >= 0.0 && config.temperature <= 2.0);
    }

    #[test]
    fn test_azure_openai_display_name() {
        let p = AiProvider::AzureOpenAI {
            endpoint: "https://x.openai.azure.com".into(),
            deployment: "gpt-4o".into(),
        };
        assert_eq!(p.display_name(), "Azure OpenAI");
    }

    #[test]
    fn test_azure_openai_is_cloud() {
        let p = AiProvider::AzureOpenAI {
            endpoint: "https://x.openai.azure.com".into(),
            deployment: "gpt-4o".into(),
        };
        assert!(p.is_cloud());
    }

    #[test]
    fn test_azure_openai_is_openai_compatible() {
        let p = AiProvider::AzureOpenAI {
            endpoint: "https://x.openai.azure.com".into(),
            deployment: "gpt-4o".into(),
        };
        assert!(p.is_openai_compatible());
    }

    #[test]
    fn test_vllm_default_url() {
        let config = AiConfig::default();
        assert_eq!(config.vllm_url, "http://127.0.0.1:8000");
    }

    #[test]
    fn test_vllm_get_provider_url() {
        let mut config = AiConfig::default();
        config.provider = AiProvider::VLLM;
        assert_eq!(config.get_base_url(), "http://127.0.0.1:8000");
        config.vllm_url = "http://gpu-box:8000".to_string();
        assert_eq!(config.get_base_url(), "http://gpu-box:8000");
    }

    #[test]
    fn test_vllm_is_openai_compatible() {
        assert!(AiProvider::VLLM.is_openai_compatible());
    }

    #[test]
    fn test_vllm_is_not_cloud() {
        assert!(!AiProvider::VLLM.is_cloud());
    }

    #[test]
    fn test_vllm_display_name_and_icon() {
        assert_eq!(AiProvider::VLLM.display_name(), "vLLM");
        assert!(!AiProvider::VLLM.icon().is_empty());
    }

    #[test]
    fn test_azure_openai_get_api_key_env_fallback() {
        let config = AiConfig {
            provider: AiProvider::AzureOpenAI {
                endpoint: "https://x.openai.azure.com".into(),
                deployment: "gpt-4o".into(),
            },
            api_key: "my-azure-key".to_string(),
            ..Default::default()
        };
        assert_eq!(config.get_api_key(), Some("my-azure-key".to_string()));
    }
    // ========================================================================
    // Plazos de streaming (N163)
    // ========================================================================

    #[test]
    fn test_stream_timeouts_default_is_a_cap_plus_a_stall_and_not_one_number() {
        let t = StreamTimeouts::default();
        // El de atasco tiene que ser MENOR que el total, o es inerte: un plazo
        // por lectura mas largo que el total no se dispara nunca.
        assert!(
            t.stall() < t.total(),
            "un atasco de {:?} sobre un total de {:?} no salta jamas",
            t.stall(),
            t.total()
        );
        // Y tiene que dar margen a una carga de modelo en frio, que en este
        // repositorio se midio en 166 s.
        assert!(
            t.stall() >= std::time::Duration::from_secs(166),
            "con {:?} de atasco, una recarga de Ollama de 166 s se lee como servidor muerto",
            t.stall()
        );
    }

    #[test]
    fn test_stream_timeouts_setters_reach_the_durations() {
        let t = StreamTimeouts::default()
            .with_total_secs(60)
            .with_stall_secs(5);
        assert_eq!(t.total(), std::time::Duration::from_secs(60));
        assert_eq!(t.stall(), std::time::Duration::from_secs(5));
    }

    /// Un fichero de configuracion escrito antes de V440 no lleva la clave, y
    /// tiene que seguir cargando con el defecto en vez de fallar.
    #[test]
    fn test_a_config_without_the_new_key_still_deserializes() {
        let json = serde_json::json!({
            "provider": "Ollama",
            "selected_model": "llama3.1:8b",
            "ollama_url": "http://127.0.0.1:11434",
            "lm_studio_url": "",
            "text_gen_webui_url": "",
            "kobold_url": "",
            "local_ai_url": "",
            "custom_url": "",
            "max_history_messages": 20,
            "temperature": 0.7
        });
        let config: AiConfig =
            serde_json::from_value(json).expect("un config viejo tiene que cargar");
        assert_eq!(config.stream_timeouts, StreamTimeouts::default());
    }
}
