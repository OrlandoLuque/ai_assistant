//! Speech-to-text (STT) and text-to-speech (TTS) capabilities.
//!
//! Provides a unified `SpeechProvider` trait with implementations for:
//! - OpenAI (Whisper for STT, TTS API for synthesis)
//! - Google Cloud (Speech-to-Text v1, Text-to-Speech v1)
//!
//! Feature-gated behind the `audio` feature flag (handled by lib.rs).

use crate::http_client::{HttpClient, HttpMethod, HttpRequest, UreqClient};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Read as IoRead;
use std::time::Duration;

#[cfg(feature = "whisper-local")]
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

// ============================================================================
// Audio Types
// ============================================================================

/// Audio encoding format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AudioFormat {
    Wav,
    Mp3,
    Ogg,
    Flac,
    Pcm,
    Opus,
    Aac,
}

impl AudioFormat {
    /// File extension for this format.
    pub fn extension(&self) -> &str {
        match self {
            AudioFormat::Wav => "wav",
            AudioFormat::Mp3 => "mp3",
            AudioFormat::Ogg => "ogg",
            AudioFormat::Flac => "flac",
            AudioFormat::Pcm => "pcm",
            AudioFormat::Opus => "opus",
            AudioFormat::Aac => "aac",
        }
    }

    /// MIME type for this format.
    pub fn mime_type(&self) -> &str {
        match self {
            AudioFormat::Wav => "audio/wav",
            AudioFormat::Mp3 => "audio/mpeg",
            AudioFormat::Ogg => "audio/ogg",
            AudioFormat::Flac => "audio/flac",
            AudioFormat::Pcm => "audio/pcm",
            AudioFormat::Opus => "audio/opus",
            AudioFormat::Aac => "audio/aac",
        }
    }

    /// Parse an audio format from a file extension string.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_lowercase().as_str() {
            "wav" => Some(AudioFormat::Wav),
            "mp3" => Some(AudioFormat::Mp3),
            "ogg" => Some(AudioFormat::Ogg),
            "flac" => Some(AudioFormat::Flac),
            "pcm" => Some(AudioFormat::Pcm),
            "opus" => Some(AudioFormat::Opus),
            "aac" | "m4a" => Some(AudioFormat::Aac),
            _ => None,
        }
    }
}

/// Configuration for a speech provider.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SpeechConfig {
    /// API key for authentication.
    pub api_key: Option<String>,
    /// Base URL override for the API endpoint.
    pub base_url: Option<String>,
    /// Model name (e.g., "whisper-1", "tts-1").
    pub model: Option<String>,
    /// Language hint (ISO 639-1 code).
    pub language: Option<String>,
    /// HTTP request timeout.
    pub timeout: Duration,
}

impl Default for SpeechConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            base_url: None,
            model: None,
            language: None,
            timeout: Duration::from_secs(60),
        }
    }
}

/// Result of speech-to-text transcription.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionResult {
    /// Transcribed text.
    pub text: String,
    /// Detected language (ISO 639-1).
    pub language: Option<String>,
    /// Audio duration in seconds.
    pub duration_secs: f64,
    /// Timed segments (if available).
    pub segments: Vec<TranscriptionSegment>,
    /// Overall confidence score (0.0 - 1.0).
    pub confidence: Option<f64>,
}

/// A timed segment within a transcription.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionSegment {
    /// Start time in seconds.
    pub start_secs: f64,
    /// End time in seconds.
    pub end_secs: f64,
    /// Segment text.
    pub text: String,
}

/// Options for text-to-speech synthesis.
#[derive(Debug, Clone)]
pub struct SynthesisOptions {
    /// Voice name or ID.
    pub voice: Option<String>,
    /// Output audio format.
    pub format: AudioFormat,
    /// Speed multiplier (0.5 - 2.0, default 1.0).
    pub speed: f64,
    /// Sample rate in Hz (default is provider-specific).
    pub sample_rate: Option<u32>,
}

with_setters!(SynthesisOptions {
    with_voice -> voice: Option<String>,
    with_format -> format: AudioFormat,
    with_speed -> speed: f64,
    with_sample_rate -> sample_rate: Option<u32>,
});

impl Default for SynthesisOptions {
    fn default() -> Self {
        Self {
            voice: None,
            format: AudioFormat::Mp3,
            speed: 1.0,
            sample_rate: None,
        }
    }
}

/// Result of text-to-speech synthesis.
#[derive(Debug, Clone)]
pub struct SynthesisResult {
    /// Raw audio data bytes.
    pub audio: Vec<u8>,
    /// Audio format of the returned data.
    pub format: AudioFormat,
    /// Estimated duration in seconds; 0.0 when it is not known.
    pub duration_secs: f64,
    /// Sample rate in Hz.
    pub sample_rate: u32,
}

// ============================================================================
// SpeechProvider Trait
// ============================================================================

/// Unified trait for speech-to-text and text-to-speech providers.
///
/// # Stability
///
/// New methods may be added to this trait in minor versions with default
/// implementations. Required methods will only change in major versions.
pub trait SpeechProvider: Send + Sync {
    /// Provider name (e.g., "openai", "google").
    fn name(&self) -> &str;

    /// Whether this provider supports speech-to-text.
    fn supports_stt(&self) -> bool;

    /// Whether this provider supports text-to-speech.
    fn supports_tts(&self) -> bool;

    /// Available TTS voices for this provider.
    fn tts_voices(&self) -> Vec<String>;

    /// Transcribe audio to text (STT).
    ///
    /// # Arguments
    /// * `audio` - Raw audio bytes
    /// * `format` - Audio encoding format
    /// * `language` - Optional language hint (ISO 639-1)
    fn transcribe(
        &self,
        audio: &[u8],
        format: AudioFormat,
        language: Option<&str>,
    ) -> Result<TranscriptionResult>;

    /// Synthesize text to audio (TTS).
    ///
    /// # Arguments
    /// * `text` - Text to synthesize
    /// * `options` - Synthesis configuration (voice, format, speed)
    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult>;

    /// Like [`synthesize`](Self::synthesize), saying how: «Speak calmly». A provider
    /// that takes no instructions, which is what this does by itself, says the text as
    /// always.
    fn synthesize_with_instruction(
        &self,
        text: &str,
        _instruction: &str,
        options: &SynthesisOptions,
    ) -> Result<SynthesisResult> {
        self.synthesize(text, options)
    }
}

// ============================================================================
// OpenAI Speech Provider (Whisper STT + TTS)
// ============================================================================

/// OpenAI speech provider using Whisper for STT and TTS API for synthesis.
///
/// - STT: `POST https://api.openai.com/v1/audio/transcriptions`
/// - TTS: `POST https://api.openai.com/v1/audio/speech`
#[derive(Debug)]
pub struct OpenAISpeechProvider {
    /// Its `model` is the one that speaks.
    config: SpeechConfig,
    stt_model: String,
}

impl OpenAISpeechProvider {
    /// Create with an explicit API key.
    pub fn new(api_key: &str) -> Self {
        Self {
            config: SpeechConfig {
                api_key: Some(api_key.to_string()),
                base_url: Some("https://api.openai.com".into()),
                ..Default::default()
            },
            stt_model: "whisper-1".into(),
        }
    }

    /// Create from the `OPENAI_API_KEY` environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY").context("OPENAI_API_KEY not set")?;
        Ok(Self::new(&key))
    }

    /// Set the model that transcribes (default: "whisper-1").
    pub fn with_stt_model(mut self, model: &str) -> Self {
        self.stt_model = model.into();
        self
    }

    /// Set the TTS model (default: "tts-1", also available: "tts-1-hd").
    pub fn with_tts_model(mut self, model: &str) -> Self {
        self.config.model = Some(model.into());
        self
    }

    /// Override the base URL (e.g., for local whisper.cpp server or LM Studio).
    pub fn with_base_url(mut self, url: &str) -> Self {
        self.config.base_url = Some(url.to_string());
        self
    }

    fn api_key(&self) -> Result<&str> {
        self.config
            .api_key
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("OpenAI API key not configured"))
    }

    fn base_url(&self) -> &str {
        self.config
            .base_url
            .as_deref()
            .unwrap_or("https://api.openai.com")
    }
}

impl SpeechProvider for OpenAISpeechProvider {
    fn name(&self) -> &str {
        "openai"
    }

    fn supports_stt(&self) -> bool {
        true
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn tts_voices(&self) -> Vec<String> {
        vec![
            "alloy".into(),
            "echo".into(),
            "fable".into(),
            "onyx".into(),
            "nova".into(),
            "shimmer".into(),
        ]
    }

    fn transcribe(
        &self,
        audio: &[u8],
        format: AudioFormat,
        language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        let api_key = self.api_key()?;
        let url = format!("{}/v1/audio/transcriptions", self.base_url());

        // Build multipart form manually (ureq v2 does not have native multipart)
        let boundary = format!(
            "----FormBoundary{}",
            uuid::Uuid::new_v4().to_string().replace('-', "")
        );
        let filename = format!("audio.{}", format.extension());

        let mut body = Vec::new();

        // File part
        body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
        body.extend_from_slice(
            format!(
                "Content-Disposition: form-data; name=\"file\"; filename=\"{}\"\r\n",
                filename
            )
            .as_bytes(),
        );
        body.extend_from_slice(format!("Content-Type: {}\r\n\r\n", format.mime_type()).as_bytes());
        body.extend_from_slice(audio);
        body.extend_from_slice(b"\r\n");

        // Model part
        body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
        body.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\r\n\r\n");
        body.extend_from_slice(self.stt_model.as_bytes());
        body.extend_from_slice(b"\r\n");

        // Response format part (verbose_json gives us segments)
        body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
        body.extend_from_slice(b"Content-Disposition: form-data; name=\"response_format\"\r\n\r\n");
        body.extend_from_slice(b"verbose_json\r\n");

        // Language part (optional)
        if let Some(lang) = language {
            body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
            body.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\r\n\r\n");
            body.extend_from_slice(lang.as_bytes());
            body.extend_from_slice(b"\r\n");
        }

        // End boundary
        body.extend_from_slice(format!("--{}--\r\n", boundary).as_bytes());

        // Detras del puerto (N77). El multipart no necesita nada especial: son
        // bytes mas una cabecera `Content-Type` con su boundary, que es lo que
        // ya se construia a mano aqui arriba.
        let request = HttpRequest::new(HttpMethod::Post, &url)
            .header("Authorization", format!("Bearer {}", api_key))
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={}", boundary),
            )
            .body(body)
            .timeout(self.config.timeout);
        let response = UreqClient
            .send(&request)
            .context("OpenAI transcription request failed")?;
        // `Ok` ya no significa 2xx, asi que la decision se toma aqui --- y se
        // GANA algo al tomarla: `ureq::Error::StatusCode` no llevaba respuesta,
        // asi que hasta ahora un 401 o un 429 de OpenAI llegaban sin el mensaje
        // del proveedor. Ahora el cuerpo va en el error.
        response
            .error_for_status()
            .context("OpenAI transcription request failed")?;

        let json: serde_json::Value = response
            .json()
            .context("Failed to parse OpenAI transcription response")?;

        let text = json["text"].as_str().unwrap_or("").to_string();
        let language_detected = json["language"].as_str().map(|s| s.to_string());
        let duration = json["duration"].as_f64().unwrap_or(0.0);

        let segments = json["segments"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|s| TranscriptionSegment {
                        start_secs: s["start"].as_f64().unwrap_or(0.0),
                        end_secs: s["end"].as_f64().unwrap_or(0.0),
                        text: s["text"].as_str().unwrap_or("").to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(TranscriptionResult {
            text,
            language: language_detected,
            duration_secs: duration,
            segments,
            confidence: None, // OpenAI does not return overall confidence
        })
    }

    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult> {
        let api_key = self.api_key()?;
        let url = format!("{}/v1/audio/speech", self.base_url());

        let voice = options.voice.as_deref().unwrap_or("alloy");
        let model = self.config.model.as_deref().unwrap_or("tts-1");

        let (response_format, _) = openai_format(options.format.clone());

        let body = serde_json::json!({
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": response_format,
            "speed": options.speed,
        });

        // `send_streaming` y NO `send`: esto devuelve AUDIO, y el tope por
        // defecto del puerto son 10 MiB. Un texto largo pasa de ahi sin
        // dificultad, y `send` habria fallado donde antes funcionaba. Es la
        // cuarta vez en la migracion que ese tope habria sido una regresion.
        let request = HttpRequest::post_json(&url, &body)?
            .header("Authorization", format!("Bearer {}", api_key))
            .timeout(self.config.timeout);
        let mut response = UreqClient
            .send_streaming(&request)
            .context("OpenAI TTS request failed")?;
        // Antes de leer un byte: el JSON de error de OpenAI no es audio, y sin
        // esto se escribiria en el `Vec` como si lo fuera.
        response
            .error_for_status()
            .context("OpenAI TTS request failed")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read TTS audio response")?;

        // Estimate duration: ~150 words per minute, ~5 chars per word
        let estimated_duration = (text.len() as f64) / (5.0 * 150.0 / 60.0);

        Ok(SynthesisResult {
            audio,
            format: options.format.clone(),
            duration_secs: estimated_duration,
            sample_rate: options.sample_rate.unwrap_or(24000),
        })
    }
}

// ============================================================================
// Google Cloud Speech Provider
// ============================================================================

/// Google Cloud speech provider.
///
/// - STT: `POST https://speech.googleapis.com/v1/speech:recognize`
/// - TTS: `POST https://texttospeech.googleapis.com/v1/text:synthesize`
#[derive(Debug)]
pub struct GoogleSpeechProvider {
    config: SpeechConfig,
}

impl GoogleSpeechProvider {
    /// Create with an explicit API key.
    pub fn new(api_key: &str) -> Self {
        Self {
            config: SpeechConfig {
                api_key: Some(api_key.to_string()),
                ..Default::default()
            },
        }
    }

    /// Create from the `GOOGLE_API_KEY` environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("GOOGLE_API_KEY").context("GOOGLE_API_KEY not set")?;
        Ok(Self::new(&key))
    }

    fn api_key(&self) -> Result<&str> {
        self.config
            .api_key
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("Google API key not configured"))
    }

    /// Parse Google's duration format (e.g., "1.500s" -> 1.5).
    fn parse_google_duration(s: &str) -> f64 {
        s.trim_end_matches('s').parse().unwrap_or(0.0)
    }
}

impl SpeechProvider for GoogleSpeechProvider {
    fn name(&self) -> &str {
        "google"
    }

    fn supports_stt(&self) -> bool {
        true
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn tts_voices(&self) -> Vec<String> {
        vec![
            "en-US-Standard-A".into(),
            "en-US-Standard-B".into(),
            "en-US-Standard-C".into(),
            "en-US-Standard-D".into(),
            "en-US-Wavenet-A".into(),
            "en-US-Wavenet-B".into(),
            "en-US-Neural2-A".into(),
            "en-US-Neural2-C".into(),
            "es-ES-Standard-A".into(),
            "es-ES-Standard-B".into(),
        ]
    }

    fn transcribe(
        &self,
        audio: &[u8],
        format: AudioFormat,
        language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        let api_key = self.api_key()?;
        let url = "https://speech.googleapis.com/v1/speech:recognize";

        // Google expects base64-encoded audio content
        let audio_b64 = base64_encode(audio);

        // Map AudioFormat to Google Cloud encoding string
        let encoding = match format {
            AudioFormat::Wav => "LINEAR16",
            AudioFormat::Mp3 => "MP3",
            AudioFormat::Flac => "FLAC",
            AudioFormat::Ogg => "OGG_OPUS",
            AudioFormat::Opus => "OGG_OPUS",
            AudioFormat::Pcm => "LINEAR16",
            AudioFormat::Aac => "MP3", // Google doesn't support AAC; closest
        };

        let lang = language.unwrap_or("en-US");

        let body = serde_json::json!({
            "config": {
                "encoding": encoding,
                "languageCode": lang,
                "enableWordTimeOffsets": true,
                "enableAutomaticPunctuation": true,
            },
            "audio": {
                "content": audio_b64,
            }
        });

        let request = HttpRequest::post_json(url, &body)?
            .header("x-goog-api-key", api_key)
            .timeout(self.config.timeout);
        let response = UreqClient
            .send(&request)
            .context("Google STT request failed")?;
        response
            .error_for_status()
            .context("Google STT request failed")?;

        let json: serde_json::Value = response
            .json()
            .context("Failed to parse Google STT response")?;

        // Parse Google's results array
        let results = json["results"].as_array();
        let mut text = String::new();
        let mut segments = Vec::new();
        let mut confidence = None;

        if let Some(results) = results {
            for result in results {
                if let Some(alternatives) = result["alternatives"].as_array() {
                    if let Some(best) = alternatives.first() {
                        let alt_text = best["transcript"].as_str().unwrap_or("");
                        text.push_str(alt_text);
                        text.push(' ');
                        if confidence.is_none() {
                            confidence = best["confidence"].as_f64();
                        }

                        // Parse word-level timestamps into segments
                        if let Some(words) = best["words"].as_array() {
                            for word in words {
                                let start = Self::parse_google_duration(
                                    word["startTime"].as_str().unwrap_or("0s"),
                                );
                                let end = Self::parse_google_duration(
                                    word["endTime"].as_str().unwrap_or("0s"),
                                );
                                segments.push(TranscriptionSegment {
                                    start_secs: start,
                                    end_secs: end,
                                    text: word["word"].as_str().unwrap_or("").to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(TranscriptionResult {
            text: text.trim().to_string(),
            language: Some(lang.to_string()),
            duration_secs: segments.last().map(|s| s.end_secs).unwrap_or(0.0),
            segments,
            confidence,
        })
    }

    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult> {
        let api_key = self.api_key()?;
        let url = "https://texttospeech.googleapis.com/v1/text:synthesize";

        let voice_name = options.voice.as_deref().unwrap_or("en-US-Standard-A");

        // Extract language code from voice name (e.g., "en-US" from "en-US-Standard-A")
        let lang_code = if voice_name.len() >= 5 {
            crate::text_util::truncate_str(voice_name, 5)
        } else {
            "en-US"
        };

        // Map AudioFormat to Google Cloud audio encoding
        let audio_encoding = match options.format {
            AudioFormat::Mp3 => "MP3",
            AudioFormat::Wav => "LINEAR16",
            AudioFormat::Ogg => "OGG_OPUS",
            AudioFormat::Opus => "OGG_OPUS",
            AudioFormat::Flac => "LINEAR16",
            AudioFormat::Pcm => "LINEAR16",
            AudioFormat::Aac => "MP3",
        };

        let body = serde_json::json!({
            "input": { "text": text },
            "voice": {
                "languageCode": lang_code,
                "name": voice_name,
            },
            "audioConfig": {
                "audioEncoding": audio_encoding,
                "speakingRate": options.speed,
                "sampleRateHertz": options.sample_rate.unwrap_or(24000),
            }
        });

        // Aqui el audio viene en base64 DENTRO del JSON, asi que hay que
        // bufferizarlo para parsearlo --- `send_streaming` no sirve. Lo que si
        // hace falta es subir el tope: base64 infla un tercio, de modo que 10
        // MiB de cuerpo son ~7,5 MiB de audio, y una sintesis larga los pasa.
        let request = HttpRequest::post_json(url, &body)?
            .header("x-goog-api-key", api_key)
            .timeout(self.config.timeout)
            .max_body_bytes(64 * 1024 * 1024);
        let response = UreqClient
            .send(&request)
            .context("Google TTS request failed")?;
        response
            .error_for_status()
            .context("Google TTS request failed")?;

        let json: serde_json::Value = response
            .json()
            .context("Failed to parse Google TTS response")?;

        let audio_b64 = json["audioContent"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("No audioContent in response"))?;
        let audio = base64_decode(audio_b64)?;

        // Estimate duration: ~150 words per minute, ~5 chars per word
        let estimated_duration = (text.len() as f64) / (5.0 * 150.0 / 60.0);

        Ok(SynthesisResult {
            audio,
            format: options.format.clone(),
            duration_secs: estimated_duration,
            sample_rate: options.sample_rate.unwrap_or(24000),
        })
    }
}

// ============================================================================
// Piper TTS Provider (local HTTP server)
// ============================================================================

/// TTS-only provider connecting to a local Piper HTTP server.
///
/// Piper is a fast, local neural text-to-speech system.
/// Expected endpoint: `POST /` with `Content-Type: text/plain`, returns WAV audio.
pub struct PiperTtsProvider {
    base_url: String,
    timeout: Duration,
}

impl PiperTtsProvider {
    /// Create with an explicit base URL.
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(30),
        }
    }

    /// Create with the default local URL (`http://localhost:5000`).
    pub fn default_local() -> Self {
        Self::new("http://localhost:5000")
    }

    /// Set the HTTP request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Esta el servidor de Piper ahi.
    ///
    /// Con el puerto, el brazo que habia aqui para `Err(StatusCode(400))`
    /// --- «el servidor esta, solo rechaza un GET vacio» --- **desaparece**, y no
    /// porque se tire: es que el 400 ya no es un error. Un no-2xx vuelve como
    /// `Ok` con su estado, asi que «el servidor contesto algo» y «no hay nadie»
    /// dejan de ser la misma variante y la pregunta se escribe tal como es.
    ///
    /// Exactamente lo contrario de lo que `ureq` obligaba a hacer: enumerar a
    /// mano los codigos que significan «esta vivo», y olvidarse de los demas.
    pub fn is_available(&self) -> bool {
        UreqClient
            .send(&HttpRequest::get(&self.base_url).timeout(Duration::from_secs(2)))
            .is_ok()
    }
}

impl SpeechProvider for PiperTtsProvider {
    fn name(&self) -> &str {
        "piper"
    }

    fn supports_stt(&self) -> bool {
        false
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn tts_voices(&self) -> Vec<String> {
        vec!["default".into()]
    }

    fn transcribe(
        &self,
        _audio: &[u8],
        _format: AudioFormat,
        _language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        anyhow::bail!("Piper does not support speech-to-text")
    }

    fn synthesize(&self, text: &str, _options: &SynthesisOptions) -> Result<SynthesisResult> {
        if text.is_empty() {
            anyhow::bail!("Cannot synthesize empty text");
        }

        let request = HttpRequest::new(HttpMethod::Post, &self.base_url)
            .header("Content-Type", "text/plain")
            .body(text.as_bytes().to_vec())
            .timeout(self.timeout);
        let mut response = UreqClient
            .send_streaming(&request)
            .context("Piper TTS request failed")?;
        // Un 500 de Piper no es un WAV. Antes `.send(..)?` lo convertia en `Err`
        // y aqui no habia nada que decidir; ahora si, y la decision es la misma.
        response
            .error_for_status()
            .context("Piper TTS request failed")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read Piper TTS audio response")?;

        // Each voice has its own rate, and the WAV says it
        let (sample_rate, duration_secs) =
            wav_facts(&audio).context("Piper did not answer with a WAV")?;

        Ok(SynthesisResult {
            audio,
            format: AudioFormat::Wav,
            duration_secs,
            sample_rate,
        })
    }
}

// ============================================================================
// Coqui TTS Provider (local HTTP server)
// ============================================================================

/// TTS-only provider connecting to a local Coqui TTS server.
///
/// Coqui TTS is a deep-learning toolkit for text-to-speech.
/// Expected endpoint: `GET /api/tts?text=...` returns WAV audio.
pub struct CoquiTtsProvider {
    base_url: String,
    timeout: Duration,
    speaker_id: Option<String>,
    language_id: Option<String>,
}

impl CoquiTtsProvider {
    /// Create with an explicit base URL.
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(30),
            speaker_id: None,
            language_id: None,
        }
    }

    /// Create with the default local URL (`http://localhost:5002`).
    pub fn default_local() -> Self {
        Self::new("http://localhost:5002")
    }

    /// Set the speaker ID for multi-speaker models.
    pub fn with_speaker_id(mut self, speaker_id: &str) -> Self {
        self.speaker_id = Some(speaker_id.to_string());
        self
    }

    /// Set the language ID for multi-language models.
    pub fn with_language_id(mut self, language_id: &str) -> Self {
        self.language_id = Some(language_id.to_string());
        self
    }

    /// Set the HTTP request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Esta el servidor de Coqui ahi.
    ///
    /// Esto **cambia de comportamiento, y a mejor**. `.call().is_ok()` en
    /// `ureq` 3 es falso ante cualquier no-2xx, y la API de Coqui vive en
    /// `/api/tts`: un `GET` a la URL base contesta 404 en un servidor que
    /// funciona perfectamente. O sea que `is_available()` decia **false con el
    /// servidor en marcha**.
    ///
    /// Era el mismo caso que Piper ya tenia resuelto a mano con su brazo para
    /// el 400, y aqui nadie se habia dado cuenta --- que es lo que pasa cuando
    /// la misma pregunta se escribe dos veces de dos formas. Con el puerto se
    /// escribe una sola: contestar algo, lo que sea, es estar vivo.
    pub fn is_available(&self) -> bool {
        UreqClient
            .send(&HttpRequest::get(&self.base_url).timeout(Duration::from_secs(2)))
            .is_ok()
    }
}

impl SpeechProvider for CoquiTtsProvider {
    fn name(&self) -> &str {
        "coqui"
    }

    fn supports_stt(&self) -> bool {
        false
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn tts_voices(&self) -> Vec<String> {
        vec!["default".into()]
    }

    fn transcribe(
        &self,
        _audio: &[u8],
        _format: AudioFormat,
        _language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        anyhow::bail!("Coqui TTS does not support speech-to-text")
    }

    /// `voice` is the speaker, instead of the provider's own. It answers a WAV
    /// whatever `format` says, and the result says so. A speed or a sample rate is an
    /// error: the server does not take them.
    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult> {
        if text.is_empty() {
            anyhow::bail!("Cannot synthesize empty text");
        }
        // Its API has no place for these two
        if (options.speed - 1.0).abs() > f64::EPSILON || options.sample_rate.is_some() {
            anyhow::bail!("Coqui TTS has no speed nor sample rate to choose");
        }

        let encoded_text = urlencoding::encode(text);
        let mut url = format!("{}/api/tts?text={}", self.base_url, encoded_text);

        if let Some(speaker) = options.voice.as_ref().or(self.speaker_id.as_ref()) {
            url.push_str(&format!("&speaker_id={}", urlencoding::encode(speaker)));
        }
        if let Some(ref language) = self.language_id {
            url.push_str(&format!("&language_id={}", urlencoding::encode(language)));
        }

        let mut response = UreqClient
            .send_streaming(&HttpRequest::get(&url).timeout(self.timeout))
            .context("Coqui TTS request failed")?;
        // Igual que en Piper: un error del servidor no es un WAV.
        response
            .error_for_status()
            .context("Coqui TTS request failed")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read Coqui TTS audio response")?;

        // Each voice has its own rate, and the WAV says it
        let (sample_rate, duration_secs) =
            wav_facts(&audio).context("Coqui did not answer with a WAV")?;

        Ok(SynthesisResult {
            audio,
            format: AudioFormat::Wav,
            duration_secs,
            sample_rate,
        })
    }
}

// ============================================================================
// Local Speech Provider (composite STT + TTS)
// ============================================================================

/// Composite provider that delegates STT and TTS to separate local providers.
///
/// Useful for combining e.g. Whisper (STT) with Piper (TTS) into a single
/// `SpeechProvider` interface.
pub struct LocalSpeechProvider {
    stt: Option<Box<dyn SpeechProvider>>,
    tts: Option<Box<dyn SpeechProvider>>,
}

impl LocalSpeechProvider {
    /// Create with both STT and TTS providers.
    pub fn new(stt: Box<dyn SpeechProvider>, tts: Box<dyn SpeechProvider>) -> Self {
        Self {
            stt: Some(stt),
            tts: Some(tts),
        }
    }

    /// Create with only an STT provider (no TTS).
    pub fn stt_only(stt: Box<dyn SpeechProvider>) -> Self {
        Self {
            stt: Some(stt),
            tts: None,
        }
    }

    /// Create with only a TTS provider (no STT).
    pub fn tts_only(tts: Box<dyn SpeechProvider>) -> Self {
        Self {
            stt: None,
            tts: Some(tts),
        }
    }
}

impl SpeechProvider for LocalSpeechProvider {
    fn name(&self) -> &str {
        "local"
    }

    fn supports_stt(&self) -> bool {
        self.stt.as_ref().map_or(false, |p| p.supports_stt())
    }

    fn supports_tts(&self) -> bool {
        self.tts.as_ref().map_or(false, |p| p.supports_tts())
    }

    fn tts_voices(&self) -> Vec<String> {
        self.tts.as_ref().map_or_else(Vec::new, |p| p.tts_voices())
    }

    fn transcribe(
        &self,
        audio: &[u8],
        format: AudioFormat,
        language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        match &self.stt {
            Some(provider) => provider.transcribe(audio, format, language),
            None => anyhow::bail!("No STT provider configured in LocalSpeechProvider"),
        }
    }

    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult> {
        match &self.tts {
            Some(provider) => provider.synthesize(text, options),
            None => anyhow::bail!("No TTS provider configured in LocalSpeechProvider"),
        }
    }
}

// ============================================================================
// Whisper Local Provider (native whisper-rs, feature-gated)
// ============================================================================

#[cfg(feature = "whisper-local")]
/// STT-only provider using whisper-rs for local Whisper model inference.
///
/// Requires a GGML model file (`.bin`). Download from:
/// <https://huggingface.co/ggerganov/whisper.cpp/tree/main>
pub struct WhisperLocalProvider {
    model_path: String,
    language: Option<String>,
    n_threads: i32,
}

#[cfg(feature = "whisper-local")]
impl WhisperLocalProvider {
    /// Create with a path to the GGML model file.
    pub fn new(model_path: &str) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4)
            .min(8);
        Self {
            model_path: model_path.to_string(),
            language: None,
            n_threads,
        }
    }

    /// Set the language hint (ISO 639-1 code, e.g. "en", "es").
    pub fn with_language(mut self, lang: &str) -> Self {
        self.language = Some(lang.to_string());
        self
    }

    /// Set the number of threads for inference.
    pub fn with_threads(mut self, n: i32) -> Self {
        self.n_threads = n;
        self
    }

    /// The samples that Whisper takes: one channel at 16 kHz, from -1 to 1. A WAV
    /// is converted from what it says that it is; PCM has to come like that.
    fn audio_to_f32_pcm(audio: &[u8], format: AudioFormat) -> Result<Vec<f32>> {
        match format {
            AudioFormat::Wav => {
                let (rate, samples) = samples_of_wav(audio)?;
                Ok(at_16_khz(&samples, rate))
            }
            // Raw 16-bit little-endian PCM has nothing that says its rate
            AudioFormat::Pcm => Ok(samples_of_pcm16(audio, 1)),
            _ => anyhow::bail!(
                "WhisperLocalProvider only supports WAV and PCM formats, got {:?}",
                format
            ),
        }
    }
}

#[cfg(feature = "whisper-local")]
impl SpeechProvider for WhisperLocalProvider {
    fn name(&self) -> &str {
        "whisper-local"
    }

    fn supports_stt(&self) -> bool {
        true
    }

    fn supports_tts(&self) -> bool {
        false
    }

    fn tts_voices(&self) -> Vec<String> {
        vec![]
    }

    fn transcribe(
        &self,
        audio: &[u8],
        format: AudioFormat,
        language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        let samples = Self::audio_to_f32_pcm(audio, format)?;

        let ctx =
            WhisperContext::new_with_params(&self.model_path, WhisperContextParameters::default())
                .map_err(|e| anyhow::anyhow!("Failed to load Whisper model: {}", e))?;

        let mut state = ctx
            .create_state()
            .map_err(|e| anyhow::anyhow!("Failed to create Whisper state: {}", e))?;

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_n_threads(self.n_threads);

        let lang = language.or(self.language.as_deref());
        if let Some(lang) = lang {
            params.set_language(Some(lang));
        }

        state
            .full(params, &samples)
            .map_err(|e| anyhow::anyhow!("Whisper inference failed: {}", e))?;

        let num_segments = state
            .full_n_segments()
            .map_err(|e| anyhow::anyhow!("Failed to get segment count: {}", e))?;

        let mut text = String::new();
        let mut segments = Vec::new();

        for i in 0..num_segments {
            let seg_text = state
                .full_get_segment_text(i)
                .map_err(|e| anyhow::anyhow!("Failed to get segment {} text: {}", i, e))?;
            let t0 = state
                .full_get_segment_t0(i)
                .map_err(|e| anyhow::anyhow!("Failed to get segment {} start time: {}", i, e))?;
            let t1 = state
                .full_get_segment_t1(i)
                .map_err(|e| anyhow::anyhow!("Failed to get segment {} end time: {}", i, e))?;

            text.push_str(&seg_text);

            segments.push(TranscriptionSegment {
                start_secs: t0 as f64 / 100.0,
                end_secs: t1 as f64 / 100.0,
                text: seg_text,
            });
        }

        let duration_secs = segments.last().map(|s| s.end_secs).unwrap_or(0.0);

        Ok(TranscriptionResult {
            text: text.trim().to_string(),
            language: lang.map(|s| s.to_string()),
            duration_secs,
            segments,
            confidence: None,
        })
    }

    fn synthesize(&self, _text: &str, _options: &SynthesisOptions) -> Result<SynthesisResult> {
        anyhow::bail!("WhisperLocalProvider does not support text-to-speech")
    }
}

// ============================================================================
// Factory
// ============================================================================

/// Create a speech provider by name, resolving API keys from environment.
///
/// Supported providers: `"openai"`, `"openai+local"`, `"google"`, `"piper"`, `"coqui"`,
/// `"openai-expressive"` and `"elevenlabs"` (only speak),
/// `"whisper"` / `"whisper-local"` (requires `whisper-local` feature),
/// `"local"` (auto-detect best available local providers).
pub fn create_speech_provider(name: &str) -> Result<Box<dyn SpeechProvider>> {
    match name.to_lowercase().as_str() {
        "openai" => Ok(Box::new(OpenAISpeechProvider::from_env()?)),
        // A server of the API of OpenAI on this machine, such as Whisper's. It is
        // what the butler suggests when it finds one, and it looks for it there.
        "openai+local" => {
            let url = std::env::var("WHISPER_SERVER_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8080".to_string());
            Ok(Box::new(
                OpenAISpeechProvider::new("local").with_base_url(&url),
            ))
        }
        "google" => Ok(Box::new(GoogleSpeechProvider::from_env()?)),
        "openai-expressive" => Ok(Box::new(ExpressiveOpenAiTtsProvider::from_env()?)),
        "elevenlabs" => Ok(Box::new(ElevenLabsProvider::from_env()?)),
        "piper" => Ok(Box::new(PiperTtsProvider::default_local())),
        "coqui" => Ok(Box::new(CoquiTtsProvider::default_local())),
        #[cfg(feature = "whisper-local")]
        "whisper" | "whisper-local" => {
            let model_path = std::env::var("WHISPER_MODEL_PATH")
                .context("WHISPER_MODEL_PATH not set (path to .bin model file)")?;
            Ok(Box::new(WhisperLocalProvider::new(&model_path)))
        }
        #[cfg(not(feature = "whisper-local"))]
        "whisper" | "whisper-local" => {
            anyhow::bail!(
                "Whisper local provider requires the 'whisper-local' feature flag. \
                 Rebuild with: cargo build --features whisper-local"
            )
        }
        "local" => {
            let tts: Box<dyn SpeechProvider> = if PiperTtsProvider::default_local().is_available() {
                Box::new(PiperTtsProvider::default_local())
            } else if CoquiTtsProvider::default_local().is_available() {
                Box::new(CoquiTtsProvider::default_local())
            } else {
                anyhow::bail!(
                    "No local TTS server found. Start Piper (port 5000) or Coqui (port 5002)."
                )
            };
            #[cfg(feature = "whisper-local")]
            {
                if let Ok(model_path) = std::env::var("WHISPER_MODEL_PATH") {
                    let stt = Box::new(WhisperLocalProvider::new(&model_path));
                    return Ok(Box::new(LocalSpeechProvider::new(stt, tts)));
                }
            }
            Ok(Box::new(LocalSpeechProvider::tts_only(tts)))
        }
        _ => anyhow::bail!(
            "Unknown speech provider: {}. Available: openai, openai+local, openai-expressive, \
             google, elevenlabs, piper, coqui, whisper, local",
            name
        ),
    }
}

// ============================================================================
// Base64 helpers (inline, no external dependency)
// ============================================================================

const B64_CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(data: &[u8]) -> String {
    let mut result = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        result.push(B64_CHARS[((triple >> 18) & 0x3F) as usize] as char);
        result.push(B64_CHARS[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            result.push(B64_CHARS[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            result.push('=');
        }
        if chunk.len() > 2 {
            result.push(B64_CHARS[(triple & 0x3F) as usize] as char);
        } else {
            result.push('=');
        }
    }
    result
}

fn base64_decode(data: &str) -> Result<Vec<u8>> {
    let data = data.trim();
    if data.is_empty() {
        return Ok(Vec::new());
    }

    let mut result = Vec::with_capacity(data.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0;

    for c in data.bytes() {
        let val = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => {
                anyhow::bail!("Invalid base64 character: {}", c as char)
            }
        };
        buf = (buf << 6) | val as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            result.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(result)
}

// ============================================================================
// Expressive TTS: OpenAI gpt-4o-mini-tts (steerable voice via instructions)
// ============================================================================

/// How OpenAI calls a format, and the one that comes: it has no Ogg, and gives MP3.
fn openai_format(format: AudioFormat) -> (&'static str, AudioFormat) {
    let name = match format {
        AudioFormat::Mp3 | AudioFormat::Ogg => return ("mp3", AudioFormat::Mp3),
        AudioFormat::Opus => "opus",
        AudioFormat::Aac => "aac",
        AudioFormat::Flac => "flac",
        AudioFormat::Wav => "wav",
        AudioFormat::Pcm => "pcm",
    };
    (name, format)
}

/// OpenAI Expressive TTS provider using gpt-4o-mini-tts model.
///
/// Unlike the standard OpenAI TTS, this model accepts natural language
/// instructions for controlling tone, emotion, pacing, and accent.
/// Example: "Speak calmly and reassuringly, as if comforting someone."
pub struct ExpressiveOpenAiTtsProvider {
    api_key: String,
    default_voice: String,
    default_instruction: String,
}

impl ExpressiveOpenAiTtsProvider {
    /// Create with API key from environment or explicit.
    pub fn new(api_key: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            default_voice: "alloy".to_string(),
            default_instruction: "Speak naturally.".to_string(),
        }
    }

    /// Create from OPENAI_API_KEY environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("OPENAI_API_KEY").context("OPENAI_API_KEY not set")?;
        Ok(Self::new(&key))
    }

    /// Set the default voice (alloy, ash, coral, echo, fable, nova, onyx, sage, shimmer).
    pub fn with_voice(mut self, voice: &str) -> Self {
        self.default_voice = voice.to_string();
        self
    }

    /// Set the default instruction for tone/emotion control.
    pub fn with_instruction(mut self, instruction: &str) -> Self {
        self.default_instruction = instruction.to_string();
        self
    }

    /// Synthesize with a specific emotion instruction.
    pub fn synthesize_with_emotion(
        &self,
        text: &str,
        emotion_instruction: &str,
        options: &SynthesisOptions,
    ) -> Result<SynthesisResult> {
        let voice = options.voice.as_deref().unwrap_or(&self.default_voice);
        let (response_format, format) = openai_format(options.format.clone());

        let body = serde_json::json!({
            "model": "gpt-4o-mini-tts",
            "input": text,
            "voice": voice,
            "instructions": emotion_instruction,
            "response_format": response_format,
        });

        // Detras del puerto (N77), y con un plazo: esta llamada NO tenia
        // ninguno. `ureq` 3 sin `timeout_global` espera indefinidamente, asi
        // que una API colgada colgaba el hilo. Dos minutos para una sintesis
        // expresiva, que es lenta de por si.
        let request = HttpRequest::post_json("https://api.openai.com/v1/audio/speech", &body)?
            .header("Authorization", format!("Bearer {}", self.api_key))
            .timeout(Duration::from_secs(120));
        let mut response = UreqClient
            .send_streaming(&request)
            .context("Failed to call OpenAI Expressive TTS API")?;
        response
            .error_for_status()
            .context("Failed to call OpenAI Expressive TTS API")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read audio response")?;

        Ok(SynthesisResult {
            audio,
            format,
            duration_secs: 0.0, // OpenAI doesn't return duration
            sample_rate: 24000,
        })
    }
}

impl SpeechProvider for ExpressiveOpenAiTtsProvider {
    fn transcribe(
        &self,
        _audio: &[u8],
        _format: AudioFormat,
        _language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        anyhow::bail!("ExpressiveOpenAiTtsProvider is TTS-only; use OpenAISpeechProvider for STT")
    }

    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult> {
        self.synthesize_with_emotion(text, &self.default_instruction, options)
    }

    fn synthesize_with_instruction(
        &self,
        text: &str,
        instruction: &str,
        options: &SynthesisOptions,
    ) -> Result<SynthesisResult> {
        self.synthesize_with_emotion(text, instruction, options)
    }

    fn supports_stt(&self) -> bool {
        false
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn tts_voices(&self) -> Vec<String> {
        vec![
            "alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    fn name(&self) -> &str {
        "OpenAI Expressive TTS (gpt-4o-mini-tts)"
    }
}

// ============================================================================
// ElevenLabs v3 TTS (audio tags for emotion control)
// ============================================================================

/// ElevenLabs v3 TTS provider with audio tag support for emotional expression.
///
/// Supports emotion tags embedded in text: `[sigh]`, `[excited]`, `[whispers]`,
/// `[laughs]`, `[nervous]`, `[frustrated]`, etc.
pub struct ElevenLabsProvider {
    api_key: String,
    default_voice_id: String,
    model_id: String,
}

impl ElevenLabsProvider {
    /// Create with API key.
    pub fn new(api_key: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            default_voice_id: "21m00Tcm4TlvDq8ikWAM".to_string(), // Rachel
            model_id: "eleven_multilingual_v2".to_string(),
        }
    }

    /// Create from ELEVENLABS_API_KEY environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("ELEVENLABS_API_KEY").context("ELEVENLABS_API_KEY not set")?;
        Ok(Self::new(&key))
    }

    /// Set default voice ID.
    pub fn with_voice_id(mut self, voice_id: &str) -> Self {
        self.default_voice_id = voice_id.to_string();
        self
    }

    /// The name the API gives to what `options` asks for, and its sample rate. What it
    /// does not have is an error, not another thing.
    fn output(options: &SynthesisOptions) -> Result<(String, u32)> {
        if !(0.7..=1.2).contains(&options.speed) {
            anyhow::bail!("ElevenLabs speaks at 0.7 to 1.2, not at {}", options.speed);
        }
        let rate = options.sample_rate;
        let name = match (&options.format, rate.unwrap_or(44_100)) {
            (AudioFormat::Mp3, 44_100) => "mp3_44100_128".to_string(),
            (AudioFormat::Mp3, 22_050) => "mp3_22050_32".to_string(),
            (AudioFormat::Pcm, hz @ (16_000 | 22_050 | 24_000 | 44_100)) => format!("pcm_{hz}"),
            (format, hz) => anyhow::bail!("ElevenLabs does not give {format:?} at {hz} Hz"),
        };
        Ok((name, rate.unwrap_or(44_100)))
    }

    /// Set model ID (eleven_multilingual_v2, eleven_turbo_v2_5, etc.).
    pub fn with_model(mut self, model_id: &str) -> Self {
        self.model_id = model_id.to_string();
        self
    }
}

impl SpeechProvider for ElevenLabsProvider {
    fn transcribe(
        &self,
        _audio: &[u8],
        _format: AudioFormat,
        _language: Option<&str>,
    ) -> Result<TranscriptionResult> {
        anyhow::bail!("ElevenLabsProvider is TTS-only")
    }

    fn synthesize(&self, text: &str, options: &SynthesisOptions) -> Result<SynthesisResult> {
        let voice_id = options.voice.as_deref().unwrap_or(&self.default_voice_id);

        let (output, sample_rate) = Self::output(options)?;
        let url = format!(
            "https://api.elevenlabs.io/v1/text-to-speech/{}?output_format={output}",
            urlencoding::encode(voice_id)
        );

        let body = serde_json::json!({
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.5,
                "use_speaker_boost": true,
                "speed": options.speed,
            }
        });

        let request = HttpRequest::post_json(&url, &body)?
            .header("xi-api-key", &self.api_key)
            .timeout(Duration::from_secs(120));
        let mut response = UreqClient
            .send_streaming(&request)
            .context("Failed to call ElevenLabs TTS API")?;
        // Un 401 de ElevenLabs es JSON, no un MP3.
        response
            .error_for_status()
            .context("Failed to call ElevenLabs TTS API")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read ElevenLabs audio response")?;

        Ok(SynthesisResult {
            audio,
            format: options.format.clone(),
            duration_secs: 0.0,
            sample_rate,
        })
    }

    fn supports_stt(&self) -> bool {
        false
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn tts_voices(&self) -> Vec<String> {
        // ElevenLabs voices are dynamic (user-created), these are well-known defaults
        vec![
            "Rachel", "Domi", "Bella", "Antoni", "Elli", "Josh", "Arnold", "Adam", "Sam",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    fn name(&self) -> &str {
        "ElevenLabs v3"
    }
}

// ============================================================================
// Neural Voice Codec (trait for encoding/decoding audio as tokens)
// ============================================================================

/// Trait for neural voice codecs that encode audio into compact token
/// representations and decode them back.
///
/// This enables "Discord-like" voice transmission at 10x lower bandwidth
/// by transmitting tokens instead of raw audio.
pub trait VoiceCodec: Send + Sync {
    /// Encode audio into compact voice tokens.
    fn encode(&self, audio: &[u8], sample_rate: u32) -> Result<VoiceTokens>;

    /// Decode voice tokens back into audio.
    fn decode(&self, tokens: &VoiceTokens) -> Result<Vec<u8>>;

    /// Codec name for diagnostics.
    fn codec_name(&self) -> &str;

    /// Target bitrate in kbps.
    fn bitrate_kbps(&self) -> f32;
}

/// Compact voice token representation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceTokens {
    /// Encoded token data (codec-specific).
    pub data: Vec<u8>,
    /// Number of audio frames encoded.
    pub frame_count: usize,
    /// Original sample rate.
    pub sample_rate: u32,
    /// Duration in milliseconds.
    pub duration_ms: u64,
    /// Codec identifier.
    pub codec: String,
}

impl VoiceTokens {
    /// Compression ratio compared to raw PCM 16-bit audio.
    pub fn compression_ratio(&self, original_bytes: usize) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        original_bytes as f32 / self.data.len() as f32
    }
}

// ============================================================================
// Voice Cloning (trait + provider implementations)
// ============================================================================

/// Unique identifier for a cloned voice.
pub type ClonedVoiceId = String;

/// Metadata for a cloned voice profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClonedVoiceProfile {
    /// Unique voice identifier (provider-specific).
    pub voice_id: ClonedVoiceId,
    /// Provider that created this clone (e.g. "elevenlabs", "xtts").
    pub provider: String,
    /// Human-readable name for this voice.
    pub name: String,
    /// When the clone was created; 1970-01-01 when the provider does not say.
    pub created_at: chrono::DateTime<chrono::Utc>,
    /// Quality score from enrollment assessment (0.0 to 1.0); 0.0 when it was
    /// not assessed.
    pub quality_score: f32,
    /// Whether the user has given consent for this clone. The providers of this
    /// crate say `false`: they do not ask, so they do not know. Until V660 they
    /// all said `true`.
    pub consent_given: bool,
}

/// Trait for voice cloning providers.
///
/// Abstracts the differences between cloud cloning (ElevenLabs: upload samples
/// → get voice_id) and local cloning (XTTS: provide reference audio at
/// synthesis time).
pub trait VoiceCloneProvider: Send + Sync {
    /// Enroll a new voice from audio samples.
    ///
    /// Returns the cloned voice ID that can be used for synthesis.
    /// The audio should be clean speech, minimum 3 seconds. `sample_rate` is
    /// that of [`AudioFormat::Pcm`], 16-bit mono; the others say their own.
    fn enroll(
        &self,
        audio: &[u8],
        format: AudioFormat,
        name: &str,
        sample_rate: u32,
    ) -> Result<ClonedVoiceId>;

    /// Synthesize speech using a cloned voice.
    fn synthesize_cloned(
        &self,
        text: &str,
        voice_id: &ClonedVoiceId,
        options: &SynthesisOptions,
    ) -> Result<SynthesisResult>;

    /// List all cloned voices for this provider.
    fn list_cloned_voices(&self) -> Result<Vec<ClonedVoiceProfile>>;

    /// Delete a cloned voice.
    fn delete_cloned_voice(&self, voice_id: &ClonedVoiceId) -> Result<()>;

    /// Check if the provider is available and configured.
    fn is_available(&self) -> bool;

    /// Provider name for diagnostics.
    fn clone_provider_name(&self) -> &str;
}

/// A WAV file with 16-bit mono samples: raw ones say neither their rate nor
/// what they are.
fn wav_of_pcm16(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let size = pcm.len() as u32;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + size).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // One channel
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&size.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

/// The samples of 16-bit PCM, from -1 to 1, with its channels mixed into one.
#[cfg(any(test, feature = "whisper-local"))]
fn samples_of_pcm16(pcm: &[u8], channels: usize) -> Vec<f32> {
    let channels = channels.max(1);
    let of = |pair: &[u8; 2]| f32::from(i16::from_le_bytes(*pair)) / 32768.0;
    pcm.chunks_exact(2 * channels)
        .map(|frame| frame.as_chunks::<2>().0.iter().map(of).sum::<f32>() / channels as f32)
        .collect()
}

/// The sample rate of a 16-bit WAV and its samples, as one channel.
#[cfg(any(test, feature = "whisper-local"))]
fn samples_of_wav(audio: &[u8]) -> Result<(u32, Vec<f32>)> {
    if audio.get(..4) != Some(b"RIFF") || audio.get(8..12) != Some(b"WAVE") {
        anyhow::bail!("Invalid WAV header (missing RIFF/WAVE markers)");
    }
    let mut format = None;
    let mut rest = &audio[12..];
    while let (Some(name), Some(size)) = (rest.get(..4), rest.get(4..8)) {
        let size = u32::from_le_bytes([size[0], size[1], size[2], size[3]]) as usize;
        // A WAV that is being written says a size that it does not have yet
        let body = &rest[8..rest.len().min(8usize.saturating_add(size))];
        match name {
            b"fmt " if body.len() >= 16 => {
                let short = |at: usize| u16::from_le_bytes([body[at], body[at + 1]]);
                let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                format = Some((short(0), short(2), rate, short(14)));
            }
            b"data" => {
                // 0xFFFE is the long header of the same PCM
                let Some((1 | 0xFFFE, channels, rate, 16)) = format else {
                    anyhow::bail!("Only 16-bit PCM WAV files are read, and this one is not");
                };
                if channels == 0 || rate == 0 {
                    anyhow::bail!("Invalid WAV header ({channels} channels at {rate} Hz)");
                }
                return Ok((rate, samples_of_pcm16(body, usize::from(channels))));
            }
            _ => {}
        }
        // Chunks start at an even byte
        rest = rest.get(8 + size + size % 2..).unwrap_or_default();
    }
    anyhow::bail!("WAV data subchunk not found")
}

/// `samples` as they would be at 16 kHz.
#[cfg(any(test, feature = "whisper-local"))]
fn at_16_khz(samples: &[f32], rate: u32) -> Vec<f32> {
    if rate == 16_000 || samples.is_empty() {
        return samples.to_vec();
    }
    let step = f64::from(rate) / 16_000.0;
    let count = (samples.len() as f64 / step) as usize;
    (0..count)
        .map(|n| {
            // Going down, the mean of what each new sample stands for: what does
            // not fit in the new rate would come back as noise.
            let from = n as f64 * step;
            let first = from as usize;
            let last = ((from + step) as usize).clamp(first + 1, samples.len());
            if step > 1.0 {
                let window = &samples[first..last];
                window.iter().sum::<f32>() / window.len() as f32
            } else {
                let next = samples[(first + 1).min(samples.len() - 1)];
                let part = (from - first as f64) as f32;
                samples[first] * (1.0 - part) + next * part
            }
        })
        .collect()
}

/// The sample rate and the seconds of a WAV file with the usual header.
fn wav_facts(audio: &[u8]) -> Option<(u32, f64)> {
    if !audio.starts_with(b"RIFF") || audio.get(8..16)? != b"WAVEfmt " {
        return None;
    }
    let number = |at: usize| {
        let bytes = audio.get(at..at + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    let (rate, bytes_per_second) = (number(24)?, number(28)?);
    let seconds = audio.len().saturating_sub(44) as f64 / f64::from(bytes_per_second);
    (rate > 0 && bytes_per_second > 0).then_some((rate, seconds))
}

/// Refuses a recording that no voice can be made from.
fn check_enrollment(audio: &[u8], sample_rate: u32) -> Result<f32> {
    let (quality, warnings) = assess_enrollment_quality(audio, sample_rate);
    if quality < 0.3 {
        anyhow::bail!(
            "Audio quality too low ({:.0}%): {}",
            quality * 100.0,
            warnings.join("; ")
        );
    }
    Ok(quality)
}

/// Assess enrollment audio quality.
///
/// Returns (quality_score, warnings). Quality score is 0.0 to 1.0.
/// Warns if audio is too short, too quiet, or has silence.
pub fn assess_enrollment_quality(audio_bytes: &[u8], sample_rate: u32) -> (f32, Vec<String>) {
    let mut warnings = Vec::new();
    let mut score = 1.0f32;

    // Check minimum duration (3 seconds)
    let bytes_per_sample = 2u32; // PCM16
    let total_samples = audio_bytes.len() as u32 / bytes_per_sample;
    let duration_secs = if sample_rate > 0 {
        total_samples as f32 / sample_rate as f32
    } else {
        0.0
    };

    if duration_secs < 3.0 {
        warnings.push(format!(
            "Audio too short: {:.1}s (minimum 3s recommended)",
            duration_secs
        ));
        score -= 0.4;
    } else if duration_secs < 6.0 {
        warnings.push(format!(
            "Audio is short: {:.1}s (6+ seconds recommended for best quality)",
            duration_secs
        ));
        score -= 0.15;
    }

    // Check RMS level (is it too quiet or silent?)
    let samples: Vec<i16> = audio_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();

    if !samples.is_empty() {
        let rms = (samples.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / samples.len() as f64)
            .sqrt();

        if rms < 100.0 {
            warnings.push(format!(
                "Audio is very quiet (RMS: {:.0}). Speak louder or check mic.",
                rms
            ));
            score -= 0.4;
        } else if rms < 500.0 {
            warnings.push(format!(
                "Audio is quiet (RMS: {:.0}). Consider speaking louder.",
                rms
            ));
            score -= 0.1;
        }

        // Check for too much silence (>50% of frames below threshold)
        let silence_threshold = 200u16;
        let silent_count = samples
            .iter()
            .filter(|s| s.unsigned_abs() < silence_threshold)
            .count();
        let silence_ratio = silent_count as f32 / samples.len() as f32;
        if silence_ratio > 0.7 {
            warnings.push(format!(
                "Audio has {:.0}% silence. Ensure continuous speech.",
                silence_ratio * 100.0
            ));
            score -= 0.2;
        }
    } else {
        warnings.push("Empty audio sample".to_string());
        score = 0.0;
    }

    (score.clamp(0.0, 1.0), warnings)
}

// ============================================================================
// ElevenLabs Voice Cloning
// ============================================================================

/// Voice cloning via ElevenLabs "Add Voice" API (Instant Voice Clone).
///
/// Uploads audio samples to ElevenLabs and receives a voice_id that can be
/// used with the standard TTS API. Requires a paid ElevenLabs plan.
pub struct ElevenLabsCloneProvider {
    api_key: String,
    base_url: String,
}

impl ElevenLabsCloneProvider {
    /// Create with API key.
    pub fn new(api_key: &str) -> Self {
        Self {
            api_key: api_key.to_string(),
            base_url: "https://api.elevenlabs.io/v1".to_string(),
        }
    }

    /// Create from ELEVENLABS_API_KEY environment variable.
    pub fn from_env() -> Result<Self> {
        let key = std::env::var("ELEVENLABS_API_KEY").context("ELEVENLABS_API_KEY not set")?;
        Ok(Self::new(&key))
    }

    /// Set custom base URL (for testing or self-hosted).
    pub fn with_base_url(mut self, url: &str) -> Self {
        self.base_url = url.to_string();
        self
    }
}

impl VoiceCloneProvider for ElevenLabsCloneProvider {
    fn enroll(
        &self,
        audio: &[u8],
        format: AudioFormat,
        name: &str,
        sample_rate: u32,
    ) -> Result<ClonedVoiceId> {
        let wrapped;
        let (audio, format) = match format {
            AudioFormat::Pcm => {
                check_enrollment(audio, sample_rate)?;
                wrapped = wav_of_pcm16(audio, sample_rate);
                (wrapped.as_slice(), AudioFormat::Wav)
            }
            other => (audio, other),
        };
        let extension = format.extension();

        // ElevenLabs "Add Voice" API uses multipart form upload
        let url = format!("{}/voices/add", self.base_url);

        // Sanitize name: prevent boundary injection and header manipulation
        let safe_name: String = name
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == ' ' || *c == '-' || *c == '\'')
            .take(100)
            .collect();
        if safe_name.is_empty() {
            anyhow::bail!("Voice name must contain at least one alphanumeric character");
        }

        // Build multipart boundary
        let boundary = "----VoiceCloneBoundary";
        let mut body = Vec::new();

        // Name field
        body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
        body.extend_from_slice(b"Content-Disposition: form-data; name=\"name\"\r\n\r\n");
        body.extend_from_slice(safe_name.as_bytes());
        body.extend_from_slice(b"\r\n");

        // Audio file field
        body.extend_from_slice(format!("--{}\r\n", boundary).as_bytes());
        let part = format!(
            "Content-Disposition: form-data; name=\"files\"; filename=\"sample.{extension}\"\r\n\
             Content-Type: {}\r\n\r\n",
            format.mime_type()
        );
        body.extend_from_slice(part.as_bytes());
        body.extend_from_slice(audio);
        body.extend_from_slice(b"\r\n");

        // Closing boundary
        body.extend_from_slice(format!("--{}--\r\n", boundary).as_bytes());

        // Sube una muestra de audio, asi que el plazo tiene que ser generoso:
        // esta llamada no tenia ninguno.
        let request = HttpRequest::new(HttpMethod::Post, &url)
            .header("xi-api-key", &self.api_key)
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={}", boundary),
            )
            .body(body)
            .timeout(Duration::from_secs(120));
        let response = UreqClient
            .send(&request)
            .context("Failed to call ElevenLabs Add Voice API")?;
        response
            .error_for_status()
            .context("Failed to call ElevenLabs Add Voice API")?;

        let json: serde_json::Value = response.json()?;
        let voice_id = json["voice_id"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("No voice_id in ElevenLabs response"))?
            .to_string();

        Ok(voice_id)
    }

    fn synthesize_cloned(
        &self,
        text: &str,
        voice_id: &ClonedVoiceId,
        options: &SynthesisOptions,
    ) -> Result<SynthesisResult> {
        if options.format != AudioFormat::Mp3 || options.sample_rate.is_some_and(|r| r != 44100) {
            anyhow::bail!("ElevenLabs is asked for MP3 at 44100 Hz here, and for nothing else");
        }
        // Use the standard ElevenLabs TTS endpoint with the cloned voice_id
        let voice = urlencoding::encode(voice_id);
        let url = format!("{}/text-to-speech/{voice}", self.base_url);

        let mut body = serde_json::json!({
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.85,
                "style": 0.3,
                "use_speaker_boost": true,
            }
        });
        if options.speed != 1.0 {
            body["voice_settings"]["speed"] = options.speed.into();
        }

        let request = HttpRequest::post_json(&url, &body)?
            .header("xi-api-key", &self.api_key)
            .header("Accept", "audio/mpeg")
            .timeout(Duration::from_secs(120));
        let mut response = UreqClient
            .send_streaming(&request)
            .context("Failed to call ElevenLabs TTS with cloned voice")?;
        response
            .error_for_status()
            .context("Failed to call ElevenLabs TTS with cloned voice")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read ElevenLabs cloned voice audio")?;

        Ok(SynthesisResult {
            audio,
            format: AudioFormat::Mp3,
            duration_secs: 0.0,
            sample_rate: 44100,
        })
    }

    fn list_cloned_voices(&self) -> Result<Vec<ClonedVoiceProfile>> {
        let url = format!("{}/voices", self.base_url);

        let request = HttpRequest::get(&url)
            .header("xi-api-key", &self.api_key)
            .timeout(Duration::from_secs(30));
        let response = UreqClient
            .send(&request)
            .context("Failed to list ElevenLabs voices")?;
        response
            .error_for_status()
            .context("Failed to list ElevenLabs voices")?;

        let json: serde_json::Value = response.json()?;
        let listed = json["voices"]
            .as_array()
            .context("ElevenLabs answered without a list of voices")?;
        // The ones it offers to everybody come in the same list.
        let ours = |v: &&serde_json::Value| {
            !matches!(v["category"].as_str(), Some("premade" | "generated"))
        };
        let voices = listed
            .iter()
            .filter(ours)
            .filter_map(|v| {
                let created = v["created_at_unix"].as_i64();
                Some(ClonedVoiceProfile {
                    voice_id: v["voice_id"].as_str()?.to_string(),
                    provider: "elevenlabs".to_string(),
                    name: v["name"].as_str().unwrap_or("Unknown").to_string(),
                    created_at: created
                        .and_then(|unix| chrono::DateTime::from_timestamp(unix, 0))
                        .unwrap_or(chrono::DateTime::UNIX_EPOCH),
                    quality_score: 0.0,
                    consent_given: false,
                })
            })
            .collect();

        Ok(voices)
    }

    fn delete_cloned_voice(&self, voice_id: &ClonedVoiceId) -> Result<()> {
        let url = format!("{}/voices/{}", self.base_url, urlencoding::encode(voice_id));

        // El `?` de `.call()` hacia que un no-2xx fuera error, y eso NO se
        // puede perder: un borrado que contesta 404 y devuelve `Ok(())` es la
        // peor clase de exito --- el llamante cree que la voz ya no esta.
        let request = HttpRequest::new(HttpMethod::Delete, &url)
            .header("xi-api-key", &self.api_key)
            .timeout(Duration::from_secs(30));
        UreqClient
            .send(&request)
            .context("Failed to delete ElevenLabs voice")?
            .error_for_status()
            .context("Failed to delete ElevenLabs voice")?;

        Ok(())
    }

    fn is_available(&self) -> bool {
        !self.api_key.is_empty()
    }

    fn clone_provider_name(&self) -> &str {
        "ElevenLabs Instant Voice Clone"
    }
}

// ============================================================================
// Coqui XTTS v2 Voice Cloning (local HTTP server)
// ============================================================================

/// The recording that a voice is made from.
struct VoiceReference {
    /// What it was called when it was enrolled.
    name: String,
    /// A WAV file, or whatever [`XttsCloneProvider::store_reference`] was given.
    audio: Vec<u8>,
    created_at: chrono::DateTime<chrono::Utc>,
    /// 0.0 if it was not assessed.
    quality: f32,
}

/// Voice cloning with XTTS v2, on a server of **this machine** that speaks the
/// API of `xtts-api-server` (`POST /tts_to_audio/`).
///
/// XTTS clones from a reference recording that it needs with every text.
/// [`enroll`](VoiceCloneProvider::enroll) keeps the recording in memory, and
/// each synthesis leaves it in a temporary file for the server to read and
/// deletes it afterwards. What is enrolled is gone with the provider.
///
/// Tested against a double and not against the real server. Until V660 it sent
/// the recording inside a request to `/api/tts` that neither that server nor
/// Coqui's own reads, and `enroll` threw it away.
pub struct XttsCloneProvider {
    base_url: String,
    language: String,
    voices: std::sync::Mutex<std::collections::BTreeMap<String, VoiceReference>>,
    /// Maximum total bytes for reference cache (default 100MB).
    max_cache_bytes: usize,
}

/// A file that goes away with the value.
struct TemporaryFile(std::path::PathBuf);

impl TemporaryFile {
    fn new(extension: &str, content: &[u8]) -> std::io::Result<Self> {
        let tag = crate::unique_name::tag_at(crate::unique_name::now_nanos());
        let path = std::env::temp_dir().join(format!("ai_voice_{tag}.{extension}"));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        let file_of = Self(path);
        std::io::Write::write_all(&mut file, content)?;
        Ok(file_of)
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_file(&self.0) {
            log::warn!("A voice recording was left in {:?}: {e}", self.0);
        }
    }
}

impl XttsCloneProvider {
    /// Create with server URL.
    pub fn new(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            language: "en".to_string(),
            voices: Default::default(),
            max_cache_bytes: 100 * 1024 * 1024, // 100MB default
        }
    }

    /// Create with the default URL of `xtts-api-server` (http://localhost:8020).
    pub fn local() -> Self {
        Self::new("http://localhost:8020")
    }

    /// The language of the texts, as XTTS writes it: `en` if it is not said,
    /// `es`, `fr`, `de`...
    pub fn with_language(mut self, language: &str) -> Self {
        self.language = language.to_string();
        self
    }

    fn voices(
        &self,
    ) -> std::sync::MutexGuard<'_, std::collections::BTreeMap<String, VoiceReference>> {
        self.voices.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn keep(&self, voice_id: &str, voice: VoiceReference) -> Result<()> {
        let mut voices = self.voices();
        let others = voices.iter().filter(|(id, _)| id.as_str() != voice_id);
        let total: usize = others.map(|(_, v)| v.audio.len()).sum();
        if total + voice.audio.len() > self.max_cache_bytes {
            anyhow::bail!(
                "Reference cache full ({:.1}MB / {:.1}MB). Remove a voice first.",
                total as f64 / 1_048_576.0,
                self.max_cache_bytes as f64 / 1_048_576.0
            );
        }
        voices.insert(voice_id.to_string(), voice);
        Ok(())
    }

    /// Store the reference recording of a voice, a WAV file, under an
    /// identifier of your own. [`enroll`](VoiceCloneProvider::enroll) already
    /// does it for the voices it returns.
    pub fn store_reference(&mut self, voice_id: &str, audio: Vec<u8>) -> Result<()> {
        let known = self.voices().get(voice_id).map(|v| v.name.clone());
        let voice = VoiceReference {
            name: known.unwrap_or_else(|| voice_id.to_string()),
            audio,
            created_at: chrono::Utc::now(),
            quality: 0.0,
        };
        self.keep(voice_id, voice)
    }

    /// Remove stored reference audio.
    pub fn remove_reference(&mut self, voice_id: &str) -> bool {
        self.voices().remove(voice_id).is_some()
    }

    /// Check if a reference is stored for a voice.
    pub fn has_reference(&self, voice_id: &str) -> bool {
        self.voices().contains_key(voice_id)
    }
}

impl VoiceCloneProvider for XttsCloneProvider {
    fn enroll(
        &self,
        audio: &[u8],
        format: AudioFormat,
        name: &str,
        sample_rate: u32,
    ) -> Result<ClonedVoiceId> {
        let (audio, quality) = match format {
            AudioFormat::Pcm => {
                let quality = check_enrollment(audio, sample_rate)?;
                (wav_of_pcm16(audio, sample_rate), quality)
            }
            AudioFormat::Wav => (audio.to_vec(), 0.0),
            other => anyhow::bail!("XTTS takes the reference recording as WAV, and not {other:?}"),
        };
        let voice_id = format!("xtts_{}", name.replace(' ', "_").to_lowercase());
        if self.has_reference(&voice_id) {
            anyhow::bail!("There is already a voice '{voice_id}': delete it first");
        }
        let voice = VoiceReference {
            name: name.to_string(),
            audio,
            created_at: chrono::Utc::now(),
            quality,
        };
        self.keep(&voice_id, voice)?;
        Ok(voice_id)
    }

    fn synthesize_cloned(
        &self,
        text: &str,
        voice_id: &ClonedVoiceId,
        options: &SynthesisOptions,
    ) -> Result<SynthesisResult> {
        if options.speed != 1.0 || options.sample_rate.is_some() {
            anyhow::bail!("XTTS answers a WAV at its own speed and sample rate, and takes neither");
        }
        let reference = {
            let voices = self.voices();
            let voice = voices.get(voice_id).ok_or_else(|| {
                anyhow::anyhow!("There is no voice '{voice_id}': it has to be enrolled first")
            })?;
            TemporaryFile::new("wav", &voice.audio).context("Failed to write the reference")?
        };
        let body = serde_json::json!({
            "text": text,
            "speaker_wav": reference.0,
            "language": self.language,
        });

        let url = format!("{}/tts_to_audio/", self.base_url);
        let request = HttpRequest::post_json(&url, &body)?.timeout(Duration::from_secs(300));
        let mut response = UreqClient
            .send_streaming(&request)
            .context("Failed to call the XTTS server")?;
        response
            .error_for_status()
            .context("Failed to call the XTTS server")?;

        let mut audio = Vec::new();
        response
            .body
            .read_to_end(&mut audio)
            .context("Failed to read XTTS audio response")?;
        let (sample_rate, duration_secs) =
            wav_facts(&audio).context("The XTTS server did not answer with a WAV file")?;

        Ok(SynthesisResult {
            audio,
            format: AudioFormat::Wav,
            duration_secs,
            sample_rate,
        })
    }

    fn list_cloned_voices(&self) -> Result<Vec<ClonedVoiceProfile>> {
        let voices = self.voices();
        let profiles = voices.iter().map(|(id, voice)| ClonedVoiceProfile {
            voice_id: id.clone(),
            provider: "xtts".to_string(),
            name: voice.name.clone(),
            created_at: voice.created_at,
            quality_score: voice.quality,
            consent_given: false,
        });
        Ok(profiles.collect())
    }

    fn delete_cloned_voice(&self, voice_id: &ClonedVoiceId) -> Result<()> {
        match self.voices().remove(voice_id) {
            Some(_) => Ok(()),
            None => anyhow::bail!("There is no voice '{voice_id}' to delete"),
        }
    }

    fn is_available(&self) -> bool {
        let request = HttpRequest::get(format!("{}/speakers_list", self.base_url))
            .timeout(Duration::from_secs(2));
        // Another server on that port answers too, and it is not this one.
        UreqClient.send(&request).is_ok_and(|r| r.is_success())
    }

    fn clone_provider_name(&self) -> &str {
        "Coqui XTTS v2 (local)"
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------------
    // AudioFormat tests
    // ------------------------------------------------------------------

    #[test]
    fn test_audio_format_extension() {
        assert_eq!(AudioFormat::Wav.extension(), "wav");
        assert_eq!(AudioFormat::Mp3.extension(), "mp3");
        assert_eq!(AudioFormat::Ogg.extension(), "ogg");
        assert_eq!(AudioFormat::Flac.extension(), "flac");
        assert_eq!(AudioFormat::Pcm.extension(), "pcm");
        assert_eq!(AudioFormat::Opus.extension(), "opus");
        assert_eq!(AudioFormat::Aac.extension(), "aac");
    }

    #[test]
    fn test_audio_format_mime_type() {
        assert_eq!(AudioFormat::Wav.mime_type(), "audio/wav");
        assert_eq!(AudioFormat::Mp3.mime_type(), "audio/mpeg");
        assert_eq!(AudioFormat::Ogg.mime_type(), "audio/ogg");
        assert_eq!(AudioFormat::Flac.mime_type(), "audio/flac");
        assert_eq!(AudioFormat::Pcm.mime_type(), "audio/pcm");
        assert_eq!(AudioFormat::Opus.mime_type(), "audio/opus");
        assert_eq!(AudioFormat::Aac.mime_type(), "audio/aac");
    }

    #[test]
    fn test_audio_format_from_extension() {
        assert_eq!(AudioFormat::from_extension("wav"), Some(AudioFormat::Wav));
        assert_eq!(AudioFormat::from_extension("mp3"), Some(AudioFormat::Mp3));
        assert_eq!(AudioFormat::from_extension("ogg"), Some(AudioFormat::Ogg));
        assert_eq!(AudioFormat::from_extension("flac"), Some(AudioFormat::Flac));
        assert_eq!(AudioFormat::from_extension("pcm"), Some(AudioFormat::Pcm));
        assert_eq!(AudioFormat::from_extension("opus"), Some(AudioFormat::Opus));
        assert_eq!(AudioFormat::from_extension("aac"), Some(AudioFormat::Aac));
        // m4a maps to Aac
        assert_eq!(AudioFormat::from_extension("m4a"), Some(AudioFormat::Aac));
        // Case-insensitive
        assert_eq!(AudioFormat::from_extension("WAV"), Some(AudioFormat::Wav));
        assert_eq!(AudioFormat::from_extension("MP3"), Some(AudioFormat::Mp3));
    }

    #[test]
    fn test_audio_format_from_extension_invalid() {
        assert_eq!(AudioFormat::from_extension("txt"), None);
        assert_eq!(AudioFormat::from_extension("pdf"), None);
        assert_eq!(AudioFormat::from_extension(""), None);
        assert_eq!(AudioFormat::from_extension("avi"), None);
        assert_eq!(AudioFormat::from_extension("wmv"), None);
    }

    #[test]
    fn test_audio_format_clone_eq() {
        let fmt = AudioFormat::Opus;
        let cloned = fmt.clone();
        assert_eq!(fmt, cloned);
        assert_ne!(AudioFormat::Wav, AudioFormat::Mp3);
    }

    #[test]
    fn test_audio_format_debug() {
        let dbg = format!("{:?}", AudioFormat::Flac);
        assert_eq!(dbg, "Flac");
    }

    // ------------------------------------------------------------------
    // SpeechConfig tests
    // ------------------------------------------------------------------

    #[test]
    fn test_speech_config_default() {
        let config = SpeechConfig::default();
        assert!(config.api_key.is_none());
        assert!(config.base_url.is_none());
        assert!(config.model.is_none());
        assert!(config.language.is_none());
        assert_eq!(config.timeout, Duration::from_secs(60));
    }

    #[test]
    fn test_speech_config_custom() {
        let config = SpeechConfig {
            api_key: Some("test-key".into()),
            base_url: Some("http://localhost:8080".into()),
            model: Some("whisper-1".into()),
            language: Some("es".into()),
            timeout: Duration::from_secs(30),
        };
        assert_eq!(config.api_key.as_deref(), Some("test-key"));
        assert_eq!(config.base_url.as_deref(), Some("http://localhost:8080"));
        assert_eq!(config.model.as_deref(), Some("whisper-1"));
        assert_eq!(config.language.as_deref(), Some("es"));
        assert_eq!(config.timeout, Duration::from_secs(30));
    }

    // ------------------------------------------------------------------
    // SynthesisOptions tests
    // ------------------------------------------------------------------

    #[test]
    fn test_synthesis_options_default() {
        let opts = SynthesisOptions::default();
        assert!(opts.voice.is_none());
        assert_eq!(opts.format, AudioFormat::Mp3);
        assert!((opts.speed - 1.0).abs() < f64::EPSILON);
        assert!(opts.sample_rate.is_none());
    }

    #[test]
    fn test_synthesis_options_clone() {
        let opts = SynthesisOptions {
            voice: Some("alloy".into()),
            format: AudioFormat::Wav,
            speed: 1.5,
            sample_rate: Some(16000),
        };
        let cloned = opts.clone();
        assert_eq!(cloned.voice.as_deref(), Some("alloy"));
        assert_eq!(cloned.format, AudioFormat::Wav);
        assert!((cloned.speed - 1.5).abs() < f64::EPSILON);
        assert_eq!(cloned.sample_rate, Some(16000));
    }

    // ------------------------------------------------------------------
    // TranscriptionResult / TranscriptionSegment tests
    // ------------------------------------------------------------------

    #[test]
    fn test_transcription_result_fields() {
        let result = TranscriptionResult {
            text: "Hello world".into(),
            language: Some("en".into()),
            duration_secs: 2.5,
            segments: vec![],
            confidence: Some(0.95),
        };
        assert_eq!(result.text, "Hello world");
        assert_eq!(result.language.as_deref(), Some("en"));
        assert!((result.duration_secs - 2.5).abs() < f64::EPSILON);
        assert!(result.segments.is_empty());
        assert!((result.confidence.unwrap() - 0.95).abs() < f64::EPSILON);
    }

    #[test]
    fn test_transcription_segment_fields() {
        let seg = TranscriptionSegment {
            start_secs: 0.5,
            end_secs: 1.2,
            text: "hello".into(),
        };
        assert!((seg.start_secs - 0.5).abs() < f64::EPSILON);
        assert!((seg.end_secs - 1.2).abs() < f64::EPSILON);
        assert_eq!(seg.text, "hello");
    }

    #[test]
    fn test_transcription_result_serialization() {
        let result = TranscriptionResult {
            text: "Test".into(),
            language: None,
            duration_secs: 1.0,
            segments: vec![TranscriptionSegment {
                start_secs: 0.0,
                end_secs: 1.0,
                text: "Test".into(),
            }],
            confidence: Some(0.9),
        };
        let json = serde_json::to_string(&result).unwrap();
        let parsed: TranscriptionResult = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.text, "Test");
        assert_eq!(parsed.segments.len(), 1);
        assert_eq!(parsed.segments[0].text, "Test");
    }

    // ------------------------------------------------------------------
    // SynthesisResult tests
    // ------------------------------------------------------------------

    #[test]
    fn test_synthesis_result_fields() {
        let result = SynthesisResult {
            audio: vec![0xFF, 0xD8, 0x00],
            format: AudioFormat::Mp3,
            duration_secs: 3.14,
            sample_rate: 44100,
        };
        assert_eq!(result.audio.len(), 3);
        assert_eq!(result.format, AudioFormat::Mp3);
        assert!((result.duration_secs - 3.14).abs() < f64::EPSILON);
        assert_eq!(result.sample_rate, 44100);
    }

    #[test]
    fn test_synthesis_result_clone() {
        let result = SynthesisResult {
            audio: vec![1, 2, 3, 4],
            format: AudioFormat::Wav,
            duration_secs: 1.0,
            sample_rate: 16000,
        };
        let cloned = result.clone();
        assert_eq!(cloned.audio, vec![1, 2, 3, 4]);
        assert_eq!(cloned.format, AudioFormat::Wav);
        assert_eq!(cloned.sample_rate, 16000);
    }

    // ------------------------------------------------------------------
    // OpenAI provider tests
    // ------------------------------------------------------------------

    #[test]
    fn test_openai_provider_name() {
        let provider = OpenAISpeechProvider::new("test-key");
        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn test_openai_supports_stt() {
        let provider = OpenAISpeechProvider::new("test-key");
        assert!(provider.supports_stt());
    }

    #[test]
    fn test_openai_supports_tts() {
        let provider = OpenAISpeechProvider::new("test-key");
        assert!(provider.supports_tts());
    }

    #[test]
    fn test_openai_tts_voices() {
        let provider = OpenAISpeechProvider::new("test-key");
        let voices = provider.tts_voices();
        assert_eq!(voices.len(), 6);
        assert!(voices.contains(&"alloy".to_string()));
        assert!(voices.contains(&"echo".to_string()));
        assert!(voices.contains(&"fable".to_string()));
        assert!(voices.contains(&"onyx".to_string()));
        assert!(voices.contains(&"nova".to_string()));
        assert!(voices.contains(&"shimmer".to_string()));
    }

    #[test]
    fn test_openai_with_tts_model() {
        let provider = OpenAISpeechProvider::new("key").with_tts_model("tts-1-hd");
        assert_eq!(provider.config.model.as_deref(), Some("tts-1-hd"));
    }

    #[test]
    fn test_openai_base_url_default() {
        let provider = OpenAISpeechProvider::new("key");
        assert_eq!(provider.base_url(), "https://api.openai.com");
    }

    #[test]
    fn test_openai_api_key_configured() {
        let provider = OpenAISpeechProvider::new("my-secret-key");
        assert_eq!(provider.api_key().unwrap(), "my-secret-key");
    }

    #[test]
    fn test_openai_from_env_no_key() {
        // Ensure the env var is not set for this test
        std::env::remove_var("OPENAI_API_KEY");
        let result = OpenAISpeechProvider::from_env();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("OPENAI_API_KEY"),
            "Error should mention OPENAI_API_KEY: {}",
            err
        );
    }

    // ------------------------------------------------------------------
    // Google provider tests
    // ------------------------------------------------------------------

    #[test]
    fn test_google_provider_name() {
        let provider = GoogleSpeechProvider::new("test-key");
        assert_eq!(provider.name(), "google");
    }

    #[test]
    fn test_google_supports_stt() {
        let provider = GoogleSpeechProvider::new("test-key");
        assert!(provider.supports_stt());
    }

    #[test]
    fn test_google_supports_tts() {
        let provider = GoogleSpeechProvider::new("test-key");
        assert!(provider.supports_tts());
    }

    #[test]
    fn test_google_tts_voices() {
        let provider = GoogleSpeechProvider::new("test-key");
        let voices = provider.tts_voices();
        assert_eq!(voices.len(), 10);
        assert!(voices.contains(&"en-US-Standard-A".to_string()));
        assert!(voices.contains(&"en-US-Standard-B".to_string()));
        assert!(voices.contains(&"en-US-Standard-C".to_string()));
        assert!(voices.contains(&"en-US-Standard-D".to_string()));
        assert!(voices.contains(&"en-US-Wavenet-A".to_string()));
        assert!(voices.contains(&"en-US-Wavenet-B".to_string()));
        assert!(voices.contains(&"en-US-Neural2-A".to_string()));
        assert!(voices.contains(&"en-US-Neural2-C".to_string()));
        assert!(voices.contains(&"es-ES-Standard-A".to_string()));
        assert!(voices.contains(&"es-ES-Standard-B".to_string()));
    }

    #[test]
    fn test_google_parse_duration() {
        assert!((GoogleSpeechProvider::parse_google_duration("1.500s") - 1.5).abs() < f64::EPSILON);
        assert!((GoogleSpeechProvider::parse_google_duration("0s") - 0.0).abs() < f64::EPSILON);
        assert!((GoogleSpeechProvider::parse_google_duration("123.456s") - 123.456).abs() < 1e-10);
        assert!(
            (GoogleSpeechProvider::parse_google_duration("0.001s") - 0.001).abs() < f64::EPSILON
        );
        // Edge case: no "s" suffix
        assert!((GoogleSpeechProvider::parse_google_duration("5.0") - 5.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_google_parse_duration_invalid() {
        // Non-numeric should fall back to 0.0
        assert!(
            (GoogleSpeechProvider::parse_google_duration("invalid") - 0.0).abs() < f64::EPSILON
        );
        assert!((GoogleSpeechProvider::parse_google_duration("") - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_google_api_key_configured() {
        let provider = GoogleSpeechProvider::new("google-key");
        assert_eq!(provider.api_key().unwrap(), "google-key");
    }

    #[test]
    fn test_google_from_env_no_key() {
        std::env::remove_var("GOOGLE_API_KEY");
        let result = GoogleSpeechProvider::from_env();
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("GOOGLE_API_KEY"),
            "Error should mention GOOGLE_API_KEY: {}",
            err
        );
    }

    // ------------------------------------------------------------------
    // Factory tests
    // ------------------------------------------------------------------

    #[test]
    fn test_create_speech_provider_unknown() {
        let result = create_speech_provider("unknown-provider");
        assert!(result.is_err());
        let err = result.err().unwrap().to_string();
        assert!(err.contains("Unknown speech provider"));
        assert!(err.contains("unknown-provider"));
    }

    #[test]
    fn test_create_speech_provider_openai_no_key() {
        std::env::remove_var("OPENAI_API_KEY");
        let result = create_speech_provider("openai");
        assert!(result.is_err());
    }

    #[test]
    fn test_create_speech_provider_google_no_key() {
        std::env::remove_var("GOOGLE_API_KEY");
        let result = create_speech_provider("google");
        assert!(result.is_err());
    }

    #[test]
    fn test_create_speech_provider_case_insensitive() {
        std::env::remove_var("OPENAI_API_KEY");
        // Should recognize "OpenAI" (mixed case) and fail on missing key,
        // not on unknown provider
        let result = create_speech_provider("OpenAI");
        assert!(result.is_err());
        let err = result.err().unwrap().to_string();
        // Should not say "Unknown speech provider"
        assert!(!err.contains("Unknown speech provider"));
    }

    // ------------------------------------------------------------------
    // Base64 tests
    // ------------------------------------------------------------------

    #[test]
    fn test_base64_encode_empty() {
        assert_eq!(base64_encode(b""), "");
    }

    #[test]
    fn test_base64_encode_hello() {
        assert_eq!(base64_encode(b"Hello"), "SGVsbG8=");
    }

    #[test]
    fn test_base64_encode_padding() {
        // 1 byte -> 2 chars + "==" padding
        assert_eq!(base64_encode(b"A"), "QQ==");
        // 2 bytes -> 3 chars + "=" padding
        assert_eq!(base64_encode(b"AB"), "QUI=");
        // 3 bytes -> 4 chars, no padding
        assert_eq!(base64_encode(b"ABC"), "QUJD");
    }

    #[test]
    fn test_base64_encode_binary() {
        // All zeros
        assert_eq!(base64_encode(&[0, 0, 0]), "AAAA");
        // All 0xFF
        assert_eq!(base64_encode(&[255, 255, 255]), "////");
    }

    #[test]
    fn test_base64_decode_empty() {
        let decoded = base64_decode("").unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_base64_decode_hello() {
        let decoded = base64_decode("SGVsbG8=").unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_base64_roundtrip() {
        let inputs: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"abc",
            b"Hello, World!",
            b"\x00\x01\x02\xFF\xFE\xFD",
            b"The quick brown fox jumps over the lazy dog",
        ];
        for input in inputs {
            let encoded = base64_encode(input);
            let decoded = base64_decode(&encoded).unwrap();
            assert_eq!(
                &decoded,
                input,
                "Roundtrip failed for input of length {}",
                input.len()
            );
        }
    }

    #[test]
    fn test_base64_decode_invalid_char() {
        let result = base64_decode("SGVs!G8=");
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("Invalid base64 character"));
    }

    #[test]
    fn test_base64_decode_whitespace_ignored() {
        // Whitespace should be skipped
        let decoded = base64_decode("SGVs\nbG8=").unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_base64_decode_padding_stripped() {
        // Whitespace around input
        let decoded = base64_decode("  SGVsbG8=  ").unwrap();
        assert_eq!(decoded, b"Hello");
    }

    // ------------------------------------------------------------------
    // OpenAI with_base_url tests
    // ------------------------------------------------------------------

    #[test]
    fn test_openai_with_base_url() {
        let provider = OpenAISpeechProvider::new("key").with_base_url("http://localhost:8080");
        assert_eq!(
            provider.config.base_url.as_deref(),
            Some("http://localhost:8080")
        );
    }

    #[test]
    fn test_openai_with_base_url_chain() {
        let provider = OpenAISpeechProvider::new("key")
            .with_base_url("http://localhost:8080")
            .with_tts_model("tts-1-hd");
        assert_eq!(
            provider.config.base_url.as_deref(),
            Some("http://localhost:8080")
        );
        assert_eq!(provider.config.model.as_deref(), Some("tts-1-hd"));
    }

    #[test]
    fn test_openai_with_base_url_used_in_url() {
        let provider = OpenAISpeechProvider::new("key").with_base_url("http://localhost:8080");
        assert_eq!(provider.base_url(), "http://localhost:8080");
    }

    // ------------------------------------------------------------------
    // PiperTtsProvider tests
    // ------------------------------------------------------------------

    #[test]
    fn test_piper_provider_name() {
        let provider = PiperTtsProvider::default_local();
        assert_eq!(provider.name(), "piper");
    }

    #[test]
    fn test_piper_supports_stt_false() {
        let provider = PiperTtsProvider::default_local();
        assert!(!provider.supports_stt());
    }

    #[test]
    fn test_piper_supports_tts_true() {
        let provider = PiperTtsProvider::default_local();
        assert!(provider.supports_tts());
    }

    #[test]
    fn test_piper_tts_voices() {
        let provider = PiperTtsProvider::default_local();
        assert_eq!(provider.tts_voices(), vec!["default".to_string()]);
    }

    #[test]
    fn test_piper_transcribe_errors() {
        let provider = PiperTtsProvider::default_local();
        let result = provider.transcribe(b"audio", AudioFormat::Wav, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_piper_synthesize_empty_text() {
        let provider = PiperTtsProvider::default_local();
        let result = provider.synthesize("", &SynthesisOptions::default());
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("empty text"));
    }

    #[test]
    fn test_piper_default_local_url() {
        let provider = PiperTtsProvider::default_local();
        assert!(
            provider.base_url.contains("5000"),
            "Piper default URL should use port 5000, got: {}",
            provider.base_url
        );
    }

    // ------------------------------------------------------------------
    // CoquiTtsProvider tests
    // ------------------------------------------------------------------

    #[test]
    fn test_coqui_provider_name() {
        let provider = CoquiTtsProvider::default_local();
        assert_eq!(provider.name(), "coqui");
    }

    #[test]
    fn test_coqui_supports_stt_false() {
        let provider = CoquiTtsProvider::default_local();
        assert!(!provider.supports_stt());
    }

    #[test]
    fn test_coqui_supports_tts_true() {
        let provider = CoquiTtsProvider::default_local();
        assert!(provider.supports_tts());
    }

    #[test]
    fn test_coqui_tts_voices() {
        let provider = CoquiTtsProvider::default_local();
        assert_eq!(provider.tts_voices(), vec!["default".to_string()]);
    }

    #[test]
    fn test_coqui_transcribe_errors() {
        let provider = CoquiTtsProvider::default_local();
        let result = provider.transcribe(b"audio", AudioFormat::Wav, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_coqui_synthesize_empty_text() {
        let provider = CoquiTtsProvider::default_local();
        let result = provider.synthesize("", &SynthesisOptions::default());
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("empty text"));
    }

    #[test]
    fn test_coqui_default_local_url() {
        let provider = CoquiTtsProvider::default_local();
        assert!(
            provider.base_url.contains("5002"),
            "Coqui default URL should use port 5002, got: {}",
            provider.base_url
        );
    }

    #[test]
    fn test_coqui_with_speaker_and_language() {
        let provider = CoquiTtsProvider::default_local()
            .with_speaker_id("speaker-1")
            .with_language_id("en");
        assert_eq!(provider.speaker_id.as_deref(), Some("speaker-1"));
        assert_eq!(provider.language_id.as_deref(), Some("en"));
    }

    // ------------------------------------------------------------------
    // LocalSpeechProvider tests
    // ------------------------------------------------------------------

    struct MockSttProvider;
    impl SpeechProvider for MockSttProvider {
        fn name(&self) -> &str {
            "mock-stt"
        }
        fn supports_stt(&self) -> bool {
            true
        }
        fn supports_tts(&self) -> bool {
            false
        }
        fn tts_voices(&self) -> Vec<String> {
            vec![]
        }
        fn transcribe(
            &self,
            _audio: &[u8],
            _format: AudioFormat,
            _language: Option<&str>,
        ) -> Result<TranscriptionResult> {
            Ok(TranscriptionResult {
                text: "hello world".to_string(),
                language: Some("en".to_string()),
                duration_secs: 1.5,
                segments: vec![],
                confidence: Some(0.95),
            })
        }
        fn synthesize(&self, _text: &str, _options: &SynthesisOptions) -> Result<SynthesisResult> {
            anyhow::bail!("Mock STT does not support TTS")
        }
    }

    struct MockTtsProvider;
    impl SpeechProvider for MockTtsProvider {
        fn name(&self) -> &str {
            "mock-tts"
        }
        fn supports_stt(&self) -> bool {
            false
        }
        fn supports_tts(&self) -> bool {
            true
        }
        fn tts_voices(&self) -> Vec<String> {
            vec!["mock-voice".to_string()]
        }
        fn transcribe(
            &self,
            _audio: &[u8],
            _format: AudioFormat,
            _language: Option<&str>,
        ) -> Result<TranscriptionResult> {
            anyhow::bail!("Mock TTS does not support STT")
        }
        fn synthesize(&self, _text: &str, _options: &SynthesisOptions) -> Result<SynthesisResult> {
            Ok(SynthesisResult {
                audio: vec![0u8; 100],
                format: AudioFormat::Wav,
                duration_secs: 2.0,
                sample_rate: 22050,
            })
        }
    }

    #[test]
    fn test_local_provider_name() {
        let provider =
            LocalSpeechProvider::new(Box::new(MockSttProvider), Box::new(MockTtsProvider));
        assert_eq!(provider.name(), "local");
    }

    #[test]
    fn test_local_stt_support() {
        let provider = LocalSpeechProvider::stt_only(Box::new(MockSttProvider));
        assert!(provider.supports_stt());
        assert!(!provider.supports_tts());
    }

    #[test]
    fn test_local_tts_support() {
        let provider = LocalSpeechProvider::tts_only(Box::new(MockTtsProvider));
        assert!(!provider.supports_stt());
        assert!(provider.supports_tts());
    }

    #[test]
    fn test_local_both_support() {
        let provider =
            LocalSpeechProvider::new(Box::new(MockSttProvider), Box::new(MockTtsProvider));
        assert!(provider.supports_stt());
        assert!(provider.supports_tts());
    }

    #[test]
    fn test_local_tts_voices_delegates() {
        let provider = LocalSpeechProvider::tts_only(Box::new(MockTtsProvider));
        let voices = provider.tts_voices();
        assert_eq!(voices, vec!["mock-voice".to_string()]);
    }

    #[test]
    fn test_local_transcribe_delegates() {
        let provider = LocalSpeechProvider::stt_only(Box::new(MockSttProvider));
        let result = provider
            .transcribe(b"audio", AudioFormat::Wav, None)
            .unwrap();
        assert_eq!(result.text, "hello world");
        assert_eq!(result.language.as_deref(), Some("en"));
        assert!((result.duration_secs - 1.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_local_synthesize_delegates() {
        let provider = LocalSpeechProvider::tts_only(Box::new(MockTtsProvider));
        let result = provider
            .synthesize("test", &SynthesisOptions::default())
            .unwrap();
        assert_eq!(result.audio.len(), 100);
        assert_eq!(result.format, AudioFormat::Wav);
        assert_eq!(result.sample_rate, 22050);
    }

    #[test]
    fn test_local_no_stt_errors() {
        let provider = LocalSpeechProvider::tts_only(Box::new(MockTtsProvider));
        let result = provider.transcribe(b"audio", AudioFormat::Wav, None);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("No STT provider"));
    }

    #[test]
    fn test_local_no_tts_errors() {
        let provider = LocalSpeechProvider::stt_only(Box::new(MockSttProvider));
        let result = provider.synthesize("test", &SynthesisOptions::default());
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("No TTS provider"));
    }

    // ------------------------------------------------------------------
    // WhisperLocalProvider tests (feature-gated)
    // ------------------------------------------------------------------

    #[cfg(feature = "whisper-local")]
    #[test]
    fn test_whisper_local_name() {
        let provider = WhisperLocalProvider::new("/tmp/model.bin");
        assert_eq!(provider.name(), "whisper-local");
    }

    #[cfg(feature = "whisper-local")]
    #[test]
    fn test_whisper_local_supports_stt() {
        let provider = WhisperLocalProvider::new("/tmp/model.bin");
        assert!(provider.supports_stt());
    }

    #[cfg(feature = "whisper-local")]
    #[test]
    fn test_whisper_local_no_tts() {
        let provider = WhisperLocalProvider::new("/tmp/model.bin");
        assert!(!provider.supports_tts());
    }

    #[cfg(feature = "whisper-local")]
    #[test]
    fn test_whisper_local_synthesize_errors() {
        let provider = WhisperLocalProvider::new("/tmp/model.bin");
        let result = provider.synthesize("hello", &SynthesisOptions::default());
        assert!(result.is_err());
    }

    #[cfg(feature = "whisper-local")]
    #[test]
    fn test_whisper_local_pcm_to_f32() {
        // Create synthetic PCM data: two 16-bit LE samples
        // Sample 1: 0x0040 = 16384 -> 16384/32768 = 0.5
        // Sample 2: 0xC000 = -16384 (signed) -> -16384/32768 = -0.5
        let pcm_data: Vec<u8> = vec![0x00, 0x40, 0x00, 0xC0];
        let samples = WhisperLocalProvider::audio_to_f32_pcm(&pcm_data, AudioFormat::Pcm).unwrap();
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 0.5).abs() < 1e-4);
        assert!((samples[1] - (-0.5)).abs() < 1e-4);
    }

    // ------------------------------------------------------------------
    // Updated factory tests
    // ------------------------------------------------------------------

    #[test]
    fn test_create_speech_provider_piper() {
        let result = create_speech_provider("piper");
        assert!(result.is_ok());
        let provider = result.unwrap();
        assert_eq!(provider.name(), "piper");
    }

    #[test]
    fn test_create_speech_provider_coqui() {
        let result = create_speech_provider("coqui");
        assert!(result.is_ok());
        let provider = result.unwrap();
        assert_eq!(provider.name(), "coqui");
    }

    #[cfg(not(feature = "whisper-local"))]
    #[test]
    fn test_create_speech_provider_whisper_without_feature() {
        let result = create_speech_provider("whisper");
        assert!(result.is_err());
        let err = result.err().unwrap().to_string();
        assert!(
            err.contains("whisper-local"),
            "Error should mention whisper-local feature: {}",
            err
        );
    }

    #[test]
    fn test_create_speech_provider_updated_available_list() {
        let result = create_speech_provider("nonexistent");
        assert!(result.is_err());
        let err = result.err().unwrap().to_string();
        assert!(err.contains("piper"), "Error should list piper: {}", err);
        assert!(err.contains("coqui"), "Error should list coqui: {}", err);
        assert!(
            err.contains("whisper"),
            "Error should list whisper: {}",
            err
        );
    }

    // ------------------------------------------------------------------
    // V67: Voice Cloning tests
    // ------------------------------------------------------------------

    #[test]
    fn test_cloned_voice_profile_construction() {
        let profile = ClonedVoiceProfile {
            voice_id: "voice_123".to_string(),
            provider: "elevenlabs".to_string(),
            name: "My Voice".to_string(),
            created_at: chrono::Utc::now(),
            quality_score: 0.85,
            consent_given: true,
        };
        assert_eq!(profile.voice_id, "voice_123");
        assert_eq!(profile.provider, "elevenlabs");
        assert!(profile.consent_given);
        assert!(profile.quality_score > 0.8);
    }

    #[test]
    fn test_assess_enrollment_quality_good_audio() {
        // Generate 5 seconds of speech-like audio at 16kHz
        let sample_rate = 16000u32;
        let duration_secs = 5.0f32;
        let num_samples = (sample_rate as f32 * duration_secs) as usize;
        let samples: Vec<i16> = (0..num_samples)
            .map(|i| ((i % 100) as i16 * 200) - 10000)
            .collect();
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();

        let (score, warnings) = assess_enrollment_quality(&bytes, sample_rate);
        assert!(
            score > 0.5,
            "Good audio should score well: {}, warnings: {:?}",
            score,
            warnings
        );
    }

    #[test]
    fn test_assess_enrollment_quality_too_short() {
        // 1 second of audio at 16kHz
        let samples: Vec<i16> = (0..16000).map(|i| (i % 100) as i16 * 200).collect();
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();

        let (score, warnings) = assess_enrollment_quality(&bytes, 16000);
        assert!(score < 0.7, "Short audio should score lower: {}", score);
        assert!(
            warnings.iter().any(|w| w.contains("short")),
            "Should warn about short audio: {:?}",
            warnings
        );
    }

    #[test]
    fn test_assess_enrollment_quality_silent() {
        // 5 seconds of near-silence
        let bytes = vec![0u8; 16000 * 5 * 2]; // 5 seconds of silence at 16kHz PCM16

        let (score, warnings) = assess_enrollment_quality(&bytes, 16000);
        assert!(score < 0.5, "Silent audio should score low: {}", score);
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("quiet") || w.contains("silence")),
            "Should warn about silence: {:?}",
            warnings
        );
    }

    #[test]
    fn test_assess_enrollment_quality_empty() {
        let (score, warnings) = assess_enrollment_quality(&[], 16000);
        assert_eq!(score, 0.0);
        assert!(warnings.iter().any(|w| w.contains("Empty")));
    }

    #[test]
    fn test_xtts_clone_provider_construction() {
        let provider = XttsCloneProvider::local();
        assert_eq!(provider.clone_provider_name(), "Coqui XTTS v2 (local)");
        assert!(!provider.has_reference("nonexistent"));
    }

    #[test]
    fn test_xtts_store_and_remove_reference() {
        let mut provider = XttsCloneProvider::local();
        let audio = vec![1u8; 1000];

        let _ = provider.store_reference("test_voice", audio);
        assert!(provider.has_reference("test_voice"));

        let voices = provider.list_cloned_voices().unwrap();
        assert_eq!(voices.len(), 1);
        assert_eq!(voices[0].provider, "xtts");

        assert!(provider.remove_reference("test_voice"));
        assert!(!provider.has_reference("test_voice"));
        assert!(!provider.remove_reference("nonexistent"));
    }

    #[test]
    fn test_xtts_enroll_quality_check() {
        let provider = XttsCloneProvider::local();

        // Empty audio should fail
        let result = provider.enroll(&[], AudioFormat::Pcm, "test", 16000);
        assert!(result.is_err());

        // Good audio should succeed
        let samples: Vec<i16> = (0..80000)
            .map(|i| ((i % 100) as i16 * 300) - 15000)
            .collect();
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let result = provider.enroll(&bytes, AudioFormat::Pcm, "Good Voice", 16000);
        assert!(result.is_ok());
        assert!(result.unwrap().starts_with("xtts_"));
    }

    /// Five seconds of something loud enough, in raw samples.
    fn recording() -> Vec<u8> {
        let samples = (0..80000).map(|i| ((i % 100) as i16 * 300) - 15000);
        samples.flat_map(i16::to_le_bytes).collect()
    }

    #[test]
    fn an_enrolled_voice_speaks() {
        let server = crate::http_client::MockHttpServer::start();
        let xtts = XttsCloneProvider::new(&server.url()).with_language("es");
        let pcm = recording();
        let id = xtts
            .enroll(&pcm, AudioFormat::Pcm, "Ana Mar", 16000)
            .unwrap();
        // Half a second of answer, at a rate that the double can write as text.
        let answer = wav_of_pcm16(&[0; 8224], 8224);
        server.enqueue_text(200, std::str::from_utf8(&answer).unwrap());
        let options = SynthesisOptions::default();
        let said = xtts.synthesize_cloned("hola", &id, &options).unwrap();
        assert_eq!((said.sample_rate, said.duration_secs), (8224, 0.5));
        assert_eq!(said.format, AudioFormat::Wav);

        let (method, path, body) = server.last_request().unwrap();
        assert_eq!((method.as_str(), path.as_str()), ("POST", "/tts_to_audio/"));
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (&body["text"], &body["language"]),
            (&"hola".into(), &"es".into())
        );
        let file = std::path::Path::new(body["speaker_wav"].as_str().unwrap());
        assert!(file.is_absolute() && file.extension().is_some_and(|e| e == "wav"));
        assert!(!file.exists(), "the recording was left behind");

        let voices = xtts.list_cloned_voices().unwrap();
        assert_eq!(voices[0].name, "Ana Mar");
        assert!(voices[0].quality_score > 0.3 && !voices[0].consent_given);
        assert!(xtts
            .enroll(&pcm, AudioFormat::Pcm, "ana mar", 16000)
            .is_err());
        xtts.delete_cloned_voice(&id).unwrap();
        assert!(xtts.delete_cloned_voice(&id).is_err());
        assert!(xtts.synthesize_cloned("hola", &id, &options).is_err());
    }

    #[test]
    fn what_xtts_does_not_apply_or_answer_is_an_error() {
        let server = crate::http_client::MockHttpServer::start();
        let xtts = XttsCloneProvider::new(&server.url());
        assert!(!xtts.is_available(), "a 404 is another server");
        let id = xtts
            .enroll(&recording(), AudioFormat::Pcm, "a", 16000)
            .unwrap();
        let fast = SynthesisOptions::default().with_speed(1.5);
        assert!(xtts.synthesize_cloned("hi", &id, &fast).is_err());
        assert!(xtts.enroll(b"ID3", AudioFormat::Mp3, "b", 16000).is_err());
        server.enqueue_text(200, "{\"error\":\"no model\"}");
        let options = SynthesisOptions::default();
        assert!(xtts.synthesize_cloned("hi", &id, &options).is_err());
    }

    #[test]
    fn samples_are_uploaded_as_the_file_they_are_said_to_be() {
        let server = crate::http_client::MockHttpServer::start();
        let labs = ElevenLabsCloneProvider::new("k").with_base_url(&server.url());
        server.enqueue_text(200, r#"{"voice_id":"v1"}"#);
        let id = labs
            .enroll(&recording(), AudioFormat::Pcm, "Ana", 16000)
            .unwrap();
        assert_eq!(id, "v1");
        let (_, _, body) = server.last_request().unwrap();
        assert!(body.contains("sample.wav") && body.contains("WAVEfmt "));
        server.enqueue_text(200, r#"{"voice_id":"v2"}"#);
        labs.enroll(b"ID3", AudioFormat::Mp3, "Ana", 0).unwrap();
        let (_, _, body) = server.last_request().unwrap();
        assert!(body.contains("sample.mp3") && !body.contains("audio/wav"));

        // An identifier is one step of the address, whatever it says.
        server.enqueue_text(200, "audio");
        let fast = SynthesisOptions::default().with_speed(1.1);
        let evil = "../voices/v1".to_string();
        labs.synthesize_cloned("hi", &evil, &fast).unwrap();
        let (_, path, body) = server.last_request().unwrap();
        assert_eq!(path, "/text-to-speech/..%2Fvoices%2Fv1");
        assert!(body.contains("\"speed\":1.1"), "{body}");
        let wav = SynthesisOptions::default().with_format(AudioFormat::Wav);
        assert!(labs.synthesize_cloned("hi", &id, &wav).is_err());
    }

    #[test]
    fn a_list_says_what_the_provider_says_and_no_more() {
        let server = crate::http_client::MockHttpServer::start();
        let labs = ElevenLabsCloneProvider::new("k").with_base_url(&server.url());
        let list = serde_json::json!({"voices": [
            {"voice_id": "a", "name": "Rachel", "category": "premade"},
            {"voice_id": "b", "name": "Ana", "category": "cloned", "created_at_unix": 1_700_000_000},
            {"voice_id": "c", "name": "Eva", "category": "cloned"},
        ]});
        server.enqueue_json(200, list);
        let voices = labs.list_cloned_voices().unwrap();
        let ids: Vec<_> = voices.iter().map(|v| v.voice_id.as_str()).collect();
        assert_eq!(ids, ["b", "c"]);
        assert_eq!(voices[0].created_at.timestamp(), 1_700_000_000);
        assert_eq!(voices[1].created_at.timestamp(), 0);
        assert!(voices
            .iter()
            .all(|v| v.quality_score == 0.0 && !v.consent_given));
        server.enqueue_text(200, "{}");
        assert!(labs.list_cloned_voices().is_err());
    }

    #[test]
    fn the_loudest_sample_can_be_assessed() {
        let bytes: Vec<u8> = [i16::MIN; 100]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        assess_enrollment_quality(&bytes, 16000);
    }

    #[test]
    fn test_elevenlabs_clone_provider_construction() {
        let provider = ElevenLabsCloneProvider::new("test_key");
        assert_eq!(
            provider.clone_provider_name(),
            "ElevenLabs Instant Voice Clone"
        );
        assert!(provider.is_available());

        let empty = ElevenLabsCloneProvider::new("");
        assert!(!empty.is_available());
    }

    #[test]
    fn test_base64_encode() {
        assert_eq!(base64_encode(b"Hello"), "SGVsbG8=");
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"ab"), "YWI=");
        assert_eq!(base64_encode(b"abc"), "YWJj");
    }
    // ------------------------------------------------------------------
    // Detras del puerto HTTP (N77): lo que cambia de comportamiento
    // ------------------------------------------------------------------

    /// Piper: el brazo `Err(StatusCode(400)) => true` desaparecio, y la
    /// pregunta sigue contestandose igual --- mejor, porque ya no hay que
    /// enumerar a mano los codigos que significan «esta vivo».
    #[test]
    fn test_piper_is_available_when_the_server_rejects_the_probe() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(400, "empty body");
        let piper = PiperTtsProvider::new(&server.url());
        assert!(
            piper.is_available(),
            "un 400 es el servidor contestando, o sea que esta"
        );
    }

    /// Y el caso separador: sin nadie escuchando, no esta. Sin este test,
    /// `is_available() { true }` pasaria el de arriba.
    #[test]
    fn test_piper_is_not_available_when_nobody_listens() {
        // Puerto 1: reservado, nada escucha ahi.
        let piper = PiperTtsProvider::new("http://127.0.0.1:1");
        assert!(!piper.is_available());
    }

    /// Coqui: esto **cambia** de resultado, y a mejor. Su API vive en
    /// `/api/tts`, asi que un `GET` a la raiz contesta 404 en un servidor que
    /// funciona --- y con `ureq` eso era `Err`, de modo que `is_available()`
    /// decia **false con el servidor en marcha**.
    #[test]
    fn test_coqui_is_available_even_though_the_root_path_is_a_404() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(404, "not found");
        let coqui = CoquiTtsProvider::new(&server.url());
        assert!(
            coqui.is_available(),
            "la API de Coqui esta en /api/tts; un 404 en la raiz no significa que no haya servidor"
        );
    }

    #[test]
    fn test_coqui_is_not_available_when_nobody_listens() {
        let coqui = CoquiTtsProvider::new("http://127.0.0.1:1");
        assert!(!coqui.is_available());
    }

    /// Un 500 no es un WAV. Antes `.call()?` lo convertia en `Err` sin que
    /// hubiera nada que decidir aqui; detras del puerto hay que decidirlo, y la
    /// decision es la misma --- con la ventaja de que el cuerpo del error llega
    /// al mensaje.
    #[test]
    fn test_piper_synthesize_does_not_return_the_error_body_as_audio() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(500, "model not loaded");
        let piper = PiperTtsProvider::new(&server.url());
        let err = piper
            .synthesize("hola", &SynthesisOptions::default())
            .expect_err("un 500 no es audio");
        let text = format!("{:#}", err);
        assert!(text.contains("500"), "err = {}", text);
        assert!(text.contains("model not loaded"), "err = {}", text);
    }

    /// La regla que mas facil era perder al migrar: un borrado que contesta 404
    /// y devuelve `Ok(())` es la peor clase de exito, porque el llamante cree
    /// que la voz ya no esta.
    #[test]
    fn test_deleting_a_cloned_voice_fails_loudly_on_a_404() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(404, "voice_not_found");
        let cloner = ElevenLabsCloneProvider::new("test-key").with_base_url(&server.url());
        let err = cloner
            .delete_cloned_voice(&"xyz".to_string())
            .expect_err("un 404 al borrar NO es un borrado");
        let text = format!("{:#}", err);
        assert!(text.contains("404"), "err = {}", text);
        assert!(text.contains("voice_not_found"), "err = {}", text);
    }

    /// Y el caso sano, que es el que separa al de arriba de «siempre falla».
    #[test]
    fn test_deleting_a_cloned_voice_succeeds_on_a_200() {
        let server = crate::http_client::MockHttpServer::start();
        server.enqueue_text(200, "{}");
        let cloner = ElevenLabsCloneProvider::new("test-key").with_base_url(&server.url());
        cloner
            .delete_cloned_voice(&"xyz".to_string())
            .expect("un 200 si es un borrado");
        let (method, path, _) = server.last_request().expect("llego la peticion");
        assert_eq!(method, "DELETE");
        assert!(path.contains("/voices/xyz"), "path = {}", path);
    }

    #[test]
    fn what_the_butler_suggests_can_be_created() {
        for name in ["openai+local", "piper", "coqui"] {
            assert!(create_speech_provider(name).is_ok(), "{name}");
        }
        // With no key they fail for that, and not because nobody knows them.
        for name in ["openai", "openai-expressive", "elevenlabs", "google"] {
            if let Err(e) = create_speech_provider(name) {
                assert!(!e.to_string().contains("Unknown"), "{name}: {e}");
            }
        }
    }

    #[test]
    fn what_elevenlabs_does_not_give_is_an_error() {
        let ask = |format, speed, rate| {
            ElevenLabsProvider::output(
                &SynthesisOptions::default()
                    .with_format(format)
                    .with_speed(speed)
                    .with_sample_rate(rate),
            )
        };
        assert_eq!(ask(AudioFormat::Mp3, 1.0, None).unwrap().0, "mp3_44100_128");
        let pcm = ask(AudioFormat::Pcm, 1.1, Some(16_000)).unwrap();
        assert_eq!(pcm, ("pcm_16000".to_string(), 16_000));
        for (format, speed, rate) in [
            (AudioFormat::Flac, 1.0, None),
            (AudioFormat::Mp3, 2.0, None),
            (AudioFormat::Mp3, 1.0, Some(8_000)),
        ] {
            assert!(
                ask(format.clone(), speed, rate).is_err(),
                "{format:?} {speed} {rate:?}"
            );
        }
        let coqui = CoquiTtsProvider::new("http://127.0.0.1:1");
        let fast = SynthesisOptions::default().with_speed(1.5);
        let refused = coqui.synthesize("hola", &fast).unwrap_err().to_string();
        assert!(refused.contains("no speed"), "{refused}");
    }

    #[test]
    fn a_wav_is_read_at_its_own_rate_and_with_its_channels() {
        // One second at 48 kHz: the left channel at a half, the right one silent.
        let mut stereo = Vec::new();
        for _ in 0..48_000 {
            stereo.extend_from_slice(&16_384i16.to_le_bytes());
            stereo.extend_from_slice(&0i16.to_le_bytes());
        }
        let mut wav = wav_of_pcm16(&stereo, 48_000);
        wav[22] = 2;
        // A chunk before the data, with an odd size and the word inside.
        let extra = [&b"LIST"[..], &5u32.to_le_bytes(), b"data!", b"\0"].concat();
        wav.splice(36..36, extra);
        let (rate, samples) = samples_of_wav(&wav).unwrap();
        assert_eq!((rate, samples.len()), (48_000, 48_000));
        assert_eq!(samples[7], 0.25);
        let slower = at_16_khz(&samples, rate);
        assert_eq!(slower.len(), 16_000);
        assert!(slower.iter().all(|s| (s - 0.25).abs() < 1e-6));
        assert_eq!(at_16_khz(&[0.0, 1.0], 8_000), [0.0, 0.5, 1.0, 1.0]);

        // 8 bits read as 16 is noise.
        let mut bytes = wav_of_pcm16(&[0; 8], 16_000);
        bytes[34] = 8;
        assert!(samples_of_wav(&bytes).is_err());
        assert!(samples_of_wav(b"RIFF").is_err());
    }
}
