//! Image & Video Generation providers and pipelines.
//!
//! Implements v5 roadmap Phase 4 (items 4.1, 4.2, 4.3):
//! - 4.1: Image generation providers (OpenAI, Stable Diffusion, Flux, Replicate, Local)
//! - 4.2: Image editing (inpaint, outpaint, style transfer, upscale, etc.)
//! - 4.3: Video generation providers (Runway, Replicate; OpenAI closed Sora)
//!
//! Written from the documentation of each service (read on 2027-01-01) and tested
//! against a simulated server. None has been tried against the real service.
//!
//! Feature-gated behind the `media-generation` feature flag. The outer `#[cfg]`
//! guard ensures this entire module compiles away when the feature is not enabled.

#[cfg(feature = "media-generation")]
mod inner {
    use std::collections::HashMap;
    use std::fmt;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::error::{AiError, MediaGenerationError};
    use crate::http_client::{HttpClient, HttpMethod, HttpRequest, UreqClient};

    // -- SSRF protection helper --------------------------------------------------

    /// Check whether a URL is safe to fetch (i.e. not pointing at private/internal
    /// addresses).  Used before downloading images from API-provided URLs to
    /// prevent server-side request forgery.
    fn is_safe_url(url: &str) -> bool {
        match crate::ssrf::extract_host(url) {
            Some(host) => {
                if crate::ssrf::is_internal_hostname(host) {
                    return false;
                }
                // A literal or encoded IP (decimal/hex/octal, bracketed or
                // IPv4-mapped IPv6) in a blocked range is unsafe. A plain
                // hostname cannot be classified here without DNS, so allow it.
                !crate::ssrf::parse_host_ip(host).is_some_and(|ip| crate::ssrf::is_blocked_ip(&ip))
            }
            None => true,
        }
    }

    // -- What every provider does with an answer ---------------------------------

    fn failed(provider: &str, reason: String) -> AiError {
        let provider = provider.to_string();
        MediaGenerationError::GenerationFailed { provider, reason }.into()
    }

    /// Asks a provider for its JSON. A refusal is told apart by its status, and
    /// keeps the reason the provider gives.
    fn ask(
        client: &dyn HttpClient,
        request: HttpRequest,
        provider: &str,
    ) -> Result<serde_json::Value, AiError> {
        // An image comes inside of the JSON, a third bigger than it is.
        let request = request.max_body_bytes(100_000_000);
        let response = client
            .send(&request)
            .map_err(|e| failed(provider, format!("transport error: {e:#}")))?;
        if response.is_success() {
            let json = response.json();
            return json.map_err(|e| failed(provider, format!("failed to parse response: {e:#}")));
        }

        let text = String::from_utf8_lossy(&response.body).into_owned();
        let json: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        let said = [
            &json["error"]["message"],
            &json["error"],
            &json["message"],
            &json["detail"],
            &json["errors"][0],
        ];
        let reason = said.into_iter().find_map(|said| said.as_str());
        let reason = reason.map_or(text, String::from);
        let code = response.status;
        Err(match code {
            403 if json["name"] == "content_moderation" => {
                MediaGenerationError::ContentPolicyViolation { reason }.into()
            }
            402 | 410 => MediaGenerationError::ProviderUnavailable {
                provider: provider.to_string(),
                reason: format!("HTTP {code}: {reason}"),
            }
            .into(),
            401 | 403 => MediaGenerationError::ProviderUnavailable {
                provider: provider.to_string(),
                reason: format!("authentication failed (HTTP {code}): {reason}"),
            }
            .into(),
            429 => failed(provider, format!("rate limited (HTTP 429): {reason}")),
            400 => {
                let lower = format!("{} {}", json["error"]["code"], reason).to_lowercase();
                let policy = ["content_policy", "moderation", "safety"];
                if policy.iter().any(|word| lower.contains(word)) {
                    MediaGenerationError::ContentPolicyViolation { reason }.into()
                } else {
                    MediaGenerationError::InvalidParams {
                        param: "request".to_string(),
                        reason: format!("bad request (HTTP 400): {reason}"),
                    }
                    .into()
                }
            }
            _ => failed(provider, format!("HTTP {code}: {reason}")),
        })
    }

    /// Brings a file from the address a provider gave, unless it is, or
    /// redirects to, an internal one. More than 500 MB is an error, and not the
    /// first 500 of them. The key goes only where the caller says it may.
    fn fetch_file(
        client: &dyn HttpClient,
        url: &str,
        provider: &str,
        key: Option<&str>,
    ) -> Result<Vec<u8>, AiError> {
        let check = |url: &str| match is_safe_url(url) {
            true => Ok(()),
            false => Err(anyhow::anyhow!(
                "SSRF blocked: the address is private or internal"
            )),
        };
        let mut request = HttpRequest::get(url)
            .timeout(std::time::Duration::from_secs(300))
            .max_body_bytes(500_000_000);
        if let Some(key) = key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        crate::ssrf::send_checked(client, request, &check)
            .and_then(|response| response.error_for_status().map(|()| response.body))
            .map_err(|e| failed(provider, format!("failed to download the file: {e:#}")))
    }

    /// The key, when the address is one of Replicate's own. A model's answer is
    /// text that the model wrote: it may name any other server.
    fn replicate_key<'a>(url: &str, key: &'a str) -> Option<&'a str> {
        let host = crate::ssrf::extract_host(url).filter(|_| url.starts_with("https://"))?;
        (host == "replicate.delivery" || host.ends_with(".replicate.delivery")).then_some(key)
    }

    // -- Base64 decode helper (no external crate dependency) -------------------

    /// Decode a base64-encoded string into raw bytes.
    /// Supports standard base64 alphabet (RFC 4648) with optional padding.
    fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
        const TABLE: [u8; 256] = {
            let mut t = [0xFFu8; 256];
            let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut i = 0;
            while i < 64 {
                t[alphabet[i] as usize] = i as u8;
                i += 1;
            }
            t
        };

        let bytes: Vec<u8> = input
            .bytes()
            .filter(|b| *b != b'\n' && *b != b'\r' && *b != b' ')
            .collect();
        let len = bytes.len();
        if len == 0 {
            return Ok(Vec::new());
        }

        // Strip padding
        let pad_count = bytes.iter().rev().take_while(|&&b| b == b'=').count();
        let data_len = len - pad_count;

        let mut output = Vec::with_capacity(data_len * 3 / 4);
        let mut buf: u32 = 0;
        let mut bits: u32 = 0;

        for &b in &bytes[..data_len] {
            let val = TABLE[b as usize];
            if val == 0xFF {
                return Err(format!("invalid base64 character: 0x{:02X}", b));
            }
            buf = (buf << 6) | val as u32;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                output.push((buf >> bits) as u8);
                buf &= (1 << bits) - 1;
            }
        }

        Ok(output)
    }

    // -- What every provider checks before it asks -------------------------------

    fn invalid(param: &str, reason: impl Into<String>) -> AiError {
        MediaGenerationError::InvalidParams {
            param: param.to_string(),
            reason: reason.into(),
        }
        .into()
    }

    /// There is something to ask for, and a key to ask with.
    fn ready(provider: &str, key: &str, prompt: &str) -> Result<(), AiError> {
        if prompt.is_empty() {
            return Err(invalid("prompt", "prompt cannot be empty"));
        }
        if key.is_empty() {
            return Err(MediaGenerationError::ProviderUnavailable {
                provider: provider.to_string(),
                reason: "no API key configured".to_string(),
            }
            .into());
        }
        Ok(())
    }

    /// A setting that the service has no place for is an error: a picture made
    /// without it would look as if it had been made with it.
    fn refuse(provider: &str, settings: &[(&str, bool)]) -> Result<(), AiError> {
        match settings.iter().find(|(_, set)| *set) {
            Some((name, _)) => Err(invalid(name, format!("{provider} has no such setting"))),
            None => Ok(()),
        }
    }

    /// `generate_image` gives one image. Asking the service for more would pay
    /// for images that nobody sees.
    fn one_image(config: &ImageGenConfig) -> Result<(), AiError> {
        match config.num_images {
            1 => Ok(()),
            n => Err(invalid(
                "num_images",
                format!("one image comes back for each call: ask {n} times"),
            )),
        }
    }

    /// The prompt with what the service only takes in words.
    fn in_words(prompt: &str, style: Option<&dyn fmt::Display>, avoid: Option<&str>) -> String {
        let mut prompt = prompt.to_string();
        if let Some(style) = style {
            prompt.push_str(&format!("\n\nStyle: {style}."));
        }
        if let Some(avoid) = avoid {
            prompt.push_str(&format!("\n\nAvoid: {avoid}."));
        }
        prompt
    }

    // -- What every provider does with a picture ----------------------------------

    /// What a picture is, by its first bytes.
    fn format_of(bytes: &[u8]) -> Option<ImageFormat> {
        use crate::document_parsing::{ImageExtractor, ImageFormat as Seen};
        if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP".as_slice()) {
            return Some(ImageFormat::WebP);
        }
        match ImageExtractor::detect_format(bytes)? {
            Seen::Png => Some(ImageFormat::Png),
            Seen::Jpeg => Some(ImageFormat::Jpeg),
            _ => None,
        }
    }

    fn mime_of(bytes: &[u8]) -> Result<&'static str, AiError> {
        match format_of(bytes) {
            Some(ImageFormat::Png) => Ok("image/png"),
            Some(ImageFormat::Jpeg) => Ok("image/jpeg"),
            Some(ImageFormat::WebP) => Ok("image/webp"),
            _ => Err(invalid("image", "it is not a PNG, a JPEG or a WebP")),
        }
    }

    fn data_url(image: &[u8]) -> Result<String, AiError> {
        let mime = mime_of(image)?;
        let base64 = crate::data_source_client::base64_encode(image);
        Ok(format!("data:{mime};base64,{base64}"))
    }

    /// The picture that came, with the format and the size that it has. Where
    /// its bytes do not say, with what was asked for.
    fn picture(
        bytes: Vec<u8>,
        asked: (u32, u32),
        seed: Option<u64>,
        started: std::time::Instant,
    ) -> GeneratedImage {
        use crate::document_parsing::ImageExtractor;
        let format = format_of(&bytes);
        let size = match format {
            Some(ImageFormat::Png) => ImageExtractor::read_png_dimensions(&bytes),
            Some(ImageFormat::Jpeg) => ImageExtractor::read_jpeg_dimensions(&bytes),
            _ => None,
        };
        let (width, height) = size.unwrap_or(asked);
        GeneratedImage {
            bytes,
            format: format.unwrap_or(ImageFormat::Png),
            width,
            height,
            revised_prompt: None,
            seed,
            generation_time_ms: started.elapsed().as_millis() as u64,
        }
    }

    /// The picture that comes as text inside of an answer.
    fn decoded(provider: &str, base64: &serde_json::Value) -> Result<Vec<u8>, AiError> {
        let base64 = base64
            .as_str()
            .ok_or_else(|| failed(provider, "no image in the answer".to_string()))?;
        base64_decode(base64).map_err(|e| failed(provider, format!("base64 decode failed: {e}")))
    }

    /// The address of a file that the service made, which is either the answer
    /// or the first of several.
    fn first_address<'a>(
        provider: &str,
        output: &'a serde_json::Value,
    ) -> Result<&'a str, AiError> {
        output
            .as_str()
            .or_else(|| output[0].as_str())
            .ok_or_else(|| failed(provider, "no file in the answer".to_string()))
    }

    /// A form with files, as `multipart/form-data`.
    fn form(
        request: HttpRequest,
        fields: &[(&str, String)],
        files: &[(&str, &[u8])],
    ) -> Result<HttpRequest, AiError> {
        let boundary = uuid::Uuid::new_v4().simple().to_string();
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                )
                .bytes(),
            );
        }
        for (name, bytes) in files {
            let mime = mime_of(bytes)?;
            let file = mime.replace('/', ".");
            body.extend(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; \
                     filename=\"{file}\"\r\nContent-Type: {mime}\r\n\r\n"
                )
                .bytes(),
            );
            body.extend_from_slice(bytes);
            body.extend(b"\r\n");
        }
        body.extend(format!("--{boundary}--\r\n").bytes());
        let content_type = format!("multipart/form-data; boundary={boundary}");
        Ok(request.header("Content-Type", content_type).body(body))
    }

    /// Asks `look` until it has an answer, `attempts` times at most.
    fn wait_for<T>(
        job: &str,
        attempts: u32,
        interval_ms: u64,
        mut look: impl FnMut() -> Result<Option<T>, AiError>,
    ) -> Result<T, AiError> {
        for attempt in 0..attempts {
            if attempt > 0 {
                std::thread::sleep(std::time::Duration::from_millis(interval_ms));
            }
            if let Some(answer) = look()? {
                return Ok(answer);
            }
        }
        Err(MediaGenerationError::JobTimeout {
            job_id: job.to_string(),
            timeout_secs: u64::from(attempts) * interval_ms / 1000,
        }
        .into())
    }

    // ========================================================================
    // 4.1 — Image Generation Providers
    // ========================================================================

    // --- Enums --------------------------------------------------------------

    /// Style preset for image generation.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum ImageStyle {
        Natural,
        Vivid,
        Artistic,
        Photorealistic,
        Anime,
        Digital,
    }

    impl fmt::Display for ImageStyle {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                ImageStyle::Natural => write!(f, "natural"),
                ImageStyle::Vivid => write!(f, "vivid"),
                ImageStyle::Artistic => write!(f, "artistic"),
                ImageStyle::Photorealistic => write!(f, "photorealistic"),
                ImageStyle::Anime => write!(f, "anime"),
                ImageStyle::Digital => write!(f, "digital"),
            }
        }
    }

    /// Quality level for generated images.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum ImageQuality {
        Draft,
        Standard,
        HD,
        UltraHD,
    }

    impl fmt::Display for ImageQuality {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                ImageQuality::Draft => write!(f, "draft"),
                ImageQuality::Standard => write!(f, "standard"),
                ImageQuality::HD => write!(f, "hd"),
                ImageQuality::UltraHD => write!(f, "ultra_hd"),
            }
        }
    }

    /// Output image format.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum ImageFormat {
        Png,
        Jpeg,
        WebP,
        Svg,
    }

    impl fmt::Display for ImageFormat {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                ImageFormat::Png => write!(f, "png"),
                ImageFormat::Jpeg => write!(f, "jpeg"),
                ImageFormat::WebP => write!(f, "webp"),
                ImageFormat::Svg => write!(f, "svg"),
            }
        }
    }

    // --- Config & result structs --------------------------------------------

    /// Configuration for an image generation request.
    #[non_exhaustive]
    #[derive(Debug, Clone)]
    pub struct ImageGenConfig {
        /// Output width in pixels.
        pub width: u32,
        /// Output height in pixels.
        pub height: u32,
        /// Optional style preset.
        pub style: Option<ImageStyle>,
        /// Quality level.
        pub quality: ImageQuality,
        /// Number of images to generate.
        pub num_images: u32,
        /// Negative prompt (things to avoid).
        pub negative_prompt: Option<String>,
        /// Deterministic seed.
        pub seed: Option<u64>,
        /// Classifier-free guidance scale.
        pub guidance_scale: Option<f32>,
    }

    impl Default for ImageGenConfig {
        fn default() -> Self {
            Self {
                width: 1024,
                height: 1024,
                style: None,
                quality: ImageQuality::Standard,
                num_images: 1,
                negative_prompt: None,
                seed: None,
                guidance_scale: None,
            }
        }
    }

    impl ImageGenConfig {
        /// Chainable setters (the struct is `#[non_exhaustive]`, so start from
        /// [`default`](Default::default) and chain).
        pub fn with_width(mut self, v: u32) -> Self {
            self.width = v;
            self
        }

        pub fn with_height(mut self, v: u32) -> Self {
            self.height = v;
            self
        }

        pub fn with_style(mut self, v: Option<ImageStyle>) -> Self {
            self.style = v;
            self
        }

        pub fn with_quality(mut self, v: ImageQuality) -> Self {
            self.quality = v;
            self
        }

        pub fn with_num_images(mut self, v: u32) -> Self {
            self.num_images = v;
            self
        }

        pub fn with_negative_prompt(mut self, v: Option<String>) -> Self {
            self.negative_prompt = v;
            self
        }

        pub fn with_seed(mut self, v: Option<u64>) -> Self {
            self.seed = v;
            self
        }

        pub fn with_guidance_scale(mut self, v: Option<f32>) -> Self {
            self.guidance_scale = v;
            self
        }
    }

    impl ImageGenConfig {
        /// Validate the configuration, returning an error for invalid params.
        pub fn validate(&self) -> Result<(), AiError> {
            if self.width == 0 {
                return Err(MediaGenerationError::InvalidParams {
                    param: "width".to_string(),
                    reason: "width must be greater than 0".to_string(),
                }
                .into());
            }
            if self.height == 0 {
                return Err(MediaGenerationError::InvalidParams {
                    param: "height".to_string(),
                    reason: "height must be greater than 0".to_string(),
                }
                .into());
            }
            if self.width > 8192 {
                return Err(MediaGenerationError::InvalidParams {
                    param: "width".to_string(),
                    reason: format!("width {} exceeds maximum 8192", self.width),
                }
                .into());
            }
            if self.height > 8192 {
                return Err(MediaGenerationError::InvalidParams {
                    param: "height".to_string(),
                    reason: format!("height {} exceeds maximum 8192", self.height),
                }
                .into());
            }
            if self.num_images == 0 {
                return Err(MediaGenerationError::InvalidParams {
                    param: "num_images".to_string(),
                    reason: "num_images must be at least 1".to_string(),
                }
                .into());
            }
            if self.num_images > 10 {
                return Err(MediaGenerationError::InvalidParams {
                    param: "num_images".to_string(),
                    reason: format!("num_images {} exceeds maximum 10", self.num_images),
                }
                .into());
            }
            if let Some(gs) = self.guidance_scale {
                if gs < 0.0 || gs > 50.0 {
                    return Err(MediaGenerationError::InvalidParams {
                        param: "guidance_scale".to_string(),
                        reason: format!("guidance_scale {} out of range [0.0, 50.0]", gs),
                    }
                    .into());
                }
            }
            Ok(())
        }
    }

    /// A successfully generated image.
    #[derive(Debug, Clone)]
    pub struct GeneratedImage {
        /// Raw image bytes.
        pub bytes: Vec<u8>,
        /// Output format.
        pub format: ImageFormat,
        /// Actual output width.
        pub width: u32,
        /// Actual output height.
        pub height: u32,
        /// Provider may revise the prompt for safety or quality.
        pub revised_prompt: Option<String>,
        /// Seed used for generation (for reproducibility).
        pub seed: Option<u64>,
        /// Time taken to generate, in milliseconds.
        pub generation_time_ms: u64,
    }

    // --- Traits -------------------------------------------------------------

    /// Trait for image generation providers.
    pub trait ImageGenerationProvider: Send + Sync {
        /// Generate one or more images from a text prompt.
        fn generate_image(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError>;

        /// Human-readable provider name.
        fn provider_name(&self) -> &str;

        /// List of image formats this provider supports.
        fn supported_formats(&self) -> Vec<ImageFormat>;
    }

    // --- Concrete providers -------------------------------------------------

    /// OpenAI image generation, with its GPT Image models. `dall-e-2` and
    /// `dall-e-3` are gone: OpenAI closed them on 2026-05-12.
    #[derive(Debug, Clone)]
    pub struct OpenAiImageProvider {
        pub api_key: String,
        pub model: String,
        pub endpoint: String,
    }

    /// What `GeneratedImage` is made of, from an answer of OpenAI.
    fn from_openai(
        client: &dyn HttpClient,
        provider: &str,
        answer: &serde_json::Value,
        asked: (u32, u32),
        started: std::time::Instant,
    ) -> Result<GeneratedImage, AiError> {
        let data = &answer["data"][0];
        let bytes = match data["url"].as_str() {
            Some(url) if data["b64_json"].is_null() => fetch_file(client, url, provider, None)?,
            _ => decoded(provider, &data["b64_json"])?,
        };
        let mut image = picture(bytes, asked, None, started);
        image.revised_prompt = data["revised_prompt"].as_str().map(String::from);
        Ok(image)
    }

    impl OpenAiImageProvider {
        /// Create a new OpenAI image provider with the given API key.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model: "gpt-image-2.6-sunburst".to_string(),
                endpoint: "https://api.openai.com/v1/images/generations".to_string(),
            }
        }

        /// Set the model (builder pattern).
        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model = model.into();
            self
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }
    }

    impl ImageGenerationProvider for OpenAiImageProvider {
        /// The style and the negative prompt go in words, because the service
        /// has no field for them. A seed or a guidance scale is an error.
        fn generate_image(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, &self.api_key, prompt)?;
            one_image(config)?;
            refuse(
                name,
                &[
                    ("seed", config.seed.is_some()),
                    ("guidance_scale", config.guidance_scale.is_some()),
                ],
            )?;
            let started = std::time::Instant::now();
            let quality = match &config.quality {
                ImageQuality::Draft => "low",
                ImageQuality::Standard => "medium",
                ImageQuality::HD => "high",
                ImageQuality::UltraHD => "max",
            };
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let body = serde_json::json!({
                "model": self.model,
                "prompt": in_words(prompt, style, config.negative_prompt.as_deref()),
                "n": 1,
                "size": format!("{}x{}", config.width, config.height),
                "quality": quality,
                "output_format": "png",
            });
            let request = HttpRequest::post_json(&self.endpoint, &body)
                .map_err(|e| failed(name, e.to_string()))?
                .header("Authorization", format!("Bearer {}", self.api_key))
                .timeout(std::time::Duration::from_secs(300));
            let answer = ask(&UreqClient, request, name)?;
            let asked = (config.width, config.height);
            from_openai(&UreqClient, name, &answer, asked, started)
        }

        fn provider_name(&self) -> &str {
            "openai"
        }

        fn supported_formats(&self) -> Vec<ImageFormat> {
            vec![ImageFormat::Png]
        }
    }

    /// Stable Diffusion image generation provider (Stability AI REST API).
    #[derive(Debug, Clone)]
    pub struct StableDiffusionProvider {
        pub api_key: String,
        pub model: String,
        pub endpoint: String,
    }

    impl StableDiffusionProvider {
        /// Create a new Stable Diffusion provider with the given API key.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model: "stable-diffusion-xl-1024-v1-0".to_string(),
                endpoint: "https://api.stability.ai/v1/generation".to_string(),
            }
        }

        /// Set the model (builder pattern).
        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model = model.into();
            self
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }
    }

    impl ImageGenerationProvider for StableDiffusionProvider {
        /// The style goes in words, and a quality is an error.
        fn generate_image(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, &self.api_key, prompt)?;
            one_image(config)?;
            refuse(
                name,
                &[("quality", config.quality != ImageQuality::Standard)],
            )?;
            let started = std::time::Instant::now();
            let url = format!("{}/{}/text-to-image", self.endpoint, self.model);
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let mut prompts = vec![serde_json::json!({
                "text": in_words(prompt, style, None),
                "weight": 1.0,
            })];
            if let Some(avoid) = &config.negative_prompt {
                prompts.push(serde_json::json!({ "text": avoid, "weight": -1.0 }));
            }
            let mut body = serde_json::json!({
                "text_prompts": prompts,
                "cfg_scale": config.guidance_scale.unwrap_or(7.0),
                "width": config.width,
                "height": config.height,
                "samples": 1,
                "steps": 30,
            });
            if let Some(seed) = config.seed {
                body["seed"] = seed.into();
            }

            let request = HttpRequest::post_json(&url, &body)
                .map_err(|e| failed(self.provider_name(), e.to_string()))?
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("Accept", "application/json")
                .timeout(std::time::Duration::from_secs(120));
            let json = ask(&UreqClient, request, self.provider_name())?;

            let artifact = &json["artifacts"][0];
            if artifact["finishReason"] == "CONTENT_FILTERED" {
                let reason = "content was filtered by Stability AI safety system".to_string();
                return Err(MediaGenerationError::ContentPolicyViolation { reason }.into());
            }
            let bytes = decoded(name, &artifact["base64"])?;
            let seed = artifact["seed"].as_u64().or(config.seed);
            Ok(picture(bytes, (config.width, config.height), seed, started))
        }

        fn provider_name(&self) -> &str {
            "stable-diffusion"
        }

        fn supported_formats(&self) -> Vec<ImageFormat> {
            vec![ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP]
        }
    }

    /// Flux image generation provider (Black Forest Labs).
    ///
    /// The service takes the request, gives an address to ask at, and keeps the
    /// image for ten minutes.
    #[derive(Debug, Clone)]
    pub struct FluxProvider {
        pub api_key: String,
        pub model: String,
        /// The address that the name of the model is added to.
        pub endpoint: String,
        /// How many times it asks whether the image is ready.
        pub max_poll_attempts: u32,
        /// The wait between two of those questions, in milliseconds.
        pub poll_interval_ms: u64,
    }

    impl FluxProvider {
        /// Create a new Flux provider with the given API key.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model: "flux-2-pro".to_string(),
                endpoint: "https://api.bfl.ai/v1".to_string(),
                max_poll_attempts: 240,
                poll_interval_ms: 500,
            }
        }

        /// Set the model (builder pattern).
        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model = model.into();
            self
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }

        fn generate_with(
            &self,
            client: &dyn HttpClient,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, &self.api_key, prompt)?;
            one_image(config)?;
            // Only `flux-dev` documents a guidance scale.
            let guided = self.model == "flux-dev";
            refuse(
                name,
                &[
                    ("negative_prompt", config.negative_prompt.is_some()),
                    ("quality", config.quality != ImageQuality::Standard),
                    ("guidance_scale", config.guidance_scale.is_some() && !guided),
                ],
            )?;
            let started = std::time::Instant::now();
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let mut body = serde_json::json!({
                "prompt": in_words(prompt, style, None),
                "width": config.width,
                "height": config.height,
                "output_format": "png",
            });
            if let Some(seed) = config.seed {
                body["seed"] = seed.into();
            }
            if let Some(guidance) = config.guidance_scale {
                body["guidance"] = guidance.into();
            }
            let url = format!("{}/{}", self.endpoint, self.model);
            let request = HttpRequest::post_json(url, &body)
                .map_err(|e| failed(name, e.to_string()))?
                .header("x-key", &self.api_key);
            let job = ask(client, request, name)?;
            // The address is another server of theirs, the one that has the job.
            let address = job["polling_url"]
                .as_str()
                .ok_or_else(|| failed(name, "no address to ask at in the answer".to_string()))?;
            if !is_safe_url(address) {
                return Err(failed(
                    name,
                    "the address to ask at is internal".to_string(),
                ));
            }
            let result = wait_for(
                address,
                self.max_poll_attempts,
                self.poll_interval_ms,
                || {
                    let request = HttpRequest::get(address)
                        .header("x-key", &self.api_key)
                        .max_redirects(0);
                    let answer = ask(client, request, name)?;
                    match answer["status"].as_str().unwrap_or_default() {
                        "Ready" => Ok(Some(answer["result"].clone())),
                        "Pending" | "Reasoning" | "Generating" => Ok(None),
                        status if status.contains("Moderated") => {
                            let reason = status.to_string();
                            Err(MediaGenerationError::ContentPolicyViolation { reason }.into())
                        }
                        status => Err(failed(name, format!("the job ended as '{status}'"))),
                    }
                },
            )?;
            let bytes = fetch_file(client, first_address(name, &result["sample"])?, name, None)?;
            let asked = (config.width, config.height);
            Ok(picture(bytes, asked, config.seed, started))
        }
    }

    impl ImageGenerationProvider for FluxProvider {
        /// The style goes in words. A negative prompt, a quality and, except in
        /// `flux-dev`, a guidance scale are errors: the service has none.
        fn generate_image(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            self.generate_with(&UreqClient, prompt, config)
        }

        fn provider_name(&self) -> &str {
            "flux"
        }

        fn supported_formats(&self) -> Vec<ImageFormat> {
            vec![ImageFormat::Png]
        }
    }

    /// Local diffusion provider: the HTTP API of AUTOMATIC1111, which SD.Next
    /// and Forge keep (`/sdapi/v1/txt2img`). ComfyUI takes a whole workflow
    /// instead, and this does not speak that.
    #[derive(Debug, Clone)]
    pub struct LocalDiffusionProvider {
        pub base_url: String,
    }

    impl LocalDiffusionProvider {
        /// Create a new local diffusion provider pointing at the given base URL.
        pub fn new(base_url: impl Into<String>) -> Self {
            Self {
                base_url: base_url.into(),
            }
        }
    }

    impl ImageGenerationProvider for LocalDiffusionProvider {
        /// The model is the one the server has loaded. The style goes in words,
        /// and a quality is an error.
        fn generate_image(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, "no key needed", prompt)?;
            one_image(config)?;
            refuse(
                name,
                &[("quality", config.quality != ImageQuality::Standard)],
            )?;
            let started = std::time::Instant::now();
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let mut body = serde_json::json!({
                "prompt": in_words(prompt, style, None),
                "width": config.width,
                "height": config.height,
            });
            if let Some(avoid) = &config.negative_prompt {
                body["negative_prompt"] = avoid.as_str().into();
            }
            if let Some(seed) = config.seed {
                body["seed"] = seed.into();
            }
            if let Some(guidance) = config.guidance_scale {
                body["cfg_scale"] = guidance.into();
            }
            let base = self.base_url.trim_end_matches('/');
            let request = HttpRequest::post_json(format!("{base}/sdapi/v1/txt2img"), &body)
                .map_err(|e| failed(name, e.to_string()))?
                .timeout(std::time::Duration::from_secs(600));
            let answer = ask(&UreqClient, request, name)?;
            let bytes = decoded(name, &answer["images"][0])?;
            let asked = (config.width, config.height);
            Ok(picture(bytes, asked, config.seed, started))
        }

        fn provider_name(&self) -> &str {
            "local-diffusion"
        }

        fn supported_formats(&self) -> Vec<ImageFormat> {
            vec![ImageFormat::Png]
        }
    }

    /// Replicate image generation provider (supports any Replicate-hosted model).
    ///
    /// Replicate uses an async prediction API:
    /// 1. POST to create a prediction
    /// 2. Poll GET until status is "succeeded" or "failed"
    /// 3. Download the output image from the result URL
    #[derive(Debug, Clone)]
    pub struct ReplicateProvider {
        pub api_token: String,
        pub model_version: String,
        pub endpoint: String,
        /// Maximum number of poll attempts before timing out.
        pub max_poll_attempts: u32,
        /// Delay between poll attempts in milliseconds.
        pub poll_interval_ms: u64,
    }

    impl ReplicateProvider {
        /// Create a new Replicate image provider.
        ///
        /// `model_version` should be the full version ID, e.g.
        /// `"stability-ai/sdxl:version_hash"`.
        pub fn new(api_token: impl Into<String>, model_version: impl Into<String>) -> Self {
            Self {
                api_token: api_token.into(),
                model_version: model_version.into(),
                endpoint: "https://api.replicate.com/v1/predictions".to_string(),
                max_poll_attempts: 60,
                poll_interval_ms: 2000,
            }
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }

        /// Set maximum poll attempts (builder pattern).
        pub fn with_max_poll_attempts(mut self, max: u32) -> Self {
            self.max_poll_attempts = max;
            self
        }

        /// Set poll interval in milliseconds (builder pattern).
        pub fn with_poll_interval_ms(mut self, ms: u64) -> Self {
            self.poll_interval_ms = ms;
            self
        }

        /// Create a prediction on Replicate. Returns the prediction JSON.
        fn create_prediction(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<serde_json::Value, AiError> {
            let mut input = serde_json::json!({
                "prompt": prompt,
                "width": config.width,
                "height": config.height
            });

            if let Some(neg) = &config.negative_prompt {
                input["negative_prompt"] = serde_json::json!(neg);
            }
            if let Some(gs) = config.guidance_scale {
                input["guidance_scale"] = serde_json::json!(gs);
            }
            if let Some(seed) = config.seed {
                input["seed"] = serde_json::json!(seed);
            }

            let body = serde_json::json!({
                "version": self.model_version,
                "input": input
            });

            let request = HttpRequest::post_json(&self.endpoint, &body)
                .map_err(|e| failed(self.provider_name(), e.to_string()))?
                .header("Authorization", format!("Bearer {}", self.api_token));
            ask(&UreqClient, request, self.provider_name())
        }

        /// Poll the prediction until it reaches a terminal state.
        fn poll_prediction(&self, prediction_url: &str) -> Result<serde_json::Value, AiError> {
            wait_for(
                prediction_url,
                self.max_poll_attempts,
                self.poll_interval_ms,
                || {
                    let request = HttpRequest::get(prediction_url)
                        .header("Authorization", format!("Bearer {}", self.api_token));
                    let json = ask(&UreqClient, request, self.provider_name())?;
                    match json["status"].as_str().unwrap_or("") {
                        "succeeded" => Ok(Some(json)),
                        status @ ("failed" | "canceled") => {
                            let said = json["error"].as_str().unwrap_or("unknown error");
                            let reason = format!("prediction {status}: {said}");
                            Err(failed(self.provider_name(), reason))
                        }
                        // "starting", "processing": not yet.
                        _ => Ok(None),
                    }
                },
            )
        }
    }

    impl ImageGenerationProvider for ReplicateProvider {
        /// The style goes in words, and a quality is an error.
        fn generate_image(
            &self,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, &self.api_token, prompt)?;
            one_image(config)?;
            refuse(
                name,
                &[("quality", config.quality != ImageQuality::Standard)],
            )?;
            let started = std::time::Instant::now();
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let prediction = self.create_prediction(&in_words(prompt, style, None), config)?;
            let address = match (&prediction["urls"]["get"], &prediction["id"]) {
                (serde_json::Value::String(url), _) => url.clone(),
                (_, serde_json::Value::String(id)) => format!("{}/{id}", self.endpoint),
                _ => {
                    let reason = "no polling URL in prediction response";
                    return Err(failed(name, reason.to_string()));
                }
            };
            let result = self.poll_prediction(&address)?;
            let url = first_address(name, &result["output"])?;
            let key = replicate_key(url, &self.api_token);
            let bytes = fetch_file(&UreqClient, url, name, key)?;
            let asked = (config.width, config.height);
            Ok(picture(bytes, asked, config.seed, started))
        }

        fn provider_name(&self) -> &str {
            "replicate"
        }

        fn supported_formats(&self) -> Vec<ImageFormat> {
            vec![ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP]
        }
    }

    // --- Image Provider Router ----------------------------------------------

    /// Routes image generation requests to the correct provider by name.
    pub struct ImageProviderRouter {
        providers: HashMap<String, Box<dyn ImageGenerationProvider>>,
    }

    impl fmt::Debug for ImageProviderRouter {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("ImageProviderRouter")
                .field("providers", &self.providers.keys().collect::<Vec<_>>())
                .finish()
        }
    }

    impl ImageProviderRouter {
        /// Create an empty router.
        pub fn new() -> Self {
            Self {
                providers: HashMap::new(),
            }
        }

        /// Register a provider under its `provider_name()`.
        pub fn register(&mut self, provider: Box<dyn ImageGenerationProvider>) {
            let name = provider.provider_name().to_string();
            self.providers.insert(name, provider);
        }

        /// Resolve a provider by name.
        pub fn resolve(&self, name: &str) -> Option<&dyn ImageGenerationProvider> {
            self.providers.get(name).map(|b| b.as_ref())
        }

        /// List all registered provider names.
        pub fn provider_names(&self) -> Vec<String> {
            self.providers.keys().cloned().collect()
        }

        /// Generate an image via the named provider.
        pub fn generate(
            &self,
            provider_name: &str,
            prompt: &str,
            config: &ImageGenConfig,
        ) -> Result<GeneratedImage, AiError> {
            let provider = self.resolve(provider_name).ok_or_else(|| {
                AiError::MediaGeneration(MediaGenerationError::ProviderUnavailable {
                    provider: provider_name.to_string(),
                    reason: format!("no provider registered with name '{}'", provider_name),
                })
            })?;
            provider.generate_image(prompt, config)
        }
    }

    // ========================================================================
    // 4.2 — Image Editing
    // ========================================================================

    /// Operation type for image editing.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum ImageEditOperation {
        Inpaint,
        Outpaint,
        StyleTransfer,
        Upscale,
        RemoveBackground,
        Variation,
    }

    impl fmt::Display for ImageEditOperation {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                ImageEditOperation::Inpaint => write!(f, "inpaint"),
                ImageEditOperation::Outpaint => write!(f, "outpaint"),
                ImageEditOperation::StyleTransfer => write!(f, "style_transfer"),
                ImageEditOperation::Upscale => write!(f, "upscale"),
                ImageEditOperation::RemoveBackground => write!(f, "remove_background"),
                ImageEditOperation::Variation => write!(f, "variation"),
            }
        }
    }

    /// Configuration for an image editing request.
    #[non_exhaustive]
    #[derive(Debug, Clone)]
    pub struct ImageEditConfig {
        /// The editing operation to apply.
        pub operation: ImageEditOperation,
        /// Text prompt describing the desired edit.
        pub prompt: String,
        /// The picture that says where (for inpaint/outpaint). What marks the
        /// place is white or transparency: each provider says which.
        pub mask: Option<Vec<u8>>,
        /// How much may change: 0.0 is nothing and 1.0 is everything. `None`
        /// leaves it to the service.
        pub strength: Option<f32>,
        /// Classifier-free guidance scale. `None` leaves it to the service.
        pub guidance_scale: Option<f32>,
        /// How far to go on each side, for an outpaint without a mask.
        pub extend: Option<Margins>,
        /// The image that has the style, for a style transfer.
        pub reference: Option<Vec<u8>>,
    }

    /// How many pixels to add on each side of an image.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct Margins {
        pub left: u32,
        pub right: u32,
        pub up: u32,
        pub down: u32,
    }

    with_setters!(ImageEditConfig {
        with_operation -> operation: ImageEditOperation,
        with_prompt -> prompt: String,
        with_mask -> mask: Option<Vec<u8>>,
        with_strength -> strength: Option<f32>,
        with_guidance_scale -> guidance_scale: Option<f32>,
        with_extend -> extend: Option<Margins>,
        with_reference -> reference: Option<Vec<u8>>,
    });

    impl Default for ImageEditConfig {
        fn default() -> Self {
            Self {
                operation: ImageEditOperation::Variation,
                prompt: String::new(),
                mask: None,
                strength: None,
                guidance_scale: None,
                extend: None,
                reference: None,
            }
        }
    }

    impl ImageEditConfig {
        /// Validate the configuration.
        pub fn validate(&self) -> Result<(), AiError> {
            use ImageEditOperation as Op;
            let in_words = match self.operation {
                Op::Inpaint | Op::Variation => true,
                Op::StyleTransfer => self.reference.is_none(),
                Op::Outpaint | Op::Upscale | Op::RemoveBackground => false,
            };
            if in_words && self.prompt.is_empty() {
                return Err(invalid("prompt", "edit prompt cannot be empty"));
            }
            for (name, value, most) in [
                ("strength", self.strength, 1.0),
                ("guidance_scale", self.guidance_scale, 50.0),
            ] {
                if let Some(value) = value.filter(|value| !(0.0..=most).contains(value)) {
                    let reason = format!("{name} {value} out of range [0.0, {most:.1}]");
                    return Err(invalid(name, reason));
                }
            }
            let nowhere = match self.operation {
                Op::Inpaint => self.mask.is_none(),
                Op::Outpaint => {
                    self.mask.is_none() && self.extend.unwrap_or_default() == Margins::default()
                }
                _ => false,
            };
            if nowhere {
                let reason = format!("{} requires a mask image", self.operation);
                return Err(invalid("mask", reason));
            }
            Ok(())
        }
    }

    /// Trait for image editing providers.
    pub trait ImageEditProvider: Send + Sync {
        /// Edit an existing image according to the config.
        fn edit_image(
            &self,
            image: &[u8],
            config: &ImageEditConfig,
        ) -> Result<GeneratedImage, AiError>;
    }

    /// What every editor checks before it asks.
    fn ready_to_edit(
        provider: &str,
        key: &str,
        image: &[u8],
        config: &ImageEditConfig,
    ) -> Result<(), AiError> {
        config.validate()?;
        if image.is_empty() {
            return Err(invalid("image", "source image cannot be empty"));
        }
        ready(provider, key, "it is checked with the rest of the settings")
    }

    /// OpenAI image editing, with its GPT Image models.
    ///
    /// The mask is a picture with transparency, of the size of the image, and
    /// the model takes it as a guide and not as an exact border.
    #[derive(Debug, Clone)]
    pub struct OpenAiImageEditProvider {
        pub api_key: String,
        pub model: String,
        pub endpoint: String,
    }

    impl OpenAiImageEditProvider {
        /// Create a new OpenAI edit provider.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model: "gpt-image-2.6-sunburst".to_string(),
                endpoint: "https://api.openai.com/v1/images/edits".to_string(),
            }
        }

        /// Set the model (builder pattern).
        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model = model.into();
            self
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }
    }

    impl ImageEditProvider for OpenAiImageEditProvider {
        /// Everything except `Upscale`, which the service does not do. To
        /// extend an image, send it with the new room already around it and a
        /// mask of that room.
        fn edit_image(
            &self,
            image: &[u8],
            config: &ImageEditConfig,
        ) -> Result<GeneratedImage, AiError> {
            let name = "openai-edit";
            ready_to_edit(name, &self.api_key, image, config)?;
            refuse(
                name,
                &[
                    ("operation", config.operation == ImageEditOperation::Upscale),
                    ("strength", config.strength.is_some()),
                    ("guidance_scale", config.guidance_scale.is_some()),
                    ("extend", config.extend.is_some()),
                ],
            )?;
            let started = std::time::Instant::now();
            let mut fields = vec![
                ("model", self.model.clone()),
                ("output_format", "png".to_string()),
            ];
            let cut_out = config.operation == ImageEditOperation::RemoveBackground;
            if cut_out {
                fields.push(("background", "transparent".to_string()));
            }
            fields.push((
                "prompt",
                match config.prompt.as_str() {
                    "" => "Remove the background and leave the subject as it is.".to_string(),
                    prompt => prompt.to_string(),
                },
            ));
            let mut files = vec![("image[]", image)];
            files.extend(config.reference.as_deref().map(|image| ("image[]", image)));
            files.extend(config.mask.as_deref().map(|mask| ("mask", mask)));
            let request = HttpRequest::new(HttpMethod::Post, &self.endpoint)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .timeout(std::time::Duration::from_secs(300));
            let answer = ask(&UreqClient, form(request, &fields, &files)?, name)?;
            from_openai(&UreqClient, name, &answer, (0, 0), started)
        }
    }

    /// Stability AI image editing provider.
    ///
    /// In the mask, white is what changes and black is what stays. The service
    /// marks these addresses as on their way out, without a date (read on
    /// 2027-01-01): when it closes one, the answer is an error that says so.
    #[derive(Debug, Clone)]
    pub struct StabilityEditProvider {
        pub api_key: String,
        pub endpoint: String,
    }

    impl StabilityEditProvider {
        /// Create a new Stability AI edit provider.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                endpoint: "https://api.stability.ai/v2beta/stable-image".to_string(),
            }
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }
    }

    impl ImageEditProvider for StabilityEditProvider {
        /// `strength` is for `Variation` and `StyleTransfer`, and
        /// `guidance_scale` for `Variation` only. `Upscale` makes the image four
        /// times as big and takes no prompt. `StyleTransfer` needs the image
        /// that has the style, in `reference`, and `Outpaint` how far to go, in
        /// `extend`.
        fn edit_image(
            &self,
            image: &[u8],
            config: &ImageEditConfig,
        ) -> Result<GeneratedImage, AiError> {
            use ImageEditOperation as Op;
            let name = "stability-edit";
            ready_to_edit(name, &self.api_key, image, config)?;
            let op = &config.operation;
            let wordless = matches!(op, Op::Upscale | Op::RemoveBackground);
            refuse(
                name,
                &[
                    (
                        "strength",
                        config.strength.is_some()
                            && !matches!(op, Op::Variation | Op::StyleTransfer),
                    ),
                    (
                        "guidance_scale",
                        config.guidance_scale.is_some() && *op != Op::Variation,
                    ),
                    ("mask", config.mask.is_some() && *op != Op::Inpaint),
                    ("extend", config.extend.is_some() && *op != Op::Outpaint),
                    (
                        "reference",
                        config.reference.is_some() && *op != Op::StyleTransfer,
                    ),
                    ("prompt", wordless && !config.prompt.is_empty()),
                ],
            )?;
            let started = std::time::Instant::now();
            let mut fields = vec![("output_format", "png".to_string())];
            if !config.prompt.is_empty() {
                fields.push(("prompt", config.prompt.clone()));
            }
            let mut files = vec![("image", image)];
            let path = match op {
                Op::Inpaint => {
                    files.extend(config.mask.as_deref().map(|mask| ("mask", mask)));
                    "edit/inpaint"
                }
                Op::Outpaint => {
                    let room = config.extend.ok_or_else(|| {
                        invalid("extend", "stability-edit asks how far to go on each side")
                    })?;
                    fields.extend([
                        ("left", room.left.to_string()),
                        ("right", room.right.to_string()),
                        ("up", room.up.to_string()),
                        ("down", room.down.to_string()),
                    ]);
                    "edit/outpaint"
                }
                Op::StyleTransfer => {
                    let style = config.reference.as_deref().ok_or_else(|| {
                        invalid("reference", "stability-edit takes the style from an image")
                    })?;
                    files = vec![("init_image", image), ("style_image", style)];
                    if let Some(strength) = config.strength {
                        fields.push(("change_strength", strength.to_string()));
                    }
                    "control/style-transfer"
                }
                Op::Upscale => "upscale/fast",
                Op::RemoveBackground => "edit/remove-background",
                Op::Variation => {
                    fields.push(("mode", "image-to-image".to_string()));
                    fields.push(("strength", config.strength.unwrap_or(0.75).to_string()));
                    if let Some(guidance) = config.guidance_scale {
                        fields.push(("cfg_scale", guidance.to_string()));
                    }
                    "generate/sd3"
                }
            };
            let request = HttpRequest::new(HttpMethod::Post, format!("{}/{path}", self.endpoint))
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("Accept", "application/json")
                .timeout(std::time::Duration::from_secs(300));
            let answer = ask(&UreqClient, form(request, &fields, &files)?, name)?;
            if answer["finish_reason"] == "CONTENT_FILTERED" {
                let reason = "the service blurred the picture".to_string();
                return Err(MediaGenerationError::ContentPolicyViolation { reason }.into());
            }
            let bytes = decoded(name, &answer["image"])?;
            Ok(picture(bytes, (0, 0), answer["seed"].as_u64(), started))
        }
    }

    // ========================================================================
    // 4.3 — Video Generation Providers
    // ========================================================================

    // --- Enums --------------------------------------------------------------

    /// Video output resolution.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum VideoResolution {
        SD480,
        HD720,
        FHD1080,
        UHD4K,
    }

    impl fmt::Display for VideoResolution {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                VideoResolution::SD480 => write!(f, "480p"),
                VideoResolution::HD720 => write!(f, "720p"),
                VideoResolution::FHD1080 => write!(f, "1080p"),
                VideoResolution::UHD4K => write!(f, "4K"),
            }
        }
    }

    /// Aspect ratio for video output.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum AspectRatio {
        /// 1:1
        Square,
        /// 4:3
        Landscape,
        /// 3:4
        Portrait,
        /// 16:9
        Widescreen,
        /// Custom width:height ratio.
        Custom(u32, u32),
    }

    impl fmt::Display for AspectRatio {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                AspectRatio::Square => write!(f, "1:1"),
                AspectRatio::Landscape => write!(f, "4:3"),
                AspectRatio::Portrait => write!(f, "3:4"),
                AspectRatio::Widescreen => write!(f, "16:9"),
                AspectRatio::Custom(w, h) => write!(f, "{}:{}", w, h),
            }
        }
    }

    /// Video container / codec format.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum VideoFormat {
        Mp4,
        WebM,
        Gif,
    }

    impl fmt::Display for VideoFormat {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                VideoFormat::Mp4 => write!(f, "mp4"),
                VideoFormat::WebM => write!(f, "webm"),
                VideoFormat::Gif => write!(f, "gif"),
            }
        }
    }

    /// Status of an async video generation job.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq)]
    pub enum VideoJobStatus {
        Queued,
        /// `None` when the service does not say how far it is.
        Processing {
            progress_pct: Option<f32>,
        },
        Complete,
        Failed {
            reason: String,
        },
        Cancelled,
    }

    impl fmt::Display for VideoJobStatus {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                VideoJobStatus::Queued => write!(f, "queued"),
                VideoJobStatus::Processing {
                    progress_pct: Some(done),
                } => write!(f, "processing ({done:.1}%)"),
                VideoJobStatus::Processing { progress_pct: None } => write!(f, "processing"),
                VideoJobStatus::Complete => write!(f, "complete"),
                VideoJobStatus::Failed { reason } => write!(f, "failed: {}", reason),
                VideoJobStatus::Cancelled => write!(f, "cancelled"),
            }
        }
    }

    // --- Config & result structs --------------------------------------------

    /// Configuration for a video generation request.
    #[non_exhaustive]
    #[derive(Debug, Clone)]
    pub struct VideoGenConfig {
        /// Desired duration in seconds. `None` leaves it to the provider.
        pub duration_seconds: Option<f32>,
        /// Frames per second. `None` leaves it to the provider.
        pub fps: Option<u32>,
        /// Output resolution. `None` leaves it to the provider.
        pub resolution: Option<VideoResolution>,
        /// Aspect ratio.
        pub aspect_ratio: AspectRatio,
        /// Optional style descriptor.
        pub style: Option<String>,
        /// Deterministic seed.
        pub seed: Option<u64>,
        /// Optional image to use as first frame / reference.
        pub image_prompt: Option<Vec<u8>>,
    }

    impl Default for VideoGenConfig {
        fn default() -> Self {
            Self {
                duration_seconds: None,
                fps: None,
                resolution: None,
                aspect_ratio: AspectRatio::Widescreen,
                style: None,
                seed: None,
                image_prompt: None,
            }
        }
    }

    impl VideoGenConfig {
        /// Chainable setters (the struct is `#[non_exhaustive]`, so start from
        /// [`default`](Default::default) and chain).
        pub fn with_duration_seconds(mut self, v: f32) -> Self {
            self.duration_seconds = Some(v);
            self
        }

        pub fn with_fps(mut self, v: u32) -> Self {
            self.fps = Some(v);
            self
        }

        pub fn with_resolution(mut self, v: VideoResolution) -> Self {
            self.resolution = Some(v);
            self
        }

        pub fn with_aspect_ratio(mut self, v: AspectRatio) -> Self {
            self.aspect_ratio = v;
            self
        }

        pub fn with_style(mut self, v: Option<String>) -> Self {
            self.style = v;
            self
        }

        pub fn with_seed(mut self, v: Option<u64>) -> Self {
            self.seed = v;
            self
        }

        pub fn with_image_prompt(mut self, v: Option<Vec<u8>>) -> Self {
            self.image_prompt = v;
            self
        }
    }

    impl VideoGenConfig {
        /// Validate the configuration.
        pub fn validate(&self) -> Result<(), AiError> {
            if let Some(seconds) = self.duration_seconds {
                // Written so that a NaN is out too.
                if !(seconds > 0.0 && seconds <= 120.0) {
                    let reason = format!("duration {seconds}s out of range (0, 120]");
                    return Err(invalid("duration_seconds", reason));
                }
            }
            if let Some(fps) = self.fps.filter(|fps| !(1..=120).contains(fps)) {
                return Err(invalid("fps", format!("fps {fps} out of range [1, 120]")));
            }
            if let AspectRatio::Custom(w, h) = &self.aspect_ratio {
                if *w == 0 || *h == 0 {
                    return Err(MediaGenerationError::InvalidParams {
                        param: "aspect_ratio".to_string(),
                        reason: "custom aspect ratio components must be > 0".to_string(),
                    }
                    .into());
                }
            }
            if self.image_prompt.as_ref().is_some_and(Vec::is_empty) {
                return Err(MediaGenerationError::InvalidParams {
                    param: "image_prompt".to_string(),
                    reason: "the image has no bytes".to_string(),
                }
                .into());
            }
            Ok(())
        }
    }

    /// Handle for a submitted video generation job.
    #[derive(Debug, Clone)]
    pub struct VideoJob {
        /// Unique job identifier from the provider.
        pub job_id: String,
        /// Name of the provider handling this job.
        pub provider: String,
        /// Current status.
        pub status: VideoJobStatus,
        /// Unix timestamp (seconds) when the job was created.
        pub created_at: u64,
        /// Unix timestamp (seconds) of the last status update.
        pub updated_at: u64,
    }

    impl VideoJob {
        /// Create a new job in Queued state.
        pub fn new(job_id: impl Into<String>, provider: impl Into<String>) -> Self {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            Self {
                job_id: job_id.into(),
                provider: provider.into(),
                status: VideoJobStatus::Queued,
                created_at: now,
                updated_at: now,
            }
        }

        /// Check whether the job is in a terminal state.
        pub fn is_terminal(&self) -> bool {
            matches!(
                self.status,
                VideoJobStatus::Complete
                    | VideoJobStatus::Failed { .. }
                    | VideoJobStatus::Cancelled
            )
        }
    }

    /// A successfully generated video.
    #[derive(Debug, Clone)]
    pub struct GeneratedVideo {
        /// Raw video bytes.
        pub bytes: Vec<u8>,
        /// Container format.
        pub format: VideoFormat,
        /// Time from starting the job to having the video, in milliseconds.
        pub generation_time_ms: u64,
    }

    // --- Traits -------------------------------------------------------------

    /// Trait for video generation providers. Video generation is typically
    /// asynchronous: submit a job, poll status, then download when complete.
    pub trait VideoGenerationProvider: Send + Sync {
        /// Submit a new video generation job.
        fn submit_job(&self, prompt: &str, config: &VideoGenConfig) -> Result<VideoJob, AiError>;

        /// Check the current status of a previously submitted job.
        fn check_status(&self, job: &VideoJob) -> Result<VideoJobStatus, AiError>;

        /// Download the completed video. Should only be called when status is Complete.
        fn download_result(&self, job: &VideoJob) -> Result<GeneratedVideo, AiError>;

        /// Human-readable provider name.
        fn provider_name(&self) -> &str;
    }

    // --- Concrete providers -------------------------------------------------

    /// The job's name goes in an address: nothing that could change which one.
    fn job_address(endpoint: &str, job: &VideoJob) -> Result<String, AiError> {
        let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
        if job.job_id.is_empty() || !job.job_id.chars().all(plain) {
            return Err(invalid("job_id", "it is not the name of a job"));
        }
        Ok(format!("{endpoint}/{}", job.job_id))
    }

    /// The job that the service says it has started.
    fn started_job(provider: &str, answer: &serde_json::Value) -> Result<VideoJob, AiError> {
        let id = answer["id"]
            .as_str()
            .ok_or_else(|| failed(provider, "no job in the answer".to_string()))?;
        Ok(VideoJob::new(id, provider))
    }

    fn finished_video(job: &VideoJob, bytes: Vec<u8>) -> GeneratedVideo {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let now = now.unwrap_or_default().as_secs();
        GeneratedVideo {
            format: match bytes.get(..4) {
                Some([0x1a, 0x45, 0xdf, 0xa3]) => VideoFormat::WebM,
                Some(b"GIF8") => VideoFormat::Gif,
                _ => VideoFormat::Mp4,
            },
            bytes,
            generation_time_ms: now.saturating_sub(job.created_at) * 1000,
        }
    }

    /// Runway video generation provider: from words, or from `image_prompt`.
    ///
    /// Each model takes its own sizes and durations, and the service refuses
    /// the rest and says why. Its documentation asks not to look at a job more
    /// than once every five seconds.
    #[derive(Debug, Clone)]
    pub struct RunwayProvider {
        pub api_key: String,
        pub model: String,
        pub endpoint: String,
    }

    impl RunwayProvider {
        /// Create a new Runway provider.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model: "gen4.5".to_string(),
                endpoint: "https://api.dev.runwayml.com/v1".to_string(),
            }
        }

        /// Set the model (builder pattern).
        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model = model.into();
            self
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }

        fn signed(&self, request: HttpRequest) -> HttpRequest {
            request
                .header("Authorization", format!("Bearer {}", self.api_key))
                .header("X-Runway-Version", "2024-11-06")
        }

        /// The size in pixels, which is how the service names a proportion.
        fn ratio(config: &VideoGenConfig) -> Result<String, AiError> {
            let full = match &config.resolution {
                None | Some(VideoResolution::HD720) => false,
                Some(VideoResolution::FHD1080) => true,
                Some(other) => {
                    return Err(invalid("resolution", format!("runway has no {other}")));
                }
            };
            let pixels = match (&config.aspect_ratio, full) {
                (AspectRatio::Widescreen | AspectRatio::Custom(16, 9), false) => "1280:720",
                (AspectRatio::Widescreen | AspectRatio::Custom(16, 9), true) => "1920:1080",
                (AspectRatio::Custom(9, 16), false) => "720:1280",
                (AspectRatio::Custom(9, 16), true) => "1080:1920",
                (AspectRatio::Square, false) => "960:960",
                (AspectRatio::Landscape, false) => "1104:832",
                (AspectRatio::Portrait, false) => "832:1104",
                // A size of its own, such as 1584:672, goes as it is.
                (AspectRatio::Custom(w, h), _) if *w >= 100 => return Ok(format!("{w}:{h}")),
                (ratio, _) => {
                    let reason = format!("runway has no {ratio} at that resolution");
                    return Err(invalid("aspect_ratio", reason));
                }
            };
            Ok(pixels.to_string())
        }

        fn task(
            &self,
            client: &dyn HttpClient,
            job: &VideoJob,
        ) -> Result<serde_json::Value, AiError> {
            let url = job_address(&format!("{}/tasks", self.endpoint), job)?;
            ask(
                client,
                self.signed(HttpRequest::get(url)),
                self.provider_name(),
            )
        }

        fn download_with(
            &self,
            client: &dyn HttpClient,
            job: &VideoJob,
        ) -> Result<GeneratedVideo, AiError> {
            let task = self.task(client, job)?;
            let url = first_address(self.provider_name(), &task["output"])?;
            let bytes = fetch_file(client, url, self.provider_name(), None)?;
            Ok(finished_video(job, bytes))
        }
    }

    impl VideoGenerationProvider for RunwayProvider {
        fn submit_job(&self, prompt: &str, config: &VideoGenConfig) -> Result<VideoJob, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, &self.api_key, prompt)?;
            refuse(name, &[("fps", config.fps.is_some())])?;
            let seconds = config.duration_seconds.unwrap_or(5.0);
            if seconds.fract() != 0.0 {
                return Err(invalid("duration_seconds", "runway takes whole seconds"));
            }
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let mut body = serde_json::json!({
                "model": self.model,
                "promptText": in_words(prompt, style, None),
                "ratio": Self::ratio(config)?,
                "duration": seconds as u32,
            });
            if let Some(seed) = config.seed {
                body["seed"] = seed.into();
            }
            let path = match &config.image_prompt {
                Some(image) => {
                    body["promptImage"] = data_url(image)?.into();
                    "image_to_video"
                }
                None => "text_to_video",
            };
            let request = HttpRequest::post_json(format!("{}/{path}", self.endpoint), &body)
                .map_err(|e| failed(name, e.to_string()))?;
            started_job(name, &ask(&UreqClient, self.signed(request), name)?)
        }

        fn check_status(&self, job: &VideoJob) -> Result<VideoJobStatus, AiError> {
            let task = self.task(&UreqClient, job)?;
            Ok(match task["status"].as_str().unwrap_or_default() {
                "PENDING" | "THROTTLED" => VideoJobStatus::Queued,
                "RUNNING" => VideoJobStatus::Processing {
                    progress_pct: task["progress"].as_f64().map(|done| done as f32 * 100.0),
                },
                "SUCCEEDED" => VideoJobStatus::Complete,
                "CANCELLED" => VideoJobStatus::Cancelled,
                "FAILED" => {
                    let said = task["failure"].as_str().unwrap_or("it gives no reason");
                    let code = task["failureCode"].as_str().unwrap_or("no code");
                    VideoJobStatus::Failed {
                        reason: format!("{said} ({code})"),
                    }
                }
                other => {
                    let reason = format!("it says the job is '{other}'");
                    return Err(failed(self.provider_name(), reason));
                }
            })
        }

        fn download_result(&self, job: &VideoJob) -> Result<GeneratedVideo, AiError> {
            self.download_with(&UreqClient, job)
        }

        fn provider_name(&self) -> &str {
            "runway"
        }
    }

    /// OpenAI Sora. **The service does not exist any more**: OpenAI closed its
    /// Videos API and the `sora-2` models on 2026-09-24 and names no
    /// replacement, so every call is an error that says so.
    #[derive(Debug, Clone)]
    pub struct SoraProvider {
        pub api_key: String,
        pub model: String,
    }

    impl SoraProvider {
        /// Create a new Sora provider.
        pub fn new(api_key: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model: "sora-2".to_string(),
            }
        }

        /// Set the model (builder pattern).
        pub fn with_model(mut self, model: impl Into<String>) -> Self {
            self.model = model.into();
            self
        }

        fn closed<T>(&self) -> Result<T, AiError> {
            Err(MediaGenerationError::ProviderUnavailable {
                provider: self.provider_name().to_string(),
                reason: "OpenAI closed its video service on 2026-09-24".to_string(),
            }
            .into())
        }
    }

    impl VideoGenerationProvider for SoraProvider {
        fn submit_job(&self, _prompt: &str, _config: &VideoGenConfig) -> Result<VideoJob, AiError> {
            self.closed()
        }

        fn check_status(&self, _job: &VideoJob) -> Result<VideoJobStatus, AiError> {
            self.closed()
        }

        fn download_result(&self, _job: &VideoJob) -> Result<GeneratedVideo, AiError> {
            self.closed()
        }

        fn provider_name(&self) -> &str {
            "sora"
        }
    }

    /// Replicate video generation provider, for any of the models it hosts.
    ///
    /// Each model there names its own inputs, and ignores the ones it does not
    /// know. These are sent, when they are set, with the names most of them
    /// use: `prompt`, `duration`, `aspect_ratio`, `resolution`, `fps`, `seed`
    /// and `image`. For a model with other names, [`Self::with_input`].
    #[derive(Debug, Clone)]
    pub struct ReplicateVideoProvider {
        pub api_key: String,
        /// `owner/model` for an official one, and with `:version` for the rest.
        pub model_id: String,
        pub endpoint: String,
        inputs: serde_json::Map<String, serde_json::Value>,
    }

    impl ReplicateVideoProvider {
        /// Create a new Replicate video provider.
        pub fn new(api_key: impl Into<String>, model_id: impl Into<String>) -> Self {
            Self {
                api_key: api_key.into(),
                model_id: model_id.into(),
                endpoint: "https://api.replicate.com/v1/predictions".to_string(),
                inputs: serde_json::Map::new(),
            }
        }

        /// Set the endpoint (builder pattern).
        pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
            self.endpoint = endpoint.into();
            self
        }

        /// An input of the model, by the name that its page gives it. It goes
        /// over the one that the configuration would send.
        pub fn with_input(
            mut self,
            name: impl Into<String>,
            value: impl Into<serde_json::Value>,
        ) -> Self {
            self.inputs.insert(name.into(), value.into());
            self
        }

        fn signed(&self, request: HttpRequest) -> HttpRequest {
            request.header("Authorization", format!("Bearer {}", self.api_key))
        }

        fn prediction(
            &self,
            client: &dyn HttpClient,
            job: &VideoJob,
        ) -> Result<serde_json::Value, AiError> {
            let url = job_address(&self.endpoint, job)?;
            ask(
                client,
                self.signed(HttpRequest::get(url)),
                self.provider_name(),
            )
        }

        fn download_with(
            &self,
            client: &dyn HttpClient,
            job: &VideoJob,
        ) -> Result<GeneratedVideo, AiError> {
            let prediction = self.prediction(client, job)?;
            let name = self.provider_name();
            if prediction["data_removed"] == true {
                let reason = "the service keeps a video for an hour, and it is over";
                return Err(failed(name, reason.to_string()));
            }
            let url = first_address(name, &prediction["output"])?;
            let bytes = fetch_file(client, url, name, replicate_key(url, &self.api_key))?;
            Ok(finished_video(job, bytes))
        }
    }

    impl VideoGenerationProvider for ReplicateVideoProvider {
        fn submit_job(&self, prompt: &str, config: &VideoGenConfig) -> Result<VideoJob, AiError> {
            let name = self.provider_name();
            config.validate()?;
            ready(name, &self.api_key, prompt)?;
            let style = config
                .style
                .as_ref()
                .map(|style| style as &dyn fmt::Display);
            let mut input = serde_json::json!({
                "prompt": in_words(prompt, style, None),
                "aspect_ratio": config.aspect_ratio.to_string(),
            });
            if let Some(seconds) = config.duration_seconds {
                // A whole number goes as one: many models take nothing else.
                input["duration"] = match seconds.fract() == 0.0 {
                    true => (seconds as u32).into(),
                    false => seconds.into(),
                };
            }
            if let Some(resolution) = &config.resolution {
                input["resolution"] = resolution.to_string().into();
            }
            if let Some(fps) = config.fps {
                input["fps"] = fps.into();
            }
            if let Some(seed) = config.seed {
                input["seed"] = seed.into();
            }
            if let Some(image) = &config.image_prompt {
                input["image"] = data_url(image)?.into();
            }
            for (key, value) in &self.inputs {
                input[key] = value.clone();
            }
            let body = serde_json::json!({ "version": self.model_id, "input": input });
            let request = HttpRequest::post_json(&self.endpoint, &body)
                .map_err(|e| failed(name, e.to_string()))?;
            started_job(name, &ask(&UreqClient, self.signed(request), name)?)
        }

        fn check_status(&self, job: &VideoJob) -> Result<VideoJobStatus, AiError> {
            let prediction = self.prediction(&UreqClient, job)?;
            Ok(match prediction["status"].as_str().unwrap_or_default() {
                "starting" => VideoJobStatus::Queued,
                // It does not say how far it is.
                "processing" => VideoJobStatus::Processing { progress_pct: None },
                "succeeded" => VideoJobStatus::Complete,
                "canceled" => VideoJobStatus::Cancelled,
                "failed" => VideoJobStatus::Failed {
                    reason: match &prediction["error"] {
                        serde_json::Value::String(said) => said.clone(),
                        serde_json::Value::Null => "it gives no reason".to_string(),
                        other => other.to_string(),
                    },
                },
                other => {
                    let reason = format!("it says the job is '{other}'");
                    return Err(failed(self.provider_name(), reason));
                }
            })
        }

        fn download_result(&self, job: &VideoJob) -> Result<GeneratedVideo, AiError> {
            self.download_with(&UreqClient, job)
        }

        fn provider_name(&self) -> &str {
            "replicate"
        }
    }

    // --- Video Provider Router ----------------------------------------------

    /// Routes video generation requests to the correct provider by name.
    pub struct VideoProviderRouter {
        providers: HashMap<String, Box<dyn VideoGenerationProvider>>,
    }

    impl fmt::Debug for VideoProviderRouter {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("VideoProviderRouter")
                .field("providers", &self.providers.keys().collect::<Vec<_>>())
                .finish()
        }
    }

    impl VideoProviderRouter {
        /// Create an empty router.
        pub fn new() -> Self {
            Self {
                providers: HashMap::new(),
            }
        }

        /// Register a provider under its `provider_name()`.
        pub fn register(&mut self, provider: Box<dyn VideoGenerationProvider>) {
            let name = provider.provider_name().to_string();
            self.providers.insert(name, provider);
        }

        /// Resolve a provider by name.
        pub fn resolve(&self, name: &str) -> Option<&dyn VideoGenerationProvider> {
            self.providers.get(name).map(|b| b.as_ref())
        }

        /// List all registered provider names.
        pub fn provider_names(&self) -> Vec<String> {
            self.providers.keys().cloned().collect()
        }

        /// Submit a video job via the named provider.
        pub fn submit(
            &self,
            provider_name: &str,
            prompt: &str,
            config: &VideoGenConfig,
        ) -> Result<VideoJob, AiError> {
            let provider = self.resolve(provider_name).ok_or_else(|| {
                AiError::MediaGeneration(MediaGenerationError::ProviderUnavailable {
                    provider: provider_name.to_string(),
                    reason: format!("no provider registered with name '{}'", provider_name),
                })
            })?;
            provider.submit_job(prompt, config)
        }
    }

    // ========================================================================
    // 9.3 — Video Frame Analysis
    // ========================================================================

    /// Strategy for extracting frames from a video for analysis.
    #[non_exhaustive]
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub enum FrameExtractionStrategy {
        /// Extract a frame every `interval_ms` milliseconds.
        FixedInterval { interval_ms: u64 },
        /// Where the scene changes more than a threshold. It takes the frames of
        /// the video, which this crate does not decode: see
        /// [`VideoAnalyzer::compute_frame_timestamps`].
        SceneChange { threshold: f64 },
        /// Only the keyframes (I-frames) of the video. Only its file says where
        /// they are, and this crate does not read it: see
        /// [`VideoAnalyzer::compute_frame_timestamps`].
        KeyframeOnly,
        /// Extract a fixed number of evenly-spaced frames.
        Uniform { count: usize },
    }

    /// Output format for a video analysis result.
    #[non_exhaustive]
    #[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
    pub enum AnalysisOutputFormat {
        /// A single-paragraph summary of the entire video.
        Summary,
        /// Per-frame detailed descriptions with detected objects.
        Detailed,
        /// A chronological timeline of segments.
        Timeline,
        /// Only the most important moments (high-confidence frames).
        KeyMoments,
    }

    /// Configuration for video frame analysis.
    #[non_exhaustive]
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub struct VideoAnalysisConfig {
        /// How frames are selected for analysis.
        pub extraction_strategy: FrameExtractionStrategy,
        /// Maximum number of frames to analyse regardless of strategy.
        pub max_frames: usize,
        /// What [`VideoAnalyzer::analyze`] asks about each frame.
        pub analysis_prompt: String,
        /// Whether to include timestamps in frame descriptions.
        pub include_timestamps: bool,
        /// Desired output format.
        pub output_format: AnalysisOutputFormat,
    }

    with_setters!(VideoAnalysisConfig {
        with_extraction_strategy -> extraction_strategy: FrameExtractionStrategy,
        with_max_frames -> max_frames: usize,
        with_analysis_prompt -> analysis_prompt: String,
        with_include_timestamps -> include_timestamps: bool,
        with_output_format -> output_format: AnalysisOutputFormat,
    });

    impl Default for VideoAnalysisConfig {
        fn default() -> Self {
            Self {
                extraction_strategy: FrameExtractionStrategy::Uniform { count: 10 },
                max_frames: 20,
                analysis_prompt: "Describe this frame".to_string(),
                include_timestamps: true,
                output_format: AnalysisOutputFormat::Summary,
            }
        }
    }

    /// Description of a single analysed frame.
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub struct FrameDescription {
        /// Zero-based index of this frame in the extraction sequence.
        pub frame_index: usize,
        /// Timestamp in milliseconds where this frame was extracted.
        pub timestamp_ms: u64,
        /// Textual description of the frame content.
        pub description: String,
        /// Objects detected in the frame.
        pub objects_detected: Vec<String>,
        /// Confidence score in the range [0.0, 1.0].
        pub confidence: f64,
    }

    /// A notable moment identified during video analysis.
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub struct KeyMoment {
        /// Timestamp in milliseconds.
        pub timestamp_ms: u64,
        /// Description of what makes this moment notable.
        pub description: String,
        /// Importance score in the range [0.0, 1.0].
        pub importance: f64,
    }

    /// A contiguous segment of the video timeline.
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub struct TimelineEntry {
        /// Start of the segment in milliseconds.
        pub start_ms: u64,
        /// End of the segment in milliseconds.
        pub end_ms: u64,
        /// Description of what happens in this segment.
        pub description: String,
    }

    /// Complete result of analysing a video's frames.
    #[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
    pub struct VideoAnalysisResult {
        /// Total duration of the source video in milliseconds.
        pub video_duration_ms: u64,
        /// Number of frames that were actually analysed.
        pub frames_analyzed: usize,
        /// Per-frame descriptions.
        pub frame_descriptions: Vec<FrameDescription>,
        /// Overall summary synthesised from all frame descriptions.
        pub summary: String,
        /// Key moments (frames whose confidence exceeds 0.7).
        pub key_moments: Vec<KeyMoment>,
        /// Chronological timeline of video segments.
        pub timeline: Vec<TimelineEntry>,
    }

    /// Analyses video frames according to a [`VideoAnalysisConfig`].
    pub struct VideoAnalyzer {
        config: VideoAnalysisConfig,
    }

    impl VideoAnalyzer {
        /// Create a new analyser with the given configuration.
        pub fn new(config: VideoAnalysisConfig) -> Self {
            Self { config }
        }

        /// Create a new analyser with default configuration.
        pub fn with_defaults() -> Self {
            Self::new(VideoAnalysisConfig::default())
        }

        /// Access the current configuration.
        pub fn config(&self) -> &VideoAnalysisConfig {
            &self.config
        }

        /// Compute the timestamps (in milliseconds) at which frames should be
        /// extracted, based on the configured extraction strategy and
        /// `max_frames` cap.
        ///
        /// # Errors
        /// With `SceneChange` and `KeyframeOnly`, which only somebody who opens
        /// the video can work out. Until V732 the answer to both was moments at
        /// the same distance, with nothing to say that nobody had looked.
        pub fn compute_frame_timestamps(
            &self,
            video_duration_ms: u64,
        ) -> Result<Vec<u64>, AiError> {
            let nobody_looks = |what: &str| {
                Err(MediaGenerationError::InvalidParams {
                    param: "extraction_strategy".to_string(),
                    reason: format!("{what} needs a video decoder, and there is none here"),
                }
                .into())
            };
            match &self.config.extraction_strategy {
                FrameExtractionStrategy::SceneChange { .. } => return nobody_looks("SceneChange"),
                FrameExtractionStrategy::KeyframeOnly => return nobody_looks("KeyframeOnly"),
                _ if video_duration_ms == 0 => return Ok(vec![0]),
                _ => {}
            }

            let raw_timestamps = match &self.config.extraction_strategy {
                FrameExtractionStrategy::FixedInterval { interval_ms } => {
                    let interval = if *interval_ms == 0 { 1 } else { *interval_ms };
                    let mut ts = Vec::new();
                    let mut t = 0u64;
                    while t <= video_duration_ms {
                        ts.push(t);
                        t = t.saturating_add(interval);
                    }
                    ts
                }
                // Refused above
                FrameExtractionStrategy::SceneChange { .. }
                | FrameExtractionStrategy::KeyframeOnly => Vec::new(),
                FrameExtractionStrategy::Uniform { count } => {
                    let count = (*count).max(1);
                    Self::uniform_timestamps(video_duration_ms, count)
                }
            };

            // Enforce the max_frames cap.
            let max = self.config.max_frames.max(1);
            Ok(raw_timestamps.into_iter().take(max).collect())
        }

        /// Analyse a video with a vision model: `ask` gets the moment of each frame in
        /// milliseconds and the `analysis_prompt`, and gives what the model says of the
        /// frame, and how sure it is (0-1).
        ///
        /// # Errors
        /// The one of [`compute_frame_timestamps`](Self::compute_frame_timestamps), or
        /// the first one of `ask`.
        pub fn analyze(
            &self,
            video_duration_ms: u64,
            mut ask: impl FnMut(u64, &str) -> Result<(String, f64), AiError>,
        ) -> Result<VideoAnalysisResult, AiError> {
            let mut frames = Vec::new();
            for (frame_index, timestamp_ms) in self
                .compute_frame_timestamps(video_duration_ms)?
                .into_iter()
                .enumerate()
            {
                let (description, confidence) = ask(timestamp_ms, &self.config.analysis_prompt)?;
                frames.push(FrameDescription {
                    frame_index,
                    timestamp_ms,
                    description,
                    objects_detected: Vec::new(),
                    confidence,
                });
            }
            Ok(self.analyze_frames(frames, video_duration_ms))
        }

        /// Build a full [`VideoAnalysisResult`] from a set of per-frame
        /// descriptions and the video duration.
        ///
        /// - **summary**: concatenation of all frame descriptions.
        /// - **key_moments**: frames whose `confidence > 0.7`.
        /// - **timeline**: consecutive frames are grouped when their
        ///   descriptions match; otherwise each frame gets its own segment
        ///   extending to the next frame's timestamp (or to the video end).
        pub fn analyze_frames(
            &self,
            frame_descriptions: Vec<FrameDescription>,
            video_duration_ms: u64,
        ) -> VideoAnalysisResult {
            // --- summary ---
            let summary = if frame_descriptions.is_empty() {
                "No frames analysed.".to_string()
            } else {
                let parts: Vec<&str> = frame_descriptions
                    .iter()
                    .map(|fd| fd.description.as_str())
                    .collect();
                parts.join(". ")
            };

            // --- key moments (confidence > 0.7) ---
            let key_moments: Vec<KeyMoment> = frame_descriptions
                .iter()
                .filter(|fd| fd.confidence > 0.7)
                .map(|fd| KeyMoment {
                    timestamp_ms: fd.timestamp_ms,
                    description: fd.description.clone(),
                    importance: fd.confidence,
                })
                .collect();

            // --- timeline (group consecutive frames with same description) ---
            let timeline = Self::build_timeline(&frame_descriptions, video_duration_ms);

            let frames_analyzed = frame_descriptions.len();

            VideoAnalysisResult {
                video_duration_ms,
                frames_analyzed,
                frame_descriptions,
                summary,
                key_moments,
                timeline,
            }
        }

        // -- private helpers --------------------------------------------------

        /// Generate `count` evenly-spaced timestamps spanning [0, duration].
        fn uniform_timestamps(video_duration_ms: u64, count: usize) -> Vec<u64> {
            if count <= 1 {
                return vec![0];
            }
            let step = video_duration_ms as f64 / (count - 1) as f64;
            (0..count)
                .map(|i| (step * i as f64).round() as u64)
                .collect()
        }

        /// Group consecutive frames with the same description into timeline
        /// segments.  Each segment starts at the frame's timestamp and ends
        /// at the next frame's timestamp (or video end for the last one).
        fn build_timeline(
            frames: &[FrameDescription],
            video_duration_ms: u64,
        ) -> Vec<TimelineEntry> {
            if frames.is_empty() {
                return Vec::new();
            }

            let mut entries: Vec<TimelineEntry> = Vec::new();

            for (i, fd) in frames.iter().enumerate() {
                let end_ms = if i + 1 < frames.len() {
                    frames[i + 1].timestamp_ms
                } else {
                    video_duration_ms
                };

                // Merge with previous entry if descriptions match.
                if let Some(last) = entries.last_mut() {
                    if last.description == fd.description {
                        last.end_ms = end_ms;
                        continue;
                    }
                }

                entries.push(TimelineEntry {
                    start_ms: fd.timestamp_ms,
                    end_ms,
                    description: fd.description.clone(),
                });
            }

            entries
        }
    }

    // ========================================================================
    // Tests
    // ========================================================================

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::http_client::{CannedHttpClient, MockHttpServer};

        #[test]
        fn a_refusal_from_openai_is_told_apart_from_a_broken_network() {
            let server = MockHttpServer::start();
            let openai = OpenAiImageProvider::new("k").with_endpoint(server.url());
            let ask = |status, body: &str| {
                server.enqueue_text(status, body);
                openai.generate_image("a cat", &ImageGenConfig::default())
            };
            let refused = ask(401, r#"{"error":{"message":"wrong key"}}"#).unwrap_err();
            assert!(matches!(
                refused,
                AiError::MediaGeneration(MediaGenerationError::ProviderUnavailable { reason, .. })
                    if reason.contains("wrong key")
            ));
            let policy = r#"{"error":{"code":"content_policy_violation","message":"no"}}"#;
            assert!(matches!(
                ask(400, policy).unwrap_err(),
                AiError::MediaGeneration(MediaGenerationError::ContentPolicyViolation { .. })
            ));
            let image = ask(200, r#"{"data":[{"b64_json":"aGk="}]}"#).unwrap();
            assert_eq!(image.bytes, b"hi");
            assert!(ask(200, r#"{"data":[]}"#).is_err());
        }

        #[test]
        fn an_image_comes_whole_or_not_at_all() {
            let fetch = |client: &CannedHttpClient, url: &str| fetch_file(client, url, "p", None);
            let fine = CannedHttpClient::new(200, "png");
            assert_eq!(fetch(&fine, "https://cdn.test/a.png").unwrap(), b"png");
            assert_eq!(fine.seen().max_body_bytes, 500_000_000);
            assert!(fetch(&fine, "http://169.254.169.254/a.png").is_err());
            assert_eq!(fine.calls(), 1, "it was not asked");
            let gone = CannedHttpClient::new(404, "<html>gone</html>");
            assert!(fetch(&gone, "https://cdn.test/a.png").is_err());
        }

        /// What the smallest PNG says of itself: its first bytes and its size.
        fn png(width: u32, height: u32) -> Vec<u8> {
            let mut bytes = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
            bytes.extend(width.to_be_bytes());
            bytes.extend(height.to_be_bytes());
            bytes
        }

        fn png_as_text(width: u32, height: u32) -> String {
            crate::data_source_client::base64_encode(png(width, height))
        }

        fn sent(server: &MockHttpServer) -> serde_json::Value {
            serde_json::from_str(&server.last_request().unwrap().2).unwrap()
        }

        #[test]
        fn a_picture_says_its_own_format_and_size() {
            let server = MockHttpServer::start();
            server.enqueue_json(
                200,
                serde_json::json!({"data": [{"b64_json": png_as_text(1536, 1024)}]}),
            );
            let openai = OpenAiImageProvider::new("k").with_endpoint(server.url());
            let config = ImageGenConfig::default()
                .with_quality(ImageQuality::HD)
                .with_style(Some(ImageStyle::Anime))
                .with_negative_prompt(Some("blur".to_string()));
            let image = openai.generate_image("a cat", &config).unwrap();
            assert_eq!((image.width, image.height), (1536, 1024));
            let body = sent(&server);
            assert_eq!(body["quality"], "high");
            assert_eq!(body["prompt"], "a cat\n\nStyle: anime.\n\nAvoid: blur.");
            assert!(body.get("response_format").is_none(), "they refuse it now");
        }

        #[test]
        fn what_a_service_has_no_place_for_is_an_error_and_not_a_silence() {
            let server = MockHttpServer::start();
            let config = ImageGenConfig::default;
            let openai = OpenAiImageProvider::new("k").with_endpoint(server.url());
            let flux = FluxProvider::new("k").with_endpoint(server.url());
            let asked: [(&dyn ImageGenerationProvider, ImageGenConfig, &str); 6] = [
                (&openai, config().with_seed(Some(1)), "seed"),
                (
                    &openai,
                    config().with_guidance_scale(Some(3.0)),
                    "guidance_scale",
                ),
                (&openai, config().with_num_images(2), "num_images"),
                (
                    &flux,
                    config().with_guidance_scale(Some(3.0)),
                    "guidance_scale",
                ),
                (&flux, config().with_quality(ImageQuality::HD), "quality"),
                (
                    &flux,
                    config().with_negative_prompt(Some("x".into())),
                    "negative_prompt",
                ),
            ];
            for (provider, config, setting) in asked {
                let error = provider.generate_image("a cat", &config).unwrap_err();
                assert!(error.to_string().contains(setting), "{setting}: {error}");
            }
            assert_eq!(server.request_count(), 0, "nothing was paid for");
        }

        #[test]
        fn flux_waits_at_the_address_it_is_given() {
            let json = |value: serde_json::Value| (200, value.to_string().into_bytes());
            let job = json(serde_json::json!({"id": "a", "polling_url": "https://eu.test/x?id=a"}));
            let done = json(serde_json::json!(
                {"status": "Ready", "result": {"sample": "https://cdn.test/a.png"}}
            ));
            let pending = json(serde_json::json!({"status": "Pending"}));
            let mut flux = FluxProvider::new("k").with_model("flux-dev");
            flux.poll_interval_ms = 0;
            flux.max_poll_attempts = 2;
            let config = ImageGenConfig::default().with_guidance_scale(Some(3.0));
            let answers = vec![job.clone(), pending.clone(), done, (200, png(640, 480))];
            let client = CannedHttpClient::sequence(answers);
            let image = flux.generate_with(&client, "a cat", &config).unwrap();
            assert_eq!((image.width, image.height), (640, 480));
            assert_eq!(client.seen().url, "https://cdn.test/a.png");
            let key = |request: &HttpRequest| request.headers.iter().any(|(k, _)| k == "x-key");
            assert!(
                !key(&client.seen()),
                "the key is not for who keeps the file"
            );

            let client = CannedHttpClient::sequence(vec![job.clone(), pending]);
            let late = flux.generate_with(&client, "a cat", &config).unwrap_err();
            assert!(matches!(
                late,
                AiError::MediaGeneration(MediaGenerationError::JobTimeout { .. })
            ));
            let no = json(serde_json::json!({"status": "Content Moderated"}));
            let client = CannedHttpClient::sequence(vec![job, no]);
            assert!(matches!(
                flux.generate_with(&client, "a cat", &config).unwrap_err(),
                AiError::MediaGeneration(MediaGenerationError::ContentPolicyViolation { .. })
            ));
            let inside = json(serde_json::json!({"id": "a", "polling_url": "http://10.0.0.1/x"}));
            let client = CannedHttpClient::new(200, std::str::from_utf8(&inside.1).unwrap());
            assert!(flux.generate_with(&client, "a cat", &config).is_err());
            assert_eq!(client.calls(), 1, "it did not go there with the key");
        }

        #[test]
        fn a_local_server_is_asked() {
            let server = MockHttpServer::start();
            server.enqueue_json(200, serde_json::json!({"images": [png_as_text(512, 512)]}));
            let local = LocalDiffusionProvider::new(server.url());
            let config = ImageGenConfig::default()
                .with_seed(Some(7))
                .with_negative_prompt(Some("blur".to_string()));
            let image = local.generate_image("a cat", &config).unwrap();
            assert_eq!((image.width, image.height, image.seed), (512, 512, Some(7)));
            assert!(server
                .last_request()
                .unwrap()
                .1
                .ends_with("/sdapi/v1/txt2img"));
            assert_eq!(sent(&server)["negative_prompt"], "blur");
        }

        fn edit(operation: ImageEditOperation) -> ImageEditConfig {
            ImageEditConfig::default().with_operation(operation)
        }

        #[test]
        fn openai_gets_the_image_the_mask_and_the_words_in_one_form() {
            let server = MockHttpServer::start();
            let answer = serde_json::json!({"data": [{"b64_json": png_as_text(64, 64)}]});
            server.enqueue_json(200, answer);
            let openai = OpenAiImageEditProvider::new("k").with_endpoint(server.url());
            let config = edit(ImageEditOperation::Inpaint)
                .with_prompt("a red door".to_string())
                .with_mask(Some(png(8, 8)));
            let image = openai.edit_image(&png(8, 8), &config).unwrap();
            assert_eq!((image.width, image.height), (64, 64));
            let body = server.last_request().unwrap().2;
            for part in [
                "name=\"image[]\"; filename=\"image.png\"",
                "name=\"mask\"; filename=\"image.png\"",
                "name=\"prompt\"\r\n\r\na red door\r\n",
                "name=\"model\"\r\n\r\ngpt-image-2.6-sunburst\r\n",
            ] {
                assert!(body.contains(part), "{part} in {body}");
            }
            let bigger = openai.edit_image(&png(8, 8), &edit(ImageEditOperation::Upscale));
            assert!(bigger.unwrap_err().to_string().contains("operation"));
            let text = openai.edit_image(b"not a picture", &config);
            assert!(text.unwrap_err().to_string().contains("image"));
            assert_eq!(server.request_count(), 1);
        }

        #[test]
        fn stability_has_an_address_for_each_edit() {
            use ImageEditOperation as Op;
            let server = MockHttpServer::start();
            let stability = StabilityEditProvider::new("k").with_endpoint(server.url());
            let fine = serde_json::json!(
                {"image": png_as_text(32, 32), "finish_reason": "SUCCESS", "seed": 5}
            );
            let word = || "a red door".to_string();
            let room = Margins {
                left: 200,
                ..Margins::default()
            };
            for (config, path, part) in [
                (
                    edit(Op::Inpaint)
                        .with_prompt(word())
                        .with_mask(Some(png(8, 8))),
                    "/edit/inpaint",
                    "name=\"mask\"",
                ),
                (
                    edit(Op::Outpaint).with_extend(Some(room)),
                    "/edit/outpaint",
                    "name=\"left\"\r\n\r\n200\r\n",
                ),
                (
                    edit(Op::StyleTransfer).with_reference(Some(png(9, 9))),
                    "/control/style-transfer",
                    "name=\"style_image\"",
                ),
                (edit(Op::Upscale), "/upscale/fast", "name=\"image\""),
                (
                    edit(Op::RemoveBackground),
                    "/edit/remove-background",
                    "name=\"image\"",
                ),
                (
                    edit(Op::Variation)
                        .with_prompt(word())
                        .with_strength(Some(0.5)),
                    "/generate/sd3",
                    "name=\"strength\"\r\n\r\n0.5\r\n",
                ),
            ] {
                server.enqueue_json(200, fine.clone());
                let image = stability.edit_image(&png(8, 8), &config).unwrap();
                assert_eq!((image.width, image.seed), (32, Some(5)));
                let (_, asked, body) = server.last_request().unwrap();
                assert!(asked.ends_with(path), "{asked}");
                assert!(body.contains(part), "{part} in {body}");
            }

            let strong = edit(Op::Upscale).with_strength(Some(0.5));
            let error = stability.edit_image(&png(8, 8), &strong).unwrap_err();
            assert!(error.to_string().contains("strength"));
            let blurred = serde_json::json!({"image": "aGk=", "finish_reason": "CONTENT_FILTERED"});
            server.enqueue_json(200, blurred);
            let moderated = r#"{"id":"1","name":"content_moderation","errors":["no"]}"#;
            server.enqueue_text(403, moderated);
            for _ in 0..2 {
                let error = stability.edit_image(&png(8, 8), &edit(Op::Upscale));
                assert!(matches!(
                    error.unwrap_err(),
                    AiError::MediaGeneration(MediaGenerationError::ContentPolicyViolation { .. })
                ));
            }
            server.enqueue_text(410, r#"{"id":"1","name":"gone","errors":["retired"]}"#);
            let gone = stability.edit_image(&png(8, 8), &edit(Op::Upscale));
            let gone = gone.unwrap_err().to_string();
            assert!(
                gone.contains("unavailable") && gone.contains("retired"),
                "{gone}"
            );
        }

        #[test]
        fn runway_makes_a_video_from_words_or_from_an_image() {
            let server = MockHttpServer::start();
            let runway = RunwayProvider::new("k").with_endpoint(server.url());
            let id = "17f20503-6c24-4c16-946b-35dbbce2af2f";
            server.enqueue_json(200, serde_json::json!({ "id": id }));
            let config = VideoGenConfig::default().with_aspect_ratio(AspectRatio::Custom(9, 16));
            let job = runway.submit_job("a cat", &config).unwrap();
            assert_eq!(job.job_id, id);
            assert!(server.last_request().unwrap().1.ends_with("/text_to_video"));
            assert!(server
                .last_request_head()
                .unwrap()
                .to_lowercase()
                .contains("x-runway-version: 2024-11-06"));
            let body = sent(&server);
            assert_eq!(
                (&body["ratio"], &body["duration"]),
                (&"720:1280".into(), &5.into())
            );

            server.enqueue_json(200, serde_json::json!({ "id": id }));
            let from_image = VideoGenConfig::default().with_image_prompt(Some(png(8, 8)));
            runway.submit_job("it moves", &from_image).unwrap();
            assert!(server
                .last_request()
                .unwrap()
                .1
                .ends_with("/image_to_video"));
            let image = sent(&server)["promptImage"].as_str().unwrap().to_string();
            assert!(image.starts_with("data:image/png;base64,"));

            for (answer, status) in [
                (
                    serde_json::json!({"status": "THROTTLED"}),
                    VideoJobStatus::Queued,
                ),
                (
                    serde_json::json!({"status": "RUNNING", "progress": 0.5}),
                    VideoJobStatus::Processing {
                        progress_pct: Some(50.0),
                    },
                ),
                (
                    serde_json::json!({"status": "SUCCEEDED"}),
                    VideoJobStatus::Complete,
                ),
                (
                    serde_json::json!({"status": "CANCELLED"}),
                    VideoJobStatus::Cancelled,
                ),
                (
                    serde_json::json!({"status": "FAILED", "failure": "no", "failureCode": "X"}),
                    VideoJobStatus::Failed {
                        reason: "no (X)".to_string(),
                    },
                ),
            ] {
                server.enqueue_json(200, answer);
                assert_eq!(runway.check_status(&job).unwrap(), status);
            }
            server.enqueue_json(200, serde_json::json!({"status": "SOMETHING_NEW"}));
            assert!(runway.check_status(&job).is_err());

            let before = server.request_count();
            let elsewhere = VideoJob::new("../organization", "runway");
            assert!(runway.check_status(&elsewhere).is_err());
            for (config, setting) in [
                (VideoGenConfig::default().with_fps(24), "fps"),
                (
                    VideoGenConfig::default().with_duration_seconds(4.5),
                    "duration_seconds",
                ),
                (
                    VideoGenConfig::default().with_resolution(VideoResolution::UHD4K),
                    "resolution",
                ),
            ] {
                let error = runway.submit_job("a cat", &config).unwrap_err();
                assert!(error.to_string().contains(setting));
            }
            assert_eq!(server.request_count(), before, "nothing was asked");
        }

        #[test]
        fn replicate_takes_the_inputs_that_the_model_names() {
            let server = MockHttpServer::start();
            server.enqueue_json(201, serde_json::json!({"id": "abc", "status": "starting"}));
            let replicate = ReplicateVideoProvider::new("k", "owner/model")
                .with_endpoint(server.url())
                .with_input("num_frames", 81)
                .with_input("aspect_ratio", "21:9");
            let config = VideoGenConfig::default().with_duration_seconds(6.0);
            let job = replicate.submit_job("a cat", &config).unwrap();
            let body = sent(&server);
            assert_eq!(body["version"], "owner/model");
            let input = serde_json::json!(
                {"prompt": "a cat", "duration": 6, "num_frames": 81, "aspect_ratio": "21:9"}
            );
            assert_eq!(body["input"], input);
            server.enqueue_json(200, serde_json::json!({"status": "processing"}));
            let working = VideoJobStatus::Processing { progress_pct: None };
            assert_eq!(replicate.check_status(&job).unwrap(), working);
            server.enqueue_json(
                200,
                serde_json::json!({"status": "failed", "error": "no GPU"}),
            );
            let reason = "no GPU".to_string();
            let status = replicate.check_status(&job).unwrap();
            assert_eq!(status, VideoJobStatus::Failed { reason });
        }

        #[test]
        fn the_video_comes_from_where_it_is_kept_and_the_key_only_goes_home() {
            let job = VideoJob::new("abc", "p");
            let download = |address: &str| {
                let task = serde_json::json!({"output": [address]}).to_string();
                let client =
                    CannedHttpClient::sequence(vec![(200, task.into()), (200, b"mp4".to_vec())]);
                let replicate = ReplicateVideoProvider::new("k", "owner/model");
                let video = replicate.download_with(&client, &job).unwrap();
                assert_eq!(video.bytes, b"mp4");
                client
                    .seen()
                    .headers
                    .iter()
                    .any(|(k, _)| k == "Authorization")
            };
            assert!(download("https://replicate.delivery/a.mp4"));
            assert!(!download("https://elsewhere.test/a.mp4"));
            assert!(!download("https://replicate.delivery.elsewhere.test/a.mp4"));

            let task = serde_json::json!({"output": ["https://cdn.test/a.mp4"]}).to_string();
            let client = CannedHttpClient::sequence(vec![
                (200, task.into()),
                (200, vec![0x1a, 0x45, 0xdf, 0xa3]),
            ]);
            let video = RunwayProvider::new("k").download_with(&client, &job);
            assert_eq!(video.unwrap().format, VideoFormat::WebM);
            let removed = r#"{"output": null, "data_removed": true}"#;
            let client = CannedHttpClient::new(200, removed);
            let gone = ReplicateVideoProvider::new("k", "m").download_with(&client, &job);
            assert!(gone.unwrap_err().to_string().contains("hour"));
        }

        #[test]
        fn sora_says_that_it_is_closed() {
            let sora = SoraProvider::new("k");
            let error = sora.submit_job("a cat", &VideoGenConfig::default());
            assert!(error.unwrap_err().to_string().contains("closed"));
        }

        /// The video-analysis example of `docs/GUIDE.md` section 121, as code
        /// that runs. That example called `VideoAnalyzer::new(VideoConfig { .. })`
        /// and `analyze("meeting.mp4")` and used a `FrameAnnotation` type,
        /// none of which exist.
        #[test]
        fn the_guides_video_analysis_example_runs() {
            let analyzer = VideoAnalyzer::new(
                VideoAnalysisConfig::default()
                    .with_extraction_strategy(FrameExtractionStrategy::FixedInterval {
                        interval_ms: 2_000,
                    })
                    .with_max_frames(30),
            );

            let timestamps = analyzer.compute_frame_timestamps(10_000).unwrap();
            assert_eq!(timestamps, vec![0, 2_000, 4_000, 6_000, 8_000, 10_000]);

            let describe = |ts: u64| -> String {
                if ts < 6_000 {
                    "Slide with the agenda".to_string()
                } else {
                    "Whiteboard sketch".to_string()
                }
            };
            let frames: Vec<FrameDescription> = timestamps
                .iter()
                .enumerate()
                .map(|(i, &ts)| FrameDescription {
                    frame_index: i,
                    timestamp_ms: ts,
                    description: describe(ts),
                    objects_detected: Vec::new(),
                    confidence: if ts == 6_000 { 0.9 } else { 0.5 },
                })
                .collect();

            let result = analyzer.analyze_frames(frames, 10_000);
            assert_eq!(result.frames_analyzed, 6);
            assert_eq!(result.video_duration_ms, 10_000);

            // Consecutive frames with one description are one segment.
            assert_eq!(result.timeline.len(), 2);
            assert_eq!(result.timeline[0].start_ms, 0);
            assert_eq!(result.timeline[0].end_ms, 6_000);
            assert_eq!(result.timeline[0].description, "Slide with the agenda");
            assert_eq!(result.timeline[1].start_ms, 6_000);
            assert_eq!(result.timeline[1].end_ms, 10_000);
            assert_eq!(result.timeline[1].description, "Whiteboard sketch");

            // Only the frame above 0.7 is a key moment.
            assert_eq!(result.key_moments.len(), 1);
            assert_eq!(result.key_moments[0].timestamp_ms, 6_000);
            assert!(result.summary.starts_with("Slide with the agenda. "));
            assert!(result.summary.ends_with("Whiteboard sketch"));
        }

        // -- Mock helpers for testing ----------------------------------------

        /// A mock image generation provider that returns synthetic images.
        struct MockImageProvider {
            name: String,
            formats: Vec<ImageFormat>,
        }

        impl MockImageProvider {
            fn new(name: &str) -> Self {
                Self {
                    name: name.to_string(),
                    formats: vec![ImageFormat::Png, ImageFormat::Jpeg],
                }
            }
        }

        impl ImageGenerationProvider for MockImageProvider {
            fn generate_image(
                &self,
                prompt: &str,
                config: &ImageGenConfig,
            ) -> Result<GeneratedImage, AiError> {
                config.validate()?;
                if prompt.is_empty() {
                    return Err(MediaGenerationError::InvalidParams {
                        param: "prompt".to_string(),
                        reason: "prompt cannot be empty".to_string(),
                    }
                    .into());
                }
                Ok(GeneratedImage {
                    bytes: vec![0x89, 0x50, 0x4E, 0x47], // PNG magic bytes
                    format: ImageFormat::Png,
                    width: config.width,
                    height: config.height,
                    revised_prompt: Some(format!("mock revision of: {}", prompt)),
                    seed: config.seed,
                    generation_time_ms: 150,
                })
            }

            fn provider_name(&self) -> &str {
                &self.name
            }

            fn supported_formats(&self) -> Vec<ImageFormat> {
                self.formats.clone()
            }
        }

        /// A mock image edit provider that returns synthetic edited images.
        struct MockEditProvider;

        impl ImageEditProvider for MockEditProvider {
            fn edit_image(
                &self,
                image: &[u8],
                config: &ImageEditConfig,
            ) -> Result<GeneratedImage, AiError> {
                config.validate()?;
                if image.is_empty() {
                    return Err(MediaGenerationError::InvalidParams {
                        param: "image".to_string(),
                        reason: "source image cannot be empty".to_string(),
                    }
                    .into());
                }
                Ok(GeneratedImage {
                    bytes: vec![0xFF, 0xD8, 0xFF, 0xE0], // JPEG magic bytes
                    format: ImageFormat::Jpeg,
                    width: 512,
                    height: 512,
                    revised_prompt: None,
                    seed: None,
                    generation_time_ms: 200,
                })
            }
        }

        /// A mock video generation provider with controllable job state.
        struct MockVideoProvider {
            name: String,
            /// Controls what status `check_status` returns.
            simulated_status: VideoJobStatus,
        }

        impl MockVideoProvider {
            fn new(name: &str, status: VideoJobStatus) -> Self {
                Self {
                    name: name.to_string(),
                    simulated_status: status,
                }
            }
        }

        impl VideoGenerationProvider for MockVideoProvider {
            fn submit_job(
                &self,
                prompt: &str,
                config: &VideoGenConfig,
            ) -> Result<VideoJob, AiError> {
                config.validate()?;
                if prompt.is_empty() {
                    return Err(MediaGenerationError::InvalidParams {
                        param: "prompt".to_string(),
                        reason: "prompt cannot be empty".to_string(),
                    }
                    .into());
                }
                Ok(VideoJob::new(
                    format!("mock-job-{}", prompt.len()),
                    &self.name,
                ))
            }

            fn check_status(&self, _job: &VideoJob) -> Result<VideoJobStatus, AiError> {
                Ok(self.simulated_status.clone())
            }

            fn download_result(&self, job: &VideoJob) -> Result<GeneratedVideo, AiError> {
                if !matches!(self.simulated_status, VideoJobStatus::Complete) {
                    return Err(MediaGenerationError::GenerationFailed {
                        provider: self.name.clone(),
                        reason: format!(
                            "job {} is not complete (status: {})",
                            job.job_id, self.simulated_status
                        ),
                    }
                    .into());
                }
                Ok(GeneratedVideo {
                    bytes: vec![0x00, 0x00, 0x00, 0x1C, 0x66, 0x74, 0x79, 0x70], // MP4 ftyp
                    format: VideoFormat::Mp4,
                    generation_time_ms: 30000,
                })
            }

            fn provider_name(&self) -> &str {
                &self.name
            }
        }

        // ====================================================================
        // 4.1 Image Generation Tests
        // ====================================================================

        #[test]
        fn test_image_gen_config_defaults() {
            let config = ImageGenConfig::default();
            assert_eq!(config.width, 1024);
            assert_eq!(config.height, 1024);
            assert_eq!(config.quality, ImageQuality::Standard);
            assert_eq!(config.num_images, 1);
            assert!(config.style.is_none());
            assert!(config.negative_prompt.is_none());
            assert!(config.seed.is_none());
            assert!(config.guidance_scale.is_none());
        }

        #[test]
        fn test_image_gen_config_validate_ok() {
            let config = ImageGenConfig::default();
            assert!(config.validate().is_ok());
        }

        #[test]
        fn test_image_gen_config_validate_zero_width() {
            let config = ImageGenConfig {
                width: 0,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("width"));
        }

        #[test]
        fn test_image_gen_config_validate_zero_height() {
            let config = ImageGenConfig {
                height: 0,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("height"));
        }

        #[test]
        fn test_image_gen_config_validate_oversized() {
            let config = ImageGenConfig {
                width: 9999,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("width"));
            assert!(err.to_string().contains("exceeds"));
        }

        #[test]
        fn test_image_gen_config_validate_zero_num_images() {
            let config = ImageGenConfig {
                num_images: 0,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("num_images"));
        }

        #[test]
        fn test_image_gen_config_validate_too_many_images() {
            let config = ImageGenConfig {
                num_images: 11,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("num_images"));
        }

        #[test]
        fn test_image_gen_config_validate_bad_guidance() {
            let config = ImageGenConfig {
                guidance_scale: Some(51.0),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("guidance_scale"));
        }

        #[test]
        fn test_image_style_display() {
            assert_eq!(ImageStyle::Natural.to_string(), "natural");
            assert_eq!(ImageStyle::Vivid.to_string(), "vivid");
            assert_eq!(ImageStyle::Artistic.to_string(), "artistic");
            assert_eq!(ImageStyle::Photorealistic.to_string(), "photorealistic");
            assert_eq!(ImageStyle::Anime.to_string(), "anime");
            assert_eq!(ImageStyle::Digital.to_string(), "digital");
        }

        #[test]
        fn test_image_quality_display() {
            assert_eq!(ImageQuality::Draft.to_string(), "draft");
            assert_eq!(ImageQuality::Standard.to_string(), "standard");
            assert_eq!(ImageQuality::HD.to_string(), "hd");
            assert_eq!(ImageQuality::UltraHD.to_string(), "ultra_hd");
        }

        #[test]
        fn test_image_format_display() {
            assert_eq!(ImageFormat::Png.to_string(), "png");
            assert_eq!(ImageFormat::Jpeg.to_string(), "jpeg");
            assert_eq!(ImageFormat::WebP.to_string(), "webp");
            assert_eq!(ImageFormat::Svg.to_string(), "svg");
        }

        #[test]
        fn test_mock_image_provider_generate() {
            let provider = MockImageProvider::new("test-img");
            let config = ImageGenConfig {
                width: 512,
                height: 512,
                seed: Some(42),
                ..Default::default()
            };
            let result = provider.generate_image("a cat", &config).unwrap();
            assert_eq!(result.width, 512);
            assert_eq!(result.height, 512);
            assert_eq!(result.format, ImageFormat::Png);
            assert_eq!(result.seed, Some(42));
            assert!(result.revised_prompt.is_some());
            assert!(result.generation_time_ms > 0);
            assert!(!result.bytes.is_empty());
        }

        #[test]
        fn test_mock_image_provider_empty_prompt() {
            let provider = MockImageProvider::new("test-img");
            let config = ImageGenConfig::default();
            let err = provider.generate_image("", &config).unwrap_err();
            assert!(err.to_string().contains("prompt"));
        }

        #[test]
        fn test_image_provider_name_and_formats() {
            let provider = MockImageProvider::new("my-provider");
            assert_eq!(provider.provider_name(), "my-provider");
            let formats = provider.supported_formats();
            assert!(formats.contains(&ImageFormat::Png));
            assert!(formats.contains(&ImageFormat::Jpeg));
        }

        // -- Concrete provider construction ----------------------------------

        #[test]
        fn test_sd_provider_defaults() {
            let p = StableDiffusionProvider::new("sk-stability");
            assert_eq!(p.api_key, "sk-stability");
            assert!(p.model.contains("stable-diffusion"));
            assert!(p.endpoint.contains("stability.ai"));
            assert_eq!(p.provider_name(), "stable-diffusion");
        }

        #[test]
        fn test_sd_provider_builder() {
            let p = StableDiffusionProvider::new("key")
                .with_model("sd-turbo")
                .with_endpoint("http://custom");
            assert_eq!(p.model, "sd-turbo");
            assert_eq!(p.endpoint, "http://custom");
        }

        // -- Image Provider Router -------------------------------------------

        #[test]
        fn test_image_router_register_resolve() {
            let mut router = ImageProviderRouter::new();
            router.register(Box::new(MockImageProvider::new("alpha")));
            router.register(Box::new(MockImageProvider::new("beta")));

            assert!(router.resolve("alpha").is_some());
            assert!(router.resolve("beta").is_some());
            assert!(router.resolve("gamma").is_none());

            let names = router.provider_names();
            assert_eq!(names.len(), 2);
            assert!(names.contains(&"alpha".to_string()));
            assert!(names.contains(&"beta".to_string()));
        }

        #[test]
        fn test_image_router_generate_success() {
            let mut router = ImageProviderRouter::new();
            router.register(Box::new(MockImageProvider::new("mock")));

            let config = ImageGenConfig::default();
            let result = router.generate("mock", "a sunset", &config).unwrap();
            assert_eq!(result.width, 1024);
            assert_eq!(result.format, ImageFormat::Png);
        }

        #[test]
        fn test_image_router_generate_unknown_provider() {
            let router = ImageProviderRouter::new();
            let config = ImageGenConfig::default();
            let err = router
                .generate("nonexistent", "prompt", &config)
                .unwrap_err();
            assert!(err.to_string().contains("nonexistent"));
        }

        #[test]
        fn test_image_router_debug() {
            let router = ImageProviderRouter::new();
            let debug = format!("{:?}", router);
            assert!(debug.contains("ImageProviderRouter"));
        }

        // ====================================================================
        // 4.2 Image Editing Tests
        // ====================================================================

        #[test]
        fn test_image_edit_config_defaults() {
            let config = ImageEditConfig::default();
            assert_eq!(config.operation, ImageEditOperation::Variation);
            assert!(config.prompt.is_empty());
            assert!(config.mask.is_none());
            assert!(config.strength.is_none() && config.guidance_scale.is_none());
        }

        #[test]
        fn test_image_edit_config_validate_empty_prompt() {
            let config = ImageEditConfig::default();
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("prompt"));
        }

        #[test]
        fn test_image_edit_config_validate_bad_strength() {
            let config = ImageEditConfig {
                prompt: "edit me".to_string(),
                strength: Some(1.5),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("strength"));
        }

        #[test]
        fn test_image_edit_config_validate_bad_guidance() {
            let config = ImageEditConfig {
                prompt: "edit me".to_string(),
                guidance_scale: Some(-1.0),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("guidance_scale"));
        }

        #[test]
        fn test_image_edit_config_inpaint_requires_mask() {
            let config = ImageEditConfig {
                operation: ImageEditOperation::Inpaint,
                prompt: "fill this area".to_string(),
                mask: None,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("mask"));
            assert!(err.to_string().contains("inpaint"));
        }

        #[test]
        fn test_image_edit_config_outpaint_requires_mask() {
            let config = ImageEditConfig {
                operation: ImageEditOperation::Outpaint,
                prompt: "extend the scene".to_string(),
                mask: None,
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("mask"));
        }

        #[test]
        fn test_image_edit_config_inpaint_with_mask_ok() {
            let config = ImageEditConfig {
                operation: ImageEditOperation::Inpaint,
                prompt: "fill with flowers".to_string(),
                mask: Some(vec![0xFF; 100]),
                ..Default::default()
            };
            assert!(config.validate().is_ok());
        }

        #[test]
        fn test_image_edit_operation_display() {
            assert_eq!(ImageEditOperation::Inpaint.to_string(), "inpaint");
            assert_eq!(ImageEditOperation::Outpaint.to_string(), "outpaint");
            assert_eq!(
                ImageEditOperation::StyleTransfer.to_string(),
                "style_transfer"
            );
            assert_eq!(ImageEditOperation::Upscale.to_string(), "upscale");
            assert_eq!(
                ImageEditOperation::RemoveBackground.to_string(),
                "remove_background"
            );
            assert_eq!(ImageEditOperation::Variation.to_string(), "variation");
        }

        #[test]
        fn test_mock_edit_provider_success() {
            let provider = MockEditProvider;
            let config = ImageEditConfig {
                operation: ImageEditOperation::Variation,
                prompt: "make it blue".to_string(),
                ..Default::default()
            };
            let image = vec![0x89, 0x50, 0x4E, 0x47]; // some image bytes
            let result = provider.edit_image(&image, &config).unwrap();
            assert_eq!(result.format, ImageFormat::Jpeg);
            assert_eq!(result.width, 512);
            assert_eq!(result.height, 512);
        }

        #[test]
        fn test_mock_edit_provider_empty_image() {
            let provider = MockEditProvider;
            let config = ImageEditConfig {
                prompt: "edit".to_string(),
                ..Default::default()
            };
            let err = provider.edit_image(&[], &config).unwrap_err();
            assert!(err.to_string().contains("image"));
        }

        // ====================================================================
        // 4.3 Video Generation Tests
        // ====================================================================

        #[test]
        fn test_video_gen_config_defaults() {
            let config = VideoGenConfig::default();
            assert!(config.duration_seconds.is_none() && config.fps.is_none());
            assert!(config.resolution.is_none());
            assert_eq!(config.aspect_ratio, AspectRatio::Widescreen);
            assert!(config.style.is_none());
            assert!(config.seed.is_none());
            assert!(config.image_prompt.is_none());
        }

        #[test]
        fn test_video_gen_config_validate_ok() {
            let config = VideoGenConfig::default();
            assert!(config.validate().is_ok());
        }

        #[test]
        fn test_video_gen_config_validate_zero_duration() {
            let config = VideoGenConfig {
                duration_seconds: Some(0.0),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("duration"));
        }

        #[test]
        fn test_video_gen_config_validate_negative_duration() {
            let config = VideoGenConfig {
                duration_seconds: Some(-5.0),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("duration"));
        }

        #[test]
        fn test_video_gen_config_validate_too_long() {
            let config = VideoGenConfig {
                duration_seconds: Some(200.0),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("duration"));
            assert!(err.to_string().contains("out of range"));
        }

        #[test]
        fn test_video_gen_config_validate_zero_fps() {
            let config = VideoGenConfig {
                fps: Some(0),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("fps"));
        }

        #[test]
        fn test_video_gen_config_validate_custom_aspect_zero() {
            let config = VideoGenConfig {
                aspect_ratio: AspectRatio::Custom(0, 9),
                ..Default::default()
            };
            let err = config.validate().unwrap_err();
            assert!(err.to_string().contains("aspect_ratio"));
        }

        #[test]
        fn test_video_resolution_display() {
            assert_eq!(VideoResolution::SD480.to_string(), "480p");
            assert_eq!(VideoResolution::HD720.to_string(), "720p");
            assert_eq!(VideoResolution::FHD1080.to_string(), "1080p");
            assert_eq!(VideoResolution::UHD4K.to_string(), "4K");
        }

        #[test]
        fn test_aspect_ratio_display() {
            assert_eq!(AspectRatio::Square.to_string(), "1:1");
            assert_eq!(AspectRatio::Landscape.to_string(), "4:3");
            assert_eq!(AspectRatio::Portrait.to_string(), "3:4");
            assert_eq!(AspectRatio::Widescreen.to_string(), "16:9");
            assert_eq!(AspectRatio::Custom(21, 9).to_string(), "21:9");
        }

        #[test]
        fn test_video_format_display() {
            assert_eq!(VideoFormat::Mp4.to_string(), "mp4");
            assert_eq!(VideoFormat::WebM.to_string(), "webm");
            assert_eq!(VideoFormat::Gif.to_string(), "gif");
        }

        #[test]
        fn test_video_job_status_display() {
            assert_eq!(VideoJobStatus::Queued.to_string(), "queued");
            assert_eq!(
                VideoJobStatus::Processing {
                    progress_pct: Some(45.5)
                }
                .to_string(),
                "processing (45.5%)"
            );
            assert_eq!(VideoJobStatus::Complete.to_string(), "complete");
            assert_eq!(
                VideoJobStatus::Failed {
                    reason: "oom".to_string()
                }
                .to_string(),
                "failed: oom"
            );
            assert_eq!(VideoJobStatus::Cancelled.to_string(), "cancelled");
        }

        #[test]
        fn test_video_job_creation() {
            let job = VideoJob::new("job-123", "test-provider");
            assert_eq!(job.job_id, "job-123");
            assert_eq!(job.provider, "test-provider");
            assert_eq!(job.status, VideoJobStatus::Queued);
            assert!(job.created_at > 0);
            assert!(job.updated_at > 0);
        }

        #[test]
        fn test_video_job_is_terminal() {
            let mut job = VideoJob::new("j", "p");
            assert!(!job.is_terminal());

            job.status = VideoJobStatus::Processing {
                progress_pct: Some(50.0),
            };
            assert!(!job.is_terminal());

            job.status = VideoJobStatus::Complete;
            assert!(job.is_terminal());

            job.status = VideoJobStatus::Failed {
                reason: "error".to_string(),
            };
            assert!(job.is_terminal());

            job.status = VideoJobStatus::Cancelled;
            assert!(job.is_terminal());
        }

        // -- Video job lifecycle: queued -> processing -> complete ------------

        #[test]
        fn test_video_job_lifecycle_complete() {
            let provider = MockVideoProvider::new("mock-vid", VideoJobStatus::Complete);
            let config = VideoGenConfig::default();

            let job = provider.submit_job("a flying car", &config).unwrap();
            assert_eq!(job.status, VideoJobStatus::Queued);
            assert_eq!(job.provider, "mock-vid");

            let status = provider.check_status(&job).unwrap();
            assert_eq!(status, VideoJobStatus::Complete);

            let video = provider.download_result(&job).unwrap();
            assert_eq!(video.format, VideoFormat::Mp4);
            assert!(!video.bytes.is_empty());
        }

        // -- Video job lifecycle: queued -> failed ----------------------------

        #[test]
        fn test_video_job_lifecycle_failed() {
            let provider = MockVideoProvider::new(
                "mock-vid-fail",
                VideoJobStatus::Failed {
                    reason: "GPU OOM".to_string(),
                },
            );
            let config = VideoGenConfig::default();

            let job = provider.submit_job("complex scene", &config).unwrap();
            assert_eq!(job.status, VideoJobStatus::Queued);

            let status = provider.check_status(&job).unwrap();
            match status {
                VideoJobStatus::Failed { reason } => assert_eq!(reason, "GPU OOM"),
                other => panic!("expected Failed, got {:?}", other),
            }

            // Downloading from a non-complete job should fail
            let err = provider.download_result(&job).unwrap_err();
            assert!(err.to_string().contains("not complete"));
        }

        #[test]
        fn test_video_provider_empty_prompt() {
            let provider = MockVideoProvider::new("mock", VideoJobStatus::Queued);
            let config = VideoGenConfig::default();
            let err = provider.submit_job("", &config).unwrap_err();
            assert!(err.to_string().contains("prompt"));
        }

        // -- Video Provider Router -------------------------------------------

        #[test]
        fn test_video_router_register_resolve() {
            let mut router = VideoProviderRouter::new();
            router.register(Box::new(MockVideoProvider::new(
                "vid-a",
                VideoJobStatus::Queued,
            )));
            router.register(Box::new(MockVideoProvider::new(
                "vid-b",
                VideoJobStatus::Complete,
            )));

            assert!(router.resolve("vid-a").is_some());
            assert!(router.resolve("vid-b").is_some());
            assert!(router.resolve("vid-c").is_none());

            let names = router.provider_names();
            assert_eq!(names.len(), 2);
        }

        #[test]
        fn test_video_router_submit_success() {
            let mut router = VideoProviderRouter::new();
            router.register(Box::new(MockVideoProvider::new(
                "mock-router",
                VideoJobStatus::Queued,
            )));
            let config = VideoGenConfig::default();
            let job = router
                .submit("mock-router", "a dancing robot", &config)
                .unwrap();
            assert_eq!(job.provider, "mock-router");
            assert_eq!(job.status, VideoJobStatus::Queued);
        }

        #[test]
        fn test_video_router_submit_unknown_provider() {
            let router = VideoProviderRouter::new();
            let config = VideoGenConfig::default();
            let err = router.submit("nonexistent", "prompt", &config).unwrap_err();
            assert!(err.to_string().contains("nonexistent"));
        }

        #[test]
        fn test_video_router_debug() {
            let router = VideoProviderRouter::new();
            let debug = format!("{:?}", router);
            assert!(debug.contains("VideoProviderRouter"));
        }

        // ====================================================================
        // 9.3 Video Frame Analysis Tests
        // ====================================================================

        #[test]
        fn each_frame_is_asked_about_with_the_prompt_of_the_configuration() {
            let config = VideoAnalysisConfig::default()
                .with_extraction_strategy(FrameExtractionStrategy::FixedInterval {
                    interval_ms: 50,
                })
                .with_analysis_prompt("What is moving?".to_string());
            let analyzer = VideoAnalyzer::new(config);
            let mut asked = Vec::new();
            let done = analyzer.analyze(100, |moment, prompt| {
                asked.push((moment, prompt.to_string()));
                Ok((format!("a cat at {moment}"), 0.9))
            });
            let prompt = "What is moving?".to_string();
            assert_eq!(asked, [0, 50, 100].map(|moment| (moment, prompt.clone())));
            let done = done.unwrap();
            assert_eq!(done.key_moments.len(), 3);
            assert!(done.summary.contains("a cat at 50"));

            let empty = VideoGenConfig::default().with_image_prompt(Some(Vec::new()));
            assert!(empty
                .validate()
                .unwrap_err()
                .to_string()
                .contains("image_prompt"));
        }

        #[test]
        fn test_video_analysis_config_defaults() {
            let config = VideoAnalysisConfig::default();
            assert_eq!(config.max_frames, 20);
            assert_eq!(config.analysis_prompt, "Describe this frame");
            assert!(config.include_timestamps);
            assert_eq!(config.output_format, AnalysisOutputFormat::Summary);
            match &config.extraction_strategy {
                FrameExtractionStrategy::Uniform { count } => assert_eq!(*count, 10),
                other => panic!("expected Uniform(10), got {:?}", other),
            }
        }

        #[test]
        fn test_frame_extraction_strategy_all_variants() {
            // Verify all variants can be constructed and debug-printed.
            let fixed = FrameExtractionStrategy::FixedInterval { interval_ms: 500 };
            let scene = FrameExtractionStrategy::SceneChange { threshold: 0.3 };
            let keyframe = FrameExtractionStrategy::KeyframeOnly;
            let uniform = FrameExtractionStrategy::Uniform { count: 5 };

            let dbg_fixed = format!("{:?}", fixed);
            assert!(dbg_fixed.contains("FixedInterval"));
            assert!(dbg_fixed.contains("500"));

            let dbg_scene = format!("{:?}", scene);
            assert!(dbg_scene.contains("SceneChange"));
            assert!(dbg_scene.contains("0.3"));

            let dbg_kf = format!("{:?}", keyframe);
            assert!(dbg_kf.contains("KeyframeOnly"));

            let dbg_uni = format!("{:?}", uniform);
            assert!(dbg_uni.contains("Uniform"));
            assert!(dbg_uni.contains("5"));
        }

        #[test]
        fn test_analysis_output_format_all_variants() {
            assert_eq!(AnalysisOutputFormat::Summary, AnalysisOutputFormat::Summary);
            assert_eq!(
                AnalysisOutputFormat::Detailed,
                AnalysisOutputFormat::Detailed
            );
            assert_eq!(
                AnalysisOutputFormat::Timeline,
                AnalysisOutputFormat::Timeline
            );
            assert_eq!(
                AnalysisOutputFormat::KeyMoments,
                AnalysisOutputFormat::KeyMoments
            );
            // All four are distinct from each other.
            assert_ne!(
                AnalysisOutputFormat::Summary,
                AnalysisOutputFormat::Detailed
            );
            assert_ne!(
                AnalysisOutputFormat::Timeline,
                AnalysisOutputFormat::KeyMoments
            );
        }

        #[test]
        fn test_video_analyzer_compute_timestamps_uniform() {
            let config = VideoAnalysisConfig {
                extraction_strategy: FrameExtractionStrategy::Uniform { count: 5 },
                max_frames: 20,
                ..Default::default()
            };
            let analyzer = VideoAnalyzer::new(config);
            let ts = analyzer.compute_frame_timestamps(10000).unwrap();
            assert_eq!(ts.len(), 5);
            assert_eq!(ts[0], 0);
            assert_eq!(*ts.last().unwrap(), 10000);
            // Should be evenly spaced: 0, 2500, 5000, 7500, 10000
            assert_eq!(ts[1], 2500);
            assert_eq!(ts[2], 5000);
            assert_eq!(ts[3], 7500);
        }

        #[test]
        fn test_video_analyzer_compute_timestamps_fixed_interval() {
            let config = VideoAnalysisConfig {
                extraction_strategy: FrameExtractionStrategy::FixedInterval { interval_ms: 3000 },
                max_frames: 20,
                ..Default::default()
            };
            let analyzer = VideoAnalyzer::new(config);
            let ts = analyzer.compute_frame_timestamps(10000).unwrap();
            // 0, 3000, 6000, 9000 (next would be 12000 > 10000)
            assert_eq!(ts, vec![0, 3000, 6000, 9000]);
        }

        #[test]
        fn what_takes_a_look_at_the_video_is_refused() {
            for strategy in [
                FrameExtractionStrategy::KeyframeOnly,
                FrameExtractionStrategy::SceneChange { threshold: 0.3 },
            ] {
                let config = VideoAnalysisConfig::default().with_extraction_strategy(strategy);
                let error = VideoAnalyzer::new(config).compute_frame_timestamps(20_000);
                assert!(error.unwrap_err().to_string().contains("video decoder"));
            }
        }

        #[test]
        fn test_video_analyzer_analyze_frames() {
            let analyzer = VideoAnalyzer::with_defaults();
            let frames = vec![
                FrameDescription {
                    frame_index: 0,
                    timestamp_ms: 0,
                    description: "A park at dawn".to_string(),
                    objects_detected: vec!["tree".to_string(), "bench".to_string()],
                    confidence: 0.9,
                },
                FrameDescription {
                    frame_index: 1,
                    timestamp_ms: 5000,
                    description: "A dog running".to_string(),
                    objects_detected: vec!["dog".to_string()],
                    confidence: 0.85,
                },
                FrameDescription {
                    frame_index: 2,
                    timestamp_ms: 10000,
                    description: "Sunset over lake".to_string(),
                    objects_detected: vec!["lake".to_string(), "sun".to_string()],
                    confidence: 0.5,
                },
            ];

            let result = analyzer.analyze_frames(frames, 15000);

            assert_eq!(result.video_duration_ms, 15000);
            assert_eq!(result.frames_analyzed, 3);
            assert_eq!(result.frame_descriptions.len(), 3);

            // Summary should contain all descriptions
            assert!(result.summary.contains("A park at dawn"));
            assert!(result.summary.contains("A dog running"));
            assert!(result.summary.contains("Sunset over lake"));

            // Key moments: only frames with confidence > 0.7
            assert_eq!(result.key_moments.len(), 2);
            assert_eq!(result.key_moments[0].timestamp_ms, 0);
            assert_eq!(result.key_moments[1].timestamp_ms, 5000);

            // Timeline: 3 distinct descriptions -> 3 segments
            assert_eq!(result.timeline.len(), 3);
            assert_eq!(result.timeline[0].start_ms, 0);
            assert_eq!(result.timeline[0].end_ms, 5000);
            assert_eq!(result.timeline[1].start_ms, 5000);
            assert_eq!(result.timeline[1].end_ms, 10000);
            assert_eq!(result.timeline[2].start_ms, 10000);
            assert_eq!(result.timeline[2].end_ms, 15000);
        }

        #[test]
        fn test_frame_description_construction() {
            let fd = FrameDescription {
                frame_index: 3,
                timestamp_ms: 7500,
                description: "A car on a highway".to_string(),
                objects_detected: vec!["car".to_string(), "road".to_string(), "sign".to_string()],
                confidence: 0.92,
            };
            assert_eq!(fd.frame_index, 3);
            assert_eq!(fd.timestamp_ms, 7500);
            assert_eq!(fd.description, "A car on a highway");
            assert_eq!(fd.objects_detected.len(), 3);
            assert!(fd.objects_detected.contains(&"car".to_string()));
            assert!((fd.confidence - 0.92).abs() < f64::EPSILON);
        }

        #[test]
        fn test_key_moment_construction() {
            let km = KeyMoment {
                timestamp_ms: 12000,
                description: "Explosion in the background".to_string(),
                importance: 0.95,
            };
            assert_eq!(km.timestamp_ms, 12000);
            assert_eq!(km.description, "Explosion in the background");
            assert!((km.importance - 0.95).abs() < f64::EPSILON);
        }

        #[test]
        fn test_video_analysis_result_summary_generated() {
            let analyzer = VideoAnalyzer::with_defaults();

            // Empty frames => specific message
            let result_empty = analyzer.analyze_frames(vec![], 5000);
            assert_eq!(result_empty.summary, "No frames analysed.");
            assert_eq!(result_empty.frames_analyzed, 0);
            assert!(result_empty.key_moments.is_empty());
            assert!(result_empty.timeline.is_empty());

            // Single frame
            let frames = vec![FrameDescription {
                frame_index: 0,
                timestamp_ms: 0,
                description: "Title card".to_string(),
                objects_detected: vec!["text".to_string()],
                confidence: 0.8,
            }];
            let result_single = analyzer.analyze_frames(frames, 1000);
            assert_eq!(result_single.summary, "Title card");
            assert_eq!(result_single.frames_analyzed, 1);
            assert_eq!(result_single.key_moments.len(), 1);
            assert_eq!(result_single.timeline.len(), 1);
            assert_eq!(result_single.timeline[0].start_ms, 0);
            assert_eq!(result_single.timeline[0].end_ms, 1000);
        }
    }
}

// Re-export everything from the inner module when the feature is enabled.
#[cfg(feature = "media-generation")]
pub use inner::*;
