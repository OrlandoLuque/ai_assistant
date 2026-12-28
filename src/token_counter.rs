//! BPE token counter for precise token counting
//!
//! Provides a pure-Rust byte-level BPE tokenizer alongside the existing
//! approximate character-based estimation from [`crate::context::estimate_tokens`].
//!
//! # Overview
//!
//! - [`ApproximateCounter`] — wraps the existing ~3.5 chars/token heuristic
//! - [`BpeTokenCounter`] — byte-level BPE with the top ~200 merge rules
//! - [`ProviderTokenCounter`] — dispatches to the right counter based on model name
//! - [`TokenBudget`] / [`TokenAllocation`] — helpers for allocating tokens across prompt parts

/// Trait for counting tokens in text.
///
/// # Stability
///
/// New methods may be added to this trait in minor versions with default
/// implementations. Required methods will only change in major versions.
pub trait TokenCounter: Send + Sync {
    /// Count the number of tokens in `text`.
    fn count(&self, text: &str) -> usize;

    /// Count the total tokens across a slice of `(role, content)` messages.
    ///
    /// Implementations should include per-message overhead (formatting tokens).
    fn count_messages(&self, messages: &[(&str, &str)]) -> usize;

    /// Estimate tokens consumed by a single image attachment of dimensions
    /// `(width, height)` for `model_family` (e.g. `"openai"`, `"anthropic"`,
    /// `"gemini"`).
    ///
    /// Default implementation forwards to [`estimate_image_tokens`], which
    /// applies provider-specific formulas:
    /// - **OpenAI tiled**: 85 base + 170 tokens per 512×512 tile.
    /// - **Anthropic**: `ceil(w*h / 750)` tokens (per Anthropic docs).
    /// - **Gemini / generic**: 258 tokens per image (Gemini flat rate) or
    ///   256 tokens per megapixel as a portable approximation.
    ///
    /// Override this if your tokenizer has tighter knowledge of the model.
    fn count_image_tokens(&self, model_family: &str, width: u32, height: u32) -> usize {
        estimate_image_tokens(model_family, width, height)
    }

    /// Sum text + image tokens for a sequence of multimodal messages.
    ///
    /// Each message contributes `count_messages` text tokens plus, for every
    /// attached image, [`Self::count_image_tokens`]. `images` is a slice of
    /// `(width, height, model_family)` triples per attachment; pass an empty
    /// slice for any text-only message.
    fn count_messages_with_images(
        &self,
        messages: &[(&str, &str)],
        per_message_images: &[&[(u32, u32, &str)]],
    ) -> usize {
        let mut total = self.count_messages(messages);
        for imgs in per_message_images {
            for (w, h, family) in imgs.iter() {
                total += self.count_image_tokens(family, *w, *h);
            }
        }
        total
    }
}

/// Provider-aware image-token estimator used by the default
/// `TokenCounter::count_image_tokens` implementation.
///
/// Recognised `model_family` keys (case-insensitive substring match):
/// - `"openai"` / `"gpt"` / `"o1"`/`"o3"`/`"o4"`: 85 base + 170 per 512×512
///   tile (matches OpenAI's published formula for GPT-4o vision).
/// - `"anthropic"` / `"claude"`: `ceil((w*h) / 750)` tokens, the Anthropic
///   published per-image formula. Capped at 1600 tokens (Anthropic's hard
///   limit for very large images).
/// - `"gemini"` / `"google"`: 258 tokens per image (Gemini flat rate).
/// - Anything else: 256 tokens per megapixel, minimum 256.
pub fn estimate_image_tokens(model_family: &str, width: u32, height: u32) -> usize {
    let w = width as u64;
    let h = height as u64;
    let pixels = w.saturating_mul(h);
    let f = model_family.to_ascii_lowercase();

    if f.contains("anthropic") || f.contains("claude") {
        let raw = ((pixels as f64) / 750.0).ceil() as usize;
        return raw.min(1600).max(1);
    }

    if f.contains("openai")
        || f.contains("gpt")
        || f.starts_with("o1")
        || f.starts_with("o3")
        || f.starts_with("o4")
    {
        // OpenAI tiled: 85 base + 170 tokens per 512×512 tile in "high" detail.
        // Tile count = ceil(w/512) * ceil(h/512), bounded to a sensible cap.
        let tiles_w = (w + 511) / 512;
        let tiles_h = (h + 511) / 512;
        let tiles = tiles_w.saturating_mul(tiles_h).min(64) as usize;
        return 85 + 170 * tiles;
    }

    if f.contains("gemini") || f.contains("google") {
        return 258;
    }

    // Generic fallback: 256 tokens / megapixel.
    let mp = (pixels as f64) / 1_000_000.0;
    ((mp * 256.0).ceil() as usize).max(256)
}

// =============================================================================
// ApproximateCounter
// =============================================================================

/// A fast, approximate token counter that delegates to
/// [`crate::context::estimate_tokens`] (~3.5 chars/token).
#[derive(Debug)]
pub struct ApproximateCounter;

impl ApproximateCounter {
    pub fn new() -> Self {
        Self
    }
}

impl TokenCounter for ApproximateCounter {
    fn count(&self, text: &str) -> usize {
        crate::context::estimate_tokens(text)
    }

    fn count_messages(&self, messages: &[(&str, &str)]) -> usize {
        let mut total = 0;
        for (role, content) in messages {
            // ~4 tokens overhead per message for role + formatting
            total += 4;
            total += self.count(role);
            total += self.count(content);
        }
        total
    }
}

// =============================================================================
// BPE merge table
// =============================================================================

/// A single BPE merge rule: (left bytes, right bytes).
///
/// The index in the array is the merge priority (lower = higher priority).
type MergeRule = (&'static [u8], &'static [u8]);

/// Top ~200 most common byte-pair merges for English text, inspired by
/// GPT-style cl100k_base tokenizers. These are ordered by frequency
/// (index 0 = highest priority merge).
const BPE_MERGES: &[MergeRule] = &[
    // Rank 0-9: very common English bigrams and space-prefixed letters
    (b" ", b"t"), // " t"
    (b"t", b"h"), // "th"
    (b" ", b"a"), // " a"
    (b"h", b"e"), // "he"
    (b"i", b"n"), // "in"
    (b"e", b"r"), // "er"
    (b" ", b"s"), // " s"
    (b"r", b"e"), // "re"
    (b"o", b"n"), // "on"
    (b" ", b"c"), // " c"
    // Rank 10-19
    (b"a", b"t"), // "at"
    (b"e", b"n"), // "en"
    (b"n", b"d"), // "nd"
    (b"t", b"i"), // "ti"
    (b"e", b"s"), // "es"
    (b"o", b"r"), // "or"
    (b"t", b"e"), // "te"
    (b" ", b"o"), // " o"
    (b"e", b"d"), // "ed"
    (b"i", b"s"), // "is"
    // Rank 20-29
    (b"i", b"t"), // "it"
    (b"a", b"n"), // "an"
    (b"a", b"r"), // "ar"
    (b"a", b"l"), // "al"
    (b" ", b"b"), // " b"
    (b"o", b"u"), // "ou"
    (b" ", b"w"), // " w"
    (b"l", b"e"), // "le"
    (b" ", b"d"), // " d"
    (b" ", b"f"), // " f"
    // Rank 30-39
    (b"i", b"o"), // "io"
    (b"o", b"t"), // "ot"
    (b" ", b"m"), // " m"
    (b"a", b"s"), // "as"
    (b"e", b"l"), // "el"
    (b"c", b"t"), // "ct"
    (b"n", b"t"), // "nt"
    (b"l", b"l"), // "ll"
    (b" ", b"p"), // " p"
    (b"s", b"t"), // "st"
    // Rank 40-49
    (b" ", b"h"), // " h"
    (b"e", b"c"), // "ec"
    (b"i", b"c"), // "ic"
    (b"i", b"g"), // "ig"
    (b" ", b"i"), // " i"
    (b" ", b"n"), // " n"
    (b"o", b"m"), // "om"
    (b"a", b"d"), // "ad"
    (b"u", b"r"), // "ur"
    (b"i", b"v"), // "iv"
    // Rank 50-59
    (b"e", b"m"), // "em"
    (b"a", b"c"), // "ac"
    (b"o", b"l"), // "ol"
    (b" ", b"e"), // " e"
    (b" ", b"r"), // " r"
    (b"u", b"s"), // "us"
    (b"a", b"g"), // "ag"
    (b" ", b"l"), // " l"
    (b"i", b"l"), // "il"
    (b"e", b"a"), // "ea"
    // Rank 60-69
    (b" ", b"g"), // " g"
    (b"v", b"e"), // "ve"
    (b"u", b"t"), // "ut"
    (b"i", b"d"), // "id"
    (b"u", b"n"), // "un"
    (b"e", b"t"), // "et"
    (b"o", b"w"), // "ow"
    (b"r", b"o"), // "ro"
    (b"l", b"y"), // "ly"
    (b"o", b"f"), // "of"
    // Rank 70-79
    (b"r", b"a"), // "ra"
    (b"r", b"i"), // "ri"
    (b"n", b"e"), // "ne"
    (b"c", b"o"), // "co"
    (b"c", b"e"), // "ce"
    (b"i", b"r"), // "ir"
    (b" ", b"u"), // " u"
    (b"u", b"l"), // "ul"
    (b"a", b"m"), // "am"
    (b"a", b"i"), // "ai"
    // Rank 80-89
    (b"p", b"e"), // "pe"
    (b"s", b"e"), // "se"
    (b"p", b"r"), // "pr"
    (b"u", b"e"), // "ue"
    (b"o", b"s"), // "os"
    (b"s", b"s"), // "ss"
    (b"i", b"m"), // "im"
    (b"a", b"b"), // "ab"
    (b"l", b"a"), // "la"
    (b"p", b"o"), // "po"
    // Rank 90-99
    (b"i", b"e"), // "ie"
    (b"d", b"e"), // "de"
    (b"o", b"d"), // "od"
    (b"u", b"d"), // "ud"
    (b"t", b"r"), // "tr"
    (b"m", b"e"), // "me"
    (b"i", b"a"), // "ia"
    (b"u", b"m"), // "um"
    (b"c", b"h"), // "ch"
    (b"a", b"p"), // "ap"
    // Rank 100-109
    (b"f", b"o"), // "fo"
    (b"l", b"o"), // "lo"
    (b"g", b"e"), // "ge"
    (b"n", b"o"), // "no"
    (b"s", b"h"), // "sh"
    (b"r", b"s"), // "rs"
    (b"p", b"l"), // "pl"
    (b"w", b"a"), // "wa"
    (b"e", b"e"), // "ee"
    (b"o", b"o"), // "oo"
    // Rank 110-119
    (b"w", b"h"), // "wh"
    (b"g", b"h"), // "gh"
    (b"m", b"a"), // "ma"
    (b"i", b"f"), // "if"
    (b"c", b"a"), // "ca"
    (b"d", b"i"), // "di"
    (b"f", b"i"), // "fi"
    (b"b", b"e"), // "be"
    (b"g", b"o"), // "go"
    (b"t", b"o"), // "to"
    // Rank 120-129
    (b"d", b"o"), // "do"
    (b"n", b"g"), // "ng"
    (b"k", b"e"), // "ke"
    (b"w", b"i"), // "wi"
    (b"s", b"i"), // "si"
    (b"b", b"l"), // "bl"
    (b"m", b"o"), // "mo"
    (b"n", b"a"), // "na"
    (b"b", b"o"), // "bo"
    (b"w", b"e"), // "we"
    // Rank 130-139
    (b"d", b"a"), // "da"
    (b"l", b"i"), // "li"
    (b"r", b"u"), // "ru"
    (b"v", b"i"), // "vi"
    (b"h", b"a"), // "ha"
    (b"h", b"i"), // "hi"
    (b"c", b"l"), // "cl"
    (b"g", b"r"), // "gr"
    (b"f", b"r"), // "fr"
    (b"p", b"a"), // "pa"
    // Rank 140-149
    (b"c", b"r"), // "cr"
    (b"s", b"o"), // "so"
    (b"s", b"u"), // "su"
    (b"b", b"u"), // "bu"
    (b"m", b"i"), // "mi"
    (b"n", b"i"), // "ni"
    (b"n", b"s"), // "ns"
    (b"p", b"i"), // "pi"
    (b"d", b"u"), // "du"
    (b"k", b"i"), // "ki"
    // Rank 150-159
    (b"t", b"u"), // "tu"
    (b"s", b"p"), // "sp"
    (b"s", b"c"), // "sc"
    (b"f", b"e"), // "fe"
    (b"g", b"a"), // "ga"
    (b"g", b"i"), // "gi"
    (b"j", b"u"), // "ju"
    (b"w", b"o"), // "wo"
    (b"f", b"l"), // "fl"
    (b"a", b"v"), // "av"
    // Rank 160-169
    (b"r", b"y"), // "ry"
    (b"a", b"w"), // "aw"
    (b"o", b"p"), // "op"
    (b"e", b"x"), // "ex"
    (b"l", b"u"), // "lu"
    (b"b", b"r"), // "br"
    (b"d", b"r"), // "dr"
    (b"c", b"k"), // "ck"
    (b"e", b"p"), // "ep"
    (b"h", b"o"), // "ho"
    // Rank 170-179
    (b"k", b"n"), // "kn"
    (b"m", b"u"), // "mu"
    (b"o", b"v"), // "ov"
    (b"a", b"k"), // "ak"
    (b"v", b"a"), // "va"
    (b"u", b"p"), // "up"
    (b"f", b"u"), // "fu"
    (b"n", b"u"), // "nu"
    (b"g", b"u"), // "gu"
    (b"y", b"o"), // "yo"
    // Rank 180-189
    (b"s", b"w"), // "sw"
    (b"t", b"w"), // "tw"
    (b"i", b"p"), // "ip"
    (b"o", b"c"), // "oc"
    (b"e", b"w"), // "ew"
    (b"a", b"y"), // "ay"
    (b"o", b"g"), // "og"
    (b"u", b"b"), // "ub"
    (b"i", b"x"), // "ix"
    (b"o", b"b"), // "ob"
    // Rank 190-199
    (b"u", b"g"), // "ug"
    (b"e", b"g"), // "eg"
    (b"y", b"s"), // "ys"
    (b"e", b"v"), // "ev"
    (b"a", b"x"), // "ax"
    (b"u", b"c"), // "uc"
    (b"o", b"k"), // "ok"
    (b"i", b"b"), // "ib"
    (b"o", b"x"), // "ox"
    (b"u", b"i"), // "ui"
];

// =============================================================================
// BpeTokenCounter
// =============================================================================

/// A pure-Rust byte-level BPE tokenizer.
///
/// Uses the top ~200 most common BPE merge rules to approximate the
/// token counts produced by GPT-4-class tokenizers (cl100k_base).
#[derive(Debug)]
pub struct BpeTokenCounter {
    /// Precomputed merge table: for each merge rule, the (left, right) byte
    /// sequences and the merged result.
    merges: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>,
}

impl BpeTokenCounter {
    /// Create a new `BpeTokenCounter` with the built-in merge table.
    pub fn new() -> Self {
        let merges = BPE_MERGES
            .iter()
            .map(|(left, right)| {
                let mut merged = left.to_vec();
                merged.extend_from_slice(right);
                (left.to_vec(), right.to_vec(), merged)
            })
            .collect();

        Self { merges }
    }

    /// Encode `text` into BPE tokens, returned as byte sequences.
    pub fn encode(&self, text: &str) -> Vec<Vec<u8>> {
        if text.is_empty() {
            return Vec::new();
        }

        // Start with each byte as its own token
        let mut tokens: Vec<Vec<u8>> = text.bytes().map(|b| vec![b]).collect();

        // Iteratively apply merge rules in priority order
        for (left, right, merged) in &self.merges {
            if tokens.len() <= 1 {
                break;
            }
            tokens = Self::apply_merge(&tokens, left, right, merged);
        }

        tokens
    }

    /// Apply a single merge rule across the token list.
    ///
    /// Scans for adjacent `(left, right)` pairs and replaces them with
    /// `merged`. Returns the new token list.
    fn apply_merge(tokens: &[Vec<u8>], left: &[u8], right: &[u8], merged: &[u8]) -> Vec<Vec<u8>> {
        let mut result = Vec::with_capacity(tokens.len());
        let mut i = 0;

        while i < tokens.len() {
            if i + 1 < tokens.len() && tokens[i] == left && tokens[i + 1] == right {
                result.push(merged.to_vec());
                i += 2;
            } else {
                result.push(tokens[i].clone());
                i += 1;
            }
        }

        result
    }
}

impl TokenCounter for BpeTokenCounter {
    fn count(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    fn count_messages(&self, messages: &[(&str, &str)]) -> usize {
        let mut total = 0;
        for (role, content) in messages {
            // ~4 tokens overhead per message (role markers + formatting)
            total += 4;
            total += self.count(role);
            total += self.count(content);
        }
        total
    }
}

// =============================================================================
// Token Precision Level
// =============================================================================

/// How precise the token counting is for a given model.
/// Used to adjust safety margins dynamically (#10, #11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TokenPrecision {
    /// ~3.5 chars/token heuristic. Error: ±15-20%. Reserve: 20%.
    Approximate,
    /// 200-rule BPE (pure Rust). Error: ±10-15%. Reserve: 15%.
    Bpe,
    /// Exact tokenizer (tiktoken). Error: ±0-1%. Reserve: 10%.
    Precise,
}

impl TokenPrecision {
    /// Recommended response reserve factor (fraction of context to leave for response).
    pub fn reserve_factor(&self) -> f64 {
        match self {
            Self::Approximate => 0.20,
            Self::Bpe => 0.15,
            Self::Precise => 0.10,
        }
    }

    /// The usable fraction of the context window.
    pub fn usable_factor(&self) -> f64 {
        1.0 - self.reserve_factor()
    }
}

// =============================================================================
// TiktokenCounter (precise-tokens feature)
// =============================================================================

/// Exact OpenAI tokenizer via `tiktoken-rs`.
/// Only available with the `precise-tokens` feature flag.
/// Supports cl100k_base (GPT-4, GPT-3.5) and o200k_base (GPT-4o, o1, o3, o4).
#[cfg(feature = "precise-tokens")]
pub struct TiktokenCounter {
    encoding: tiktoken_rs::CoreBPE,
    model_family: String,
}

#[cfg(feature = "precise-tokens")]
impl std::fmt::Debug for TiktokenCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TiktokenCounter")
            .field("model_family", &self.model_family)
            .finish()
    }
}

#[cfg(feature = "precise-tokens")]
impl TiktokenCounter {
    /// Create a tiktoken counter for the given model.
    /// Returns None if the model is not an OpenAI model.
    pub fn for_model(model: &str) -> Option<Self> {
        let name = model.to_lowercase();
        if name.contains("gpt-4o")
            || name.starts_with("o1")
            || name.starts_with("o3")
            || name.starts_with("o4")
        {
            tiktoken_rs::o200k_base().ok().map(|e| Self {
                encoding: e,
                model_family: "o200k_base".into(),
            })
        } else if name.contains("gpt-4") || name.contains("gpt-3.5") || name.contains("gpt4") {
            tiktoken_rs::cl100k_base().ok().map(|e| Self {
                encoding: e,
                model_family: "cl100k_base".into(),
            })
        } else {
            None
        }
    }

    /// Get the model family name.
    pub fn model_family(&self) -> &str {
        &self.model_family
    }
}

#[cfg(feature = "precise-tokens")]
impl TokenCounter for TiktokenCounter {
    fn count(&self, text: &str) -> usize {
        // Max input guard (#1: DoS prevention)
        if text.len() > 1_000_000 {
            // Fallback to heuristic for extremely long texts
            return (text.len() as f64 / 3.5).ceil() as usize;
        }
        self.encoding.encode_with_special_tokens(text).len()
    }

    fn count_messages(&self, messages: &[(&str, &str)]) -> usize {
        let mut total = 0;
        for (role, content) in messages {
            total += 4; // <|im_start|> role \n <|im_end|>
            total += self.count(role);
            total += self.count(content);
        }
        total += 2; // priming tokens
        total
    }
}

// =============================================================================
// ProviderTokenCounter
// =============================================================================

/// Dispatches to the correct [`TokenCounter`] based on model name.
///
/// Priority order:
/// 1. TiktokenCounter (if `precise-tokens` feature, OpenAI models only)
/// 2. BpeTokenCounter (cloud/known models)
/// 3. ApproximateCounter (local/unknown models)
#[derive(Debug)]
pub struct ProviderTokenCounter {
    bpe: BpeTokenCounter,
    approximate: ApproximateCounter,
    #[cfg(feature = "precise-tokens")]
    tiktoken_o200k: Option<TiktokenCounter>,
    #[cfg(feature = "precise-tokens")]
    tiktoken_cl100k: Option<TiktokenCounter>,
}

impl ProviderTokenCounter {
    pub fn new() -> Self {
        Self {
            bpe: BpeTokenCounter::new(),
            approximate: ApproximateCounter::new(),
            #[cfg(feature = "precise-tokens")]
            tiktoken_o200k: tiktoken_rs::o200k_base().ok().map(|e| TiktokenCounter {
                encoding: e,
                model_family: "o200k_base".into(),
            }),
            #[cfg(feature = "precise-tokens")]
            tiktoken_cl100k: tiktoken_rs::cl100k_base().ok().map(|e| TiktokenCounter {
                encoding: e,
                model_family: "cl100k_base".into(),
            }),
        }
    }

    /// Return the appropriate counter for `model`.
    pub fn for_model(&self, model: &str) -> &dyn TokenCounter {
        let name = model.to_lowercase();

        // 1. Try tiktoken (precise, OpenAI only)
        #[cfg(feature = "precise-tokens")]
        {
            if name.contains("gpt-4o")
                || name.starts_with("o1")
                || name.starts_with("o3")
                || name.starts_with("o4")
            {
                if let Some(ref counter) = self.tiktoken_o200k {
                    return counter;
                }
            }
            if name.contains("gpt-4") || name.contains("gpt-3.5") || name.contains("gpt4") {
                if let Some(ref counter) = self.tiktoken_cl100k {
                    return counter;
                }
            }
        }

        // 2. BPE for cloud/known models
        if name.starts_with("gpt-")
            || name.starts_with("gpt4")
            || name.starts_with("o1")
            || name.starts_with("o3")
            || name.starts_with("o4")
            || name.starts_with("claude-")
            || name.starts_with("claude3")
            || name.starts_with("claude4")
            || name.contains("gemini")
            || name.contains("mistral")
            || name.contains("deepseek")
            || name.contains("command-r")
        {
            &self.bpe
        } else {
            // 3. Approximate for local/unknown
            &self.approximate
        }
    }

    /// Get the precision level for a given model.
    pub fn precision_for_model(&self, model: &str) -> TokenPrecision {
        let name = model.to_lowercase();

        #[cfg(feature = "precise-tokens")]
        {
            if (name.contains("gpt-4o")
                || name.starts_with("o1")
                || name.starts_with("o3")
                || name.starts_with("o4"))
                && self.tiktoken_o200k.is_some()
            {
                return TokenPrecision::Precise;
            }
            if (name.contains("gpt-4") || name.contains("gpt-3.5") || name.contains("gpt4"))
                && self.tiktoken_cl100k.is_some()
            {
                return TokenPrecision::Precise;
            }
        }

        if name.starts_with("gpt-")
            || name.starts_with("claude-")
            || name.contains("gemini")
            || name.contains("mistral")
            || name.contains("deepseek")
            || name.contains("command-r")
        {
            TokenPrecision::Bpe
        } else {
            TokenPrecision::Approximate
        }
    }
}

// =============================================================================
// TokenBudget / TokenAllocation
// =============================================================================

/// Describes how to divide a total token budget across prompt sections.
#[derive(Debug)]
pub struct TokenBudget {
    /// Total tokens available.
    pub total: usize,
}

/// The result of splitting a [`TokenBudget`] into sections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenAllocation {
    /// Tokens allocated for the system prompt.
    pub system_tokens: usize,
    /// Tokens allocated for knowledge / RAG context.
    pub knowledge_tokens: usize,
    /// Tokens allocated for conversation history.
    pub history_tokens: usize,
    /// Tokens reserved for the model's response.
    pub response_reserve: usize,
}

impl TokenBudget {
    /// Create a new budget with the given total token count.
    pub fn new(total: usize) -> Self {
        Self { total }
    }

    /// Allocate the budget according to the given percentages (0.0 – 1.0).
    ///
    /// The remainder after `system_pct + knowledge_pct + history_pct` is
    /// reserved for the response.
    ///
    /// # Panics
    ///
    /// Panics if the sum of percentages exceeds 1.0.
    pub fn allocate(
        &self,
        system_pct: f64,
        knowledge_pct: f64,
        history_pct: f64,
    ) -> TokenAllocation {
        let sum = system_pct + knowledge_pct + history_pct;
        assert!(
            sum <= 1.0 + f64::EPSILON,
            "percentages must not exceed 1.0 (got {sum})"
        );

        let system_tokens = (self.total as f64 * system_pct) as usize;
        let knowledge_tokens = (self.total as f64 * knowledge_pct) as usize;
        let history_tokens = (self.total as f64 * history_pct) as usize;
        let response_reserve = self
            .total
            .saturating_sub(system_tokens + knowledge_tokens + history_tokens);

        TokenAllocation {
            system_tokens,
            knowledge_tokens,
            history_tokens,
            response_reserve,
        }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guides_token_counter_example_runs() {
        let text = "Hello, world!";

        let bpe = BpeTokenCounter::new();
        let bpe_count = bpe.count(text);
        assert!(bpe_count > 0 && bpe_count <= text.len(), "got {bpe_count}");

        let approx = ApproximateCounter::new();
        let approx_count = approx.count(text);
        assert_eq!(approx_count, crate::context::estimate_tokens(text));

        let provider = ProviderTokenCounter::new();
        assert!(provider.for_model("gpt-4o").count(text) > 0);
        // The name decides: a known cloud family gets BPE, anything else the estimate.
        assert_eq!(provider.for_model("claude-3-haiku").count(text), bpe_count);
        assert_eq!(
            provider.for_model("my-local-model").count(text),
            approx_count
        );

        let budget = TokenBudget::new(4096);
        let allocation = budget.allocate(0.10, 0.40, 0.30);
        assert_eq!(
            allocation,
            TokenAllocation {
                system_tokens: 409,
                knowledge_tokens: 1638,
                history_tokens: 1228,
                response_reserve: 821,
            }
        );
        assert_eq!(
            allocation.system_tokens
                + allocation.knowledge_tokens
                + allocation.history_tokens
                + allocation.response_reserve,
            4096
        );
    }

    // 1. ApproximateCounter matches existing estimate_tokens
    #[test]
    fn test_approximate_counter() {
        let counter = ApproximateCounter::new();
        let text = "This is a sample sentence for testing.";
        assert_eq!(counter.count(text), crate::context::estimate_tokens(text));
        assert_eq!(counter.count(""), crate::context::estimate_tokens(""));
        assert_eq!(
            counter.count("hello"),
            crate::context::estimate_tokens("hello")
        );
    }

    // 2. BPE on empty string
    #[test]
    fn test_bpe_empty_string() {
        let bpe = BpeTokenCounter::new();
        assert_eq!(bpe.count(""), 0);
        assert!(bpe.encode("").is_empty());
    }

    // 3. BPE on a single word
    #[test]
    fn test_bpe_single_word() {
        let bpe = BpeTokenCounter::new();
        let count = bpe.count("hello");
        // "hello" is 5 bytes; after merges like "he", "ll" it should be 1-3 tokens
        assert!(count >= 1, "got {count}");
        assert!(count <= 5, "got {count}");
    }

    // 4. BPE on a sentence produces fewer tokens than characters
    #[test]
    fn test_bpe_sentence() {
        let bpe = BpeTokenCounter::new();
        let text = "The quick brown fox jumps over the lazy dog.";
        let count = bpe.count(text);
        assert!(count > 0);
        assert!(
            count < text.len(),
            "BPE count ({count}) should be less than char count ({})",
            text.len()
        );
    }

    // 5. BPE handles Unicode correctly
    #[test]
    fn test_bpe_unicode() {
        let bpe = BpeTokenCounter::new();
        // Non-ASCII: each char is multi-byte in UTF-8
        let text = "caf\u{00e9} na\u{00ef}ve";
        let count = bpe.count(text);
        assert!(count > 0);
        // Should still produce a reasonable count — at minimum 1 token per UTF-8 byte
        // that does not get merged
        assert!(count <= text.len());
    }

    // 6. BPE on longer text
    #[test]
    fn test_bpe_long_text() {
        let bpe = BpeTokenCounter::new();
        let text = "Artificial intelligence is the simulation of human intelligence \
                    processes by computer systems. These processes include learning, \
                    reasoning, and self-correction. Particular applications of AI \
                    include expert systems, natural language processing, speech \
                    recognition, and machine vision.";
        let count = bpe.count(text);
        assert!(count > 0);
        assert!(count < text.len());
        // With merges, we expect roughly 40-60% compression on English prose
        assert!(
            count < text.len() * 80 / 100,
            "expected meaningful compression, got {count} tokens for {} bytes",
            text.len()
        );
    }

    // 7. BPE on whitespace
    #[test]
    fn test_bpe_whitespace() {
        let bpe = BpeTokenCounter::new();
        assert!(bpe.count(" ") > 0);
        assert!(bpe.count("\t") > 0);
        assert!(bpe.count("\n") > 0);
        assert!(bpe.count("   \n\t  ") > 0);
    }

    // 8. BPE on numbers
    #[test]
    fn test_bpe_numbers() {
        let bpe = BpeTokenCounter::new();
        let count = bpe.count("1234567890");
        assert!(count > 0);
        // Digits are individual bytes; few merge rules apply, so count ~ byte count
        assert!(count <= 10);
    }

    // 9. BPE on special characters / punctuation
    #[test]
    fn test_bpe_special_chars() {
        let bpe = BpeTokenCounter::new();
        let text = "Hello, world! @#$%^&*()";
        let count = bpe.count(text);
        assert!(count > 0);
        assert!(count <= text.len());
    }

    // 10. ProviderTokenCounter routes OpenAI to BPE (or Tiktoken with precise-tokens)
    #[test]
    fn test_provider_counter_openai() {
        let provider = ProviderTokenCounter::new();
        let text = "Test sentence for token counting.";

        let counter = provider.for_model("gpt-4o");
        let got = counter.count(text);

        #[cfg(feature = "precise-tokens")]
        {
            // Under precise-tokens, gpt-4o routes to o200k tiktoken — must match it.
            if let Some(tk) = TiktokenCounter::for_model("gpt-4o") {
                assert_eq!(got, tk.count(text));
                return;
            }
        }
        // Fallback: routing returns BPE.
        let bpe = BpeTokenCounter::new();
        assert_eq!(got, bpe.count(text));
    }

    // 11. ProviderTokenCounter routes Claude to BPE
    #[test]
    fn test_provider_counter_claude() {
        let provider = ProviderTokenCounter::new();
        let bpe = BpeTokenCounter::new();
        let text = "Another test sentence.";

        let counter = provider.for_model("claude-3-opus");
        assert_eq!(counter.count(text), bpe.count(text));
    }

    // 12. ProviderTokenCounter routes Ollama/local to Approximate
    #[test]
    fn test_provider_counter_ollama() {
        let provider = ProviderTokenCounter::new();
        let approx = ApproximateCounter::new();
        let text = "Local model test.";

        let counter = provider.for_model("llama3:8b");
        assert_eq!(counter.count(text), approx.count(text));
    }

    // 13. ProviderTokenCounter routes unknown model to Approximate
    #[test]
    fn test_provider_counter_unknown() {
        let provider = ProviderTokenCounter::new();
        let approx = ApproximateCounter::new();
        let text = "Unknown model fallback.";

        let counter = provider.for_model("some-random-model");
        assert_eq!(counter.count(text), approx.count(text));
    }

    // 14. TokenBudget allocation percentages sum correctly
    #[test]
    fn test_token_budget_allocation() {
        let budget = TokenBudget::new(10_000);
        let alloc = budget.allocate(0.10, 0.40, 0.30);

        assert_eq!(alloc.system_tokens, 1_000);
        assert_eq!(alloc.knowledge_tokens, 4_000);
        assert_eq!(alloc.history_tokens, 3_000);
        assert_eq!(alloc.response_reserve, 2_000);

        // All parts must sum to total
        let sum = alloc.system_tokens
            + alloc.knowledge_tokens
            + alloc.history_tokens
            + alloc.response_reserve;
        assert_eq!(sum, 10_000);
    }

    // 15. Message counting includes per-message overhead
    #[test]
    fn test_message_counting() {
        let bpe = BpeTokenCounter::new();
        let messages: &[(&str, &str)] = &[
            ("system", "You are a helpful assistant."),
            ("user", "Hello!"),
        ];

        let total = bpe.count_messages(messages);

        // Total must be strictly greater than content alone (due to overhead)
        let content_only: usize = messages
            .iter()
            .map(|(r, c)| bpe.count(r) + bpe.count(c))
            .sum();
        assert!(
            total > content_only,
            "message counting ({total}) should exceed content-only ({content_only}) due to per-message overhead"
        );

        // Overhead = 4 tokens per message * 2 messages = 8
        assert_eq!(total, content_only + 8);
    }

    // 16. ProviderTokenCounter routes Gemini to BPE
    #[test]
    fn test_provider_counter_gemini() {
        let provider = ProviderTokenCounter::new();
        let bpe = BpeTokenCounter::new();
        let text = "Gemini model routing test.";
        assert_eq!(
            provider.for_model("gemini-1.5-pro").count(text),
            bpe.count(text)
        );
    }

    // 17. ProviderTokenCounter routes DeepSeek to BPE
    #[test]
    fn test_provider_counter_deepseek() {
        let provider = ProviderTokenCounter::new();
        let bpe = BpeTokenCounter::new();
        let text = "DeepSeek routing test.";
        assert_eq!(
            provider.for_model("deepseek-v2").count(text),
            bpe.count(text)
        );
    }

    // 18. ProviderTokenCounter routes Mistral to BPE
    #[test]
    fn test_provider_counter_mistral() {
        let provider = ProviderTokenCounter::new();
        let bpe = BpeTokenCounter::new();
        let text = "Mistral routing test.";
        assert_eq!(
            provider.for_model("mistral-large").count(text),
            bpe.count(text)
        );
    }

    // 19. ProviderTokenCounter routes o4-* to BPE (or Tiktoken with precise-tokens)
    #[test]
    fn test_provider_counter_o4() {
        let provider = ProviderTokenCounter::new();
        let text = "o4-mini model test.";
        let got = provider.for_model("o4-mini").count(text);

        #[cfg(feature = "precise-tokens")]
        {
            if let Some(tk) = TiktokenCounter::for_model("o4-mini") {
                assert_eq!(got, tk.count(text));
                return;
            }
        }
        let bpe = BpeTokenCounter::new();
        assert_eq!(got, bpe.count(text));
    }

    // ----- Image-token estimation (Batch 73) -----

    #[test]
    fn test_estimate_image_tokens_anthropic_formula() {
        // Anthropic: ceil(w*h / 750). 1024×1024 → 1398.1.. → 1399, capped to 1600.
        let tokens = estimate_image_tokens("anthropic", 1024, 1024);
        assert_eq!(tokens, 1399);
        // Above-cap input still bounded by 1600.
        let huge = estimate_image_tokens("claude-3-opus", 4000, 4000);
        assert_eq!(huge, 1600);
    }

    #[test]
    fn test_estimate_image_tokens_openai_tiles() {
        // 512×512 single tile + 85 base = 255.
        assert_eq!(estimate_image_tokens("openai", 512, 512), 85 + 170);
        // 1024×1024 = 4 tiles → 85 + 4*170 = 765.
        assert_eq!(estimate_image_tokens("gpt-4o", 1024, 1024), 85 + 4 * 170);
        // o4-mini family triggers same path.
        assert_eq!(estimate_image_tokens("o4-mini", 256, 256), 85 + 170);
    }

    #[test]
    fn test_estimate_image_tokens_gemini_flat() {
        assert_eq!(estimate_image_tokens("gemini-pro-vision", 1, 1), 258);
        assert_eq!(estimate_image_tokens("google", 4096, 4096), 258);
    }

    #[test]
    fn test_estimate_image_tokens_generic_fallback() {
        // 1 megapixel ≈ 256 tokens floor.
        let small = estimate_image_tokens("local-llava", 100, 100);
        assert_eq!(small, 256);
        // 4 megapixel ≈ ~1024.
        let big = estimate_image_tokens("local-llava", 2000, 2000);
        assert!(big >= 1024, "got {big}");
    }

    #[test]
    fn test_count_messages_with_images_aggregates_text_and_image() {
        let counter = ApproximateCounter::new();
        let messages: &[(&str, &str)] = &[("user", "Describe this picture")];
        let images: Vec<&[(u32, u32, &str)]> = vec![&[(512, 512, "openai")]];
        let total = counter.count_messages_with_images(messages, &images);
        let text_only = counter.count_messages(messages);
        let image_only = estimate_image_tokens("openai", 512, 512);
        assert_eq!(total, text_only + image_only);
    }

    #[test]
    fn test_count_messages_with_images_no_images_matches_text() {
        let counter = ApproximateCounter::new();
        let messages: &[(&str, &str)] = &[("user", "hi"), ("assistant", "hello")];
        let images: Vec<&[(u32, u32, &str)]> = vec![&[], &[]];
        assert_eq!(
            counter.count_messages_with_images(messages, &images),
            counter.count_messages(messages)
        );
    }

    #[test]
    fn test_count_messages_with_images_multi_attachment() {
        let counter = BpeTokenCounter::new();
        let messages: &[(&str, &str)] = &[("user", "two pics")];
        let attached: &[(u32, u32, &str)] = &[(1024, 1024, "anthropic"), (256, 256, "anthropic")];
        let images: Vec<&[(u32, u32, &str)]> = vec![attached];
        let total = counter.count_messages_with_images(messages, &images);
        let expected_image_part = estimate_image_tokens("anthropic", 1024, 1024)
            + estimate_image_tokens("anthropic", 256, 256);
        assert_eq!(
            total,
            counter.count_messages(messages) + expected_image_part
        );
    }
}
