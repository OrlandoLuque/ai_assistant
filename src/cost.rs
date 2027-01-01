//! Cost estimation for AI API usage
//!
//! This module provides cost estimation based on token usage and
//! pricing for various AI providers and models.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Pricing information for a model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPricing {
    /// Model name pattern
    pub model_pattern: String,
    /// Cost per 1M input tokens (in USD)
    pub input_cost_per_million: f64,
    /// Cost per 1M output tokens (in USD)
    pub output_cost_per_million: f64,
    /// Flat cost per image (if applicable)
    pub image_cost: Option<f64>,
    /// Cost per megapixel for vision input (resolution-based pricing).
    /// Takes precedence over `image_cost` when set.
    #[serde(default)]
    pub image_cost_per_megapixel: Option<f64>,
    /// Currency (default USD)
    pub currency: String,
    /// Provider name
    pub provider: String,
}

impl ModelPricing {
    /// Create new pricing info
    pub fn new(pattern: &str, input_cost: f64, output_cost: f64) -> Self {
        Self {
            model_pattern: pattern.to_string(),
            input_cost_per_million: input_cost,
            output_cost_per_million: output_cost,
            image_cost: None,
            image_cost_per_megapixel: None,
            currency: "USD".to_string(),
            provider: "unknown".to_string(),
        }
    }

    /// Set provider
    pub fn with_provider(mut self, provider: &str) -> Self {
        self.provider = provider.to_string();
        self
    }

    /// Set flat image cost
    pub fn with_image_cost(mut self, cost: f64) -> Self {
        self.image_cost = Some(cost);
        self
    }

    /// Set per-megapixel image cost (resolution-based pricing).
    /// When set, takes precedence over `image_cost` for vision estimates that
    /// know image dimensions.
    pub fn with_image_cost_per_megapixel(mut self, cost: f64) -> Self {
        self.image_cost_per_megapixel = Some(cost);
        self
    }

    /// Calculate cost for given token counts
    pub fn calculate(&self, input_tokens: usize, output_tokens: usize) -> f64 {
        let input_cost = (input_tokens as f64 / 1_000_000.0) * self.input_cost_per_million;
        let output_cost = (output_tokens as f64 / 1_000_000.0) * self.output_cost_per_million;
        input_cost + output_cost
    }

    /// Calculate cost including images
    pub fn calculate_with_images(
        &self,
        input_tokens: usize,
        output_tokens: usize,
        images: usize,
    ) -> f64 {
        let base_cost = self.calculate(input_tokens, output_tokens);
        let image_cost = self.image_cost.unwrap_or(0.0) * images as f64;
        base_cost + image_cost
    }

    /// Whether this price is for `model_name`: the pattern appears in it as a
    /// whole name, in any case. `gpt-4` is for `gpt-4-0613` and
    /// `openai/gpt-4`, and not for `gpt-4o` or `gpt-4.1`, which are other
    /// models with other prices.
    pub fn matches(&self, model_name: &str) -> bool {
        names_the_model(&self.model_pattern, model_name)
    }
}

/// Whether `pattern` appears in `model` as a whole name: no letter or digit on
/// either side of it, nor a `.` and a digit after it (`gpt-4` in `gpt-4.1`).
pub(crate) fn names_the_model(pattern: &str, model: &str) -> bool {
    let (pattern, model) = (pattern.to_lowercase(), model.to_lowercase());
    if pattern.is_empty() {
        return false;
    }
    model.match_indices(&pattern).any(|(at, found)| {
        let mut after = model[at + found.len()..].chars();
        let ends = match after.next() {
            Some('.') => !after.next().is_some_and(|c| c.is_ascii_digit()),
            Some(c) => !c.is_alphanumeric(),
            None => true,
        };
        ends && !model[..at].ends_with(char::is_alphanumeric)
    })
}

/// The price for `model`: of the ones that name it, the longest pattern, so
/// `gpt-4o-mini` is not charged as `gpt-4o`. Between equals, the last added,
/// so a price of yours replaces the built-in one.
pub(crate) fn price_for<'a, T>(
    prices: &'a [T],
    pattern: impl Fn(&T) -> &str,
    model: &str,
) -> Option<&'a T> {
    prices
        .iter()
        .filter(|p| names_the_model(pattern(p), model))
        .max_by_key(|p| pattern(p).len())
}

/// Whether the images are paid as tokens of the message, by their size.
fn is_anthropic(pricing: &ModelPricing, provider: &str) -> bool {
    pricing.provider.eq_ignore_ascii_case("anthropic")
        || provider.to_lowercase().contains("anthropic")
}

/// Estimate Anthropic vision input tokens for an image of given pixel
/// dimensions. Anthropic's published heuristic: tokens ≈ (width × height) / 750.
/// Source: <https://docs.anthropic.com/claude/docs/vision>.
pub fn anthropic_image_tokens(width: u32, height: u32) -> usize {
    ((width as f64 * height as f64) / 750.0).ceil() as usize
}

/// Cost estimation result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CostEstimate {
    /// Input tokens
    pub input_tokens: usize,
    /// Output tokens
    pub output_tokens: usize,
    /// Number of images
    pub images: usize,
    /// Estimated cost
    pub cost: f64,
    /// Portion of `cost` attributable to vision/image processing.
    /// Always `<= cost`. For Anthropic the vision cost is folded into
    /// `input_tokens`, so `vision_cost` reflects the marginal token cost
    /// of the image tokens; for resolution-priced or flat-priced
    /// providers it reflects the image surcharge directly.
    #[serde(default)]
    pub vision_cost: f64,
    /// Currency
    pub currency: String,
    /// Model used
    pub model: String,
    /// Provider
    pub provider: String,
    /// Pricing tier used
    pub pricing_tier: Option<String>,
}

/// `pricing_tier` of an estimate for a model with no known price.
const UNPRICED: &str = "unpriced";

impl CostEstimate {
    /// Whether the model had a price. If not, `cost` is 0 because nothing is
    /// known, not because the request is free.
    pub fn is_priced(&self) -> bool {
        self.pricing_tier.as_deref() != Some(UNPRICED)
    }

    /// Format as human-readable string
    pub fn format(&self) -> String {
        if !self.is_priced() {
            format!(
                "no known price for {} ({} in / {} out)",
                self.model, self.input_tokens, self.output_tokens
            )
        } else if self.cost < 0.01 {
            format!(
                "${:.4} {} ({} in / {} out)",
                self.cost, self.currency, self.input_tokens, self.output_tokens
            )
        } else {
            format!(
                "${:.2} {} ({} in / {} out)",
                self.cost, self.currency, self.input_tokens, self.output_tokens
            )
        }
    }

    /// Format as short string
    pub fn format_short(&self) -> String {
        if !self.is_priced() {
            "no price".to_string()
        } else if self.cost < 0.01 {
            format!("${:.4}", self.cost)
        } else if self.cost < 1.0 {
            format!("${:.3}", self.cost)
        } else {
            format!("${:.2}", self.cost)
        }
    }
}

/// Cost tracker for session/conversation costs
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CostTracker {
    /// Total input tokens
    pub total_input_tokens: usize,
    /// Total output tokens
    pub total_output_tokens: usize,
    /// Total images processed
    pub total_images: usize,
    /// Total cost
    pub total_cost: f64,
    /// Number of requests
    pub request_count: usize,
    /// Cost by model
    pub cost_by_model: HashMap<String, f64>,
    /// Currency
    pub currency: String,
    /// Cost history
    history: Vec<CostEstimate>,
    /// Cost attributed to verification (anti-hallucination) LLM calls.
    #[serde(default)]
    pub verification_cost: f64,
    /// Number of verification LLM calls.
    #[serde(default)]
    pub verification_calls: usize,
    /// Cost attributed to academic search API calls.
    #[serde(default)]
    pub academic_search_cost: f64,
    /// Number of academic search API calls.
    #[serde(default)]
    pub academic_search_calls: usize,
    /// Cost attributed to vision/image processing (subset of `total_cost`).
    #[serde(default)]
    pub vision_cost: f64,
    /// Number of requests that included at least one image.
    #[serde(default)]
    pub vision_request_count: usize,
    /// Number of requests to a model with no known price. They are not in
    /// `total_cost`.
    #[serde(default)]
    pub unpriced_requests: usize,
}

impl CostTracker {
    /// Create a new cost tracker
    pub fn new() -> Self {
        Self {
            currency: "USD".to_string(),
            ..Default::default()
        }
    }

    /// Add a cost entry
    pub fn add(&mut self, estimate: CostEstimate) {
        self.total_input_tokens += estimate.input_tokens;
        self.total_output_tokens += estimate.output_tokens;
        self.total_images += estimate.images;
        self.total_cost += estimate.cost;
        self.request_count += 1;
        if !estimate.is_priced() {
            self.unpriced_requests += 1;
        }

        if estimate.vision_cost > 0.0 || estimate.images > 0 {
            self.vision_cost += estimate.vision_cost;
            self.vision_request_count += 1;
        }

        *self
            .cost_by_model
            .entry(estimate.model.clone())
            .or_insert(0.0) += estimate.cost;

        self.history.push(estimate);
    }

    /// Get average cost per request, over the ones whose price is known
    pub fn average_cost(&self) -> f64 {
        let priced = self.request_count.saturating_sub(self.unpriced_requests);
        if priced == 0 {
            0.0
        } else {
            self.total_cost / priced as f64
        }
    }

    /// Get average tokens per request
    pub fn average_tokens(&self) -> (usize, usize) {
        {
            (
                self.total_input_tokens
                    .checked_div(self.request_count)
                    .unwrap_or(0),
                self.total_output_tokens
                    .checked_div(self.request_count)
                    .unwrap_or(0),
            )
        }
    }

    /// Get cost history
    pub fn history(&self) -> &[CostEstimate] {
        &self.history
    }

    /// Clear history but keep totals
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    /// Reset all tracking
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Format summary
    pub fn summary(&self) -> String {
        let mut summary = format!(
            "Total: ${:.4} | Requests: {} | Avg: ${:.4}/req | Tokens: {} in / {} out",
            self.total_cost,
            self.request_count,
            self.average_cost(),
            self.total_input_tokens,
            self.total_output_tokens
        );
        if self.unpriced_requests > 0 {
            summary.push_str(&format!(
                " | {} with no known price, not in the total",
                self.unpriced_requests
            ));
        }
        summary
    }
}

/// Cost estimator with pricing database
#[derive(Debug)]
pub struct CostEstimator {
    /// Pricing database
    pricing: Vec<ModelPricing>,
    /// Price for the models that are not in `pricing`, if one was given
    default_pricing: Option<ModelPricing>,
    /// What `get_pricing` answers for a model with no price
    unpriced: ModelPricing,
    /// Local models are free
    local_models_free: bool,
}

impl CostEstimator {
    /// Create a new estimator with common pricing
    pub fn new() -> Self {
        let mut estimator = Self {
            pricing: Vec::new(),
            default_pricing: None,
            unpriced: ModelPricing::new(UNPRICED, 0.0, 0.0),
            local_models_free: true,
        };

        estimator.add_common_pricing();
        estimator
    }

    /// Add common model pricing
    fn add_common_pricing(&mut self) {
        // OpenAI models
        self.pricing.push(
            ModelPricing::new("gpt-4o", 2.50, 10.00)
                .with_provider("openai")
                .with_image_cost(0.00255),
        );
        self.pricing
            .push(ModelPricing::new("gpt-4o-mini", 0.15, 0.60).with_provider("openai"));
        self.pricing
            .push(ModelPricing::new("gpt-4-turbo", 10.00, 30.00).with_provider("openai"));
        self.pricing
            .push(ModelPricing::new("gpt-4", 30.00, 60.00).with_provider("openai"));
        self.pricing
            .push(ModelPricing::new("gpt-3.5-turbo", 0.50, 1.50).with_provider("openai"));

        // Anthropic models
        self.pricing
            .push(ModelPricing::new("claude-3-opus", 15.00, 75.00).with_provider("anthropic"));
        self.pricing
            .push(ModelPricing::new("claude-3-sonnet", 3.00, 15.00).with_provider("anthropic"));
        self.pricing
            .push(ModelPricing::new("claude-3-haiku", 0.25, 1.25).with_provider("anthropic"));
        self.pricing
            .push(ModelPricing::new("claude-3.5-sonnet", 3.00, 15.00).with_provider("anthropic"));

        // Google models
        self.pricing
            .push(ModelPricing::new("gemini-pro", 0.50, 1.50).with_provider("google"));
        self.pricing
            .push(ModelPricing::new("gemini-ultra", 7.00, 21.00).with_provider("google"));
        self.pricing
            .push(ModelPricing::new("gemini-1.5-pro", 1.25, 5.00).with_provider("google"));
        self.pricing
            .push(ModelPricing::new("gemini-1.5-flash", 0.075, 0.30).with_provider("google"));

        // Together.ai / Replicate pricing examples
        self.pricing
            .push(ModelPricing::new("llama-3-70b", 0.90, 0.90).with_provider("together"));
        self.pricing
            .push(ModelPricing::new("llama-3-8b", 0.20, 0.20).with_provider("together"));
        self.pricing
            .push(ModelPricing::new("mixtral-8x7b", 0.60, 0.60).with_provider("together"));
        self.pricing
            .push(ModelPricing::new("mistral-7b", 0.20, 0.20).with_provider("together"));

        // Groq (very fast, lower cost)
        self.pricing
            .push(ModelPricing::new("llama-3.1-70b", 0.59, 0.79).with_provider("groq"));
        self.pricing
            .push(ModelPricing::new("groq", 0.05, 0.08).with_provider("groq"));
    }

    /// The prices it has.
    pub(crate) fn prices(&self) -> &[ModelPricing] {
        &self.pricing
    }

    /// Add custom pricing. It replaces a built-in price with the same pattern.
    pub fn add_pricing(&mut self, pricing: ModelPricing) {
        self.pricing.push(pricing);
    }

    /// Set a price for the models that have none. Without this call they have
    /// no price, and their estimates say so.
    pub fn set_default_pricing(&mut self, pricing: ModelPricing) {
        self.default_pricing = Some(pricing);
    }

    /// Set whether local models (Ollama, LM Studio) are free
    pub fn set_local_free(&mut self, free: bool) {
        self.local_models_free = free;
    }

    /// The price of a model: the longest pattern that names it, else the one
    /// given to [`set_default_pricing`](Self::set_default_pricing), else `None`.
    pub fn find_pricing(&self, model_name: &str) -> Option<&ModelPricing> {
        price_for(&self.pricing, |p| p.model_pattern.as_str(), model_name)
            .or(self.default_pricing.as_ref())
    }

    /// Get pricing for a model. For one with no price it answers an entry at
    /// zero whose pattern is `unpriced`; [`find_pricing`](Self::find_pricing)
    /// answers `None`, which is harder to mistake for a free model.
    pub fn get_pricing(&self, model_name: &str) -> &ModelPricing {
        self.find_pricing(model_name).unwrap_or(&self.unpriced)
    }

    /// Check if a model is considered local/free
    pub fn is_local_model(&self, model_name: &str, provider: &str) -> bool {
        // Letters and digits only: «LM Studio», «lm-studio» and «lmstudio» are one.
        let provider: String = provider
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        [
            "ollama", "lmstudio", "localai", "kobold", "textgen", "llamacpp", "vllm",
        ]
        .iter()
        .any(|p| provider.contains(p))
            || model_name.to_lowercase().contains("local")
    }

    /// Estimate cost for a request
    pub fn estimate(
        &self,
        model_name: &str,
        provider: &str,
        input_tokens: usize,
        output_tokens: usize,
    ) -> CostEstimate {
        // Local models are free
        if self.local_models_free && self.is_local_model(model_name, provider) {
            return CostEstimate {
                input_tokens,
                output_tokens,
                images: 0,
                cost: 0.0,
                vision_cost: 0.0,
                currency: "USD".to_string(),
                model: model_name.to_string(),
                provider: provider.to_string(),
                pricing_tier: Some("local/free".to_string()),
            };
        }

        let pricing = self.get_pricing(model_name);
        let cost = pricing.calculate(input_tokens, output_tokens);

        CostEstimate {
            input_tokens,
            output_tokens,
            images: 0,
            cost,
            vision_cost: 0.0,
            currency: pricing.currency.clone(),
            model: model_name.to_string(),
            provider: provider.to_string(),
            pricing_tier: Some(pricing.model_pattern.clone()),
        }
    }

    /// Estimate cost with images
    pub fn estimate_with_images(
        &self,
        model_name: &str,
        provider: &str,
        input_tokens: usize,
        output_tokens: usize,
        images: usize,
    ) -> CostEstimate {
        let mut estimate = self.estimate(model_name, provider, input_tokens, output_tokens);

        if images > 0 {
            let pricing = self.get_pricing(model_name);
            let image_cost = pricing.image_cost.unwrap_or(0.0) * images as f64;
            estimate.cost += image_cost;
            estimate.vision_cost += image_cost;
            estimate.images = images;
        }

        estimate
    }

    /// What is missing to know what `images` cost in `model_name`, if anything
    /// is. Each one is its size, `None` when nobody knows it.
    pub(crate) fn missing_for_images(
        &self,
        model_name: &str,
        provider: &str,
        images: &[Option<(u32, u32)>],
    ) -> Option<&'static str> {
        if images.is_empty()
            || (self.local_models_free && self.is_local_model(model_name, provider))
        {
            return None;
        }
        let pricing = self.get_pricing(model_name);
        let by_size = is_anthropic(pricing, provider) || pricing.image_cost_per_megapixel.is_some();
        if by_size {
            images
                .contains(&None)
                .then_some("no known size for an image")
        } else {
            pricing
                .image_cost
                .is_none()
                .then_some("no known price for an image")
        }
    }

    /// Estimate cost for a vision request with per-image dimensions.
    ///
    /// Pricing model resolution priority per image:
    /// 1. **Anthropic-style**: tokens are folded into `input_tokens` via
    ///    `(width × height) / 750` (per Anthropic vision docs).
    /// 2. **Resolution-priced**: `image_cost_per_megapixel × (w·h / 1e6)`.
    /// 3. **Flat-priced**: `image_cost` per image.
    /// 4. **None**: zero image cost (e.g., local-free model).
    ///
    /// `vision_cost` on the returned estimate reflects the marginal cost
    /// added by the images (Anthropic: token-cost of image tokens; others:
    /// the resolution/flat surcharge).
    pub fn estimate_with_vision(
        &self,
        model_name: &str,
        provider: &str,
        input_tokens: usize,
        output_tokens: usize,
        image_dimensions: &[(u32, u32)],
    ) -> CostEstimate {
        // Local-free shortcut
        if self.local_models_free && self.is_local_model(model_name, provider) {
            return CostEstimate {
                input_tokens,
                output_tokens,
                images: image_dimensions.len(),
                cost: 0.0,
                vision_cost: 0.0,
                currency: "USD".to_string(),
                model: model_name.to_string(),
                provider: provider.to_string(),
                pricing_tier: Some("local/free".to_string()),
            };
        }

        let pricing = self.get_pricing(model_name);
        let is_anthropic = is_anthropic(pricing, provider);

        let mut effective_input_tokens = input_tokens;
        let mut anthropic_image_token_count: usize = 0;
        let mut surcharge: f64 = 0.0;

        for (w, h) in image_dimensions {
            if is_anthropic {
                let img_tokens = anthropic_image_tokens(*w, *h);
                effective_input_tokens = effective_input_tokens.saturating_add(img_tokens);
                anthropic_image_token_count =
                    anthropic_image_token_count.saturating_add(img_tokens);
            } else if let Some(rate) = pricing.image_cost_per_megapixel {
                let mpix = (*w as f64 * *h as f64) / 1_000_000.0;
                surcharge += mpix * rate;
            } else if let Some(flat) = pricing.image_cost {
                surcharge += flat;
            }
        }

        let token_cost = pricing.calculate(effective_input_tokens, output_tokens);
        let total = token_cost + surcharge;

        // Vision cost: for Anthropic, the marginal cost of the image tokens;
        // for surcharge-priced providers, the surcharge itself.
        let vision_cost = if is_anthropic {
            (anthropic_image_token_count as f64 / 1_000_000.0) * pricing.input_cost_per_million
        } else {
            surcharge
        };

        CostEstimate {
            input_tokens: effective_input_tokens,
            output_tokens,
            images: image_dimensions.len(),
            cost: total,
            vision_cost,
            currency: pricing.currency.clone(),
            model: model_name.to_string(),
            provider: provider.to_string(),
            pricing_tier: Some(pricing.model_pattern.clone()),
        }
    }

    /// Estimate cost from text (using token estimation)
    pub fn estimate_from_text(
        &self,
        model_name: &str,
        provider: &str,
        input_text: &str,
        expected_output_ratio: f32,
    ) -> CostEstimate {
        let input_tokens = crate::estimate_tokens(input_text);
        let output_tokens = (input_tokens as f32 * expected_output_ratio) as usize;
        self.estimate(model_name, provider, input_tokens, output_tokens)
    }

    /// Get all pricing info
    pub fn all_pricing(&self) -> &[ModelPricing] {
        &self.pricing
    }
}

impl Default for CostEstimator {
    fn default() -> Self {
        Self::new()
    }
}

/// Budget manager for cost limits
#[derive(Debug, Clone)]
pub struct BudgetManager {
    /// Daily budget limit
    pub daily_limit: Option<f64>,
    /// Monthly budget limit
    pub monthly_limit: Option<f64>,
    /// Per-request limit
    pub per_request_limit: Option<f64>,
    /// Per-image cost cap (USD). Caps the marginal vision cost a single
    /// image is allowed to add to a request — independent of per-request.
    pub per_image_limit: Option<f64>,
    /// Spent today
    pub spent_today: f64,
    /// Spent this month
    pub spent_month: f64,
    /// Warning threshold (0.0 - 1.0)
    pub warning_threshold: f32,
}

impl Default for BudgetManager {
    fn default() -> Self {
        Self {
            daily_limit: None,
            monthly_limit: None,
            per_request_limit: None,
            per_image_limit: None,
            spent_today: 0.0,
            spent_month: 0.0,
            warning_threshold: 0.8,
        }
    }
}

impl BudgetManager {
    /// Create a new budget manager
    pub fn new() -> Self {
        Self::default()
    }

    /// Set daily limit
    pub fn with_daily_limit(mut self, limit: f64) -> Self {
        self.daily_limit = Some(limit);
        self
    }

    /// Set monthly limit
    pub fn with_monthly_limit(mut self, limit: f64) -> Self {
        self.monthly_limit = Some(limit);
        self
    }

    /// Set per-request limit
    pub fn with_request_limit(mut self, limit: f64) -> Self {
        self.per_request_limit = Some(limit);
        self
    }

    /// Set per-image cost cap. Use [`BudgetManager::check_image`] to gate
    /// individual images before sending them to the provider.
    pub fn with_per_image_limit(mut self, limit: f64) -> Self {
        self.per_image_limit = Some(limit);
        self
    }

    /// Check whether the marginal cost of a single image is within budget.
    /// Returns `Exceeded` if it overshoots [`BudgetManager::per_image_limit`].
    pub fn check_image(&self, image_cost: f64) -> BudgetStatus {
        if let Some(limit) = self.per_image_limit {
            if image_cost > limit {
                return BudgetStatus::Exceeded {
                    limit_type: "per_image".to_string(),
                    limit,
                    current: image_cost,
                };
            }
        }
        BudgetStatus::Ok
    }

    /// Check if a cost is within budget
    pub fn check(&self, cost: f64) -> BudgetStatus {
        // Check per-request limit
        if let Some(limit) = self.per_request_limit {
            if cost > limit {
                return BudgetStatus::Exceeded {
                    limit_type: "per_request".to_string(),
                    limit,
                    current: cost,
                };
            }
        }

        // Check daily limit
        if let Some(limit) = self.daily_limit {
            let new_total = self.spent_today + cost;
            if new_total > limit {
                return BudgetStatus::Exceeded {
                    limit_type: "daily".to_string(),
                    limit,
                    current: new_total,
                };
            }
            if new_total > limit * self.warning_threshold as f64 {
                return BudgetStatus::Warning {
                    limit_type: "daily".to_string(),
                    limit,
                    current: new_total,
                    remaining: limit - new_total,
                };
            }
        }

        // Check monthly limit
        if let Some(limit) = self.monthly_limit {
            let new_total = self.spent_month + cost;
            if new_total > limit {
                return BudgetStatus::Exceeded {
                    limit_type: "monthly".to_string(),
                    limit,
                    current: new_total,
                };
            }
            if new_total > limit * self.warning_threshold as f64 {
                return BudgetStatus::Warning {
                    limit_type: "monthly".to_string(),
                    limit,
                    current: new_total,
                    remaining: limit - new_total,
                };
            }
        }

        BudgetStatus::Ok
    }

    /// Record a cost
    pub fn record(&mut self, cost: f64) {
        self.spent_today += cost;
        self.spent_month += cost;
    }

    /// Reset daily counter (call at midnight)
    pub fn reset_daily(&mut self) {
        self.spent_today = 0.0;
    }

    /// Reset monthly counter (call at month start)
    pub fn reset_monthly(&mut self) {
        self.spent_month = 0.0;
    }

    /// Get remaining budget
    pub fn remaining(&self) -> (Option<f64>, Option<f64>) {
        let daily_remaining = self.daily_limit.map(|l| (l - self.spent_today).max(0.0));
        let monthly_remaining = self.monthly_limit.map(|l| (l - self.spent_month).max(0.0));
        (daily_remaining, monthly_remaining)
    }
}

/// Budget check status
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BudgetStatus {
    /// Within budget
    Ok,
    /// Approaching limit
    Warning {
        limit_type: String,
        limit: f64,
        current: f64,
        remaining: f64,
    },
    /// Budget exceeded
    Exceeded {
        limit_type: String,
        limit: f64,
        current: f64,
    },
}

impl BudgetStatus {
    /// Check if OK
    pub fn is_ok(&self) -> bool {
        matches!(self, BudgetStatus::Ok)
    }

    /// Check if exceeded
    pub fn is_exceeded(&self) -> bool {
        matches!(self, BudgetStatus::Exceeded { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cost_calculation() {
        let pricing = ModelPricing::new("gpt-4", 30.0, 60.0);

        // 1000 tokens: $0.00003 input (30/1M * 1000) + $0.00006 output (60/1M * 1000) = $0.00009
        let cost = pricing.calculate(1000, 1000);
        // Expected: 30 * 1000 / 1_000_000 + 60 * 1000 / 1_000_000 = 0.03 + 0.06 = 0.09
        assert!((cost - 0.09).abs() < 0.001);
    }

    #[test]
    fn test_estimator() {
        let estimator = CostEstimator::new();

        // Local model should be free
        let estimate = estimator.estimate("llama-3-8b", "ollama", 1000, 500);
        assert_eq!(estimate.cost, 0.0);

        // GPT-4 should have cost
        let estimate = estimator.estimate("gpt-4-turbo", "openai", 1000, 1000);
        assert!(estimate.cost > 0.0);
    }

    #[test]
    fn test_cost_tracker() {
        let mut tracker = CostTracker::new();

        let estimate = CostEstimate {
            input_tokens: 1000,
            output_tokens: 500,
            images: 0,
            cost: 0.05,
            vision_cost: 0.0,
            currency: "USD".to_string(),
            model: "gpt-4".to_string(),
            provider: "openai".to_string(),
            pricing_tier: None,
        };

        tracker.add(estimate.clone());
        tracker.add(estimate);

        assert_eq!(tracker.request_count, 2);
        assert!((tracker.total_cost - 0.10).abs() < 0.001);
    }

    #[test]
    fn test_budget_manager() {
        let mut budget = BudgetManager::new()
            .with_daily_limit(1.0)
            .with_request_limit(0.50);

        // Should be OK
        assert!(budget.check(0.10).is_ok());

        // Should exceed per-request
        assert!(budget.check(0.60).is_exceeded());

        // Record some spending
        budget.record(0.90);

        // Should exceed daily
        assert!(budget.check(0.20).is_exceeded());
    }

    #[test]
    fn test_pricing_patterns() {
        let estimator = CostEstimator::new();

        // The mini is another model, and a longer name wins over a shorter one.
        let pattern = |model| {
            estimator
                .find_pricing(model)
                .map(|p| p.model_pattern.as_str())
        };
        assert_eq!(pattern("gpt-4o-mini-2024-07-18"), Some("gpt-4o-mini"));
        assert_eq!(pattern("openai/GPT-4o"), Some("gpt-4o"));
        assert_eq!(pattern("gpt-4-turbo"), Some("gpt-4-turbo"));
        assert_eq!(pattern("gpt-4.1"), None, "4.1 is not 4");

        // Should match GPT-4 pricing
        let pricing = estimator.get_pricing("gpt-4-0125-preview");
        assert!(pricing.input_cost_per_million > 0.0);

        // Should match Claude
        let pricing = estimator.get_pricing("claude-3-sonnet-20240229");
        assert_eq!(pricing.provider, "anthropic");
    }

    #[test]
    fn a_model_with_no_price_says_so_and_costs_nothing_invented() {
        let mut estimator = CostEstimator::new();
        let unknown = estimator.estimate("brand-new-model", "openai", 1_000_000, 1_000_000);
        assert!(!unknown.is_priced());
        assert_eq!(unknown.cost, 0.0);
        assert!(unknown.format().contains("no known price"));

        // Free is a price; not knowing is not.
        let local = estimator.estimate("brand-new-model", "LM Studio", 1000, 1000);
        assert!(local.is_priced());
        assert_eq!(local.cost, 0.0);

        let mut tracker = CostTracker::new();
        tracker.add(unknown);
        tracker.add(estimator.estimate("gpt-4", "openai", 1000, 1000));
        assert_eq!(tracker.unpriced_requests, 1);
        assert!((tracker.average_cost() - 0.09).abs() < 1e-9);
        assert!(tracker.summary().contains("1 with no known price"));

        // Prices of one's own: for that model, and for all the rest.
        estimator.add_pricing(ModelPricing::new("gpt-4", 1.0, 1.0));
        assert_eq!(
            estimator.estimate("gpt-4", "openai", 1_000_000, 0).cost,
            1.0
        );
        estimator.set_default_pricing(ModelPricing::new("other", 3.0, 0.0));
        let priced = estimator.estimate("brand-new-model", "openai", 1_000_000, 0);
        assert!(priced.is_priced());
        assert_eq!(priced.cost, 3.0);
    }

    #[test]
    fn test_cost_estimate_format() {
        let est = CostEstimate {
            input_tokens: 1000,
            output_tokens: 500,
            images: 0,
            cost: 0.005,
            vision_cost: 0.0,
            currency: "USD".into(),
            model: "m".into(),
            provider: "p".into(),
            pricing_tier: None,
        };
        let formatted = est.format();
        assert!(formatted.contains("1000"));
        assert!(formatted.contains("500"));
        let short = est.format_short();
        assert!(short.starts_with('$'));
    }

    #[test]
    fn test_cost_tracker_averages() {
        let mut tracker = CostTracker::new();
        for i in 0..4 {
            tracker.add(CostEstimate {
                input_tokens: 100 * (i + 1),
                output_tokens: 50 * (i + 1),
                images: 0,
                cost: 0.01 * (i + 1) as f64,
                vision_cost: 0.0,
                currency: "USD".into(),
                model: "gpt-4".into(),
                provider: "openai".into(),
                pricing_tier: None,
            });
        }
        assert_eq!(tracker.request_count, 4);
        assert!((tracker.average_cost() - 0.025).abs() < 0.001);
        let (avg_in, avg_out) = tracker.average_tokens();
        assert_eq!(avg_in, 250); // (100+200+300+400)/4
        assert_eq!(avg_out, 125);
        assert_eq!(tracker.history().len(), 4);
    }

    #[test]
    fn test_cost_tracker_reset() {
        let mut tracker = CostTracker::new();
        tracker.add(CostEstimate {
            input_tokens: 100,
            output_tokens: 50,
            images: 0,
            cost: 0.01,
            vision_cost: 0.0,
            currency: "USD".into(),
            model: "m".into(),
            provider: "p".into(),
            pricing_tier: None,
        });
        tracker.reset();
        assert_eq!(tracker.request_count, 0);
        assert!((tracker.total_cost - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_budget_warning() {
        let mut budget = BudgetManager::new()
            .with_daily_limit(10.0)
            .with_monthly_limit(100.0);
        budget.warning_threshold = 0.8;
        // Spend 8.5 of 10 daily => warning territory
        budget.record(8.5);
        let status = budget.check(0.5);
        assert!(matches!(status, BudgetStatus::Warning { .. }));
        // Check remaining
        let (daily, monthly) = budget.remaining();
        assert!((daily.unwrap() - 1.5).abs() < 0.01);
        assert!((monthly.unwrap() - 91.5).abs() < 0.01);
    }

    #[test]
    fn test_pricing_with_images() {
        let pricing = ModelPricing::new("gpt-4o", 2.50, 10.00).with_image_cost(0.01);
        let cost = pricing.calculate_with_images(1000, 1000, 3);
        // base: 2.5*0.001 + 10*0.001 = 0.0025 + 0.01 = 0.0125
        // images: 0.01*3 = 0.03
        // total: 0.0425
        assert!((cost - 0.0425).abs() < 0.0001);
    }

    // === Batch 12 — vision-aware cost subsystem ===

    #[test]
    fn test_anthropic_image_tokens_formula() {
        // 1024×1024 = 1_048_576 / 750 = 1398.10… → ceil 1399
        assert_eq!(anthropic_image_tokens(1024, 1024), 1399);
        // Tiny image still rounds up to 1
        assert_eq!(anthropic_image_tokens(10, 10), 1);
        // 750 px exactly = 1.0 → 1 token
        assert_eq!(anthropic_image_tokens(30, 25), 1);
    }

    #[test]
    fn test_with_image_cost_per_megapixel_builder() {
        let p = ModelPricing::new("gpt-4o", 2.5, 10.0).with_image_cost_per_megapixel(0.5);
        assert_eq!(p.image_cost_per_megapixel, Some(0.5));
    }

    #[test]
    fn test_estimate_with_vision_anthropic_token_path() {
        // Anthropic claude-3-opus: input $15/M. A 1024×1024 image adds 1399
        // tokens → vision_cost ≈ 1399/1M * 15 = 0.020985.
        let estimator = CostEstimator::new();
        let dims = vec![(1024u32, 1024u32)];
        let est = estimator.estimate_with_vision("claude-3-opus", "anthropic", 0, 0, &dims);
        assert_eq!(est.images, 1);
        assert_eq!(est.input_tokens, 1399);
        assert!((est.vision_cost - 0.020985).abs() < 1e-6);
        // No output tokens, so total cost equals vision token cost.
        assert!((est.cost - est.vision_cost).abs() < 1e-9);
    }

    #[test]
    fn test_estimate_with_vision_megapixel_path() {
        // Custom OpenAI-style model with $0.50/MP vision pricing.
        let mut estimator = CostEstimator::new();
        estimator.add_pricing(
            ModelPricing::new("custom-vision", 1.0, 2.0)
                .with_provider("custom")
                .with_image_cost_per_megapixel(0.5),
        );
        // 2000×1000 = 2.0 MP → 0.5 × 2.0 = $1.00 surcharge
        let dims = vec![(2000u32, 1000u32)];
        let est = estimator.estimate_with_vision("custom-vision", "custom", 0, 0, &dims);
        assert_eq!(est.images, 1);
        assert!((est.vision_cost - 1.0).abs() < 1e-9);
        assert!((est.cost - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_estimate_with_vision_local_free() {
        let estimator = CostEstimator::new();
        let dims = vec![(2048u32, 2048u32)];
        let est = estimator.estimate_with_vision("llava", "ollama", 100, 100, &dims);
        assert_eq!(est.cost, 0.0);
        assert_eq!(est.vision_cost, 0.0);
        assert_eq!(est.images, 1);
    }

    #[test]
    fn test_budget_per_image_limit() {
        let budget = BudgetManager::new().with_per_image_limit(0.05);
        assert!(budget.check_image(0.04).is_ok());
        let exceeded = budget.check_image(0.10);
        assert!(exceeded.is_exceeded());
        if let BudgetStatus::Exceeded { limit_type, .. } = exceeded {
            assert_eq!(limit_type, "per_image");
        } else {
            panic!("expected Exceeded");
        }
    }

    #[test]
    fn test_cost_tracker_vision_cost_accumulates() {
        let mut tracker = CostTracker::new();
        tracker.add(CostEstimate {
            input_tokens: 100,
            output_tokens: 50,
            images: 1,
            cost: 0.05,
            vision_cost: 0.03,
            currency: "USD".into(),
            model: "gpt-4o".into(),
            provider: "openai".into(),
            pricing_tier: None,
        });
        tracker.add(CostEstimate {
            input_tokens: 200,
            output_tokens: 80,
            images: 0,
            cost: 0.02,
            vision_cost: 0.0,
            currency: "USD".into(),
            model: "gpt-4o".into(),
            provider: "openai".into(),
            pricing_tier: None,
        });
        assert_eq!(tracker.request_count, 2);
        assert_eq!(tracker.vision_request_count, 1);
        assert!((tracker.vision_cost - 0.03).abs() < 1e-9);
    }
}
