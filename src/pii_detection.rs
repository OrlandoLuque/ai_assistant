//! PII Detection and Redaction
//!
//! This module provides Personal Identifiable Information (PII) detection
//! and redaction capabilities for AI inputs and outputs.
//!
//! # Features
//!
//! - **Pattern-based detection**: Detect emails, phones, SSN, etc.
//! - **Context-aware detection**: Use context to identify PII
//! - **Configurable redaction**: Replace, mask, or hash PII
//! - **Audit logging**: Track what was redacted

use regex::Regex;
use std::collections::HashMap;

/// Configuration for PII detection
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PiiConfig {
    /// PII types to detect
    pub detect_types: Vec<PiiType>,
    /// Redaction strategy
    pub redaction: RedactionStrategy,
    /// Sensitivity level (higher = more aggressive detection)
    pub sensitivity: SensitivityLevel,
    /// Log how many of each type were found, never what they were
    pub log_detections: bool,
    /// Custom patterns. [`PiiDetector::try_new`] refuses one that does not
    /// compile
    pub custom_patterns: Vec<CustomPiiPattern>,
}

impl Default for PiiConfig {
    fn default() -> Self {
        Self {
            detect_types: vec![
                PiiType::Email,
                PiiType::Phone,
                PiiType::Ssn,
                PiiType::CreditCard,
                PiiType::IpAddress,
                PiiType::Name,
            ],
            redaction: RedactionStrategy::Replace,
            sensitivity: SensitivityLevel::Medium,
            log_detections: true,
            custom_patterns: Vec::new(),
        }
    }
}

/// Types of PII
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PiiType {
    /// Email addresses
    Email,
    /// Phone numbers
    Phone,
    /// Social Security Numbers
    Ssn,
    /// Credit card numbers
    CreditCard,
    /// IP addresses, version 4
    IpAddress,
    /// Names (requires context)
    Name,
    /// Street addresses as they are written in English and in Spanish, with
    /// their number
    Address,
    /// Date of birth
    DateOfBirth,
    /// Passport numbers, when the text says that it is one
    Passport,
    /// Driver's license, when the text says that it is one
    DriversLicense,
    /// Bank account numbers: an IBAN whose check digits are right, or a number
    /// that the text calls an account
    BankAccount,
    /// Medical record numbers, when the text says that it is one
    MedicalId,
    /// What [`PiiConfig::custom_patterns`] finds
    Custom,
}

impl PiiType {
    /// Get display name
    pub fn display_name(&self) -> &'static str {
        match self {
            PiiType::Email => "Email",
            PiiType::Phone => "Phone",
            PiiType::Ssn => "SSN",
            PiiType::CreditCard => "Credit Card",
            PiiType::IpAddress => "IP Address",
            PiiType::Name => "Name",
            PiiType::Address => "Address",
            PiiType::DateOfBirth => "Date of Birth",
            PiiType::Passport => "Passport",
            PiiType::DriversLicense => "Driver's License",
            PiiType::BankAccount => "Bank Account",
            PiiType::MedicalId => "Medical ID",
            PiiType::Custom => "Custom",
        }
    }
}

/// Redaction strategies
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RedactionStrategy {
    /// Replace with placeholder like `[EMAIL]`
    Replace,
    /// Mask with asterisks: j***@example.com
    Mask,
    /// Hash the value. The same one gives the same mark with the same
    /// [`PiiDetector`], and another with another one: without its random salt,
    /// trying every number would find the one behind a mark
    Hash,
    /// Remove entirely
    Remove,
    /// Custom replacement
    Custom(String),
}

/// Sensitivity levels
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SensitivityLevel {
    /// Only high-confidence matches
    Low,
    /// Balanced detection
    Medium,
    /// Aggressive detection (may have false positives)
    High,
}

/// Custom PII pattern
#[derive(Debug, Clone)]
pub struct CustomPiiPattern {
    /// Pattern name
    pub name: String,
    /// Regex pattern
    pub pattern: String,
    /// Replacement text
    pub replacement: String,
}

/// A detected PII item
#[derive(Clone)]
pub struct DetectedPii {
    /// Type of PII
    pub pii_type: PiiType,
    /// Original value (stored for redaction/replacement operations)
    pub value: String,
    /// Redacted value
    pub redacted: String,
    /// Start position
    pub start: usize,
    /// End position
    pub end: usize,
    /// Confidence score (0-1)
    pub confidence: f64,
}

impl std::fmt::Debug for DetectedPii {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DetectedPii")
            .field("pii_type", &self.pii_type)
            .field("value", &"<REDACTED>")
            .field("redacted", &self.redacted)
            .field("start", &self.start)
            .field("end", &self.end)
            .field("confidence", &self.confidence)
            .finish()
    }
}

/// Result of PII detection
#[derive(Debug, Clone)]
pub struct PiiResult {
    /// Original text
    pub original: String,
    /// Redacted text
    pub redacted: String,
    /// List of detected PII
    pub detections: Vec<DetectedPii>,
    /// Count by type
    pub counts: HashMap<PiiType, usize>,
    /// Whether any PII was found
    pub has_pii: bool,
}

/// PII detector
pub struct PiiDetector {
    config: PiiConfig,
    /// Compiled patterns
    patterns: HashMap<PiiType, Regex>,
    /// Common first names (for name detection)
    common_names: Vec<String>,
    /// Of [`RedactionStrategy::Hash`]
    salt: [u8; 16],
}

impl PiiDetector {
    /// Create a new PII detector, or say which custom pattern does not compile.
    pub fn try_new(config: PiiConfig) -> Result<Self, String> {
        for custom in &config.custom_patterns {
            Regex::new(&custom.pattern)
                .map_err(|e| format!("the pattern «{}» does not compile: {e}", custom.name))?;
        }
        Ok(Self::build(config))
    }

    /// Create a new PII detector. A custom pattern that does not compile
    /// **finds nothing**, and is logged as an error: with patterns of your own,
    /// use [`try_new`](Self::try_new).
    pub fn new(config: PiiConfig) -> Self {
        for custom in &config.custom_patterns {
            if let Err(why) = Regex::new(&custom.pattern) {
                log::error!("PiiDetector: «{}» finds nothing: {why}", custom.name);
            }
        }
        Self::build(config)
    }

    fn build(config: PiiConfig) -> Self {
        let mut detector = Self {
            salt: *uuid::Uuid::new_v4().as_bytes(),
            config,
            patterns: HashMap::new(),
            common_names: Vec::new(),
        };
        detector.compile_patterns();
        detector.compile_labelled_patterns();
        detector.load_common_names();
        detector
    }

    fn compile_patterns(&mut self) {
        // Email pattern
        self.patterns.insert(
            PiiType::Email,
            Regex::new(r"[\p{Alphabetic}0-9._%+-]+@[\p{Alphabetic}0-9.-]+\.\p{Alphabetic}{2,}")
                .expect("valid regex"),
        );

        // Phone patterns (various formats)
        self.patterns.insert(
            PiiType::Phone,
            Regex::new(r"(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}|\+[0-9]{1,3}(?:[-.\s]?[0-9]{2,4}){2,5}")
                .expect("valid regex"),
        );

        // SSN pattern — matches NNN-NN-NNNN format; invalid ranges are filtered in detect()
        self.patterns.insert(
            PiiType::Ssn,
            Regex::new(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b").expect("valid regex"),
        );

        // Credit card pattern (simplified)
        self.patterns.insert(
            PiiType::CreditCard,
            Regex::new(r"\b(?:\d{4}[-\s]?){3}\d{4}\b").expect("valid regex"),
        );

        // IP address pattern (IPv4)
        self.patterns.insert(
            PiiType::IpAddress,
            Regex::new(r"\b(?:\d{1,3}\.){3}\d{1,3}\b").expect("valid regex"),
        );

        // Date of birth patterns
        self.patterns.insert(
            PiiType::DateOfBirth,
            Regex::new(r"\b(?:0[1-9]|1[0-2])[/-](?:0[1-9]|[12]\d|3[01])[/-](?:19|20)\d{2}\b")
                .expect("valid regex"),
        );
    }

    /// The types that need the text to say what the number is.
    fn compile_labelled_patterns(&mut self) {
        let types = [
            (
                PiiType::Passport,
                r"(?i)\b(?:passport|pasaporte)\s*(?:no\.?|number|n[uú]mero|n[ºo°]\.?|#)?\s*[:#]?\s*[A-Z]{0,3}[0-9]{6,9}\b",
            ),
            (
                PiiType::DriversLicense,
                r"(?i)\b(?:driver'?s?\s+licen[cs]e|(?:permiso|carn[eé])\s+de\s+conducir)\s*(?:no\.?|number|n[uú]mero|n[ºo°]\.?|#)?\s*[:#]?\s*[A-Z]{0,2}[0-9]{5,12}[A-Z]?\b",
            ),
            (
                PiiType::MedicalId,
                r"(?i)\b(?:MRN|medical\s+record(?:\s+number|\s+no\.?)?|patient\s+id|historia\s+cl[ií]nica)\s*[:#]?\s*[A-Z]{0,3}[0-9]{5,12}\b",
            ),
            (
                PiiType::BankAccount,
                r"(?i)\b(?:(?-i:[A-Z]{2}[0-9]{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?)|(?:account|cuenta)\s*(?:no\.?|number|n[uú]mero|n[ºo°]\.?|#)?\s*[:#]?\s*[0-9]{8,20})\b",
            ),
            (
                PiiType::Address,
                r"\b[0-9]{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Square|Sq)\b|\b(?:Calle|C/|Avenida|Avda\.?|Plaza|Pza\.?|Paseo|Camino)\s*(?:[\p{L}]+\s+){1,5}?(?:n[ºo°]\.?\s*)?[0-9]{1,4}\b|\b(?:Calle|Avenida|Plaza|Paseo|Camino)\s+(?:[\p{L}]+\s*){1,5}?,\s*[0-9]{1,4}\b",
            ),
        ];
        for (pii_type, pattern) in types {
            self.patterns
                .insert(pii_type, Regex::new(pattern).expect("valid regex"));
        }
    }

    /// The check digits of an IBAN (ISO 7064, mod 97).
    fn is_iban(value: &str) -> bool {
        let plain: Vec<char> = value.chars().filter(|c| !c.is_whitespace()).collect();
        if plain.len() < 15 || plain.len() > 34 {
            return false;
        }
        let rest = plain[4..].iter().chain(&plain[..4]).try_fold(0, |rest, c| {
            let digit = c.to_digit(36)?;
            let shift = if digit < 10 { 10 } else { 100 };
            Some((rest * shift + digit) % 97)
        });
        rest == Some(1)
    }

    fn load_common_names(&mut self) {
        // Common first names for name detection
        let names = [
            "james",
            "john",
            "robert",
            "michael",
            "william",
            "david",
            "richard",
            "joseph",
            "thomas",
            "charles",
            "mary",
            "patricia",
            "jennifer",
            "linda",
            "elizabeth",
            "barbara",
            "susan",
            "jessica",
            "sarah",
            "karen",
            "alice",
            "bob",
            "charlie",
        ];
        self.common_names = names.iter().map(|s| s.to_string()).collect();
    }

    /// Detect and redact PII in text
    pub fn detect(&self, text: &str) -> PiiResult {
        let mut redacted = text.to_string();
        let mut counts: HashMap<PiiType, usize> = HashMap::new();

        // Sort detections by position (descending) for proper redaction
        let mut all_detections = Vec::new();

        for pii_type in &self.config.detect_types {
            if let Some(pattern) = self.patterns.get(pii_type) {
                for m in pattern.find_iter(text) {
                    let value = m.as_str().to_string();

                    // M14: Filter invalid SSN ranges (000, 666, 9xx area; 00 group; 0000 serial)
                    if *pii_type == PiiType::Ssn {
                        let digits: String = value.chars().filter(|c| c.is_ascii_digit()).collect();
                        if digits.len() == 9 {
                            let area: u16 = digits[..3].parse().unwrap_or(0);
                            let group: u16 = digits[3..5].parse().unwrap_or(0);
                            let serial: u16 = digits[5..].parse().unwrap_or(0);
                            if area == 0 || area == 666 || area >= 900 || group == 0 || serial == 0
                            {
                                continue; // Invalid SSN range — skip
                            }
                        }
                    }

                    let confidence = self.calculate_confidence(*pii_type, &value);

                    if confidence >= self.min_confidence() {
                        all_detections.push(DetectedPii {
                            pii_type: *pii_type,
                            value: value.clone(),
                            redacted: self.redact_value(*pii_type, &value),
                            start: m.start(),
                            end: m.end(),
                            confidence,
                        });
                    }
                }
            }
        }

        // Name detection (context-based)
        if self.config.detect_types.contains(&PiiType::Name) {
            let name_detections = self.detect_names(text);
            all_detections.extend(name_detections);
        }

        // Custom patterns
        for custom in &self.config.custom_patterns {
            if let Ok(re) = Regex::new(&custom.pattern) {
                for m in re.find_iter(text) {
                    all_detections.push(DetectedPii {
                        pii_type: PiiType::Custom,
                        value: m.as_str().to_string(),
                        redacted: custom.replacement.clone(),
                        start: m.start(),
                        end: m.end(),
                        confidence: 1.0,
                    });
                }
            }
        }

        // Resolve overlapping matches before redacting. Two patterns can
        // claim overlapping spans (e.g. the phone pattern matching digits
        // inside a credit-card number). Applying both replace_range calls
        // would reuse original-string indexes on an already-mutated string —
        // out-of-bounds panic — and could leave partial PII unredacted.
        // Preference: higher confidence, then longer span, then earlier start.
        all_detections.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then((b.end - b.start).cmp(&(a.end - a.start)))
                .then(a.start.cmp(&b.start))
        });
        //
        // The one that loses may stick out of the one that wins: what sticks out
        // is hidden too, in a place of its own.
        let mut chosen: Vec<DetectedPii> = Vec::new();
        for d in all_detections {
            let mut free = vec![(d.start, d.end)];
            for c in &chosen {
                free = free
                    .into_iter()
                    .flat_map(|(from, to)| [(from, to.min(c.start)), (from.max(c.end), to)])
                    .filter(|(from, to)| from < to)
                    .collect();
            }
            let whole = free == [(d.start, d.end)];
            for (start, end) in free {
                let Some(value) = text.get(start..end) else {
                    continue;
                };
                if !whole && !value.contains(char::is_alphanumeric) {
                    continue;
                }
                chosen.push(DetectedPii {
                    value: value.to_string(),
                    start,
                    end,
                    ..d.clone()
                });
            }
        }
        let mut all_detections = chosen;

        // Sort by start position descending for proper replacement
        all_detections.sort_by_key(|e| std::cmp::Reverse(e.start));

        // Apply redactions. Defensive guard: never panic on a malformed span.
        // Redaction is a security function, so a bad offset (off a char
        // boundary or out of range, from any detector or a custom pattern)
        // must skip that span, not crash the whole redaction.
        for detection in &all_detections {
            if detection.start >= detection.end
                || detection.end > redacted.len()
                || !redacted.is_char_boundary(detection.start)
                || !redacted.is_char_boundary(detection.end)
            {
                continue;
            }
            redacted.replace_range(detection.start..detection.end, &detection.redacted);
            *counts.entry(detection.pii_type).or_insert(0) += 1;
        }

        if self.config.log_detections && !counts.is_empty() {
            let mut found: Vec<String> = counts
                .iter()
                .map(|(pii_type, n)| format!("{} x{n}", pii_type.display_name()))
                .collect();
            found.sort();
            log::info!("PII found: {}", found.join(", "));
        }

        // Sort back by position ascending for output
        all_detections.sort_by_key(|d| d.start);

        PiiResult {
            original: text.to_string(),
            redacted,
            has_pii: !all_detections.is_empty(),
            counts,
            detections: all_detections,
        }
    }

    /// Detect names using context and common name list
    fn detect_names(&self, text: &str) -> Vec<DetectedPii> {
        let mut detections = Vec::new();

        // Look for "Mr.", "Mrs.", "Ms.", "Dr." patterns
        let title_pattern =
            Regex::new(r"\b(?:Mr|Mrs|Ms|Dr|Miss)\.?\s+([A-Z][a-z]+)(?:\s+([A-Z][a-z]+))?")
                .expect("valid regex");

        for cap in title_pattern.captures_iter(text) {
            let full_match = cap.get(0).expect("capture group 0");
            let name = full_match.as_str();

            detections.push(DetectedPii {
                pii_type: PiiType::Name,
                value: name.to_string(),
                redacted: self.redact_value(PiiType::Name, name),
                start: full_match.start(),
                end: full_match.end(),
                confidence: 0.9,
            });
        }

        // Look for common first names followed by capitalized word
        if self.config.sensitivity == SensitivityLevel::High {
            // Each word with its place: looking for its text again would find
            // the first one with it, and leave the second «John Smith» in sight.
            let words: Vec<(usize, &str)> = text
                .split_whitespace()
                .map(|word| (word.as_ptr() as usize - text.as_ptr() as usize, word))
                .collect();
            for pair in words.windows(2) {
                let [(start, word), (next_at, next)] = [pair[0], pair[1]];
                let word_lower = word.to_lowercase();
                let word_clean = word_lower.trim_matches(|c: char| !c.is_alphabetic());
                // The next word is also capitalized: a last name, perhaps
                if !next.starts_with(char::is_uppercase)
                    || !self.common_names.iter().any(|name| name == word_clean)
                {
                    continue;
                }
                let end = next_at + next.len();
                let full_name = &text[start..end];
                detections.push(DetectedPii {
                    pii_type: PiiType::Name,
                    value: full_name.to_string(),
                    redacted: self.redact_value(PiiType::Name, full_name),
                    start,
                    end,
                    confidence: 0.6,
                });
            }
        }

        detections
    }

    /// Calculate confidence for a detection
    fn calculate_confidence(&self, pii_type: PiiType, value: &str) -> f64 {
        match pii_type {
            PiiType::Email => {
                // Higher confidence for common email domains
                if value.contains("@gmail.com")
                    || value.contains("@yahoo.com")
                    || value.contains("@hotmail.com")
                {
                    0.95
                } else {
                    0.85
                }
            }
            PiiType::Phone => {
                // Check if it looks like a valid phone number
                let digits: String = value.chars().filter(|c| c.is_numeric()).collect();
                if digits.len() >= 10 && digits.len() <= 11 {
                    0.9
                } else {
                    0.6
                }
            }
            PiiType::Ssn => {
                // SSN validation: area number, group number, serial number
                let digits: String = value.chars().filter(|c| c.is_numeric()).collect();
                if digits.len() == 9 && !digits.starts_with("000") && !digits.starts_with("666") {
                    0.85
                } else {
                    0.5
                }
            }
            PiiType::CreditCard => {
                // Luhn check
                let digits: String = value.chars().filter(|c| c.is_numeric()).collect();
                if digits.len() >= 13 && digits.len() <= 19 && self.luhn_check(&digits) {
                    0.95
                } else {
                    0.4
                }
            }
            PiiType::IpAddress => {
                // Validate octets
                let parts: Vec<_> = value.split('.').collect();
                if parts.len() == 4 {
                    let valid = parts.iter().all(|p| p.parse::<u8>().is_ok());
                    if valid {
                        0.9
                    } else {
                        0.3
                    }
                } else {
                    0.3
                }
            }
            PiiType::BankAccount => {
                let said = value.to_lowercase();
                if said.starts_with("account") || said.starts_with("cuenta") {
                    0.8
                } else if Self::is_iban(value) {
                    0.95
                } else {
                    0.3
                }
            }
            _ => 0.7,
        }
    }

    /// Luhn algorithm for credit card validation
    fn luhn_check(&self, number: &str) -> bool {
        let digits: Vec<u32> = number.chars().filter_map(|c| c.to_digit(10)).collect();
        if digits.is_empty() {
            return false;
        }

        let checksum: u32 = digits
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &d)| {
                if i % 2 == 1 {
                    let doubled = d * 2;
                    if doubled > 9 {
                        doubled - 9
                    } else {
                        doubled
                    }
                } else {
                    d
                }
            })
            .sum();

        checksum % 10 == 0
    }

    /// Get minimum confidence based on sensitivity
    fn min_confidence(&self) -> f64 {
        match self.config.sensitivity {
            SensitivityLevel::Low => 0.9,
            SensitivityLevel::Medium => 0.7,
            SensitivityLevel::High => 0.5,
        }
    }

    /// Redact a value based on strategy
    fn redact_value(&self, pii_type: PiiType, value: &str) -> String {
        match &self.config.redaction {
            RedactionStrategy::Replace => format!("[{}]", pii_type.display_name().to_uppercase()),
            RedactionStrategy::Mask => self.mask_value(value),
            RedactionStrategy::Hash => self.hash_value(value),
            RedactionStrategy::Remove => String::new(),
            RedactionStrategy::Custom(replacement) => replacement.clone(),
        }
    }

    /// Mask a value with asterisks, keeping the first/last `show` chars.
    ///
    /// Operates on `char`s, not bytes: byte-slicing a value containing
    /// multi-byte UTF-8 (accented names, emoji) at a non-char-boundary
    /// panics. PII values routinely contain such characters, so the
    /// char-based path is required for correctness, not just politeness.
    fn mask_value(&self, value: &str) -> String {
        let chars: Vec<char> = value.chars().collect();
        let n = chars.len();
        if n <= 4 {
            return "*".repeat(n);
        }
        let show = (n / 4).max(1);
        let head: String = chars[..show].iter().collect();
        let tail: String = chars[n - show..].iter().collect();
        let masked = n - show * 2;
        format!("{}{}{}", head, "*".repeat(masked), tail)
    }

    /// Hash a value
    fn hash_value(&self, value: &str) -> String {
        use crate::request_signing::sha256;
        let mac = sha256::hmac_sha256(&self.salt, value.as_bytes());
        format!("[HASH:{}]", sha256::hex_encode(&mac[..8]))
    }

    /// Scan an image for PII embedded in metadata and (optionally) OCR text.
    ///
    /// The library does not bundle an OCR engine (would pull C deps); the
    /// caller is expected to run OCR (e.g., tesseract via subprocess, cloud
    /// vision API, on-device CoreML/MLKit) and pass the extracted text via
    /// `ocr_text`. When `ocr_text` is `None`, only the URL (when the image
    /// is URL-referenced) and media type are scanned — useful for catching
    /// PII embedded in query strings (e.g., `?ssn=...`) or signed URLs.
    #[cfg(feature = "vision")]
    pub fn scan_image(
        &self,
        image: &crate::vision::ImageInput,
        ocr_text: Option<&str>,
    ) -> PiiResult {
        let mut combined = String::new();
        if let crate::vision::ImageData::Url(url) = &image.data {
            combined.push_str(url);
            combined.push(' ');
        }
        if let Some(text) = ocr_text {
            combined.push_str(text);
        }
        self.detect(&combined)
    }
}

impl Default for PiiDetector {
    fn default() -> Self {
        Self::new(PiiConfig::default())
    }
}

/// Builder for PII configuration
#[non_exhaustive]
pub struct PiiConfigBuilder {
    config: PiiConfig,
}

impl PiiConfigBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            config: PiiConfig::default(),
        }
    }

    /// Set detection types
    pub fn detect(mut self, types: Vec<PiiType>) -> Self {
        self.config.detect_types = types;
        self
    }

    /// Set redaction strategy
    pub fn redaction(mut self, strategy: RedactionStrategy) -> Self {
        self.config.redaction = strategy;
        self
    }

    /// Set sensitivity level
    pub fn sensitivity(mut self, level: SensitivityLevel) -> Self {
        self.config.sensitivity = level;
        self
    }

    /// Add custom pattern
    pub fn custom_pattern(mut self, name: &str, pattern: &str, replacement: &str) -> Self {
        self.config.custom_patterns.push(CustomPiiPattern {
            name: name.to_string(),
            pattern: pattern.to_string(),
            replacement: replacement.to_string(),
        });
        self
    }

    /// Build the configuration
    pub fn build(self) -> PiiConfig {
        self.config
    }
}

impl Default for PiiConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_email_detection() {
        let detector = PiiDetector::default();
        let result = detector.detect("Contact me at john@example.com");

        assert!(result.has_pii);
        assert!(result
            .detections
            .iter()
            .any(|d| d.pii_type == PiiType::Email));
    }

    fn only(types: Vec<PiiType>) -> PiiDetector {
        PiiDetector::new(PiiConfigBuilder::new().detect(types).build())
    }

    #[test]
    fn every_type_that_can_be_asked_for_is_looked_for() {
        for (pii_type, text, kept) in [
            (
                PiiType::Passport,
                "his passport no. AAB123456 expired",
                "his [PASSPORT] expired",
            ),
            (
                PiiType::DriversLicense,
                "driver's license: B1234567",
                "[DRIVER'S LICENSE]",
            ),
            (
                PiiType::MedicalId,
                "see MRN 0012345 today",
                "see [MEDICAL ID] today",
            ),
            (
                PiiType::BankAccount,
                "to ES91 2100 0418 4502 0005 1332 from me",
                "to [BANK ACCOUNT] from me",
            ),
            (
                PiiType::BankAccount,
                "account number 12345678",
                "[BANK ACCOUNT]",
            ),
            (
                PiiType::Address,
                "at 221 Baker Street now",
                "at [ADDRESS] now",
            ),
            (
                PiiType::Address,
                "en Calle Mayor 12 hoy",
                "en [ADDRESS] hoy",
            ),
            (PiiType::Address, "en Calle Gran Vía, 28", "en [ADDRESS]"),
            (
                PiiType::DateOfBirth,
                "born 12/31/1990",
                "born [DATE OF BIRTH]",
            ),
            (PiiType::IpAddress, "from 8.8.8.8", "from [IP ADDRESS]"),
        ] {
            assert_eq!(only(vec![pii_type]).detect(text).redacted, kept);
        }
        for (pii_type, text) in [
            (PiiType::Passport, "a passport renewal"),
            (PiiType::BankAccount, "to ES92 2100 0418 4502 0005 1332"),
            (PiiType::Address, "see 3 Good Reasons"),
            (PiiType::IpAddress, "version 300.1.2.3"),
        ] {
            assert!(!only(vec![pii_type]).detect(text).has_pii, "{text}");
        }
    }

    #[test]
    fn what_sticks_out_of_an_overlap_is_hidden_too() {
        let config = PiiConfigBuilder::new()
            .detect(vec![PiiType::Ssn])
            .custom_pattern("ref", "REF-[0-9]{3}-[0-9]{2}", "[REF]")
            .build();
        let result = PiiDetector::new(config).detect("REF-123-45-6789.");
        assert!(!result.redacted.contains("6789"), "{}", result.redacted);
        assert!(result.redacted.starts_with("[REF]"), "{}", result.redacted);
        assert!(result.redacted.ends_with('.'), "{}", result.redacted);
    }

    #[test]
    fn the_same_name_twice_is_hidden_twice() {
        let config = PiiConfigBuilder::new()
            .detect(vec![PiiType::Name])
            .sensitivity(SensitivityLevel::High)
            .build();
        let result = PiiDetector::new(config).detect("John Smith met John Smith");
        assert_eq!(result.redacted, "[NAME] met [NAME]");
    }

    #[test]
    fn a_hash_says_nothing_without_the_salt_of_its_detector() {
        let config = || {
            PiiConfigBuilder::new()
                .redaction(RedactionStrategy::Hash)
                .build()
        };
        let detector = PiiDetector::new(config());
        let hash = |d: &PiiDetector| d.detect("123-45-6789").redacted;
        assert!(hash(&detector).starts_with("[HASH:"));
        assert_eq!(hash(&detector), hash(&detector));
        assert_ne!(hash(&detector), hash(&PiiDetector::new(config())));
    }

    #[test]
    fn a_custom_pattern_that_does_not_compile_is_refused() {
        let config = |pattern| {
            PiiConfigBuilder::new()
                .custom_pattern("badge", pattern, "x")
                .build()
        };
        let why = PiiDetector::try_new(config("[")).err().unwrap();
        assert!(why.contains("badge"), "{why}");
        assert!(PiiDetector::try_new(config("B-[0-9]+")).is_ok());
    }

    #[test]
    fn test_phone_detection() {
        let detector = PiiDetector::default();
        let result = detector.detect("Call me at 555-123-4567");

        assert!(result.has_pii);
        assert!(result
            .detections
            .iter()
            .any(|d| d.pii_type == PiiType::Phone));
    }

    #[test]
    fn test_ssn_detection() {
        let detector = PiiDetector::default();
        let result = detector.detect("My SSN is 123-45-6789");

        assert!(result.has_pii);
        assert!(result.detections.iter().any(|d| d.pii_type == PiiType::Ssn));
    }

    #[test]
    fn test_redaction_replace() {
        let detector = PiiDetector::default();
        let result = detector.detect("Email: test@example.com");

        assert!(result.redacted.contains("[EMAIL]"));
        assert!(!result.redacted.contains("test@example.com"));
    }

    #[test]
    fn test_redaction_mask() {
        let config = PiiConfig {
            redaction: RedactionStrategy::Mask,
            ..Default::default()
        };
        let detector = PiiDetector::new(config);
        let result = detector.detect("Email: test@example.com");

        assert!(result.redacted.contains("*"));
    }

    #[test]
    fn test_mask_value_multibyte_no_panic() {
        // mask_value previously byte-sliced; multi-byte UTF-8 (accents,
        // emoji) at a non-char-boundary panicked. Detect uses Custom
        // patterns so we can drive masking over arbitrary matched text.
        let config = PiiConfig {
            redaction: RedactionStrategy::Mask,
            detect_types: vec![PiiType::Custom],
            custom_patterns: vec![CustomPiiPattern {
                name: "token".to_string(),
                pattern: r"tok-\S+".to_string(),
                replacement: "[TOKEN]".to_string(),
            }],
            ..Default::default()
        };
        let detector = PiiDetector::new(config);
        // Mask is applied via mask_value; exercise it directly too.
        for s in ["tök-Zürich🏔️café", "tok-日本語テスト", "tök-é"] {
            let masked = detector.mask_value(s);
            // Must not panic and must produce *some* output.
            assert!(!masked.is_empty());
        }
        // End-to-end through detect() with a multi-byte custom match.
        let _ = detector.detect("token tok-Zürich🏔️ here");
    }

    #[test]
    fn detect_names_multibyte_and_spacing_no_panic() {
        // Regression: High-sensitivity name detection computed the span end as
        // `start + "word next".len()` (assuming a single ASCII space). With
        // arbitrary whitespace or multi-byte text, that offset could land off a
        // UTF-8 char boundary and panic `replace_range`. It must never panic and
        // must redact the real span.
        let config = PiiConfig {
            detect_types: vec![PiiType::Name],
            sensitivity: SensitivityLevel::High,
            ..Default::default()
        };
        let detector = PiiDetector::new(config);
        for input in [
            "john Müller lives here",
            "john  Müller",       // collapsed double space
            "john\u{00A0}Müller", // non-breaking space (is_whitespace)
            "café john Ángel",    // multi-byte before and inside next
            "bobby bob Ángel",    // common name as a substring of another word
            "mary Ísabel García",
        ] {
            let result = detector.detect(input); // must not panic
            assert!(!result.redacted.is_empty());
        }
    }

    #[test]
    fn test_credit_card_luhn() {
        let detector = PiiDetector::default();

        // Valid test card number
        assert!(detector.luhn_check("4532015112830366"));
        // Invalid number
        assert!(!detector.luhn_check("1234567890123456"));
    }

    #[test]
    fn test_no_pii() {
        let detector = PiiDetector::default();
        let result = detector.detect("This is a normal sentence.");

        assert!(!result.has_pii);
        assert!(result.detections.is_empty());
    }

    #[test]
    fn test_config_builder() {
        let config = PiiConfigBuilder::new()
            .detect(vec![PiiType::Email, PiiType::Phone])
            .redaction(RedactionStrategy::Hash)
            .sensitivity(SensitivityLevel::High)
            .build();

        assert_eq!(config.detect_types.len(), 2);
    }

    #[test]
    fn test_multiple_pii_in_one_text() {
        let detector = PiiDetector::new(PiiConfig::default());
        let result = detector.detect("Email me at test@email.com or call 555-123-4567");
        assert!(result.detections.len() >= 2);
    }

    #[test]
    fn test_sensitivity_high_detects_more() {
        let high = PiiDetector::new(
            PiiConfigBuilder::new()
                .sensitivity(SensitivityLevel::High)
                .build(),
        );
        let low = PiiDetector::new(
            PiiConfigBuilder::new()
                .sensitivity(SensitivityLevel::Low)
                .build(),
        );
        let text = "John Smith at john@test.com, SSN 123-45-6789";
        let r_high = high.detect(text);
        let r_low = low.detect(text);
        assert!(r_high.detections.len() >= r_low.detections.len());
    }

    // === Batch 13 — image-aware PII surface ===

    #[cfg(feature = "vision")]
    #[test]
    fn test_scan_image_url_with_pii_in_query_string() {
        let detector = PiiDetector::new(PiiConfig::default());
        let img = crate::vision::ImageInput::from_url("https://example.com/photo?ssn=123-45-6789");
        let result = detector.scan_image(&img, None);
        assert!(result.has_pii, "PII in URL query string should be detected");
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_scan_image_with_ocr_text() {
        let detector = PiiDetector::new(PiiConfig::default());
        let img = crate::vision::ImageInput::from_base64("AAAA", "image/png");
        let ocr = "Contact me: alice@example.com";
        let result = detector.scan_image(&img, Some(ocr));
        assert!(result.has_pii, "PII in OCR text should be detected");
        assert!(result
            .detections
            .iter()
            .any(|d| d.value.contains("alice@example.com")));
    }

    #[cfg(feature = "vision")]
    #[test]
    fn test_scan_image_clean_base64_no_pii() {
        let detector = PiiDetector::new(PiiConfig::default());
        let img = crate::vision::ImageInput::from_base64("AAAA", "image/png");
        // No URL, no OCR -> no PII surface
        let result = detector.scan_image(&img, None);
        assert!(!result.has_pii);
    }

    #[test]
    fn an_email_with_accents_and_a_phone_of_another_country_are_found_whole() {
        let text = "Es joséluis@correo.es, o el +34 612 345 678.";
        let found = PiiDetector::new(PiiConfig::default()).detect(text);
        let redacted = &found.redacted;
        for piece in ["joséluis", "correo", "612", "678", "+34"] {
            assert!(!redacted.contains(piece), "{redacted}");
        }
    }
}
