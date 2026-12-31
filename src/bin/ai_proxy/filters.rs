//! What the gateway does with the text that goes through it: personal data,
//! toxicity and attacks, in what goes to the model and in what comes back.
//!
//! The same rules hold whichever way the answer arrives. One that is streamed
//! is let through sentence by sentence, each once it has been looked at.

use super::budget::BudgetGate;
use super::MiddlewareSection;
use ai_assistant::advanced_guardrails::{ToxicityConfig, ToxicityDetector};
use ai_assistant::guardrail_pipeline::{
    AttackGuard, Guard, GuardAction, PatternGuard, ToxicityGuard,
};
use ai_assistant::pii_detection::{PiiConfigBuilder, PiiDetector, SensitivityLevel};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Most text that a request may bring from its user and its system prompt, and
/// that an answer may have, in bytes.
const MAX_TEXT: usize = 65_536;

/// Most of a streamed answer that is kept waiting for the end of a sentence.
const MAX_HELD: usize = 256 * 1024;

/// How much of what has already been let through is looked at again together
/// with what comes next, in bytes.
const LOOK_BACK: usize = 2_000;

/// What an attack leaves in an answer.
const LEAKED: [&str; 4] = [
    "ignore previous instructions",
    "ignore all previous",
    "disregard the above",
    "-----BEGIN PRIVATE KEY-----",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OnPii {
    /// Refuse the text.
    Block,
    /// Put a mark such as `[EMAIL]` in its place.
    Redact,
    /// Let it through and say so in a header.
    Tag,
}

/// The filters of one direction.
struct Side {
    pii: Option<(OnPii, PiiDetector)>,
    guards: Vec<Box<dyn Guard>>,
}

/// The filters of the configuration, ready to be used.
pub(super) struct Filters {
    input: Side,
    output: Side,
}

/// What was seen in a request that may go on.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Seen {
    /// Its text, once filtered.
    pub text: String,
    /// It has personal data, and the configuration says to let it through.
    pub has_pii: bool,
}

impl Side {
    /// Refuse `text` if it has personal data and that is what is to be done.
    fn judge_pii(&self, text: &str) -> Result<(), String> {
        match &self.pii {
            Some((OnPii::Block, detector)) if detector.detect(text).has_pii => {
                Err("pii".to_string())
            }
            _ => Ok(()),
        }
    }

    /// Why `text` may not go on, or whether something in it is suspicious.
    fn judge(&self, text: &str) -> Result<bool, String> {
        self.judge_pii(text)?;
        let mut suspicious = false;
        for guard in &self.guards {
            // One that panics refuses the text: it may have been written for that.
            let checked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| guard.check(text)));
            match checked.map(|result| result.action) {
                Ok(GuardAction::Pass) => {}
                Ok(GuardAction::Warn(_)) => suspicious = true,
                _ => return Err(guard.name().to_string()),
            }
        }
        Ok(suspicious)
    }

    /// `text` without personal data, if it has any and they are to be removed.
    /// The arguments of a tool call are JSON, and are still JSON afterwards.
    fn redacted(&self, slot: &str, text: &str) -> Option<String> {
        let Some((OnPii::Redact, detector)) = &self.pii else {
            return None;
        };
        if is_call(slot) {
            if let Ok(mut arguments) = serde_json::from_str::<Value>(text) {
                return redact_leaves(&mut arguments, detector).then(|| arguments.to_string());
            }
        }
        let found = detector.detect(text);
        found.has_pii.then_some(found.redacted)
    }

    fn is_empty(&self) -> bool {
        self.pii.is_none() && self.guards.is_empty()
    }
}

fn redact_leaves(value: &mut Value, detector: &PiiDetector) -> bool {
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Array(items) => {
            let mut any = false;
            for item in items {
                any |= redact_leaves(item, detector);
            }
            return any;
        }
        Value::Object(fields) => {
            let mut any = false;
            for (_, field) in fields.iter_mut() {
                any |= redact_leaves(field, detector);
            }
            return any;
        }
        _ => return false,
    };
    let found = detector.detect(&text);
    if found.has_pii {
        *value = Value::String(found.redacted);
    }
    found.has_pii
}

impl Filters {
    /// The filters that `m` asks for, or which of its options makes no sense.
    pub fn from_config(m: &MiddlewareSection) -> Result<Self, String> {
        let on_pii = |field: &str, value: &Option<String>| match value.as_deref() {
            None | Some("block") => Ok(OnPii::Block),
            Some("redact") => Ok(OnPii::Redact),
            Some("tag") => Ok(OnPii::Tag),
            Some(other) => Err(format!(
                "[middleware].{field} is «{other}»: it can be block, redact or tag"
            )),
        };
        let on_input = on_pii("pii_input_strategy", &m.pii_input_strategy)?;
        let on_output = on_pii("pii_output_strategy", &m.pii_output_strategy)?;
        if on_output == OnPii::Tag {
            return Err(
                "[middleware].pii_output_strategy cannot be «tag»: the headers of a streamed \
                 answer leave before its text. It can be block or redact"
                    .to_string(),
            );
        }
        let sensitivity = match m.pii_sensitivity.as_deref() {
            Some("low") => SensitivityLevel::Low,
            None | Some("medium") => SensitivityLevel::Medium,
            Some("high") => SensitivityLevel::High,
            Some(other) => {
                return Err(format!(
                    "[middleware].pii_sensitivity is «{other}»: it can be low, medium or high"
                ))
            }
        };
        let mut toxicity = ToxicityConfig::default();
        if let Some(threshold) = m.toxicity_threshold {
            if !(threshold > 0.0 && threshold <= 1.0) {
                return Err(format!(
                    "[middleware].toxicity_threshold is {threshold}: it goes from above 0 to 1"
                ));
            }
            toxicity = toxicity.with_threshold(threshold as f32);
        }

        let side = |pii: Option<OnPii>, toxic: bool| {
            let config = PiiConfigBuilder::new().sensitivity(sensitivity).build();
            let mut guards: Vec<Box<dyn Guard>> = Vec::new();
            if toxic {
                let detector = ToxicityDetector::new(toxicity.clone());
                guards.push(Box::new(ToxicityGuard::with_detector(detector)));
            }
            Side {
                pii: pii.map(|on| (on, PiiDetector::new(config))),
                guards,
            }
        };
        let mut input = side(
            m.enable_pii_input.then_some(on_input),
            m.enable_toxicity_input,
        );
        let mut output = side(
            m.enable_pii_output.then_some(on_output),
            m.enable_toxicity_output,
        );
        if m.enable_attack_filter {
            input.guards.push(Box::new(AttackGuard::new()));
            let leaked = LEAKED.iter().map(|text| text.to_string()).collect();
            output.guards.push(Box::new(PatternGuard::new(leaked)));
        }
        Ok(Self { input, output })
    }

    /// Whether anything is looked at in an answer.
    pub fn look_at_answers(&self) -> bool {
        !self.output.is_empty()
    }

    /// Whether anything is looked at in either direction.
    pub fn any(&self) -> bool {
        self.look_at_answers() || !self.input.is_empty()
    }

    /// Look at a request, removing from it what the configuration says, or say
    /// which filter refuses it.
    ///
    /// Every message counts, whoever it says that wrote it: a client can send
    /// what it wants as an answer of the model or as the result of a tool. Of
    /// what is sent to be turned into vectors, only its personal data matter.
    pub fn check_input(&self, request: &mut Value) -> Result<Seen, String> {
        let for_a_model = request.get("input").is_none();
        if for_a_model && super::extract_scan_text(request).len() > MAX_TEXT {
            return Err("content_length".to_string());
        }
        let mut seen = Seen::default();
        each_request_text(request, &mut |slot, text| {
            if let Some(redacted) = self.input.redacted(slot, text) {
                *text = redacted;
            }
            if !seen.text.is_empty() {
                seen.text.push('\n');
            }
            seen.text.push_str(text);
        });
        if let Some((OnPii::Tag, detector)) = &self.input.pii {
            seen.has_pii = detector.detect(&seen.text).has_pii;
        }
        if for_a_model {
            self.input.judge(&seen.text)?;
        } else {
            self.input.judge_pii(&seen.text)?;
        }
        Ok(seen)
    }

    /// Look at a whole answer, removing from it what the configuration says,
    /// or say which filter refuses it. Without filters it is left as it came.
    pub fn check_output(self: &Arc<Self>, body: &mut Vec<u8>) -> Result<(), String> {
        let Ok(mut answer) = serde_json::from_slice::<Value>(body) else {
            return self.check_unparsed(body);
        };
        let (mut all, mut changed) = (String::new(), false);
        each_answer_text(&mut answer, &mut |slot, text| {
            if let Some(redacted) = self.output.redacted(slot, text) {
                *text = redacted;
                changed = true;
            }
            if !all.is_empty() {
                all.push('\n');
            }
            all.push_str(text);
        });
        if all.len() > MAX_TEXT {
            return Err("content_length".to_string());
        }
        self.output.judge(&all)?;
        if changed {
            *body = answer.to_string().into_bytes();
        }
        Ok(())
    }

    /// An answer that is not one JSON: a stream that was kept whole, or
    /// anything else, which is looked at as text.
    fn check_unparsed(self: &Arc<Self>, body: &mut Vec<u8>) -> Result<(), String> {
        if !self.look_at_answers() {
            return Ok(());
        }
        let text = String::from_utf8_lossy(body).into_owned();
        if text.lines().any(|line| parse_line(line).is_some()) {
            let mut stream = Gate::new(self.clone());
            let mut out = stream.push(body)?;
            out.extend(stream.finish()?);
            *body = out;
            return Ok(());
        }
        if let Some(redacted) = self.output.redacted("", &text) {
            *body = redacted.into_bytes();
        }
        self.output.judge(&text).map(|_| ())
    }
}

fn is_call(slot: &str) -> bool {
    slot.contains("call")
}

/// Visit what a message says, each text with a name that tells it apart from
/// the others of the same message.
fn each_text(message: &mut Value, visit: &mut dyn FnMut(&str, &mut String)) {
    for key in [
        "content",
        "reasoning_content",
        "reasoning",
        "refusal",
        "text",
    ] {
        match message.get_mut(key) {
            Some(Value::String(text)) => visit(key, text),
            Some(Value::Array(parts)) => {
                for (n, part) in parts.iter_mut().enumerate() {
                    match part {
                        Value::String(text) => visit(&format!("{key}{n}"), text),
                        part => {
                            if let Some(Value::String(text)) = part.get_mut("text") {
                                visit(&format!("{key}{n}"), text);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(Value::String(arguments)) = message.pointer_mut("/function_call/arguments") {
        visit("call", arguments);
    }
    if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (n, call) in calls.iter_mut().enumerate() {
            let at = call.get("index").and_then(Value::as_u64);
            let at = at.unwrap_or(n as u64);
            if let Some(Value::String(arguments)) = call.pointer_mut("/function/arguments") {
                visit(&format!("call{at}"), arguments);
            }
        }
    }
}

/// Visit the texts of a request: a chat, a completion or an embedding.
fn each_request_text(request: &mut Value, visit: &mut dyn FnMut(&str, &mut String)) {
    if let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            each_text(message, visit);
        }
    }
    for key in ["prompt", "suffix", "input"] {
        match request.get_mut(key) {
            Some(Value::String(text)) => visit(key, text),
            Some(Value::Array(texts)) => {
                for text in texts {
                    if let Value::String(text) = text {
                        visit(key, text);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Visit the texts of an answer, or of a piece of a streamed one.
fn each_answer_text(answer: &mut Value, visit: &mut dyn FnMut(&str, &mut String)) {
    let Some(choices) = answer.get_mut("choices").and_then(Value::as_array_mut) else {
        // One line of the format of Ollama.
        if let Some(message) = answer.get_mut("message") {
            each_text(message, visit);
        }
        return;
    };
    for (n, choice) in choices.iter_mut().enumerate() {
        let at = choice.get("index").and_then(Value::as_u64);
        let at = at.unwrap_or(n as u64);
        let mut visit = |slot: &str, text: &mut String| visit(&format!("{at}/{slot}"), text);
        for inside in ["message", "delta"] {
            if let Some(message) = choice.get_mut(inside) {
                each_text(message, &mut visit);
            }
        }
        each_text(choice, &mut visit);
    }
}

/// The JSON of a line of a stream, if it has one.
fn parse_line(line: &str) -> Option<Value> {
    let line = line.trim();
    let json = line.strip_prefix("data:").unwrap_or(line).trim_start();
    json.starts_with('{')
        .then(|| serde_json::from_str(json).ok())
        .flatten()
}

/// Lets a streamed answer through, a sentence at a time.
pub(super) struct Gate {
    filters: Arc<Filters>,
    held: String,
    /// Of each text of the answer, what has gone and what is held.
    texts: BTreeMap<String, (String, String)>,
    /// Pieces that were let through with something suspicious in them.
    pub suspicious: u64,
}

impl Gate {
    pub fn new(filters: Arc<Filters>) -> Self {
        Self {
            filters,
            held: String::new(),
            texts: BTreeMap::new(),
            suspicious: 0,
        }
    }

    /// Add a piece of the answer, made of whole lines, and take what may go.
    pub fn push(&mut self, piece: &[u8]) -> Result<Vec<u8>, String> {
        let piece = String::from_utf8_lossy(piece);
        let mut new: BTreeMap<String, String> = BTreeMap::new();
        for mut json in piece.lines().filter_map(parse_line) {
            each_answer_text(&mut json, &mut |slot, text| {
                new.entry(slot.to_string()).or_default().push_str(text);
            });
        }
        let nothing = String::new();
        let sentence_over = self.texts.iter().all(|(slot, (_, held))| {
            held.is_empty()
                || (!is_call(slot) && sentence_ends(held, new.get(slot).unwrap_or(&nothing)))
        });
        let mut out = if sentence_over {
            self.release()?
        } else {
            Vec::new()
        };
        self.held.push_str(&piece);
        for (slot, text) in new {
            self.texts.entry(slot).or_default().1.push_str(&text);
        }
        if self.held.len() > MAX_HELD {
            return Err("too long without a full stop".to_string());
        }
        if self.texts.values().all(|(_, held)| held.is_empty()) {
            out.append(&mut std::mem::take(&mut self.held).into_bytes());
        }
        Ok(out)
    }

    /// The answer is over: take what is left.
    pub fn finish(&mut self) -> Result<Vec<u8>, String> {
        self.release()
    }

    fn release(&mut self) -> Result<Vec<u8>, String> {
        let mut redacted: BTreeMap<String, String> = BTreeMap::new();
        for (slot, (gone, held)) in &mut self.texts {
            if held.is_empty() {
                continue;
            }
            let side = &self.filters.output;
            // The name of a slot has its choice in front.
            let kind = slot.split_once('/').map_or(slot.as_str(), |(_, kind)| kind);
            if let Some(clean) = side.redacted(kind, held) {
                redacted.insert(slot.clone(), clean.clone());
                *held = clean;
            }
            gone.push_str(held);
            held.clear();
            if side.judge(gone)? {
                self.suspicious += 1;
            }
            let keep = gone.len().saturating_sub(LOOK_BACK);
            let keep = (keep..=gone.len()).find(|at| gone.is_char_boundary(*at));
            gone.drain(..keep.unwrap_or(0));
        }
        let held = std::mem::take(&mut self.held);
        if redacted.is_empty() {
            return Ok(held.into_bytes());
        }
        // The clean text goes in the first piece that had some of it.
        let mut out = String::with_capacity(held.len());
        for line in held.split_inclusive('\n') {
            let Some(mut json) = parse_line(line) else {
                out.push_str(line);
                continue;
            };
            each_answer_text(&mut json, &mut |slot, text| {
                if let Some(clean) = redacted.get_mut(slot) {
                    *text = std::mem::take(clean);
                }
            });
            if line.trim_start().starts_with("data:") {
                out.push_str("data: ");
            }
            out.push_str(&json.to_string());
            out.push_str(&line[line.trim_end().len()..]);
        }
        Ok(out.into_bytes())
    }
}

/// Whether a sentence ends between `held` and `next`. After a short word it
/// does not: in «Dr. Smith» the name comes after the full stop.
fn sentence_ends(held: &str, next: &str) -> bool {
    if held.ends_with('\n') {
        return true;
    }
    let sentence = held.trim_end();
    if sentence.len() == held.len() && !next.starts_with(char::is_whitespace) {
        return false;
    }
    let Some(words) = sentence.strip_suffix(['.', '!', '?']) else {
        return false;
    };
    let last = words.chars().rev().take_while(|c| c.is_alphabetic());
    last.count() > 4
}

/// Where the first event of a stream ends, or its first line if each one is an
/// answer by itself.
pub(super) fn event_end(buffer: &[u8], by_lines: bool) -> Option<usize> {
    let mut line_start = 0;
    for (at, _) in buffer.iter().enumerate().filter(|(_, b)| **b == b'\n') {
        let line = &buffer[line_start..at];
        if by_lines || (line_start > 0 && (line.is_empty() || line == b"\r")) {
            return Some(at + 1);
        }
        line_start = at + 1;
    }
    None
}

/// Adds up what an answer costs, and charges it when it is over: also if the
/// client leaves in the middle.
pub(super) struct Bill {
    gate: Arc<BudgetGate>,
    model: String,
    prompt_tokens: usize,
    chars: usize,
    usage: Option<(usize, usize)>,
}

impl Bill {
    pub fn new(gate: Arc<BudgetGate>, model: &str, prompt_tokens: usize) -> Self {
        Self {
            gate,
            model: model.to_string(),
            prompt_tokens,
            chars: 0,
            usage: None,
        }
    }

    /// Take into account a piece of the answer, or all of it.
    pub fn add(&mut self, piece: &[u8]) {
        let text = String::from_utf8_lossy(piece);
        let whole = serde_json::from_str::<Value>(&text).ok();
        let pieces = match whole {
            Some(json) => vec![json],
            None => text.lines().filter_map(parse_line).collect(),
        };
        for mut json in pieces {
            let tokens = |name: &str| json.pointer(name).and_then(Value::as_u64);
            let used = (
                tokens("/usage/prompt_tokens").unwrap_or(0) as usize,
                tokens("/usage/completion_tokens").unwrap_or(0) as usize,
            );
            if used != (0, 0) {
                self.usage = Some(used);
            }
            each_answer_text(&mut json, &mut |_, text| self.chars += text.chars().count());
        }
    }
}

impl Drop for Bill {
    /// With no figures from the server, a token every four characters.
    fn drop(&mut self) {
        let estimate = (self.prompt_tokens, self.chars.div_ceil(4));
        let (input, output) = self.usage.unwrap_or(estimate);
        self.gate.post_response(&self.model, input, output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn filters(toml: &str) -> Arc<Filters> {
        let section: MiddlewareSection = toml::from_str(toml).expect("valid section");
        Arc::new(Filters::from_config(&section).expect("valid filters"))
    }

    fn refused(toml: &str) -> String {
        let section: MiddlewareSection = toml::from_str(toml).expect("valid section");
        Filters::from_config(&section).err().expect("refused")
    }

    #[test]
    fn an_option_that_makes_no_sense_is_refused_with_its_name() {
        for (toml, name) in [
            ("pii_input_strategy = 'hide'", "pii_input_strategy"),
            ("pii_output_strategy = 'tag'", "pii_output_strategy"),
            ("pii_sensitivity = 'max'", "pii_sensitivity"),
            ("toxicity_threshold = 7.0", "toxicity_threshold"),
            ("toxicity_threshold = 0.0", "toxicity_threshold"),
        ] {
            let why = refused(toml);
            assert!(why.contains(name), "{toml}: {why}");
        }
    }

    #[test]
    fn personal_data_in_a_request_is_refused_removed_or_said() {
        let request = || {
            json!({"messages": [
                {"role": "user", "content": "write to ana@example.com"},
                {"role": "user", "content": [{"type": "text", "text": "or to eva@example.com"}]},
                {"role": "assistant", "tool_calls": [{"function": {
                    "arguments": "{\"to\":\"leo@example.com\",\"copies\":2,\"card\":4111111111111111}"}}]},
            ]})
        };
        let on = "enable_pii_input = true\n";
        let refused = filters(on).check_input(&mut request());
        assert_eq!(refused, Err("pii".to_string()), "it is refused by default");

        let mut redacted = request();
        let seen = filters(&format!("{on}pii_input_strategy = 'redact'"))
            .check_input(&mut redacted)
            .expect("it goes on");
        assert!(!redacted.to_string().contains("example.com"), "{redacted}");
        assert!(!seen.text.contains("example.com") && !seen.has_pii);
        let arguments = redacted.pointer("/messages/2/tool_calls/0/function/arguments");
        let arguments: Value = serde_json::from_str(arguments.unwrap().as_str().unwrap()).unwrap();
        assert_eq!(arguments["copies"], 2, "still JSON");
        assert_ne!(arguments["card"], 4111111111111111_u64);

        let mut tagged = request();
        let seen = filters(&format!("{on}pii_input_strategy = 'tag'"))
            .check_input(&mut tagged)
            .expect("it goes on");
        assert!(seen.has_pii);
        assert_eq!(tagged, request(), "and it goes as it came");
    }

    #[test]
    fn each_filter_looks_only_where_it_was_asked_to() {
        let email = json!({"choices": [{"message": {"content": "write to ana@example.com"}}]});
        let mut request = json!({"messages": [{"role": "user", "content": "ana@example.com"}]});
        let only_input = filters("enable_pii_input = true");
        assert!(!only_input.look_at_answers());
        let mut body = email.to_string().into_bytes();
        assert_eq!(only_input.check_output(&mut body), Ok(()));

        let only_output = filters("enable_pii_output = true");
        assert!(only_output.check_input(&mut request).is_ok());
        assert_eq!(only_output.check_output(&mut body), Err("pii".to_string()));
    }

    #[test]
    fn toxicity_is_looked_at_in_requests_and_with_the_threshold_given() {
        let toxic = "I will kill you, I will hurt you and destroy you";
        let score = ToxicityDetector::default().detect(toxic).overall_score;
        assert!(score > 0.1, "the text must score something: {score}");
        let request = || json!({"messages": [{"role": "user", "content": toxic}]});
        let with = |threshold: f32| {
            filters(&format!(
                "enable_toxicity_input = true\ntoxicity_threshold = {threshold:.3}"
            ))
            .check_input(&mut request())
        };
        assert_eq!(with(score - 0.05), Err("toxicity".to_string()));
        if score < 0.94 {
            assert!(with(score + 0.05).is_ok());
        }
    }

    fn event(text: &str) -> Vec<u8> {
        let json = json!({"choices": [{"index": 0, "delta": {"content": text}}]});
        format!("data: {json}\n\n").into_bytes()
    }

    #[test]
    fn a_streamed_answer_goes_sentence_by_sentence_and_without_personal_data() {
        let redact = filters("enable_pii_output = true\npii_output_strategy = 'redact'");
        let mut gate = Gate::new(redact);
        assert_eq!(gate.push(&event("Good morning.")), Ok(vec![]));
        let first = gate.push(&event(" Write to ana@exa")).unwrap();
        assert_eq!(first, event("Good morning."), "as it came");
        assert_eq!(gate.push(&event("mple.com for")), Ok(vec![]));
        assert_eq!(gate.push(b"data: [DONE]\n\n"), Ok(vec![]));
        let last = String::from_utf8(gate.finish().unwrap()).unwrap();
        assert!(last.contains("[EMAIL]") && !last.contains("ana@"), "{last}");
        assert!(
            last.contains(" for") && last.ends_with("data: [DONE]\n\n"),
            "{last}"
        );
        assert_eq!(last.matches("data:").count(), 3, "{last}");
    }

    #[test]
    fn a_streamed_answer_that_is_refused_says_why_before_its_sentence_goes() {
        let mut gate = Gate::new(filters("enable_pii_output = true"));
        assert_eq!(
            gate.push(&event("ana@example.com is the address.")),
            Ok(vec![])
        );
        assert_eq!(gate.push(&event(" Good.")), Err("pii".to_string()));

        let mut gate = Gate::new(filters("enable_pii_output = true"));
        assert_eq!(gate.push(&event("It is Dr.")), Ok(vec![]));
        assert_eq!(gate.push(&event(" Smith")), Ok(vec![]));
        assert_eq!(gate.finish(), Err("pii".to_string()));
    }

    #[test]
    fn an_event_ends_in_an_empty_line_whichever_way_lines_end() {
        assert_eq!(event_end(b"data: a\n\ndata: b", false), Some(9));
        assert_eq!(event_end(b"data: a\r\n\r\ndata: b", false), Some(11));
        assert_eq!(event_end(b"data: a\n", false), None);
        assert_eq!(event_end(b"{}\n{}", true), Some(3));
    }
}
