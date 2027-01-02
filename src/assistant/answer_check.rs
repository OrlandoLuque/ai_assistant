//! Each answer is checked before it is given, if `anti_hallucination_config` or
//! `quality_gate_runner` say how.
//!
//! It is done where the answer is generated and not where it is read, because it may
//! ask a model, and reading must not wait.

use super::*;
use crate::anti_hallucination::{
    AntiHallucinationConfig, AntiHallucinationPipeline, UngroundedClaimStrategy,
};
use crate::chain_of_verification::{ChainOfVerification, CoVeConfig, VerificationContext};
use crate::faithfulness::{FaithfulnessConfig, FaithfulnessScorer};
use crate::llm_enhance::{prompt_wrap, LlmEnhancer};
use crate::llm_provider::LlmProvider;
use crate::quality_gates::{QualityGate, QualityGateRunner, QualityScores};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

/// What the check of an answer found.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct AnswerCheck {
    /// The answer as the model wrote it.
    pub original: String,
    /// How sure the answer sounds (0.0-1.0).
    pub confidence: f64,
    /// The part of its claims that something supports. 1.0 if it has none.
    pub grounding_ratio: f64,
    /// How faithful it is to what the model was given, if that was asked and the
    /// model was given something.
    pub faithfulness: Option<f64>,
    /// Whether another text was given in its place because it was not sure enough.
    pub abstained: bool,
    /// The times that a model was asked about it.
    pub model_calls: usize,
    /// The quality gates that it did not pass and that let it go.
    pub warnings: Vec<String>,
}

/// Where the last check is left.
pub(super) type LastCheck = Arc<Mutex<Option<AnswerCheck>>>;

type Person = Arc<dyn Fn(&str) -> bool + Send + Sync>;

pub(super) struct Checks {
    config: Option<AntiHallucinationConfig>,
    gates: Vec<QualityGate>,
    /// What the model was given to answer from.
    knowledge: String,
    model: Arc<dyn LlmEnhancer>,
    person: Option<Person>,
    last: LastCheck,
}

/// The model that answered, for the questions about its answer.
struct SameModel {
    provider: Arc<dyn LlmProvider>,
    name: String,
    model: String,
}

impl LlmEnhancer for SameModel {
    fn generate(&self, prompt: &str, _: usize) -> Result<String, String> {
        let answer = self.provider.generate(&[ChatMessage::user(prompt)], "");
        answer
            .map(|text| after_the_thinking(&text).1.to_string())
            .map_err(|e| format!("{e:#}"))
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn provider_name(&self) -> &str {
        &self.name
    }
}

/// What the model wrote while it thought, and the answer.
fn after_the_thinking(text: &str) -> (&str, &str) {
    let end = ["</think>", "</thinking>"]
        .iter()
        .filter_map(|tag| text.rfind(tag).map(|at| at + tag.len()))
        .max();
    text.split_at(end.unwrap_or(0))
}

fn sentences(text: &str) -> Vec<&str> {
    let parts = text.split(['.', '\n']).map(str::trim);
    parts.filter(|s| s.len() > 5).collect()
}

impl Checks {
    fn ask(model: &dyn LlmEnhancer, prompt: &str) -> Option<String> {
        if !model.is_available() {
            return None;
        }
        let answer = model.generate(prompt, 60);
        answer
            .map_err(|e| log::warn!("the answer was not verified: {e}"))
            .ok()
    }

    /// Whether the model says that `claim` is right.
    fn is_right(&self, claim: &str) -> bool {
        let from = if self.knowledge.is_empty() {
            String::new()
        } else {
            format!("Reference:\n{}\n\n", prompt_wrap(&self.knowledge))
        };
        let prompt = format!(
            "{from}Claim:\n{}\n\nIs the claim right{}? Answer with one word: yes or no.",
            prompt_wrap(claim),
            if from.is_empty() {
                ""
            } else {
                " according to the reference"
            }
        );
        let answer = Self::ask(&*self.model, &prompt).unwrap_or_default();
        let first = answer.split(|c: char| !c.is_alphanumeric());
        first
            .into_iter()
            .find(|word| !word.is_empty())
            .is_some_and(|word| word.eq_ignore_ascii_case("yes"))
    }

    /// The answer to give for `text`, or why none is given.
    pub(super) fn check(&self, text: &str) -> anyhow::Result<String> {
        let (thought, answer) = after_the_thinking(text);
        let knowledge = Some(self.knowledge.as_str()).filter(|k| !k.is_empty());
        let on = self.config.clone().filter(|c| c.enabled);
        // Without it only the scores are wanted, for the gates
        let config = on.clone().unwrap_or_else(|| {
            AntiHallucinationConfig::default()
                .with_enabled(true)
                .with_ungrounded_strategy(UngroundedClaimStrategy::Warn)
        });
        let most = config.max_extra_llm_calls;
        let (chain, faithfulness) = (config.chain_of_verification, config.faithfulness_scoring);
        let strategy = config.ungrounded_strategy;
        let pipeline = AntiHallucinationPipeline::new(config);
        let found = match (&self.person, strategy) {
            (Some(person), UngroundedClaimStrategy::Ask) => {
                pipeline.process_with(answer, knowledge, &**person)
            }
            _ if strategy.requires_verification() => {
                pipeline.process_with(answer, knowledge, &|claim| self.is_right(claim))
            }
            _ => pipeline.process(answer, knowledge),
        };
        let mut calls = match strategy.requires_verification() {
            true => found.llm_calls_used,
            false => 0,
        };
        let mut given = match on {
            Some(_) => found.processed_text.clone(),
            None => answer.to_string(),
        };

        if let Some(knowledge) = knowledge.filter(|_| chain && !found.abstained) {
            if calls < most {
                let model = self.model.clone();
                let config = CoVeConfig::default().with_max_llm_calls(most - calls);
                let sources = sentences(knowledge).into_iter().enumerate();
                let sources: Vec<_> = sources
                    .map(|(i, sentence)| VerificationContext {
                        source_id: format!("knowledge-{}", i + 1),
                        source_type: "RAG".to_string(),
                        content: sentence.to_string(),
                        reliability: 0.9,
                    })
                    .collect();
                let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let count = asked.clone();
                let verified = ChainOfVerification::new(config)
                    .with_llm_verifier(move |prompt| {
                        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        Self::ask(&*model, prompt)
                    })
                    .verify(&given, &sources);
                calls += asked.load(std::sync::atomic::Ordering::Relaxed);
                given = verified.corrected_response;
            } else {
                log::warn!("no calls left for the chain of verification: {most} at most");
            }
        }

        let faithfulness = knowledge.filter(|_| faithfulness).map(|knowledge| {
            let scorer = FaithfulnessScorer::new(FaithfulnessConfig::default());
            scorer.score(answer, &sentences(knowledge)).overall_score
        });
        let mut check = AnswerCheck {
            original: answer.to_string(),
            confidence: found.overall_confidence,
            grounding_ratio: found.grounding_ratio(),
            faithfulness,
            abstained: found.abstained,
            model_calls: calls,
            warnings: Vec::new(),
        };
        let gates = QualityGateRunner::new(self.gates.clone()).run(&QualityScores {
            faithfulness,
            confidence: Some(check.confidence),
            grounding_ratio: Some(check.grounding_ratio),
            ..Default::default()
        });
        for gate in &gates.logged {
            log::info!("the answer does not pass the gate '{gate}'");
        }
        check.warnings = gates.warnings;
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Some(check);
        if !gates.passed {
            anyhow::bail!(
                "the answer does not pass the quality gates: {}",
                gates.failing_gates.join(", ")
            );
        }
        Ok(format!("{thought}{given}"))
    }

    /// Pass on what `generate` says as it comes, and the whole answer once it is
    /// checked. The model has ended by then, so its place is free for the questions.
    pub(super) fn streamed(
        &self,
        tx: &Sender<AiResponse>,
        generate: impl FnOnce(&Sender<AiResponse>) -> anyhow::Result<()> + Send,
    ) -> anyhow::Result<()> {
        let (inner, said) = mpsc::channel();
        let mut whole = None;
        let ended = thread::scope(|scope| {
            let model = scope.spawn(move || generate(&inner));
            for said in said {
                let sent = match said {
                    AiResponse::Complete(text) => {
                        whole = Some(text);
                        Ok(())
                    }
                    other => tx.send(other),
                };
                if sent.is_err() {
                    break; // Nobody listens: the model finds out when it says more
                }
            }
            model.join()
        });
        ended.map_err(|_| anyhow::anyhow!("the model panicked"))??;
        if let Some(text) = whole {
            let _ = tx.send(AiResponse::Complete(self.check(&text)?));
        }
        Ok(())
    }
}

/// A provider whose answers are checked.
struct CheckedProvider {
    inner: Arc<dyn LlmProvider>,
    checks: Checks,
}

impl LlmProvider for CheckedProvider {
    fn generate(&self, conversation: &[ChatMessage], system: &str) -> anyhow::Result<String> {
        self.checks
            .check(&self.inner.generate(conversation, system)?)
    }

    fn generate_streaming(
        &self,
        conversation: &[ChatMessage],
        system: &str,
        tx: &Sender<AiResponse>,
    ) -> anyhow::Result<()> {
        self.checks.streamed(tx, |tx| {
            self.inner.generate_streaming(conversation, system, tx)
        })
    }

    fn generate_streaming_cancellable(
        &self,
        conversation: &[ChatMessage],
        system: &str,
        tx: &Sender<AiResponse>,
        cancel: &CancellationToken,
    ) -> anyhow::Result<()> {
        self.checks.streamed(tx, |tx| {
            self.inner
                .generate_streaming_cancellable(conversation, system, tx, cancel)
        })
    }

    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }
}

impl AiAssistant {
    /// What the check of the last answer found. Nothing if it was not checked.
    pub fn answer_check(&self) -> Option<AnswerCheck> {
        let last = self.last_check.lock();
        last.unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// How to check an answer that is given from `knowledge`, if it has to be.
    pub(super) fn checks(&self, config: &AiConfig, knowledge: &str) -> Option<Checks> {
        *self.last_check.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let on = self.anti_hallucination_config.clone().filter(|c| c.enabled);
        let gates = self.quality_gate_runner.as_ref();
        let gates = gates.map(|g| g.gates().to_vec()).unwrap_or_default();
        if on.is_none() && gates.is_empty() {
            return None;
        }
        let asks = |c: &AntiHallucinationConfig| {
            c.ungrounded_strategy.requires_verification() || c.chain_of_verification
        };
        if let (Some(dashboard), true) = (&self.cost_dashboard, on.as_ref().is_some_and(asks)) {
            let who = (
                config.provider.display_name(),
                config.selected_model.as_str(),
            );
            dashboard.let_own_calls(&self.own_calls, who, estimate_tokens(knowledge));
        }
        let model = SameModel {
            provider: self.resolve_provider_for(config),
            name: config.provider.display_name().to_string(),
            model: config.selected_model.clone(),
        };
        let model = crate::cost_integration::Counted::new(Box::new(model), self.own_calls.clone());
        Some(Checks {
            config: on,
            gates,
            knowledge: knowledge.to_string(),
            model: Arc::new(model),
            person: self.person(),
            last: self.last_check.clone(),
        })
    }

    #[cfg(feature = "autonomous")]
    fn person(&self) -> Option<Person> {
        use crate::user_interaction::{UserQuery, UserResponse};
        let manager = self.interaction_manager.clone()?;
        Some(Arc::new(move |claim: &str| {
            let question = format!("Nothing supports this. Is it right? {claim}");
            let answer = manager.ask("ai_assistant", UserQuery::confirmation(question));
            matches!(answer, UserResponse::Confirmed(true))
        }))
    }

    #[cfg(not(feature = "autonomous"))]
    fn person(&self) -> Option<Person> {
        None
    }

    /// The provider that answers `question` from `knowledge`, and checks the answer.
    pub(super) fn provider_to_answer(
        &self,
        config: &AiConfig,
        question: &str,
        knowledge: &str,
    ) -> Arc<dyn LlmProvider> {
        let mut config = config.clone();
        if let Some(checking) = &self.anti_hallucination_config {
            let pipeline = AntiHallucinationPipeline::new(checking.clone());
            if let Some(temperature) = pipeline.suggest_temperature(question) {
                config.temperature = temperature;
            }
        }
        let inner = self.resolve_provider_for(&config);
        match self.checks(&config, knowledge) {
            Some(checks) => Arc::new(CheckedProvider { inner, checks }),
            None => inner,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality_gates::QualityMetric;

    const KNOWN: &str = "The bridge was built in 1932. The bridge is made of steel.";
    const ANSWER: &str =
        "The bridge was built in 1932. Napoleon crossed the ocean with 400 whales.";

    /// Answers with `ANSWER`, and to what it is asked about it with `verdict`.
    struct Model {
        verdict: &'static str,
        asked: Mutex<Vec<String>>,
    }

    impl LlmProvider for Model {
        fn generate(&self, conversation: &[ChatMessage], _: &str) -> anyhow::Result<String> {
            let last = conversation.last().unwrap().content.clone();
            if last.contains("Claim:") {
                self.asked.lock().unwrap().push(last);
                return Ok(self.verdict.to_string());
            }
            Ok(format!("<think>Napoleon had 400 whales.</think>{ANSWER}"))
        }

        fn generate_streaming(
            &self,
            conversation: &[ChatMessage],
            system: &str,
            tx: &Sender<AiResponse>,
        ) -> anyhow::Result<()> {
            let text = self.generate(conversation, system)?;
            let _ = tx.send(AiResponse::Chunk(text.clone()));
            let _ = tx.send(AiResponse::Complete(text));
            Ok(())
        }

        fn generate_streaming_cancellable(
            &self,
            conversation: &[ChatMessage],
            system: &str,
            tx: &Sender<AiResponse>,
            _: &CancellationToken,
        ) -> anyhow::Result<()> {
            self.generate_streaming(conversation, system, tx)
        }
    }

    fn assistant(
        verdict: &'static str,
        config: Option<AntiHallucinationConfig>,
    ) -> (AiAssistant, Arc<Model>) {
        let model = Arc::new(Model {
            verdict,
            asked: Mutex::default(),
        });
        let mut ai = AiAssistant::new();
        ai.set_llm_provider(model.clone());
        ai.anti_hallucination_config = config;
        (ai, model)
    }

    fn on(strategy: UngroundedClaimStrategy) -> AntiHallucinationConfig {
        AntiHallucinationConfig::default()
            .with_enabled(true)
            .with_ungrounded_strategy(strategy)
    }

    fn streamed(ai: &mut AiAssistant) -> Result<String, String> {
        ai.send_message_cancellable("Who built it?".to_string(), KNOWN);
        loop {
            match ai.poll_response() {
                Some(AiResponse::Complete(text)) => return Ok(text),
                Some(AiResponse::Error(why)) => return Err(why),
                _ => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
    }

    fn whole(ai: &mut AiAssistant) -> Result<String, String> {
        let answer = ai.generate_sync("Who built it?".to_string(), KNOWN);
        answer.map_err(|e| e.to_string())
    }

    #[test]
    fn what_nothing_supports_is_marked_in_every_answer() {
        for ask in [whole, streamed] {
            let (mut ai, model) = assistant("no", Some(on(UngroundedClaimStrategy::Mark)));
            let text = ask(&mut ai).unwrap();
            assert!(text.contains("[unverified] Napoleon"), "{text}");
            assert!(!text.contains("[unverified] The bridge"), "{text}");
            assert!(ai.conversation.last().unwrap().content.contains("[unver"));
            let check = ai.answer_check().unwrap();
            assert_eq!(check.original, ANSWER);
            assert!(check.grounding_ratio < 1.0 && check.model_calls == 0);
            assert!(model.asked.lock().unwrap().is_empty());
        }
        // Off, or not there: as the model says.
        for config in [None, Some(AntiHallucinationConfig::default())] {
            let (mut ai, _) = assistant("no", config);
            assert!(whole(&mut ai).unwrap().ends_with(ANSWER));
            assert!(ai.answer_check().is_none());
        }
    }

    #[test]
    fn the_model_is_asked_as_many_times_as_it_is_let() {
        for (verdict, most, calls, marked) in [
            ("Yes.", 5, 1, false),
            ("No", 5, 1, true),
            ("Yes", 0, 0, true),
        ] {
            let config = on(UngroundedClaimStrategy::VerifyThenMark).with_max_extra_llm_calls(most);
            let (mut ai, model) = assistant(verdict, Some(config));
            let text = whole(&mut ai).unwrap();
            assert_eq!(
                text.contains("[unverified]"),
                marked,
                "{verdict} {most}: {text}"
            );
            assert_eq!(model.asked.lock().unwrap().len(), calls);
            assert_eq!(ai.answer_check().unwrap().model_calls, calls);
        }
    }

    #[test]
    fn the_chain_of_verification_has_the_same_limit() {
        for most in [0, 1, 5] {
            let config = on(UngroundedClaimStrategy::Warn)
                .with_chain_of_verification(true)
                .with_max_extra_llm_calls(most);
            let (mut ai, model) = assistant("Contradicted", Some(config));
            whole(&mut ai).unwrap();
            let asked = model.asked.lock().unwrap().len();
            assert!(
                asked <= most && (asked > 0) == (most > 0),
                "{asked} of {most}"
            );
        }
    }

    #[test]
    fn a_gate_that_fails_stops_the_answer_and_one_that_warns_says_so() {
        for ask in [whole, streamed] {
            let (mut ai, _) = assistant("no", None);
            let metric = QualityMetric::GroundingRatio;
            let fails = vec![QualityGate::fail_below("supported", metric, 0.99)];
            ai.quality_gate_runner = Some(QualityGateRunner::new(fails));
            assert!(ask(&mut ai).unwrap_err().contains("supported"));
            let warns = vec![QualityGate::warn_below("supported", metric, 0.99)];
            ai.quality_gate_runner = Some(QualityGateRunner::new(warns));
            assert!(ask(&mut ai).unwrap().ends_with(ANSWER));
            assert_eq!(ai.answer_check().unwrap().warnings, ["supported"]);
        }
    }

    #[test]
    fn the_faithfulness_is_measured_if_it_is_asked() {
        for asked in [false, true] {
            let config = on(UngroundedClaimStrategy::Warn).with_faithfulness_scoring(asked);
            let (mut ai, _) = assistant("no", Some(config));
            whole(&mut ai).unwrap();
            let score = ai.answer_check().unwrap().faithfulness;
            assert_eq!(score.is_some(), asked);
            assert!(score.is_none_or(|s| s < 1.0));
        }
    }
}
