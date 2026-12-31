//! MIPROv2 — Multi-stage Instruction Proposal Optimizer.

use crate::error::AiError;

use super::optimizers::most_promising;
use super::types::{
    shown_and_scored, EvalMetric, EvaluationBudget, OptimizationResult, PromptExample, PromptModel,
    Signature, TrainingExample, Trials,
};

// ============================================================================
// 1.2 MIPROv2 — Multi-stage Instruction Proposal Optimizer
// ============================================================================

/// Search strategy for the discrete optimization stage.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum DiscreteSearchStrategy {
    /// Try all combinations exhaustively
    Exhaustive,
    /// Sample random combinations
    Random,
    /// After two trials, go on with the combination that looks best by what the
    /// others scored: number of examples shown, for each instruction
    Bayesian,
}

/// Configuration for MIPROv2 optimizer.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MIPROv2Config {
    /// Maximum number of bootstrapped demonstrations
    pub max_bootstrapped_demos: usize,
    /// Maximum number of labeled demonstrations
    pub max_labeled_demos: usize,
    /// Number of instruction candidates to generate
    pub num_instruction_candidates: usize,
    /// Number of search trials
    pub num_trials: usize,
    /// Strategy for the discrete search stage
    pub search_strategy: DiscreteSearchStrategy,
}

with_setters!(MIPROv2Config {
    with_max_bootstrapped_demos -> max_bootstrapped_demos: usize,
    with_max_labeled_demos -> max_labeled_demos: usize,
    with_num_instruction_candidates -> num_instruction_candidates: usize,
    with_num_trials -> num_trials: usize,
    with_search_strategy -> search_strategy: DiscreteSearchStrategy,
});

impl Default for MIPROv2Config {
    fn default() -> Self {
        Self {
            max_bootstrapped_demos: 8,
            max_labeled_demos: 4,
            num_instruction_candidates: 5,
            num_trials: 10,
            search_strategy: DiscreteSearchStrategy::Random,
        }
    }
}

/// Generates candidate instruction strings from a signature and demos.
pub struct InstructionProposer;

impl InstructionProposer {
    /// Propose `num_candidates` instruction variants based on the signature and demos.
    ///
    /// Generates candidates by varying the instruction phrasing based on the
    /// signature fields, their descriptions, and the content of demos.
    pub fn propose(
        signature: &Signature,
        demos: &[PromptExample],
        num_candidates: usize,
    ) -> Vec<String> {
        let mut candidates = Vec::with_capacity(num_candidates);

        // Base templates that reference the signature task
        let templates = [
            format!(
                "Given the input fields, produce the output fields. Task: {}",
                signature.description
            ),
            format!(
                "You are an expert at {}. Follow the examples carefully.",
                signature.description
            ),
            format!(
                "Complete the following task precisely: {}. Think step by step.",
                signature.description
            ),
            format!(
                "Carefully analyze the inputs and produce accurate outputs for: {}",
                signature.description
            ),
            format!(
                "Your goal is to {}. Be concise and accurate.",
                signature.description
            ),
            format!(
                "Focus on the key information in each input to {}.",
                signature.description
            ),
            format!(
                "Using the provided examples as guidance, {}.",
                signature.description
            ),
            format!(
                "Perform the task: {}. Consider edge cases.",
                signature.description
            ),
        ];

        for i in 0..num_candidates {
            let base = &templates[i % templates.len()];

            // Enrich with field context
            let mut enriched = base.clone();
            if !signature.inputs.is_empty() {
                let field_names: Vec<&str> =
                    signature.inputs.iter().map(|f| f.name.as_str()).collect();
                enriched.push_str(&format!(" Input fields: {}.", field_names.join(", ")));
            }
            if !signature.outputs.is_empty() {
                let field_names: Vec<&str> =
                    signature.outputs.iter().map(|f| f.name.as_str()).collect();
                enriched.push_str(&format!(
                    " Expected output fields: {}.",
                    field_names.join(", ")
                ));
            }

            // Add demo-derived context for some candidates
            if i % 3 == 0 && !demos.is_empty() {
                let demo = &demos[i % demos.len()];
                if let Some(first_input) = demo.inputs.values().next() {
                    let snippet: String = first_input.chars().take(30).collect();
                    enriched.push_str(&format!(" Example input snippet: \"{}...\"", snippet));
                }
            }

            candidates.push(enriched);
        }

        candidates
    }
}

/// MIPROv2 three-stage prompt optimizer.
///
/// Stage 1: Bootstrap — ask the model for the first half of the examples, and keep the ones
/// it gets right as demos.
/// Stage 2: Propose — generate N instruction candidates from demos.
/// Stage 3: Search — score (instruction, demos) combinations with the other half, by asking
/// the model, and select the best.
pub struct MIPROv2Optimizer {
    config: MIPROv2Config,
    model: Option<PromptModel>,
}

impl MIPROv2Optimizer {
    /// Create a new MIPROv2 optimizer with the given configuration.
    pub fn new(config: MIPROv2Config) -> Self {
        Self {
            config,
            model: None,
        }
    }

    /// The model that answers the prompts being tried. Without one there is
    /// nothing to score, and `optimize` is an error.
    pub fn with_model(mut self, model: PromptModel) -> Self {
        self.model = Some(model);
        self
    }

    /// Stage 1: the examples the model gets right without help, and the labeled
    /// ones.
    pub(super) fn bootstrap_demos(
        &self,
        trials: &Trials<'_>,
        signature: &Signature,
        examples: &[TrainingExample],
        metric: &dyn EvalMetric,
    ) -> Result<Vec<PromptExample>, AiError> {
        let mut demos = Vec::new();
        let compiled = signature.compile();

        for ex in examples.iter().take(self.config.max_bootstrapped_demos) {
            let scores = trials.ask(&compiled, ex, &[metric])?;
            if scores.is_some_and(|s| s[0] > 0.5) {
                demos.push(PromptExample {
                    inputs: ex.inputs.clone(),
                    outputs: ex.expected_outputs.clone(),
                });
            }
        }

        // Also include labeled demos directly
        for ex in examples.iter().take(self.config.max_labeled_demos) {
            let already_present = demos.iter().any(|d| d.inputs == ex.inputs);
            if !already_present {
                demos.push(PromptExample {
                    inputs: ex.inputs.clone(),
                    outputs: ex.expected_outputs.clone(),
                });
            }
        }

        Ok(demos)
    }

    /// The combinations in an order that is always the same and follows no
    /// pattern (Fisher-Yates).
    fn shuffled(mut candidates: Vec<usize>) -> Vec<usize> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in (1..candidates.len()).rev() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            candidates.swap(i, (state >> 33) as usize % (i + 1));
        }
        candidates
    }

    /// Run the full 3-stage MIPROv2 optimization pipeline.
    pub fn optimize(
        &self,
        signature: &Signature,
        examples: &[TrainingExample],
        metric: &dyn EvalMetric,
        budget: &mut EvaluationBudget,
    ) -> Result<OptimizationResult, AiError> {
        let (shown, scored) = shown_and_scored(examples);
        let mut trials = Trials::new(
            "MIPROv2",
            self.model.as_ref(),
            signature,
            scored,
            budget.max_examples,
        )?;

        // Stage 1: Bootstrap
        let demos = self.bootstrap_demos(&trials, signature, shown, metric)?;

        // Stage 2: Propose instruction candidates
        let instructions =
            InstructionProposer::propose(signature, &demos, self.config.num_instruction_candidates);

        if instructions.is_empty() {
            return Err(AiError::other(
                "MIPROv2 instruction proposer generated no candidates",
            ));
        }

        // Stage 3: Search over (instruction, number of demos) combinations. They
        // are numbered with a gap between instructions wider than the reach of
        // the surrogate, which only relates numbers of demos.
        const REACH: f64 = 1.5;
        let max_demos = demos.len().min(5);
        let width = max_demos + 1 + 8;
        let all: Vec<usize> = (0..instructions.len())
            .flat_map(|i| (0..=max_demos).map(move |d| i * width + d))
            .collect();
        let (mut untried, limit) = match self.config.search_strategy {
            DiscreteSearchStrategy::Exhaustive => (all, usize::MAX),
            _ => (Self::shuffled(all), self.config.num_trials),
        };
        let guided = matches!(
            self.config.search_strategy,
            DiscreteSearchStrategy::Bayesian
        );
        let mut observations: Vec<(f64, f64)> = Vec::new();
        while observations.len() < limit && !untried.is_empty() && budget.try_use() {
            let pick = if guided && observations.len() >= 2 {
                most_promising(&observations, &untried, REACH, |mean, std_dev| {
                    mean + 0.5 * std_dev
                })
            } else {
                0
            };
            let candidate = untried.remove(pick);
            let compiled = signature
                .clone()
                .with_instructions(instructions[candidate / width].clone())
                .compile_with_examples(&demos[..candidate % width]);
            let score = trials.run(compiled, metric)?;
            observations.push((candidate as f64, score));
        }
        trials.finish()
    }
}
