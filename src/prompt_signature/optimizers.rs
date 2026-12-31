//! Prompt optimizers: BootstrapFewShot, GridSearch, RandomSearch, Bayesian.

use crate::error::AiError;

use super::types::{
    shown_and_scored, EvalMetric, EvaluationBudget, OptimizationResult, PromptExample, PromptModel,
    Signature, TrainingExample, Trials,
};

// ============================================================================
// Bootstrap Few-Shot Optimizer
// ============================================================================

/// Optimizer that tries different subsets of few-shot examples to find the
/// combination that produces the highest metric score.
pub struct BootstrapFewShot {
    /// Maximum number of examples to include in the prompt
    pub max_examples: usize,
    /// The metric used to evaluate prompt quality
    pub metric: Box<dyn EvalMetric>,
    /// The model that answers the prompts being tried
    model: Option<PromptModel>,
}

impl BootstrapFewShot {
    /// Create a new optimizer with the given max examples and metric.
    pub fn new(max_examples: usize, metric: Box<dyn EvalMetric>) -> Self {
        Self {
            max_examples,
            metric,
            model: None,
        }
    }

    /// The model that answers the prompts being tried. Without one there is
    /// nothing to score, and `optimize` is an error.
    pub fn with_model(mut self, model: PromptModel) -> Self {
        self.model = Some(model);
        self
    }

    /// Optimize a signature by trying different subsets of training examples
    /// as few-shot demonstrations.
    ///
    /// The first half of the examples are the ones that can be shown; the other
    /// half score each prompt, by asking the model. With a single example there
    /// is nothing to show, and the prompt without examples is what is scored.
    pub fn optimize(
        &self,
        signature: &Signature,
        examples: &[TrainingExample],
        budget: &mut EvaluationBudget,
    ) -> Result<OptimizationResult, AiError> {
        if examples.is_empty() {
            return Err(AiError::other(
                "BootstrapFewShot requires at least one training example",
            ));
        }

        let (shown, scored) = shown_and_scored(examples);
        let mut trials = Trials::new(
            "BootstrapFewShot",
            self.model.as_ref(),
            signature,
            scored,
            budget.max_examples,
        )?;

        // One subset for each starting point. After the last they repeat.
        for offset in 0..shown.len().max(1) {
            if !budget.try_use() {
                break;
            }
            let demos: Vec<PromptExample> = (0..self.max_examples.min(shown.len()))
                .map(|i| &shown[(offset + i) % shown.len()])
                .map(|ex| PromptExample {
                    inputs: ex.inputs.clone(),
                    outputs: ex.expected_outputs.clone(),
                })
                .collect();
            trials.run(
                signature.compile_with_examples(&demos),
                self.metric.as_ref(),
            )?;
        }
        trials.finish()
    }
}

// ============================================================================
// Grid Search Optimizer
// ============================================================================

/// Optimizer that tries all provided instruction variants and picks the one
/// with the highest metric score.
pub struct GridSearchOptimizer {
    /// Instruction variants to try
    pub instruction_variants: Vec<String>,
    /// The metric used to evaluate prompt quality
    pub metric: Box<dyn EvalMetric>,
    /// The model that answers the prompts being tried
    model: Option<PromptModel>,
}

impl GridSearchOptimizer {
    /// Create a new grid search optimizer.
    pub fn new(instruction_variants: Vec<String>, metric: Box<dyn EvalMetric>) -> Self {
        Self {
            instruction_variants,
            metric,
            model: None,
        }
    }

    /// The model that answers the prompts being tried. Without one there is
    /// nothing to score, and `optimize` is an error.
    pub fn with_model(mut self, model: PromptModel) -> Self {
        self.model = Some(model);
        self
    }

    /// Optimize a signature by trying each instruction variant.
    pub fn optimize(
        &self,
        signature: &Signature,
        examples: &[TrainingExample],
        budget: &mut EvaluationBudget,
    ) -> Result<OptimizationResult, AiError> {
        if self.instruction_variants.is_empty() {
            return Err(AiError::other(
                "GridSearchOptimizer requires at least one instruction variant",
            ));
        }

        let mut trials = Trials::new(
            "GridSearchOptimizer",
            self.model.as_ref(),
            signature,
            examples,
            budget.max_examples,
        )?;
        for variant in &self.instruction_variants {
            if !budget.try_use() {
                break;
            }
            let compiled = signature
                .clone()
                .with_instructions(variant.clone())
                .compile();
            trials.run(compiled, self.metric.as_ref())?;
        }
        trials.finish()
    }
}

// ============================================================================
// Random Search Optimizer
// ============================================================================

/// Optimizer that generates random instruction mutations and evaluates them.
pub struct RandomSearchOptimizer {
    /// Number of random trials to run
    pub num_trials: usize,
    /// The metric used to evaluate prompt quality
    pub metric: Box<dyn EvalMetric>,
    /// The model that answers the prompts being tried
    model: Option<PromptModel>,
}

impl RandomSearchOptimizer {
    /// Create a new random search optimizer.
    pub fn new(num_trials: usize, metric: Box<dyn EvalMetric>) -> Self {
        Self {
            num_trials,
            metric,
            model: None,
        }
    }

    /// The model that answers the prompts being tried. Without one there is
    /// nothing to score, and `optimize` is an error.
    pub fn with_model(mut self, model: PromptModel) -> Self {
        self.model = Some(model);
        self
    }

    /// Generate a mutated instruction string based on a seed value.
    pub(crate) fn mutate_instruction(base: &str, seed: usize) -> String {
        // Deterministic mutations based on seed for reproducibility
        let mutations = [
            "Be concise and precise.",
            "Think step by step before answering.",
            "Provide a detailed and thorough response.",
            "Focus on accuracy above all else.",
            "Use clear and simple language.",
            "Consider multiple perspectives.",
            "Cite specific evidence when possible.",
            "Start with the most important information.",
        ];
        let mutation = mutations[seed % mutations.len()];
        if base.is_empty() {
            mutation.to_string()
        } else {
            format!("{} {}", base, mutation)
        }
    }

    /// Optimize a signature by trying random instruction mutations.
    pub fn optimize(
        &self,
        signature: &Signature,
        examples: &[TrainingExample],
        budget: &mut EvaluationBudget,
    ) -> Result<OptimizationResult, AiError> {
        let mut trials = Trials::new(
            "RandomSearchOptimizer",
            self.model.as_ref(),
            signature,
            examples,
            budget.max_examples,
        )?;
        let base_instructions = signature.instructions.as_deref().unwrap_or("");
        for trial in 0..self.num_trials {
            if !budget.try_use() {
                break;
            }
            let mutated = Self::mutate_instruction(base_instructions, trial);
            let compiled = signature.clone().with_instructions(mutated).compile();
            trials.run(compiled, self.metric.as_ref())?;
        }
        trials.finish()
    }
}

// ============================================================================
// Bayesian Optimizer (Gaussian Process Surrogate with UCB)
// ============================================================================

/// Optimizer that uses a simple Gaussian Process surrogate model with
/// Upper Confidence Bound (UCB) acquisition to guide the search.
pub struct BayesianOptimizer {
    /// Number of optimization trials
    pub num_trials: usize,
    /// Exploration weight for UCB (higher = more exploration)
    pub exploration_weight: f64,
    /// The metric used to evaluate prompt quality
    pub metric: Box<dyn EvalMetric>,
    /// The model that answers the prompts being tried
    model: Option<PromptModel>,
}

impl BayesianOptimizer {
    /// Create a new Bayesian optimizer.
    pub fn new(num_trials: usize, exploration_weight: f64, metric: Box<dyn EvalMetric>) -> Self {
        Self {
            num_trials,
            exploration_weight,
            metric,
            model: None,
        }
    }

    /// The model that answers the prompts being tried. Without one there is
    /// nothing to score, and `optimize` is an error.
    pub fn with_model(mut self, model: PromptModel) -> Self {
        self.model = Some(model);
        self
    }

    /// Simple RBF (squared exponential) kernel between two parameter vectors.
    pub(crate) fn rbf_kernel(x1: f64, x2: f64, length_scale: f64) -> f64 {
        let diff = x1 - x2;
        (-0.5 * (diff * diff) / (length_scale * length_scale)).exp()
    }

    /// Compute UCB acquisition value: mean + exploration_weight * std_dev.
    pub(crate) fn ucb(&self, mean: f64, std_dev: f64) -> f64 {
        mean + self.exploration_weight * std_dev
    }

    /// Predict mean and std_dev at a point given observed data using GP.
    pub(crate) fn gp_predict(
        observations: &[(f64, f64)],
        x_new: f64,
        length_scale: f64,
        noise: f64,
    ) -> (f64, f64) {
        if observations.is_empty() {
            return (0.0, 1.0);
        }

        let n = observations.len();

        // K(X, X) + noise * I
        let mut k_matrix: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                k_matrix[i][j] =
                    Self::rbf_kernel(observations[i].0, observations[j].0, length_scale);
                if i == j {
                    k_matrix[i][j] += noise;
                }
            }
        }

        // k(X, x_new)
        let mut k_star: Vec<f64> = Vec::with_capacity(n);
        for obs in observations {
            k_star.push(Self::rbf_kernel(obs.0, x_new, length_scale));
        }

        // Solve K * alpha = y via simple Cholesky-free approach for small n
        // Using direct inversion for small matrices (n < 100 in practice)
        let y: Vec<f64> = observations.iter().map(|o| o.1).collect();

        // Simple solver: alpha = K^{-1} * y (via Gauss elimination)
        let alpha = Self::solve_linear_system(&k_matrix, &y);

        // mean = k_star^T * alpha
        let mut mean = 0.0;
        for i in 0..n {
            mean += k_star[i] * alpha[i];
        }

        // variance = k(x_new, x_new) - k_star^T * K^{-1} * k_star
        let k_self = Self::rbf_kernel(x_new, x_new, length_scale) + noise;
        let beta = Self::solve_linear_system(&k_matrix, &k_star);
        let mut var = k_self;
        for i in 0..n {
            var -= k_star[i] * beta[i];
        }
        // Clamp variance to avoid negative values from numerical errors
        let std_dev = if var > 0.0 { var.sqrt() } else { 1e-6 };

        (mean, std_dev)
    }

    /// Solve a linear system Ax = b using Gaussian elimination with partial pivoting.
    pub(crate) fn solve_linear_system(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
        let n = b.len();
        if n == 0 {
            return Vec::new();
        }

        // Augmented matrix
        let mut aug: Vec<Vec<f64>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = a[i].clone();
            row.push(b[i]);
            aug.push(row);
        }

        // Forward elimination with partial pivoting
        for col in 0..n {
            // Find pivot
            let mut max_val = aug[col][col].abs();
            let mut max_row = col;
            for row in (col + 1)..n {
                let val = aug[row][col].abs();
                if val > max_val {
                    max_val = val;
                    max_row = row;
                }
            }

            if max_val < 1e-12 {
                // Singular or near-singular; return zeros
                return vec![0.0; n];
            }

            if max_row != col {
                aug.swap(col, max_row);
            }

            let pivot = aug[col][col];
            for row in (col + 1)..n {
                let factor = aug[row][col] / pivot;
                for j in col..=n {
                    let val = aug[col][j];
                    aug[row][j] -= factor * val;
                }
            }
        }

        // Back substitution
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = aug[i][n];
            for j in (i + 1)..n {
                sum -= aug[i][j] * x[j];
            }
            let diag = aug[i][i];
            if diag.abs() < 1e-12 {
                x[i] = 0.0;
            } else {
                x[i] = sum / diag;
            }
        }

        x
    }

    /// Optimize a signature using Bayesian optimization over a fixed set of ten
    /// instructions. Each one is tried once at most.
    pub fn optimize(
        &self,
        signature: &Signature,
        examples: &[TrainingExample],
        budget: &mut EvaluationBudget,
    ) -> Result<OptimizationResult, AiError> {
        let mut trials = Trials::new(
            "BayesianOptimizer",
            self.model.as_ref(),
            signature,
            examples,
            budget.max_examples,
        )?;

        // Observations: (instruction, score)
        let mut observations: Vec<(f64, f64)> = Vec::new();

        let instruction_pool = [
            "",
            "Be concise.",
            "Think step by step.",
            "Be precise and accurate.",
            "Explain your reasoning clearly.",
            "Focus on the key facts.",
            "Provide a comprehensive answer.",
            "Answer directly without preamble.",
            "Consider edge cases in your answer.",
            "Use examples to illustrate your points.",
        ];

        let mut untried: Vec<usize> = (0..instruction_pool.len()).collect();
        while observations.len() < self.num_trials && !untried.is_empty() && budget.try_use() {
            let pick = self.most_promising(&observations, &untried, 1.0);
            let selected = untried.remove(pick);
            let instruction = instruction_pool[selected];
            let variant = if instruction.is_empty() {
                signature.clone()
            } else {
                signature.clone().with_instructions(instruction)
            };
            let score = trials.run(variant.compile(), self.metric.as_ref())?;
            observations.push((selected as f64, score));
        }
        trials.finish()
    }

    /// Which of `candidates` to try next: the one with the highest upper
    /// confidence bound given what has been observed. An index into the slice.
    fn most_promising(
        &self,
        observations: &[(f64, f64)],
        candidates: &[usize],
        length_scale: f64,
    ) -> usize {
        most_promising(observations, candidates, length_scale, |mean, std_dev| {
            self.ucb(mean, std_dev)
        })
    }
}

/// The candidate with the highest `bound(mean, std_dev)` by a Gaussian process
/// over the observations, taken around their mean. The first one while there is
/// nothing observed, and on a tie.
pub(super) fn most_promising(
    observations: &[(f64, f64)],
    candidates: &[usize],
    length_scale: f64,
    bound: impl Fn(f64, f64) -> f64,
) -> usize {
    if observations.is_empty() {
        return 0;
    }
    let centre = observations.iter().map(|o| o.1).sum::<f64>() / observations.len() as f64;
    let centred: Vec<(f64, f64)> = observations.iter().map(|o| (o.0, o.1 - centre)).collect();
    let mut best = (0, f64::NEG_INFINITY);
    for (i, &candidate) in candidates.iter().enumerate() {
        let (mean, std_dev) =
            BayesianOptimizer::gp_predict(&centred, candidate as f64, length_scale, 0.01);
        let value = bound(centre + mean, std_dev);
        if value > best.1 {
            best = (i, value);
        }
    }
    best.0
}
