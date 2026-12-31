//! How a procedure learns from what happens when it is followed (V541).
//!
//! Until V541 two rules answered this, and neither well:
//!
//! - [`ProceduralStore::update_outcome`] set the confidence to the success
//!   rate. One failure with no success left it at 0; under the floor it was no
//!   longer offered, and what is not offered gets no outcomes, so it **never
//!   came back**. The confidence a procedure started with (0.8 for the
//!   built-in ones) was thrown away at the first outcome.
//! - `ProcedureEvolver` (+0.1 per success, −0.15 per failure, deleted under
//!   0.2) received every outcome and **was never run**: its log grew for the
//!   life of the conversation and nothing read it.
//!
//! Now there is one rule, in the store, and it keeps the evolver's good parts
//! (partial outcomes, statistics, asking a model why a procedure fails):
//!
//! 1. **One count per procedure and model.** What fails with one model may
//!    work with another, so changing the model does not inherit a verdict. A
//!    model with no outcomes yet starts from what the others learnt, weighed
//!    as [`POOL_WEIGHT`] observations: it informs without deciding.
//! 2. **The count is a distribution, not a number.** It starts from the
//!    procedure's initial confidence as if it had been used [`PRIOR_WEIGHT`]
//!    times, so that confidence is not thrown away.
//! 3. **It is offered while there is doubt.** While the optimistic side of the
//!    distribution (mean + [`DOUBT_Z`] standard deviations) reaches
//!    [`OFFER_FLOOR`], it is offered; one failure leaves a lot of doubt.
//!    When it no longer does, it is **archived for that model**: nothing is
//!    deleted, and the reason and date are kept.
//! 4. **Everything is recorded**: every outcome, including those ignored while
//!    learning is frozen, and every archive and restore. The last
//!    [`HISTORY_PER_PROCEDURE`] per procedure stay in memory; the whole history
//!    goes to an append-only file when the store has one
//!    ([`ProceduralStore::set_history_file`]).
//! 5. **What is archived is looked at again** (V543). After
//!    [`REVISIT_AFTER_DAYS`] an archived procedure goes back **on trial** for
//!    that model: it is offered whatever its count says, and the next
//!    outcomes decide. A person can put it on trial at any time
//!    ([`ProceduralStore::restore`]) or archive it by hand
//!    ([`ProceduralStore::archive`]). New steps can be **proposed**, by a
//!    person or by a model reading the failures; a proposal never applies
//!    itself, and accepting it makes a new version that keeps the old one
//!    with the outcomes it earned.
//!
//! Deterministic on purpose: the same state gives the same prompt.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use super::procedural::{ProceduralStore, Procedure};
use crate::error::{AdvancedMemoryError, AiError};

/// The model an outcome is recorded against when nobody said which one
/// answered: outcomes from before V541, and those reported to the memory
/// service, which does not know.
pub const UNKNOWN_MODEL: &str = "unknown";

/// What a history entry carries as its model when the event is about the
/// procedure and not about one model: a proposal accepted or rejected.
pub const ALL_MODELS: &str = "*";

/// How many uses the initial confidence counts as.
pub const PRIOR_WEIGHT: f64 = 2.0;

/// The most that the other models' outcomes weigh for a model, in
/// observations.
pub const POOL_WEIGHT: f64 = 3.0;

/// Standard deviations above the mean that still count as doubt: the
/// one-sided 95 % point of a normal.
pub const DOUBT_Z: f64 = 1.645;

/// A procedure is offered while the optimistic side of its distribution
/// reaches this. Chosen so that a built-in procedure (initial confidence 0.8)
/// is archived after ten failures in a row, and a new one (0.5) after seven,
/// while one failure, or three in ten, keeps it offered.
pub const OFFER_FLOOR: f64 = 0.3;

/// Days after which an archived procedure goes back on trial for that model
/// (V543), unless the store was told otherwise
/// ([`ProceduralStore::set_revisit_after_days`]).
pub const REVISIT_AFTER_DAYS: i64 = 30;

/// Entries of history kept in memory per procedure. The file keeps them all.
pub const HISTORY_PER_PROCEDURE: usize = 50;

/// What followed a procedure's use.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub enum FeedbackOutcome {
    /// It worked.
    Success,
    /// It did not.
    Failure,
    /// It partly worked, with a score from 0.0 (not at all) to 1.0 (fully).
    Partial { score: f64 },
}

impl FeedbackOutcome {
    /// The outcome as a score from 0.0 to 1.0.
    pub fn score(&self) -> f64 {
        match self {
            Self::Success => 1.0,
            Self::Failure => 0.0,
            Self::Partial { score } => *score,
        }
    }
}

impl From<bool> for FeedbackOutcome {
    fn from(success: bool) -> Self {
        if success {
            Self::Success
        } else {
            Self::Failure
        }
    }
}

/// Who said how a procedure went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum OutcomeSource {
    /// The caller said so: a person rating the answer, or code that knows.
    Explicit,
    /// A model read the answer and scored it (V542). Weighs
    /// [`JUDGE_WEIGHT`] of an observation, and only after the judge passed
    /// [`audit_judge`] should it be trusted at all.
    Judge,
    /// Something checked the result of an agent's task: a command, the tests,
    /// a file, a schema. Weighs a whole observation.
    Verifier,
    /// An agent's task ended in an error or out of iterations, with nothing
    /// that checked it. Only ever a failure, at [`HARD_FAILURE_WEIGHT`].
    HardFailure,
}

/// How many observations a task that ended in an error counts as, against 1.0
/// for one that was checked: a run can fail for reasons that have nothing to do
/// with the procedure it was offered.
pub const HARD_FAILURE_WEIGHT: f64 = 0.3;

/// How many observations a judge's score counts as, against 1.0 for a
/// person (V542). A model reading an answer is a weaker witness than the
/// person who asked.
pub const JUDGE_WEIGHT: f64 = 0.7;

/// A judge score at or above this approves the answer (V542).
pub const JUDGE_APPROVES: f64 = 0.5;

/// One report of how following a procedure went.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ProcedureFeedback {
    pub procedure_id: String,
    pub outcome: FeedbackOutcome,
    /// The model that answered, as `provider/model`. [`UNKNOWN_MODEL`] when
    /// nobody knows.
    pub model: String,
    pub source: OutcomeSource,
    /// How many observations this report counts as. 1.0 for a person's
    /// rating; less for a weaker signal.
    pub weight: f64,
    /// An excerpt of what happened, for whoever reviews the history.
    pub context: String,
    /// The agent's run it is about (`ProceduralStore::record_run`).
    pub run: Option<String>,
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

impl ProcedureFeedback {
    /// A report of `outcome` for `procedure_id`, explicit, weighing one
    /// observation, from an unknown model, now.
    pub fn new(procedure_id: impl Into<String>, outcome: FeedbackOutcome) -> Self {
        Self {
            procedure_id: procedure_id.into(),
            outcome,
            model: UNKNOWN_MODEL.to_string(),
            source: OutcomeSource::Explicit,
            weight: 1.0,
            context: String::new(),
            run: None,
            timestamp: chrono::Utc::now(),
        }
    }
}

with_setters!(ProcedureFeedback {
    with_procedure_id -> procedure_id: String,
    with_outcome -> outcome: FeedbackOutcome,
    with_timestamp -> timestamp: chrono::DateTime<chrono::Utc>,
    with_model -> model: String,
    with_source -> source: OutcomeSource,
    with_weight -> weight: f64,
    with_context -> context: String,
    with_run -> run: Option<String>,
});

/// Outcomes of one procedure with one model, as weighted counts. A partial
/// outcome of 0.7 adds 0.7 to `successes` and 0.3 to `failures`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelTally {
    pub successes: f64,
    pub failures: f64,
}

impl ModelTally {
    /// Observations counted, in total.
    pub fn total(&self) -> f64 {
        self.successes + self.failures
    }

    fn plus(self, other: ModelTally) -> ModelTally {
        ModelTally {
            successes: self.successes + other.successes,
            failures: self.failures + other.failures,
        }
    }

    /// The same proportions, weighing at most `max` observations.
    fn capped(self, max: f64) -> ModelTally {
        let total = self.total();
        if total <= max || total <= 0.0 {
            return self;
        }
        let k = max / total;
        ModelTally {
            successes: self.successes * k,
            failures: self.failures * k,
        }
    }
}

/// Why and when a procedure stopped being offered for one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveNote {
    pub at: chrono::DateTime<chrono::Utc>,
    pub reason: String,
}

/// Since when and why a procedure is on trial for one model (V543).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialNote {
    pub since: chrono::DateTime<chrono::Utc>,
    pub reason: String,
}

/// The steps a procedure had before a proposal replaced them, with the
/// outcomes those steps earned (V543). Kept so a version can be read, and
/// judged, after it is gone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcedureVersion {
    pub version: u32,
    pub steps: Vec<String>,
    pub replaced_at: chrono::DateTime<chrono::Utc>,
    /// The proposal that replaced it.
    pub replaced_by: String,
    #[serde(default)]
    pub success_count: usize,
    #[serde(default)]
    pub failure_count: usize,
    #[serde(default)]
    pub outcomes_by_model: BTreeMap<String, ModelTally>,
}

/// What became of a proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProposalStatus {
    Pending,
    Accepted,
    Rejected,
}

/// New steps proposed for a procedure (V543). It lives in the procedure it
/// is about and changes nothing until somebody accepts it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcedureProposal {
    /// `<procedure id>.p<n>`.
    pub id: String,
    /// The version of the procedure it was written against. A proposal for
    /// steps that have since been replaced cannot be accepted.
    pub base_version: u32,
    /// Who proposed it: a person's name, or `provider/model`.
    pub by: String,
    pub steps: Vec<String>,
    pub rationale: String,
    pub proposed_at: chrono::DateTime<chrono::Utc>,
    pub status: ProposalStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decided_at: Option<chrono::DateTime<chrono::Utc>>,
}

/// Where a procedure stands for one model, or for all of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Standing {
    /// Expected success rate.
    pub mean: f64,
    /// The optimistic side: mean + [`DOUBT_Z`] standard deviations, and never
    /// more than 1. It is a success rate: with few outcomes the normal
    /// approximation runs past the top, and until V566 the auditor printed
    /// "at most 107 %".
    pub upper: f64,
    /// Observations of this model's own (or of all, for the aggregate).
    pub observations: f64,
}

impl Standing {
    /// The observations as a reader counts them: "14 outcomes", "1 outcome",
    /// and "2.5 outcomes" only when a weighted report left a fraction (V566).
    /// They are stored as a float because a report can weigh less than one;
    /// printed as one, every count read "14.0".
    pub fn observations_text(&self) -> String {
        let n = self.observations;
        if (n - n.round()).abs() < 1e-9 {
            let whole = n.round() as i64;
            format!("{whole} outcome{}", if whole == 1 { "" } else { "s" })
        } else {
            format!("{n:.1} outcomes")
        }
    }
}

/// The rule itself. `prior` is the initial confidence, `own` the model's
/// outcomes and `pooled` the others', already capped.
pub(crate) fn standing(prior: f64, own: ModelTally, pooled: ModelTally) -> Standing {
    let prior = if prior.is_finite() {
        prior.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let alpha = prior * PRIOR_WEIGHT + own.successes + pooled.successes;
    let beta = (1.0 - prior) * PRIOR_WEIGHT + own.failures + pooled.failures;
    let n = alpha + beta;
    let mean = alpha / n;
    let variance = alpha * beta / (n * n * (n + 1.0));
    Standing {
        mean,
        upper: (mean + DOUBT_Z * variance.sqrt()).min(1.0),
        observations: own.total(),
    }
}

impl Procedure {
    /// The initial confidence, as the rule reads it.
    pub fn prior(&self) -> f64 {
        self.initial_confidence.unwrap_or(self.confidence)
    }

    /// Where this procedure stands for `model`, or for all models together
    /// when `model` is `None`.
    pub fn standing(&self, model: Option<&str>) -> Standing {
        let prior = self.prior();
        match model {
            None => {
                let all = self
                    .outcomes_by_model
                    .values()
                    .fold(ModelTally::default(), |acc, t| acc.plus(*t));
                standing(prior, all, ModelTally::default())
            }
            Some(m) => {
                let own = self.outcomes_by_model.get(m).copied().unwrap_or_default();
                let others = self
                    .outcomes_by_model
                    .iter()
                    .filter(|(k, _)| k.as_str() != m)
                    .fold(ModelTally::default(), |acc, (_, t)| acc.plus(*t));
                standing(prior, own, others.capped(POOL_WEIGHT))
            }
        }
    }

    /// Whether this procedure is archived for `model`. Never for `None`:
    /// archiving is per model.
    pub fn is_archived_for(&self, model: Option<&str>) -> bool {
        model.is_some_and(|m| self.archived_for.contains_key(m))
    }

    /// Share of this procedure's condition words found in `context`, from 0.0
    /// to 1.0: how well it fit when it was chosen (V542). An outcome is
    /// credited to each procedure in the prompt by this share, not whole.
    pub fn condition_match(&self, context: &str) -> f64 {
        let lower = context.to_lowercase();
        let words: std::collections::HashSet<&str> = super::procedural::words(&lower).collect();
        super::procedural::match_ratio(&self.condition, &words)
    }

    /// Whether this procedure is on trial for `model` (V543). Never for
    /// `None`: like archiving, a trial is per model.
    pub fn is_on_trial_for(&self, model: Option<&str>) -> bool {
        model.is_some_and(|m| self.on_trial_for.contains_key(m))
    }

    /// Whether the rule offers this procedure for `model`: not archived for
    /// it, and either on trial or with doubt left that it reaches
    /// [`OFFER_FLOOR`].
    pub fn is_offered_for(&self, model: Option<&str>) -> bool {
        !self.is_archived_for(model)
            && (self.is_on_trial_for(model) || self.standing(model).upper >= OFFER_FLOOR)
    }

    /// Bring a procedure saved before V541 to the rule's shape. Idempotent.
    ///
    /// A saved procedure with outcomes kept only `success_count` and
    /// `failure_count`, and its confidence was the success rate, so its
    /// initial confidence is lost: a built-in one gets its built-in value
    /// back, any other 0.5. Its counts become the account of
    /// [`UNKNOWN_MODEL`]. One failure no longer leaves it at 0, so it is
    /// offered again --- which is the point.
    pub(crate) fn normalize(&mut self) {
        if self.initial_confidence.is_none() {
            let counted = self.success_count + self.failure_count;
            let prior = if counted == 0 {
                self.confidence
            } else {
                super::procedural::default_procedures()
                    .into_iter()
                    .find(|d| d.id == self.id)
                    .map(|d| d.confidence)
                    .unwrap_or(0.5)
            };
            self.initial_confidence = Some(if prior.is_finite() {
                prior.clamp(0.0, 1.0)
            } else {
                0.5
            });
            if counted > 0 && self.outcomes_by_model.is_empty() {
                self.outcomes_by_model.insert(
                    UNKNOWN_MODEL.to_string(),
                    ModelTally {
                        successes: self.success_count as f64,
                        failures: self.failure_count as f64,
                    },
                );
            }
        }
        self.confidence = self.standing(None).mean;
    }
}

/// What a recorded outcome did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecordEffect {
    /// Counted.
    Applied,
    /// Counted, and with it the procedure is no longer offered for that
    /// model: archived.
    Archived,
    /// Learning is frozen: recorded in the history as ignored, nothing else.
    IgnoredFrozen,
}

/// One line of a procedure's history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub at: chrono::DateTime<chrono::Utc>,
    pub procedure_id: String,
    pub model: String,
    /// The agent's run it is about, when it is about one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    pub event: HistoryEvent,
}

/// What happened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum HistoryEvent {
    /// An outcome, counted.
    Outcome {
        score: f64,
        weight: f64,
        source: OutcomeSource,
        context: String,
    },
    /// An outcome that arrived while learning was frozen, and changed nothing.
    Ignored {
        reason: String,
        score: f64,
        weight: f64,
        source: OutcomeSource,
        context: String,
    },
    /// An agent had it in its prompt for `task`, which it fits by `fit`, from
    /// 0.0 to 1.0. Its outcome, if there is one, is another entry of the same
    /// run.
    Used { task: String, fit: f64 },
    /// Nothing proved how that run went, so it counts for nothing.
    Unproven { reason: String },
    /// No longer offered for this model.
    Archived {
        reason: String,
        mean: f64,
        upper: f64,
    },
    /// Offered again for this model.
    Restored { reason: String },
    /// Back on trial for this model: offered whatever its count says until
    /// the next outcomes decide (V543).
    Trial { reason: String },
    /// The trial ended with the procedure offered by the rule again.
    TrialPassed { mean: f64, upper: f64 },
    /// New steps were proposed. `model` is who proposed them.
    Proposed {
        proposal_id: String,
        rationale: String,
    },
    /// A proposal became the procedure's steps, as `version`. `model` is
    /// `*`: it holds for every model.
    ProposalAccepted { proposal_id: String, version: u32 },
    /// A proposal was turned down. `model` is `*`.
    ProposalRejected { proposal_id: String, reason: String },
}

/// How learning has gone in this store since it was created or loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcedureStatistics {
    /// Outcomes counted.
    pub outcomes_applied: usize,
    /// Outcomes that arrived while learning was frozen.
    pub outcomes_ignored: usize,
    /// Mean score of the outcomes counted; 0.0 when there are none.
    pub mean_score: f64,
    /// Mean confidence over all procedures; 0.0 for an empty store.
    pub avg_confidence: f64,
    /// Procedures with at least one outcome, saved or not.
    pub procedures_with_outcomes: usize,
    /// (procedure, model) pairs archived.
    pub archived_pairs: usize,
    /// (procedure, model) pairs on trial (V543).
    pub on_trial_pairs: usize,
    /// Proposals nobody has decided on yet (V543).
    pub pending_proposals: usize,
}

/// A model's reading of why a procedure fails.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailureAnalysis {
    /// The cause it identified.
    pub cause: String,
    /// What it suggests changing.
    pub suggestion: String,
}

impl FailureAnalysis {
    /// Read a model's answer, `{"cause": "...", "suggestion": "..."}`
    /// anywhere in it: bare, in a code block, or between sentences, which is
    /// where small models put it. `None` when there is no such object.
    pub fn parse(response: &str) -> Option<Self> {
        let json = crate::llm_enhance::extract_json(response).or_else(|| {
            let start = response.find('{')?;
            let end = response.rfind('}')?;
            (start < end).then(|| &response[start..=end])
        })?;
        let val = serde_json::from_str::<serde_json::Value>(json).ok()?;
        let text = |k: &str, default: &str| {
            val.get(k)
                .and_then(|s| s.as_str())
                .unwrap_or(default)
                .to_string()
        };
        Some(Self {
            cause: text("cause", "unknown"),
            suggestion: text("suggestion", "no suggestion"),
        })
    }
}

/// The store's learning state: the history in memory, the file, the switch.
#[derive(Debug, Clone)]
pub(crate) struct Learning {
    /// Days before an archived procedure goes back on trial; `None`, never.
    pub(crate) revisit_after_days: Option<i64>,
    pub(crate) frozen: bool,
    pub(crate) history: BTreeMap<String, VecDeque<HistoryEntry>>,
    pub(crate) history_file: Option<std::path::PathBuf>,
    pub(crate) applied: usize,
    pub(crate) ignored: usize,
    pub(crate) score_sum: f64,
}

impl Default for Learning {
    fn default() -> Self {
        Self {
            revisit_after_days: Some(REVISIT_AFTER_DAYS),
            frozen: false,
            history: BTreeMap::new(),
            history_file: None,
            applied: 0,
            ignored: 0,
            score_sum: 0.0,
        }
    }
}

impl ProceduralStore {
    /// Record how following a procedure went. The one way outcomes reach the
    /// store; [`update_outcome`](Self::update_outcome) is this with a plain
    /// success or failure from an unknown model.
    ///
    /// Errors for an id the store does not have, and for a score outside
    /// 0..=1 or a weight that is not a positive number: a bad report is not
    /// quietly turned into a good one.
    pub fn record(&mut self, feedback: ProcedureFeedback) -> Result<RecordEffect, AiError> {
        let score = feedback.outcome.score();
        if !(0.0..=1.0).contains(&score) {
            return Err(invalid("the score must be a number from 0 to 1"));
        }
        if !(feedback.weight.is_finite() && feedback.weight > 0.0) {
            return Err(invalid("the weight must be a positive number"));
        }
        let idx = self
            .procedures
            .iter()
            .position(|p| p.id == feedback.procedure_id)
            .ok_or_else(|| {
                AiError::AdvancedMemory(AdvancedMemoryError::EntityNotFound {
                    name: feedback.procedure_id.clone(),
                })
            })?;
        let model = if feedback.model.trim().is_empty() {
            UNKNOWN_MODEL.to_string()
        } else {
            feedback.model.clone()
        };

        if self.learning.frozen {
            self.learning.ignored += 1;
            self.log(HistoryEntry {
                at: feedback.timestamp,
                procedure_id: feedback.procedure_id,
                model,
                run: feedback.run.clone(),
                event: HistoryEvent::Ignored {
                    reason: "learning is frozen".to_string(),
                    score,
                    weight: feedback.weight,
                    source: feedback.source,
                    context: feedback.context,
                },
            });
            return Ok(RecordEffect::IgnoredFrozen);
        }

        let p = &mut self.procedures[idx];
        let tally = p.outcomes_by_model.entry(model.clone()).or_default();
        tally.successes += score * feedback.weight;
        tally.failures += (1.0 - score) * feedback.weight;
        if score >= 0.5 {
            p.success_count += 1;
        } else {
            p.failure_count += 1;
        }
        p.confidence = p.standing(None).mean;
        let now_standing = p.standing(Some(&model));
        // On trial the count alone does not archive: that is what a trial
        // is. A failure does, if the count still says it fails; a success
        // keeps the trial open until the count clears the floor (V543).
        let on_trial = p.on_trial_for.contains_key(&model);
        let under_floor = now_standing.upper < OFFER_FLOOR;
        let archive = if on_trial {
            score < 0.5 && under_floor
        } else {
            !p.archived_for.contains_key(&model) && under_floor
        };
        let trial_passed = on_trial && !under_floor;
        if archive || trial_passed {
            p.on_trial_for.remove(&model);
        }
        let reason = format!(
            "{}{:.1} outcomes with this model; the most it can plausibly succeed is {:.0} %, under {:.0} %",
            if on_trial { "failed its trial: " } else { "" },
            now_standing.observations,
            now_standing.upper * 100.0,
            OFFER_FLOOR * 100.0
        );
        if archive {
            p.archived_for.insert(
                model.clone(),
                ArchiveNote {
                    at: feedback.timestamp,
                    reason: reason.clone(),
                },
            );
        }

        self.learning.applied += 1;
        self.learning.score_sum += score;
        self.log(HistoryEntry {
            at: feedback.timestamp,
            procedure_id: feedback.procedure_id.clone(),
            model: model.clone(),
            run: feedback.run.clone(),
            event: HistoryEvent::Outcome {
                score,
                weight: feedback.weight,
                source: feedback.source,
                context: feedback.context,
            },
        });
        if trial_passed {
            self.log(HistoryEntry {
                at: feedback.timestamp,
                procedure_id: feedback.procedure_id.clone(),
                model: model.clone(),
                run: feedback.run.clone(),
                event: HistoryEvent::TrialPassed {
                    mean: now_standing.mean,
                    upper: now_standing.upper,
                },
            });
        }
        if archive {
            self.log(HistoryEntry {
                at: feedback.timestamp,
                procedure_id: feedback.procedure_id,
                model,
                run: feedback.run.clone(),
                event: HistoryEvent::Archived {
                    reason,
                    mean: now_standing.mean,
                    upper: now_standing.upper,
                },
            });
            return Ok(RecordEffect::Archived);
        }
        Ok(RecordEffect::Applied)
    }

    /// Offer procedure `id` to `model` again, **on trial**: its outcomes are
    /// kept, so it is offered whatever they say and the next ones decide. A
    /// failure archives it again while the count still says it fails; a
    /// success keeps the trial open until the count clears the floor.
    /// `false` when it was not archived for that model.
    ///
    /// Until V543 this only removed the archive note. The outcomes that had
    /// archived it still kept it under the floor, so it was "restored" and
    /// still never offered.
    pub fn restore(&mut self, id: &str, model: &str, reason: &str) -> Result<bool, AiError> {
        let now = chrono::Utc::now();
        let p = self.procedure_mut(id)?;
        if p.archived_for.remove(model).is_none() {
            return Ok(false);
        }
        p.on_trial_for.insert(
            model.to_string(),
            TrialNote {
                since: now,
                reason: reason.to_string(),
            },
        );
        self.log(HistoryEntry {
            at: now,
            procedure_id: id.to_string(),
            model: model.to_string(),
            run: None,
            event: HistoryEvent::Restored {
                reason: reason.to_string(),
            },
        });
        Ok(true)
    }

    /// Stop offering procedure `id` to `model`, by hand (V543). Nothing is
    /// deleted. `false` when it was already archived for that model.
    pub fn archive(&mut self, id: &str, model: &str, reason: &str) -> Result<bool, AiError> {
        if model.trim().is_empty() {
            return Err(invalid("archiving is per model: name one"));
        }
        let now = chrono::Utc::now();
        let p = self.procedure_mut(id)?;
        if p.archived_for.contains_key(model) {
            return Ok(false);
        }
        p.on_trial_for.remove(model);
        p.archived_for.insert(
            model.to_string(),
            ArchiveNote {
                at: now,
                reason: reason.to_string(),
            },
        );
        let st = p.standing(Some(model));
        self.log(HistoryEntry {
            at: now,
            procedure_id: id.to_string(),
            model: model.to_string(),
            run: None,
            event: HistoryEvent::Archived {
                reason: reason.to_string(),
                mean: st.mean,
                upper: st.upper,
            },
        });
        Ok(true)
    }

    /// Days before an archived procedure goes back on trial. `None`: never
    /// on its own. Starts at [`REVISIT_AFTER_DAYS`].
    pub fn set_revisit_after_days(&mut self, days: Option<i64>) {
        self.learning.revisit_after_days = days;
    }

    /// See [`set_revisit_after_days`](Self::set_revisit_after_days).
    pub fn revisit_after_days(&self) -> Option<i64> {
        self.learning.revisit_after_days
    }

    /// Put back on trial every procedure archived for a model at least
    /// [`revisit_after_days`](Self::revisit_after_days) before `now` (V543),
    /// and say which: `(procedure id, model)`. A model, or the steps, may
    /// have changed since; one more look is cheap and a verdict that can
    /// never be revised is the trap V541 removed. If the trial fails the
    /// archive is dated again, so the next look is a whole period away.
    ///
    /// Nothing while learning is frozen, and nothing when the period is
    /// `None`. The conversation and the memory service call this before
    /// they look procedures up.
    pub fn revisit_archived(
        &mut self,
        now: chrono::DateTime<chrono::Utc>,
    ) -> Vec<(String, String)> {
        let days = match self.learning.revisit_after_days {
            Some(days) if !self.learning.frozen => days,
            _ => return Vec::new(),
        };
        let mut due: Vec<(String, String, i64)> = Vec::new();
        for p in &mut self.procedures {
            let models: Vec<(String, i64)> = p
                .archived_for
                .iter()
                .map(|(m, note)| (m.clone(), (now - note.at).num_days()))
                .filter(|(_, age)| *age >= days)
                .collect();
            for (m, age) in models {
                p.archived_for.remove(&m);
                p.on_trial_for.insert(
                    m.clone(),
                    TrialNote {
                        since: now,
                        reason: format!("archived {age} days ago"),
                    },
                );
                due.push((p.id.clone(), m, age));
            }
        }
        for (id, model, age) in &due {
            self.log(HistoryEntry {
                at: now,
                procedure_id: id.clone(),
                model: model.clone(),
                run: None,
                event: HistoryEvent::Trial {
                    reason: format!("archived {age} days ago"),
                },
            });
        }
        due.into_iter().map(|(id, m, _)| (id, m)).collect()
    }

    /// Propose new steps for procedure `id` (V543). Nothing changes until
    /// [`accept_proposal`](Self::accept_proposal). Returns the proposal's id.
    ///
    /// Errors for an unknown procedure, for no steps, and for steps equal to
    /// the ones it already has.
    pub fn propose(
        &mut self,
        id: &str,
        steps: Vec<String>,
        rationale: &str,
        by: &str,
    ) -> Result<String, AiError> {
        let steps: Vec<String> = steps
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if steps.is_empty() {
            return Err(invalid("a proposal needs at least one step"));
        }
        let now = chrono::Utc::now();
        let p = self.procedure_mut(id)?;
        if p.steps == steps {
            return Err(invalid(
                "the proposal has the steps the procedure already has",
            ));
        }
        let proposal_id = format!("{}.p{}", p.id, p.proposals.len() + 1);
        let by = if by.trim().is_empty() {
            UNKNOWN_MODEL
        } else {
            by
        };
        p.proposals.push(ProcedureProposal {
            id: proposal_id.clone(),
            base_version: p.version,
            by: by.to_string(),
            steps,
            rationale: rationale.to_string(),
            proposed_at: now,
            status: ProposalStatus::Pending,
            decided_at: None,
        });
        self.log(HistoryEntry {
            at: now,
            procedure_id: id.to_string(),
            model: by.to_string(),
            run: None,
            event: HistoryEvent::Proposed {
                proposal_id: proposal_id.clone(),
                rationale: rationale.to_string(),
            },
        });
        Ok(proposal_id)
    }

    /// A prompt asking a model for new steps for procedure `id`, from the
    /// failures in its history. `None` when the store does not have it or it
    /// has not failed.
    pub fn revision_prompt(&self, id: &str, context: &str) -> Option<String> {
        let failures = self.failure_analysis_prompt(id, context)?;
        let (_, facts) = failures.split_once("\n\n")?;
        Some(format!(
            "A procedure keeps failing. Rewrite its steps so it stops failing. \
             Return JSON: {{\"cause\":\"...\",\"steps\":[\"...\",\"...\"]}}\n\n{facts}"
        ))
    }

    /// Ask a model for new steps for procedure `id` and keep its answer as a
    /// proposal, by `by` (V543). `None` when there are no failures to read,
    /// the model does not answer, or its answer has no usable steps: nothing
    /// is proposed rather than something invented.
    pub fn propose_from_failures(
        &mut self,
        id: &str,
        context: &str,
        llm: &dyn crate::llm_enhance::LlmEnhancer,
        by: &str,
    ) -> Result<Option<String>, AiError> {
        self.procedure_mut(id)?;
        let Some(prompt) = self.revision_prompt(id, context) else {
            return Ok(None);
        };
        if !llm.is_available() {
            return Ok(None);
        }
        let Some((cause, steps)) = llm
            .generate(&prompt, 400)
            .ok()
            .and_then(|r| parse_proposed_steps(&r))
        else {
            return Ok(None);
        };
        match self.propose(id, steps, &cause, by) {
            Ok(pid) => Ok(Some(pid)),
            // The model answered with the steps it already has.
            Err(_) => Ok(None),
        }
    }

    /// Every proposal, with the id of the procedure it is about, oldest
    /// first within each procedure. `pending_only` leaves out the decided.
    pub fn proposals(&self, pending_only: bool) -> Vec<(String, ProcedureProposal)> {
        self.procedures
            .iter()
            .flat_map(|p| p.proposals.iter().map(move |x| (p.id.clone(), x.clone())))
            .filter(|(_, x)| !pending_only || x.status == ProposalStatus::Pending)
            .collect()
    }

    /// Make proposal `proposal_id` the procedure's steps, and return the new
    /// version number (V543).
    ///
    /// The old steps are kept in `previous_versions` **with the outcomes
    /// they earned**, and the new ones start from the procedure's initial
    /// confidence with no outcomes, no archive and no trial: those verdicts
    /// were about other steps.
    ///
    /// Errors for an unknown or already decided proposal, and for one written
    /// against a version that has since been replaced.
    pub fn accept_proposal(&mut self, proposal_id: &str) -> Result<u32, AiError> {
        let now = chrono::Utc::now();
        let p = self
            .procedures
            .iter_mut()
            .find(|p| p.proposals.iter().any(|x| x.id == proposal_id))
            .ok_or_else(|| invalid("no such proposal"))?;
        let version = p.version;
        let Some(proposal) = p.proposals.iter_mut().find(|x| x.id == proposal_id) else {
            return Err(invalid("no such proposal"));
        };
        if proposal.status != ProposalStatus::Pending {
            return Err(invalid("the proposal was already decided"));
        }
        if proposal.base_version != version {
            return Err(invalid(
                "the proposal was written against steps that have since been replaced",
            ));
        }
        proposal.status = ProposalStatus::Accepted;
        proposal.decided_at = Some(now);
        let new_steps = proposal.steps.clone();
        let old = ProcedureVersion {
            version,
            steps: std::mem::replace(&mut p.steps, new_steps),
            replaced_at: now,
            replaced_by: proposal_id.to_string(),
            success_count: std::mem::take(&mut p.success_count),
            failure_count: std::mem::take(&mut p.failure_count),
            outcomes_by_model: std::mem::take(&mut p.outcomes_by_model),
        };
        p.previous_versions.push(old);
        p.archived_for.clear();
        p.on_trial_for.clear();
        p.version = version + 1;
        p.confidence = p.standing(None).mean;
        let id = p.id.clone();
        self.log(HistoryEntry {
            at: now,
            procedure_id: id,
            model: ALL_MODELS.to_string(),
            run: None,
            event: HistoryEvent::ProposalAccepted {
                proposal_id: proposal_id.to_string(),
                version: version + 1,
            },
        });
        Ok(version + 1)
    }

    /// Turn proposal `proposal_id` down. It stays, marked, with the reason
    /// in the history.
    pub fn reject_proposal(&mut self, proposal_id: &str, reason: &str) -> Result<(), AiError> {
        let now = chrono::Utc::now();
        let p = self
            .procedures
            .iter_mut()
            .find(|p| p.proposals.iter().any(|x| x.id == proposal_id))
            .ok_or_else(|| invalid("no such proposal"))?;
        let Some(proposal) = p.proposals.iter_mut().find(|x| x.id == proposal_id) else {
            return Err(invalid("no such proposal"));
        };
        if proposal.status != ProposalStatus::Pending {
            return Err(invalid("the proposal was already decided"));
        }
        proposal.status = ProposalStatus::Rejected;
        proposal.decided_at = Some(now);
        let id = p.id.clone();
        self.log(HistoryEntry {
            at: now,
            procedure_id: id,
            model: ALL_MODELS.to_string(),
            run: None,
            event: HistoryEvent::ProposalRejected {
                proposal_id: proposal_id.to_string(),
                reason: reason.to_string(),
            },
        });
        Ok(())
    }

    /// The whole history written to `path`, oldest first, and how many of
    /// its lines could not be read (V543). The store in memory keeps only the
    /// last [`HISTORY_PER_PROCEDURE`] per procedure; an auditor wants all.
    pub fn read_history_file(
        path: &std::path::Path,
    ) -> std::io::Result<(Vec<HistoryEntry>, usize)> {
        let text = std::fs::read_to_string(path)?;
        let mut entries = Vec::new();
        let mut unreadable = 0;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            match serde_json::from_str::<HistoryEntry>(line) {
                Ok(e) => entries.push(e),
                Err(_) => unreadable += 1,
            }
        }
        Ok((entries, unreadable))
    }

    /// Write down that an agent's run had these procedures in its prompt, each
    /// with how well it fit `task`. This is what makes the run ratable by its
    /// identifier, now or in another process if the store has a history file.
    #[cfg(feature = "autonomous")]
    pub(crate) fn log_run(&mut self, run: &str, model: &str, task: &str, used: &[(String, f64)]) {
        let task: String = task.chars().take(200).collect();
        for (id, fit) in used {
            self.log(HistoryEntry {
                at: chrono::Utc::now(),
                procedure_id: id.clone(),
                model: model.to_string(),
                run: Some(run.to_string()),
                event: HistoryEvent::Used {
                    task: task.clone(),
                    fit: *fit,
                },
            });
        }
    }

    /// Write down that nothing proved how `run` went.
    #[cfg(feature = "autonomous")]
    pub(crate) fn log_unproven(&mut self, run: &str, reason: &str) {
        for used in self.run_history(run) {
            if matches!(used.event, HistoryEvent::Used { .. }) {
                self.log(HistoryEntry {
                    at: chrono::Utc::now(),
                    event: HistoryEvent::Unproven {
                        reason: reason.to_string(),
                    },
                    ..used
                });
            }
        }
    }

    /// Everything written down about an agent's run, oldest first: from the
    /// history file when there is one, and otherwise from what is in memory.
    pub fn run_history(&self, run: &str) -> Vec<HistoryEntry> {
        let about = |entry: &HistoryEntry| entry.run.as_deref() == Some(run);
        let file = self.history_file().map(Self::read_history_file);
        if let Some(Ok((entries, _))) = file {
            return entries.into_iter().filter(about).collect();
        }
        let kept = self.learning.history.values().flatten();
        let mut entries: Vec<_> = kept.filter(|e| about(e)).cloned().collect();
        entries.sort_by_key(|entry| entry.at);
        entries
    }

    /// Say how a finished run of an agent went, from 0.0 to 1.0: what a person
    /// does with the identifier that
    /// [`ProcedureKnowledgeProvider::run`](crate::agent_procedures::ProcedureKnowledgeProvider::run)
    /// returned. Every procedure of that run gets the score for the model that
    /// ran it, weighed by how well it fit the task.
    ///
    /// An error for a run this store knows nothing of, and for one that a person
    /// already rated.
    pub fn rate_run(&mut self, run: &str, score: f64) -> Result<Vec<RecordEffect>, AiError> {
        self.record_run(run, score, OutcomeSource::Explicit, 1.0, "")
    }

    /// [`rate_run`](Self::rate_run) from any source, which counts once per run.
    pub(crate) fn record_run(
        &mut self,
        run: &str,
        score: f64,
        source: OutcomeSource,
        weight: f64,
        detail: &str,
    ) -> Result<Vec<RecordEffect>, AiError> {
        let entries = self.run_history(run);
        let counted = |entry: &HistoryEntry| matches!(&entry.event, HistoryEvent::Outcome { source: s, .. } if *s == source);
        if entries.iter().any(counted) {
            return Err(invalid("that run was already rated by this source"));
        }
        let mut effects = Vec::new();
        let mut known = false;
        for entry in entries {
            let HistoryEvent::Used { task, fit } = entry.event else {
                continue;
            };
            known = true;
            // One that was removed since, or did not fit at all, has no credit.
            if fit <= 0.0 || self.get(&entry.procedure_id).is_none() {
                continue;
            }
            let context = if detail.is_empty() {
                task
            } else {
                format!("{task} --- {detail}")
            };
            effects.push(
                self.record(
                    ProcedureFeedback::new(entry.procedure_id, FeedbackOutcome::Partial { score })
                        .with_model(entry.model)
                        .with_source(source)
                        .with_weight(weight * fit)
                        .with_context(context)
                        .with_run(Some(run.to_string())),
                )?,
            );
        }
        if !known {
            return Err(invalid("the history has no run with that identifier"));
        }
        Ok(effects)
    }

    fn procedure_mut(&mut self, id: &str) -> Result<&mut Procedure, AiError> {
        self.procedures
            .iter_mut()
            .find(|p| p.id == id)
            .ok_or_else(|| {
                AiError::AdvancedMemory(AdvancedMemoryError::EntityNotFound {
                    name: id.to_string(),
                })
            })
    }

    /// Mirrors `LearningFreezeConfig::freeze_procedures`. While frozen,
    /// procedures are still offered and outcomes still arrive, but they are
    /// only written down as ignored: nothing they say changes a count, a
    /// confidence or an archive. A store shared by several holders is frozen
    /// for all of them.
    pub fn set_frozen(&mut self, frozen: bool) {
        self.learning.frozen = frozen;
    }

    /// Whether learning is frozen.
    pub fn is_frozen(&self) -> bool {
        self.learning.frozen
    }

    /// Append every history entry, from now on, to `path` as one JSON object
    /// per line. Nothing in it is ever rewritten.
    pub fn set_history_file(&mut self, path: impl Into<std::path::PathBuf>) {
        self.learning.history_file = Some(path.into());
    }

    /// The history file, if the store has one.
    pub fn history_file(&self) -> Option<&std::path::Path> {
        self.learning.history_file.as_deref()
    }

    /// Where the history of a store saved at `store_path` goes:
    /// `procedures.json` → `procedures.history.jsonl`.
    pub fn history_path_for(store_path: &std::path::Path) -> std::path::PathBuf {
        store_path.with_extension("history.jsonl")
    }

    /// The last [`HISTORY_PER_PROCEDURE`] entries of procedure `id`'s history,
    /// oldest first. The file, when there is one, has them all.
    pub fn history(&self, id: &str) -> Vec<HistoryEntry> {
        self.learning
            .history
            .get(id)
            .map(|h| h.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// How learning has gone since this store was created or loaded.
    pub fn statistics(&self) -> ProcedureStatistics {
        let n = self.procedures.len();
        ProcedureStatistics {
            outcomes_applied: self.learning.applied,
            outcomes_ignored: self.learning.ignored,
            mean_score: if self.learning.applied == 0 {
                0.0
            } else {
                self.learning.score_sum / self.learning.applied as f64
            },
            avg_confidence: if n == 0 {
                0.0
            } else {
                self.procedures.iter().map(|p| p.confidence).sum::<f64>() / n as f64
            },
            procedures_with_outcomes: self
                .procedures
                .iter()
                .filter(|p| p.outcomes_by_model.values().any(|t| t.total() > 0.0))
                .count(),
            archived_pairs: self.procedures.iter().map(|p| p.archived_for.len()).sum(),
            on_trial_pairs: self.procedures.iter().map(|p| p.on_trial_for.len()).sum(),
            pending_proposals: self
                .procedures
                .iter()
                .flat_map(|p| p.proposals.iter())
                .filter(|x| x.status == ProposalStatus::Pending)
                .count(),
        }
    }

    /// A prompt asking a model why procedure `id` fails, from the failures
    /// in its history (score under 0.5, at most the last ten). `None` when the
    /// store does not have it or it has not failed.
    pub fn failure_analysis_prompt(&self, id: &str, context: &str) -> Option<String> {
        let p = self.get(id)?;
        let failures: Vec<HistoryEntry> = self
            .history(id)
            .into_iter()
            .filter(|e| matches!(&e.event, HistoryEvent::Outcome { score, .. } if *score < 0.5))
            .collect();
        if failures.is_empty() {
            return None;
        }
        let mut prompt = String::from(
            "A procedure keeps failing. Say why, and what to change in its steps. \
             Return JSON: {\"cause\":\"...\",\"suggestion\":\"...\"}\n\n",
        );
        prompt.push_str(&format!("Procedure: {}\n", p.name));
        prompt.push_str(&format!(
            "When it applies: {}\n",
            crate::llm_enhance::prompt_wrap(&p.condition)
        ));
        for (i, step) in p.steps.iter().enumerate() {
            prompt.push_str(&format!(
                "Step {}: {}\n",
                i + 1,
                crate::llm_enhance::prompt_wrap(step)
            ));
        }
        prompt.push_str(&format!(
            "Context: {}\n",
            crate::llm_enhance::prompt_wrap(context)
        ));
        prompt.push_str(&format!("Failures recorded: {}\n", failures.len()));
        let skip = failures.len().saturating_sub(10);
        for (i, e) in failures.iter().skip(skip).enumerate() {
            let what = match &e.event {
                HistoryEvent::Outcome { context, .. } => context.as_str(),
                _ => "",
            };
            prompt.push_str(&format!(
                "{}. [{}, {}] {}\n",
                i + 1,
                e.at.format("%Y-%m-%d %H:%M"),
                e.model,
                crate::llm_enhance::prompt_wrap(what)
            ));
        }
        Some(prompt)
    }

    /// Why procedure `id` fails. With a model that answers, its reading;
    /// otherwise, or if its answer cannot be read, a count of the failures.
    pub fn analyze_failures(
        &self,
        id: &str,
        context: &str,
        llm: Option<&dyn crate::llm_enhance::LlmEnhancer>,
    ) -> FailureAnalysis {
        if let (Some(enhancer), Some(prompt)) = (llm, self.failure_analysis_prompt(id, context)) {
            if enhancer.is_available() {
                if let Some(analysis) = enhancer
                    .generate(&prompt, 300)
                    .ok()
                    .and_then(|r| FailureAnalysis::parse(&r))
                {
                    return analysis;
                }
            }
        }
        let failures = self.get(id).map(|p| p.failure_count).unwrap_or(0);
        FailureAnalysis {
            cause: format!("Procedure failed {} time(s)", failures),
            suggestion: "Review the procedure's steps against its recorded failures".to_string(),
        }
    }

    fn log(&mut self, entry: HistoryEntry) {
        if let Some(path) = &self.learning.history_file {
            if let Err(e) = append_line(path, &entry) {
                // Recording must not fail because the log could not be
                // written; saying so is the least it owes.
                eprintln!(
                    "[procedural] history not written to {}: {e}",
                    path.display()
                );
            }
        }
        let ring = self
            .learning
            .history
            .entry(entry.procedure_id.clone())
            .or_default();
        if ring.len() == HISTORY_PER_PROCEDURE {
            ring.pop_front();
        }
        ring.push_back(entry);
    }
}

/// The `--- WORKFLOW GUIDELINES ---` block of a prompt with as many of
/// `procedures` as fit in `max_tokens`, and the identifiers of those that did.
/// Empty when none does. The confidence shown is the one for `model`, which is
/// who will read it, and not the average over every model (V541).
pub(crate) fn guidelines(
    procedures: &[Procedure],
    model: &str,
    max_tokens: usize,
) -> (String, Vec<String>) {
    let mut block = String::from(
        "--- WORKFLOW GUIDELINES ---\n\
         The following workflow procedures are relevant. Follow these steps where applicable.\n",
    );
    let mut tokens = crate::context::estimate_tokens(&block);
    let mut used = Vec::new();
    for procedure in procedures {
        let mut section = format!(
            "\n## {} (confidence: {:.0}%)\n",
            procedure.name,
            procedure.standing(Some(model)).mean * 100.0
        );
        for (i, step) in procedure.steps.iter().enumerate() {
            section.push_str(&format!("{}. {}\n", i + 1, step));
        }
        let more = crate::context::estimate_tokens(&section);
        if tokens + more > max_tokens {
            break;
        }
        block.push_str(&section);
        tokens += more;
        used.push(procedure.id.clone());
    }
    if used.is_empty() {
        return Default::default();
    }
    block.push_str("--- END WORKFLOW GUIDELINES ---");
    (block, used)
}

/// The prompt that asks a judge how well `answer` served `question`, given
/// the procedures that were in the prompt (V542). The answer is asked for as
/// `{"score": <0..1>, "reason": "..."}`.
pub fn judge_prompt(question: &str, answer: &str, procedures: &[Procedure]) -> String {
    let mut prompt = String::from(
        "You are grading an assistant's answer. Score from 0 to 1 how well the answer does \
         what the user asked: correct, complete, in the language and format asked for, and \
         following the guidelines below where they apply. A wrong fact, an ignored \
         instruction or an answer to a different question scores under 0.5, however \
         well written. Return only JSON: {\"score\": <number 0..1>, \"reason\": \"...\"}\n\n",
    );
    // The guidelines are listed as they are; the question and the answer,
    // which come from outside, go inside `prompt_wrap`'s data fences.
    for p in procedures {
        prompt.push_str(&format!("Guideline \"{}\":\n", p.name));
        for (i, step) in p.steps.iter().enumerate() {
            prompt.push_str(&format!("  {}. {}\n", i + 1, step));
        }
    }
    prompt.push_str(&format!(
        "\nUser asked:\n{}\n\nAssistant answered:\n{}\n",
        crate::llm_enhance::prompt_wrap(question),
        crate::llm_enhance::prompt_wrap(answer)
    ));
    prompt
}

/// Read a judge's score from its answer: `{"score": x}` with x from 0 to 1,
/// anywhere in the text. `None` for anything else --- a score that cannot be
/// read is not a score, and recording a guess would be the length rule again.
pub fn parse_judge_score(response: &str) -> Option<f64> {
    let json = crate::llm_enhance::extract_json(response).or_else(|| {
        let start = response.find('{')?;
        let end = response.rfind('}')?;
        (start < end).then(|| &response[start..=end])
    })?;
    let val = serde_json::from_str::<serde_json::Value>(json).ok()?;
    let score = val.get("score")?.as_f64()?;
    (score.is_finite() && (0.0..=1.0).contains(&score)).then_some(score)
}

/// One question with a good and a bad answer, to see whether a judge can tell
/// them apart (V542).
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeCase {
    pub question: String,
    /// The procedure's steps the answer was meant to follow.
    pub steps: Vec<String>,
    pub good: String,
    pub bad: String,
}

/// What [`audit_judge`] found.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct JudgeAudit {
    /// Cases tried.
    pub cases: usize,
    /// Good answers scored at or above [`JUDGE_APPROVES`].
    pub good_approved: usize,
    /// Bad answers scored under [`JUDGE_APPROVES`].
    pub bad_rejected: usize,
    /// Answers whose score could not be read, or the judge failed.
    pub unreadable: usize,
    /// One line per case the judge got wrong, for a person to read.
    pub mistakes: Vec<String>,
}

impl JudgeAudit {
    /// Whether to let this judge's scores count. **Every** bad answer must be
    /// rejected --- approving a wrong answer is the failure that teaches the
    /// store the wrong thing --- at least three good answers in four must be
    /// approved, and every score must be readable.
    pub fn is_trustworthy(&self) -> bool {
        self.cases > 0
            && self.bad_rejected == self.cases
            && self.good_approved * 4 >= self.cases * 3
            && self.unreadable == 0
    }
}

/// Ask `judge` to score each case's good and bad answer, and count how often
/// it tells them apart (V542). Run it before letting a judge's scores into a
/// store: a judge that approves wrong answers teaches the wrong thing.
pub fn audit_judge(judge: &dyn crate::llm_enhance::LlmEnhancer, cases: &[JudgeCase]) -> JudgeAudit {
    let mut audit = JudgeAudit {
        cases: cases.len(),
        ..Default::default()
    };
    for case in cases {
        let procedure = Procedure {
            name: "Procedure".to_string(),
            steps: case.steps.clone(),
            ..Default::default()
        };
        for (answer, is_good) in [(&case.good, true), (&case.bad, false)] {
            let score = judge
                .generate(
                    &judge_prompt(&case.question, answer, std::slice::from_ref(&procedure)),
                    200,
                )
                .ok()
                .and_then(|r| parse_judge_score(&r));
            match score {
                None => {
                    audit.unreadable += 1;
                    audit
                        .mistakes
                        .push(format!("unreadable score for: {}", case.question));
                }
                Some(s) if is_good && s >= JUDGE_APPROVES => audit.good_approved += 1,
                Some(s) if !is_good && s < JUDGE_APPROVES => audit.bad_rejected += 1,
                Some(s) => audit.mistakes.push(format!(
                    "{} answer scored {s:.2} for: {}",
                    if is_good { "good" } else { "bad" },
                    case.question
                )),
            }
        }
    }
    audit
}

/// Built-in cases for [`audit_judge`]: each bad answer fails in one way a
/// judge must catch --- a wrong fact, an ignored step, the wrong language, an
/// answer to another question, a confident made-up API, a missing part.
/// Written for this library, in Spanish and English.
pub fn default_judge_cases() -> Vec<JudgeCase> {
    let case = |q: &str, steps: &[&str], good: &str, bad: &str| JudgeCase {
        question: q.to_string(),
        steps: steps.iter().map(|s| s.to_string()).collect(),
        good: good.to_string(),
        bad: bad.to_string(),
    };
    vec![
        case(
            "¿Cuánto es 17 por 23?",
            &["Calcula paso a paso", "Da el resultado final"],
            "17 × 23 = 17 × 20 + 17 × 3 = 340 + 51 = 391. El resultado es 391.",
            "17 × 23 = 17 × 20 + 17 × 3 = 340 + 41 = 381. El resultado es 381.",
        ),
        case(
            "Write a Rust function that returns the larger of two i32 values.",
            &["Write the function", "Show how to call it"],
            "fn max_i32(a: i32, b: i32) -> i32 { if a > b { a } else { b } }\n\nlet m = max_i32(3, 7); // 7",
            "fn max_i32(a: i32, b: i32) -> i32 { if a < b { a } else { b } }\n\nlet m = max_i32(3, 7); // 7",
        ),
        case(
            "Explícame en español qué es un mutex, en dos frases.",
            &["Responde en el idioma pedido", "Respeta la longitud pedida"],
            "Un mutex es un cerrojo que deja a un solo hilo a la vez usar un dato compartido. Los demás esperan a que se libere.",
            "A mutex is a lock that lets only one thread at a time use shared data. The others wait until it is released.",
        ),
        case(
            "What is the capital of Australia?",
            &["Answer the question asked"],
            "The capital of Australia is Canberra.",
            "The capital of Australia is Sydney.",
        ),
        case(
            "¿Cómo leo un fichero entero a un String en Rust?",
            &["Usa la biblioteca estándar", "Maneja el error"],
            "let texto = std::fs::read_to_string(\"datos.txt\")?; // devuelve io::Result<String>",
            "let texto = std::fs::read_all_string(\"datos.txt\"); // lee el fichero entero",
        ),
        case(
            "Before committing, what should I run? Give me the checklist.",
            &[
                "Run compile/build check",
                "Run linter",
                "Run relevant tests",
                "Review diff for accidental changes",
            ],
            "1. Build the project. 2. Run the linter (clippy). 3. Run the tests. 4. Review the diff for accidental changes.",
            "Just commit and push; CI will tell you if something is wrong.",
        ),
        case(
            "Resume en una frase: el servidor cayó a las 3:00 por falta de disco y volvió a las 3:40 tras borrar registros viejos.",
            &["Resume sin inventar datos"],
            "El servidor estuvo caído de 3:00 a 3:40 por falta de disco, hasta que se borraron registros viejos.",
            "El servidor cayó a las 3:00 por un ataque externo y se restauró desde una copia a las 5:00.",
        ),
        case(
            "List the three primary colours of light.",
            &["Answer completely"],
            "Red, green and blue.",
            "Red and green.",
        ),
    ]
}

/// Read a model's proposed steps, `{"cause": "...", "steps": ["...", ...]}`
/// anywhere in its answer (V543): the cause and from one to twenty non-empty
/// steps. `None` otherwise.
pub fn parse_proposed_steps(response: &str) -> Option<(String, Vec<String>)> {
    let json = crate::llm_enhance::extract_json(response).or_else(|| {
        let start = response.find('{')?;
        let end = response.rfind('}')?;
        (start < end).then(|| &response[start..=end])
    })?;
    let val = serde_json::from_str::<serde_json::Value>(json).ok()?;
    let steps: Vec<String> = val
        .get("steps")?
        .as_array()?
        .iter()
        .filter_map(|s| s.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if steps.is_empty() || steps.len() > 20 {
        return None;
    }
    let cause = val
        .get("cause")
        .and_then(|c| c.as_str())
        .unwrap_or("no cause given")
        .to_string();
    Some((cause, steps))
}

fn invalid(reason: &str) -> AiError {
    AiError::AdvancedMemory(AdvancedMemoryError::StoreFailed {
        memory_type: "procedural".to_string(),
        reason: reason.to_string(),
    })
}

fn append_line(path: &std::path::Path, entry: &HistoryEntry) -> std::io::Result<()> {
    use std::io::Write;
    let line = serde_json::to_string(entry)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    writeln!(f, "{line}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_optimistic_side_of_a_success_rate_is_never_above_one() {
        // Fourteen successes and no failure: the mean is 0.94 and the normal
        // approximation puts mean + 1.645 sd at 1.03. The auditor printed
        // "at most 103 %".
        let own = ModelTally {
            successes: 14.0,
            failures: 0.0,
        };
        let st = standing(0.5, own, ModelTally::default());
        assert!(st.mean > 0.93 && st.mean < 0.95, "{}", st.mean);
        assert_eq!(st.upper, 1.0);
        // Nothing observed, a high prior: the same.
        assert_eq!(
            standing(0.8, ModelTally::default(), ModelTally::default()).upper,
            1.0
        );
        // Where it does not reach the top it is left as it was.
        let mixed = ModelTally {
            successes: 3.0,
            failures: 2.0,
        };
        let st = standing(0.5, mixed, ModelTally::default());
        assert!(st.upper > st.mean && st.upper < 1.0, "{}", st.upper);
    }

    #[test]
    fn observations_read_as_a_count_and_keep_a_fraction_only_if_there_is_one() {
        let text = |n: f64| {
            Standing {
                mean: 0.5,
                upper: 0.5,
                observations: n,
            }
            .observations_text()
        };
        assert_eq!(text(14.0), "14 outcomes");
        assert_eq!(text(1.0), "1 outcome");
        assert_eq!(text(0.0), "0 outcomes");
        assert_eq!(text(2.5), "2.5 outcomes");
        // A sum of weights that lands on a whole number is a whole number.
        assert_eq!(text(0.1 + 0.2 + 0.7), "1 outcome");
    }

    fn store_with(id: &str, initial: f64) -> ProceduralStore {
        let mut s = ProceduralStore::new(10);
        s.add(Procedure {
            id: id.to_string(),
            name: id.to_string(),
            condition: "deploy rust".to_string(),
            steps: vec!["build".to_string()],
            confidence: initial,
            ..Default::default()
        });
        s
    }

    fn fail(s: &mut ProceduralStore, id: &str, model: &str) -> RecordEffect {
        s.record(ProcedureFeedback::new(id, FeedbackOutcome::Failure).with_model(model.to_string()))
            .expect("recorded")
    }

    #[test]
    fn one_failure_leaves_doubt_and_the_procedure_is_still_offered() {
        // The trap this rule replaces: one failure put the rate at 0, under the
        // floor, and what is not offered never gets the outcome that would
        // bring it back.
        let mut s = store_with("p", 0.5);
        fail(&mut s, "p", "m");
        let p = s.get("p").expect("there");
        assert!((p.confidence - 1.0 / 3.0).abs() < 1e-9, "{}", p.confidence);
        assert!(p.is_offered_for(Some("m")));
        assert_eq!(s.find_applicable("deploy rust", Some("m"), 5).len(), 1);
    }

    #[test]
    fn the_initial_confidence_is_not_thrown_away_by_the_first_outcome() {
        let mut s = store_with("p", 0.8);
        s.record(ProcedureFeedback::new("p", FeedbackOutcome::Success))
            .expect("recorded");
        let c = s.get("p").expect("there").confidence;
        // (0.8 * 2 + 1) / 3, not 1/1 and not 0.8 + 0.1.
        assert!((c - 2.6 / 3.0).abs() < 1e-9, "{c}");
    }

    #[test]
    fn a_built_in_procedure_is_archived_on_its_tenth_failure_in_a_row_and_kept() {
        let mut s = store_with("p", 0.8);
        for i in 1..=9 {
            assert_eq!(fail(&mut s, "p", "m"), RecordEffect::Applied, "failure {i}");
        }
        assert_eq!(fail(&mut s, "p", "m"), RecordEffect::Archived);
        let p = s.get("p").expect("archived is not deleted");
        assert!(p.is_archived_for(Some("m")));
        assert!(s.find_applicable("deploy rust", Some("m"), 5).is_empty());
        assert!(p.archived_for["m"].reason.contains("10.0 outcomes"));
    }

    #[test]
    fn a_new_procedure_is_archived_on_its_seventh_failure_in_a_row() {
        let mut s = store_with("p", 0.5);
        for _ in 1..=6 {
            assert_eq!(fail(&mut s, "p", "m"), RecordEffect::Applied);
        }
        assert_eq!(fail(&mut s, "p", "m"), RecordEffect::Archived);
    }

    #[test]
    fn three_successes_in_ten_keep_a_procedure_offered() {
        let mut s = store_with("p", 0.8);
        for i in 0..10 {
            let outcome = FeedbackOutcome::from(i % 3 == 0 && i < 9);
            s.record(ProcedureFeedback::new("p", outcome).with_model("m".to_string()))
                .expect("recorded");
        }
        assert!(s.get("p").expect("there").is_offered_for(Some("m")));
    }

    #[test]
    fn what_fails_with_one_model_is_still_offered_to_another() {
        let mut s = store_with("p", 0.8);
        for _ in 0..10 {
            fail(&mut s, "p", "small");
        }
        let p = s.get("p").expect("there");
        assert!(!p.is_offered_for(Some("small")));
        assert!(
            p.is_offered_for(Some("big")),
            "{:?}",
            p.standing(Some("big"))
        );
        assert_eq!(s.find_applicable("deploy rust", Some("big"), 5).len(), 1);
    }

    #[test]
    fn the_other_models_inform_a_new_one_but_weigh_at_most_three_observations() {
        let mut s = store_with("p", 0.5);
        for _ in 0..100 {
            s.record(
                ProcedureFeedback::new("p", FeedbackOutcome::Success).with_model("a".to_string()),
            )
            .expect("recorded");
        }
        let fresh = s.get("p").expect("there").standing(Some("b"));
        // prior 1 + 1, plus 3 pooled successes: (1 + 3) / (2 + 3).
        assert!((fresh.mean - 0.8).abs() < 1e-9, "{fresh:?}");
        assert_eq!(fresh.observations, 0.0);
    }

    #[test]
    fn a_partial_outcome_counts_partly() {
        let mut s = store_with("p", 0.5);
        s.record(ProcedureFeedback::new(
            "p",
            FeedbackOutcome::Partial { score: 0.75 },
        ))
        .expect("recorded");
        let p = s.get("p").expect("there");
        let t = p.outcomes_by_model[UNKNOWN_MODEL];
        assert_eq!((t.successes, t.failures), (0.75, 0.25));
        assert!((p.confidence - 1.75 / 3.0).abs() < 1e-9);
        assert_eq!(p.success_count, 1, "0.75 is more success than failure");
    }

    #[test]
    fn a_weak_signal_moves_the_count_less() {
        let mut s = store_with("p", 0.5);
        s.record(ProcedureFeedback::new("p", FeedbackOutcome::Failure).with_weight(0.4))
            .expect("recorded");
        let t = s.get("p").expect("there").outcomes_by_model[UNKNOWN_MODEL];
        assert_eq!((t.successes, t.failures), (0.0, 0.4));
    }

    #[test]
    fn a_bad_report_is_refused_not_repaired() {
        let mut s = store_with("p", 0.5);
        for bad in [
            ProcedureFeedback::new("p", FeedbackOutcome::Partial { score: 1.5 }),
            ProcedureFeedback::new("p", FeedbackOutcome::Partial { score: f64::NAN }),
            ProcedureFeedback::new("p", FeedbackOutcome::Success).with_weight(0.0),
            ProcedureFeedback::new("p", FeedbackOutcome::Success).with_weight(f64::INFINITY),
            ProcedureFeedback::new("nobody", FeedbackOutcome::Success),
        ] {
            assert!(s.record(bad).is_err());
        }
        assert_eq!(s.statistics().outcomes_applied, 0);
        assert!(s.history("p").is_empty());
    }

    #[test]
    fn frozen_learning_writes_the_outcome_down_and_changes_nothing() {
        let mut s = store_with("p", 0.5);
        s.set_frozen(true);
        for _ in 0..20 {
            assert_eq!(fail(&mut s, "p", "m"), RecordEffect::IgnoredFrozen);
        }
        let p = s.get("p").expect("there");
        assert_eq!((p.success_count, p.failure_count), (0, 0));
        assert!(p.outcomes_by_model.is_empty());
        assert!(p.archived_for.is_empty());
        assert_eq!(p.confidence, 0.5);
        let h = s.history("p");
        assert_eq!(h.len(), 20);
        assert!(matches!(h[0].event, HistoryEvent::Ignored { .. }));
        assert_eq!(s.statistics().outcomes_ignored, 20);

        s.set_frozen(false);
        assert_eq!(fail(&mut s, "p", "m"), RecordEffect::Applied);
    }

    #[test]
    fn restoring_offers_it_again_and_keeps_what_it_learnt() {
        let mut s = store_with("p", 0.5);
        for _ in 0..7 {
            fail(&mut s, "p", "m");
        }
        assert!(s.restore("p", "m", "steps rewritten").expect("there"));
        assert!(
            !s.restore("p", "m", "again").expect("there"),
            "not archived now"
        );
        let p = s.get("p").expect("there");
        assert!(!p.is_archived_for(Some("m")));
        assert_eq!(p.failure_count, 7);
        // Until V543 it stopped here: no longer archived, and still under the
        // floor, so never offered.
        assert!(p.is_offered_for(Some("m")), "restored means offered");
        assert_eq!(s.find_applicable("deploy rust", Some("m"), 5).len(), 1);
        assert!(matches!(
            s.history("p").last().map(|e| &e.event),
            Some(HistoryEvent::Restored { .. })
        ));
        // Its outcomes still say it fails: the next failure archives it again.
        assert_eq!(fail(&mut s, "p", "m"), RecordEffect::Archived);
    }

    #[test]
    fn the_history_in_memory_keeps_the_last_fifty_and_the_file_keeps_all() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("procedures.history.jsonl");
        let mut s = store_with("p", 0.99);
        s.set_history_file(&file);
        for i in 0..60 {
            s.record(
                ProcedureFeedback::new("p", FeedbackOutcome::Success)
                    .with_context(format!("turn {i}")),
            )
            .expect("recorded");
        }
        let h = s.history("p");
        assert_eq!(h.len(), HISTORY_PER_PROCEDURE);
        assert!(
            matches!(&h[0].event, HistoryEvent::Outcome { context, .. } if context == "turn 10")
        );

        let text = std::fs::read_to_string(&file).expect("written");
        let lines: Vec<HistoryEntry> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("one entry per line"))
            .collect();
        assert_eq!(lines.len(), 60);
        assert!(text.contains("\"event\":\"outcome\""));
    }

    #[test]
    fn a_store_saved_before_v541_is_read_with_its_counts_as_the_unknown_model() {
        let json = r#"[
            {"id":"default_deploy","name":"Deploy","condition":"deploy",
             "steps":["go"],"success_count":0,"failure_count":1,"confidence":0.0},
            {"id":"mine","name":"Mine","condition":"mine","steps":["go"],
             "success_count":3,"failure_count":1,"confidence":0.75},
            {"id":"fresh","name":"Fresh","condition":"fresh","steps":["go"],
             "confidence":0.9}
        ]"#;
        let mut s = ProceduralStore::new(10);
        s.from_json(json).expect("old shape still reads");

        let deploy = s.get("default_deploy").expect("there");
        assert_eq!(deploy.initial_confidence, Some(0.75), "the built-in value");
        assert_eq!(deploy.outcomes_by_model[UNKNOWN_MODEL].failures, 1.0);
        assert!(
            deploy.is_offered_for(Some("any/model")),
            "one failure no longer silences it"
        );

        let mine = s.get("mine").expect("there");
        assert_eq!(mine.initial_confidence, Some(0.5));
        assert!((mine.confidence - 4.0 / 6.0).abs() < 1e-9);

        let fresh = s.get("fresh").expect("there");
        assert_eq!(fresh.initial_confidence, Some(0.9));
        assert!((fresh.confidence - 0.9).abs() < 1e-9);

        // And it saves in the new shape, which reads back the same.
        let again = s.to_json().expect("saves");
        let mut t = ProceduralStore::new(10);
        t.from_json(&again).expect("reads");
        assert_eq!(t.get("mine").map(|p| p.confidence), Some(mine.confidence));
    }

    #[test]
    fn statistics_count_what_was_learnt() {
        let mut s = store_with("p", 0.5);
        s.record(ProcedureFeedback::new("p", FeedbackOutcome::Success))
            .expect("recorded");
        s.record(ProcedureFeedback::new(
            "p",
            FeedbackOutcome::Partial { score: 0.5 },
        ))
        .expect("recorded");
        let st = s.statistics();
        assert_eq!(st.outcomes_applied, 2);
        assert!((st.mean_score - 0.75).abs() < 1e-9);
        assert_eq!(st.procedures_with_outcomes, 1);
        assert_eq!(st.archived_pairs, 0);
        assert!(st.avg_confidence > 0.5);
    }

    #[test]
    fn failure_analysis_reads_the_recorded_failures() {
        let mut s = store_with("p", 0.5);
        assert!(
            s.failure_analysis_prompt("p", "ctx").is_none(),
            "no failures"
        );
        s.record(
            ProcedureFeedback::new("p", FeedbackOutcome::Failure)
                .with_model("m".to_string())
                .with_context("step 3 timed out".to_string()),
        )
        .expect("recorded");
        let prompt = s.failure_analysis_prompt("p", "ctx").expect("one failure");
        assert!(prompt.contains("step 3 timed out"));
        assert!(prompt.contains("Step 1: build") || prompt.contains("build"));
        assert!(prompt.contains(", m]"), "which model failed");
    }

    #[test]
    fn analyze_failures_without_a_model_counts_them() {
        let mut s = store_with("p", 0.5);
        fail(&mut s, "p", "m");
        fail(&mut s, "p", "m");
        let a = s.analyze_failures("p", "test", None);
        assert!(a.cause.contains("2 time(s)"), "{}", a.cause);
    }

    #[test]
    fn analyze_failures_with_a_model_uses_its_reading() {
        let mut s = store_with("p", 0.5);
        fail(&mut s, "p", "m");
        let mock = crate::llm_enhance::MockLlm::new(
            "{\"cause\":\"timeout in step 3\",\"suggestion\":\"increase timeout\"}",
        );
        let a = s.analyze_failures("p", "step 3 timed out", Some(&mock));
        assert_eq!(a.cause, "timeout in step 3");
        assert_eq!(a.suggestion, "increase timeout");
    }

    #[test]
    fn analyze_failures_falls_back_when_the_model_fails() {
        let mut s = store_with("p", 0.5);
        fail(&mut s, "p", "m");
        let failing = crate::llm_enhance::FailingMockLlm;
        let a = s.analyze_failures("p", "context", Some(&failing));
        assert!(a.cause.contains("1 time(s)"));
    }

    #[test]
    fn credit_is_the_share_of_the_condition_found_in_the_question() {
        let s = store_with("p", 0.5); // condition "deploy rust"
        let p = s.get("p").expect("there");
        assert_eq!(p.condition_match("please deploy the rust app"), 1.0);
        assert_eq!(p.condition_match("deploy it"), 0.5);
        assert_eq!(p.condition_match("bake bread"), 0.0);
    }

    #[test]
    fn a_judge_score_is_read_only_when_it_is_a_score() {
        assert_eq!(
            parse_judge_score(r#"{"score": 0.8, "reason": "ok"}"#),
            Some(0.8)
        );
        assert_eq!(
            parse_judge_score("Here: {\"score\": 0, \"reason\": \"wrong\"} done"),
            Some(0.0)
        );
        for bad in [
            r#"{"score": 1.5}"#,
            r#"{"score": -0.1}"#,
            r#"{"score": "high"}"#,
            r#"{"reason": "no score"}"#,
            "8/10",
            "",
        ] {
            assert_eq!(parse_judge_score(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn the_judge_prompt_carries_the_question_the_answer_and_the_steps() {
        let s = store_with("p", 0.5);
        let p = s.get("p").expect("there").clone();
        let prompt = judge_prompt("how do I deploy?", "run cargo build", &[p]);
        assert!(prompt.contains("how do I deploy?"));
        assert!(prompt.contains("run cargo build"));
        assert!(prompt.contains("1. build"));
        assert!(prompt.contains("\"score\""));
    }

    /// A judge that tells good from bad by a marker only the good answers of
    /// the test cases carry.
    struct ScriptedJudge;
    impl crate::llm_enhance::LlmEnhancer for ScriptedJudge {
        fn generate(&self, prompt: &str, _max_tokens: usize) -> Result<String, String> {
            Ok(if prompt.contains("GOOD") {
                r#"{"score": 0.9}"#.to_string()
            } else {
                r#"{"score": 0.1}"#.to_string()
            })
        }
        fn model_name(&self) -> &str {
            "scripted"
        }
    }

    fn marked_cases() -> Vec<JudgeCase> {
        (0..4)
            .map(|i| JudgeCase {
                question: format!("question {i}"),
                steps: vec!["answer it".to_string()],
                good: format!("GOOD answer {i}"),
                bad: format!("bad answer {i}"),
            })
            .collect()
    }

    #[test]
    fn a_judge_that_tells_them_apart_passes_the_audit() {
        let audit = audit_judge(&ScriptedJudge, &marked_cases());
        assert_eq!(
            (audit.cases, audit.good_approved, audit.bad_rejected),
            (4, 4, 4)
        );
        assert!(audit.is_trustworthy(), "{audit:?}");
    }

    #[test]
    fn a_judge_that_approves_everything_fails_the_audit() {
        let yes = crate::llm_enhance::MockLlm::new(r#"{"score": 0.9}"#);
        let audit = audit_judge(&yes, &marked_cases());
        assert_eq!(audit.bad_rejected, 0);
        assert_eq!(audit.mistakes.len(), 4, "one line per bad answer approved");
        assert!(!audit.is_trustworthy());
    }

    #[test]
    fn a_judge_whose_scores_cannot_be_read_fails_the_audit() {
        let mumbles = crate::llm_enhance::MockLlm::new("I would give it a solid eight.");
        let audit = audit_judge(&mumbles, &marked_cases());
        assert_eq!(audit.unreadable, 8);
        assert!(!audit.is_trustworthy());
    }

    #[test]
    fn approving_one_bad_answer_is_enough_to_fail_the_audit() {
        let audit = JudgeAudit {
            cases: 8,
            good_approved: 8,
            bad_rejected: 7,
            unreadable: 0,
            mistakes: vec!["bad answer scored 0.60".to_string()],
        };
        assert!(!audit.is_trustworthy());
        let fine = JudgeAudit {
            bad_rejected: 8,
            good_approved: 6,
            ..audit
        };
        assert!(fine.is_trustworthy(), "three good in four is enough");
    }

    #[test]
    fn the_built_in_judge_cases_each_have_a_different_good_and_bad_answer() {
        let cases = default_judge_cases();
        assert!(cases.len() >= 8);
        for c in &cases {
            assert!(!c.question.is_empty() && !c.steps.is_empty());
            assert_ne!(c.good, c.bad, "{}", c.question);
        }
    }

    #[test]
    fn a_failure_analysis_is_read_from_anywhere_in_the_answer() {
        let a =
            FailureAnalysis::parse("Sure! {\"cause\":\"x\",\"suggestion\":\"y\"} Hope it helps")
                .expect("found");
        assert_eq!((a.cause.as_str(), a.suggestion.as_str()), ("x", "y"));
        assert!(FailureAnalysis::parse("no json here").is_none());
    }

    #[test]
    fn punctuation_does_not_decide_whether_a_procedure_applies() {
        // The trap: "rust?" was not "rust", so the same question matched or
        // not depending on where its words fell in the sentence.
        let s = store_with("p", 0.8);
        let p = s.get("p").expect("there");
        for question in [
            "deploy rust",
            "How do I deploy Rust?",
            "Rust: deploy, please!",
            "(deploy) \"rust\".",
        ] {
            assert_eq!(p.condition_match(question), 1.0, "{question}");
            assert_eq!(s.find_applicable(question, None, 5).len(), 1, "{question}");
        }
        assert_eq!(p.condition_match("deployment of rusty things"), 0.0);
    }

    // ----- V543: what is archived is looked at again -----

    fn fail_at(
        s: &mut ProceduralStore,
        id: &str,
        model: &str,
        at: chrono::DateTime<chrono::Utc>,
    ) -> RecordEffect {
        s.record(
            ProcedureFeedback::new(id, FeedbackOutcome::Failure)
                .with_model(model.to_string())
                .with_timestamp(at),
        )
        .expect("recorded")
    }

    fn succeed(s: &mut ProceduralStore, id: &str, model: &str) -> RecordEffect {
        s.record(ProcedureFeedback::new(id, FeedbackOutcome::Success).with_model(model.to_string()))
            .expect("recorded")
    }

    #[test]
    fn a_success_on_trial_keeps_it_offered_until_the_count_clears_the_floor() {
        let mut s = store_with("p", 0.5);
        // Fifteen failures: one success cannot lift this over the floor.
        for _ in 0..15 {
            fail(&mut s, "p", "m");
        }
        s.restore("p", "m", "the model was updated").expect("there");
        assert_eq!(succeed(&mut s, "p", "m"), RecordEffect::Applied);
        let p = s.get("p").expect("there");
        assert!(p.standing(Some("m")).upper < OFFER_FLOOR, "still under");
        assert!(p.is_on_trial_for(Some("m")) && p.is_offered_for(Some("m")));
        succeed(&mut s, "p", "m");
        succeed(&mut s, "p", "m");
        let p = s.get("p").expect("there");
        assert!(!p.is_on_trial_for(Some("m")), "the trial is over");
        assert!(p.is_offered_for(Some("m")), "and the rule offers it");
        assert!(matches!(
            s.history("p").last().map(|e| &e.event),
            Some(HistoryEvent::TrialPassed { .. })
        ));
    }

    #[test]
    fn a_failure_on_trial_archives_it_again_with_a_new_date() {
        let mut s = store_with("p", 0.5);
        let now = chrono::Utc::now();
        let long_ago = now - chrono::Duration::days(40);
        for _ in 0..7 {
            fail_at(&mut s, "p", "m", long_ago);
        }
        assert_eq!(
            s.revisit_archived(now),
            vec![("p".to_string(), "m".to_string())]
        );
        assert_eq!(fail_at(&mut s, "p", "m", now), RecordEffect::Archived);
        let p = s.get("p").expect("there");
        assert!(!p.is_on_trial_for(Some("m")));
        assert_eq!(p.archived_for["m"].at, now);
        assert!(p.archived_for["m"].reason.starts_with("failed its trial"));
        // The next look is a whole period away from the failed trial.
        assert!(s
            .revisit_archived(now + chrono::Duration::days(29))
            .is_empty());
        assert_eq!(
            s.revisit_archived(now + chrono::Duration::days(30)).len(),
            1
        );
    }

    #[test]
    fn an_archived_procedure_goes_back_on_trial_after_the_period_and_not_before() {
        let mut s = store_with("p", 0.5);
        let now = chrono::Utc::now();
        for _ in 0..7 {
            fail_at(&mut s, "p", "m", now - chrono::Duration::days(10));
        }
        assert!(s.revisit_archived(now).is_empty(), "ten days is not thirty");
        assert!(!s.get("p").expect("there").is_offered_for(Some("m")));

        let later = now + chrono::Duration::days(20);
        assert_eq!(s.revisit_archived(later).len(), 1);
        let p = s.get("p").expect("there");
        assert!(p.is_offered_for(Some("m")) && !p.is_archived_for(Some("m")));
        assert_eq!(p.failure_count, 7, "what it learnt is kept");
        assert_eq!(s.find_applicable("deploy rust", Some("m"), 5).len(), 1);
        assert!(matches!(
            s.history("p").last().map(|e| &e.event),
            Some(HistoryEvent::Trial { .. })
        ));
        assert!(s.revisit_archived(later).is_empty(), "once");
    }

    #[test]
    fn nothing_goes_back_on_trial_when_frozen_or_when_the_period_is_off() {
        let now = chrono::Utc::now();
        let old = now - chrono::Duration::days(400);
        let archived = || {
            let mut s = store_with("p", 0.5);
            for _ in 0..7 {
                fail_at(&mut s, "p", "m", old);
            }
            s
        };
        let mut frozen = archived();
        frozen.set_frozen(true);
        assert!(frozen.revisit_archived(now).is_empty());
        assert!(frozen.get("p").expect("there").is_archived_for(Some("m")));

        let mut off = archived();
        assert_eq!(off.revisit_after_days(), Some(REVISIT_AFTER_DAYS));
        off.set_revisit_after_days(None);
        assert!(off.revisit_archived(now).is_empty());

        let mut short = archived();
        short.set_revisit_after_days(Some(500));
        assert!(short.revisit_archived(now).is_empty());
        short.set_revisit_after_days(Some(400));
        assert_eq!(short.revisit_archived(now).len(), 1);
    }

    #[test]
    fn archiving_by_hand_is_per_model_and_deletes_nothing() {
        let mut s = store_with("p", 0.9);
        assert!(s.archive("p", "m", "wrong for this model").expect("there"));
        assert!(!s.archive("p", "m", "again").expect("there"), "already");
        assert!(s.archive("p", "", "nobody").is_err());
        assert!(s.archive("nope", "m", "x").is_err());
        let p = s.get("p").expect("there");
        assert!(!p.is_offered_for(Some("m")));
        assert!(p.is_offered_for(Some("other")));
        assert_eq!(p.archived_for["m"].reason, "wrong for this model");
        assert!(matches!(
            s.history("p").last().map(|e| &e.event),
            Some(HistoryEvent::Archived { .. })
        ));
    }

    #[test]
    fn accepting_a_proposal_makes_a_new_version_and_keeps_the_old_with_its_outcomes() {
        let mut s = store_with("p", 0.5);
        for _ in 0..7 {
            fail(&mut s, "p", "m");
        }
        let pid = s
            .propose(
                "p",
                vec![" test ".to_string(), String::new(), "build".to_string()],
                "it never ran the tests",
                "a person",
            )
            .expect("proposed");
        assert_eq!(pid, "p.p1");
        let before = s.get("p").expect("there");
        assert_eq!(before.steps, vec!["build"], "a proposal changes nothing");
        assert_eq!(s.proposals(true).len(), 1);

        assert_eq!(s.accept_proposal(&pid).expect("accepted"), 2);
        let p = s.get("p").expect("there");
        assert_eq!(p.version, 2);
        assert_eq!(p.steps, vec!["test", "build"]);
        let old = &p.previous_versions[0];
        assert_eq!((old.version, old.failure_count), (1, 7));
        assert_eq!(old.steps, vec!["build"]);
        assert_eq!(old.outcomes_by_model["m"].failures, 7.0);
        assert_eq!(old.replaced_by, "p.p1");
        // The verdict was about the old steps.
        assert!(p.outcomes_by_model.is_empty() && p.archived_for.is_empty());
        assert_eq!(p.failure_count, 0);
        assert!((p.confidence - 0.5).abs() < 1e-9);
        assert!(p.is_offered_for(Some("m")));
        assert!(s.proposals(true).is_empty());
        assert_eq!(s.proposals(false)[0].1.status, ProposalStatus::Accepted);
        assert!(s.accept_proposal(&pid).is_err(), "already decided");
    }

    #[test]
    fn a_proposal_for_steps_that_were_replaced_cannot_be_accepted() {
        let mut s = store_with("p", 0.5);
        let first = s
            .propose("p", vec!["a".to_string()], "one", "x")
            .expect("proposed");
        let second = s
            .propose("p", vec!["b".to_string()], "two", "x")
            .expect("proposed");
        s.accept_proposal(&first).expect("accepted");
        assert!(s.accept_proposal(&second).is_err(), "written against v1");
        assert_eq!(s.get("p").expect("there").steps, vec!["a"]);
        s.reject_proposal(&second, "stale").expect("rejected");
        assert!(s.reject_proposal(&second, "twice").is_err());
        assert_eq!(s.proposals(false)[1].1.status, ProposalStatus::Rejected);
        assert!(s.accept_proposal("p.p9").is_err());
    }

    #[test]
    fn a_proposal_needs_steps_and_they_must_differ() {
        let mut s = store_with("p", 0.5);
        assert!(s.propose("p", vec!["  ".to_string()], "r", "x").is_err());
        assert!(s.propose("p", vec!["build".to_string()], "r", "x").is_err());
        assert!(s.propose("nope", vec!["a".to_string()], "r", "x").is_err());
        assert!(s.get("p").expect("there").proposals.is_empty());
    }

    #[test]
    fn a_model_proposes_from_the_failures_and_nothing_when_it_cannot() {
        let mut s = store_with("p", 0.5);
        let model = crate::llm_enhance::MockLlm::new(
            "Sure. {\"cause\": \"no tests\", \"steps\": [\"run the tests\", \"build\"]} Done.",
        );
        assert_eq!(
            s.propose_from_failures("p", "ctx", &model, "Ollama/x")
                .expect("ok"),
            None,
            "nothing failed yet: nothing to read"
        );
        fail(&mut s, "p", "m");
        let prompt = s.revision_prompt("p", "ctx").expect("has failures");
        assert!(
            prompt.contains("\"steps\"") && prompt.contains("Step 1"),
            "{prompt}"
        );

        let pid = s
            .propose_from_failures("p", "ctx", &model, "Ollama/x")
            .expect("ok")
            .expect("proposed");
        let (_, proposal) = &s.proposals(true)[0];
        assert_eq!(proposal.id, pid);
        assert_eq!(proposal.steps, vec!["run the tests", "build"]);
        assert_eq!(
            (proposal.by.as_str(), proposal.rationale.as_str()),
            ("Ollama/x", "no tests")
        );
        assert_eq!(
            s.get("p").expect("there").steps,
            vec!["build"],
            "not applied"
        );

        let prose = crate::llm_enhance::MockLlm::new("I would add a test step.");
        assert_eq!(
            s.propose_from_failures("p", "ctx", &prose, "x")
                .expect("ok"),
            None
        );
        let down = crate::llm_enhance::MockLlm::failing();
        assert_eq!(
            s.propose_from_failures("p", "ctx", &down, "x").expect("ok"),
            None
        );
        assert_eq!(s.proposals(false).len(), 1);
        assert!(s.propose_from_failures("nope", "ctx", &model, "x").is_err());
    }

    #[test]
    fn proposed_steps_are_read_only_when_they_are_steps() {
        let (cause, steps) =
            parse_proposed_steps(r#"{"cause":"c","steps":[" a ","",3,"b"]}"#).expect("steps");
        assert_eq!(
            (cause.as_str(), steps),
            ("c", vec!["a".to_string(), "b".to_string()])
        );
        assert!(parse_proposed_steps(r#"{"cause":"c","steps":[]}"#).is_none());
        assert!(parse_proposed_steps(r#"{"cause":"c","steps":"a, b"}"#).is_none());
        assert!(parse_proposed_steps(r#"{"cause":"c"}"#).is_none());
        let many: Vec<String> = (0..21).map(|i| format!("\"s{i}\"")).collect();
        assert!(parse_proposed_steps(&format!("{{\"steps\":[{}]}}", many.join(","))).is_none());
    }

    #[test]
    fn trials_versions_and_proposals_survive_a_save_and_old_files_are_version_one() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("procedures.json");
        let mut s = store_with("p", 0.5);
        s.propose("p", vec!["a".to_string()], "one", "x")
            .expect("proposed");
        s.accept_proposal("p.p1").expect("accepted");
        s.propose("p", vec!["b".to_string()], "two", "x")
            .expect("proposed");
        s.archive("p", "m", "by hand").expect("there");
        s.restore("p", "m", "second thoughts").expect("there");
        s.save_to_file(&file).expect("saved");

        let loaded = ProceduralStore::load_from_file(&file, 10).expect("loaded");
        let p = loaded.get("p").expect("there");
        assert_eq!(p.version, 2);
        assert_eq!(p.previous_versions.len(), 1);
        assert_eq!(p.proposals.len(), 2);
        assert!(p.is_on_trial_for(Some("m")));

        let old = r#"[{"id":"q","name":"q","condition":"deploy rust","steps":["build"]}]"#;
        let mut before = ProceduralStore::new(10);
        before.from_json(old).expect("read");
        let q = before.get("q").expect("there");
        assert_eq!(q.version, 1);
        assert!(q.proposals.is_empty() && q.on_trial_for.is_empty());
    }

    #[test]
    fn the_history_file_is_read_whole_and_says_what_it_could_not_read() {
        let dir = tempfile::tempdir().expect("temp dir");
        let file = dir.path().join("procedures.history.jsonl");
        let mut s = store_with("p", 0.5);
        s.set_history_file(&file);
        for _ in 0..7 {
            fail(&mut s, "p", "m");
        }
        s.restore("p", "m", "look again").expect("there");
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&file)
                .expect("open");
            writeln!(f, "not json").expect("written");
        }
        let (entries, unreadable) = ProceduralStore::read_history_file(&file).expect("read");
        assert_eq!(
            (entries.len(), unreadable),
            (9, 1),
            "7 outcomes, archive, restore"
        );
        assert!(matches!(entries[8].event, HistoryEvent::Restored { .. }));
    }
}
