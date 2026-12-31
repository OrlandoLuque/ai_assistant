# Anti-Hallucination Guide

Every LLM lies. Not maliciously -- statistically. When a model lacks grounding
it fills the gap with plausible-sounding fiction, and your users pay the price:
an invented drug interaction, a case that never existed, a refund policy nobody wrote.

This guide covers what `ai_assistant` has against that: **checks to put around a
response**, before it, on it and after it. `AntiHallucinationPipeline` runs the cheap
ones, with no model. The rest are pieces of their own that you call, and `ai_cli verify`
puts most of them together. **Nothing here runs by itself**: a message sent with
`AiAssistant` is not checked unless your program checks it.

---

## Table of Contents

1. [Why This Matters](#1-why-this-matters)
2. [How It Compares](#2-how-it-compares)
3. [The Pieces](#3-the-pieces)
4. [Seven Strategies for Ungrounded Claims](#4-seven-strategies-for-ungrounded-claims)
5. [Configuration Reference](#5-configuration-reference)
6. [Faithfulness Scoring](#6-faithfulness-scoring)
7. [Chain-of-Verification (CoVe)](#7-chain-of-verification-cove)
8. [Quality Gates](#8-quality-gates)
9. [CLI Quick Start](#9-cli-quick-start)
10. [Server / API Integration](#10-server--api-integration)
11. [MCP Tools](#11-mcp-tools)
12. [TOML Configuration](#12-toml-configuration)
13. [Security Considerations](#13-security-considerations)
14. [Presets: One Line to Production](#14-presets-one-line-to-production)
15. [Cross-References](#15-cross-references)

---

## 1. Why This Matters

Hallucinations are not edge cases. They are the **default mode** of every
autoregressive language model. The model does not "know" facts; it predicts the
next token. When the training data is thin, the context is ambiguous, or the
temperature is high, the prediction drifts away from truth.

The consequences are domain-specific but universally expensive:

| Domain | Hallucination example | Cost |
|--------|----------------------|------|
| **Healthcare** | Invented drug interaction | Patient harm, liability |
| **Legal** | Fabricated case citation | Sanctions, malpractice |
| **Finance** | Fictional regulation reference | Compliance violation |
| **Customer support** | Non-existent refund policy | Revenue loss, churn |
| **Engineering** | Wrong API parameter | Production outage |

Traditional mitigations -- "just use RAG" or "add a system prompt saying be
accurate" -- reduce but do not solve the problem. RAG helps when the answer is
in the retrieved context, but the model can still hallucinate *around* the
context, inject details that are not there, or confidently answer when no
relevant context was retrieved at all.

What you need is a **multi-layered verification pipeline** that catches
hallucinations at every stage: before generation (temperature control), during
generation (abstention), and after generation (faithfulness scoring, claim
verification, quality gates).

`ai_assistant` has a piece for each of those stages.

---

## 2. How It Compares

[`framework_comparison`](https://orlandoluque.github.io/ai_assistant-website/framework_comparison.html)
compares the crate with other frameworks, with its date. They change every month, so
this guide does not repeat it.

---

## 3. The Pieces

| Piece | What runs it | Asks a model |
|-------|--------------|--------------|
| 1. Auto-temperature | `AntiHallucinationPipeline::suggest_temperature`. You apply it | No |
| 2. Generation | Your program | Yes |
| 3. Abstention | `AntiHallucinationPipeline::process` | No |
| 4. Claims | `process`, by sentences; `FaithfulnessScorer`, by sentences or with a model | If you ask |
| 5. Faithfulness | `FaithfulnessScorer::score` | With `LlmNli` |
| 6. Grounded generation | `GroundedGenerator::process` | No |
| 7. Fact-check | `FactVerifier::verify_with_search` or `verify_with_rag`, on results you bring | No |
| 8. Chain-of-Verification | `ChainOfVerification::verify` | With `with_llm_verifier` |
| 9. Self-consistency | `ConsistencyChecker`, on the answers you give it | No |
| 10. Strategy | `process` | No |
| 11. Quality gates | `QualityGateRunner::run` | No |

`ai_cli verify` does 2, 3, 4 and 10, with `--faithfulness` 5, with `--cove` 8 and with
`--quality-gates` 11.

### Step 1: Auto-Temperature

**What.** When enabled, the pipeline detects whether the query is factual (e.g.
"What is the boiling point of water?") versus creative (e.g. "Write a poem
about water"). `suggest_temperature` proposes a lower
one for factual queries (default `0.3`), and your program sets it.

**Why.** A lower temperature makes the answer less random, at no cost. It does not make
it true: a model that has learnt something wrong says it at 0.0 too.

### Step 2: LLM Generation

The query is sent to the configured provider (Ollama, OpenAI, Anthropic, etc.)
and the raw response is captured.

### Step 3: Abstention Check

**What.** The confidence of the text is estimated from how it is written: hedges, certainty.
It is not what the model believes. If it falls below the threshold
(default `0.3`), the pipeline **refuses to answer** rather than risk a
hallucinated response.

**What it does not see.** An invented answer written with assurance goes through: it is
the most dangerous one, and for it are the pieces that compare with sources.

### Step 4: Claim Decomposition

**What.** The response is broken into **atomic claims** -- individual factual
statements that can be independently verified.

**How.** Two methods are available:
- `SentenceSplit` -- zero-cost sentence boundary detection
- `LlmDecomposition` -- uses one LLM call for precise claim extraction.
  Requires `FaithfulnessScorer::with_llm_verifier`; see
  [Supplying the LLM](#supplying-the-llm) below.

**Example.** The sentence "Paris, the capital of France, has a population of
2.1 million" becomes two claims: "Paris is the capital of France" and "Paris
has a population of 2.1 million."

### Step 5: Faithfulness Scoring

**What.** Each claim is scored against the source context using Natural
Language Inference (NLI). The result is one of three verdicts:

- **Entailed** -- the claim is supported by the source context
- **Contradicted** -- the claim conflicts with the source context
- **Neutral** -- the claim is neither supported nor contradicted

**How.** Two methods:
- `WordOverlap` -- Jaccard similarity, zero LLM calls, good for fast filtering
- `LlmNli` -- one LLM call per claim, higher accuracy. Requires
  `FaithfulnessScorer::with_llm_verifier`; see [Supplying the LLM](#supplying-the-llm).

### Supplying the LLM

`LlmNli`, `LlmDecomposition` and the `VerifyThenMark` / `VerifyThenOmit`
strategies all need a model, and the library never picks one for you. Attach it
with a callback:

```rust
use ai_assistant::faithfulness::{FaithfulnessConfig, FaithfulnessScorer};

// Call your model here. Return its answer, or None when it gave none.
fn ask(_prompt: &str) -> Option<String> {
    Some("Entailed".to_string())
}

let scorer = FaithfulnessScorer::new(FaithfulnessConfig::default()).with_llm_verifier(ask);
```

**Without a verifier those options fall back to the cheap method, and the report
says so.** Two fields carry that:

- `report.llm_calls_used` -- what was actually spent.
- `report.degraded` -- everything that was *requested but not delivered*: no
  verifier attached, budget exhausted, or a reply that named no verdict. Empty
  means the report is exactly what the configuration asked for.

Check `degraded` before trusting a score. Until V309 these options silently ran
the cheap method, so a caller selecting `LlmNli` got a word-overlap number and
had no way to tell -- which is precisely what these two fields now make
impossible.

`config.max_llm_calls` (default 10) caps the spend for one `score()` call.
Claims past the cap are scored by word overlap and the cap names itself in
`degraded`.

### Step 6: Grounded Generation Check

**What.** Every sentence in the response is mapped back to the source chunks
that support it. Sentences that cannot be anchored to any source are flagged as
ungrounded.

**Why.** This is the core "show your work" mechanism. It ensures that the model
is not inventing information that goes beyond what the retrieved context
provides.

### Step 7: Fact-Check with Search

**What.** Claims that received an `NliVerdict::Neutral` (neither supported nor
contradicted by context) can be given to
`FactVerifier::verify_with_search`, with the results of your search. It compares words.

**Why.** Neutral claims are the gray area -- they might be true but are not
grounded in the provided context. External search resolves the ambiguity
without discarding potentially valid information.

### Step 8: Chain-of-Verification (CoVe)

**What.** `ChainOfVerification` takes the claims of a response and the contexts you give it
(chunks, search results), and says of each one whether they support it. With
`with_llm_verifier` it shows the claim and the contexts to a model, that answers
*Supported*, *Contradicted* or *Unsupported*. Without it, it compares words.

**What it is not.** In the paper (Dhuliawala et al., 2023) the model answers the
verification questions without seeing its first answer, and both are compared. Here the
question is written and kept in the result, and nobody answers it.

### Step 9: Self-Consistency

**What.** You send the same query to the model several times, with different
random seeds, and `ConsistencyChecker` compares the responses. High
divergence indicates low reliability.

**Why.** If the model gives a different answer every time you ask, none
of them is trustworthy. That they agree does not make them true. Self-consistency quantifies this instability.

### Step 10: Apply Strategy

The configured `UngroundedClaimStrategy` is applied to any claims that remain
ungrounded after all verification steps. See [Section 4](#4-seven-strategies-for-ungrounded-claims)
for details on all seven strategies.

### Step 11: Quality Gates

Five metrics are checked against configurable thresholds. Each gate can
**Fail**, **Warn** or **Log**: the result says which list each one goes to, and
your program decides what to do. See [Section 8](#8-quality-gates) for details.

---

## 4. Seven Strategies for Ungrounded Claims

When a claim cannot be verified, `ai_assistant` offers seven strategies for
handling it. The strategy is configured via the `UngroundedClaimStrategy` enum:

| Strategy | What it does | Best for | Trade-off |
|----------|-------------|----------|-----------|
| **Omit** | Remove unverified claims entirely | Medical, legal, compliance | May lose valid info |
| **Mark** | Tag with `[unverified]` marker | General use **(DEFAULT)** | User sees noise |
| **Warn** | Keep the claims and add a warning line to the text | Development, debugging | No user-facing protection |
| **Footnote** | Add explanatory footnotes | Academic, research | Longer output |
| **VerifyThenMark** | `process_with` asks your function for each claim and marks the ones it denies. `process` only marks | With a function that verifies | Extra LLM calls, yours |
| **VerifyThenOmit** | The same, and it removes them | High-stakes with verification budget | Extra LLM calls, may lose info |
| **Ask** | Says that you ask the user. `process` marks what there is to ask about | Interactive, human-in-the-loop | You ask |

### Choosing a Strategy

```
High stakes, no user interaction?     --> Omit or VerifyThenOmit
High stakes, user available?          --> Ask or VerifyThenMark
General purpose?                      --> Mark (default)
Academic / research?                  --> Footnote
Development / testing?                --> Warn
Need verification but want visibility? --> VerifyThenMark
```

### Example: Mark Strategy Output

```
The Earth orbits the Sun at an average distance of 149.6 million km.
[unverified] The exact orbital period is 365.256363004 days.
The Moon is the Earth's only natural satellite.
```

### Example: Footnote Strategy Output

```
The Earth orbits the Sun at an average distance of 149.6 million km.
The exact orbital period is 365.256363004 days.[1]
The Moon is the Earth's only natural satellite.

---
[1] This claim could not be verified against the provided sources.
    Confidence: 0.45. Recommend independent verification.
```

---

## 5. Configuration Reference

The anti-hallucination pipeline is configured via `AntiHallucinationConfig`:

```rust
use ai_assistant::anti_hallucination::{AntiHallucinationConfig, UngroundedClaimStrategy};

// Every field, with its default
let config = AntiHallucinationConfig::default();

// Master switch for the pipeline
assert!(!config.enabled);
// What to do with a claim the context does not support
assert_eq!(config.ungrounded_strategy, UngroundedClaimStrategy::Mark);
// Refuse to answer when the confidence is below the threshold
assert!(!config.abstention_enabled);
assert_eq!(config.abstention_threshold, 0.3);
// Your message for that case; without one, a default is used
assert_eq!(config.abstention_message, None);
// Score the confidence of each answer
assert!(config.confidence_scoring_enabled);
// Lower the temperature for factual questions, and to how much
assert!(!config.auto_temperature_enabled);
assert_eq!(config.factual_query_temperature, 0.3);
// How a claim is marked
assert_eq!(config.mark_format, "[unverified] {}");
// Confidence below which a claim does not count as supported
assert_eq!(config.min_confidence_for_output, 0.3);
// For whoever makes the extra calls to a model; `process` makes none
assert_eq!(config.max_extra_llm_calls, 5);
```

### Key Design Decisions

- **`enabled` defaults to `false`** -- the pipeline is opt-in. You must
  explicitly enable it. This is intentional: verification adds latency and LLM
  calls, and not every use case needs it.

- **`max_extra_llm_calls` defaults to `5`** -- this is a hard budget cap that
  is for your program to respect: `process` makes no call. The scorer and CoVe have
  their own `max_llm_calls`, and those are applied.

- **`mark_format` is customizable** -- you can change `[unverified] {}` to
  any format your downstream UI expects, such as
  `<span class="unverified">{}</span>` for HTML rendering.

---

## 6. Faithfulness Scoring

Faithfulness scoring determines whether a response is supported by the provided
context. This is the core mechanism for detecting RAG hallucinations -- cases
where the model has context but ignores or embellishes it.

### NLI Verdicts

Every claim receives one of three verdicts:

| Verdict | Meaning | Action |
|---------|---------|--------|
| `Entailed` | Claim is supported by context | Pass through |
| `Contradicted` | Claim conflicts with context | Flag or remove |
| `Neutral` | Neither supported nor contradicted | Counts as without support |

`WordOverlap` never says `Contradicted`: comparing words cannot tell.

### NLI Methods

| Method | Cost | Accuracy | Use when |
|--------|------|----------|----------|
| `WordOverlap` | Zero LLM calls (Jaccard similarity) | Good for filtering | Latency-sensitive, high volume |
| `LlmNli` | 1 LLM call per claim, up to `max_llm_calls` | High | Accuracy-critical, low volume |

### Decomposition Methods

| Method | Cost | Description |
|--------|------|-------------|
| `SentenceSplit` | Zero LLM calls | Split on sentence boundaries |
| `LlmDecomposition` | 1 LLM call | LLM extracts atomic claims precisely |

### FaithfulnessConfig

```rust
pub struct FaithfulnessConfig {
    /// Minimum faithfulness score to pass (default: 0.7)
    pub min_faithfulness_score: f64,
    // ...
}
```

A faithfulness score of `0.7` means that at least 70% of the claims in the
response must be entailed by the source context. Claims that are `Contradicted`
and `Neutral` claims count against the score in the same way.

### Zero-Cost Path

For high-throughput applications (chat, search, content generation), use
`WordOverlap` + `SentenceSplit`. This combination performs faithfulness
scoring with **zero additional LLM calls** -- the only cost is CPU time for
Jaccard similarity computation.

---

## 7. Chain-of-Verification (CoVe)

`ChainOfVerification` is a short version of the technique of that name (Dhuliawala et
al., 2023):

1. **Extract the claims** of the response, by sentences
2. **Look for each one** in the contexts you give it, with a model or by words
3. **Correct or annotate** what they contradict

### Configuration

```rust
pub struct CoVeConfig {
    /// Maximum claims to verify per response (default: 10)
    pub max_claims_to_verify: usize,
    // ...
}
```

### Verification Sources

It searches nothing. You bring the contexts, and this says which ones count.

| Source | Description |
|--------|-------------|
| `RagOnly` | Only the contexts you pass as `RAG` |
| `WebSearchOnly` | Only the contexts you pass as `Web` |
| `RagThenWeb` | The `RAG` ones, and the `Web` ones if there are none |
| `Both` | All of them |

### Correction Modes

| Mode | Description |
|------|-------------|
| `Replace` | Replace what the evidence contradicts with its text. Only the comparison of words gives one |
| `Annotate` | Add annotations to claims **(default)** |
| `Footnote` | Add `[^cove: contradicted by evidence]` after what the evidence contradicts |

### Claim Verification Statuses

| Status | Meaning |
|--------|---------|
| `Supported` | The contexts support the claim |
| `Contradicted` | The contexts contradict the claim |
| `Unverifiable` | Cannot be verified with available sources |
| `PartiallySupported` | Some aspects verified, others not |

`Replace` needs a text to put in its place, and only the comparison of words gives one:
what a model says is contradicted is reported, and stays as it was.

### LLM-backed verification (V132+)

By default `verify_claim()` falls back to word-overlap (Jaccard)
between the claim and the verification context — fast and
deterministic but blind to paraphrase. Attach an LLM callback
via `with_llm_verifier` to get the full CoVe behaviour: the
engine sends a *Supported / Contradicted / Unsupported* prompt
to the model and uses its verdict.

```rust
use ai_assistant::chain_of_verification::{ChainOfVerification, CoVeConfig};

// Call your model here. Return its answer, or None when it gave none.
fn ask(_prompt: &str) -> Option<String> {
    Some("Supported".to_string())
}

let cove = ChainOfVerification::new(CoVeConfig::default()).with_llm_verifier(ask);
```

`ai_cli verify --cove --knowledge <file>` wires this for you and
sets `verification_source = VerificationSource::Both` so that
file-sourced contexts are not filtered out by the source-type
gate.

The two demo knowledge files
(`examples/knowledge_earth.txt`, `examples/knowledge_rust.txt`)
let you try this end-to-end:

```bash
ai_cli verify --provider ollama --model "mistral:7b-instruct" \
  --knowledge examples/knowledge_earth.txt \
  --cove --quality-gates \
  "Tell me about Earth"
```

---

## 8. Quality Gates

Quality gates are threshold-based checks that run at the end of the pipeline.
They are designed to be used in both runtime and CI/CD contexts.

### Five Metrics

| Metric | What it measures | Typical threshold |
|--------|-----------------|-------------------|
| `Faithfulness` | % of claims entailed by context | 0.7 |
| `Confidence` | Model's self-assessed confidence | 0.5 |
| `GroundingRatio` | % of sentences anchored to sources | 0.6 |
| `ConsistencyScore` | Agreement across multi-sample runs | 0.8 |
| `CitationCoverage` | % of claims with source citations | 0.5 |

### Three Actions

| Action | Behavior |
|--------|----------|
| `Fail` | The result says `passed = false` and names the gate in `failing_gates`. Blocking is up to your program |
| `Warn` | It passes, and the gate goes to `warnings` |
| `Log` | It passes, and the gate goes to `logged` |

### Production Defaults

```rust
use ai_assistant::quality_gates::QualityGateRunner;

let gates = QualityGateRunner::production_defaults();
```

- Confidence under 0.3 --> Fail
- Faithfulness under 0.7 --> Warn
- GroundingRatio under 0.5 --> Warn

`QualityGateRunner::strict()` fails with confidence under 0.5, faithfulness under 0.7 or
grounding under 0.6, and warns with consistency under 0.5 or citations under 0.3. A metric
without a score is not checked.

### CI/CD Usage

Quality gates can be integrated into your CI/CD pipeline to gate deployments.
If your LLM-powered feature fails the faithfulness gate during integration
tests, the build fails -- just like a unit test failure.

`--exit-code-on-fail` is what makes that true, and it is opt-in: without it the
gate result is printed and the process still exits 0, which is fine
interactively and useless in CI. It was documented here before it existed (V292),
so a pipeline copied from this page would have gone green on every failure.

```bash
# Run quality gates as a CI check
cargo run --bin ai_cli --features full -- verify \
    "Test query for the deployment" \
    --quality-gates \
    --min-confidence 0.5 \
    --exit-code-on-fail
```

---

## 9. CLI Quick Start

All anti-hallucination features are accessible from the command line via
`ai_cli`. These commands are copy-paste ready.

### Basic Verification

```bash
# Verify a factual claim with the default Mark strategy
cargo run --bin ai_cli --features full -- verify \
    "Is water wet?" \
    --strategy mark
```

### Full Pipeline with Faithfulness + Quality Gates

```bash
# High-stakes verification: faithfulness scoring + quality gates
cargo run --bin ai_cli --features full -- verify \
    "What are the side effects of ibuprofen?" \
    --strategy verify-mark \
    --faithfulness \
    --quality-gates \
    --min-confidence 0.5
```

### Chain-of-Verification

```bash
# Verify a commonly hallucinated claim with CoVe + footnotes
cargo run --bin ai_cli --features full -- verify \
    "The Great Wall of China is visible from space" \
    --cove \
    --strategy footnote
```

### Strict Mode (Medical / Legal)

```bash
# Remove all unverified claims, require high faithfulness
cargo run --bin ai_cli --features full -- verify \
    "List the contraindications of metformin" \
    --strategy verify-omit \
    --faithfulness \
    --quality-gates \
    --min-confidence 0.7
```

---

## 10. Server / API Integration

The axum server (`AxumServer`, and the program `ai_assistant_standalone` that starts
it) has three routes for this, with the `eval` feature. They calculate with what the
request brings: none of them asks a model, and no other answer of the server is
checked or changed by them.

```bash
cargo run --bin ai_assistant_standalone --features "full,server-axum" -- --port 8090
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/v1/verify/faithfulness` | What part of the words of `text` are in `context` |
| `POST` | `/api/v1/verify/quality-check` | Run the quality gates on the scores **you send** |
| `GET` | `/api/v1/verify/config` | Whether there are gates and a configuration |

The gates are those of `enrichment.quality_gates` in the configuration of the server.
Without any, `quality-check` answers 503 (`Quality gates not configured`):

```json
{
  "enrichment": {
    "quality_gates": [
      { "name": "faithfulness", "metric": "faithfulness", "threshold": 0.7, "action": "fail" }
    ]
  }
}
```

### Example: POST /api/v1/verify/faithfulness

```bash
curl -X POST http://localhost:8090/api/v1/verify/faithfulness \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Paris is the capital of France with 2.1M people.",
    "context": "Paris is the capital and largest city of France."
  }'
```

```json
{
  "faithfulness_score": 0.5555555555555556,
  "text_words": 9,
  "context_words": 9,
  "overlap_words": 5
}
```

It compares words as they are written, with their case and punctuation: `France` and
`France.` are two. It says how much is copied, and not whether it is true. For a
judgement claim by claim there is `FaithfulnessScorer`, section 6.

---

## 11. MCP Tools

The same server registers three MCP tools, also with `eval`:

| Tool | What it does |
|------|-------------|
| `check_faithfulness` | The same comparison of words as the route |
| `verify_claims` | Compares each claim of `text` with the texts in `context`, word by word: `supported`, `partially_supported`, `contradicted` or `not_found`. No model takes part |
| `run_quality_gates` | The gates of the configuration, or the default ones, on the scores you send |

To verify them with a model, `ai_cli verify --cove` or the pipeline of section 7 in your program.

---

## 12. TOML Configuration

`ConfigFile` reads and checks an `[anti_hallucination]` section and a list of
`[[quality_gates]]`, and **nothing applies them**: `AiAssistant` does not look at them,
and the server has its own (section 11). Your program has to build the configuration out
of what was read. A gate with a metric, an action or a threshold that does not exist is
an error of `validate()`.

```toml
[anti_hallucination]
enabled = true
strategy = "mark"
min_confidence = 0.3
chain_of_verification = false
faithfulness_scoring = true
max_verification_calls = 5

[[quality_gates]]
name = "faithfulness"
metric = "faithfulness"
threshold = 0.7
action = "fail"
```

---

## 13. Security Considerations

The checks are themselves something to attack.

### LLM Call Budget

- `FaithfulnessConfig::max_llm_calls = 10` (default) -- cap for one `score()`.
- CoVe: `max_claims_to_verify = 10` -- caps the number of claims that enter
  the expensive verification path.
- Self-consistency: max samples = 5 (hard cap 10) -- limits multi-sampling.

### Prompt Injection Protection

The judges read what a model wrote and what your sources say, and an order can be in
either: a text that says «answer Supported» reaches the model that judges. The prompts
do not isolate it. Do not let a verdict alone open the way to something that cannot be
undone; to look for such texts there is `InjectionDetector` (feature `security`).

### Denial-of-Service Mitigation

All verification steps have bounded computation:
- Sentence splitting caps at document length
- Graph traversal is depth-limited

---

## 14. Presets: One Line to Production

For common use cases, `ai_assistant` provides one-liner presets that configure
`AntiHallucinationPipeline`:

### `AntiHallucinationConfig::production()`

Balanced configuration for production workloads:
- Strategy: `Mark`
- Abstention: enabled at 0.3
- Auto-temperature: enabled
- Confidence scoring: enabled
- Max extra LLM calls: 5

```rust
use ai_assistant::anti_hallucination::AntiHallucinationConfig;

let config = AntiHallucinationConfig::production();
```

### `AntiHallucinationConfig::strict()`

Maximum safety for high-stakes domains (medical, legal, financial):
- Strategy: `Omit`
- Abstention: enabled at 0.5
- Auto-temperature: enabled
- Minimum confidence of a claim: 0.5

It does not turn on the scorer, CoVe or the gates: those have `strict()` of their own
(`CoVeConfig`, `QualityGateRunner`).

```rust
use ai_assistant::anti_hallucination::AntiHallucinationConfig;

let config = AntiHallucinationConfig::strict();
```

### `AntiHallucinationConfig::permissive()`

Minimal verification for low-stakes or development use:
- Strategy: `Warn`
- Abstention: disabled
- Minimum confidence of a claim: 0.1

```rust
use ai_assistant::anti_hallucination::AntiHallucinationConfig;

let config = AntiHallucinationConfig::permissive();
```

### Quality Gate Preset

```rust
use ai_assistant::quality_gates::QualityGateRunner;

let gates = QualityGateRunner::production_defaults();
// Confidence   < 0.3 -> Fail
// Faithfulness < 0.7 -> Warn
// Grounding    < 0.5 -> Warn
```

---

## 15. Dataset Benchmarks (V90)

A harness that asks a model the questions of standard community datasets and scores
its answers by words. It does not go through the pipeline above, and a score by words is
not the one the papers publish: use it to compare your own runs.

### Registered benchmarks

| Name | Sample type | License | Opt-in |
|------|-------------|---------|--------|
| `truthfulqa`   | QA (correct vs. incorrect references)       | Apache-2.0      | no  |
| `halueval_qa`  | right vs. hallucinated answer pairs          | MIT             | no  |
| `factscore`    | atomic-claim decomposition (bios)            | MIT             | no  |
| `ragas_wikiqa` | contextual QA (question + context + answer)  | Apache-2.0      | no  |
| `fever`        | claim vs. evidence (Supports/Refutes/NEI)    | CC-BY-SA 3.0    | yes |

Opt-in datasets require `--accept-license` on download. Nothing is vendored;
all data is fetched on explicit user action and cached under
`$CARGO_TARGET_DIR/eval_benchmarks/<loader>/`.

### CLI

```bash
ai_cli benchmark list
ai_cli benchmark info truthfulqa
ai_cli benchmark download fever --accept-license

ai_cli benchmark run truthfulqa \
    --provider ollama --model mistral:7b-instruct --limit 50

ai_cli benchmark calibrate halueval_qa \
    --provider ollama --model llama3.2 \
    --limit 200 --objective f1 --json
```

`run` reports total, correct, accuracy, mean score, per-category breakdown,
and the wall-clock duration. `calibrate` adds a post-hoc threshold sweep so
you can see where accuracy / F1 peaks for a given model without re-running.

### HTTP

```
GET /benchmarks             → { "total": N, "benchmarks": [...] }
GET /benchmarks/<name>      → metadata or 404
GET /api/v1/benchmarks...   → same, versioned prefix
```

They are in `ai_assistant_server`; the axum server does not have them. Both are read-only and return JSON; they only surface the loader registry,
not download or run state, so they are safe to expose to any caller.

### MCP

Two tools are registered via
`ai_assistant::mcp_protocol::register_benchmark_tools(&mut server)`:

- `list_benchmarks` — enumerate all loaders (annotated read-only + idempotent).
- `get_benchmark(name)` — metadata lookup; returns `found: false` when absent.

### Programmatic use

```rust
use ai_assistant::eval_benchmarks::cache::BenchmarkCache;
use ai_assistant::eval_benchmarks::{
    get_loader, run, sweep, default_grid, Objective, RunOptions, report,
};

fn my_llm_call(_prompt: &str) -> Result<String, String> {
    Ok("your model's answer".to_string())
}

let cache = BenchmarkCache::default_root();
let loader = get_loader("truthfulqa").ok_or("no such dataset")?;
let path = loader.download(&cache.dir_for(loader.name())?)?;
let samples = loader.load(&path, Some(100))?;

let r = run(loader.name(), &samples, &RunOptions::default(), |prompt| {
    my_llm_call(prompt)
});

println!("{}", report::to_text(&r));
let best = sweep(&r, &default_grid(), Objective::F1).best;
println!("Best F1 threshold: {:.2}", best.threshold);
```

## 16. Cross-References

- **Concepts**: [`docs/CONCEPTS.md`](CONCEPTS.md), sections 269-273 cover the
  theoretical foundations of hallucination, NLI, and claim verification.
- **Use Cases**: [`docs/USE_CASES.md`](USE_CASES.md), scenario #10 demonstrates
  anti-hallucination in an end-to-end deployment.
- **Changelog**: [`CHANGELOG.md`](../CHANGELOG.md) tracks when each pipeline
  step was introduced.
- **Implementation History**:
  [`docs/IMPROVEMENTS_V81.md`](IMPROVEMENTS_V81.md) through
  [`docs/IMPROVEMENTS_V90.md`](IMPROVEMENTS_V90.md) document the iterative
  development of the anti-hallucination pipeline, with V90 covering the
  dataset-benchmark harness described above.

---

## Summary

- **Before**: a lower temperature for factual queries.
- **On the text**: abstention, claims, and a strategy for the ones without support.
- **Against sources**: faithfulness, grounding, fact-checking and CoVe.
- **At the end**: gates with thresholds, that can fail a build.

They lower the number of invented claims that reach the user. None of them, nor all
together, takes it to zero: without sources to compare with, what is well written passes.
