# Academic Research Guide

## Why This Matters

Searching for academic papers is tedious. You open arXiv, Semantic Scholar,
PubMed, OpenAlex and Crossref in separate tabs. You copy-paste titles into a spreadsheet. You manually
cross-reference citations. You format BibTeX by hand, fixing broken entries one
by one. And when you finally ask an LLM to summarize the literature, you have
no way to know whether it invented a citation that does not exist.

`ai_assistant` removes some of that. One command searches up to five academic APIs,
deduplicates by DOI, assembles a review from the metadata and abstracts it found and
exports BibTeX -- with no model involved at any step. Verifying claims against the source
papers is a separate command (`ai_cli verify`) that does use a model; the two are
not chained automatically today.

---

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [Feature Flag and Configuration](#2-feature-flag-and-configuration)
3. [Academic Search Providers](#3-academic-search-providers)
4. [The AcademicPaper Data Model](#4-the-academicpaper-data-model)
5. [CLI Commands](#5-cli-commands)
6. [Literature Review Pipeline](#6-literature-review-pipeline)
7. [BibTeX Support](#7-bibtex-support)
8. [Paper Metadata Extraction](#8-paper-metadata-extraction)
9. [Anti-Hallucination Integration](#9-anti-hallucination-integration)
10. [Research Agent Roles](#10-research-agent-roles)
11. [Server and API Integration](#11-server-and-api-integration)
12. [MCP Tools](#12-mcp-tools)
13. [Security](#13-security)
14. [Compared With LangChain and LlamaIndex](#14-compared-with-langchain-and-llamaindex)
15. [Cross-References](#15-cross-references)

---

## 1. Quick Start

**What**: Search academic papers and generate a literature review in one command.

**Why**: A researcher preparing a related-work section should not have to
manually query five different APIs, deduplicate results, and format references.

**How**:

```bash
# Search across providers
cargo run --bin ai_cli --features "full" -- research \
    "transformer attention mechanisms" \
    --providers arxiv,scholar,pubmed,openalex,crossref \
    --max-results 20

# Generate a literature review, Markdown plus BibTeX
cargo run --bin ai_cli --features "full" -- research review \
    "reinforcement learning from human feedback" \
    --mode systematic \
    --out review.md \
    --bibtex

# Or index what you found and ask it afterwards
cargo run --bin ai_cli --features "full" -- research \
    "reinforcement learning from human feedback" --index papers.db
cargo run --bin ai_cli --features "full" -- research ask \
    "which of them evaluate on human preferences?" --index papers.db
```

The review command searches, deduplicates by DOI, groups the papers and writes a
structured Markdown document with a BibTeX bibliography. **No model is involved**,
so it runs on a machine with no local LLM and no API key.

To *verify* claims against sources — faithfulness scoring, CoVe, quality gates —
use `ai_cli verify`, which is a separate command and does need a model. See
[GUIDE_ANTI_HALLUCINATION.md](GUIDE_ANTI_HALLUCINATION.md).

---

## 2. Feature Flag and Configuration

**What**: The `research` feature flag gates all academic search functionality.
It is included in the `full` meta-feature.

**Why**: Not every user needs academic search. Feature flags keep compile times
fast and binary sizes small for users who only need chat or RAG.

**How**:

In `Cargo.toml`:

```toml
[dependencies]
ai_assistant = { git = "https://github.com/OrlandoLuque/ai_assistant", features = ["research"] }
# Or everything in `full`, which includes it:
# ai_assistant = { git = "https://github.com/OrlandoLuque/ai_assistant", features = ["full"] }
```

All research types are gated with `#[cfg(feature = "research")]`.

### Configuration file

`ai_cli research` and `ai_cli research review` take the `[research]` section of the file
given with `--config`. What the command line says goes first:

```toml
[research]
default_providers = ["arxiv", "semantic_scholar", "pubmed"]
default_max_results = 10
default_bibliography_format = "apa"   # bibtex, apa, mla, chicago, ieee
```

`semantic_scholar_api_key` and `ncbi_api_key` can go there too. In Rust,
`ConfigFile::load(path)?.research.provider("pubmed")` gives the provider with its key. A
provider or a format that does not exist is an error of the file. The MCP tools do not read
this section.

Without them, API keys come from environment variables, or from `with_api_key` in Rust:

```bash
export SEMANTIC_SCHOLAR_API_KEY="your-key-here"
export NCBI_API_KEY="your-key-here"
```

---

## 3. Academic Search Providers

**What**: Five academic search providers, all implementing the
`AcademicSearchProvider` trait and all returning the same `AcademicPaper`.

**Why**: No single database covers all of science. arXiv dominates computer
science preprints, PubMed covers biomedical literature, and Semantic Scholar
adds the citations between papers. OpenAlex is the
general one -- ~250M works across every discipline -- and Crossref is the DOI
registry itself. Querying them from a unified interface eliminates the
"tab-switching" problem.

**How**:

| Provider | API | Auth | Rate Limit | Best For |
|----------|-----|------|------------|----------|
| **arXiv** | Atom/XML | None | It asks for 3s between requests | CS, Physics, Math preprints |
| **Semantic Scholar** | REST/JSON | Optional API key | 100 req/5min (free), 1/s with key | CS papers with citation graph |
| **PubMed** | E-utilities XML | Optional API key | 3 req/s (10 with key) | Biomedical, life sciences |
| **OpenAlex** | REST/JSON | Contact address (polite pool) | 100k/day, 10/s | Everything -- ~250M works, all disciplines |
| **Crossref** | REST/JSON | Contact address (polite pool) | Unmetered in the polite pool | Authoritative metadata for any DOI |

### Provider Selection

```bash
# Search only arXiv (no API key needed)
cargo run --bin ai_cli --features "full,research" -- research \
    "diffusion models image generation" \
    --providers arxiv

# Search only PubMed for biomedical topics
cargo run --bin ai_cli --features "full,research" -- research \
    "CRISPR gene editing" \
    --providers pubmed \
    --max-results 10

# Search all available providers
cargo run --bin ai_cli --features "full" -- research \
    "large language models safety alignment" \
    --providers arxiv,scholar,pubmed,openalex,crossref \
    --max-results 20
```

### API Keys

- **arXiv**: No key required.
- **Semantic Scholar**: Works without a key (100 requests per 5 minutes). With
  `SEMANTIC_SCHOLAR_API_KEY`, rate limit improves to 1 request per second with
  higher quotas.
- **PubMed**: Works without a key (3 requests per second). With `NCBI_API_KEY`,
  rate limit increases to 10 requests per second.
- **OpenAlex / Crossref**: no key, but `OPENALEX_MAILTO` and `CROSSREF_MAILTO`
  put requests in the *polite pool*. That is a much higher quota, not a courtesy.

The limits in the table are theirs. The library does not space its requests: if you
search in a loop, put the pauses yourself.

A 429 or 503 from any of them is retried up to three times with exponential backoff honouring the
server's `Retry-After` header, and if it keeps failing the error says **rate
limited** rather than "network error" -- the distinction between "you are going
too fast" and "there is no route to the host". In a review, a provider that fails is only
missing from the result: `search_all` does not say which one.

---

## 4. The AcademicPaper Data Model

**What**: The `AcademicPaper` struct is the unified representation of a paper
regardless of which provider returned it.

**Why**: arXiv returns Atom/XML, Semantic Scholar returns JSON, PubMed returns
E-utilities XML. The `AcademicPaper` struct normalizes all of these into one
consistent type with optional fields for data that not every provider supplies.

**How**:

```rust
use ai_assistant::academic_search::{AcademicPaper, AcademicSource};

let mut paper = AcademicPaper::new("1706.03762", "Attention Is All You Need", AcademicSource::Arxiv);
// What the provider gives; the rest stays empty
paper.year = Some(2017);
paper.pdf_url = Some("https://arxiv.org/pdf/1706.03762".to_string());

println!("{}: {} author(s)", paper.id, paper.authors.len());
println!("abstract: {:?}", paper.abstract_text);
println!("venue: {:?}, doi: {:?}, url: {:?}", paper.venue, paper.doi, paper.url);
println!("cited {:?} times", paper.citation_count);
println!("fields: {:?}, keywords: {:?}", paper.fields_of_study, paper.keywords);
println!("from {:?}, other ids: {:?}", paper.source, paper.external_ids);
println!("{}", paper.citation_string());
```

Key design decisions:

- **`citation_count`** is `Option<u32>` because arXiv does not provide citation
  counts, while Semantic Scholar does. This lets the pipeline sort by citation
  impact when available without panicking when it is not.
- **`external_ids`** is a `HashMap<String, String>` that holds cross-references
  like `{"arxiv": "2301.12345", "doi": "10.1234/foo"}`. This enables
  deduplication across providers.
- **`source`** tracks which `AcademicSource` (arXiv, SemanticScholar, PubMed)
  returned this paper, so provenance is always known.

---

## 5. CLI Commands

**What**: The `ai_cli` binary exposes the `research` subcommand for all
academic search and literature review operations.

**Why**: Researchers and developers should be able to search papers, generate
reviews, and export BibTeX without writing Rust code. The CLI makes the entire
pipeline accessible from a terminal.

**How**:

### Basic Search

```bash
cargo run --bin ai_cli --features "full" -- research \
    "transformer attention mechanisms" \
    --providers arxiv,scholar,pubmed,openalex,crossref \
    --max-results 20
```

Up to 20 results per provider, printed as one list per provider, so a paper found by
two of them appears twice. `--index`, the review and `AcademicSearchEngine::search_all`
do deduplicate by DOI. Without `--providers` it asks arXiv and Semantic Scholar.

With `--bibtex` the headings and the counts go to the same output as the entries. BibTeX
ignores text outside the entries; if another tool complains, delete those lines. Year filtering is available through the Rust API
(`AcademicSearchConfig::year_range`, applied server-side by OpenAlex and
Crossref) but is not exposed as a CLI flag.

### Literature Review with BibTeX

```bash
cargo run --bin ai_cli --features "full" -- research review \
    "RLHF reinforcement learning" \
    --mode systematic \
    --out review.md --bibtex
```

Search, group, structure, and a BibTeX bibliography. `review` is a subcommand,
dispatched before the flag loop — which matters, because that loop treats any
non-flag word as part of the query and would otherwise search for the phrase
"review RLHF reinforcement learning".

### Single-Provider Search

```bash
cargo run --bin ai_cli --features "full" -- research \
    "CRISPR gene editing" \
    --providers pubmed \
    --max-results 10
```

### Index the Results and Ask Them

```bash
cargo run --bin ai_cli --features "full" -- research \
    "reinforcement learning from human feedback" \
    --providers openalex --index papers.db

cargo run --bin ai_cli --features "full" -- research ask \
    "which of them evaluate on human preferences?" \
    --index papers.db --top-k 5
```

Papers are keyed by DOI, so re-running the search re-indexes nothing and the same
paper found through two providers is filed once.

### Verifying Claims Against Sources

That is `ai_cli verify`, a different command with its own flags
(`--faithfulness`, `--cove`, `--quality-gates`), and unlike everything above it
does need a model. See
[Section 9: Anti-Hallucination Integration](#9-anti-hallucination-integration).

---

## 6. Literature Review Pipeline

**What**: An automated pipeline that takes a research query and produces a
structured literature review with proper citations.

**Why**: Finding the papers, reading what they are about and formatting the citations
takes time. This leaves you a first document with that done. Writing the review is
still yours.

**How**: no model takes part. The pipeline has four steps:

1. **Search** -- Ask each configured provider in turn, deduplicating by DOI.
2. **Order** -- Drop the papers without a title, sort by citations and then by year, and
   keep the first ones.
3. **Assemble** -- Group them by field or by year and fill a template with their
   data.
4. **Export** -- Write the bibliography in the format you asked for, and always in BibTeX.

### Search Depth

The depth only sets how many results to ask for. No depth follows citations.

| Depth | Papers Retrieved | Use Case |
|-------|-----------------|----------|
| `Quick` | 20 papers | Fast survey, checking what exists |
| `Standard` | 50 papers | Typical related-work section |
| `Deep` | 100 papers | Comprehensive survey paper |

### Synthesis Styles

| Style | Description |
|-------|-------------|
| `Narrative` | One template sentence per paper, grouped by field |
| `Systematic` | A table of papers and citations per field, and the list of each field |
| `Annotated` | Paper by paper, by year, with its citation and its abstract |
| `Comparative` | One table with the year, the citations and the source of up to 30 papers |

### Bibliography Formats

| Format | Output |
|--------|--------|
| `BibTeX` | Standard `.bib` file compatible with LaTeX |
| `Apa` | APA 7th edition formatted references |
| `Mla` | MLA 9th edition formatted references |
| `Chicago` | Chicago Manual of Style references |
| `Ieee` | IEEE citation format |

---

## 7. BibTeX Support

**What**: Full BibTeX parsing, generation, and security-hardened processing.

**Why**: BibTeX is the standard bibliography format in academic publishing.
Every researcher using LaTeX needs `.bib` files. But BibTeX files from the
internet are untrusted input -- they can contain LaTeX injection attacks.

**How**:

### Entry Types

Nine BibTeX entry types are supported:

| Type | Example |
|------|---------|
| `Article` | Journal paper |
| `Book` | Published book |
| `InProceedings` | Conference paper |
| `InCollection` | Chapter in an edited book |
| `Thesis` | Master's or PhD thesis |
| `TechReport` | Technical report |
| `Misc` | Datasets, software, other |
| `Unpublished` | Preprints, working papers |
| `Online` | Web resources |

### BibParser

Parse existing `.bib` files into structured `Vec<BibEntry>`:

```rust
use ai_assistant::bibtex::BibParser;

let bib_content = std::fs::read_to_string("references.bib")?;
let entries = BibParser::parse(&bib_content)?;
println!("Parsed {} entries", entries.len());
```

### BibGenerator

Generate `.bib` content from entries, or directly from `AcademicPaper` search
results:

```rust
use ai_assistant::academic_search::{AcademicPaper, AcademicSource};
use ai_assistant::bibtex::BibGenerator;

// What a search gave you
let papers = vec![AcademicPaper::new(
    "1706.03762",
    "Attention Is All You Need",
    AcademicSource::Arxiv,
)];
let bib_output = BibGenerator::from_papers(&papers);
std::fs::write("output.bib", bib_output)?;
```

### Security: LaTeX Injection Protection

BibTeX fields are sanitized against known LaTeX injection vectors:

- `\input{...}` -- reads arbitrary files
- `\include{...}` -- reads arbitrary files
- `\write18{...}` -- executes shell commands
- `\immediate\write18{...}` -- immediate shell execution
- `\openout` -- writes to arbitrary files
- `\csname` -- constructs arbitrary control sequences

All of these are stripped whenever a field is set, both when a `.bib` file is parsed
and when entries are built from search results. It cannot be turned off.

### Limits

| Limit | Value | Reason |
|-------|-------|--------|
| Max file size | 10 MB | Prevent memory exhaustion from malicious files |
| Max entries | 10,000 | Prevent CPU exhaustion during parsing |
| Max field length | 10,000 bytes | Prevent individual field abuse |

The first two are checked when parsing and return an error. A longer field is dropped
without one.

---

## 8. Paper Metadata Extraction

**What**: Extract structured metadata from the text of a paper -- title, authors,
sections, references. For a PDF, get its text first with `document_parsing`.

**Why**: Many papers exist only as documents. Extracting their metadata lets you index
them without typing it by hand.

**How**:

It recognises these sections by their headings:

| Section | Detection |
|---------|-----------|
| `Abstract` | Heading match or first paragraph heuristic |
| `Introduction` | Heading match |
| `RelatedWork` | "Related Work" or "Background" heading |
| `Methodology` | "Method", "Methodology", "Approach" heading |
| `Results` | "Results", "Experiments", "Evaluation" heading |
| `Discussion` | Heading match |
| `Conclusion` | Heading match |
| `References` | Heading match, reference list parsing |
| `Appendix` | Heading match |

### MCP Tool

```
extract_paper_metadata -- extract metadata from the text you pass in `text`
```

This is available as an MCP tool so that IDE integrations and external agents
can extract paper metadata without using the CLI.

---

## 9. Anti-Hallucination Integration

`research review` needs no model, so it cannot invent a paper: everything in it comes
from what the providers answered. The risk appears when a model writes about those
papers. For that text there is `ai_cli verify`, and three types in Rust.

### The Problem

When a model writes about papers, it can:

1. **Invent citations** -- papers that do not exist, with plausible-sounding
   titles and author names.
2. **Misattribute claims** -- assign a finding to the wrong paper.
3. **Fabricate statistics** -- cite numbers (p-values, accuracy scores) that
   do not appear in the source.
4. **Hallucinate venues** -- claim a paper appeared at NeurIPS when it was
   actually at a workshop.

### The Solution: Three Checks You Can Run

None of them runs by itself over a review: you pass the text and the sources.

#### Layer 1: FaithfulnessScorer

The `FaithfulnessScorer` splits a text into claims and compares each one with the
sources you give it. Each claim gets a verdict and a confidence, and the report gives
the share of claims with support.

- By default it compares words, and that mode says "supported" or "not supported",
  never "contradicted".
- With a model attached (`with_llm_verifier`) it asks it about each claim, up to the
  limit you set. What it had to do without the model is listed in `degraded`.

#### Layer 2: Quality Gates

A quality gate compares a figure with a minimum: faithfulness, confidence, grounding
ratio, consistency or citation coverage. It tells you which ones failed. Rejecting the
text or asking for another is up to your program.

#### Layer 3: CoVe (Chain-of-Verification)

CoVe takes the claims of the text and looks for support or contradiction in the
sources you pass, by words or by asking a model. It searches nothing by itself. Claims
without support are marked, footnoted or replaced, as you configure.

### CLI Usage

The anti-hallucination flags live on `ai_cli verify`, which runs a one-shot query
through the pipeline (optionally grounded with `--knowledge <file>`). It is not a
mode of `research`, and unlike `research` it needs a model:

```bash
cargo run --bin ai_cli --features "full" -- verify \
    "When was RLHF introduced, and by whom?" \
    --knowledge review.md \
    --faithfulness \
    --cove \
    --quality-gates
```

- `--faithfulness` enables the FaithfulnessScorer (Layer 1) and `--cove` adds
  Chain-of-Verification (Layer 3).
- `--quality-gates` enables the quality gate checks (Layer 2).

Each can be used independently.

**The two halves are not wired together yet.** `research review` produces a
document and `verify` checks claims, but nothing runs the second over the output
of the first automatically — you pass the claims yourself. Earlier versions of
this guide showed a single command doing both. That command never existed.

### Why This Matters

These checks find claims without support in the sources you give. They do not prove that
a claim is true, nor that a source is right: read the papers before you cite them.

### Cross-Reference

For the full anti-hallucination system documentation (beyond research), see
`docs/GUIDE_ANTI_HALLUCINATION.md`.

---

## 10. Research Agent Roles

**What**: Three agent roles for research, available with the `multi-agent` feature. Each
one is a system prompt.

**Why**: Searching papers, criticising a draft and improving prose are different jobs,
and each goes better with its own instructions.

**How**:

| Role | Responsibility |
|------|---------------|
| `ResearchAssistant` | Asked to look for papers, filter them and summarise them |
| `PeerReviewer` | Asked to criticise a draft and point out what has no support |
| `WritingCoach` | Asked to improve the style and the structure |

A role brings no tools with it: give the agent the ones it needs, such as the MCP
research tools. `AgentOrchestrator` records who has which task and runs none of them.

---

## 11. Server and API Integration

**What**: Three REST endpoints, in the axum server (`server-axum`).

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/research/search` | What the `search_papers` tool does, with the same parameters: `query`, `providers`, `max_results`, `year_range` |
| `POST` | `/api/v1/research/bibtex/import` | Parses the text in `bibtex` and says how many entries it has. It stores nothing |
| `POST` | `/api/v1/research/bibtex/export` | Turns the `entries` you send into BibTeX |

```bash
curl -X POST http://localhost:8090/api/v1/research/bibtex/import \
  -H "Content-Type: application/json" \
  -d '{"bibtex": "@article{vaswani2017, title={Attention Is All You Need}, year={2017}}"}'
```

`failed` in the answer of a search says which sources did not answer, and why. If none
did, it is an error, not an empty list. A parameter that is not there is an error too.

---

## 12. MCP Tools

**What**: Six MCP (Model Context Protocol) tools for research operations.

**Why**: MCP enables IDE integrations (VS Code, JetBrains, etc.) and external
agents to use the research pipeline through a standardized protocol. A
researcher working in their IDE can search papers and import citations without
switching to a terminal.

**How**:

| Tool | Description |
|------|-------------|
| `search_papers` | Search academic APIs with query, provider, and filter parameters |
| `get_paper_metadata` | Retrieve detailed metadata for a specific paper by ID |
| `import_bibtex` | Parse BibTeX text and return how many entries it has and their keys. It stores nothing |
| `export_bibtex` | Write as BibTeX the papers you send, or those a query finds |
| `literature_review` | Search and put the papers in order: by category, tables, who cites whom, bibliography. No model reads them |
| `extract_paper_metadata` | Extract metadata from the text of a paper |

`ai_mcp_server` registers the six when it is built with `research`. The axum
server has them too, in `POST /mcp`. Confirm with:

```bash
ai_mcp_server --list-tools
```

Both halves of that sentence became true only in V310. Before it, this page was
right that six tools existed and wrong about what they did: nothing registered
them on the server, so `--list-tools` never showed them, and four of the six —
`search_papers`, `get_paper_metadata`, `export_bibtex`, `literature_review` —
answered `{"status": "requires_runtime"}` instead of doing the work, while the
implementations sat unused in `academic_search` and `literature_review`. The
cause was mundane: provider resolution lived inside the `ai_cli` binary, which
the library cannot reach.

---

## 13. Security

**What**: Security measures specific to the research pipeline.

**Why**: The research pipeline handles untrusted input from five external APIs
and processes user-uploaded `.bib` files. Every external data source is a
potential attack vector.

**How**:

| Measure | What It Protects Against |
|---------|------------------------|
| URL-encode all query parameters | Injection via search queries |
| API keys from env vars, never logged | Credential leakage in logs |
| BibTeX sanitization | LaTeX injection (`\write18`, `\input`, etc.) |
| File size limit (10 MB) | Memory exhaustion from oversized files |
| Entry count limit (10,000) | CPU exhaustion during parsing |
| Field length limit (10,000 bytes) | Individual field abuse |
| Retry with backoff on 429 and 503 | Insisting to a provider that asks you to stop |

### API Key Handling

API keys are loaded from environment variables:

```bash
export SEMANTIC_SCHOLAR_API_KEY="sk-..."
export NCBI_API_KEY="..."
```

or taken from the `[research]` section of the configuration file, or given in Rust with
`with_api_key`.

---

## 14. Compared With LangChain and LlamaIndex

LangChain has retrievers for arXiv and PubMed, and LlamaIndex has readers for arXiv,
PubMed and Semantic Scholar. They are larger projects, with many more integrations.
What this one has is the whole path without Python and without a model: five providers
behind one trait, deduplication by DOI, an index you can ask, BibTeX in and out, and a
document assembled from what it found.

---

## 15. Cross-References

- **docs/CONCEPTS.md** -- Sections #274 and #275 cover the research module
  architecture and provider design.
- **docs/USE_CASES.md** -- Use case #11 ("Academic literature review with
  BibTeX export") provides a condensed scenario walkthrough.
- **docs/GUIDE_ANTI_HALLUCINATION.md** -- Companion guide covering the full
  anti-hallucination system beyond research (FaithfulnessScorer, CoVe, quality
  gates for all LLM output).
- **docs/IMPROVEMENTS_V84.md through V88.md** -- Implementation history of the
  research features across multiple development batches.

---

## Appendix: Complete CLI Reference

```
ai_cli research <query> [OPTIONS]           Search academic papers

ARGUMENTS:
  <query>              The research topic or search query

OPTIONS:
  --providers <LIST>   Comma-separated: arxiv, scholar, pubmed, openalex, crossref
                       Default: arxiv,semantic_scholar
  --max-results <N>    Maximum papers per provider (default: 10)
  --bibtex             Print the results as BibTeX on stdout
  --index <DB>         Also ingest the papers into a RAG database


ai_cli research review <topic> [OPTIONS]    Literature review (no model needed)

OPTIONS:
  --mode quick|systematic   Depth preset (default: quick)
  --providers <LIST>        Same list as above
  --out <FILE.md>           Write the Markdown here (default: stdout)
  --bibtex                  Append the BibTeX bibliography


ai_cli research ask <question> [OPTIONS]    Query an index built with --index

OPTIONS:
  --index <DB>         The index to ask (required)
  --top-k <N>          Passages to return (default: 5)
```

**What is deliberately not here.** There is no `--review` flag (the review is a
subcommand), no `--format` (it is `--mode`, and it selects a preset rather than a
style), no `--year-range`, no `--output`, and no `--faithfulness` /
`--quality-gates` — those two belong to `ai_cli verify`, which is a different
command that takes a claim and checks it. Earlier versions of this guide
documented all five; none of them ever existed, and because the flag loop treats
an unrecognised word as part of the query, a copy-pasted command "worked" while
silently searching for the wrong thing.

---

*Feature flag: `research` | Included in: `full` | Gate: `#[cfg(feature = "research")]`*

*This guide covers ai_assistant's academic research capabilities. For the
complete feature reference, see docs/GUIDE.md.*
