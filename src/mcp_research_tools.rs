//! MCP tool definitions for research operations
//!
//! Provides Model Context Protocol (MCP) tool schemas for academic search,
//! BibTeX operations, literature review, and paper metadata extraction.
//! These tools are registered in the MCP server and exposed to AI clients.

use std::collections::HashMap;

use super::academic_search::{
    provider_by_name, AcademicPaper, AcademicSearchConfig, AcademicSearchEngine,
    AcademicSearchError, AcademicSearchProvider, DEFAULT_PROVIDER_NAMES,
};
use super::literature_review::{
    BibliographyFormat, LiteratureReviewConfig, LiteratureReviewPipeline, SearchDepth,
    SynthesisStyle,
};

// =============================================================================
// Tool Definitions
// =============================================================================

/// MCP tool definition for research operations.
#[derive(Debug, Clone)]
pub struct ResearchTool {
    /// Tool name (MCP tool ID)
    pub name: String,
    /// Human-readable description
    pub description: String,
    /// JSON Schema for the tool's input parameters
    pub input_schema: serde_json::Value,
    /// Category for grouping
    pub category: ResearchToolCategory,
}

/// Categories of research tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResearchToolCategory {
    /// Academic paper search
    Search,
    /// BibTeX operations
    Bibliography,
    /// Literature review
    Review,
    /// Metadata extraction
    Metadata,
}

impl ResearchToolCategory {
    /// Display name.
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Search => "Search",
            Self::Bibliography => "Bibliography",
            Self::Review => "Review",
            Self::Metadata => "Metadata",
        }
    }
}

impl std::fmt::Display for ResearchToolCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.display_name())
    }
}

/// Registry of all research MCP tools.
pub struct ResearchToolRegistry {
    tools: Vec<ResearchTool>,
}

impl ResearchToolRegistry {
    /// Create a new registry with all research tools.
    pub fn new() -> Self {
        let tools = vec![
            Self::search_papers_tool(),
            Self::get_paper_metadata_tool(),
            Self::import_bibtex_tool(),
            Self::export_bibtex_tool(),
            Self::literature_review_tool(),
            Self::extract_paper_metadata_tool(),
        ];

        Self { tools }
    }

    /// Get all tool definitions.
    pub fn tools(&self) -> &[ResearchTool] {
        &self.tools
    }

    /// Get a tool by name.
    pub fn get_tool(&self, name: &str) -> Option<&ResearchTool> {
        self.tools.iter().find(|t| t.name == name)
    }

    /// Get tools by category.
    pub fn tools_by_category(&self, category: ResearchToolCategory) -> Vec<&ResearchTool> {
        self.tools
            .iter()
            .filter(|t| t.category == category)
            .collect()
    }

    /// Get all tool names.
    pub fn tool_names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.name.as_str()).collect()
    }

    // =========================================================================
    // Tool Definitions
    // =========================================================================

    fn search_papers_tool() -> ResearchTool {
        ResearchTool {
            name: "search_papers".to_string(),
            description: "Search academic databases (arXiv, Semantic Scholar, PubMed, OpenAlex, Crossref) for papers matching a query. Says which ones did not answer.".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, paper title, author name)"
                    },
                    "providers": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["arxiv", "semantic_scholar", "pubmed", "openalex", "crossref"] },
                        "description": "Which providers to search (default: all)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results per provider (default: 10)",
                        "minimum": 1,
                        "maximum": 100
                    },
                    "year_range": {
                        "type": "object",
                        "properties": {
                            "min": { "type": "integer" },
                            "max": { "type": "integer" }
                        },
                        "description": "Filter by publication year range"
                    }
                },
                "required": ["query"]
            }),
            category: ResearchToolCategory::Search,
        }
    }

    fn get_paper_metadata_tool() -> ResearchTool {
        ResearchTool {
            name: "get_paper_metadata".to_string(),
            description: "Get detailed metadata for a specific paper by its ID (arXiv ID, Semantic Scholar ID, PMID, OpenAlex ID, or DOI).".to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "Paper ID (e.g., '2301.01234' for arXiv, PMID for PubMed, 'W2741809807' or a DOI for OpenAlex, a DOI for Crossref, 'DOI:10.1/x' for Semantic Scholar)"
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["arxiv", "semantic_scholar", "pubmed", "openalex", "crossref"],
                        "description": "Which provider to query"
                    }
                },
                "required": ["paper_id", "provider"]
            }),
            category: ResearchToolCategory::Metadata,
        }
    }

    fn import_bibtex_tool() -> ResearchTool {
        ResearchTool {
            name: "import_bibtex".to_string(),
            description:
                "Read a BibTeX text: how many entries it has and their keys. It stores nothing."
                    .to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "bibtex": {
                        "type": "string",
                        "description": "BibTeX content to parse"
                    }
                },
                "required": ["bibtex"]
            }),
            category: ResearchToolCategory::Bibliography,
        }
    }

    fn export_bibtex_tool() -> ResearchTool {
        ResearchTool {
            name: "export_bibtex".to_string(),
            description: "Write papers as BibTeX: those you send, as search_papers gives them, or those a query finds."
                .to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "papers": {
                        "type": "array",
                        "items": { "type": "object", "required": ["title"] },
                        "description": "Papers as search_papers gives them"
                    },
                    "query": {
                        "type": "string",
                        "description": "What to search for, if there are no papers"
                    },
                    "providers": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["arxiv", "semantic_scholar", "pubmed", "openalex", "crossref"] },
                        "description": "Which providers to search (default: all)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum results per provider (default: 10)",
                        "minimum": 1,
                        "maximum": 100
                    },
                    "year_range": {
                        "type": "object",
                        "properties": {
                            "min": { "type": "integer" },
                            "max": { "type": "integer" }
                        },
                        "description": "Filter by publication year range"
                    }
                }
            }),
            category: ResearchToolCategory::Bibliography,
        }
    }

    fn literature_review_tool() -> ResearchTool {
        ResearchTool {
            name: "literature_review".to_string(),
            description:
                "Search a topic and put the papers in order: a list by category, tables and bibliography. No model reads them."
                    .to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Research topic to review"
                    },
                    "style": {
                        "type": "string",
                        "enum": ["narrative", "systematic", "annotated", "comparative"],
                        "description": "Review style (default: narrative)"
                    },
                    "max_papers": {
                        "type": "integer",
                        "description": "Maximum papers to include (default: 50)",
                        "minimum": 1,
                        "maximum": 100
                    },
                    "depth": {
                        "type": "string",
                        "enum": ["quick", "standard", "deep"],
                        "description": "Papers asked of each provider: 20, 50 or 100 (default: standard)"
                    },
                    "format": {
                        "type": "string",
                        "enum": ["bibtex", "apa", "mla", "chicago", "ieee"],
                        "description": "Bibliography format (default: bibtex)"
                    },
                    "citation_graph": {
                        "type": "boolean",
                        "description": "Say which of the papers cite each other; one more request for each (default: false)"
                    },
                    "providers": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["arxiv", "semantic_scholar", "pubmed", "openalex", "crossref"] },
                        "description": "Which providers to search (default: all)"
                    },
                    "year_range": {
                        "type": "object",
                        "properties": {
                            "min": { "type": "integer" },
                            "max": { "type": "integer" }
                        },
                        "description": "Filter by publication year range"
                    }
                },
                "required": ["topic"]
            }),
            category: ResearchToolCategory::Review,
        }
    }

    fn extract_paper_metadata_tool() -> ResearchTool {
        ResearchTool {
            name: "extract_paper_metadata".to_string(),
            description: "Extract the title, abstract, sections and DOI from the text of a paper."
                .to_string(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Plain text content of the paper"
                    }
                },
                "required": ["text"]
            }),
            category: ResearchToolCategory::Metadata,
        }
    }
}

impl Default for ResearchToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Dispatch a research tool call.
///
/// Returns a JSON result or error message. This is the main entry point
/// for MCP tool execution. An argument that the schema of the tool does not
/// have is refused, not ignored.
pub fn dispatch_tool(
    tool_name: &str,
    args: &HashMap<String, serde_json::Value>,
) -> Result<serde_json::Value, String> {
    dispatch_with(tool_name, args, &provider_by_name)
}

/// [`dispatch_tool`] with the providers of whoever calls.
fn dispatch_with(
    tool_name: &str,
    args: &HashMap<String, serde_json::Value>,
    find: Find<'_>,
) -> Result<serde_json::Value, String> {
    let registry = ResearchToolRegistry::new();
    let tool = registry
        .get_tool(tool_name)
        .ok_or_else(|| format!("Unknown research tool: {tool_name}"))?;
    if let Some(known) = tool.input_schema["properties"].as_object() {
        if let Some(other) = args.keys().find(|k| !known.contains_key(*k)) {
            let known: Vec<&str> = known.keys().map(String::as_str).collect();
            return Err(format!(
                "'{tool_name}' has no '{other}' parameter; it has: {}",
                known.join(", ")
            ));
        }
    }
    match tool_name {
        "search_papers" => {
            let (papers, failed) = search(args, find)?;
            Ok(serde_json::json!({
                "query": args.get("query"),
                "total": papers.len(),
                "papers": papers.iter().map(paper_json).collect::<Vec<_>>(),
                "failed": failed_json(&failed),
            }))
        }
        "get_paper_metadata" => {
            let id = require_str(args, "paper_id")?;
            let name = require_str(args, "provider")?;
            match provider(name, find)?.get_paper(id) {
                Ok(paper) => Ok(paper_json(&paper)),
                Err(AcademicSearchError::NoResults) => Ok(serde_json::json!({
                    "found": false,
                    "paper_id": id,
                    "provider": name,
                })),
                Err(e) => Err(format!("{name}: {e}")),
            }
        }
        "import_bibtex" => {
            let entries = super::bibtex::BibParser::parse(require_str(args, "bibtex")?)
                .map_err(|e| format!("BibTeX parse error: {e}"))?;
            Ok(serde_json::json!({
                "status": "ok",
                "entries_parsed": entries.len(),
                "cite_keys": entries.iter().map(|e| e.cite_key.as_str()).collect::<Vec<_>>(),
            }))
        }
        "export_bibtex" => {
            // Two ways in, because both are natural for an agent: hand over the
            // papers from a previous `search_papers` call, or just name a query
            // and let this run the search.
            let (papers, failed) =
                match args.get("papers") {
                    Some(given) => {
                        let given = given.as_array().ok_or("'papers' has to be a list")?;
                        let papers: Option<Vec<_>> = given.iter().map(paper_from_json).collect();
                        (
                            papers.ok_or("each of the 'papers' needs a 'title'")?,
                            vec![],
                        )
                    }
                    None if !args.contains_key("query") => return Err(
                        "export_bibtex needs either 'papers' (from a previous search) or 'query'"
                            .to_string(),
                    ),
                    None => search(args, find)?,
                };
            Ok(serde_json::json!({
                "entries": papers.len(),
                "bibtex": super::bibtex::BibGenerator::from_papers(&papers),
                "failed": failed_json(&failed),
            }))
        }
        "literature_review" => {
            let topic = require_str(args, "topic")?;
            let mut config = LiteratureReviewConfig::default();
            if let Some(style) = one_of(
                args,
                "style",
                &[
                    ("narrative", SynthesisStyle::Narrative),
                    ("systematic", SynthesisStyle::Systematic),
                    ("annotated", SynthesisStyle::Annotated),
                    ("comparative", SynthesisStyle::Comparative),
                ],
            )? {
                config.synthesis_style = style;
            }
            if let Some(depth) = one_of(
                args,
                "depth",
                &[
                    ("quick", SearchDepth::Quick),
                    ("standard", SearchDepth::Standard),
                    ("deep", SearchDepth::Deep),
                ],
            )? {
                config.search_depth = depth;
            }
            if let Some(format) = one_of(
                args,
                "format",
                &[
                    ("bibtex", BibliographyFormat::BibTeX),
                    ("apa", BibliographyFormat::Apa),
                    ("mla", BibliographyFormat::Mla),
                    ("chicago", BibliographyFormat::Chicago),
                    ("ieee", BibliographyFormat::Ieee),
                ],
            )? {
                config.bibliography_format = format;
            }
            if let Some(most) = whole(args, "max_papers", 100)? {
                config.max_papers = most;
            }
            if let Some(graph) = args.get("citation_graph") {
                config.include_citation_graph = graph
                    .as_bool()
                    .ok_or("'citation_graph' has to be true or false")?;
            }
            config.year_range = years(args)?;
            let in_bibtex = config.bibliography_format == BibliographyFormat::BibTeX;
            let engine = engine(args, find)?;
            let sources = engine.provider_names().len();
            let (review, failed) =
                LiteratureReviewPipeline::new(engine, config).execute_reporting(topic);
            somebody_answered(sources, &failed)?;
            Ok(serde_json::json!({
                "topic": topic,
                "sections": review.sections.len(),
                "word_count": review.total_word_count(),
                "references": review.papers.len(),
                "markdown": review.to_markdown(),
                "bibtex": in_bibtex.then_some(&review.bibtex),
                "failed": failed_json(&failed),
            }))
        }
        "extract_paper_metadata" => {
            let text = require_str(args, "text")?;
            let extractor = super::paper_metadata::PaperMetadataExtractor::new();
            let meta = extractor.extract(text);
            Ok(serde_json::json!({
                "title": meta.title,
                "abstract": meta.abstract_text,
                "doi": meta.doi,
                "year": meta.year,
                "keywords": meta.keywords,
                "sections": meta.sections.iter().map(|s| {
                    serde_json::json!({
                        "heading": s.title,
                        "type": s.section_type.display_name(),
                        "word_count": s.word_count(),
                    })
                }).collect::<Vec<_>>(),
                "references_count": meta.references_raw.len(),
                "page_count": meta.page_count,
                "extraction_confidence": meta.extraction_confidence,
            }))
        }
        _ => Err(format!("'{tool_name}' is in the list and does nothing")),
    }
}

// ============================================================================
// Argument and value helpers for `dispatch_tool`
// ============================================================================

/// A required string argument, or a message naming what is missing.
///
/// Returning the parameter name matters more here than it looks: an agent that
/// gets "Missing parameter" has to guess, and guessing costs a round trip.
fn require_str<'a>(
    args: &'a HashMap<String, serde_json::Value>,
    key: &str,
) -> Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Missing or empty '{key}' parameter"))
}

type Failed = Vec<(String, AcademicSearchError)>;
type Find<'a> = &'a dyn Fn(&str) -> Option<Box<dyn AcademicSearchProvider>>;

/// The provider called `name`. A search in another one is not what was asked.
fn provider(name: &str, find: Find<'_>) -> Result<Box<dyn AcademicSearchProvider>, String> {
    find(name).ok_or_else(|| {
        let known = DEFAULT_PROVIDER_NAMES.join(", ");
        format!("There is no provider '{name}'; there are: {known}")
    })
}

/// The providers in `providers`, or all of them.
fn engine(
    args: &HashMap<String, serde_json::Value>,
    find: Find<'_>,
) -> Result<AcademicSearchEngine, String> {
    let names: Vec<&str> = match args.get("providers") {
        None => DEFAULT_PROVIDER_NAMES.to_vec(),
        Some(given) => given
            .as_array()
            .and_then(|list| list.iter().map(|v| v.as_str()).collect())
            .filter(|list: &Vec<&str>| !list.is_empty())
            .ok_or("'providers' has to be a list of names")?,
    };
    let mut engine = AcademicSearchEngine::new();
    for name in names {
        engine.add_provider(provider(name, find)?);
    }
    Ok(engine)
}

fn search(
    args: &HashMap<String, serde_json::Value>,
    find: Find<'_>,
) -> Result<(Vec<AcademicPaper>, Failed), String> {
    let query = require_str(args, "query")?;
    let mut config = AcademicSearchConfig::default();
    if let Some(most) = whole(args, "max_results", 100)? {
        config.max_results = most;
    }
    config.year_range = years(args)?;
    let engine = engine(args, find)?;
    let (papers, failed) = engine.search_reporting(query, &config);
    somebody_answered(engine.provider_names().len(), &failed)?;
    Ok((papers, failed))
}

/// With every source down there is no answer to give: "no papers" would be one.
fn somebody_answered(sources: usize, failed: &Failed) -> Result<(), String> {
    if failed.len() < sources {
        return Ok(());
    }
    let why: Vec<String> = failed
        .iter()
        .map(|(who, e)| format!("{who}: {e}"))
        .collect();
    Err(format!("No source answered. {}", why.join("; ")))
}

fn failed_json(failed: &Failed) -> Vec<serde_json::Value> {
    failed
        .iter()
        .map(|(who, e)| serde_json::json!({ "provider": who, "error": e.to_string() }))
        .collect()
}

/// A whole number from 1 to `most`, which is what the public services stand.
fn whole(
    args: &HashMap<String, serde_json::Value>,
    key: &str,
    most: u64,
) -> Result<Option<usize>, String> {
    let Some(value) = args.get(key) else {
        return Ok(None);
    };
    match value.as_u64() {
        Some(n) if (1..=most).contains(&n) => Ok(Some(n as usize)),
        _ => Err(format!("'{key}' has to be a whole number from 1 to {most}")),
    }
}

/// `year_range`, with either end open.
fn years(args: &HashMap<String, serde_json::Value>) -> Result<Option<(u16, u16)>, String> {
    let Some(range) = args.get("year_range") else {
        return Ok(None);
    };
    let year = |key: &str, open: u16| match range.get(key) {
        None => Some(open),
        Some(v) => v.as_u64().and_then(|y| u16::try_from(y).ok()),
    };
    match (range.is_object(), year("min", 1500), year("max", 2100)) {
        (true, Some(from), Some(to)) if from <= to => Ok(Some((from, to))),
        _ => Err("'year_range' has to be like {\"min\": 2020, \"max\": 2024}".to_string()),
    }
}

fn one_of<T: Copy>(
    args: &HashMap<String, serde_json::Value>,
    key: &str,
    options: &[(&str, T)],
) -> Result<Option<T>, String> {
    let Some(value) = args.get(key) else {
        return Ok(None);
    };
    let found = options
        .iter()
        .find(|(name, _)| value.as_str() == Some(*name));
    match found {
        Some((_, option)) => Ok(Some(*option)),
        None => {
            let names: Vec<&str> = options.iter().map(|(name, _)| *name).collect();
            Err(format!("'{key}' has to be one of: {}", names.join(", ")))
        }
    }
}

/// A paper as JSON, in the shape `paper_from_json` reads back.
fn paper_json(p: &super::academic_search::AcademicPaper) -> serde_json::Value {
    serde_json::json!({
        "id": p.id,
        "title": p.title,
        "authors": p.authors.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
        "abstract": p.abstract_text,
        "year": p.year,
        "venue": p.venue,
        "doi": p.doi,
        "url": p.url,
        "pdf_url": p.pdf_url,
        "citation_count": p.citation_count,
        "source": p.source.display_name(),
    })
}

/// Read back what [`paper_json`] wrote, for `export_bibtex`.
///
/// Only the fields BibTeX needs are required; a title alone is enough to produce
/// an entry, so a caller passing a trimmed-down list still gets output rather
/// than an error.
fn paper_from_json(v: &serde_json::Value) -> Option<super::academic_search::AcademicPaper> {
    use super::academic_search::{AcademicPaper, AcademicSource, Author};

    let title = v.get("title").and_then(|t| t.as_str())?;
    let id = v.get("id").and_then(|t| t.as_str()).unwrap_or(title);
    let mut paper = AcademicPaper::new(id, title, AcademicSource::Supplied);

    if let Some(authors) = v.get("authors").and_then(|a| a.as_array()) {
        paper.authors = authors
            .iter()
            .filter_map(|a| a.as_str())
            .map(Author::new)
            .collect();
    }
    paper.year = v.get("year").and_then(|y| y.as_u64()).map(|y| y as u16);
    paper.venue = v.get("venue").and_then(|s| s.as_str()).map(str::to_string);
    paper.doi = v.get("doi").and_then(|s| s.as_str()).map(str::to_string);
    paper.url = v.get("url").and_then(|s| s.as_str()).map(str::to_string);
    paper.abstract_text = v
        .get("abstract")
        .and_then(|s| s.as_str())
        .map(str::to_string);
    Some(paper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registry_creation() {
        let registry = ResearchToolRegistry::new();
        assert_eq!(registry.tools().len(), 6);
    }

    #[test]
    fn test_tool_names() {
        let registry = ResearchToolRegistry::new();
        let names = registry.tool_names();
        assert!(names.contains(&"search_papers"));
        assert!(names.contains(&"get_paper_metadata"));
        assert!(names.contains(&"import_bibtex"));
        assert!(names.contains(&"export_bibtex"));
        assert!(names.contains(&"literature_review"));
        assert!(names.contains(&"extract_paper_metadata"));
    }

    #[test]
    fn test_get_tool_by_name() {
        let registry = ResearchToolRegistry::new();
        let tool = registry.get_tool("search_papers").unwrap();
        assert_eq!(tool.category, ResearchToolCategory::Search);
        assert!(tool.description.contains("academic"));
    }

    #[test]
    fn test_tools_by_category() {
        let registry = ResearchToolRegistry::new();
        let bib_tools = registry.tools_by_category(ResearchToolCategory::Bibliography);
        assert_eq!(bib_tools.len(), 2); // import + export
    }

    #[test]
    fn test_tool_category_display() {
        assert_eq!(ResearchToolCategory::Search.display_name(), "Search");
        assert_eq!(
            ResearchToolCategory::Bibliography.display_name(),
            "Bibliography"
        );
        assert_eq!(ResearchToolCategory::Review.display_name(), "Review");
        assert_eq!(ResearchToolCategory::Metadata.display_name(), "Metadata");
    }

    #[test]
    fn test_dispatch_import_bibtex() {
        let mut args = HashMap::new();
        args.insert(
            "bibtex".to_string(),
            serde_json::json!("@article{test2024, title = {Test}, year = {2024}}"),
        );
        let result = dispatch_tool("import_bibtex", &args).unwrap();
        assert_eq!(result["entries_parsed"], 1);
    }

    #[test]
    fn test_dispatch_extract_metadata() {
        let mut args = HashMap::new();
        args.insert(
            "text".to_string(),
            serde_json::json!("Test Paper Title\nDOI: 10.1234/test\n\nAbstract\nWe present a novel approach.\n\nIntroduction\nContent here."),
        );
        let result = dispatch_tool("extract_paper_metadata", &args).unwrap();
        assert!(result["title"].as_str().is_some());
    }

    #[test]
    fn test_dispatch_unknown_tool() {
        let args = HashMap::new();
        let result = dispatch_tool("nonexistent_tool", &args);
        assert!(result.is_err());
    }

    /// Replaces `test_dispatch_search_papers_stub`, which asserted
    /// `status == "requires_runtime"` — it pinned the placeholder in place and
    /// would have gone red the moment the tool started working. A test that
    /// locks in a stub is worse than no test: it turns fixing the stub into a
    /// test failure.
    ///
    /// The contract checked here needs no network: the parameter is required,
    /// and the error has to name it.
    #[test]
    fn search_papers_demands_a_query_and_names_the_missing_parameter() {
        let err = dispatch_tool("search_papers", &HashMap::new())
            .expect_err("a search with no query cannot succeed");
        assert!(
            err.contains("query"),
            "an agent that reads {err:?} has to guess which parameter is missing"
        );
    }

    #[test]
    fn no_tool_answers_with_a_placeholder_any_more() {
        // The whole family at once: four of these six used to return
        // `"status": "requires_runtime"` while the real implementations sat
        // unused in academic_search and literature_review.
        for name in ResearchToolRegistry::new().tool_names() {
            if let Ok(value) = dispatch_tool(name, &HashMap::new()) {
                assert_ne!(
                    value.get("status").and_then(|s| s.as_str()),
                    Some("requires_runtime"),
                    "{name} still answers with a placeholder"
                );
            }
        }
    }

    #[test]
    fn export_bibtex_turns_supplied_papers_into_entries_without_searching() {
        // The `papers` route exists so an agent can hand back what a previous
        // search returned; it must not need the network.
        let mut args = HashMap::new();
        args.insert(
            "papers".to_string(),
            serde_json::json!([{
                "title": "Attention Is All You Need",
                "authors": ["Ashish Vaswani"],
                "year": 2017,
            }]),
        );

        let out = dispatch_tool("export_bibtex", &args).expect("supplied papers need no network");
        assert_eq!(out["entries"], 1);
        let bibtex = out["bibtex"].as_str().unwrap_or_default();
        assert!(bibtex.contains("Attention"), "got {bibtex:?}");
        assert!(bibtex.contains("2017"), "got {bibtex:?}");
    }

    #[test]
    fn export_bibtex_says_what_it_needs_when_given_nothing() {
        let err = dispatch_tool("export_bibtex", &HashMap::new())
            .expect_err("with neither papers nor query there is nothing to export");
        assert!(
            err.contains("papers") && err.contains("query"),
            "got {err:?}"
        );
    }

    fn args(of: serde_json::Value) -> HashMap<String, serde_json::Value> {
        serde_json::from_value(of).unwrap()
    }

    /// arXiv has two papers and PubMed is down; the others do not exist.
    fn find(name: &str) -> Option<Box<dyn AcademicSearchProvider>> {
        use crate::academic_search::{AcademicSource, Scripted};
        let paper = |id: &str, title: &str| AcademicPaper::new(id, title, AcademicSource::ArXiv);
        let papers = vec![paper("1", "One Thing"), paper("2", "Another Thing")];
        match name {
            "arxiv" => Some(Box::new(Scripted::new(AcademicSource::ArXiv, Some(papers)))),
            "pubmed" => Some(Box::new(Scripted::new(AcademicSource::PubMed, None))),
            _ => None,
        }
    }

    #[test]
    fn a_search_goes_where_it_is_told_and_says_who_was_down() {
        let both = args(serde_json::json!({"query": "x", "providers": ["arxiv", "pubmed"]}));
        let out = dispatch_with("search_papers", &both, &find).unwrap();
        assert_eq!(out["total"], 2);
        assert_eq!(out["failed"][0]["provider"], "PubMed");

        // With nobody left there is no answer: no papers would be a false one.
        let down = args(serde_json::json!({"query": "x", "providers": ["pubmed"]}));
        for tool in ["search_papers", "export_bibtex"] {
            let err = dispatch_with(tool, &down, &find).unwrap_err();
            assert!(err.contains("PubMed: Network error: down"), "{tool}: {err}");
        }
        let down = args(serde_json::json!({"topic": "x", "providers": ["pubmed"]}));
        assert!(dispatch_with("literature_review", &down, &find).is_err());

        let other = args(serde_json::json!({"query": "x", "providers": ["scopus"]}));
        let err = dispatch_with("search_papers", &other, &find).unwrap_err();
        assert!(err.contains("scopus"), "{err}");
    }

    #[test]
    fn what_the_schema_offers_reaches_the_search() {
        use crate::academic_search::{AcademicSource, Scripted};
        let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let find = |_: &str| {
            let mut library = Scripted::new(AcademicSource::ArXiv, Some(vec![]));
            library.asked = asked.clone();
            Some(Box::new(library) as Box<dyn AcademicSearchProvider>)
        };
        for (given, results, years) in [
            (
                serde_json::json!({"query": "x", "providers": ["a"]}),
                10,
                None,
            ),
            (
                serde_json::json!({"query": "x", "providers": ["a"], "max_results": 7,
                    "year_range": {"min": 2020}}),
                7,
                Some((2020, 2100)),
            ),
        ] {
            dispatch_with("search_papers", &args(given), &find).unwrap();
            let config = asked.lock().unwrap().pop().unwrap();
            assert_eq!((config.max_results, config.year_range), (results, years));
        }
        let review = args(
            serde_json::json!({"topic": "x", "providers": ["a"], "depth": "quick",
            "year_range": {"min": 2019, "max": 2021}}),
        );
        dispatch_with("literature_review", &review, &find).unwrap();
        let config = asked.lock().unwrap().pop().unwrap();
        assert_eq!(
            (config.max_results, config.year_range),
            (20, Some((2019, 2021)))
        );
    }

    #[test]
    fn a_review_has_the_style_and_the_format_asked_for() {
        let review = |extra: serde_json::Value| {
            let mut given = args(extra);
            given.insert("topic".into(), "things".into());
            given.insert("providers".into(), serde_json::json!(["arxiv"]));
            dispatch_with("literature_review", &given, &find)
        };
        let plain = review(serde_json::json!({})).unwrap();
        assert!(plain["markdown"]
            .as_str()
            .unwrap()
            .contains("## Introduction"));
        assert!(plain["bibtex"].as_str().unwrap().contains("One Thing"));
        let table = review(serde_json::json!({
            "style": "comparative", "format": "mla", "max_papers": 1, "citation_graph": true
        }))
        .unwrap();
        let text = table["markdown"].as_str().unwrap();
        assert!(text.contains("| Paper | Year |"), "{text}");
        assert!(text.contains("\"One Thing.\""), "{text}");
        assert_eq!(
            (&table["references"], &table["bibtex"]),
            (&1.into(), &().into())
        );
        let cited = review(serde_json::json!({"citation_graph": true})).unwrap();
        assert!(cited["markdown"]
            .as_str()
            .unwrap()
            .contains("Citations between"));
        for wrong in [
            serde_json::json!({"style": "funny"}),
            serde_json::json!({"max_papers": 0}),
            serde_json::json!({"max_papers": 101}),
            serde_json::json!({"citation_graph": "yes"}),
            serde_json::json!({"year_range": {"min": 2024, "max": 2020}}),
            serde_json::json!({"year_range": 2020}),
        ] {
            assert!(review(wrong.clone()).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_paper_is_looked_up_by_its_identifier() {
        let get = |id: &str| {
            let given = args(serde_json::json!({"paper_id": id, "provider": "arxiv"}));
            dispatch_with("get_paper_metadata", &given, &find).unwrap()
        };
        // Not the first one that a search for "2" finds.
        assert_eq!(get("2")["title"], "Another Thing");
        assert_eq!(get("9")["found"], false);
    }

    #[test]
    fn what_a_tool_does_not_have_is_refused() {
        for (tool, given, named) in [
            (
                "import_bibtex",
                serde_json::json!({"file_path": "a.bib"}),
                "file_path",
            ),
            (
                "export_bibtex",
                serde_json::json!({"output_path": "a.bib"}),
                "output_path",
            ),
            (
                "export_bibtex",
                serde_json::json!({"papers": [{"year": 2020}]}),
                "title",
            ),
        ] {
            let err = dispatch_tool(tool, &args(given)).unwrap_err();
            assert!(err.contains(named), "{tool}: {err}");
        }
    }

    #[test]
    fn test_dispatch_import_bibtex_missing_param() {
        let args = HashMap::new();
        let result = dispatch_tool("import_bibtex", &args);
        assert!(result.is_err());
    }

    #[test]
    fn test_tool_input_schemas_valid_json() {
        let registry = ResearchToolRegistry::new();
        for tool in registry.tools() {
            assert!(
                tool.input_schema.is_object(),
                "Tool {} schema is not an object",
                tool.name
            );
        }
    }
}
