//! Every configuration that the documents show is one that the program takes. A key
//! that does not exist is an error in all three formats, so this finds the
//! misspelt and the invented.
#![cfg(feature = "full")]

use ai_assistant::agent_definition::AgentDefinitionLoader;
use ai_assistant::config_file::{ConfigFile, ConfigFormat};
use ai_assistant::server::ServerConfig;

/// The language of each fenced block of `text`, its line and what it has.
fn blocks(text: &str) -> Vec<(&str, usize, String)> {
    let mut blocks = Vec::new();
    let mut open: Option<(&str, usize, String)> = None;
    for (number, line) in text.lines().enumerate() {
        match (line.trim_start().strip_prefix("```"), &mut open) {
            (Some(_), Some(_)) => blocks.extend(open.take()),
            (Some(language), None) => open = Some((language.trim(), number + 1, String::new())),
            (None, Some((_, _, body))) => {
                body.push_str(line);
                body.push('\n');
            }
            (None, None) => {}
        }
    }
    blocks
}

#[test]
fn the_configurations_of_the_documents_are_taken() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let documents = std::fs::read_dir(root.join("docs"))
        .expect("docs/")
        .map(|entry| entry.expect("a file of docs/").path())
        .filter(|path| path.extension().is_some_and(|e| e == "md"))
        // The plans of the past are not documentation
        .filter(|path| !path.to_string_lossy().contains("IMPROVEMENTS_V"));
    let (mut read, mut wrong) = ([0; 3], Vec::new());
    for path in documents.chain([root.join("README.md")]) {
        let text = std::fs::read_to_string(&path).expect("a document");
        for (language, line, body) in blocks(&text) {
            let has = |key: &str| match language {
                "json" => body.contains(&format!("\"{key}\": {{")),
                "toml" => body.lines().any(|l| l.trim() == format!("[{key}]")),
                _ => false,
            };
            let (kind, result) = if has("agent") {
                let read = match language {
                    "json" => AgentDefinitionLoader::from_json(&body),
                    _ => AgentDefinitionLoader::from_toml(&body),
                };
                (0, read.map(drop).map_err(|e| e.to_string()))
            } else if has("enrichment") {
                let read = serde_json::from_str::<ServerConfig>(&body);
                (1, read.map(drop).map_err(|e| e.to_string()))
            } else if ["provider", "urls", "generation", "research", "vector_db"]
                .into_iter()
                .chain(["anti_hallucination", "rag"])
                .any(has)
            {
                let format = match language {
                    "json" => ConfigFormat::Json,
                    _ => ConfigFormat::Toml,
                };
                let read = ConfigFile::parse(&body, format).and_then(|c| c.validate());
                (2, read.map_err(|e| e.to_string()))
            } else {
                continue;
            };
            read[kind] += 1;
            if let Err(e) = result {
                wrong.push(format!("{}:{line}: {e}", path.display()));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // If none was found, what is broken is how they are looked for
    assert!(read.iter().all(|n| *n > 0), "{read:?}");
}
