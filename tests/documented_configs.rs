// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! The configuration files that the documentation shows are read by the readers
//! they are for. Until V677 nothing opened them, and four of the runtimes guide
//! named keys that do not exist.
#![cfg(feature = "full")]

use ai_assistant::config_file::{ConfigFile, ConfigFormat};
use ai_assistant::server::ServerConfig;

/// The blocks of `language` in every document, with where they are.
fn blocks(language: &str) -> Vec<(String, String)> {
    let docs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(docs).expect("docs/") {
        let path = entry.expect("an entry").path();
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        // Those are the history, and say what was true then
        if !name.ends_with(".md") || name.starts_with("IMPROVEMENTS_") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a document");
        let mut block: Option<String> = None;
        for (number, line) in text.lines().enumerate() {
            match &mut block {
                Some(content) if line.trim_end() == "```" => {
                    found.push((format!("{name}:{number}"), std::mem::take(content)));
                    block = None;
                }
                Some(content) => {
                    content.push_str(line);
                    content.push('\n');
                }
                None if line.trim_end() == format!("```{language}") => block = Some(String::new()),
                None => {}
            }
        }
    }
    found
}

#[test]
fn the_documented_configuration_files_are_read() {
    const SECTIONS: [&str; 7] = [
        "provider",
        "urls",
        "generation",
        "rag",
        "anti_hallucination",
        "quality_gates",
        "research",
    ];
    let mut read = 0;
    for (place, text) in blocks("toml") {
        let is_ours = |l: &str| {
            let name = l.trim().trim_start_matches('[').trim_end_matches(']');
            l.starts_with('[') && SECTIONS.contains(&name)
        };
        if !text.lines().any(is_ours) {
            continue;
        }
        let config = ConfigFile::parse(&text, ConfigFormat::Toml);
        let config = config.unwrap_or_else(|e| panic!("{place}: {e}"));
        config.validate().unwrap_or_else(|e| panic!("{place}: {e}"));
        read += 1;
    }
    for (place, text) in blocks("json") {
        let value: serde_json::Value = match serde_json::from_str(&text) {
            Ok(value) => value,
            // With comments, or a fragment
            Err(_) => continue,
        };
        if value.get("enrichment").is_some() {
            let config: Result<ServerConfig, _> = serde_json::from_value(value);
            config.unwrap_or_else(|e| panic!("{place}: {e}"));
            read += 1;
        } else if value
            .get("provider")
            .is_some_and(|p| p.get("type").is_some())
        {
            ConfigFile::parse(&text, ConfigFormat::Json).unwrap_or_else(|e| panic!("{place}: {e}"));
            read += 1;
        }
    }
    assert!(read >= 9, "only {read} files were found in the documents");
}
