// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! Configuration file operations: show, get, set, diff, export, import.
//!
//! Works with the project's TOML/JSON configuration files and provides
//! redaction of secrets, hot-reload awareness, and cross-format export.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::config_file::{ConfigFile, ConfigFormat};
use crate::error::ConfigError::InvalidValue;
use crate::simple_toml;

/// Result of setting a config value.
#[derive(Debug, Clone)]
pub struct SetResult {
    /// Previous value (empty if the key was new).
    pub old_value: String,
    /// New value that was written.
    pub new_value: String,
    /// Whether the change requires a restart to take effect.
    pub needs_restart: bool,
}

/// A single difference between two config files.
#[derive(Debug, Clone)]
pub struct ConfigDiff {
    /// TOML section (e.g. "provider", "generation").
    pub section: String,
    /// Key within the section.
    pub key: String,
    /// Value in file A (empty if absent).
    pub value_a: String,
    /// Value in file B (empty if absent).
    pub value_b: String,
}

// Keys whose changes can be applied without restart (hot-reloadable).
const HOT_RELOAD_KEYS: &[&str] = &[
    "generation.temperature",
    "generation.max_tokens",
    "generation.top_p",
    "generation.max_history",
    "logging.level",
    "cache.enabled",
    "cache.max_entries",
];

// Keys that contain secrets and should be redacted.
const SECRET_KEYS: &[&str] = &["api_key", "secret", "password", "token"];

/// Load and display a configuration file with optional secret redaction.
///
/// Returns a human-readable formatted string of the configuration.
pub fn show_config(path: &Path, redact: bool) -> Result<String, String> {
    let content = read(path)?;
    if !redact {
        return Ok(content);
    }
    if format_of(path, &content) == ConfigFormat::Json {
        let mut value = read_value(path)?;
        redact_value(&mut value);
        return serde_json::to_string_pretty(&value).map_err(|e| e.to_string());
    }
    Ok(redact_secrets(&content))
}

/// Read a specific dotted key from a config file (e.g. "provider.model").
pub fn get_config_value(path: &Path, key: &str) -> Result<String, String> {
    flat_pairs(&read_value(path)?)
        .get(key)
        .cloned()
        .ok_or_else(|| format!("Key '{}' not found in {}", key, path.display()))
}

/// Set a specific dotted key in a config file.
///
/// The key is changed where it is, or added at the end of its section, and the
/// rest of a TOML file stays as it was, comments included. What would leave a file
/// that cannot be read ---a key that does not exist, a text where a number goes---
/// is an error, and nothing is written.
///
/// Returns a [`SetResult`] indicating the old value and whether a restart is needed.
pub fn set_config_value(path: &Path, key: &str, value: &str) -> Result<SetResult, String> {
    let mut results = set_config_values(path, &[(key, value)])?;
    results
        .pop()
        .ok_or_else(|| format!("{key} was not changed"))
}

/// Set several keys, all of them or none: if one is wrong nothing is written.
///
/// Each one is changed as [`set_config_value`] says, in this order.
pub fn set_config_values(path: &Path, values: &[(&str, &str)]) -> Result<Vec<SetResult>, String> {
    let mut content = read(path)?;
    let format = format_of(path, &content);
    let mut results = Vec::new();
    for (key, value) in values {
        let old = flat_pairs(&value_in(&content, format, path)?);
        content = with_value(&content, format, key, value)?;
        results.push(SetResult {
            old_value: old.get(*key).cloned().unwrap_or_default(),
            new_value: value.to_string(),
            needs_restart: !HOT_RELOAD_KEYS.contains(key),
        });
    }
    std::fs::write(path, &content)
        .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;
    Ok(results)
}

/// The text of the file with one key changed.
fn with_value(
    content: &str,
    format: ConfigFormat,
    key: &str,
    value: &str,
) -> Result<String, String> {
    let changed = |value: &Value| -> Result<String, String> {
        let new = match format {
            ConfigFormat::Json => set_in_json(content, key, value)?,
            ConfigFormat::Toml => rebuild_config(content, key, &simple_toml::literal(value)),
        };
        let read = ConfigFile::parse(&new, format).map_err(|e| e.to_string())?;
        match read.validate() {
            // The two weights of the hybrid search add up to 1 and are changed one
            // by one: only what is wrong with this key stops it
            Err(crate::error::AiError::Config(e @ InvalidValue { .. })) if matches!(&e, InvalidValue { field, .. } if field == key) => {
                Err(e.to_string())
            }
            _ => Ok(new),
        }
    };
    // `7` is a number, unless the key wants a text: a model can be called `7`
    let text = Value::String(value.to_string());
    match simple_toml::bare_value(value) {
        Some(bare) => changed(&bare).or_else(|error| changed(&text).map_err(|_| error)),
        None => changed(&text),
    }
    .map_err(|e| format!("{key} was not changed: {e}"))
}

/// Compare two config files and return the differences.
pub fn diff_configs(path_a: &Path, path_b: &Path) -> Vec<ConfigDiff> {
    let pairs = |path| read_value(path).map(|v| flat_pairs(&v)).unwrap_or_default();
    let (pairs_a, pairs_b) = (pairs(path_a), pairs(path_b));

    let mut diffs = Vec::new();

    // All keys from both sides
    let mut all_keys: Vec<String> = pairs_a.keys().chain(pairs_b.keys()).cloned().collect();
    all_keys.sort();
    all_keys.dedup();

    for key in &all_keys {
        let va = pairs_a.get(key.as_str()).cloned().unwrap_or_default();
        let vb = pairs_b.get(key.as_str()).cloned().unwrap_or_default();

        if va != vb {
            let (section, subkey) = split_key(key);
            diffs.push(ConfigDiff {
                section,
                key: subkey,
                value_a: va,
                value_b: vb,
            });
        }
    }

    diffs
}

/// Export a config file to a different format.
///
/// Supported formats: `"toml"`, `"json"`.
pub fn export_config(path: &Path, format: &str, output: &Path) -> Result<(), String> {
    let config = ConfigFile::load(path).map_err(|e| format!("Failed to load config: {}", e))?;

    let target_format = match format.to_lowercase().as_str() {
        "toml" => ConfigFormat::Toml,
        "json" => ConfigFormat::Json,
        _ => {
            return Err(format!(
                "Unsupported export format: '{}'. Use 'toml' or 'json'",
                format
            ))
        }
    };

    let content = config
        .serialize(target_format)
        .map_err(|e| format!("Serialization failed: {}", e))?;

    std::fs::write(output, content)
        .map_err(|e| format!("Failed to write {}: {}", output.display(), e))?;

    Ok(())
}

/// Import a config file with validation warnings.
///
/// Loads the source, validates it, and writes it to the output path.
/// Returns a list of validation warnings (empty if valid).
pub fn import_config(input: &Path, output: &Path) -> Result<Vec<String>, String> {
    let config = ConfigFile::load(input)
        .map_err(|e| format!("Failed to load {}: {}", input.display(), e))?;

    let mut warnings = Vec::new();

    match config.validate_detailed() {
        Ok(()) => {}
        Err(errors) => {
            for err in &errors {
                warnings.push(format!("{}", err));
            }
        }
    }

    // Saving never writes the key (see `ProviderConfig::api_key`)
    if config.provider.api_key.is_some() {
        warnings.push("provider.api_key is not copied: set it in the new file".to_string());
    }

    config
        .save(output)
        .map_err(|e| format!("Failed to save {}: {}", output.display(), e))?;

    Ok(warnings)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))
}

fn format_of(path: &Path, content: &str) -> ConfigFormat {
    ConfigFormat::from_path(path).unwrap_or_else(|| ConfigFormat::from_content(content))
}

fn read_value(path: &Path) -> Result<Value, String> {
    let content = read(path)?;
    value_in(&content, format_of(path, &content), path)
}

fn value_in(content: &str, format: ConfigFormat, path: &Path) -> Result<Value, String> {
    match format {
        ConfigFormat::Json => serde_json::from_str(content).map_err(|e| e.to_string()),
        ConfigFormat::Toml => simple_toml::parse(content),
    }
    .map_err(|e| format!("Failed to read {}: {}", path.display(), e))
}

/// The values as "section.key" -> "value", texts without their quotes.
fn flat_pairs(value: &Value) -> BTreeMap<String, String> {
    fn walk(value: &Value, name: &str, pairs: &mut BTreeMap<String, String>) {
        match value {
            Value::Object(table) => {
                for (key, value) in table {
                    let full = if name.is_empty() {
                        key.clone()
                    } else {
                        format!("{name}.{key}")
                    };
                    walk(value, &full, pairs);
                }
            }
            Value::Null => {}
            Value::String(text) => {
                pairs.insert(name.to_string(), text.clone());
            }
            other => {
                pairs.insert(name.to_string(), simple_toml::literal(other));
            }
        }
    }
    let mut pairs = BTreeMap::new();
    walk(value, "", &mut pairs);
    pairs
}

fn set_in_json(content: &str, key: &str, new_value: &Value) -> Result<String, String> {
    let mut root: Value = serde_json::from_str(content).map_err(|e| e.to_string())?;
    let mut at = &mut root;
    let (sections, bare_key) = split_key(key);
    for part in sections.split('.').filter(|p| !p.is_empty()) {
        let table = at.as_object_mut().ok_or("it is not inside a section")?;
        at = table
            .entry(part)
            .or_insert_with(|| Value::Object(Default::default()));
    }
    let table = at.as_object_mut().ok_or("it is not inside a section")?;
    table.insert(bare_key, new_value.clone());
    serde_json::to_string_pretty(&root).map_err(|e| e.to_string())
}

/// A TOML file with one key changed. `literal` is written as it is.
fn rebuild_config(original: &str, changed_key: &str, literal: &str) -> String {
    let (section, bare_key) = split_key(changed_key);
    let new_line = format!("{bare_key} = {literal}");
    let mut lines: Vec<String> = original.lines().map(str::to_string).collect();

    let mut inside = section.is_empty();
    // After the last line of the section that says something
    let mut end_of_section = inside.then_some(0);
    for (i, line) in lines.iter().enumerate() {
        let code = simple_toml::without_comment(line);
        let trimmed = code.trim();
        if let Some(name) = trimmed.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            inside = name.trim() == section;
        } else if inside
            && trimmed
                .split_once('=')
                .is_some_and(|(k, _)| k.trim() == bare_key)
        {
            let indent = &line[..line.len() - line.trim_start().len()];
            let comment = &line[code.len()..];
            let gap = if comment.is_empty() { "" } else { " " };
            lines[i] = format!("{indent}{new_line}{gap}{comment}");
            return lines.join("\n") + "\n";
        }
        if inside && !trimmed.is_empty() {
            end_of_section = Some(i + 1);
        }
    }
    match end_of_section {
        Some(i) => lines.insert(i, new_line),
        None => lines.extend([String::new(), format!("[{section}]"), new_line]),
    }
    lines.join("\n") + "\n"
}

/// Split "section.key" into ("section", "key"). If no dot, section is "".
fn split_key(key: &str) -> (String, String) {
    if let Some(dot) = key.rfind('.') {
        (key[..dot].to_string(), key[dot + 1..].to_string())
    } else {
        (String::new(), key.to_string())
    }
}

/// `api_key`, `auth_token`… and not `max_tokens`, which is a number of them.
fn is_secret(key: &str) -> bool {
    let key = key.trim().to_lowercase();
    SECRET_KEYS
        .iter()
        .any(|k| key.ends_with(k) || (*k != "token" && key.contains(k)))
}

/// Redact secret values in a TOML string.
fn redact_secrets(content: &str) -> String {
    let mut result = String::new();
    for line in content.lines() {
        match line.split_once('=') {
            Some((key, _)) if is_secret(key) => {
                result.push_str(key);
                result.push_str("= \"***REDACTED***\"");
            }
            _ => result.push_str(line),
        }
        result.push('\n');
    }
    result
}

fn redact_value(value: &mut Value) {
    match value {
        Value::Object(table) => {
            for (key, value) in table.iter_mut() {
                if is_secret(key) && !value.is_null() {
                    *value = Value::from("***REDACTED***");
                } else {
                    redact_value(value);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(redact_value),
        _ => {}
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_config(content: &str) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        path.push(format!("ai_setup_test_{}.toml", uuid::Uuid::new_v4()));
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        path
    }

    #[test]
    fn test_show_config_redact() {
        let cfg = temp_config(
            "[provider]\ntype = \"ollama\"\nmodel = \"llama3\"\napi_key = \"sk-secret123\"\n",
        );
        let output = show_config(&cfg, true).unwrap();
        assert!(
            output.contains("***REDACTED***"),
            "api_key should be redacted"
        );
        assert!(!output.contains("sk-secret123"), "Secret should not appear");
        assert!(output.contains("ollama"), "Non-secret values should remain");
        let _ = std::fs::remove_file(&cfg);
    }

    #[test]
    fn test_get_and_set_config_value() {
        let cfg = temp_config(
            "[provider]\ntype = \"ollama\"\nmodel = \"llama3\"\n\n[generation]\ntemperature = 0.7\n",
        );

        let val = get_config_value(&cfg, "provider.model").unwrap();
        assert_eq!(val, "llama3");

        let result = set_config_value(&cfg, "provider.model", "mistral").unwrap();
        assert_eq!(result.old_value, "llama3");
        assert_eq!(result.new_value, "mistral");
        assert!(result.needs_restart, "provider.model is not hot-reloadable");

        // Verify the change persisted
        let val2 = get_config_value(&cfg, "provider.model").unwrap();
        assert_eq!(val2, "mistral");

        let _ = std::fs::remove_file(&cfg);
    }

    #[test]
    fn a_value_goes_in_its_section_with_its_kind_and_the_comments_stay() {
        let cfg = temp_config(
            "# mine\n[provider]\nmodel = \"llama3\" # the small one\n\n[generation]\nmax_history = 5\n",
        );
        set_config_value(&cfg, "provider.model", "7").unwrap();
        set_config_value(&cfg, "provider.type", "vllm").unwrap();
        set_config_value(&cfg, "generation.temperature", "0.5").unwrap();
        set_config_value(&cfg, "rag.append_only", "true").unwrap();
        let text = std::fs::read_to_string(&cfg).unwrap();
        let _ = std::fs::remove_file(&cfg);
        assert_eq!(
            text,
            "# mine\n[provider]\nmodel = \"7\" # the small one\ntype = \"vllm\"\n\n\
             [generation]\nmax_history = 5\ntemperature = 0.5\n\n[rag]\nappend_only = true\n"
        );
    }

    #[test]
    fn what_would_break_the_file_is_not_written() {
        let before = "[generation]\ntemperature = 0.7\n";
        let cfg = temp_config(before);
        for (key, value) in [
            ("generation.temperature", "warm"),
            ("generation.temperature", "9"),
            ("generation.temprature", "0.5"),
            ("provider.type", "olama"),
        ] {
            let error = set_config_value(&cfg, key, value).expect_err(value);
            assert!(error.contains("was not changed"), "{error}");
        }
        let after = std::fs::read_to_string(&cfg).unwrap();
        let _ = std::fs::remove_file(&cfg);
        assert_eq!(after, before);
    }

    #[test]
    fn several_keys_are_changed_together_or_not_at_all() {
        let before = "# mine\n[security]\naudit_logging = true\n";
        let cfg = temp_config(before);
        let wrong = [("provider.model", "a"), ("generation.temperature", "9")];
        assert!(set_config_values(&cfg, &wrong).is_err());
        assert_eq!(std::fs::read_to_string(&cfg).unwrap(), before);
        let model = r#"C:\models\a "b".gguf"#;
        let right = [("provider.model", model), ("cache.max_entries", "5")];
        let results = set_config_values(&cfg, &right).unwrap();
        assert_eq!(results.len(), 2);
        let text = std::fs::read_to_string(&cfg).unwrap();
        let config = ConfigFile::load(&cfg).unwrap();
        let _ = std::fs::remove_file(&cfg);
        assert!(text.starts_with(before), "{text}");
        assert_eq!(config.provider.model, model);
        assert_eq!(config.cache.max_entries, 5);
    }

    #[test]
    fn a_json_file_is_shown_without_its_key_and_changed_as_json() {
        let cfg = std::env::temp_dir().join(format!("ai_setup_{}.json", uuid::Uuid::new_v4()));
        let text = r#"{ "provider": { "type": "openai", "api_key": "sk-secret123" },
            "generation": { "max_tokens": 300 } }"#;
        std::fs::write(&cfg, text).unwrap();
        let shown = show_config(&cfg, true).unwrap();
        assert!(!shown.contains("sk-secret123"), "{shown}");
        assert!(shown.contains("300"), "{shown}");
        set_config_value(&cfg, "rag.top_k", "9").unwrap();
        assert_eq!(get_config_value(&cfg, "rag.top_k").unwrap(), "9");
        let config = ConfigFile::load(&cfg).unwrap();
        let _ = std::fs::remove_file(&cfg);
        assert_eq!(config.rag.top_k, 9);
        assert_eq!(config.provider.api_key.as_deref(), Some("sk-secret123"));
    }

    #[test]
    fn test_diff_configs() {
        let cfg_a = temp_config(
            "[provider]\ntype = \"ollama\"\nmodel = \"llama3\"\n\n[generation]\ntemperature = 0.7\n",
        );
        let cfg_b = temp_config(
            "[provider]\ntype = \"ollama\"\nmodel = \"mistral\"\n\n[generation]\ntemperature = 0.9\n",
        );

        let diffs = diff_configs(&cfg_a, &cfg_b);
        assert!(
            diffs.len() >= 2,
            "Should have at least 2 diffs, got {}",
            diffs.len()
        );

        let model_diff = diffs.iter().find(|d| d.key == "model");
        assert!(model_diff.is_some(), "Should find model diff");
        let md = model_diff.unwrap();
        assert_eq!(md.value_a, "llama3");
        assert_eq!(md.value_b, "mistral");

        let _ = std::fs::remove_file(&cfg_a);
        let _ = std::fs::remove_file(&cfg_b);
    }

    #[test]
    fn test_export_import_roundtrip() {
        let cfg = temp_config(
            "[provider]\ntype = \"ollama\"\nmodel = \"llama3\"\n\n[generation]\ntemperature = 0.7\n",
        );
        let json_out = {
            let mut p = std::env::temp_dir();
            p.push(format!("ai_setup_export_{}.json", uuid::Uuid::new_v4()));
            p
        };

        export_config(&cfg, "json", &json_out).unwrap();
        let json_content = std::fs::read_to_string(&json_out).unwrap();
        assert!(
            json_content.contains("ollama"),
            "JSON export should contain provider type"
        );

        // Import back
        let reimport = {
            let mut p = std::env::temp_dir();
            p.push(format!("ai_setup_reimport_{}.json", uuid::Uuid::new_v4()));
            p
        };
        let _warnings = import_config(&json_out, &reimport).unwrap();
        // Warnings may or may not be empty depending on defaults — just check it succeeded

        let _ = std::fs::remove_file(&cfg);
        let _ = std::fs::remove_file(&json_out);
        let _ = std::fs::remove_file(&reimport);
    }
}
