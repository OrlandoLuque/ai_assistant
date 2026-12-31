// Required Notice: Copyright (c) 2026 Orlando Jose Luque Moraira (Lander)
// Licensed under PolyForm Noncommercial 1.0.0 — see LICENSE file.

//! The part of TOML that the crate's own files use, read into a JSON value.
//!
//! One reader for [`ConfigFile`](crate::config_file::ConfigFile) and for the
//! agent definitions. Each had its own, and each was wrong in its way: one left
//! the comment after a value inside the value, and the other cut a prompt with a
//! `#` in it at the `#`.
//!
//! Read: `[table]`, `[table.inside]`, `[[array.of.tables]]`, strings in double or
//! single quotes, whole numbers, decimals, booleans, arrays on one line or
//! several, and comments. Not read, and an error that gives the line: inline
//! tables, strings of several lines and dates.

use serde_json::{Map, Value};

/// Reads `content`. The error says the line and what is wrong with it.
pub(crate) fn parse(content: &str) -> Result<Value, String> {
    let mut root = Map::new();
    // Where the keys go: the path of the last header
    let mut at: Vec<String> = Vec::new();
    let mut lines = content.lines().enumerate();

    while let Some((number, raw)) = lines.next() {
        let line = without_comment(raw).trim().to_string();
        let wrong = |what: &str| format!("line {}: {what}: {}", number + 1, raw.trim());
        if line.is_empty() {
            continue;
        }
        if let Some(name) = line.strip_prefix("[[").and_then(|l| l.strip_suffix("]]")) {
            at = path(name).ok_or_else(|| wrong("not the name of a table"))?;
            let (last, above) = at
                .split_last()
                .ok_or_else(|| wrong("a table with no name"))?;
            let table = table_at(&mut root, above).ok_or_else(|| wrong("not a table"))?;
            let list = table
                .entry(last.clone())
                .or_insert_with(|| Value::Array(Vec::new()));
            match list {
                Value::Array(items) => items.push(Value::Object(Map::new())),
                _ => return Err(wrong("it already has a value")),
            }
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            at = path(name).ok_or_else(|| wrong("not the name of a table"))?;
            table_at(&mut root, &at).ok_or_else(|| wrong("it already has a value"))?;
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err(wrong("neither a table nor `key = value`"));
        };
        let key = match path(key) {
            Some(parts) if parts.len() == 1 => parts[0].clone(),
            _ => return Err(wrong("not the name of a key")),
        };
        // An array may go on in the lines below
        let mut value = value.trim().to_string();
        while value.starts_with('[') && !closed(&value) {
            let Some((_, more)) = lines.next() else {
                return Err(wrong("the array is never closed"));
            };
            value.push(' ');
            value.push_str(without_comment(more).trim());
        }
        let value = value_of(&value).map_err(|what| wrong(&what))?;
        let table = table_at(&mut root, &at).ok_or_else(|| wrong("not a table"))?;
        if table.insert(key, value).is_some() {
            return Err(wrong("the key is twice"));
        }
    }
    Ok(Value::Object(root))
}

/// Writes a value as [`parse`] reads it. What is `null` is left out.
pub(crate) fn write(value: &Value) -> String {
    let mut out = String::new();
    if let Value::Object(root) = value {
        write_table(root, "", &mut out);
    }
    out
}

fn write_table(table: &Map<String, Value>, name: &str, out: &mut String) {
    let is_list_of_tables =
        |v: &Value| matches!(v, Value::Array(a) if a.first().is_some_and(Value::is_object));
    for (key, value) in table {
        if !value.is_null() && !value.is_object() && !is_list_of_tables(value) {
            out.push_str(&format!("{key} = {}\n", literal(value)));
        }
    }
    for (key, value) in table {
        let full = if name.is_empty() {
            key.clone()
        } else {
            format!("{name}.{key}")
        };
        match value {
            Value::Object(inner) => {
                out.push_str(&format!("\n[{full}]\n"));
                write_table(inner, &full, out);
            }
            Value::Array(items) if is_list_of_tables(value) => {
                for item in items.iter().filter_map(Value::as_object) {
                    out.push_str(&format!("\n[[{full}]]\n"));
                    write_table(item, &full, out);
                }
            }
            _ => {}
        }
    }
}

/// A value on one line.
pub(crate) fn literal(value: &Value) -> String {
    match value {
        Value::String(text) => {
            let mut out = String::from("\"");
            for c in text.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\t' => out.push_str("\\t"),
                    '\r' => out.push_str("\\r"),
                    c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
            out
        }
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(literal).collect();
            format!("[{}]", items.join(", "))
        }
        other => other.to_string(),
    }
}

/// `text` as a number, a boolean or an array. `None` when only quotes make it a
/// value.
pub(crate) fn bare_value(text: &str) -> Option<Value> {
    value_of(text).ok().filter(|v| !v.is_string())
}

/// The line up to its comment: a `#` inside quotes does not start one.
pub(crate) fn without_comment(line: &str) -> &str {
    match outside_quotes(line, |c| c == '#').next() {
        Some(i) => &line[..i],
        None => line,
    }
}

/// Where the characters that `wanted` accepts are, leaving out those in quotes.
fn outside_quotes<'a>(
    text: &'a str,
    wanted: impl Fn(char) -> bool + 'a,
) -> impl Iterator<Item = usize> + 'a {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    text.char_indices().filter_map(move |(i, c)| {
        match quote {
            Some(_) if escaped => escaped = false,
            Some('"') if c == '\\' => escaped = true,
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if wanted(c) => return Some(i),
            None => {}
        }
        None
    })
}

fn closed(array: &str) -> bool {
    let open = outside_quotes(array, |c| c == '[').count();
    open <= outside_quotes(array, |c| c == ']').count()
}

/// `a.b-c` as its parts. `None` when one is not a bare name.
fn path(name: &str) -> Option<Vec<String>> {
    let bare = |p: &str| {
        !p.is_empty()
            && p.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    };
    let parts: Vec<String> = name.split('.').map(|p| p.trim().to_string()).collect();
    parts.iter().all(|p| bare(p)).then_some(parts)
}

/// The table at `path`, made if it is not there. Through a list, its last table.
fn table_at<'a>(
    root: &'a mut Map<String, Value>,
    path: &[String],
) -> Option<&'a mut Map<String, Value>> {
    let mut table = root;
    for part in path {
        let next = table
            .entry(part.clone())
            .or_insert_with(|| Value::Object(Map::new()));
        table = match next {
            Value::Object(inner) => inner,
            Value::Array(items) => items.last_mut()?.as_object_mut()?,
            _ => return None,
        };
    }
    Some(table)
}

fn value_of(text: &str) -> Result<Value, String> {
    let text = text.trim();
    if text.starts_with("\"\"\"") || text.starts_with("'''") {
        return Err("a string of several lines is not read here".to_string());
    }
    if let Some(rest) = text.strip_prefix('"') {
        return string(rest);
    }
    if let Some(rest) = text.strip_prefix('\'') {
        return match rest.split_once('\'') {
            Some((inside, "")) => Ok(Value::String(inside.to_string())),
            _ => Err("the quotes do not close at the end of the value".to_string()),
        };
    }
    if text.starts_with('{') {
        return Err("an inline table is not read here; use a [table]".to_string());
    }
    if let Some(inside) = text.strip_prefix('[') {
        let inside = inside
            .strip_suffix(']')
            .ok_or("there is something after the array")?;
        let mut cuts: Vec<usize> = Vec::new();
        for i in outside_quotes(inside, |c| c == ',') {
            // A comma of an array inside this one is not of this one
            if closed(&inside[..i]) {
                cuts.push(i);
            }
        }
        cuts.push(inside.len());
        let mut items = Vec::new();
        let mut from = 0;
        for (n, to) in cuts.iter().enumerate() {
            let item = inside[from..*to].trim();
            from = to + 1;
            // `[1, 2,]` and `[]`
            if item.is_empty() && n + 1 == cuts.len() {
                continue;
            }
            items.push(value_of(item)?);
        }
        return Ok(Value::Array(items));
    }
    match text {
        "true" => return Ok(Value::Bool(true)),
        "false" => return Ok(Value::Bool(false)),
        "" => return Err("there is no value".to_string()),
        _ => {}
    }
    let digits = text.replace('_', "");
    if let Ok(whole) = digits.parse::<i64>() {
        return Ok(Value::from(whole));
    }
    // Rust reads `inf` and `nan` as numbers, and JSON has none of them
    let number = digits.parse::<f64>().ok();
    match number.and_then(serde_json::Number::from_f64) {
        Some(n) => Ok(Value::Number(n)),
        None => Err("not a value: a text goes in quotes".to_string()),
    }
}

/// What follows an opening `"`, up to the one that closes it.
fn string(rest: &str) -> Result<Value, String> {
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' if chars.as_str().is_empty() => return Ok(Value::String(out)),
            '"' => return Err("there is something after the quotes".to_string()),
            '\\' => match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('u') => {
                    let code: String = chars.by_ref().take(4).collect();
                    let c = u32::from_str_radix(&code, 16).ok().and_then(char::from_u32);
                    out.push(c.ok_or("\\u wants four digits of a character")?);
                }
                _ => {
                    return Err(
                        "an unknown escape; for a path, use single quotes or \\\\".to_string()
                    )
                }
            },
            c => out.push(c),
        }
    }
    Err("the quotes are not closed".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_comment_ends_the_value_and_a_hash_in_quotes_does_not() {
        let read =
            parse("model = \"llama3\"  # the small one\nprompt = \"write C# \\\"well\\\"\"\n");
        let want = json!({ "model": "llama3", "prompt": "write C# \"well\"" });
        assert_eq!(read, Ok(want));
    }

    #[test]
    fn tables_go_inside_tables_and_lists() {
        let text = "top = 1\n[rag.hybrid]\nweight = 0.6\n[[gates]]\nname = 'a'\n[[gates]]\nname = 'b'\n[gates.more]\non = true\n";
        let want = json!({
            "top": 1,
            "rag": { "hybrid": { "weight": 0.6 } },
            "gates": [{ "name": "a" }, { "name": "b", "more": { "on": true } }],
        });
        assert_eq!(parse(text), Ok(want));
    }

    #[test]
    fn an_array_may_take_several_lines() {
        let text = "a = [\n  \"x, y\", # one\n  [1, 2],\n]\nb = []\nc = 1_000\n";
        let want = json!({ "a": ["x, y", [1, 2]], "b": [], "c": 1000 });
        assert_eq!(parse(text), Ok(want));
    }

    #[test]
    fn what_it_does_not_read_is_an_error_with_its_line() {
        for (text, part) in [
            ("a = 1\nb = hello", "line 2: not a value"),
            ("a = 1\na = 2", "line 2: the key is twice"),
            ("a = { b = 1 }", "inline table"),
            ("a = \"\"\"x", "several lines"),
            ("a = \"C:\\data\"", "unknown escape"),
            ("a = \"x\" y", "after the quotes"),
            ("a = \"x", "not closed"),
            ("a = [1", "never closed"),
            ("just words", "neither a table"),
            ("[a b]", "name of a table"),
            ("a = nan", "not a value"),
            ("a =", "no value"),
            ("a = 1\n[a]", "already has a value"),
        ] {
            let error = parse(text).expect_err(text);
            assert!(error.contains(part), "{text:?} gave {error:?}");
        }
    }

    #[test]
    fn what_it_writes_it_reads() {
        let value = json!({
            "top": "tab\t \"quotes\" \\ # and a line\n",
            "list": ["a", 1, 0.5, true],
            "rag": { "on": true, "hybrid": { "weight": 0.25 } },
            "gates": [{ "name": "a" }, { "name": "b" }],
        });
        assert_eq!(parse(&write(&value)), Ok(value));
        assert_eq!(write(&json!({ "none": null })), "");
    }
}
