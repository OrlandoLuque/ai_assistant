//! XML/HTML helper functions for document parsing.

use std::sync::LazyLock;

use regex::Regex;

use super::types::DocumentMetadata;

/// Remove all XML/HTML tags from a string, preserving the text content.
/// Also decodes common HTML entities.
pub fn strip_xml_tags(xml: &str) -> String {
    // Remove script and style blocks entirely
    let script_re = Regex::new(r"(?is)<script[^>]*>.*?</script>").expect("valid regex");
    let cleaned = script_re.replace_all(xml, "");
    let style_re = Regex::new(r"(?is)<style[^>]*>.*?</style>").expect("valid regex");
    let cleaned = style_re.replace_all(&cleaned, "");

    // Replace <br>, <br/>, <br /> with newlines
    let br_re = Regex::new(r"(?i)<br\s*/?\s*>").expect("valid regex");
    let cleaned = br_re.replace_all(&cleaned, "\n");

    // Replace block-level closing tags with newlines for paragraph separation
    let block_re = Regex::new(r"(?i)</?(p|div|li|tr|blockquote|article|section|header|footer|nav|aside|main|figure|figcaption|details|summary|dd|dt)\s*[^>]*>").expect("valid regex");
    let cleaned = block_re.replace_all(&cleaned, "\n");

    // Remove all remaining tags
    let tag_re = Regex::new(r"<[^>]+>").expect("valid regex");
    let cleaned = tag_re.replace_all(&cleaned, "");

    decode_entities(&cleaned)
}

/// The text that `&amp;`, `&#233;` and the like stand for. One that is not known stays as
/// it is, and what comes out is not looked at again: `&amp;lt;` is `&lt;`.
pub(crate) fn decode_entities(text: &str) -> String {
    static ENTITY: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"&(#[xX]?[0-9a-fA-F]+|[a-z]+);").expect("valid regex"));
    if !text.contains('&') {
        return text.to_string();
    }
    let decoded = ENTITY.replace_all(text, |entity: &regex::Captures| {
        let known = match &entity[1] {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" | "#160" => Some(' '),
            "mdash" => Some('\u{2014}'),
            "ndash" => Some('\u{2013}'),
            "hellip" => Some('\u{2026}'),
            "copy" => Some('\u{00A9}'),
            "reg" => Some('\u{00AE}'),
            number => number.strip_prefix('#').and_then(|number| {
                let code = match number.strip_prefix(['x', 'X']) {
                    Some(hex) => u32::from_str_radix(hex, 16),
                    None => number.parse(),
                };
                char::from_u32(code.ok()?)
            }),
        };
        known.map_or_else(|| entity[0].to_string(), String::from)
    });
    decoded.into_owned()
}

/// Finds the elements with a name, with a prefix or without it. One inside another of
/// the same name is not told apart.
#[cfg(any(feature = "documents", test))]
pub(crate) struct Tag(Regex);

#[cfg(any(feature = "documents", test))]
impl Tag {
    pub(crate) fn new(name: &str) -> Self {
        let name = regex::escape(name);
        let element = format!(r"(?s)<(?:\w+:)?{name}(\s[^>]*?)?(?:/>|>(.*?)</(?:\w+:)?{name}\s*>)");
        Self(Regex::new(&element).expect("valid regex"))
    }

    /// The attributes of each element and what is inside it.
    pub(crate) fn find_in<'a>(&'a self, xml: &'a str) -> impl Iterator<Item = (&'a str, &'a str)> {
        self.0.captures_iter(xml).map(|element| {
            let part = |i| element.get(i).map_or("", |part| part.as_str());
            (part(1), part(2))
        })
    }
}

/// The value of an attribute, as it is written.
#[cfg(any(feature = "documents", test))]
pub(crate) fn attribute<'a>(attributes: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = attributes;
    while let Some((said, value)) = rest.split_once('=') {
        let value = value.trim_start();
        let mark = value.chars().next().filter(|c| matches!(c, '"' | '\''))?;
        let (value, after) = value[1..].split_once(mark)?;
        if said.trim() == name {
            return Some(value);
        }
        rest = after;
    }
    None
}

/// Extract all text content found between opening and closing instances of the given tag.
/// For example, `extract_xml_text(xml, "title")` finds all `<title>...</title>` occurrences.
pub fn extract_xml_text(xml: &str, tag: &str) -> Vec<String> {
    let escaped_tag = regex::escape(tag);
    let pattern = format!(r"(?s)<{}[^>]*>(.*?)</{}>", escaped_tag, escaped_tag);
    let re = Regex::new(&pattern).expect("valid regex");

    re.captures_iter(xml)
        .map(|caps| {
            let inner = &caps[1];
            let text = strip_xml_tags(inner);
            text.trim().to_string()
        })
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extract common metadata elements from an XML document (Dublin Core, etc.).
pub fn extract_xml_metadata(xml: &str) -> DocumentMetadata {
    let mut meta = DocumentMetadata::default();

    // Title
    let titles = extract_xml_text(xml, "dc:title");
    if let Some(t) = titles.into_iter().next() {
        meta.title = Some(t);
    }
    // Fallback to <title>
    if meta.title.is_none() {
        let titles = extract_xml_text(xml, "title");
        if let Some(t) = titles.into_iter().next() {
            meta.title = Some(t);
        }
    }

    // Authors
    let creators = extract_xml_text(xml, "dc:creator");
    if !creators.is_empty() {
        meta.authors = creators;
    }

    // Language
    let langs = extract_xml_text(xml, "dc:language");
    if let Some(l) = langs.into_iter().next() {
        meta.language = Some(l);
    }

    // Date
    let dates = extract_xml_text(xml, "dc:date");
    if let Some(d) = dates.into_iter().next() {
        meta.date = Some(d);
    }
    // Fallback to dcterms:modified
    if meta.date.is_none() {
        let modified = extract_xml_text(xml, "dcterms:modified");
        if let Some(m) = modified.into_iter().next() {
            meta.date = Some(m);
        }
    }

    // Description
    let descs = extract_xml_text(xml, "dc:description");
    if let Some(d) = descs.into_iter().next() {
        meta.description = Some(d);
    }

    // Publisher
    let pubs = extract_xml_text(xml, "dc:publisher");
    if let Some(p) = pubs.into_iter().next() {
        meta.publisher = Some(p);
    }

    meta
}

/// Normalize text: collapse multiple whitespace into single spaces within lines,
/// collapse multiple blank lines into at most two newlines, and trim.
pub fn normalize_text(text: &str) -> String {
    // Replace \r\n with \n
    let text = text.replace("\r\n", "\n");

    // Collapse multiple spaces/tabs within lines (but preserve newlines)
    let space_re = Regex::new(r"[^\S\n]+").expect("valid regex");
    let text = space_re.replace_all(&text, " ");

    // Collapse 3+ newlines into 2
    let newline_re = Regex::new(r"\n{3,}").expect("valid regex");
    let text = newline_re.replace_all(&text, "\n\n");

    // Trim each line
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).collect();
    let text = lines.join("\n");

    // Trim the whole result
    text.trim().to_string()
}

/// Extract the first heading (h1-h6) text from an HTML/XHTML document.
///
/// Only the EPUB reader calls it, and that reader is behind `documents`; since
/// V517 this module also compiles under `vision` alone, where it would be dead.
#[cfg(any(feature = "documents", test))]
pub(crate) fn extract_first_heading(html: &str) -> Option<String> {
    let heading_re = Regex::new(r"(?is)<h[1-6][^>]*>(.*?)</h[1-6]>").expect("valid regex");
    if let Some(caps) = heading_re.captures(html) {
        let text = strip_xml_tags(&caps[1]);
        let text = text.trim().to_string();
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entity_is_decoded_once() {
        assert_eq!(decode_entities("a &amp;lt; b"), "a &lt; b");
        assert_eq!(decode_entities("&lt;&#233;&#xE9;&hellip;&#160;"), "<éé… ");
        assert_eq!(
            decode_entities("&unknown; &#xD800; & Co;"),
            "&unknown; &#xD800; & Co;"
        );
        assert_eq!(strip_xml_tags("<p>5 &amp;gt; 3</p>").trim(), "5 &gt; 3");
    }

    #[test]
    fn an_element_is_found_by_its_whole_name() {
        let xml = r#"<x:col a="1"/><x:c a = "2" b='3>'/><c>one</c><x:c d="4">two</x:c>"#;
        let tag = Tag::new("c");
        let found: Vec<_> = tag
            .find_in(&xml.replace("3>", "3"))
            .map(|(_, i)| i.to_string())
            .collect();
        assert_eq!(found, ["", "one", "two"]);
        assert_eq!(attribute(r#" a = "2" b='3'"#, "b"), Some("3"));
        assert_eq!(attribute(r#" ab="2""#, "b"), None);
        assert_eq!(attribute(r#" b=2"#, "b"), None);
    }
}
