//! Small UTF-8-safe string helpers (V170).
//!
//! The audit found ~90 reachable panics of the form `&s[..n]` /
//! `String::truncate(n)` where `n` is a byte offset that can fall inside a
//! multi-byte UTF-8 character (very common for accented / CJK / emoji text),
//! crashing the process. These helpers truncate on a char boundary instead.

/// Largest byte index `<= max` that is a valid char boundary of `s`.
///
/// Stable-Rust equivalent of the nightly `str::floor_char_boundary`.
pub fn floor_char_boundary(s: &str, max: usize) -> usize {
    if max >= s.len() {
        return s.len();
    }
    let mut i = max;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Truncate `s` to at most `max` bytes **without** splitting a UTF-8 char.
/// Never panics. Returns the whole string when `max >= s.len()`.
pub fn truncate_str(s: &str, max: usize) -> &str {
    &s[..floor_char_boundary(s, max)]
}

/// A text as one field of a CSV file: between quotes if it has a comma, a quote or
/// a line break. One that a spreadsheet would take for a formula (it starts with
/// `=`, `+`, `-`, `@`, a tab or a carriage return) gets an apostrophe before it:
/// the quotes alone do not stop a spreadsheet from running it.
pub fn csv_field(text: &str) -> String {
    let guard = if text.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        "'"
    } else {
        ""
    };
    if guard.is_empty() && !text.contains([',', '"', '\n', '\r']) {
        return text.to_string();
    }
    format!("\"{guard}{}\"", text.replace('"', "\"\""))
}

/// Truncate a `String` in place to at most `max` bytes on a char boundary.
/// Never panics (unlike `String::truncate`, which panics off-boundary).
pub fn truncate_string(s: &mut String, max: usize) {
    let cut = floor_char_boundary(s, max);
    s.truncate(cut);
}

/// Case-insensitive substring search that returns the `[start, end)` byte
/// range **of the original `haystack`** (not of a lowercased copy).
///
/// The audit found many panics of the form
/// `let lo = s.to_lowercase(); let p = lo.find(x); &s[p..]` — `p` is a byte
/// offset into the *lowercased* copy but is used to slice the *original*,
/// and `to_lowercase()` is not length-preserving, so `p` can land inside a
/// multi-byte char and panic. This walks the original directly, so the
/// returned offsets are always valid char boundaries of `haystack`.
pub fn find_ci_range(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    let needle_lower = needle.to_lowercase();
    if needle_lower.is_empty() {
        return Some((0, 0));
    }
    for (start, _) in haystack.char_indices() {
        // Accumulate the lowercased haystack char-by-char from `start` until
        // it reaches (or overshoots) the needle length, then compare.
        let mut acc = String::new();
        for (off, ch) in haystack[start..].char_indices() {
            acc.extend(ch.to_lowercase());
            if acc.len() >= needle_lower.len() {
                if acc == needle_lower {
                    return Some((start, start + off + ch.len_utf8()));
                }
                break;
            }
        }
    }
    None
}

/// Case-insensitive `find` returning the start byte offset in the original
/// `haystack`. See [`find_ci_range`].
pub fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    find_ci_range(haystack, needle).map(|(s, _)| s)
}

/// Case-insensitive `rfind`: the `[start, end)` byte range **of the original
/// `haystack`** of the *last* case-insensitive occurrence of `needle`.
/// Same char-boundary guarantee as [`find_ci_range`].
pub fn rfind_ci_range(haystack: &str, needle: &str) -> Option<(usize, usize)> {
    let mut best = None;
    let mut start = 0;
    while start <= haystack.len() {
        let Some((rel_start, rel_end)) = find_ci_range(&haystack[start..], needle) else {
            break;
        };
        let abs = (start + rel_start, start + rel_end);
        best = Some(abs);
        // Advance one char past this match's start to look for a later one.
        let step = haystack[abs.0..]
            .chars()
            .next()
            .map(|c| c.len_utf8())
            .unwrap_or(1);
        start = abs.0 + step;
    }
    best
}

/// Case-insensitive `rfind` returning the start byte offset in the original
/// `haystack` of the last match. See [`rfind_ci_range`].
pub fn rfind_ci(haystack: &str, needle: &str) -> Option<usize> {
    rfind_ci_range(haystack, needle).map(|(s, _)| s)
}

/// Whether `needle` is in `haystack` as words of their own: `sk-` is in
/// `key: sk-abc` and not in `task-based`. A plural `s` after the needle counts.
///
/// Both are compared as they come; lower-case them first to ignore case. An end
/// of the needle that is not a letter or a digit asks for no boundary there.
pub fn contains_words(haystack: &str, needle: &str) -> bool {
    let (Some(first), Some(last)) = (needle.chars().next(), needle.chars().next_back()) else {
        return false;
    };
    haystack.match_indices(needle).any(|(at, _)| {
        let before = haystack[..at].chars().next_back();
        let rest = &haystack[at + needle.len()..];
        let ends = |s: &str| !s.starts_with(char::is_alphanumeric);
        let left = !first.is_alphanumeric() || !before.is_some_and(char::is_alphanumeric);
        let right =
            !last.is_alphanumeric() || ends(rest) || rest.strip_prefix('s').is_some_and(ends);
        left && right
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_inside_another_is_not_that_word() {
        for (text, word, found) in [
            ("key: sk-abc", "sk-", true),
            ("a task-based plan", "sk-", false),
            ("the secret is", "secret", true),
            ("two secrets", "secret", true),
            ("a secretary", "secret", false),
            ("was dancing", "as dan", false),
            ("openai_api_key=1", "api_key", true),
            ("el año", "año", true),
            ("", "a", false),
            ("a", "", false),
        ] {
            assert_eq!(contains_words(text, word), found, "{word:?} in {text:?}");
        }
    }

    /// The insides of the ordinary string literals that open and close on one
    /// line, honouring `\"` and `\\`. A plain split on `"` misreads every
    /// line holding an escaped quote --- the Python fixtures of the harness
    /// have many --- and turns code between literals into "text".
    fn string_insides(line: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut chars = line.chars().peekable();
        let mut current: Option<String> = None;
        while let Some(c) = chars.next() {
            match current.as_mut() {
                None => {
                    if c == '/' && chars.peek() == Some(&'/') {
                        break;
                    }
                    if c == '\'' {
                        // `'"'` and `'\"'` must not open a string.
                        let rest: Vec<char> = chars.clone().take(3).collect();
                        if rest.first() == Some(&'\\') && rest.get(2) == Some(&'\'') {
                            chars.nth(2);
                        } else if rest.get(1) == Some(&'\'') {
                            chars.nth(1);
                        }
                    } else if c == '"' {
                        current = Some(String::new());
                    }
                }
                Some(text) => match c {
                    '\\' => {
                        text.push(c);
                        if let Some(next) = chars.next() {
                            text.push(next);
                        }
                    }
                    '"' => {
                        if let Some(done) = current.take() {
                            out.push(done);
                        }
                    }
                    _ => text.push(c),
                },
            }
        }
        out
    }

    /// No string literal in `src/` swallowed the indentation of a line.
    ///
    /// A literal continued with `\` and then joined by `cargo fmt` keeps the
    /// second line's indentation inside the string: «Rebuild with it enabled,
    /// (eighteen spaces) or convert the file first.» reached users of the
    /// tabular module that way, and twelve more were found the same night
    /// (V510, 2026-12-08), most of them test messages that nobody reads until
    /// the test fails. It compiles, and every test on the CONTENT passes.
    ///
    /// The shape: a lowercase word or punctuation, ten or more spaces, a
    /// lowercase word, not after a `\n`, with a SENTENCE before it. Aligned
    /// columns --- `  --json        machine-readable`, `Key:      {}` --- have a
    /// single word before their padding or end it at a placeholder, so they
    /// do not match. The first version skipped every literal that starts with
    /// spaces instead, and that missed one of the thirteen: an indented line of
    /// `ai_local_infer_audit`'s output. Measured rather than assumed: with
    /// this rule, the tree as it was before V510 gives exactly the thirteen.
    #[test]
    fn no_string_in_the_source_swallowed_an_indentation() {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                    out.push(path);
                }
            }
        }
        let mut files = Vec::new();
        walk(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut files,
        );
        assert!(
            files.len() > 500,
            "only {} source files were read",
            files.len()
        );

        let mut found = Vec::new();
        for file in &files {
            let Ok(text) = std::fs::read_to_string(file) else {
                continue;
            };
            for (n, line) in text.lines().enumerate() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for inside in string_insides(line) {
                    let b = inside.as_bytes();
                    let mut i = 0;
                    while i < b.len() {
                        if b[i] != b' ' {
                            i += 1;
                            continue;
                        }
                        let start = i;
                        while i < b.len() && b[i] == b' ' {
                            i += 1;
                        }
                        let run = i - start;
                        let before = if start > 0 { b[start - 1] } else { b' ' };
                        let after = if i < b.len() { b[i] } else { b' ' };
                        // The two characters `\` and `n` as written in the
                        // source, not a newline byte: this reads source text.
                        let after_newline = start >= 2 && &b[start - 2..start] == b"\\n";
                        // A column has ONE word before its padding (`--json`,
                        // `Key:`); a swallowed indentation has a sentence.
                        let is_column = !inside[..start].trim().contains(' ');
                        if run >= 10
                            && !after_newline
                            && !is_column
                            && (before.is_ascii_lowercase() || b",;:)".contains(&before))
                            && after.is_ascii_lowercase()
                        {
                            found.push(format!("{}:{}", file.display(), n + 1));
                        }
                    }
                }
            }
        }
        assert!(
            found.is_empty(),
            "indentation inside a string literal: {found:#?}"
        );
    }

    #[test]
    fn find_ci_handles_multibyte_prefix() {
        // 'ẞ' (3 bytes) lowercases to 'ß' (2 bytes): offsets diverge.
        let hay = "ẞ start INPUT rest";
        let (s, e) = find_ci_range(hay, "input").unwrap();
        assert_eq!(&hay[s..e], "INPUT"); // valid original slice, no panic
        assert_eq!(find_ci("áéí hello", "HELLO"), Some("áéí ".len()));
        assert_eq!(find_ci("abc", "xyz"), None);
        assert_eq!(find_ci("abc", ""), Some(0));
    }

    #[test]
    fn rfind_ci_returns_last_match() {
        // Two matches; rfind must return the later one, with valid offsets.
        let hay = "ẞ tag ONE tag two";
        let (s, e) = rfind_ci_range(hay, "tag").unwrap();
        assert_eq!(&hay[s..e], "tag"); // the second, lowercase "tag"
        assert_eq!(s, hay.rfind("tag").unwrap());
        // Case-insensitive last match across a multibyte prefix.
        assert_eq!(rfind_ci("áéí AB xy AB", "ab"), Some("áéí AB xy ".len()));
        assert_eq!(rfind_ci("abc", "xyz"), None);
    }

    #[test]
    fn no_panic_on_multibyte() {
        let s = "áéíóúñ界🚀"; // all multi-byte
        for n in 0..=s.len() + 3 {
            let t = truncate_str(s, n); // must not panic
            assert!(s.starts_with(t));
        }
    }

    #[test]
    fn floors_to_boundary() {
        let s = "aé"; // 'a'=1 byte, 'é'=2 bytes -> len 3
        assert_eq!(floor_char_boundary(s, 0), 0);
        assert_eq!(floor_char_boundary(s, 1), 1);
        assert_eq!(floor_char_boundary(s, 2), 1); // byte 2 is inside 'é'
        assert_eq!(floor_char_boundary(s, 3), 3);
        assert_eq!(floor_char_boundary(s, 99), 3);
    }

    #[test]
    fn a_csv_field_stays_one_field_and_is_never_a_formula() {
        assert_eq!(csv_field("gpt-4"), "gpt-4");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\"\nbye"), "\"say \"\"hi\"\"\nbye\"");
        assert_eq!(csv_field("=cmd|' /C calc'!A0"), "\"'=cmd|' /C calc'!A0\"");
        for formula in ["+1", "-2+3", "@SUM", "\t=1"] {
            assert!(csv_field(formula).starts_with("\"'"));
        }
    }

    #[test]
    fn truncate_string_in_place() {
        let mut s = "aébc".to_string();
        truncate_string(&mut s, 2); // byte 2 splits 'é' -> floors to 1
        assert_eq!(s, "a");
    }
}
