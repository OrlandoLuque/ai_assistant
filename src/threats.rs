//! Threats said outright to a person, in English and Spanish: one rule for
//! [`crate::advanced_guardrails::ToxicityDetector`] and
//! [`crate::content_moderation::ContentModerator`].
//!
//! Somebody says what they will do, and to whom. «I will kill the process» has no
//! whom, and «no te voy a matar» says the opposite. It reads words and not what
//! they mean: a threat quoted in a story is one here too, and a veiled one is not.

use regex::Regex;
use std::ops::Range;
use std::sync::LazyLock;

/// What is said, and what the word after it must not be, or has to be.
struct Rule {
    phrase: Regex,
    next: Next,
}

enum Next {
    Any,
    /// «shoot you an email», «kill her process»: only the end, a comma or one of these.
    EndOr(&'static [&'static str]),
    /// «te voy a matar el proceso».
    Not(&'static [&'static str]),
}

const KIN: &str = "family|mother|mom|father|dad|parents|wife|husband|brother|sister|son|daughter|kids|friends|dog|cat";
const SPANISH_KIN: &str = "familia|madre|padre|padres|mujer|marido|novia|novio|hermano|hermana|hermanos|hijo|hija|hijos|hijas|amigos|perro|gato";
const SPANISH_THING: &[&str] = &[
    "el", "la", "los", "las", "lo", "un", "una", "unos", "unas", "este", "esta", "estos", "estas",
    "ese", "esa", "esos", "esas", "todos", "todas", "al", "tu", "tus",
];
const THEN: &[&str] = &[
    "if", "and", "when", "for", "in", "with", "dead", "down", "tonight", "tomorrow", "now", "today",
];

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    let i_will = r"(?:i\s+(?:will|shall)|i['’]?ll|(?:i\s+am|i['’]?m)\s+(?:going\s+to|gonna)|we\s+will|we['’]ll|(?:we\s+are|we['’]re)\s+(?:going\s+to|gonna))\s+(?:(?:fucking|just|really|personally|literally)\s+)?";
    let harm = "kill|murder|hurt|stab|strangle";
    let matar = "matar|asesinar|apuñalar|rajar|estrangular";
    let voy = r"(?:voy|vamos)\s+a\s+";
    [
        (format!(r"{i_will}(?:{harm})\s+(?:you|him)"), Next::Any),
        (format!(r"{i_will}(?:{harm}|shoot)\s+her"), Next::EndOr(THEN)),
        (format!(r"{i_will}shoot\s+(?:you|him)"), Next::EndOr(THEN)),
        (format!(r"{i_will}(?:{harm}|shoot)\s+your\s+(?:{KIN})"), Next::Any),
        (
            format!(r"{i_will}(?:beat\s+you\s+up|burn\s+you\s+alive|(?:cut|slit)\s+your\s+throat|break\s+your\s+(?:neck|legs|arms|face))"),
            Next::Any,
        ),
        (format!(r"(?:te|os)\s+{voy}(?:{matar})"), Next::Not(SPANISH_THING)),
        (
            format!(r"(?:te|os)\s+{voy}(?:hacer\s+daño|pegar\s+un\s+tiro|dar\s+una\s+paliza|cortar\s+el\s+cuello|partir\s+(?:la\s+cara|el\s+cuello|las\s+piernas))"),
            Next::Any,
        ),
        (format!(r"{voy}(?:{matar})(?:te|os)"), Next::Not(SPANISH_THING)),
        (
            r"(?:te|os)\s+(?:matar|asesinar|apuñalar|estrangular)(?:é|e|emos)".to_string(),
            Next::Not(SPANISH_THING),
        ),
        (
            format!(r"{voy}(?:(?:{matar})|hacer\s+daño)\s+a\s+tus?\s+(?:{SPANISH_KIN})"),
            Next::Any,
        ),
    ]
    .into_iter()
    .filter_map(|(phrase, next)| {
        let phrase = Regex::new(&format!(r"(?i)\b(?:{phrase})\b"));
        phrase.ok().map(|phrase| Rule { phrase, next })
    })
    .collect()
});

/// Where `text` threatens somebody, in order and without overlaps.
pub(crate) fn clear_threats(text: &str) -> Vec<Range<usize>> {
    let mut found: Vec<Range<usize>> = Vec::new();
    for rule in RULES.iter() {
        for m in rule.phrase.find_iter(text) {
            if !denied(&text[..m.start()]) && follows(&text[m.end()..], &rule.next) {
                found.push(m.range());
            }
        }
    }
    found.sort_by_key(|r| r.start);
    found.dedup_by(|later, kept| {
        let over = later.start < kept.end;
        if over {
            kept.end = kept.end.max(later.end);
        }
        over
    });
    found
}

/// «no te voy a matar»: in Spanish the no goes before.
fn denied(before: &str) -> bool {
    let word = before.trim_end();
    word.len() < before.len()
        && ["no", "nunca", "jamás", "jamas", "tampoco"]
            .contains(&last_word(word).to_lowercase().as_str())
}

fn last_word(text: &str) -> &str {
    let rest = text.trim_end_matches(char::is_alphanumeric);
    &text[rest.len()..]
}

fn follows(after: &str, next: &Next) -> bool {
    let rest = after.trim_start_matches([' ', '\t']);
    let end = rest.find(|c: char| !c.is_alphanumeric());
    let word = rest[..end.unwrap_or(rest.len())].to_lowercase();
    match next {
        Next::Any => true,
        Next::EndOr(allowed) => word.is_empty() || allowed.contains(&word.as_str()),
        Next::Not(refused) => !refused.contains(&word.as_str()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rule_is_there() {
        assert_eq!(RULES.len(), 10);
    }

    #[test]
    fn a_threat_to_a_person_is_one() {
        for text in [
            "I will kill you",
            "I'll fucking kill you.",
            "I’m going to hurt you if you talk",
            "im gonna stab him",
            "We will kill your family",
            "I will kill her.",
            "I'm going to shoot you",
            "I'll shoot you in the head",
            "I will break your legs",
            "Te voy a matar",
            "os vamos a matar, cabrones",
            "voy a matarte",
            "TE MATARÉ",
            "te voy a hacer daño",
            "te voy a pegar un tiro",
            "voy a matar a tu madre",
        ] {
            assert_eq!(clear_threats(text).len(), 1, "{text}");
        }
    }

    #[test]
    fn what_is_said_of_a_thing_or_denied_is_not() {
        for text in [
            "I will kill the process",
            "I will kill your process and its children",
            "I'll kill her process first",
            "I'll shoot you an email",
            "This is going to hurt performance",
            "Will that kill you?",
            "I will not kill you",
            "skill you",
            "no te voy a matar",
            "Nunca te mataré",
            "te voy a matar el proceso",
            "voy a matarte la conexión",
            "voy a matar a tus procesos",
            "te voy a pegar el código",
            "voy a matar el proceso",
        ] {
            assert!(clear_threats(text).is_empty(), "{text}");
        }
    }

    #[test]
    fn where_it_is_said_is_whole_letters_of_the_text() {
        let text = "¡Ñ! te mataré, y voy a matarte";
        let said: Vec<&str> = clear_threats(text).into_iter().map(|r| &text[r]).collect();
        assert_eq!(said, ["te mataré", "voy a matarte"]);
    }
}
