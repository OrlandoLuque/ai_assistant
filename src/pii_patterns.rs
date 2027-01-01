//! The shapes of the personal data that the light guards look for, in one place.
//!
//! They look at the shape and nothing else: any sixteen digits in fours are a card.
//! [`crate::pii_detection::PiiDetector`] is the one that also validates.

use regex::Regex;
use std::sync::LazyLock;

/// A kind of personal data with a shape of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    /// `name@example.com`, in any alphabet.
    Email,
    /// Ten digits, together or as `555-123-4567` (also with dots, spaces or the
    /// first three in brackets), and any number with the `+` of its country.
    #[cfg_attr(not(feature = "security"), allow(dead_code))] // only the guards ask for it
    Phone,
    /// `123-45-6789`.
    Ssn,
    /// Sixteen digits, together or in fours, and the fifteen of an American Express.
    Card,
    /// Four numbers up to 255 with dots between them.
    Ip,
}

static EMAIL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"[\p{Alphabetic}0-9._%+-]+@[\p{Alphabetic}0-9-]+(?:\.[\p{Alphabetic}0-9-]+)*\.\p{Alphabetic}{2,}",
    )
    .expect("valid regex")
});
static PHONE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\+[0-9]{1,3}(?:[-. ]?[0-9]{2,4}){2,5}|(?:\([0-9]{3}\) ?|[0-9]{3}[-. ]?)[0-9]{3}[-. ]?[0-9]{4}",
    )
    .expect("valid regex")
});
static SSN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9]{3}-[0-9]{2}-[0-9]{4}").expect("valid regex"));
static CARD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[0-9]{4}(?:[- ]?[0-9]{4}){3}|3[47][0-9]{2}[- ]?[0-9]{6}[- ]?[0-9]{5}")
        .expect("valid regex")
});
static IP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[0-9]{1,3}(?:\.[0-9]{1,3}){3}").expect("valid regex"));

impl Shape {
    /// Where each one of this kind starts and ends in `text`, in order.
    pub(crate) fn find(self, text: &str) -> Vec<(usize, usize)> {
        let shape: &Regex = match self {
            Shape::Email => &EMAIL,
            Shape::Phone => &PHONE,
            Shape::Ssn => &SSN,
            Shape::Card => &CARD,
            Shape::Ip => &IP,
        };
        let mut found = Vec::new();
        let mut at = 0;
        while let Some(m) = shape.find_at(text, at) {
            if self == Shape::Email || self.is_whole(text, m.start(), m.end()) {
                found.push((m.start(), m.end()));
                at = m.end();
            } else {
                // Only digits, `+` and `(` can be here: one byte each
                at = m.start() + 1;
            }
        }
        found
    }

    /// Whether there is one of this kind in `text`.
    pub(crate) fn is_in(self, text: &str) -> bool {
        !self.find(text).is_empty()
    }

    /// Whether what goes from `start` to `end` is a number by itself, and not a
    /// piece of a longer one.
    fn is_whole(self, text: &str, start: usize, end: usize) -> bool {
        let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
        let before = text[..start].chars().next_back();
        let mut after = text[end..].chars();
        let next = after.next();
        if digit(before) || digit(next) {
            return false;
        }
        // A dot ends a sentence, unless it goes on: 1.2.3.4.5 is not an address
        self != Shape::Ip
            || (before != Some('.')
                && !(next == Some('.') && digit(after.next()))
                && text[start..end].split('.').all(|n| n.parse::<u8>().is_ok()))
    }
}

/// `text` with every one of `shapes` covered by `with`, a letter for a letter.
#[cfg(feature = "security")]
pub(crate) fn cover(text: &str, shapes: &[Shape], with: char) -> String {
    let mut spans: Vec<(usize, usize)> = shapes.iter().flat_map(|s| s.find(text)).collect();
    spans.sort_unstable();
    let mut covered = String::with_capacity(text.len());
    let mut at = 0;
    for (start, end) in spans {
        let start = start.max(at);
        if start < end {
            covered.push_str(&text[at..start]);
            covered.extend(text[start..end].chars().map(|_| with));
            at = end;
        }
    }
    covered.push_str(&text[at..]);
    covered
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(shape: Shape, text: &str) -> Vec<&str> {
        let spans = shape.find(text).into_iter();
        spans.map(|(start, end)| &text[start..end]).collect()
    }

    #[test]
    fn what_ends_a_sentence_is_found_too() {
        let email = "Write to ana@example.com.";
        assert_eq!(found(Shape::Email, email), ["ana@example.com"]);
        let ip = "The server is 10.0.0.1. Restart it.";
        assert_eq!(found(Shape::Ip, ip), ["10.0.0.1"]);
        assert_eq!(found(Shape::Phone, "Call 555-123-4567."), ["555-123-4567"]);
    }

    #[test]
    fn an_email_is_whole_in_any_alphabet() {
        let text = "(joséluis@correo.es) or <a.b+c%d_e-f@sub.my-host.co.uk>, not a@b nor @c.com";
        let emails = ["joséluis@correo.es", "a.b+c%d_e-f@sub.my-host.co.uk"];
        assert_eq!(found(Shape::Email, text), emails);
        assert!(!Shape::Email.is_in("5 @ 3.50 each, me@localhost, x@y.1"));
    }

    #[test]
    fn a_phone_is_known_however_it_is_written() {
        for phone in [
            "5551234567",
            "555-123-4567",
            "555.123.4567",
            "555 123 4567",
            "(555) 123-4567",
            "(555)123-4567",
            "+34 612 345 678",
            "+34612345678",
            "+1 555-123-4567",
        ] {
            assert_eq!(found(Shape::Phone, &format!("At {phone}, ask")), [phone]);
        }
        for other in [
            "2026-12-31 10:00",
            "55-1234-5678",
            "123-45-6789",
            "55512345678",
        ] {
            assert!(!Shape::Phone.is_in(other), "{other}");
        }
    }

    #[test]
    fn a_card_and_an_ssn_are_numbers_by_themselves() {
        let cards = [
            "4111111111111111",
            "4111-1111-1111-1111",
            "4111 1111 1111 1111",
            "3782 822463 10005",
        ];
        for card in cards {
            assert_eq!(found(Shape::Card, &format!("Card {card}.")), [card]);
        }
        assert!(!Shape::Card.is_in("41111111111111112"));
        assert!(!Shape::Card.is_in("4111-1111-1111-111"));
        assert_eq!(found(Shape::Ssn, "It is 123-45-6789."), ["123-45-6789"]);
        assert!(!Shape::Ssn.is_in("1123-45-6789"));
        assert!(!Shape::Ssn.is_in("123-45-67890"));
    }

    #[test]
    fn an_address_has_four_numbers_up_to_255() {
        let both = "from 0.0.0.0 to 255.255.255.255";
        assert_eq!(found(Shape::Ip, both), ["0.0.0.0", "255.255.255.255"]);
        for other in ["1.2.3.256", "1.2.3.4.5", "1.2.3", "1234.1.1.1"] {
            assert!(!Shape::Ip.is_in(other), "{other}");
        }
    }

    #[test]
    fn after_a_piece_of_a_longer_number_it_goes_on_looking() {
        let text = "1555-123-4567 and 555-123-4567";
        assert_eq!(found(Shape::Phone, text), ["555-123-4567"]);
    }

    #[cfg(feature = "security")]
    #[test]
    fn what_overlaps_is_covered_once_and_the_rest_stays() {
        let shapes = [Shape::Phone, Shape::Email, Shape::Ip];
        let text = "ñ a.555-123-4567@example.com é 10.0.0.1.";
        let covered = format!("ñ {} é {}.", "█".repeat(26), "█".repeat(8));
        assert_eq!(cover(text, &shapes, '█'), covered);
        assert_eq!(cover("nothing", &shapes, '*'), "nothing");
    }
}
