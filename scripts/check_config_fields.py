#!/usr/bin/env python3
"""A public field of a configuration that nothing reads is a promise nobody keeps.

    python scripts/check_config_fields.py             # exit 1 if one is new
    python scripts/check_config_fields.py --self-test
    python scripts/check_config_fields.py --list      # every unread field

Somebody sets `timeout_ms: 500`, it compiles, and nothing changes. The compiler
does not see it: a `pub` field may be read from outside the crate. This looks
for `pub` fields of the structs whose name ends like a configuration
(SUFFIXES) and asks whether the library reads them: `x.field`, or taking the
struct apart with `Config { field, .. }`. Giving a value, defaults, setters,
tests, comments and strings are not reading.

What it does NOT see: it goes by the NAME of the field. If another struct has
one with the same name and that one is read, this one passes. So a green says
«no field whose name nobody reads», and not «every field is applied».

The known ones are in BASELINE with their reason, and the list only gets
shorter: one that is read now, or that is gone, has to leave it.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "scripts" / "config_fields_baseline.json"
SUFFIXES = ("Config", "Options", "Settings", "Policy", "Params", "Definition", "Limits")

RAW = re.compile(r'\bb?r(#*)"')


def code_only(text):
    """The text with comments, strings and characters blanked, same length."""
    out, i, n = list(text), 0, len(text)

    def blank(a, b):
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            blank(i, end)
        elif text.startswith("/*", i):
            depth, end = 1, i + 2
            while end < n and depth:
                if text.startswith("/*", end):
                    depth, end = depth + 1, end + 2
                elif text.startswith("*/", end):
                    depth, end = depth - 1, end + 2
                else:
                    end += 1
            blank(i, end)
        elif c in "br" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")) and (
            raw := RAW.match(text, i)
        ):
            close = '"' + raw.group(1)
            end = text.find(close, raw.end())
            end = n if end < 0 else end + len(close)
            blank(i, end)
        elif c == '"':
            end = i + 1
            while end < n and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            end += 1
            blank(i, end)
        elif c == "'":
            char = re.match(r"'(\\u\{[0-9a-fA-F_]+\}|\\x..|\\.|[^\\'])'", text[i : i + 14])
            end = i + (char.end() if char else 1)
            if char:
                blank(i, end)
        else:
            end = i + 1
        i = end
    return "".join(out)


def closing(code, at):
    """The position after the brace that closes the one at `at`."""
    depth = 0
    for k in range(at, len(code)):
        if code[k] == "{":
            depth += 1
        elif code[k] == "}":
            depth -= 1
            if depth == 0:
                return k + 1
    return len(code)


def without_tests(code):
    """The code without its `#[cfg(test)]` and `#[test]` items."""
    for mark in (r"#\[cfg\(test\)\]", r"#\[cfg\(all\(test,[^\]]*\]", r"#\[test\]"):
        while found := re.search(mark, code):
            brace, semi = code.find("{", found.end()), code.find(";", found.end())
            if brace < 0 and semi < 0:
                end = len(code)
            elif brace < 0 or 0 <= semi < brace:
                end = semi + 1
            else:
                end = closing(code, brace)
            code = code[: found.start()] + "\n" * code.count("\n", found.start(), end) + code[end:]
    return code


STRUCT = re.compile(r"\bpub struct (\w+)(?:<[^{;(]*>)?\s*(?:where[^{;]*)?\{")
FIELD = re.compile(r"^\s*pub (?:r#)?(\w+)\s*:", re.M)


def fields(code):
    """(struct, field) of every public field of a configuration."""
    for found in STRUCT.finditer(code):
        if found.group(1).endswith(SUFFIXES):
            body = code[found.end() : closing(code, found.end() - 1) - 1]
            for name in FIELD.findall(body):
                yield found.group(1), name


# `.field`, unless it is a call or the left side of an assignment.
READ = re.compile(r"\.\s*(?:r#)?([a-z_]\w*)\b(?!\s*(?:\(|::|=(?![=>])))")
# `let Config { a, b: c, .. } = ` and `Config { a, .. } =>`: a pattern, not a value.
PATTERN = re.compile(r"\b[A-Z]\w*\s*\{([^{}]*)\}\s*(?:=(?!=)|\)+\s*=(?!=)|\|)")


def names_read(code):
    read = set(READ.findall(code))
    for inside in PATTERN.findall(code):
        read.update(re.findall(r"(?:^|,)\s*(?:ref\s+|mut\s+)*(\w+)", inside))
    return read


def unread(sources):
    codes = [without_tests(code_only(text)) for text in sources]
    read = set().union(*(names_read(code) for code in codes)) if codes else set()
    found = {f"{struct}.{name}" for code in codes for struct, name in fields(code) if name not in read}
    return sorted(found)


def verdict(found, baseline):
    """What is wrong, one line each."""
    wrong = [f"new, and nothing reads it: {f}" for f in found if f not in baseline]
    wrong += [f"read now, or gone: take it off the baseline: {f}" for f in sorted(baseline) if f not in found]
    wrong += [f"in the baseline without a reason: {f}" for f, why in sorted(baseline.items()) if len(why.strip()) < 15]
    return wrong


def self_test():
    struct = "pub struct AConfig {\n    pub speed: u32,\n}\n"
    cases = [
        ("nobody reads it", struct, ["AConfig.speed"]),
        ("read", struct + "fn f(c: &AConfig) -> u32 { c.speed }", []),
        ("compared", struct + "fn f(c: &AConfig) -> bool { c.speed == 3 }", []),
        ("only written", struct + "fn f(c: &mut AConfig) { c.speed = 3; }", ["AConfig.speed"]),
        ("the guard of a match", struct + "fn f(c: &AConfig) { match 1 { _ if c.speed => {} _ => {} } }", []),
        ("a match that takes it apart", struct + "fn f(c: AConfig) { match c { AConfig { speed } => g(speed) } }", []),
        ("a default", struct + "fn f() -> AConfig { AConfig { speed: 3 } }", ["AConfig.speed"]),
        ("a method of that name", struct + "fn f(b: B) { b.speed(3); }", ["AConfig.speed"]),
        ("only in a comment", struct + "// c.speed\n/* c.speed */", ["AConfig.speed"]),
        ("only in a string", struct + 'const A: &str = "c.speed";', ["AConfig.speed"]),
        ("only in a raw string", struct + 'const A: &str = r#"c."speed" c.speed"#;', ["AConfig.speed"]),
        ("a quote as a character", struct + "fn f(c: &AConfig) { g('\"'); g(c.speed); g('\"') }", []),
        ("a lifetime", struct + "fn f<'a>(c: &'a AConfig) { g(c.speed) }", []),
        ("only in a test", struct + "#[cfg(test)]\nmod t { fn f() { c.speed; } }", ["AConfig.speed"]),
        ("after the tests", struct + "#[cfg(test)]\nuse x;\nfn f() { c.speed; }", []),
        ("taken apart", struct + "fn f(c: AConfig) { let AConfig { speed } = c; }", []),
        ("a setter macro", struct + "with_setters!(AConfig { with_speed -> speed: u32 });", ["AConfig.speed"]),
        ("a private field", "pub struct AConfig { speed: u32 }", []),
        ("not a configuration", struct.replace("AConfig", "AResult"), []),
        ("in another file", None, []),
    ]
    failed = 0
    for name, text, expected in cases:
        texts = [struct, "fn f(c: &AConfig) { c.speed; }"] if text is None else [text]
        got = unread(texts)
        if got != expected:
            failed += 1
            print(f"  FAIL {name}: {got}, expected {expected}")
    why = "a reason long enough"
    for name, found, baseline, count in [
        ("known", ["A.b"], {"A.b": why}, 0),
        ("new", ["A.b"], {}, 1),
        ("fixed", [], {"A.b": why}, 1),
        ("no reason", ["A.b"], {"A.b": " "}, 1),
    ]:
        got = verdict(found, baseline)
        if len(got) != count:
            failed += 1
            print(f"  FAIL {name}: {got}")
    print(f"{len(cases) + 4 - failed} of {len(cases) + 4} cases")
    return 1 if failed else 0


def main():
    if "--self-test" in sys.argv:
        return self_test()
    files = sorted((ROOT / "src").rglob("*.rs"))
    sources = [f.read_text(encoding="utf-8") for f in files]
    found = unread(sources)
    if "--list" in sys.argv:
        print("\n".join(found))
        print(f"{len(found)} unread")
        return 0
    total = sum(1 for text in sources for _ in fields(without_tests(code_only(text))))
    if total < 1000:
        print(f"only {total} fields found: the reader of structs is broken")
        return 2
    wrong = verdict(found, json.loads(BASELINE.read_text(encoding="utf-8")))
    for line in wrong:
        print(line)
    if wrong:
        print("\nApply the field, or remove it. If it cannot be either yet, add it to")
        print("scripts/config_fields_baseline.json with the reason.")
        return 1
    print(f"OK - {total} public configuration fields; {len(found)} unread, all of them known.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
