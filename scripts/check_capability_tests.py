#!/usr/bin/env python3
"""Every capability of `docs/CAPABILITIES.md` names the test that proves it.

    python scripts/check_capability_tests.py              # exit 1 on drift
    python scripts/check_capability_tests.py --self-test
    python scripts/check_capability_tests.py --missing    # the rows with no test

The inventory says what the library does and when somebody last looked. A date
does not notice a change; a test does. So each table with a `capability` column
has a `test` one, and each of its cells is one of:

  * `file.rs::test_name`, under `src/` (or `tests/`), one or several. The test has
    to exist, be a test, and not be ignored.
  * `none: why`. The capability is there and no test proves it. This is the list
    of what is missing, and it is better written down than guessed.
  * `—`, for a row whose state is `no`: there is nothing to prove.

What it does NOT prove: that the test proves the capability. That takes reading
it, and it was read when the cell was written.

It also checks the four counts of the last table, which had drifted on three of
four when nobody was checking them.
"""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = "docs/CAPABILITIES.md"
PROOF = re.compile(r"`([\w/]+\.rs)::(\w+)`")
DASH = "—"


def cells(line):
    """The cells of a table row; a `|` escaped or inside code does not split."""
    hidden = re.sub(r"`[^`]*`", lambda m: m.group().replace("|", "\0"), line.strip())
    parts = hidden.replace("\\|", "\0").strip("|").split("|")
    return [part.replace("\0", "|").strip() for part in parts]


def rows(text):
    """(line number, {column: cell}) of each capability row, and the bad ones."""
    found, bad, head = [], [], None
    for number, line in enumerate(text.splitlines(), 1):
        if not line.startswith("|"):
            head = None
            continue
        parts = cells(line)
        if head is None:
            head = [part.lower() for part in parts]
            if "capability" in head and "test" not in head:
                bad.append(f"line {number}: a table of capabilities without a `test` column")
        elif "capability" in head and not set(line) <= set("|-: "):
            if len(parts) != len(head):
                bad.append(f"line {number}: {len(parts)} cells under {len(head)} columns")
            else:
                found.append((number, dict(zip(head, parts))))
    return found, bad


def test_state(source, name):
    """`missing`, `not a test`, `ignored` or `ok`."""
    where = re.search(rf"^[ \t]*(?:pub )?(?:async )?fn {name}\s*\(", source, re.M)
    if not where:
        return "missing"
    attributes = []
    for line in reversed(source[: where.start()].splitlines()):
        line = line.strip()
        if not line.startswith(("#[", "//")):
            break
        attributes.append(line)
    if not any(re.match(r"#\[(\w+::)*test\b", a) for a in attributes):
        return "not a test"
    return "ignored" if any(a.startswith("#[ignore") for a in attributes) else "ok"


def problems(text, read):
    """What is wrong with the page. `read(path)` gives a file, or None."""
    found, bad = rows(text)
    if not found:
        bad.append("no capability was found: the page or this script changed")
    for number, row in found:
        cell, state = row.get("test", ""), row.get("estado", "").strip("*")
        what = f"line {number} ({row['capability'].strip('*')})"
        if state == "no":
            if cell != DASH:
                bad.append(f"{what}: it is `no`, so its test is `{DASH}`")
        elif cell.startswith("none:"):
            if len(cell) < 12:
                bad.append(f"{what}: `none` needs its reason")
        elif not PROOF.search(cell):
            bad.append(f"{what}: no test, and `none: why` was not said")
        for file, name in PROOF.findall(cell):
            source = read(file)
            result = "missing" if source is None else test_state(source, name)
            if result != "ok":
                bad.append(f"{what}: `{file}::{name}` is {result}")
    return bad


def count_modules(lib):
    """`pub mod` in the root, and how many of them are behind a feature."""
    total = gated = 0
    attributes = ""
    for line in lib.splitlines():
        if re.match(r"pub mod \w+;", line):
            total += 1
            gated += "feature" in attributes
        if line.startswith(("pub ", "mod ", "use ")) or not line.strip():
            attributes = ""
        else:
            attributes += line
    return total, gated


def counts(text, manifest, lib):
    """What the last table says against what there is."""
    modules, gated = count_modules(lib)
    truth = {
        "features declared in `Cargo.toml`": len(manifest["features"]),
        "`[[bin]]` entries": len(manifest["bin"]),
        "`pub mod` in `lib.rs`": modules,
        "of those, behind a `#[cfg(feature)]`": gated,
    }
    bad = []
    for label, real in truth.items():
        said = re.search(rf"^\| {re.escape(label)} \| (\d+) \|", text, re.M)
        if not said:
            bad.append(f"the count of {label} is not there")
        elif int(said.group(1)) != real:
            bad.append(f"{label}: the page says {said.group(1)} and there are {real}")
    return bad


def read_source(file):
    for base in ("src", "tests"):
        path = ROOT / base / file
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return None


def self_test():
    source = (
        "#[test]\nfn good() {}\n/// Said.\n#[tokio::test]\n// why\nasync fn slow() {}\n"
        "fn helper() {}\n#[test]\n#[ignore = \"net\"]\nfn off() {}\n"
    )
    read = {"a.rs": source}.get

    def page(cell, state="hecho"):
        head = "| capability | estado | test |\n|---|---|---|\n"
        return f"{head}| Do `a|b` | {state} | {cell} |\n"

    cases = [
        ("a test that exists", page("`a.rs::good`"), 0),
        ("an async one, under a comment", page("`a.rs::slow`"), 0),
        ("two, one of them gone", page("`a.rs::good` `a.rs::bad`"), 1),
        ("a function that is not a test", page("`a.rs::helper`"), 1),
        ("an ignored test", page("`a.rs::off`"), 1),
        ("a file that is not there", page("`b.rs::good`"), 1),
        ("none, with its reason", page("none: it needs a real server"), 0),
        ("none, without it", page("none: ?"), 1),
        ("an empty cell", page(""), 1),
        ("a state in bold with nothing to prove", page(DASH, "**no**"), 0),
        ("a state `no` with a test", page("`a.rs::good`", "no"), 1),
        ("a dash where there is something to prove", page(DASH), 1),
        ("a table without the column", "| capability | estado |\n|---|---|\n| x | no |\n", 2),
        ("a page without tables", "nothing", 1),
        ("a row with a cell too many", page("none: it needs a server |"), 2),
    ]
    failed = 0
    for name, text, expected in cases:
        found = problems(text, read)
        if len(found) != expected:
            failed += 1
            print(f"FAIL {name}: {len(found)} problems and not {expected}: {found}")
    lib = '#[cfg(feature = "x")]\npub mod a;\n\npub mod b;\n#[cfg(all(\n    feature = "y"))]\npub mod c;\n'
    if count_modules(lib) != (3, 2):
        failed += 1
        print(f"FAIL the count of modules: {count_modules(lib)}")
    print(f"self-test: {len(cases) + 1 - failed} of {len(cases) + 1} cases")
    return 1 if failed else 0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if "--self-test" in sys.argv:
        return self_test()
    text = (ROOT / PAGE).read_text(encoding="utf-8")
    found, _ = rows(text)
    none = [(n, r) for n, r in found if r.get("test", "").startswith("none:")]
    if "--missing" in sys.argv:
        for number, row in none:
            print(f"{number:5}  {row['capability'].strip('*')}: {row['test'][5:].strip()}")
        return 0
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    lib = (ROOT / "src" / "lib.rs").read_text(encoding="utf-8")
    bad = problems(text, read_source) + counts(text, manifest, lib)
    for problem in bad:
        print(f"{PAGE}: {problem}")
    if bad:
        return 1
    absent = sum(r.get("test") == DASH for _, r in found)
    proved = len(found) - len(none) - absent
    print(f"{len(found)} capabilities: {proved} with a test, {len(none)} without, {absent} absent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
