#!/usr/bin/env python3
"""
V560 -- the guide's examples are compiled.

Catches the class of bug V548, V552 and V559 found by reading: a ```rust block in
`docs/GUIDE.md` that calls a method the crate does not have, builds a
`#[non_exhaustive]` struct with a literal, or passes arguments of another type.
Thirteen such blocks were found in one night by a script that only looked at
`Type::method` paths, and the reports that rewrote them found more in every
section they opened. Until this gate, the only thing CI compiled out of the
guide was its `use ai_assistant::...` lines (`check_website_examples.py` does
the same for the site).

How it works:

  1. Every ```rust block of the guide becomes the body of one function,
     `fn block_NNNN() -> Result<(), Box<dyn Error>>`, in a crate generated under
     `target/guide_examples/`. That crate depends on this one by path, with the
     features CI tests under (`FEATURES_STD`, read from `ci.yml`), plus the
     handful of crates an example may name (`serde_json`, `chrono`, ...), with
     the versions of this crate's own manifest.
  2. `cargo check` runs on it. Every error is attributed, by line, to the block
     it is in. Those blocks are taken out and the check runs again, because
     rustc stops at name resolution while there is one unresolved name and the
     type errors of the other blocks only show once those are gone. It repeats
     until the crate compiles.
  3. The blocks that had to be taken out are compared with the exempt list,
     `scripts/guide_examples_exempt.txt`.

What fails the gate:

  * a block that does not compile and is not on the list;
  * a block on the list that now compiles -- take it off, so that it stays
    compiled from now on (the list only shrinks);
  * a list entry that names no block of the guide (a heading was renamed).

What the list is, and what it is not. Most of the guide's blocks are fragments:
they use a `provider`, a `query` or a `my_llm_call` that the reader is expected
to have. Those cannot compile alone and are exempt BY NAME, one line each, with
the first error rustc gave. It is not a threshold: a count would let a newly
broken example hide behind an old one that was fixed the same day.

What this gate does NOT prove:

  * that an exempt block is right. An exempt fragment may still call a method
    that does not exist; rustc reports its first problems and the gate records
    one of them.
  * that a compiled block does what the prose says. For that the example has
    to RUN, which is the second half of this gate (V576, below).
  * anything about features outside `FEATURES_STD` and `EXTRA_FEATURES`.

A block fenced ```rust,compile_fail is one the guide shows because it does NOT
compile. The gate checks that too: it fails when such a block starts to compile.

V576 -- the guide's examples are run.

`scripts/guide_examples_run.txt` names the blocks whose example is executed.
From them this script writes `tests/guide_examples.rs`: one test per block,
`the_guides_<name>_example_runs`, whose body IS the block, copied from the
guide. The gate fails when that file is not what the guide generates today, so
the test cannot drift from the text a reader sees: an `assert!` in the guide is
an assertion CI runs. The tests run with the integration tests, under
`FEATURES_STD`.

A block goes on the run list when it can run anywhere, at once and alone: no
network, no model, no Docker, no file written beside the caller, no global
state shared with a test running in parallel. The list is by name and by hand.

And one thing the gate checks about ITSELF since V576: that cargo compiled the
file it had just written. The night this was added, a scratch crate with the
same package name in the same target directory left a fingerprint that made
cargo answer "Finished" in half a second without reading the new file, and the
gate reported that all 320 blocks compiled -- 166 of them did not. A green that
comes from not having looked is exit 2 now.

V596 -- the other documents too.

`DOCS` names the documents whose blocks are compiled with the guide's, and
`NOT_COMPILED` the ones whose are not, each with its reason. A document with a
```rust block that is in neither is drift: that is how a new one gets in.

A block is named `<heading> #<n>`, with `<document>: ` before it when it is not
the guide's: the nearest `## ` heading above it and its
position among that heading's rust blocks. Line numbers would move with every
edit of the guide.

Usage:
    python scripts/check_guide_examples.py            # the gate; exit 1 on drift
    python scripts/check_guide_examples.py --update   # rewrite the exempt list
    python scripts/check_guide_examples.py --write-tests  # rewrite tests/guide_examples.rs
    python scripts/check_guide_examples.py --self-test
    python scripts/check_guide_examples.py --list     # block names, no cargo

Exit codes: 0 green, 1 drift, 2 the instrument itself failed (an error rustc
gave could not be attributed to a block, or cargo did not run).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# The documents that say how the library is used today. The guide's blocks keep the
# names they have had since V560; the others' start with the document.
DOCS = [
    "docs/GUIDE.md",
    "README.md",
    "docs/API_REFERENCE.md",
    "docs/CONCEPTS.md",
    "docs/DEPLOYMENT.md",
    "docs/FEATURE_LIFECYCLE.md",
    "docs/FFI.md",
    "docs/GETTING_STARTED.md",
    "docs/GRAPH_RAG_GUIDE.md",
    "docs/GUIDE_ANTI_HALLUCINATION.md",
    "docs/GUIDE_RESEARCH.md",
    "docs/PGVECTOR_SETUP.md",
    "docs/PROMPT_BREEDER_GUIDE.md",
    "docs/PROMPT_FRAGMENTS.md",
    "docs/PROTECTED_BUILD.md",
    "docs/TESTING.md",
    "docs/modus-operandi.md",
]
# The ones that do not, and why. `docs/IMPROVEMENTS_V*.md` is history as a whole.
NOT_COMPILED = {
    "docs/AGENT_SYSTEM_DESIGN.md": "a design of February 2026, before the code was written",
    "docs/GUI_FULL_WIRING_PLAN.md": "a plan, with the code as it was then",
    "docs/MODEL_BENCHMARKS.md": "a dated log: what a model answered",
    "docs/SECURITY_AUDIT_V143.md": "a dated audit: the code it quotes has changed",
}
EXEMPT = ROOT / "scripts" / "guide_examples_exempt.txt"
CI = ROOT / ".github" / "workflows" / "ci.yml"
OUT = ROOT / "target" / "guide_examples"
RUN = ROOT / "scripts" / "guide_examples_run.txt"
TESTS = ROOT / "tests" / "guide_examples.rs"

# Crates an example may name besides this one. The spec of each is copied from
# this crate's own manifest, so there is one place where a version is written.
# Features the guide documents and `FEATURES_STD` does not have. Without them the
# examples of those sections could only be exempt. The two left out
# (`whisper-local`, `vector-lancedb`) build native code that a machine may not
# be able to build, so their blocks stay on the exempt list.
EXTRA_FEATURES = [
    "p2p", "wasm", "home-automation", "egui-widgets", "prompt-fragments", "prompt-breeder",
    "integrity-check", "vector-pgvector",
]
EXTRA_DEPS = ["serde_json", "serde", "chrono", "anyhow", "tokio", "futures", "uuid", "log", "egui"]

MAX_PASSES = 40


# --------------------------------------------------------------------------
# The guide -> blocks
# --------------------------------------------------------------------------

class Block:
    def __init__(self, name: str, line: int, body: list[str], must_fail: bool = False):
        self.name = name      # "<heading> #<n>"
        self.line = line      # 1-based line of the opening fence in the guide
        self.body = body
        self.must_fail = must_fail    # fenced ```rust,compile_fail
        self.doc = "docs/GUIDE.md"


def extract_blocks(text: str, doc: str = "docs/GUIDE.md") -> list[Block]:
    """Every ```rust fence, named by the `## ` heading above it."""
    prefix = "" if doc == "docs/GUIDE.md" else f"{doc}: "
    blocks: list[Block] = []
    heading = "(before the first heading)"
    counts: dict[str, int] = {}
    inside = None          # None, or (is_rust, start_line, body)
    for number, raw in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        line = raw.rstrip("\n")
        if inside is None:
            if line.startswith("## "):
                heading = line[3:].strip()
            elif line.startswith("```"):
                info = [word.strip() for word in line[3:].split(",")]
                inside = (info[0] == "rust", number, [], "compile_fail" in info[1:])
        else:
            if line.startswith("```"):
                is_rust, start, body, must_fail = inside
                if is_rust:
                    counts[heading] = counts.get(heading, 0) + 1
                    name = f"{prefix}{heading} #{counts[heading]}"
                    blocks.append(Block(name, start, body, must_fail))
                    blocks[-1].doc = doc
                inside = None
            else:
                inside[2].append(line)
    if inside is not None:
        raise ValueError(f"{doc}: the fence opened at line {inside[1]} is never closed")
    return blocks


def unlisted(texts: dict[str, str]) -> list[str]:
    """The documents with rust blocks that nobody has decided about."""
    return [
        doc for doc, text in sorted(texts.items())
        if re.search(r"^```rust\b", text, re.M)
        and doc not in DOCS and doc not in NOT_COMPILED
        and not doc.startswith("docs/IMPROVEMENTS_V")
    ]


def documents() -> dict[str, str]:
    paths = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in paths}


def check_unique(blocks: list[Block]) -> None:
    seen: dict[str, int] = {}
    for b in blocks:
        if b.name in seen:
            raise ValueError(
                f"two blocks are both named {b.name!r} (lines {seen[b.name]} and {b.line})"
            )
        seen[b.name] = b.line


# --------------------------------------------------------------------------
# Blocks -> a crate
# --------------------------------------------------------------------------

HEADER = [
    "// Generated by scripts/check_guide_examples.py from the documents. Do not edit.",
    "#![allow(warnings)]",
    "",
]


def render(blocks: list[Block], skip: set[str]) -> tuple[str, list[tuple[int, int, str]]]:
    """The source of the generated crate, and (first_line, last_line, name) per block."""
    lines = list(HEADER)
    spans: list[tuple[int, int, str]] = []
    for index, b in enumerate(blocks):
        if b.name in skip:
            continue
        lines.append(f"// {b.name}  ({b.doc}:{b.line})")
        lines.append(f"fn block_{index:04}() -> Result<(), Box<dyn std::error::Error>> {{")
        first = len(lines) + 1
        lines.extend(b.body)
        last = len(lines)
        lines.append("    #[allow(unreachable_code)]")
        lines.append("    Ok(())")
        lines.append("}")
        lines.append("")
        # The signature and the closing lines belong to the block too: an
        # unbalanced brace in the body is reported on them.
        spans.append((first - 1, last + 3, b.name))
    return "\n".join(lines) + "\n", spans


def attribute(messages: list[dict], spans: list[tuple[int, int, str]], file_name: str):
    """Which block each compiler error is in. Returns ({name: first message}, [unattributed])."""
    failing: dict[str, str] = {}
    lost: list[str] = []
    for message in messages:
        if message.get("level") != "error":
            continue
        text = message.get("message", "")
        if text.startswith("aborting due to") or text.startswith("could not compile"):
            continue
        code = (message.get("code") or {}).get("code") or ""
        label = f"{code}: {text}" if code else text
        label = " ".join(label.split())
        lines = _lines_in(message, file_name)
        names = {name for first, last, name in spans for l in lines if first <= l <= last}
        if not names:
            lost.append(label)
            continue
        for name in names:
            failing.setdefault(name, label)
    return failing, lost


def _is_generated(path: str, file_name: str) -> bool:
    """Whether a span is in the generated file.

    rustc names it relative to the package root (`lib.rs`) when cargo is given
    `--manifest-path`, and absolutely in some expansions. A dependency's own
    `lib.rs` is always absolute, so a bare `lib.rs` can only be ours. The first
    run of this gate attributed nothing because it only accepted the long form.
    """
    path = path.replace("\\", "/")
    return path == file_name.rsplit("/", 1)[-1] or path.endswith(file_name)


def _lines_in(message: dict, file_name: str) -> list[int]:
    """Lines of the generated file a diagnostic points at, through macro expansions too."""
    found: list[int] = []

    def visit(span):
        while span:
            if _is_generated(span.get("file_name", ""), file_name):
                found.append(span.get("line_start", 0))
            span = (span.get("expansion") or {}).get("span")

    # Only where the error IS. A message also carries secondary spans and the
    # spans of its suggestions, and those point elsewhere: for a method that
    # needs a trait in scope rustc suggests a `use` at the top of the file,
    # which is inside the first block. The first run of this gate followed them
    # and blamed "1. Providers #1" for an error of section 76.
    spans = message.get("spans", [])
    primary = [s for s in spans if s.get("is_primary")] or spans
    for span in primary:
        visit(span)
    return found


# --------------------------------------------------------------------------
# The exempt list
# --------------------------------------------------------------------------

def parse_exempt(text: str) -> dict[str, str]:
    """`name` -> the reason written after ` -- `. Blank lines and `#` lines are comments."""
    out: dict[str, str] = {}
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line or line.startswith("# "):
            continue
        name, _, reason = line.partition("  --  ")
        if name in out:
            raise ValueError(f"the exempt list names {name!r} twice")
        out[name] = reason
    return out


def format_exempt(failing: dict[str, str], order: list[str]) -> str:
    head = [
        "# Blocks of the documents that do not compile alone, by name. Written by",
        "#   python scripts/check_guide_examples.py --update",
        "# and read by the gate. One line per block: `<heading> #<n>  --  <first error>`.",
        "# Most are fragments that use a value the reader is expected to have. The list",
        "# only shrinks: a block that starts to compile must be taken off it, and a new",
        "# block that does not compile is refused instead of being added by the gate.",
        f"# {len(failing)} block(s).",
        "",
    ]
    body = [f"{name}  --  {failing[name][:160]}" for name in order if name in failing]
    return "\n".join(head + body) + "\n"


def compile_fail_that_compile(blocks: list[Block], failing: dict[str, str]) -> list[str]:
    """The blocks shown because they do not compile, and that do."""
    return [b.name for b in blocks if b.must_fail and b.name not in failing]


def compare(all_names: list[str], failing: dict[str, str], exempt: dict[str, str]):
    """The three kinds of drift. Each is a list of lines to print."""
    known = set(all_names)
    broken = [f"{n}  --  {failing[n]}" for n in all_names if n in failing and n not in exempt]
    healed = [n for n in all_names if n in exempt and n not in failing]
    stale = [n for n in exempt if n not in known]
    return broken, healed, stale


# --------------------------------------------------------------------------
# cargo
# --------------------------------------------------------------------------

def features_std() -> str:
    for line in CI.read_text(encoding="utf-8").splitlines():
        match = re.match(r'\s*FEATURES_STD:\s*"([^"]+)"', line)
        if match:
            return match.group(1)
    raise RuntimeError("ci.yml has no FEATURES_STD line")


def manifest(features: str) -> str:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib
    main = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    deps = main["dependencies"]
    lines = [
        "# Generated by scripts/check_guide_examples.py. Do not edit.",
        "[package]",
        'name = "guide_examples"',
        'version = "0.0.0"',
        f'edition = "{main["package"]["edition"]}"',
        "publish = false",
        "",
        "[workspace]",
        "",
        "[lib]",
        'path = "lib.rs"',
        "",
        "[dependencies]",
        "ai_assistant = { path = \"../..\", features = ["
        + ", ".join(f'"{f}"' for f in features.split(","))
        + "] }",
    ]
    for name in EXTRA_DEPS:
        spec = deps.get(name)
        if spec is None:
            continue
        if isinstance(spec, str):
            lines.append(f'{name} = "{spec}"')
        else:
            parts = [f'version = "{spec["version"]}"']
            if spec.get("features"):
                parts.append("features = [" + ", ".join(f'"{f}"' for f in spec["features"]) + "]")
            lines.append(f"{name} = {{ " + ", ".join(parts) + " }")
    return "\n".join(lines) + "\n"


def read_events(stdout: str) -> tuple[list[dict], bool | None]:
    """The diagnostics of the generated crate, and whether cargo called it fresh.

    `fresh` is None when cargo produced no artifact for it (it did not compile).
    """
    messages: list[dict] = []
    fresh: bool | None = None
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        ours = event.get("target", {}).get("name") == "guide_examples"
        if event.get("reason") == "compiler-artifact" and ours:
            fresh = bool(event.get("fresh"))
        elif event.get("reason") == "compiler-message":
            if ours:
                messages.append(event["message"])
            elif event["message"].get("level") == "error":
                # An error in a dependency is not a guide problem: the crate
                # itself does not build with these features.
                raise RuntimeError(
                    "a dependency failed to compile: " + event["message"].get("message", "")
                )
    return messages, fresh


def cargo_check() -> tuple[int, list[dict], str, bool | None]:
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(ROOT / "target")
    proc = subprocess.run(
        ["cargo", "check", "--lib", "--message-format=json", "--manifest-path",
         str(OUT / "Cargo.toml")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
    )
    messages, fresh = read_events(proc.stdout)
    return proc.returncode, messages, proc.stderr, fresh


def failing_blocks(blocks: list[Block], verbose: bool) -> dict[str, str]:
    """Check, take out what fails, check again, until what is left compiles."""
    OUT.mkdir(parents=True, exist_ok=True)
    features = ",".join([features_std()] + EXTRA_FEATURES)
    (OUT / "Cargo.toml").write_text(manifest(features), encoding="utf-8", newline="\n")
    lock = ROOT / "Cargo.lock"
    if lock.exists():
        # The same versions as the crate itself. cargo prunes this copy; the
        # crate's own lock is not touched.
        (OUT / "Cargo.lock").write_bytes(lock.read_bytes())
    failing: dict[str, str] = {}
    for attempt in range(1, MAX_PASSES + 1):
        source, spans = render(blocks, set(failing))
        (OUT / "lib.rs").write_text(source, encoding="utf-8", newline="\n")
        code, messages, stderr, fresh = cargo_check()
        new, lost = attribute(messages, spans, "guide_examples/lib.rs")
        if verbose:
            print(f"  pass {attempt}: {len(new)} more block(s) do not compile", flush=True)
        if code == 0 and fresh:
            # The file was written a moment ago: cargo cannot have it compiled.
            raise RuntimeError(
                "cargo reported the generated crate as fresh, so it did not compile the file "
                "this gate had just written, and its green says nothing. Another crate named "
                "`guide_examples` built into the same target directory leaves that fingerprint. "
                "Remove it (and target/guide_examples) and run again."
            )
        if code == 0:
            return failing
        if not new:
            tail = "\n".join(stderr.strip().splitlines()[-15:])
            detail = "\n".join("  " + l for l in lost[:10])
            raise RuntimeError(
                "cargo check failed and no error could be attributed to a block.\n"
                + (f"errors outside any block:\n{detail}\n" if lost else "")
                + tail
            )
        failing.update(new)
    raise RuntimeError(f"still failing after {MAX_PASSES} passes")


# --------------------------------------------------------------------------
# The examples that are run
# --------------------------------------------------------------------------

def parse_run(text: str) -> list[str]:
    """The names on the run list, in order. Blank lines and `#` lines are comments."""
    out: list[str] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if not line or line == "#" or line.startswith("# "):
            continue
        if line in out:
            raise ValueError(f"the run list names {line!r} twice")
        out.append(line)
    return out


def test_name(block_name: str) -> str:
    """`25. Response Caching #1` -> `the_guides_25_response_caching_1_example_runs`."""
    slug = re.sub(r"[^a-z0-9]+", "_", block_name.lower()).strip("_")
    return f"the_guides_{slug}_example_runs"


def render_tests(blocks: list[Block], run: list[str], features: str) -> str:
    """The source of `tests/guide_examples.rs`: one test per block on the run list."""
    by_name = {b.name: b for b in blocks}
    gates = [f'feature = "{f}"' for f in features.split(",")]
    cfg = "#![cfg(all(" + ", ".join(gates) + "))]"
    if len(cfg) > 100:
        # The shape rustfmt gives a list that does not fit in one line:
        # `cargo fmt --check` reads this file too.
        cfg = "#![cfg(all(\n" + "".join(f"    {g},\n" for g in gates)[:-2] + "\n))]"
    lines = [
        "// Generated by `python scripts/check_guide_examples.py --write-tests` from",
        "// docs/GUIDE.md and scripts/guide_examples_run.txt. Do not edit: the gate",
        "// fails when this file is not what the guide generates.",
        "//",
        "// Each test body is a block of the guide, copied as the reader sees it. That",
        "// is why lints are off here (an example names a value to show it, and does",
        "// not go on to use it) and why rustfmt skips every body: reformatting it",
        "// would make the test something other than the text of the guide.",
        "#![allow(warnings, clippy::all)]",
        "// The feature set the guide is compiled under (FEATURES_STD in ci.yml).",
        cfg,
        "",
    ]
    for name in run:
        block = by_name[name]
        lines.append(f"/// {block.doc}, block `{name.removeprefix(block.doc + ': ')}`.")
        lines.append("#[test]")
        lines.append("#[rustfmt::skip]")
        lines.append(f"fn {test_name(name)}() -> Result<(), Box<dyn std::error::Error>> {{")
        lines.extend(block.body)
        lines.append("    #[allow(unreachable_code)]")
        lines.append("    Ok(())")
        lines.append("}")
        lines.append("")
    return "\n".join(lines)


def run_problems(blocks: list[Block], run: list[str], failing: dict[str, str],
                 written: str | None, features: str) -> list[str]:
    """What is wrong with the run list or with the generated test file."""
    known = {b.name for b in blocks}
    problems = [f"the run list names {n!r}, which is not a block of the guide" for n in run
                if n not in known]
    problems += [f"the run list names {n!r}, which does not compile ({failing[n]})" for n in run
                 if n in failing]
    seen: dict[str, str] = {}
    for n in run:
        t = test_name(n)
        if t in seen:
            problems.append(f"{n!r} and {seen[t]!r} would both be the test `{t}`")
        seen[t] = n
    if problems:
        return problems
    expected = render_tests(blocks, run, features)
    if written is None:
        problems.append("tests/guide_examples.rs does not exist: run --write-tests")
    elif written.replace("\r\n", "\n") != expected:
        problems.append(
            "tests/guide_examples.rs is not what the guide generates today (a block on the run "
            "list changed, or the list did): run --write-tests"
        )
    return problems


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------

def self_test() -> int:
    failures: list[str] = []

    def case(name: str, ok: bool) -> None:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
        if not ok:
            failures.append(name)

    guide = "\n".join([
        "# Title", "```rust", "let before = 1;", "```",
        "## 1. First", "text", "```rust", "let a = 1;", "```", "```toml", "x = 1", "```",
        "```rust,ignore", "let b = 2;", "```",
        "## 2. Second", "```", "plain", "```", "```rust", "let c = 3;", "let d = 4;", "```",
    ])
    blocks = extract_blocks(guide)
    names = [b.name for b in blocks]
    case("a block is named by its heading and its position under it",
         names == ["(before the first heading) #1", "1. First #1", "1. First #2", "2. Second #1"])
    case("only rust fences are taken", all("x = 1" not in b.body and "plain" not in b.body for b in blocks))
    case("a block knows the line of its fence", [b.line for b in blocks] == [2, 7, 13, 20])
    case("a block keeps its lines", blocks[3].body == ["let c = 3;", "let d = 4;"])
    other = extract_blocks(guide, "README.md")
    case("a block of another document says which", other[1].name == "README.md: 1. First #1"
         and other[1].doc == "README.md" and blocks[1].doc == "docs/GUIDE.md")
    case("its test does too", test_name(other[1].name) == "the_guides_readme_md_1_first_1_example_runs")
    fence = "```rust\n```\n"
    case("a document nobody has decided about is seen, and the rest are not",
         unlisted({"docs/NEW.md": fence, "README.md": fence, "docs/IMPROVEMENTS_V9.md": fence,
                   "docs/MODEL_BENCHMARKS.md": fence, "docs/PLAIN.md": "```toml\n```\n",
                   "docs/PROSE.md": "every ```rust block\n"}) == ["docs/NEW.md"])
    case("CRLF is read like LF", [b.name for b in extract_blocks(guide.replace("\n", "\r\n"))] == names)

    try:
        extract_blocks("## A\n```rust\nlet a = 1;\n")
        case("a fence that never closes is an error", False)
    except ValueError:
        case("a fence that never closes is an error", True)

    twins = extract_blocks("## A\n```rust\n```\n## A\n```rust\n```\n")
    case("two headings with one text keep counting, so no two blocks share a name",
         [b.name for b in twins] == ["A #1", "A #2"])
    try:
        check_unique([Block("A #1", 1, []), Block("A #1", 9, [])])
        case("two blocks with one name are refused", False)
    except ValueError:
        case("two blocks with one name are refused", True)

    source, spans = render(blocks, set())
    src_lines = source.split("\n")
    case("every block is a function", source.count("fn block_") == 4)
    ok = True
    for first, last, name in spans:
        body = next(b for b in blocks if b.name == name).body
        ok = ok and src_lines[first:first + len(body)] == body and src_lines[first - 1].startswith("fn block_")
        ok = ok and src_lines[last - 1] == "}"
    case("a span covers the signature, the body and the closing brace", ok)

    source2, spans2 = render(blocks, {"1. First #2"})
    case("a skipped block is not rendered", "let b = 2;" not in source2 and len(spans2) == 3)
    case("the others keep their function names when one is skipped",
         "fn block_0003()" in source2 and "fn block_0002()" not in source2)

    def diag(line, text="mismatched types", code="E0308", level="error", file="target/guide_examples/lib.rs"):
        return {"level": level, "message": text, "code": {"code": code} if code else None,
                "spans": [{"file_name": file, "line_start": line, "is_primary": True}], "children": []}

    first_c, last_c, _ = spans[3]
    failing, lost = attribute([diag(first_c + 1)], spans, "guide_examples/lib.rs")
    case("an error is attributed to the block its line is in", list(failing) == ["2. Second #1"] and not lost)
    case("the reason carries the error code", failing["2. Second #1"] == "E0308: mismatched types")
    failing, lost = attribute([diag(first_c + 1, level="warning")], spans, "guide_examples/lib.rs")
    case("a warning fails nothing", not failing and not lost)
    failing, lost = attribute([diag(1)], spans, "guide_examples/lib.rs")
    case("an error outside every block is reported as lost, not dropped", not failing and len(lost) == 1)
    failing, lost = attribute([diag(first_c, file="src\\other.rs")], spans, "guide_examples/lib.rs")
    case("an error in another file is not pinned on a block", not failing and len(lost) == 1)
    failing, lost = attribute([diag(first_c + 1, file="lib.rs")], spans, "guide_examples/lib.rs")
    case("the generated file is recognised by the relative name rustc gives it",
         list(failing) == ["2. Second #1"] and not lost)
    failing, lost = attribute(
        [diag(first_c + 1, file="C:/registry/src/serde-1.0/src/lib.rs")], spans, "guide_examples/lib.rs")
    case("a dependency's lib.rs is not taken for the generated file", not failing and len(lost) == 1)
    failing, lost = attribute([diag(0, text="aborting due to 2 previous errors", code=None)], spans,
                              "guide_examples/lib.rs")
    case("rustc's summary line is not an error of its own", not failing and not lost)
    nested = {"level": "error", "message": "no method", "code": {"code": "E0599"}, "children": [],
              "spans": [{"file_name": "/rustc/x/macros.rs", "line_start": 5,
                         "expansion": {"span": {"file_name": "target\\guide_examples\\lib.rs",
                                                "line_start": spans[1][0] + 1}}}]}
    failing, lost = attribute([nested], spans, "guide_examples/lib.rs")
    case("an error inside a macro is attributed through its expansion", list(failing) == ["1. First #1"])
    hinted = diag(first_c + 1, text="no method named `rerank`", code="E0599")
    hinted["spans"].append({"file_name": "lib.rs", "line_start": spans[1][0] + 1, "is_primary": False})
    hinted["children"] = [{"message": "trait `Reranker` which provides `rerank` is implemented but not in scope",
                           "spans": [{"file_name": "lib.rs", "line_start": spans[0][0] + 1}]}]
    failing, lost = attribute([hinted], spans, "guide_examples/lib.rs")
    case("a suggestion or a secondary label pointing at another block does not blame it",
         list(failing) == ["2. Second #1"] and not lost)
    failing, _ = attribute([diag(spans[1][1], text="unclosed delimiter", code=None)], spans,
                           "guide_examples/lib.rs")
    case("an error on a block's closing brace is that block's", list(failing) == ["1. First #1"])

    exempt = parse_exempt("# comment\n\n1. First #2  --  E0425: cannot find value\n2. Second #1  --  x\n")
    case("the exempt list is read by name", exempt == {"1. First #2": "E0425: cannot find value", "2. Second #1": "x"})
    try:
        parse_exempt("A #1  --  x\nA #1  --  y\n")
        case("a name twice in the list is refused", False)
    except ValueError:
        case("a name twice in the list is refused", True)
    written = format_exempt({"2. Second #1": "E1: b", "1. First #2": "E2: a"}, names)
    case("the list round-trips", parse_exempt(written) == {"1. First #2": "E2: a", "2. Second #1": "E1: b"})
    case("the list is written in guide order and says how many",
         written.index("1. First #2") < written.index("2. Second #1") and "# 2 block(s)." in written)
    case("a heading that starts with # is not taken for a comment",
         parse_exempt("#hash heading #1  --  x\n") == {"#hash heading #1": "x"})

    broken, healed, stale = compare(names, {"1. First #2": "E"}, {"1. First #2": "E"})
    case("what fails and is listed is green", not broken and not healed and not stale)
    broken, healed, stale = compare(names, {"1. First #1": "E0599: no method"}, {})
    case("a block that fails and is not listed is drift", broken == ["1. First #1  --  E0599: no method"])
    broken, healed, stale = compare(names, {}, {"1. First #2": "E"})
    case("a listed block that compiles must leave the list", healed == ["1. First #2"] and not broken)
    broken, healed, stale = compare(names, {}, {"9. Gone #1": "E"})
    case("a listed name with no block is drift", stale == ["9. Gone #1"] and not healed)

    text = manifest("full,a2a")
    case("the generated crate depends on this one with the given features",
         'features = ["full", "a2a"]' in text and 'path = "../.."' in text)
    case("it is its own workspace root", "\n[workspace]\n" in text)
    case("versions come from this crate's manifest", 'serde_json = "1"' in text)
    case("an optional dependency is not optional there", "optional" not in text and "tokio = {" in text)
    case("FEATURES_STD is read from ci.yml", "full" in features_std().split(","))

    shown = extract_blocks("## A\n```rust,compile_fail\nlet x: u8 = 1.0;\n```\n```rust,ignore\nlet y = 1;\n```\n")
    case("a compile_fail fence is read as such, and another word is not",
         [b.must_fail for b in shown] == [True, False])
    case("a compile_fail block that compiles is drift", compile_fail_that_compile(shown, {}) == ["A #1"])
    case("one that does not compile is what is expected",
         compile_fail_that_compile(shown, {"A #1": "E0308"}) == [])

    def artifact(name, fresh):
        return json.dumps({"reason": "compiler-artifact", "target": {"name": name}, "fresh": fresh})

    _, fresh = read_events(artifact("serde", True) + "\n" + artifact("guide_examples", False))
    case("a crate cargo compiled is not fresh", fresh is False)
    _, fresh = read_events(artifact("guide_examples", True))
    case("a crate cargo did not compile is seen as fresh", fresh is True)
    _, fresh = read_events(artifact("serde", True))
    case("no artifact of ours is neither", fresh is None)
    msgs, _ = read_events(json.dumps({"reason": "compiler-message", "target": {"name": "guide_examples"},
                                      "message": {"level": "error", "message": "x"}}))
    case("the diagnostics of the generated crate are kept", len(msgs) == 1)
    try:
        read_events(json.dumps({"reason": "compiler-message", "target": {"name": "ai_assistant"},
                                "message": {"level": "error", "message": "x"}}))
        case("an error in a dependency stops the gate", False)
    except RuntimeError:
        case("an error in a dependency stops the gate", True)

    case("a test is named after its block",
         test_name("25. Response Caching #1") == "the_guides_25_response_caching_1_example_runs")
    case("punctuation in a heading does not reach the test name",
         test_name("76. REPL/CLI, Neural Reranking & A/B Testing #2")
         == "the_guides_76_repl_cli_neural_reranking_a_b_testing_2_example_runs")
    run = parse_run("# comment\n#\n\n2. Second #1\n1. First #1\n")
    case("the run list is read by name, in its own order", run == ["2. Second #1", "1. First #1"])
    try:
        parse_run("A #1\nA #1\n")
        case("a name twice in the run list is refused", False)
    except ValueError:
        case("a name twice in the run list is refused", True)
    tests = render_tests(blocks, run, "full,a2a")
    case("every block on the run list is a test", tests.count("#[test]") == 2)
    case("the body of a test is the block, as written", "\nlet c = 3;\nlet d = 4;\n" in tests)
    case("the tests are compiled only under the guide's features",
         '#![cfg(all(feature = "full", feature = "a2a"))]' in tests)
    case("a block not on the list is not a test", "let before = 1;" not in tests)
    case("rustfmt is told to leave every body alone", tests.count("#[rustfmt::skip]") == 2)
    long = render_tests(blocks, run, ",".join(f"feature-number-{i}" for i in range(9)))
    case("a feature list too long for one line is written the way rustfmt writes it",
         '#![cfg(all(\n    feature = "feature-number-0",\n' in long
         and '    feature = "feature-number-8"\n))]' in long)
    case("no line number is written, so an edit elsewhere in the guide changes nothing",
         "GUIDE.md:" not in tests)
    case("a list that matches its file is green", run_problems(blocks, run, {}, tests, "full,a2a") == [])
    case("CRLF in the written file is not drift",
         run_problems(blocks, run, {}, tests.replace("\n", "\r\n"), "full,a2a") == [])
    changed = [Block(b.name, b.line, ["let c = 4;"] if b.name == "2. Second #1" else b.body) for b in blocks]
    case("a block that changed in the guide makes the file stale",
         len(run_problems(changed, run, {}, tests, "full,a2a")) == 1)
    case("a change of feature set makes the file stale",
         len(run_problems(blocks, run, {}, tests, "full")) == 1)
    case("a missing file is a problem", len(run_problems(blocks, run, {}, None, "full,a2a")) == 1)
    case("a name that is no block is a problem",
         "not a block" in run_problems(blocks, ["9. Gone #1"], {}, tests, "full")[0])
    case("a block that does not compile cannot be on the run list",
         "does not compile" in run_problems(blocks, run, {"1. First #1": "E0425: x"}, tests, "full")[0])
    twins = [Block("A b #1", 1, ["let x = 1;"]), Block("A-b #1", 5, ["let y = 2;"])]
    case("two blocks that would share a test name are refused",
         "would both be" in run_problems(twins, ["A b #1", "A-b #1"], {}, "", "full")[0])

    print(f"\n{'OK' if not failures else 'FAILED'}: {len(failures)} failure(s)")
    return 1 if failures else 0


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--update", action="store_true", help="rewrite the exempt list")
    parser.add_argument("--list", action="store_true", help="print the block names and stop")
    parser.add_argument("--write-tests", action="store_true",
                        help="rewrite tests/guide_examples.rs from the guide and the run list")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    texts = documents()
    blocks = [b for doc in DOCS for b in extract_blocks(texts[doc], doc)]
    check_unique(blocks)
    names = [b.name for b in blocks]
    if args.list:
        for b in blocks:
            print(f"{b.doc}:{b.line}  {b.name}")
        return 0

    run = parse_run(RUN.read_text(encoding="utf-8")) if RUN.exists() else []
    if args.write_tests:
        missing = [n for n in run if n not in names]
        if missing:
            print(f"the run list names blocks the guide does not have: {missing}", file=sys.stderr)
            return 1
        TESTS.parent.mkdir(exist_ok=True)
        io.open(TESTS, "w", encoding="utf-8", newline="\n").write(render_tests(blocks, run, features_std()))
        print(f"wrote {TESTS.relative_to(ROOT)} with {len(run)} test(s)")
        return 0

    print(f"{len(blocks)} rust block(s) in {len(DOCS)} document(s)", flush=True)
    try:
        failing = failing_blocks(blocks, verbose=True)
    except RuntimeError as error:
        print(f"INSTRUMENT FAILURE: {error}", file=sys.stderr)
        return 2
    tame = compile_fail_that_compile(blocks, failing)
    expected = [b.name for b in blocks if b.must_fail]
    failing = {n: why for n, why in failing.items() if n not in expected}
    compiled = len(blocks) - len(failing) - len(expected)
    print(f"{compiled} compile, {len(failing)} do not, {len(expected)} must not")

    if args.update:
        io.open(EXEMPT, "w", encoding="utf-8", newline="\n").write(format_exempt(failing, names))
        print(f"wrote {EXEMPT.relative_to(ROOT)} with {len(failing)} block(s)")
        return 0

    exempt = parse_exempt(EXEMPT.read_text(encoding="utf-8")) if EXEMPT.exists() else {}
    for name in tame:
        print(f"DRIFT (is fenced `compile_fail` and compiles): {name}")
    broken, healed, stale = compare(names, failing, exempt)
    for title, items in [
        ("does not compile and is not on the exempt list", broken),
        ("is on the exempt list and compiles now: take it off the list", healed),
        ("is on the exempt list and names no block of the guide", stale),
    ]:
        for item in items:
            print(f"DRIFT ({title}): {item}")
    written = TESTS.read_text(encoding="utf-8") if TESTS.exists() else None
    stale_tests = run_problems(blocks, run, failing, written, features_std()) if run or written else []
    for item in stale_tests:
        print(f"DRIFT (the examples that are run): {item}")
    new_docs = unlisted(texts)
    for doc in new_docs:
        print(f"DRIFT (has rust blocks and is in neither DOCS nor NOT_COMPILED): {doc}")
    count = len(new_docs) + len(tame) + len(broken) + len(healed) + len(stale) + len(stale_tests)
    if count:
        print(f"\n{count} problem(s). See the header of this script.")
        return 1
    print(f"OK: {compiled} block(s) compile, {len(exempt)} exempt by name, {len(run)} run as tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
