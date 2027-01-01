#!/usr/bin/env python3
"""
V574 -- every feature builds on its own.

`cargo check --no-default-features --features <one> --lib`, for each feature of
the manifest. A feature that only builds on top of others it does not declare is
a wrong manifest: the first time this was run, 28 of 98 failed, and they came
down to ten causes --- a module that used another feature's types without
saying so (`rag` used `tools`, `eval` used `analytics`, `egui-widgets` used
four), a re-export gated on the wrong feature, a constant that lived inside
another feature's module --- plus one that was worse: `aws-bedrock` did not
build under ANY feature set, and the feature ratchet excused it with "needs AWS
credentials".

CI does not ask this question. Its feature matrix builds each feature ON TOP OF
the documented minimum of eight (`FEATURES_MIN`), which is what the project
supports, and that minimum hides every missing edge towards one of its eight.

It is 98 separate builds: warm, on the development machine, 25 minutes. So no
push waits for it: `features-alone-weekly.yml` runs it once a week in four parts
and opens an issue if one fails. Run it by hand after touching a `[features]`
line or a `#[cfg(feature)]`.

The three features in NEEDS_THE_MACHINE build native code from their
dependencies' build scripts. Whether they build says something about the
machine (a C++ toolchain, CMake, `protoc`), not about the manifest, so they are
tried and reported apart and do not fail the run.

Usage:
    python scripts/check_features_alone.py            # all; exit 1 if any fails
    python scripts/check_features_alone.py rag eval   # only these
    python scripts/check_features_alone.py --part 2/4 # the second quarter of all
    python scripts/check_features_alone.py --self-test
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Features whose failure is the machine's, with what they need.
NEEDS_THE_MACHINE = {
    "local-inference-llama-cpp": "builds llama.cpp: a C++ toolchain and CMake",
    "whisper-local": "builds whisper.cpp: a C++ toolchain and CMake",
    "vector-lancedb": "its build script runs `protoc` (set PROTOC)",
}

# `default` is `full`, which every other job builds.
NOT_A_COMBINATION = {"default"}


def features() -> list[str]:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    return sorted(manifest["features"])


def part(names: list[str], asked: str) -> list[str]:
    """`2/4`: one of every four, starting at the second. Dealt out and not cut in
    blocks, so that the heavy families (`vector-*`, `tabular-*`) are shared."""
    which, _, of = asked.partition("/")
    if not (which.isdigit() and of.isdigit() and 1 <= int(which) <= int(of)):
        raise ValueError(f"--part wants N/M with 1 <= N <= M, not {asked!r}")
    return names[int(which) - 1 :: int(of)]


def first_errors(stderr: str, limit: int = 3) -> list[str]:
    """The lines of cargo's short output that are errors, without the summary."""
    out = []
    for line in stderr.splitlines():
        if ": error" in line or line.startswith("error"):
            if line.startswith("error: could not compile"):
                continue
            out.append(line.strip())
    return out[:limit]


def downloaded(stderr: str) -> list[str]:
    """Lines that say cargo went to the network. Never filtered out: a build
    that downloads is something the person running this has to see."""
    return [
        l.strip()
        for l in stderr.splitlines()
        if l.strip().startswith(("Downloading", "Downloaded", "Updating"))
    ]


def check(feature: str) -> tuple[bool, list[str], list[str], float]:
    started = time.time()
    proc = subprocess.run(
        ["cargo", "check", "--no-default-features", "--features", feature, "--lib",
         "--message-format=short"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=dict(os.environ),
    )
    return (proc.returncode == 0, first_errors(proc.stderr), downloaded(proc.stderr),
            time.time() - started)


def self_test() -> int:
    failures = []

    def case(name: str, ok: bool) -> None:
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
        if not ok:
            failures.append(name)

    stderr = "\n".join([
        "    Checking ai_assistant v0.2.0",
        "src\\rag.rs:10:5: error[E0432]: unresolved import `crate::tools`: could not find",
        "src\\rag.rs:12:1: warning: unused import",
        "error: could not compile `ai_assistant` (lib) due to 1 previous error",
    ])
    errs = first_errors(stderr)
    case("an error line is kept and cargo's summary is not", len(errs) == 1 and "E0432" in errs[0])
    case("a warning is not an error", all("warning" not in e for e in errs))
    case("a clean build has no errors", first_errors("    Finished `dev` profile") == [])
    case("only the first few are kept",
         len(first_errors("\n".join(f"a.rs:{i}:1: error[E0001]: x" for i in range(9)))) == 3)
    case("a download is reported, not filtered out",
         downloaded("   Updating crates.io index\n  Downloaded foo v1.0.0\n   Compiling foo") ==
         ["Updating crates.io index", "Downloaded foo v1.0.0"])
    names = features()
    case("the features come from the manifest", "full" in names and "rag" in names and len(names) > 50)
    case("every machine-dependent feature is a real feature",
         all(f in names for f in NEEDS_THE_MACHINE))
    parts = [part(names, f"{n}/4") for n in range(1, 5)]
    case("the parts are all of them, once each", sorted(sum(parts, [])) == names and all(parts))
    refused = 0
    for wrong in ("0/4", "5/4", "2", "a/b", ""):
        try:
            part(names, wrong)
        except ValueError:
            refused += 1
    case("a part that is not one is refused", refused == 5)
    case("`default` is not checked as a combination", "default" in names and "default" in NOT_A_COMBINATION)
    print(f"\n{'OK' if not failures else 'FAILED'}: {len(failures)} failure(s)")
    return 1 if failures else 0


def main() -> int:
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test()
    known = features()
    wanted = args or [f for f in known if f not in NOT_A_COMBINATION]
    if args[:1] == ["--part"]:
        try:
            wanted = part([f for f in known if f not in NOT_A_COMBINATION], " ".join(args[1:]))
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
    unknown = [f for f in wanted if f not in known]
    if unknown:
        print(f"not a feature of this crate: {', '.join(unknown)}", file=sys.stderr)
        return 2

    broken, machine, network = [], [], []
    for feature in wanted:
        ok, errors, net, secs = check(feature)
        network += [f"{feature}: {line}" for line in net]
        if ok:
            print(f"  ok    {feature}  ({secs:.0f} s)", flush=True)
        elif feature in NEEDS_THE_MACHINE:
            machine.append(feature)
            print(f"  ----  {feature}: not built here ({NEEDS_THE_MACHINE[feature]})", flush=True)
        else:
            broken.append(feature)
            print(f"  FAIL  {feature}", flush=True)
            for line in errors:
                print(f"          {line[:200]}", flush=True)

    print()
    if network:
        print("cargo went to the network during this run:")
        for line in network:
            print(f"  {line}")
    if machine:
        print(f"{len(machine)} not built on this machine, which says nothing about the manifest: "
              f"{', '.join(machine)}")
    if broken:
        print(f"FAIL - {len(broken)} of {len(wanted)} feature(s) do not build alone: "
              f"{', '.join(broken)}")
        print("Declare what the feature uses in Cargo.toml, or gate the use on the feature it needs.")
        return 1
    print(f"OK - {len(wanted) - len(machine)} feature(s) build alone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
