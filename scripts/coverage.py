#!/usr/bin/env python3
"""Line coverage of the library tests that CI runs (`FEATURES_STD --lib`).

    rustup component add llvm-tools-preview     # once
    python scripts/coverage.py                  # ~5 min and ~10 GB, in a build folder of its own
    python scripts/coverage.py --report-only    # the last measurement again

It gives two figures. The first counts every line of `src/`, and that includes the
tests, which run by definition. The second leaves out the modules under `cfg(test)`:
that is the one that says something of the code.

A line that ran is not a line that was checked. For that there are the mutations
(`scripts/mutate.py`).
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEST_FILE = re.compile(r"(^|/)(tests|feature_combos)\.rs$|/tests/")


def features():
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    return re.search(r'^\s*FEATURES_STD:\s*"([^"]+)"', ci, re.M).group(1)


def lines_of_tests(text):
    """The numbers of the lines inside a block under `#[cfg(test)]`."""
    lines, found = text.split("\n"), set()
    for i, line in enumerate(lines):
        if not re.match(r"\s*#\[cfg\((all\()?test\b", line):
            continue
        start = i + 1
        while start < len(lines) and lines[start].strip().startswith("#"):
            start += 1
        if start == len(lines) or not lines[start].rstrip().endswith("{"):
            continue
        closing = " " * (len(line) - len(line.lstrip())) + "}"
        end = start + 1
        while end < len(lines) and not lines[end].startswith(closing):
            end += 1
        found.update(range(i + 1, end + 2))
    return found


def read_lcov(text):
    """`{file: {line: times it ran}}`."""
    files, current = {}, {}
    for line in text.splitlines():
        if line.startswith("SF:"):
            current = files.setdefault(line[3:].replace("\\", "/"), {})
        elif line.startswith("DA:"):
            number, times = map(int, line[3:].split(",")[:2])
            current[number] = max(current.get(number, 0), times)
    return files


def self_test():
    source = "fn a() {}\n#[cfg(test)]\nmod tests {\n    fn b() {\n    }\n}\nfn c() {}"
    lcov = "SF:x\\src\\a.rs\nDA:1,0\nDA:1,3\nDA:7,0\nend_of_record\n"
    checks = {
        "only the block of the tests": lines_of_tests(source) == {2, 3, 4, 5, 6},
        "an attribute over a line that opens no block": not lines_of_tests("#[cfg(test)]\nuse x;"),
        "the copy of a line that ran counts": read_lcov(lcov) == {"x/src/a.rs": {1: 3, 7: 0}},
        "the features are read from CI": "full" in features().split(","),
    }
    for name, good in checks.items():
        print(f"  [{'ok' if good else 'FAIL'}] {name}")
    return 0 if all(checks.values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=str(ROOT / "target/coverage"))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()

    out = pathlib.Path(args.dir).resolve()
    lcov, raw = out / "lines.lcov", out / "raw"
    if not args.report_only:
        raw.mkdir(parents=True, exist_ok=True)
        for old in raw.glob("*.profraw"):
            old.unlink()
        env = dict(
            os.environ,
            CARGO_TARGET_DIR=str(out / "build"),
            CARGO_INCREMENTAL="0",
            RUSTFLAGS="-C instrument-coverage",
            LLVM_PROFILE_FILE=str(raw / "%p-%m.profraw"),
        )
        command = ["cargo", "test", "--features", features(), "--lib"]
        done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\n".join(l for l in done.stdout.splitlines() if l.startswith("test result")))
        if done.returncode:
            sys.exit(done.stderr[-2000:] + "\nthe tests did not pass: there is no figure")
        program = re.search(r"Running unittests \S+ \((.+)\)", done.stderr).group(1)
        program = str(ROOT / program)

        rustc = lambda *a: subprocess.run(["rustc", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        host = re.search(r"^host: (.+)$", rustc("-vV"), re.M).group(1)
        tools = pathlib.Path(rustc("--print", "sysroot").strip()) / "lib/rustlib" / host / "bin"
        if not any(tools.glob("llvm-cov*")):
            sys.exit("llvm-cov is not there: rustup component add llvm-tools-preview")
        profile, listed = out / "all.profdata", out / "raw.txt"
        listed.write_text("\n".join(map(str, raw.glob("*.profraw"))), encoding="utf-8")
        subprocess.run([tools / "llvm-profdata", "merge", "-sparse", f"--input-files={listed}", "-o", profile], check=True)
        with lcov.open("wb") as f:
            export = [tools / "llvm-cov", "export", "--format=lcov", f"--instr-profile={profile}", program]
            subprocess.run(export, stdout=f, check=True)

    src = (ROOT / "src").as_posix() + "/"
    everything, code, per_file = [0, 0], [0, 0], {}
    for name, ran in read_lcov(lcov.read_text(encoding="utf-8")).items():
        if not name.lower().startswith(src.lower()):
            continue
        tests = lines_of_tests(pathlib.Path(name).read_text(encoding="utf-8").replace("\r\n", "\n"))
        short, own = name[len(src):], [0, 0]
        for number, times in ran.items():
            everything[0] += times > 0
            everything[1] += 1
            if number not in tests and not TEST_FILE.search("/" + short):
                own[0] += times > 0
                own[1] += 1
        if own[1]:
            per_file[short] = own
            code[0] += own[0]
            code[1] += own[1]
    if not code[1]:
        sys.exit("no line of src/ in the measurement")
    say = lambda a: f"{100 * a[0] / a[1]:.1f} % ({a[0]:,} of {a[1]:,})"
    print("every line of src/:      ", say(everything))
    print("without the tests' code: ", say(code))
    print("\nwhere more lines did not run:")
    for short, own in sorted(per_file.items(), key=lambda kv: kv[1][0] - kv[1][1])[:20]:
        print(f"  {own[1] - own[0]:6,}  {say(own):26} {short}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
