#!/usr/bin/env python3
"""Keep `target/` from filling the disk.

Cargo never deletes what it built for another version or another set of features, so
with 42 binaries and a version a day the folder only grows: on 2027-01-01 it had
631 GiB of this crate alone and there was no space left to compile.

    python scripts/build_space.py            # clean if it has to, and say what it did
    python scripts/build_space.py --dry-run  # only say it
    python scripts/build_space.py --self-test

It cleans when this crate holds more than `--most` GB or the disk has less than
`--free` GB, and only what cargo built of this crate for development: the
dependencies, which are what takes longest, and the releases stay. It exits with 1
if there is still less than `--free`, so that `build_space.py && cargo ...` does not
start a build that will not fit. While something is compiling it touches nothing.
"""

import argparse
import os
import shutil
import subprocess
import sys

GB = 10**9
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def target():
    return os.environ.get("CARGO_TARGET_DIR") or os.path.join(ROOT, "target")


def size(folder):
    total = 0
    for base, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.stat(os.path.join(base, name)).st_size
            except OSError:
                pass  # It went away while counting
    return total


def decide(held, free, most, least):
    """Why it has to clean, or None."""
    if held > most:
        return f"this crate holds {held / GB:.0f} GB, more than {most / GB:.0f}"
    if free < least:
        return f"the disk has {free / GB:.0f} GB free, less than {least / GB:.0f}"
    return None


def compiling():
    names = ("cargo", "rustc")
    command = ["tasklist", "/FO", "CSV", "/NH"] if os.name == "nt" else ["ps", "-eo", "comm="]
    listed = subprocess.run(command, capture_output=True, text=True, errors="replace").stdout
    running = {line.split(",")[0].strip('" ').rsplit("/", 1)[-1] for line in listed.splitlines()}
    return any(name in running or f"{name}.exe" in running for name in names)


def self_test():
    cases = [
        ((10, 200, 60, 50), False),
        ((61, 200, 60, 50), True),
        ((10, 49, 60, 50), True),
        ((60, 50, 60, 50), False),
    ]
    wrong = [case for case, wanted in cases if bool(decide(*(n * GB for n in case))) != wanted]
    for case in wrong:
        print("self-test: wrong answer for", case)
    print(f"self-test: {len(cases) - len(wrong)} of {len(cases)}")
    return bool(wrong)


def main():
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--most", type=float, default=60, help="GB this crate may hold (60)")
    args.add_argument("--free", type=float, default=50, help="GB the disk must have free (50)")
    args.add_argument("--dry-run", action="store_true")
    args.add_argument("--self-test", action="store_true")
    args = args.parse_args()
    if args.self_test:
        return self_test()

    held = size(os.path.join(target(), "debug", "incremental"))
    for folder in ("deps", "build", ".fingerprint"):
        folder = os.path.join(target(), "debug", folder)
        if os.path.isdir(folder):
            for entry in os.scandir(folder):
                if entry.name.startswith(("ai_", "libai_")):
                    held += size(entry.path) if entry.is_dir() else entry.stat().st_size
    free = shutil.disk_usage(ROOT).free
    why = decide(held, free, args.most * GB, args.free * GB)
    if why is None:
        print(f"build space: {held / GB:.0f} GB of this crate, {free / GB:.0f} GB free")
        return 0
    print(f"build space: {why}")
    if args.dry_run:
        return 1
    if compiling():
        print("build space: something is compiling, so nothing was cleaned")
    else:
        clean = ["cargo", "clean", "--offline", "-p", "ai_assistant", "--profile", "dev"]
        if subprocess.run(clean, cwd=ROOT).returncode != 0:
            return 1
        free = shutil.disk_usage(ROOT).free
    print(f"build space: {free / GB:.0f} GB free")
    return int(free < args.free * GB)


if __name__ == "__main__":
    sys.exit(main())
