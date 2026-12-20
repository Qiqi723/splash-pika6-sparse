#!/usr/bin/env python3
"""Check a clean pinned Splash checkout. Only --apply changes the working tree."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

PATCHES = {
    "df828932987567460e30b0abe70ef8c174b3207f": (
        "sparse-on-df828932.patch", "bb21ad208b8822c67a39c655da27a105cb042c2ed6d9920f36ce63a440146e9b"),
    "26b9fe2cc13fdcda1c5302f5bbb959a66a979883": (
        "087cad26-on-26b9fe2c.patch", "eb01acac14815e6652ed179e039496ce9d0ed82d5bcbf1c6568a39a710fef8e3"),
}


def checked_path(base):
    if base not in PATCHES:
        raise ValueError(f"Unknown HEAD {base}. Use a clean checkout at a base listed in HANDOFF.md.")
    name, expected = PATCHES[base]
    patch = Path(__file__).resolve().parents[1] / "patches" / name
    if sha256(patch.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Patch checksum mismatch: {name}")
    return patch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkout", type=Path, help="Splash engine repository root, not the handoff folder")
    ap.add_argument("--apply", action="store_true", help="Apply to working tree without staging or committing")
    args = ap.parse_args()
    root = args.checkout.resolve()

    def git(*argv):
        return subprocess.check_output(["git", "-C", str(root), *argv], text=True).strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            ap.error("Pass the repository root")
        patch = checked_path(git("rev-parse", "HEAD"))
        if git("status", "--porcelain", "--untracked-files=normal"):
            ap.error("Checkout has changes. Use a separate clean checkout.")
        git("apply", "--check", "--whitespace=error", str(patch))
        print(f"PASS: {patch.name} applies cleanly")
        if args.apply:
            git("apply", "--whitespace=error", str(patch))
            print("Applied to working tree only. Review modified files and the two new tests with git status.")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
