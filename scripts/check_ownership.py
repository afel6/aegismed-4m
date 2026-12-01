"""Ownership guard: fails when a member's branch changes a file that member does not own.

The branch name gives the member: m<n>-<topic> is M<n>, core-<topic> is M1. M1 may change any file; every
other member only the files docs/OWNERSHIP.yaml lists for them. CI runs it on every pull request:

    python scripts/check_ownership.py --branch m3-rag --base origin/main
"""

import argparse
import re
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

OWNERSHIP_FILE = Path(__file__).resolve().parents[1] / "docs" / "OWNERSHIP.yaml"
MEMBER_BRANCH = re.compile(r"m([1-7])-[a-z0-9-]+")
CORE_BRANCH = re.compile(r"core-[a-z0-9-]+")
BRANCH_RULE = "branch must be named m<n>-<topic>, e.g. m3-rag"
OWNERSHIP_RULE = "docs/OWNERSHIP.yaml must map each member to a list of globs, e.g. M3: [src/rag/**]"


def member_from_branch(branch: str) -> str | None:
    """M<n> for a branch m<n>-<topic>, M1 for core-<topic>, None for any other name."""
    if match := MEMBER_BRANCH.fullmatch(branch):
        return f"M{match.group(1)}"
    if CORE_BRANCH.fullmatch(branch):
        return "M1"
    return None


def _is_ownership(data: object) -> bool:
    """True when data maps each member to a list of glob strings, the shape docs/OWNERSHIP.yaml must have."""
    return isinstance(data, dict) and all(
        isinstance(globs, list) and all(isinstance(glob, str) for glob in globs) for globs in data.values()
    )


def violations(member: str, changed: list[str], ownership: dict[str, list[str]]) -> list[str]:
    """The changed paths no glob of the member matches, in their order; M1 owns every file.

    Globs match case-sensitively on every platform, and `*` also matches `/`.
    """
    if member == "M1":
        return []
    globs = ownership.get(member, [])
    return [path for path in changed if not any(fnmatchcase(path, glob) for glob in globs)]


def changed_files(base: str) -> list[str]:
    """Paths changed on HEAD since it left base. A moved file counts as both its old and its new path."""
    result = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"],
        capture_output=True,
        check=True,
        encoding="utf-8",
        errors="replace",
    )
    return [path for path in result.stdout.split("\0") if path]


def _fail(message: str) -> int:
    """Print the first line of message to stderr; return the failing exit code."""
    print(message.strip().splitlines()[0], file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Fail when a branch changes files its member does not own.")
    parser.add_argument("--branch", required=True, help="branch name, e.g. m3-rag")
    parser.add_argument("--base", required=True, help="ref the branch is merged into, e.g. origin/main")
    args = parser.parse_args(argv)
    member = member_from_branch(args.branch)
    if member is None:
        return _fail(BRANCH_RULE)
    try:
        text = OWNERSHIP_FILE.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return _fail(f"cannot read docs/OWNERSHIP.yaml: {error}")
    try:
        ownership = yaml.safe_load(text)
    except Exception as error:  # the loader raises KeyError, IndexError and more on bad content
        return _fail(f"cannot parse docs/OWNERSHIP.yaml: {error}")
    if not _is_ownership(ownership):
        return _fail(OWNERSHIP_RULE)
    try:
        changed = changed_files(args.base)
    except OSError as error:
        return _fail(f"cannot run git: {error}")
    except subprocess.CalledProcessError as error:
        return _fail(f"cannot list the files changed since {args.base}: {error.stderr}")
    found = violations(member, changed, ownership)
    for path in found:
        print(f"{member} may not change {path} (see docs/OWNERSHIP.yaml)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
