"""Ownership guard: fails when a member's branch changes a file that member does not own.

The branch name gives the member: m<n>-<topic> is M<n>, core-<topic> is M1. M1 may change any file; every
other member only the files docs/OWNERSHIP.yaml lists for them, and never a conftest.py. When the pull
request's author and the repository owner are both given, a core-<topic> or m1-<topic> branch passes only for
the owner. The ownership workflow runs the base branch's copy on every pull request:

    python scripts/check_ownership.py --branch m3-rag --base <base sha> --head <head sha>
        --author <pull request author> --owner <repository owner>

Run locally, --head defaults to HEAD and the author check is left out:

    python scripts/check_ownership.py --branch m3-rag --base origin/main
"""

import argparse
import re
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

import yaml

OWNERSHIP_FILE = Path(__file__).resolve().parents[1] / "docs" / "OWNERSHIP.yaml"
MEMBER_BRANCH = re.compile(r"m([1-7])-[a-z0-9-]+")
CORE_BRANCH = re.compile(r"core-[a-z0-9-]+")
CONFTEST = "conftest.py"
BRANCH_RULE = "branch must be named m<n>-<topic>, topic in lowercase letters, digits and hyphens, e.g. m3-rag"
RESERVED_RULE = "branch core-<topic> / m1-<topic> is reserved for the repository owner"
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


def _is_conftest(path: str) -> bool:
    """True for a file named conftest.py in any folder: pytest loads it into the run, so it can hide tests."""
    return PurePosixPath(path).name == CONFTEST


def violations(member: str, changed: list[str], ownership: dict[str, list[str]]) -> list[str]:
    """The changed paths the member may not change, in their order; M1 owns every file.

    A path is refused when no glob of the member matches it, or when it is a conftest.py, even inside a glob.
    Globs match case-sensitively on every platform, and `*` also matches `/`.
    """
    if member == "M1":
        return []
    globs = ownership.get(member, [])
    return [
        path for path in changed if _is_conftest(path) or not any(fnmatchcase(path, glob) for glob in globs)
    ]


def changed_files(base: str, head: str = "HEAD") -> list[str]:
    """Paths changed on head since it left base. A moved file counts as both its old and its new path."""
    result = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...{head}"],
        capture_output=True,
        check=True,
        encoding="utf-8",
        errors="replace",
    )
    return [path for path in result.stdout.split("\0") if path]


def _violation_line(member: str, path: str) -> str:
    if _is_conftest(path):
        return f"{member} may not change {path}: keep fixtures inside the test module, never in a {CONFTEST}"
    return f"{member} may not change {path} (see docs/OWNERSHIP.yaml)"


def _fail(message: str) -> int:
    """Print the first line of message to stderr; return the failing exit code."""
    print(message.strip().splitlines()[0], file=sys.stderr)
    return 1


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fail when a branch changes files its member does not own.")
    parser.add_argument("--branch", required=True, help="branch name, e.g. m3-rag")
    parser.add_argument("--base", required=True, help="ref the branch is merged into, e.g. origin/main")
    parser.add_argument("--head", default="HEAD", help="commit to check (default: HEAD)")
    parser.add_argument("--author", help="login of the pull request's author")
    parser.add_argument("--owner", help="login of the repository owner")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = _parse_args(argv)
    member = member_from_branch(args.branch)
    if member is None:
        return _fail(BRANCH_RULE)
    if member == "M1" and args.author is not None and args.owner is not None and args.author != args.owner:
        return _fail(RESERVED_RULE)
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
        changed = changed_files(args.base, args.head)
    except OSError as error:
        return _fail(f"cannot run git: {error}")
    except subprocess.CalledProcessError as error:
        return _fail(f"cannot list the files changed between {args.base} and {args.head}: {error.stderr}")
    found = violations(member, changed, ownership)
    for path in found:
        print(_violation_line(member, path))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
