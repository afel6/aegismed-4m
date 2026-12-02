"""Ownership guard: fails when a member's branch changes a file that member does not own.

The branch name gives the member: m<n>-<topic> is M<n>, core-<topic> is M1. M1 may change any file; every
other member only the files docs/OWNERSHIP.yaml lists for them, never a test settings file (conftest.py,
pytest.ini, .pytest.ini, pytest.toml, .pytest.toml, tox.ini, setup.cfg, pyproject.toml) in any folder and in
any letter case, and may delete a pending flag but never add or change one (a submodule or link in its place
included). When the pull request's author and the repository owner are both given, a core-<topic> or
m1-<topic> branch passes only for the owner. When the author is given, it must be the login the `logins` map
of docs/OWNERSHIP.yaml names for the branch's member: a member branch (M2-M8) fails when the map names none,
and a core-<topic> or m1-<topic> branch is then checked against the owner only. A head with more than one
merge base with the base is refused, because the three-dot diff then compares against one of them only. Every
printed line shows each character that is not printable (ESC, CR, U+202E, ...) as its escape, and one its
output's encoding lacks as its backslash escape. The ownership workflow runs the base branch's copy on every
pull request:

    python scripts/check_ownership.py --branch m3-rag --base <base sha> --head <head sha>
        --author <pull request author> --owner <repository owner>

Run locally, --head defaults to HEAD and the author check is left out:

    python scripts/check_ownership.py --branch m3-rag --base refs/remotes/origin/main
"""

import argparse
import io
import os
import re
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

import yaml

OWNERSHIP_FILE = Path(__file__).resolve().parents[1] / "docs" / "OWNERSHIP.yaml"
MEMBER_BRANCH = re.compile(r"m([1-8])-[a-z0-9-]+")
CORE_BRANCH = re.compile(r"core-[a-z0-9-]+")
MEMBER_ID = re.compile(r"M[1-8]")
CONFTEST = "conftest.py"
# Files pytest loads into the run (conftest.py) or reads its settings from: each can hide tests.
TEST_CONFIG_FILES = frozenset(
    {
        CONFTEST,
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "tox.ini",
        "setup.cfg",
        "pyproject.toml",
    }
)
PENDING_DIR = "tests/acceptance/pending/"
DELETED = "D"
LOGINS = "logins"
BRANCH_RULE = "branch must be named m<n>-<topic>, topic in lowercase letters, digits and hyphens, e.g. m3-rag"
RESERVED_RULE = "branch core-<topic> / m1-<topic> is reserved for the repository owner"
OWNERSHIP_RULE = "docs/OWNERSHIP.yaml must map each member to a list of globs, e.g. M3: [src/rag/**]"
LOGINS_RULE = "docs/OWNERSHIP.yaml logins must map a member to a GitHub login, e.g. M3: someuser"


class GuardError(Exception):
    """A reason the check fails before it can compare any file, as one line."""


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


def _is_logins(data: object) -> bool:
    """True when data maps member ids M1-M8 to non-empty login strings."""
    return isinstance(data, dict) and all(
        isinstance(member, str) and MEMBER_ID.fullmatch(member) and isinstance(login, str) and login
        for member, login in data.items()
    )


def _is_test_config(path: str) -> bool:
    """True for a file that pytest loads into the run or reads its settings from, in any folder and any letter
    case: Windows and macOS file systems ignore case, so pytest there loads a Conftest.py."""
    return PurePosixPath(path).name.casefold() in TEST_CONFIG_FILES


def printable(text: str) -> str:
    """text with each character that is not printable (ESC, CR, U+202E, ...) replaced by its backslash escape,
    so a printed line cannot move the cursor, erase or reorder what the terminal shows."""
    return "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in text)


def escape_unencodable_output() -> None:
    """Make standard output write a character its encoding lacks as its backslash escape, as standard error
    already does: on Windows a pipe encodes cp1252, and a path or branch name can hold any character."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")


def _is_pending_flag(path: str) -> bool:
    return path.startswith(PENDING_DIR)


def violations(
    member: str,
    changed: list[str],
    ownership: dict[str, list[str]],
    kept: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """The changed paths the member may not change, in their order; M1 owns every file.

    A path is refused when no glob of the member matches it, when it is a test settings file, even inside a
    glob, or when the branch adds or changes it without deleting it (it is in `kept`) under
    tests/acceptance/pending/: flags can only be deleted, and a flag turned into a submodule or a link still
    leaves a path behind. Globs match case-sensitively on every platform, and `*` also matches `/`; settings
    file names match in any letter case.
    """
    if member == "M1":
        return []
    globs = ownership.get(member, [])
    return [
        path
        for path in changed
        if _is_test_config(path)
        or (path in kept and _is_pending_flag(path))
        or not any(fnmatchcase(path, glob) for glob in globs)
    ]


def _git(args: list[str], failure: str) -> str:
    """The output of git with these arguments; GuardError naming `failure` when git cannot run or fails."""
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, check=True, encoding="utf-8", errors="replace"
        )
    except OSError as error:
        raise GuardError(f"cannot run git: {error}") from error
    except subprocess.CalledProcessError as error:
        raise GuardError(f"{failure}: {error.stderr}") from error
    return result.stdout


def changed_files(base: str, head: str = "HEAD") -> list[tuple[str, str]]:
    """(status, path) of each path changed on head since it left base; status D marks a deleted path.

    A moved file counts as its old path (deleted) and its new path (added). Fails when the two commits have
    more than one merge base.
    """
    bases = _git(["merge-base", "--all", base, head], f"cannot find the merge base of {base} and {head}")
    if len(bases.split()) > 1:
        raise GuardError(f"{base} and {head} have more than one merge base: rebase the branch onto {base}")
    listing = _git(
        ["diff", "--name-status", "--no-renames", "--ignore-submodules=none", "-z", f"{base}...{head}"],
        f"cannot list the files changed between {base} and {head}",
    )
    fields = listing.split("\0")[:-1]
    return list(zip(fields[0::2], fields[1::2], strict=True))


def _load_ownership(path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """The member globs and the member logins of docs/OWNERSHIP.yaml; an absent or empty logins map is {}."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise GuardError(f"cannot read docs/OWNERSHIP.yaml: {error}") from error
    try:
        data = yaml.safe_load(text)
    except Exception as error:  # the loader raises KeyError, IndexError and more on bad content
        raise GuardError(f"cannot parse docs/OWNERSHIP.yaml: {error}") from error
    if not isinstance(data, dict):
        raise GuardError(OWNERSHIP_RULE)
    globs = {member: value for member, value in data.items() if member != LOGINS}
    if not _is_ownership(globs):
        raise GuardError(OWNERSHIP_RULE)
    logins = data.get(LOGINS)
    logins = {} if logins is None else logins
    if not _is_logins(logins):
        raise GuardError(LOGINS_RULE)
    return globs, logins


def _violation_line(member: str, path: str, kept: set[str]) -> str:
    name = PurePosixPath(path).name
    if name.casefold() == CONFTEST:
        return f"{member} may not change {path}: keep fixtures inside the test module, never in a {CONFTEST}"
    if name.casefold() in TEST_CONFIG_FILES:
        return f"{member} may not change {path}: pytest can read its settings from a {name} in any folder"
    if path in kept and _is_pending_flag(path):
        return f"{member} may not add or change {path}: pending flags can only be deleted"
    return f"{member} may not change {path} (see docs/OWNERSHIP.yaml)"


def _fail(message: str) -> int:
    """Print the first line of message to stderr; return the failing exit code."""
    print(printable(message.strip().splitlines()[0]), file=sys.stderr)
    return 1


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fail when a branch changes files its member does not own.")
    parser.add_argument("--branch", required=True, help="branch name, e.g. m3-rag")
    parser.add_argument("--base", required=True, help="the base commit, e.g. refs/remotes/origin/main")
    parser.add_argument("--head", default="HEAD", help="commit to check (default: HEAD)")
    parser.add_argument("--author", help="login of the pull request's author")
    parser.add_argument("--owner", help="login of the repository owner")
    return parser.parse_args(argv)


def _check(args: argparse.Namespace) -> list[str]:
    """One line per violation of the branch; GuardError when the check cannot pass at all."""
    member = member_from_branch(args.branch)
    if member is None:
        raise GuardError(BRANCH_RULE)
    for flag, commit in (("--base", args.base), ("--head", args.head)):
        if not commit:
            raise GuardError(f"{flag} is empty: name a commit")
    if member == "M1" and args.author is not None and args.owner is not None and args.author != args.owner:
        raise GuardError(RESERVED_RULE)
    ownership, logins = _load_ownership(OWNERSHIP_FILE)
    login = logins.get(member)
    if args.author is not None and member != "M1" and login is None:
        raise GuardError(f"docs/OWNERSHIP.yaml names no login for {member}: the owner adds it on main first")
    if args.author is not None and login is not None and login.casefold() != args.author.casefold():
        raise GuardError(f"branch {args.branch} belongs to {login}")
    changes = changed_files(args.base, args.head)
    kept = {path for status, path in changes if status != DELETED}
    found = violations(member, [path for _, path in changes], ownership, kept)
    return [_violation_line(member, path, kept) for path in found]


def main(argv: list[str]) -> int:
    escape_unencodable_output()
    args = _parse_args(argv)
    try:
        lines = _check(args)
    except GuardError as error:
        return _fail(str(error))
    try:
        for line in lines:
            print(printable(line))
        sys.stdout.flush()  # a pipe buffers the lines: a closed one fails here, not at exit
    except OSError as error:
        return _fail(f"cannot write the output: {error}")
    return 1 if lines else 0


def exit_with(code: int) -> None:
    """Exit with code. main already reported a closed standard output in one line, so point it at the null
    device: the exit's flush of the lines it refused then prints no traceback."""
    try:
        sys.stdout.flush()
    except OSError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    sys.exit(code)


if __name__ == "__main__":
    exit_with(main(sys.argv[1:]))
