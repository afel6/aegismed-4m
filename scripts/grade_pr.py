"""Grade a member's pull request from a checkout of main, the way the owner's merge checklist does.

    python scripts/grade_pr.py <pull request number>

It needs git, a signed-in gh and the project's virtualenv; every Python command runs with the Python that runs
this file. Each step prints one line, PASS, FAIL or N-A, and the exit code is 0 only when no step fails:

1. main is checked out with a clean working tree and, after `git fetch origin main`, equals origin/main.
2. The pull request is open and its base is main.
3. No other pull request has the same head commit and a base other than main.
4. `git fetch origin pull/<number>/head` fetches the head commit gh names.
5. main's scripts/check_ownership.py passes that commit for the pull request's branch and author and the
   repository owner.
6. The head commit is checked out in a temporary worktree, which is removed at the end whatever happens.
7. On a member branch m2-m7 whose tests/acceptance/pending/M<n> flag is gone at the head commit, every test of
   tests/acceptance/test_m<n>_*.py passes: none fails, errors, is skipped or xfailed, or is missing from the
   run. This needs Postgres, with POSTGRES_URL and POSTGRES_OWNER_URL set. N-A while the flag is present and
   on core-* and m1-* branches.
8. In the worktree, `pytest -q --ignore=tests/security` and `ruff check .` both exit 0.

Steps 1-5 stop at the first failure, and steps 6-8 run only once all of them pass: no code of the pull request
runs before the ownership check passes. Text from the pull request reaches a command only as one argument.
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a file, only scripts/ is on the import path
    sys.path.insert(0, str(ROOT))

from scripts.check_ownership import member_from_branch  # noqa: E402

MAIN = "main"
OPEN = "OPEN"
PR_FIELDS = "number,state,baseRefName,headRefName,headRefOid,author"
PR_LIST_FIELDS = "number,baseRefName,headRefOid"
PR_LIST_KEYS = frozenset(PR_LIST_FIELDS.split(","))
PR_LIST_LIMIT = "200"
GUARD = ROOT / "scripts" / "check_ownership.py"
ACCEPTANCE = Path("tests", "acceptance")
PENDING = ACCEPTANCE / "pending"
POSTGRES_VARIABLES = ("POSTGRES_URL", "POSTGRES_OWNER_URL")
NEEDS_POSTGRES = "start Postgres and set POSTGRES_URL and POSTGRES_OWNER_URL"
COMMIT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
PR_NUMBER = re.compile(r"[1-9][0-9]*")
PASS, FAIL, NOT_APPLICABLE = "PASS", "FAIL", "N-A"
PASSED = "passed"
STEPS = {
    1: "main",
    2: "pull request",
    3: "same head",
    4: "head commit",
    5: "ownership",
    6: "worktree",
    7: "acceptance tests",
    8: "tests and lint",
}


class StepFailed(Exception):
    """The reason a step fails, as one line."""


def _one_line(text: str) -> str:
    """The non-blank lines of text joined into one line."""
    return "; ".join(line.strip() for line in text.splitlines() if line.strip()) or "no output"


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no output"


def _report(status: str, step: int, detail: str) -> str:
    """Print one step's line; return its status."""
    print(f"{status} {step}. {STEPS[step]}: {detail}", flush=True)
    return status


def _call(run, cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    """cmd run in cwd with its output captured as text; StepFailed when the program cannot start."""
    try:
        return run(cmd, cwd=cwd, capture_output=True, encoding="utf-8", errors="replace", check=False)
    except OSError as error:
        raise StepFailed(f"cannot run {cmd[0]}: {error}") from error


def _output(run, cmd: list[str], failure: str) -> str:
    """The standard output of cmd run in the main checkout; StepFailed naming `failure` when it fails."""
    result = _call(run, cmd, ROOT)
    if result.returncode != 0:
        raise StepFailed(f"{failure}: {_one_line(result.stderr or result.stdout)}")
    return result.stdout


def _json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise StepFailed(f"gh gave a reply that is not JSON: {error}") from error


def check_main(run) -> str:
    """Step 1: main is checked out with a clean working tree and equals origin/main once fetched."""
    if _output(run, ["git", "status", "--porcelain"], "cannot read the working tree").strip():
        raise StepFailed("the working tree has changes: commit or stash them")
    branch = _output(run, ["git", "branch", "--show-current"], "cannot read the branch").strip()
    if branch != MAIN:
        raise StepFailed(f"on {branch or 'a detached HEAD'}, not main: check out main")
    _output(run, ["git", "fetch", "origin", MAIN], "cannot fetch origin main")
    refs = ["refs/heads/main", "refs/remotes/origin/main"]
    commits = _output(run, ["git", "rev-parse", *refs], "pull main first").split()
    if len(commits) != len(refs) or commits[0] != commits[1]:
        raise StepFailed("pull main first")
    return f"clean and equal to origin/main ({commits[0][:12]})"


def read_pull_request(run, number: int) -> dict[str, str]:
    """Step 2: the pull request's state, branches, head commit and author login; StepFailed unless it is open
    into main."""
    cmd = ["gh", "pr", "view", str(number), "--json", PR_FIELDS]
    reply = _json(_output(run, cmd, f"cannot read pull request #{number}"))
    reply = reply if isinstance(reply, dict) else {}
    author = reply.get("author")
    fields = {name: reply.get(name) for name in ("state", "baseRefName", "headRefName", "headRefOid")}
    fields["login"] = author.get("login") if isinstance(author, dict) else None
    for name, value in fields.items():
        if not isinstance(value, str) or not value:
            raise StepFailed(f"gh gave no {'author login' if name == 'login' else name} for #{number}")
    if not COMMIT_ID.fullmatch(fields["headRefOid"]):
        raise StepFailed(f"gh gave a head commit that is not a commit id: {fields['headRefOid']!r}")
    if fields["state"] != OPEN:
        raise StepFailed(f"#{number} is {fields['state']}, not {OPEN}")
    if fields["baseRefName"] != MAIN:
        raise StepFailed(f"#{number} has base {fields['baseRefName']}, not main: close it")
    return fields


def duplicate_head_prs(prs: list[dict], number: int, head: str) -> list[int]:
    """The other pull requests of this head commit whose base is not main: a workflow of their base branch can
    put a passing check on the commit."""
    return [
        pr["number"]
        for pr in prs
        if pr["number"] != number and pr["headRefOid"] == head and pr["baseRefName"] != MAIN
    ]


def check_same_head(run, number: int, head: str) -> str:
    """Step 3: no other pull request has this head commit and another base than main."""
    cmd = ["gh", "pr", "list", "--state", "all", "--limit", PR_LIST_LIMIT, "--json", PR_LIST_FIELDS]
    prs = _json(_output(run, cmd, "cannot list the pull requests"))
    if not isinstance(prs, list) or not all(isinstance(pr, dict) and PR_LIST_KEYS <= pr.keys() for pr in prs):
        raise StepFailed("gh gave an unexpected list of pull requests")
    others = duplicate_head_prs(prs, number, head)
    if others:
        bases = {pr["number"]: pr["baseRefName"] for pr in prs}
        named = ", ".join(f"#{other} into {bases[other]}" for other in others)
        raise StepFailed(f"{named} has the same head commit: close it")
    return f"no other pull request of {head[:12]} has another base than main"


def check_fetched_head(run, number: int, head: str) -> str:
    """Step 4: the fetched head of the pull request is the commit gh named."""
    _output(run, ["git", "fetch", "origin", f"pull/{number}/head"], f"cannot fetch pull request #{number}")
    if _output(run, ["git", "rev-parse", "FETCH_HEAD"], "cannot read FETCH_HEAD").strip() != head:
        raise StepFailed("PR moved, re-run")
    return f"fetched {head[:12]}"


def check_ownership(run, pr: dict[str, str]) -> str:
    """Step 5: main's ownership guard passes the head commit for its branch and author and the repository
    owner."""
    reply = _json(_output(run, ["gh", "repo", "view", "--json", "owner"], "cannot read the repository owner"))
    owner = reply.get("owner") if isinstance(reply, dict) else None
    login = owner.get("login") if isinstance(owner, dict) else None
    if not isinstance(login, str) or not login:
        raise StepFailed("gh gave no repository owner")
    cmd = [
        sys.executable,
        str(GUARD),
        f"--branch={pr['headRefName']}",
        "--base=origin/main",
        f"--head={pr['headRefOid']}",
        f"--author={pr['login']}",
        f"--owner={login}",
    ]
    result = _call(run, cmd, ROOT)
    if result.returncode != 0:
        output = _one_line(f"{result.stderr}\n{result.stdout}")
        raise StepFailed(f"check_ownership.py exited {result.returncode}: {output}")
    return f"main's check_ownership.py passes {pr['headRefName']} by {pr['login']}"


def member_of(branch: str) -> str | None:
    """M2-M7 for a member branch m<n>-<topic>; None for an owner branch (core-*, m1-*) or any other name."""
    member = member_from_branch(branch)
    return None if member == "M1" else member


def defined_tests(path: Path) -> set[str]:
    """The tests a module defines: its test* functions and, as Class::name, the test* methods of its Test*
    classes."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
        raise StepFailed(f"cannot read {path.name}: {error}") from error
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    tests = {node.name for node in tree.body if isinstance(node, functions) and node.name.startswith("test")}
    methods = {
        f"{node.name}::{item.name}"
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test")
        for item in node.body
        if isinstance(item, functions) and item.name.startswith("test")
    }
    return tests | methods


def _case_name(case: ElementTree.Element) -> str:
    owner = case.get("classname", "").rpartition(".")[2]
    name = case.get("name", "")
    return f"{owner}::{name}" if owner.startswith("Test") else name


def _case_outcome(case: ElementTree.Element) -> str:
    if case.find("failure") is not None:
        return "failed"
    if case.find("error") is not None:
        return "error"
    skipped = case.find("skipped")
    if skipped is not None:
        return "xfailed" if skipped.get("type") == "pytest.xfail" else "skipped"
    return PASSED


def parse_junit_outcomes(path: Path) -> dict[str, str]:
    """The outcome of each testcase of a pytest JUnit report: passed, failed, error, skipped or xfailed. A
    test of a Test* class is named Class::name; a name reported twice keeps its worst outcome."""
    try:
        cases = list(ElementTree.parse(path).getroot().iter("testcase"))
    except (OSError, ElementTree.ParseError) as error:
        raise StepFailed(f"cannot read the test report: {error}") from error
    outcomes: dict[str, str] = {}
    for case in cases:
        name = _case_name(case)
        if outcomes.get(name, PASSED) == PASSED:
            outcomes[name] = _case_outcome(case)
    return outcomes


def decide(outcomes: dict[str, str], expected: set[str]) -> list[str]:
    """One line per reason the member's acceptance tests fail: a testcase that did not pass or an expected
    test missing from the report (a parametrized test counts once it ran); empty when every test passed."""
    if not outcomes:
        return ["no test ran"]
    ran = {name.partition("[")[0] for name in outcomes}
    not_passed = [f"{name} {outcome}" for name, outcome in outcomes.items() if outcome != PASSED]
    return not_passed + [f"{name} missing" for name in sorted(expected - ran)]


def check_acceptance(run, worktree: Path, branch: str, report: Path) -> tuple[str, str]:
    """Step 7's status and detail: the member's acceptance tests at the head commit."""
    if member_from_branch(branch) is None:
        return FAIL, f"{branch} is not a member or owner branch"
    member = member_of(branch)
    if member is None:
        return NOT_APPLICABLE, "owner branch: no member acceptance tests"
    if (worktree / PENDING / member).exists():
        return NOT_APPLICABLE, "flag present: no task claimed"
    if not all(os.environ.get(name) for name in POSTGRES_VARIABLES):
        return FAIL, NEEDS_POSTGRES
    pattern = f"test_{member.lower()}_*.py"
    files = sorted((worktree / ACCEPTANCE).glob(pattern))
    if not files:
        return FAIL, f"no {(ACCEPTANCE / pattern).as_posix()} at the head commit"
    paths = [file.relative_to(worktree).as_posix() for file in files]
    result = _call(run, [sys.executable, "-m", "pytest", *paths, "-v", f"--junitxml={report}"], worktree)
    expected = set().union(*(defined_tests(file) for file in files))
    problems = decide(parse_junit_outcomes(report), expected)
    problems += [f"pytest exited {result.returncode}"] if result.returncode != 0 else []
    if problems:
        return FAIL, "; ".join(problems)
    return PASS, f"all {len(expected)} tests of {', '.join(paths)} passed"


def check_suite(run, worktree: Path) -> tuple[str, str]:
    """Step 8's status and detail: the full run without tests/security, and the linter."""
    tests = _call(run, [sys.executable, "-m", "pytest", "-q", "--ignore=tests/security"], worktree)
    lint = _call(run, [sys.executable, "-m", "ruff", "check", "."], worktree)
    problems = [
        f"{tool} exited {result.returncode} ({_last_line(result.stdout or result.stderr)})"
        for tool, result in (("pytest", tests), ("ruff", lint))
        if result.returncode != 0
    ]
    return (FAIL, "; ".join(problems)) if problems else (PASS, "pytest and ruff passed")


def _run_step(step: int, check, *args) -> str:
    """Run a check that gives (status, detail) and print its line; a StepFailed is a FAIL."""
    try:
        status, detail = check(*args)
    except StepFailed as error:
        status, detail = FAIL, str(error)
    return _report(status, step, detail)


def _steps_in_worktree(run, pr: dict[str, str], worktree: Path, report: Path) -> list[str]:
    """Steps 6-8; the status of each line printed."""
    added = _call(run, ["git", "worktree", "add", "--detach", str(worktree), pr["headRefOid"]], ROOT)
    if added.returncode != 0:
        return [_report(FAIL, 6, f"cannot add a worktree: {_one_line(added.stderr or added.stdout)}")]
    return [
        _report(PASS, 6, f"{pr['headRefOid'][:12]} checked out in {worktree}"),
        _run_step(7, check_acceptance, run, worktree, pr["headRefName"], report),
        _run_step(8, check_suite, run, worktree),
    ]


def _remove_worktree(run, worktree: Path) -> list[str]:
    """Remove the worktree; a FAIL status when it is still there."""
    removed = _call(run, ["git", "worktree", "remove", "--force", str(worktree)], ROOT)
    if removed.returncode == 0 or not worktree.exists():
        return []
    detail = _one_line(removed.stderr or removed.stdout)
    return [_report(FAIL, 6, f"cannot remove {worktree}: {detail}; run git worktree prune")]


def grade_head(run, pr: dict[str, str]) -> list[str]:
    """Steps 6-8 in a temporary worktree of the head commit, removed whatever happens; the statuses
    printed."""
    with tempfile.TemporaryDirectory(prefix="grade-pr-") as folder:
        worktree = Path(folder) / "head"
        try:
            statuses = _steps_in_worktree(run, pr, worktree, Path(folder) / "acceptance.xml")
        finally:
            removal = _remove_worktree(run, worktree)
        return statuses + removal


def checks_before_code(run, number: int) -> dict[str, str] | None:
    """Steps 1-5, which run no code of the pull request, up to the first FAIL; the pull request's fields, or
    None after a FAIL."""
    step = 1
    try:
        _report(PASS, step, check_main(run))
        step = 2
        pr = read_pull_request(run, number)
        _report(PASS, step, f"#{number} is open, base main")
        step = 3
        _report(PASS, step, check_same_head(run, number, pr["headRefOid"]))
        step = 4
        _report(PASS, step, check_fetched_head(run, number, pr["headRefOid"]))
        step = 5
        _report(PASS, step, check_ownership(run, pr))
    except StepFailed as error:
        _report(FAIL, step, str(error))
        return None
    return pr


def _pr_number(text: str) -> int:
    if not PR_NUMBER.fullmatch(text):
        raise argparse.ArgumentTypeError(f"not a pull request number: {text!r}")
    return int(text)


def main(argv: list[str], run=subprocess.run) -> int:
    """Grade the pull request named in argv; 0 when no step fails, else 1."""
    parser = argparse.ArgumentParser(description="Grade a member's pull request from a checkout of main.")
    parser.add_argument("number", type=_pr_number, help="the pull request's number, e.g. 12")
    number = parser.parse_args(argv).number
    pr = checks_before_code(run, number)
    if pr is None:
        return 1
    return 1 if FAIL in grade_head(run, pr) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
