"""Grade a member's pull request from a checkout of main, the way the owner's merge checklist does.

    python scripts/grade_pr.py <pull request number>

It needs git and a signed-in gh. grade_pr runs no code from the pull request: it never checks the head
commit out, imports from it or runs a command inside it. The member's tests run only in GitHub Actions, where
`ci` runs the full suite against Postgres with a read-only token, and grade_pr reads that result for the
exact head commit. Each step prints one line, PASS, FAIL or N-A; the steps stop at the first FAIL, and the
exit code is 0 only when no step fails:

1. main is checked out with a clean working tree, and after
   `git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main` the full refs refs/heads/main and
   refs/remotes/origin/main name the same commit. Later steps use that commit, never a ref name a tag could
   shadow.
2. The pull request is open and its base is main.
3. No other pull request has the same head commit and a base other than main.
4. `git fetch --no-tags origin +refs/pull/<number>/head` fetches the head commit gh names, and main's
   commit is an ancestor of it: a branch behind main must be rebased first.
5. main's scripts/check_ownership.py passes the head commit against main's commit for the pull request's
   branch and author and the repository owner.
6. The latest `ci` and `ownership` check runs of the head commit come from GitHub Actions and completed
   with success.
7. On a member branch m2-m7 the head commit no longer has the tests/acceptance/pending/M<n> flag, so ci ran
   the member's acceptance tests as plain tests. N-A while the flag is there, and on core-* and m1-*
   branches.

After exit 0 it prints the one command that merges the pull request, pinned to the graded head commit. Text
from the pull request reaches a command only as one argument, and every printed line shows each character
that is not printable as its escape.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a file, only scripts/ is on the import path
    sys.path.insert(0, str(ROOT))

from scripts.check_ownership import (  # noqa: E402
    PENDING_DIR,
    escape_unencodable_output,
    exit_with,
    member_from_branch,
    printable,
)

MAIN = "main"
MAIN_REF = "refs/heads/main"
ORIGIN_MAIN_REF = "refs/remotes/origin/main"
OWNER_MEMBER = "M1"
OPEN = "OPEN"
PR_FIELDS = "number,state,baseRefName,headRefName,headRefOid,author"
PR_LIST_FIELDS = "number,baseRefName,headRefOid"
PR_LIST_KEYS = frozenset(PR_LIST_FIELDS.split(","))
PR_LIST_LIMIT = "200"
GUARD = ROOT / "scripts" / "check_ownership.py"
# The guard writes UTF-8, which grade_pr reads, whatever a pipe's default encoding is.
GUARD_ENCODING = {"PYTHONIOENCODING": "utf-8"}
COMMIT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
PR_NUMBER = re.compile(r"[1-9][0-9]*")
SHORT = 12  # characters of a commit id in a step line
NOT_ANCESTOR = 1  # the exit code of `git merge-base --is-ancestor` when the first commit is not an ancestor
REQUIRED_CHECKS = ("ci", "ownership")
CHECK_APP = "github-actions"
COMPLETED = "completed"
SUCCESS = "success"
CHECK_RUNS_PAGE = 100  # the most check runs one page of the API holds
RECOVER = "push a new commit to your branch (a rebase onto main does it) and re-run"
PASS, FAIL, NOT_APPLICABLE = "PASS", "FAIL", "N-A"
STEPS = {
    1: "main",
    2: "pull request",
    3: "same head",
    4: "head commit",
    5: "ownership",
    6: "ci",
    7: "member flag",
}


class StepFailed(Exception):
    """The reason a step fails, as one line."""


def _one_line(text: str) -> str:
    """The non-blank lines of text joined into one line."""
    return "; ".join(line.strip() for line in text.splitlines() if line.strip()) or "no output"


def _say(line: str) -> None:
    print(printable(line), flush=True)


def _report(status: str, step: int, detail: str) -> None:
    _say(f"{status} {step}. {STEPS[step]}: {detail}")


def _call(run, cmd: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """cmd run in the main checkout with its output read as UTF-8 text; StepFailed when it cannot start."""
    try:
        return run(
            cmd, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", check=False, env=env
        )
    except OSError as error:
        raise StepFailed(f"cannot run {cmd[0]}: {error}") from error


def _output(run, cmd: list[str], failure: str) -> str:
    """The standard output of cmd; StepFailed naming `failure` when it fails."""
    result = _call(run, cmd)
    if result.returncode != 0:
        raise StepFailed(f"{failure}: {_one_line(result.stderr or result.stdout)}")
    return result.stdout


def _json(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise StepFailed(f"gh gave a reply that is not JSON: {error}") from error


def _shown(value: object) -> str:
    """A value of a gh reply as text: a string as it is, anything else as JSON (null for None)."""
    return value if isinstance(value, str) else json.dumps(value)


def _commit(run, ref: str) -> str:
    """The commit a full ref names."""
    cmd = ["git", "rev-parse", "--verify", "--end-of-options", ref]
    commit = _output(run, cmd, f"cannot read {ref}").strip()
    if not COMMIT_ID.fullmatch(commit):
        raise StepFailed(f"git gave no commit id for {ref}")
    return commit


def check_main(run) -> str:
    """Step 1: main is checked out with a clean working tree and equals origin/main once fetched; main's
    commit."""
    if _output(run, ["git", "status", "--porcelain"], "cannot read the working tree").strip():
        raise StepFailed("the working tree has changes: commit or stash them")
    branch = _output(run, ["git", "branch", "--show-current"], "cannot read the branch").strip()
    if branch != MAIN:
        raise StepFailed(f"on {branch or 'a detached HEAD'}, not main: check out main")
    fetch = ["git", "fetch", "--no-tags", "origin", f"+{MAIN_REF}:{ORIGIN_MAIN_REF}"]
    _output(run, fetch, "cannot fetch origin main")
    main_commit = _commit(run, MAIN_REF)
    if _commit(run, ORIGIN_MAIN_REF) != main_commit:
        raise StepFailed("pull main first")
    return main_commit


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
        raise StepFailed(f"{named} has the same head commit: close it; {RECOVER}")
    return f"no other pull request of {head[:SHORT]} has another base than main"


def check_head(run, number: int, head: str, main_commit: str) -> str:
    """Step 4: the fetched head of the pull request is the commit gh named, and main's commit is in it."""
    fetch = ["git", "fetch", "--no-tags", "origin", f"+refs/pull/{number}/head"]
    _output(run, fetch, f"cannot fetch pull request #{number}")
    if _output(run, ["git", "rev-parse", "FETCH_HEAD"], "cannot read FETCH_HEAD").strip() != head:
        raise StepFailed("PR moved, re-run")
    result = _call(run, ["git", "merge-base", "--is-ancestor", main_commit, head])
    if result.returncode == NOT_ANCESTOR:
        raise StepFailed("the branch is behind main: rebase it onto main and push")
    if result.returncode != 0:
        raise StepFailed(f"cannot compare the head with main: {_one_line(result.stderr or result.stdout)}")
    return f"fetched {head[:SHORT]}, which contains main's {main_commit[:SHORT]}"


def run_guard(run, pr: dict[str, str], main_commit: str) -> str:
    """Step 5: main's ownership guard passes the head commit against main's commit for its branch and author
    and the repository owner."""
    reply = _json(_output(run, ["gh", "repo", "view", "--json", "owner"], "cannot read the repository owner"))
    owner = reply.get("owner") if isinstance(reply, dict) else None
    login = owner.get("login") if isinstance(owner, dict) else None
    if not isinstance(login, str) or not login:
        raise StepFailed("gh gave no repository owner")
    cmd = [
        sys.executable,
        str(GUARD),
        f"--branch={pr['headRefName']}",
        f"--base={main_commit}",
        f"--head={pr['headRefOid']}",
        f"--author={pr['login']}",
        f"--owner={login}",
    ]
    result = _call(run, cmd, env={**os.environ, **GUARD_ENCODING})
    if result.returncode != 0:
        output = _one_line(f"{result.stderr}\n{result.stdout}")
        raise StepFailed(f"check_ownership.py exited {result.returncode}: {output}")
    return f"main's check_ownership.py passes {pr['headRefName']} by {pr['login']}"


def _check_runs(run, head: str) -> list[dict]:
    """The latest check runs of the head commit; StepFailed when gh's reply has another shape or more runs
    than one page holds."""
    path = f"repos/{{owner}}/{{repo}}/commits/{head}/check-runs"
    cmd = ["gh", "api", "-X", "GET", path, "-f", "filter=latest", "-f", f"per_page={CHECK_RUNS_PAGE}"]
    reply = _json(_output(run, cmd, "cannot read the check runs"))
    total = reply.get("total_count") if isinstance(reply, dict) else None
    runs = reply.get("check_runs") if isinstance(reply, dict) else None
    listed = isinstance(runs, list) and all(isinstance(item, dict) for item in runs)
    if type(total) is not int or not listed:  # a bool is an int to isinstance
        raise StepFailed("gh gave an unexpected list of check runs")
    if total > CHECK_RUNS_PAGE:
        raise StepFailed(f"too many check runs to read ({total})")
    return runs


def _app_of(check: dict) -> object:
    app = check.get("app")
    return app.get("slug") if isinstance(app, dict) else None


def _check_problem(name: str, runs: list[dict], head: str) -> str | None:
    """Why the check runs of this name do not show a pass from GitHub Actions; None when they do."""
    named = [check for check in runs if check.get("name") == name]
    if not named:
        return f"{name} has not run on {head[:SHORT]}"
    for app in (_app_of(check) for check in named):
        if app != CHECK_APP:
            return f"{name} comes from {_shown(app)}, not {CHECK_APP}"
    if any(check.get("status") != COMPLETED for check in named):
        return f"{name} still running"
    for conclusion in (check.get("conclusion") for check in named):
        if conclusion != SUCCESS:
            return f"{name} {_shown(conclusion)}"
    return None


def check_ci(run, head: str) -> str:
    """Step 6: the latest ci and ownership check runs of the head commit passed in GitHub Actions."""
    runs = _check_runs(run, head)
    for name in REQUIRED_CHECKS:
        problem = _check_problem(name, runs, head)
        if problem:
            raise StepFailed(problem)
    return f"{' and '.join(REQUIRED_CHECKS)} passed on {head[:SHORT]}"


def check_member_flag(run, branch: str, head: str) -> tuple[str, str]:
    """Step 7's status and detail: whether the member's pending flag is gone at the head commit, read from the
    commit without a checkout."""
    member = member_from_branch(branch)
    if member is None:
        raise StepFailed(f"{branch} is not a member or owner branch")
    if member == OWNER_MEMBER:
        return NOT_APPLICABLE, "owner branch: no member acceptance tests"
    # git exits 128 both for a missing path and a missing commit; step 4 fetched the commit, so it is the path
    if _call(run, ["git", "cat-file", "-e", f"{head}:{PENDING_DIR}{member}"]).returncode == 0:
        return NOT_APPLICABLE, "flag present: the member's acceptance tests still xfail (no task claimed)"
    return PASS, f"flag deleted: ci ran {member}'s acceptance tests as plain tests"


def grade(run, number: int) -> str | None:
    """Steps 1-7 up to the first FAIL; the graded head commit, or None after a FAIL."""
    step = 1
    try:
        main_commit = check_main(run)
        _report(PASS, step, f"clean and equal to origin/main ({main_commit[:SHORT]})")
        step = 2
        pr = read_pull_request(run, number)
        head = pr["headRefOid"]
        _report(PASS, step, f"#{number} is open, base main")
        step = 3
        _report(PASS, step, check_same_head(run, number, head))
        step = 4
        _report(PASS, step, check_head(run, number, head, main_commit))
        step = 5
        _report(PASS, step, run_guard(run, pr, main_commit))
        step = 6
        _report(PASS, step, check_ci(run, head))
        step = 7
        status, detail = check_member_flag(run, pr["headRefName"], head)
        _report(status, step, detail)
    except StepFailed as error:
        _report(FAIL, step, str(error))
        return None
    return head


def _pr_number(text: str) -> int:
    if not PR_NUMBER.fullmatch(text):
        raise argparse.ArgumentTypeError(f"not a pull request number: {text!r}")
    return int(text)


def main(argv: list[str], run=subprocess.run) -> int:
    """Grade the pull request named in argv; 0 when no step fails, else 1."""
    escape_unencodable_output()
    parser = argparse.ArgumentParser(description="Grade a member's pull request from a checkout of main.")
    parser.add_argument("number", type=_pr_number, help="the pull request's number, e.g. 12")
    number = parser.parse_args(argv).number
    try:
        head = grade(run, number)
        if head is None:
            return 1
        _say(f"merge with: gh pr merge {number} --squash --match-head-commit {head}")
    except OSError as error:  # standard output is closed: each program call turns its own OSError into a FAIL
        print(printable(f"cannot write the output: {error}"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    exit_with(main(sys.argv[1:]))
