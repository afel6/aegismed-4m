"""Grade a member's pull request from a checkout of main, the way the owner's merge checklist does.

    python scripts/grade_pr.py <pull request number>

It needs git and a signed-in gh. grade_pr runs no code from the pull request: it never checks the head
commit out, imports from it or runs a command inside it. The member's tests run only in GitHub Actions, where
ci.yml runs the full suite against Postgres with a read-only token, and grade_pr reads that result for the
exact head commit. Each step prints one line, PASS, FAIL or N-A; the steps stop at the first FAIL, and the
exit code is 0 only when no step fails:

1. main is checked out with a clean working tree, and after
   `git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main` the full refs refs/heads/main and
   refs/remotes/origin/main name the same commit. Later steps use that commit, never a ref name a tag could
   shadow.
2. The pull request is open and its base is main.
3. Every pull request from the head branch of this repository, open or closed, has base main and never had
   its base changed, and only the pull request's author and the repository owner pushed to the branch, one
   of them the head commit. A pull request into another base runs that base's copy of the workflows for the
   same branch and commit, and another collaborator's push changes the member's pull request unseen.
4. `git fetch --no-tags origin +refs/pull/<number>/head` fetches the head commit gh names, and main's
   commit is an ancestor of it: a branch behind main must be rebased first.
5. main's scripts/check_ownership.py passes the head commit against main's commit for the pull request's
   branch and author and the repository owner.
6. The newest run of .github/workflows/ci.yml for a pull request from the head branch of this repository
   at the head commit completed with success. grade_pr reads workflow runs, never check runs: a workflow
   on any branch can create a check run named ci on any commit. It then reads the head branch's pull
   requests and their events again, so one opened or moved to another base during grading is seen.
7. On a member branch m2-m8 the head commit has no entry at tests/acceptance/pending/M<n>, so ci ran the
   member's acceptance tests as plain tests. N-A while any entry is there (a file, folder, link or
   submodule all leave the path in a checkout), and on core-* and m1-* branches.

After exit 0 it prints the one command that merges the pull request, pinned to the graded head commit. Text
from the pull request reaches a command only as one argument, and every printed line shows each character
that is not printable as its escape, and one its output's encoding lacks as its backslash escape.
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
REPOSITORY_FIELDS = "owner,nameWithOwner"
GUARD = ROOT / "scripts" / "check_ownership.py"
# The guard writes UTF-8, which grade_pr reads, whatever a pipe's default encoding is.
GUARD_ENCODING = {"PYTHONIOENCODING": "utf-8"}
COMMIT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
PR_NUMBER = re.compile(r"[1-9][0-9]*")
SHORT = 12  # characters of a commit id in a step line
NOT_ANCESTOR = 1  # the exit code of `git merge-base --is-ancestor` when the first commit is not an ancestor
PAGE = 100  # the most items one page of the GitHub API holds
# Reads every page of a GitHub API list and prints them as one JSON list of pages.
LIST_READ = ("gh", "api", "-X", "GET", "--paginate", "--slurp")
CI_WORKFLOW = ".github/workflows/ci.yml"
PULL_REQUEST_EVENT = "pull_request"
BASE_CHANGES = frozenset({"base_ref_changed", "automatic_base_change_succeeded"})
COMPLETED = "completed"
SUCCESS = "success"
NEW_BRANCH_ADVICE = "push your work to a new branch and open a new pull request from it"
PASS, FAIL, NOT_APPLICABLE = "PASS", "FAIL", "N-A"
STEPS = {
    1: "main",
    2: "pull request",
    3: "head branch",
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


def read_repository(run) -> tuple[str, str]:
    """The repository owner's login and the repository's owner/name."""
    cmd = ["gh", "repo", "view", "--json", REPOSITORY_FIELDS]
    reply = _json(_output(run, cmd, "cannot read the repository"))
    reply = reply if isinstance(reply, dict) else {}
    owner = reply.get("owner")
    login = owner.get("login") if isinstance(owner, dict) else None
    name = reply.get("nameWithOwner")
    for value, what in ((login, "repository owner"), (name, "repository name")):
        if not isinstance(value, str) or not value:
            raise StepFailed(f"gh gave no {what}")
    return login, name


def _fields(fields: list[str]) -> list[str]:
    """The `-f <field>` arguments that make gh api send each field as a query parameter of a GET."""
    return [arg for field in fields for arg in ("-f", field)]


def _read_list(run, path: str, fields: list[str], what: str) -> list[dict]:
    """Every item of a GitHub API list, all pages read; StepFailed naming `what` on any other reply."""
    cmd = [*LIST_READ, path, *_fields([*fields, f"per_page={PAGE}"])]
    pages = _json(_output(run, cmd, f"cannot read {what}"))
    if not isinstance(pages, list) or not all(isinstance(page, list) for page in pages):
        raise StepFailed(f"gh gave an unexpected list of {what}")
    items = [item for page in pages for item in page]
    if not all(isinstance(item, dict) for item in items):
        raise StepFailed(f"gh gave an unexpected list of {what}")
    return items


def _check_branch_pull_requests(run, number: int, branch: str, owner: str) -> None:
    """Every pull request from this repository's branch, this one among them, has base main and never had its
    base changed: one into another base runs that base's copy of ci.yml for the same branch and commit."""
    what = f"the pull requests of {branch}"
    prs = _read_list(run, "repos/{owner}/{repo}/pulls", [f"head={owner}:{branch}", "state=all"], what)
    numbers = [pr.get("number") for pr in prs]
    if not all(type(other) is int for other in numbers):  # a bool is an int to isinstance
        raise StepFailed(f"gh gave a pull request of {branch} without a number")
    if number not in numbers:
        raise StepFailed(f"gh lists no #{number} among {what}")
    for pr, other in zip(prs, numbers, strict=True):
        base = pr.get("base")
        ref = base.get("ref") if isinstance(base, dict) else None
        if ref != MAIN:
            raise StepFailed(f"#{other} from {branch} has base {_shown(ref)}, not main: {NEW_BRANCH_ADVICE}")
        path = f"repos/{{owner}}/{{repo}}/issues/{other}/events"
        events = _read_list(run, path, [], f"the events of #{other}")
        if any(event.get("event") in BASE_CHANGES for event in events):
            raise StepFailed(f"#{other} from {branch} had its base changed: {NEW_BRANCH_ADVICE}")


def _check_pushers(run, pr: dict[str, str], owner: str) -> None:
    """Only the pull request's author and the repository owner pushed to the head branch, one of them the head
    commit: a commit's author name proves nothing about who pushed it."""
    branch, author = pr["headRefName"], pr["login"]
    pushes = _read_list(
        run, "repos/{owner}/{repo}/activity", [f"ref=refs/heads/{branch}"], f"the pushes to {branch}"
    )
    allowed = {author.casefold(), owner.casefold()}
    for push in pushes:
        actor = push.get("actor")
        login = actor.get("login") if isinstance(actor, dict) else None
        if not isinstance(login, str) or login.casefold() not in allowed:
            raise StepFailed(
                f"{_shown(login)} pushed to {branch}, which only {author} (the author) "
                f"and {owner} (the owner) may push to: {NEW_BRANCH_ADVICE}"
            )
    if not any(push.get("after") == pr["headRefOid"] for push in pushes):
        raise StepFailed(f"GitHub lists no push of {pr['headRefOid'][:SHORT]} to {branch}: push a new commit")


def check_head_branch(run, number: int, pr: dict[str, str], owner: str) -> str:
    """Step 3: every pull request from the head branch went into main and kept that base, and only the author
    and the owner pushed to the branch."""
    _check_branch_pull_requests(run, number, pr["headRefName"], owner)
    _check_pushers(run, pr, owner)
    return (
        f"every pull request from {pr['headRefName']} has base main and kept it, "
        f"and only {pr['login']} or the owner pushed to it"
    )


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


def run_guard(run, pr: dict[str, str], main_commit: str, owner: str) -> str:
    """Step 5: main's ownership guard passes the head commit against main's commit for its branch and author
    and the repository owner."""
    cmd = [
        sys.executable,
        str(GUARD),
        f"--branch={pr['headRefName']}",
        f"--base={main_commit}",
        f"--head={pr['headRefOid']}",
        f"--author={pr['login']}",
        f"--owner={owner}",
    ]
    result = _call(run, cmd, env={**os.environ, **GUARD_ENCODING})
    if result.returncode != 0:
        output = _one_line(f"{result.stderr}\n{result.stdout}")
        raise StepFailed(f"check_ownership.py exited {result.returncode}: {output}")
    return f"main's check_ownership.py passes {pr['headRefName']} by {pr['login']}"


def _workflow_runs(run, head: str) -> list[dict]:
    """The pull request workflow runs of the head commit; StepFailed when gh's reply has another shape or more
    runs than one page holds."""
    fields = [f"head_sha={head}", f"event={PULL_REQUEST_EVENT}", f"per_page={PAGE}"]
    cmd = ["gh", "api", "-X", "GET", "repos/{owner}/{repo}/actions/runs", *_fields(fields)]
    reply = _json(_output(run, cmd, "cannot read the workflow runs"))
    total = reply.get("total_count") if isinstance(reply, dict) else None
    runs = reply.get("workflow_runs") if isinstance(reply, dict) else None
    listed = isinstance(runs, list) and all(isinstance(item, dict) for item in runs)
    if type(total) is not int or not listed:  # a bool is an int to isinstance
        raise StepFailed("gh gave an unexpected list of workflow runs")
    if total > PAGE:
        raise StepFailed(f"too many workflow runs to read ({total})")
    return runs


def _is_ci_run(item: dict, pr: dict[str, str], repository: str) -> bool:
    """True for a run of ci.yml for a pull request from the head branch of this repository at the head
    commit."""
    head_repository = item.get("head_repository")
    return (
        item.get("path") == CI_WORKFLOW
        and item.get("event") == PULL_REQUEST_EVENT
        and item.get("head_sha") == pr["headRefOid"]
        and item.get("head_branch") == pr["headRefName"]
        and isinstance(head_repository, dict)
        and head_repository.get("full_name") == repository
    )


def check_ci(run, number: int, pr: dict[str, str], repository: str, owner: str) -> str:
    """Step 6: the newest ci.yml run for a pull request from the head branch at the head commit succeeded, and
    every pull request from the head branch, read again after the runs, still has base main and kept it.

    A pull request into another base opened after step 3's read can start the newest run. Pull requests
    cannot be deleted and a base change is recorded as an event, so the list read after the runs holds every
    pull request whose run the runs read saw.
    """
    head, branch = pr["headRefOid"], pr["headRefName"]
    runs = [item for item in _workflow_runs(run, head) if _is_ci_run(item, pr, repository)]
    if not runs:
        raise StepFailed(f"ci has not run on {head[:SHORT]} for a pull request from {branch}")
    ids = [item.get("id") for item in runs]
    if not all(type(run_id) is int for run_id in ids):
        raise StepFailed("gh gave a workflow run without an id")
    if repeated := [run_id for run_id in ids if ids.count(run_id) > 1]:
        raise StepFailed(f"gh gave two workflow runs with id {repeated[0]}")
    newest = max(runs, key=lambda item: item["id"])
    if newest.get("status") != COMPLETED:
        raise StepFailed(f"ci is {_shown(newest.get('status'))}, not completed: re-run once it completes")
    if newest.get("conclusion") != SUCCESS:
        raise StepFailed(f"ci {_shown(newest.get('conclusion'))}")
    _check_branch_pull_requests(run, number, branch, owner)
    return f"ci.yml run {newest['id']} passed on {head[:SHORT]} for {branch}"


def check_member_flag(run, branch: str, head: str) -> tuple[str, str]:
    """Step 7's status and detail: whether the head commit has no entry at the member's pending flag, read
    from the commit without a checkout. Any entry (a file, folder, link or submodule) leaves the path in a
    checkout, where conftest still sees the flag."""
    member = member_from_branch(branch)
    if member is None:
        raise StepFailed(f"{branch} is not a member or owner branch")
    if member == OWNER_MEMBER:
        return NOT_APPLICABLE, "owner branch: no member acceptance tests"
    if _output(run, ["git", "ls-tree", "-z", head, "--", f"{PENDING_DIR}{member}"], "cannot read the flag"):
        return NOT_APPLICABLE, "flag present: the member's acceptance tests still xfail (no task claimed)"
    return PASS, f"flag deleted: ci ran {member}'s acceptance tests as plain tests"


def grade(run, number: int) -> str | None:
    """Steps 1-7 up to the first FAIL; the command that merges the graded head commit, or None after a FAIL.
    Step 6 reads the head branch's pull requests again after the workflow runs, and a FAIL of that read is
    step 6's."""
    step = 1
    try:
        main_commit = check_main(run)
        _report(PASS, step, f"clean and equal to origin/main ({main_commit[:SHORT]})")
        step = 2
        pr = read_pull_request(run, number)
        head = pr["headRefOid"]
        _report(PASS, step, f"#{number} is open, base main")
        step = 3
        owner, repository = read_repository(run)
        _report(PASS, step, check_head_branch(run, number, pr, owner))
        step = 4
        _report(PASS, step, check_head(run, number, head, main_commit))
        step = 5
        _report(PASS, step, run_guard(run, pr, main_commit, owner))
        step = 6
        _report(PASS, step, check_ci(run, number, pr, repository, owner))
        step = 7
        status, detail = check_member_flag(run, pr["headRefName"], head)
        _report(status, step, detail)
    except StepFailed as error:
        _report(FAIL, step, str(error))
        return None
    return f"gh api -X PUT repos/{repository}/pulls/{number}/merge -f merge_method=squash -f sha={head}"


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
        command = grade(run, number)
        if command is None:
            return 1
        _say(f"merge with: {command}")
    except OSError as error:  # standard output is closed: each program call turns its own OSError into a FAIL
        print(printable(f"cannot write the output: {error}"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    exit_with(main(sys.argv[1:]))
