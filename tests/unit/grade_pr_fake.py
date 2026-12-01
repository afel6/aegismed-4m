"""A stand-in for subprocess.run that answers every command scripts/grade_pr.py runs as a healthy checkout
and gh would, with builders for its replies (no network, no gh and no Git remote)."""

import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.grade_pr import main

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / "scripts" / "check_ownership.py"
HEAD = "a" * 40
MAIN_COMMIT = "c" * 40
OWNER, REPOSITORY = "afel6", "afel6/aegismed-4m"
PR = {
    "number": 12,
    "state": "OPEN",
    "baseRefName": "main",
    "headRefName": "m3-rag",
    "headRefOid": HEAD,
    "author": {"id": "U_1", "is_bot": False, "login": "carol", "name": "Carol"},
}
VIEW = ["gh", "pr", "view", "12", "--json", "number,state,baseRefName,headRefName,headRefOid,author"]
REPO_VIEW = ["gh", "repo", "view", "--json", "owner,nameWithOwner"]
FETCH_MAIN = ["git", "fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main"]
FETCH_PR = ["git", "fetch", "--no-tags", "origin", "+refs/pull/12/head"]
ANCESTOR = ["git", "merge-base", "--is-ancestor", MAIN_COMMIT, HEAD]
LIST_READ = ["gh", "api", "-X", "GET", "--paginate", "--slurp"]
PULLS = [
    *LIST_READ,
    "repos/{owner}/{repo}/pulls",
    "-f",
    "head=afel6:m3-rag",
    "-f",
    "state=all",
    "-f",
    "per_page=100",
]
EVENTS_OF_12 = [*LIST_READ, "repos/{owner}/{repo}/issues/12/events", "-f", "per_page=100"]
ACTIVITY = [*LIST_READ, "repos/{owner}/{repo}/activity", "-f", "ref=refs/heads/m3-rag", "-f", "per_page=100"]
RUNS = [
    "gh",
    "api",
    "-X",
    "GET",
    "repos/{owner}/{repo}/actions/runs",
    "-f",
    f"head_sha={HEAD}",
    "-f",
    "event=pull_request",
    "-f",
    "per_page=100",
]
FIXED = {
    ("git", "status", "--porcelain"): "status",
    ("git", "branch", "--show-current"): "branch",
    tuple(FETCH_MAIN): "fetch main",
    ("git", "rev-parse", "--verify", "--end-of-options", "refs/heads/main"): "main",
    ("git", "rev-parse", "--verify", "--end-of-options", "refs/remotes/origin/main"): "origin main",
    tuple(VIEW): "view",
    tuple(REPO_VIEW): "repo",
    tuple(FETCH_PR): "fetch head",
    ("git", "rev-parse", "FETCH_HEAD"): "fetched",
    tuple(ANCESTOR): "ancestor",
    tuple(RUNS): "runs",
}
LISTS = {"repos/{owner}/{repo}/pulls": "pulls", "repos/{owner}/{repo}/activity": "activity"}
EVENTS_PATH = re.compile(r"repos/\{owner\}/\{repo\}/issues/[0-9]+/events")
ALL_CALLS = [
    "status",
    "branch",
    "fetch main",
    "main",
    "origin main",
    "view",
    "repo",
    "pulls",
    "events",
    "activity",
    "fetch head",
    "fetched",
    "ancestor",
    "guard",
    "runs",
    "pulls",
    "events",
    "flag",
]
MERGE = f"merge with: gh api -X PUT repos/{REPOSITORY}/pulls/12/merge -f merge_method=squash -f sha={HEAD}"
NO_PROGRAM = FileNotFoundError(2, "The system cannot find the file specified")


def pages(*pages):
    """A list of the GitHub API as `gh api --paginate --slurp` prints it: one list per page."""
    return json.dumps(list(pages))


def pull(number=12, base="main"):
    """A pull request of the head branch as the pulls API lists it."""
    return {"number": number, "state": "open", "base": {"ref": base}, "head": {"ref": "m3-rag"}}


def events(*names):
    """The issue events of a pull request, as one page."""
    return pages([{"id": index, "event": name} for index, name in enumerate(names)])


def push(login="carol", after=HEAD, kind="push"):
    """One entry of the repository activity of the head branch."""
    return {"activity_type": kind, "after": after, "ref": "refs/heads/m3-rag", "actor": {"login": login}}


def ci_run(run_id=7, **fields):
    """A run of the ci workflow for pull request #12 from m3-rag at the head commit, as the API lists it."""
    return {
        "id": run_id,
        "name": "ci",
        "path": ".github/workflows/ci.yml",
        "event": "pull_request",
        "head_sha": HEAD,
        "head_branch": "m3-rag",
        "head_repository": {"full_name": REPOSITORY},
        "status": "completed",
        "conclusion": "success",
        **fields,
    }


def workflow_runs(*runs, total=None):
    return json.dumps({"total_count": len(runs) if total is None else total, "workflow_runs": list(runs)})


def done(out="", code=0, err=""):
    return lambda cmd: subprocess.CompletedProcess(cmd, code, out, err)


def raising(error):
    def answer(cmd):
        raise error

    return answer


def events_by_number(by_number):
    """Answers each pull request's events read with the events named for its number, none for the rest."""

    def answer(cmd):
        number = int(cmd[len(LIST_READ)].split("/")[4])
        return subprocess.CompletedProcess(cmd, 0, events(*by_number.get(number, ())), "")

    return answer


def name_of(cmd):
    """The name of a command grade_pr runs; an unknown command fails the test."""
    if tuple(cmd) in FIXED:
        return FIXED[tuple(cmd)]
    if cmd[: len(LIST_READ)] == LIST_READ:
        path = cmd[len(LIST_READ)]
        if path in LISTS:
            return LISTS[path]
        if EVENTS_PATH.fullmatch(path):
            return "events"
    if cmd[:3] == ["git", "ls-tree", "-z"] and len(cmd) == 6:
        return "flag"
    if cmd[:2] == [sys.executable, str(GUARD)]:
        return "guard"
    raise AssertionError(f"unexpected command {cmd}")


class Fake:
    """Stands in for subprocess.run: answers each command as a healthy checkout and gh would, records every
    call, and fails the test on an unknown command, a command given as text or shell=True."""

    def __init__(self, pr=None, answers=None):
        branch = {**PR, **(pr or {})}["headRefName"]
        self.calls = []
        self.answers = {
            "status": done(""),
            "branch": done("main\n"),
            "fetch main": done(),
            "main": done(f"{MAIN_COMMIT}\n"),
            "origin main": done(f"{MAIN_COMMIT}\n"),
            "view": done(json.dumps({**PR, **(pr or {})})),
            "repo": done(json.dumps({"owner": {"id": "U_0", "login": OWNER}, "nameWithOwner": REPOSITORY})),
            "pulls": done(pages([pull()])),
            "events": done(events("review_requested", "labeled")),
            "activity": done(pages([push(kind="branch_creation", after="b" * 40), push()])),
            "fetch head": done(),
            "fetched": done(f"{HEAD}\n"),
            "ancestor": done(),
            "guard": done(),
            "runs": done(workflow_runs(ci_run(head_branch=branch))),
            "flag": done(""),
            **(answers or {}),
        }

    def __call__(self, cmd, **kwargs):
        assert isinstance(cmd, list) and all(isinstance(arg, str) for arg in cmd)
        assert not kwargs.get("shell")
        name = name_of(cmd)
        self.calls.append((name, cmd, kwargs))
        return self.answers[name](cmd)

    def names(self):
        return [name for name, _, _ in self.calls]

    def call(self, name):
        [(cmd, kwargs)] = [(cmd, kwargs) for called, cmd, kwargs in self.calls if called == name]
        return cmd, kwargs

    def commands(self, name):
        """The argv of every call of this name, in order."""
        return [cmd for called, cmd, _ in self.calls if called == name]

    def answer_after_runs_read(self, name, answer):
        """Answers `name` as before until the workflow runs were read, and with `answer` from then on: a
        change made on GitHub while grade_pr waits on its reads."""
        before = self.answers[name]
        self.answers[name] = lambda cmd: (answer if "runs" in self.names() else before)(cmd)


def grade(fake, capsys):
    """grade_pr's exit code and its printed lines for pull request #12."""
    code = main(["12"], run=fake)
    return code, capsys.readouterr().out.splitlines()


def assert_failed(code, lines, step):
    """The run failed at this step: its FAIL line is the last line and no merge command is printed."""
    assert code == 1
    assert lines[-1].startswith(f"FAIL {step}. ")
    assert not any(line.startswith("merge with") for line in lines)
