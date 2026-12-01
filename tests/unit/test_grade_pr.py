"""scripts/grade_pr.py: every step of the owner's merge check, driven through a stand-in for subprocess.run
(no network, no gh and no Git remote). grade_pr reads the pull request's ci result and runs none of its
code."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from streams import CR, ESC, RLO, ClosedOutput, cp1252_output, written

from scripts.grade_pr import duplicate_head_prs, main

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / "scripts" / "check_ownership.py"
HEAD = "a" * 40
MAIN_COMMIT = "c" * 40
PR = {
    "number": 12,
    "state": "OPEN",
    "baseRefName": "main",
    "headRefName": "m3-rag",
    "headRefOid": HEAD,
    "author": {"id": "U_1", "is_bot": False, "login": "carol", "name": "Carol"},
}
PR_LIST = [
    {"number": 12, "baseRefName": "main", "headRefOid": HEAD},
    {"number": 9, "baseRefName": "main", "headRefOid": HEAD},
    {"number": 5, "baseRefName": "m3-base", "headRefOid": "b" * 40},
]
VIEW = ["gh", "pr", "view", "12", "--json", "number,state,baseRefName,headRefName,headRefOid,author"]
LIST = ["gh", "pr", "list", "--state", "all", "--limit", "200", "--json", "number,baseRefName,headRefOid"]
FETCH_MAIN = ["git", "fetch", "--no-tags", "origin", "+refs/heads/main:refs/remotes/origin/main"]
FETCH_PR = ["git", "fetch", "--no-tags", "origin", "+refs/pull/12/head"]
ANCESTOR = ["git", "merge-base", "--is-ancestor", MAIN_COMMIT, HEAD]
CHECKS = [
    "gh",
    "api",
    "-X",
    "GET",
    f"repos/{{owner}}/{{repo}}/commits/{HEAD}/check-runs",
    "-f",
    "filter=latest",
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
    tuple(LIST): "list",
    tuple(FETCH_PR): "fetch head",
    ("git", "rev-parse", "FETCH_HEAD"): "fetched",
    tuple(ANCESTOR): "ancestor",
    ("gh", "repo", "view", "--json", "owner"): "owner",
    tuple(CHECKS): "checks",
}
ALL_CALLS = [
    "status",
    "branch",
    "fetch main",
    "main",
    "origin main",
    "view",
    "list",
    "fetch head",
    "fetched",
    "ancestor",
    "owner",
    "guard",
    "checks",
    "flag",
]
MERGE = f"merge with: gh pr merge 12 --squash --match-head-commit {HEAD}"
NO_PROGRAM = FileNotFoundError(2, "The system cannot find the file specified")
NO_FLAG = f"fatal: path 'tests/acceptance/pending/M3' does not exist in '{HEAD}'\n"


def check_run(name, status="completed", conclusion="success", slug="github-actions"):
    """One check run as the GitHub API lists it."""
    return {"id": 1, "name": name, "status": status, "conclusion": conclusion, "app": {"slug": slug}}


def check_runs(*runs, total=None):
    return json.dumps({"total_count": len(runs) if total is None else total, "check_runs": list(runs)})


PASSING_CHECKS = [check_run("lint"), check_run("test"), check_run("ci"), check_run("ownership")]


def done(out="", code=0, err=""):
    return lambda cmd: subprocess.CompletedProcess(cmd, code, out, err)


def raising(error):
    def answer(cmd):
        raise error

    return answer


def name_of(cmd):
    """The name of a command grade_pr runs; an unknown command fails the test."""
    if tuple(cmd) in FIXED:
        return FIXED[tuple(cmd)]
    if cmd[:3] == ["git", "cat-file", "-e"] and len(cmd) == 4:
        return "flag"
    if cmd[:2] == [sys.executable, str(GUARD)]:
        return "guard"
    raise AssertionError(f"unexpected command {cmd}")


class Fake:
    """Stands in for subprocess.run: answers each command as a healthy checkout and gh would, records every
    call, and fails the test on an unknown command, a command given as text or shell=True."""

    def __init__(self, pr=None, prs=PR_LIST, answers=None):
        self.calls = []
        self.answers = {
            "status": done(""),
            "branch": done("main\n"),
            "fetch main": done(),
            "main": done(f"{MAIN_COMMIT}\n"),
            "origin main": done(f"{MAIN_COMMIT}\n"),
            "view": done(json.dumps({**PR, **(pr or {})})),
            "list": done(json.dumps(prs)),
            "fetch head": done(),
            "fetched": done(f"{HEAD}\n"),
            "ancestor": done(),
            "owner": done(json.dumps({"owner": {"id": "U_0", "login": "afel6"}})),
            "guard": done(),
            "checks": done(check_runs(*PASSING_CHECKS)),
            "flag": done(code=128, err=NO_FLAG),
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


def grade(fake, capsys):
    """grade_pr's exit code and its printed lines for pull request #12."""
    code = main(["12"], run=fake)
    return code, capsys.readouterr().out.splitlines()


def assert_failed(code, lines, step):
    """The run failed at this step: its FAIL line is the last line and no merge command is printed."""
    assert code == 1
    assert lines[-1].startswith(f"FAIL {step}. ")
    assert not any("gh pr merge" in line for line in lines)


def test_all_steps_pass_prints_the_merge_command_for_the_graded_commit(capsys):
    fake = Fake()
    code, lines = grade(fake, capsys)
    assert code == 0
    assert [line.split(" ", 2)[:2] for line in lines[:-1]] == [["PASS", f"{step}."] for step in range(1, 8)]
    assert lines[5] == "PASS 6. ci: ci and ownership passed on aaaaaaaaaaaa"
    assert lines[6] == "PASS 7. member flag: flag deleted: ci ran M3's acceptance tests as plain tests"
    assert lines[-1] == MERGE
    assert fake.names() == ALL_CALLS


def test_no_command_runs_code_of_the_pull_request_or_leaves_the_main_checkout(capsys):
    fake = Fake()
    assert grade(fake, capsys)[0] == 0
    for _, cmd, kwargs in fake.calls:
        assert Path(kwargs["cwd"]) == ROOT, cmd
        assert not {"pytest", "ruff", "worktree", "checkout", "switch"} & set(cmd), cmd


def test_main_is_fetched_by_its_full_ref_without_tags_before_it_is_read(capsys):
    fake = Fake()
    grade(fake, capsys)
    names = fake.names()
    assert names.index("fetch main") < names.index("main") < names.index("origin main")
    fetch = fake.call("fetch main")[0]
    assert "--no-tags" in fetch
    assert fetch[-1] == "+refs/heads/main:refs/remotes/origin/main"
    assert fake.call("main")[0][-2:] == ["--end-of-options", "refs/heads/main"]
    assert fake.call("origin main")[0][-2:] == ["--end-of-options", "refs/remotes/origin/main"]


@pytest.mark.parametrize(
    ("answers", "detail"),
    [
        ({"status": done(" M src/rag/tenant_rag.py\n")}, "commit or stash"),
        ({"branch": done("m3-rag\n")}, "check out main"),
        ({"origin main": done("d" * 40 + "\n")}, "pull main first"),
        ({"fetch main": done(code=128, err="fatal: 'origin' is not a git repository\n")}, "cannot fetch"),
        ({"main": done(code=128, err="fatal: Needed a single revision\n")}, "Needed a single revision"),
        ({"main": done("main\n")}, "no commit id"),
        ({"status": raising(NO_PROGRAM)}, "cannot run git"),
    ],
    ids=["changes", "other-branch", "behind-origin", "fetch-fails", "no-main", "not-a-commit", "no-git"],
)
def test_main_checkout_must_be_clean_current_main(capsys, answers, detail):
    fake = Fake(answers=answers)
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 1)
    [line] = lines
    assert line.startswith("FAIL 1. main: ")
    assert detail in line
    assert "view" not in fake.names()


@pytest.mark.parametrize(
    ("pr", "detail"),
    [
        ({"baseRefName": "m3-base"}, "m3-base"),
        ({"state": "MERGED"}, "MERGED"),
        ({"headRefOid": "--upload-pack=x"}, "head commit"),
        ({"author": None}, "author"),
        ({"headRefName": 7}, "headRefName"),
    ],
    ids=["base-not-main", "not-open", "head-not-a-commit", "no-author", "branch-not-text"],
)
def test_pull_request_must_be_open_into_main(capsys, pr, detail):
    fake = Fake(pr=pr)
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 2)
    assert lines[-1].startswith("FAIL 2. pull request: ")
    assert detail in lines[-1]
    assert not {"fetch head", "guard"} & set(fake.names())


@pytest.mark.parametrize(
    "answer",
    [
        done(code=1, err="GraphQL: Could not resolve to a PullRequest with the number of 12.\n"),
        done("{no"),
        raising(NO_PROGRAM),
    ],
    ids=["gh-fails", "not-json", "no-gh"],
)
def test_unreadable_pull_request_fails_step_2_in_one_line(capsys, answer):
    code, lines = grade(Fake(answers={"view": answer}), capsys)
    assert_failed(code, lines, 2)
    assert len(lines) == 2


def test_other_pull_request_of_the_same_head_into_another_base_fails(capsys):
    prs = [*PR_LIST, {"number": 7, "baseRefName": "m3-base", "headRefOid": HEAD}]
    fake = Fake(prs=prs)
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 3)
    assert "#7" in lines[-1] and "m3-base" in lines[-1]
    assert "#9" not in lines[-1], "a pull request of the same head into main is not the route"
    assert "push a new commit to your branch (a rebase onto main does it) and re-run" in lines[-1]
    assert "fetch head" not in fake.names()


@pytest.mark.parametrize("prs", [{"number": 7}, [{"number": 7}]], ids=["not-a-list", "missing-fields"])
def test_unexpected_pull_request_list_fails_step_3(capsys, prs):
    code, lines = grade(Fake(prs=prs), capsys)
    assert_failed(code, lines, 3)


def test_duplicate_head_prs_names_only_other_pull_requests_into_another_base():
    prs = [*PR_LIST, {"number": 7, "baseRefName": "m3-base", "headRefOid": HEAD}]
    assert duplicate_head_prs(prs, 12, HEAD) == [7]
    assert duplicate_head_prs(prs, 7, HEAD) == []
    assert duplicate_head_prs(prs, 12, "b" * 40) == [5]


def test_head_is_fetched_without_tags_and_compared_with_main_by_commit(capsys):
    fake = Fake()
    grade(fake, capsys)
    names = fake.names()
    assert names.index("fetch head") < names.index("fetched") < names.index("ancestor")
    assert fake.call("fetch head")[0] == FETCH_PR
    assert fake.call("ancestor")[0] == ANCESTOR, "main's commit and the head commit, never a ref name"


def test_head_that_moved_since_gh_read_it_fails(capsys):
    fake = Fake(answers={"fetched": done("e" * 40 + "\n")})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 4)
    assert lines[-1] == "FAIL 4. head commit: PR moved, re-run"
    assert not {"ancestor", "guard"} & set(fake.names())


def test_branch_behind_main_fails_step_4(capsys):
    fake = Fake(answers={"ancestor": done(code=1)})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 4)
    assert lines[-1] == "FAIL 4. head commit: the branch is behind main: rebase it onto main and push"
    assert "guard" not in fake.names()


def test_ancestor_check_that_git_cannot_answer_fails_step_4_with_its_message(capsys):
    error = f"fatal: Not a valid commit name {MAIN_COMMIT}\n"
    fake = Fake(answers={"ancestor": done(code=128, err=error)})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 4)
    assert error.strip() in lines[-1]
    assert "behind" not in lines[-1]
    assert "guard" not in fake.names()


def test_guard_compares_the_head_with_mains_commit(capsys):
    fake = Fake()
    grade(fake, capsys)
    guard, guard_kwargs = fake.call("guard")
    assert guard == [
        sys.executable,
        str(GUARD),
        "--branch=m3-rag",
        f"--base={MAIN_COMMIT}",
        f"--head={HEAD}",
        "--author=carol",
        "--owner=afel6",
    ]
    assert re.fullmatch(r"--base=[0-9a-f]{40}", guard[3])
    assert not any("origin/main" in arg for arg in guard)
    assert Path(guard_kwargs["cwd"]) == ROOT


def test_failing_guard_fails_step_5(capsys):
    guard = done(
        "M3 may not change tests/acceptance/test_m3_rag.py (see docs/OWNERSHIP.yaml)\n",
        code=1,
        err="branch m3-rag belongs to someuser\n",
    )
    fake = Fake(answers={"guard": guard})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 5)
    assert lines[-1].startswith("FAIL 5. ownership: ")
    assert "branch m3-rag belongs to someuser" in lines[-1]
    assert "tests/acceptance/test_m3_rag.py" in lines[-1]
    assert "checks" not in fake.names()


def test_branch_name_reaches_the_guard_as_one_argument(capsys):
    fake = Fake(pr={"headRefName": "m3-rag; echo owned"}, answers={"guard": done(code=1, err="bad branch\n")})
    code, _ = grade(fake, capsys)
    assert code == 1
    assert "--branch=m3-rag; echo owned" in fake.call("guard")[0]


def test_unreadable_owner_fails_step_5(capsys):
    fake = Fake(answers={"owner": done('{"owner": {}}')})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 5)
    assert "guard" not in fake.names()


def test_check_runs_are_read_for_the_head_commit_latest_only(capsys):
    fake = Fake()
    grade(fake, capsys)
    assert fake.call("checks")[0] == CHECKS


OWNERSHIP = check_run("ownership")


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (check_runs(OWNERSHIP), "ci has not run on aaaaaaaaaaaa"),
        (check_runs(check_run("ci")), "ownership has not run on aaaaaaaaaaaa"),
        (check_runs(check_run("ci", status="in_progress", conclusion=None), OWNERSHIP), "ci still running"),
        (check_runs(check_run("ci", status="queued", conclusion=None), OWNERSHIP), "ci still running"),
        (check_runs(check_run("ci", conclusion="neutral"), OWNERSHIP), "ci neutral"),
        (check_runs(check_run("ci", conclusion="skipped"), OWNERSHIP), "ci skipped"),
        (check_runs(check_run("ci", conclusion="cancelled"), OWNERSHIP), "ci cancelled"),
        (check_runs(check_run("ci", conclusion="failure"), OWNERSHIP), "ci failure"),
        (check_runs(check_run("ci", conclusion=None), OWNERSHIP), "ci null"),
        (check_runs(check_run("ci"), check_run("ci", conclusion="failure"), OWNERSHIP), "ci failure"),
        (check_runs(check_run("ci"), check_run("ownership", slug="other-app")), "other-app"),
        (check_runs(check_run("ci"), check_run("ci", slug="other-app"), OWNERSHIP), "other-app"),
        (check_runs({**check_run("ci"), "app": None}, OWNERSHIP), "not github-actions"),
        (check_runs(*PASSING_CHECKS, total=101), "too many check runs to read"),
        (json.dumps({"total_count": True, "check_runs": PASSING_CHECKS}), "unexpected"),
        (json.dumps({"total_count": 4, "check_runs": {}}), "unexpected"),
        (json.dumps({"total_count": 1, "check_runs": ["ci"]}), "unexpected"),
        (json.dumps(PASSING_CHECKS), "unexpected"),
        ("{no", "not JSON"),
    ],
    ids=[
        "no-ci",
        "no-ownership",
        "in-progress",
        "queued",
        "neutral",
        "skipped",
        "cancelled",
        "failure",
        "null",
        "success-beside-failure",
        "ownership-of-another-app",
        "ci-of-another-app-beside-github-actions",
        "no-app",
        "over-100",
        "count-not-a-number",
        "runs-not-a-list",
        "run-not-an-object",
        "list-not-object",
        "not-json",
    ],
)
def test_ci_and_ownership_must_both_have_succeeded_on_the_head_commit(capsys, reply, detail):
    fake = Fake(answers={"checks": done(reply)})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert lines[-1].startswith("FAIL 6. ci: ")
    assert detail in lines[-1]
    assert "flag" not in fake.names()


def test_a_full_page_of_check_runs_is_read(capsys):
    code, lines = grade(Fake(answers={"checks": done(check_runs(*PASSING_CHECKS, total=100))}), capsys)
    assert code == 0
    assert lines[5].startswith("PASS 6. ")


def test_check_runs_gh_cannot_read_fail_step_6(capsys):
    fake = Fake(answers={"checks": done(code=1, err="HTTP 404: Not Found\n")})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert "HTTP 404" in lines[-1]


@pytest.mark.parametrize(("branch", "member"), [("m3-rag", "M3"), ("m7-ui", "M7")])
def test_flag_is_read_from_the_head_commit_without_a_checkout(capsys, branch, member):
    fake = Fake(pr={"headRefName": branch})
    grade(fake, capsys)
    assert fake.call("flag")[0] == ["git", "cat-file", "-e", f"{HEAD}:tests/acceptance/pending/{member}"]


def test_flag_present_makes_step_7_not_applicable(capsys):
    fake = Fake(answers={"flag": done()})
    code, lines = grade(fake, capsys)
    assert code == 0
    assert lines[6] == (
        "N-A 7. member flag: flag present: the member's acceptance tests still xfail (no task claimed)"
    )
    assert lines[-1] == MERGE


@pytest.mark.parametrize("branch", ["core-gateway", "m1-x"])
def test_owner_branch_makes_step_7_not_applicable(capsys, branch):
    fake = Fake(pr={"headRefName": branch})
    code, lines = grade(fake, capsys)
    assert code == 0
    assert lines[6].startswith("N-A 7. member flag: ")
    assert lines[-1] == MERGE
    assert "flag" not in fake.names()


def test_branch_of_no_member_fails_step_7(capsys):
    """Step 5's guard refuses such a branch first; step 7 still fails closed on its own."""
    fake = Fake(pr={"headRefName": "patch-1"})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 7)
    assert "flag" not in fake.names()


@pytest.mark.parametrize(
    ("answers", "pr", "shown"),
    [
        ({}, {"baseRefName": f"m3{ESC}[2K{CR}{RLO}base"}, "m3\\x1b[2K\\r\\u202ebase"),
        (
            {"guard": done(f"M3 may not change src/core/a{ESC}[2K{RLO}.py\n", code=1)},
            {},
            "a\\x1b[2K\\u202e.py",
        ),
    ],
    ids=["pull-request-text", "guard-output"],
)
def test_control_characters_print_as_escapes(capsys, answers, pr, shown):
    code = main(["12"], run=Fake(pr=pr, answers=answers))
    out = capsys.readouterr().out
    assert code == 1
    assert shown in out
    assert all(ch.isprintable() for ch in out.replace("\n", "")), "no control character reaches the terminal"


BASLIK = "m3-ba\N{LATIN SMALL LETTER S WITH CEDILLA}l\N{LATIN SMALL LETTER DOTLESS I}k"


def test_a_character_the_output_cannot_encode_prints_as_its_escape(monkeypatch):
    """On Windows a pipe encodes cp1252, and a branch name can hold any character."""
    output = cp1252_output()
    monkeypatch.setattr(sys, "stdout", output)
    assert main(["12"], run=Fake(pr={"baseRefName": BASLIK})) == 1
    lines = written(output).splitlines()
    assert lines[-1] == "FAIL 2. pull request: #12 has base m3-ba\\u015fl\\u0131k, not main: close it"
    assert len(lines) == 2


def test_guard_writes_utf_8_which_grade_pr_reads(capsys, monkeypatch):
    """The guard's lines reach grade_pr through a pipe: both sides use UTF-8, whatever the pipe's default."""
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    fake = Fake()
    grade(fake, capsys)
    kwargs = fake.call("guard")[1]
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert kwargs["env"]["PATH"] == os.environ["PATH"], "the guard still finds git"


@pytest.mark.parametrize(
    "error",
    [BrokenPipeError(32, "Broken pipe"), OSError(22, "Invalid argument")],
    ids=["broken-pipe", "invalid"],
)
@pytest.mark.parametrize("pr", [{}, {"state": "MERGED"}], ids=["passing", "failing"])
def test_output_that_cannot_be_written_fails_in_one_stderr_line(capsys, monkeypatch, error, pr):
    monkeypatch.setattr(sys, "stdout", ClosedOutput(error))
    assert main(["12"], run=Fake(pr=pr)) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("cannot write the output: ")


@pytest.mark.parametrize("argument", ["0", "-1", "12a", "١٢", ""])
def test_pull_request_number_must_be_a_positive_number(argument):
    with pytest.raises(SystemExit) as exit_info:
        main([argument], run=Fake())
    assert exit_info.value.code == 2


def test_script_runs_as_a_file_from_the_repository():
    """`python scripts/grade_pr.py` finds the guard module although only scripts/ is on its import path."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "grade_pr.py"), "twelve"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 2
    assert "usage" in result.stderr
