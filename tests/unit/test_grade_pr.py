"""scripts/grade_pr.py: every step of the owner's merge check, driven through a stand-in for subprocess.run
(no network, no gh and no Git remote)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.grade_pr import (
    StepFailed,
    decide,
    defined_tests,
    duplicate_head_prs,
    main,
    member_of,
    parse_junit_outcomes,
)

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
ACCEPTANCE_FILE = "tests/acceptance/test_m3_rag.py"
ACCEPTANCE_TESTS = "def test_one():\n    pass\n\n\ndef test_two():\n    pass\n"
NEEDS_POSTGRES = "FAIL 7. acceptance tests: start Postgres and set POSTGRES_URL and POSTGRES_OWNER_URL"
FIXED = {
    ("git", "status", "--porcelain"): "status",
    ("git", "branch", "--show-current"): "branch",
    ("git", "fetch", "origin", "main"): "fetch main",
    ("git", "rev-parse", "refs/heads/main", "refs/remotes/origin/main"): "main commits",
    tuple(VIEW): "view",
    tuple(LIST): "list",
    ("git", "fetch", "origin", "pull/12/head"): "fetch head",
    ("git", "rev-parse", "FETCH_HEAD"): "fetched",
    ("gh", "repo", "view", "--json", "owner"): "owner",
    (sys.executable, "-m", "pytest", "-q", "--ignore=tests/security"): "suite",
    (sys.executable, "-m", "ruff", "check", "."): "ruff",
}


def junit(*cases):
    """A JUnit report as pytest writes it, one testcase per (name, child element) pair."""
    body = "".join(
        f'<testcase classname="tests.acceptance.test_m3_rag" name="{name}" time="0.1">{child}</testcase>'
        for name, child in cases
    )
    suite = f'<testsuites><testsuite name="pytest">{body}</testsuite></testsuites>'
    return f'<?xml version="1.0" encoding="utf-8"?>{suite}'


PASSING = junit(("test_one", ""), ("test_two", ""))
SKIPPED = '<skipped type="pytest.skip" message="later">later</skipped>'
XFAILED = '<skipped type="pytest.xfail" message="known"/>'
ERROR = '<error message="setup failed">trace</error>'
FAILURE = '<failure message="assert False">trace</failure>'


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
    if cmd[:4] == ["git", "worktree", "add", "--detach"] and len(cmd) == 6:
        return "worktree add"
    if cmd[:4] == ["git", "worktree", "remove", "--force"] and len(cmd) == 5:
        return "worktree remove"
    if cmd[:2] == [sys.executable, str(GUARD)]:
        return "guard"
    if cmd[:5] == [sys.executable, "-m", "pytest", ACCEPTANCE_FILE, "-v"] and len(cmd) == 6:
        return "acceptance"
    raise AssertionError(f"unexpected command {cmd}")


class Fake:
    """Stands in for subprocess.run: answers each command as a healthy checkout, gh and test run would,
    records every call, and fails the test on an unknown command, a command given as text or shell=True."""

    def __init__(self, pr=None, prs=PR_LIST, flags=("M4",), report=PASSING, acceptance_code=0, answers=None):
        self.calls = []
        self.flags = flags
        self.report = report
        self.acceptance_code = acceptance_code
        self.answers = {
            "status": done(""),
            "branch": done("main\n"),
            "fetch main": done(),
            "main commits": done(f"{MAIN_COMMIT}\n{MAIN_COMMIT}\n"),
            "view": done(json.dumps({**PR, **(pr or {})})),
            "list": done(json.dumps(prs)),
            "fetch head": done(),
            "fetched": done(f"{HEAD}\n"),
            "owner": done(json.dumps({"owner": {"id": "U_0", "login": "afel6"}})),
            "guard": done(),
            "worktree add": self.add_worktree,
            "worktree remove": self.remove_worktree,
            "acceptance": self.run_acceptance,
            "suite": done("12 passed in 1.00s\n"),
            "ruff": done("All checks passed!\n"),
            **(answers or {}),
        }

    def __call__(self, cmd, **kwargs):
        assert isinstance(cmd, list) and all(isinstance(arg, str) for arg in cmd)
        assert not kwargs.get("shell")
        name = name_of(cmd)
        self.calls.append((name, cmd, kwargs))
        return self.answers[name](cmd)

    def add_worktree(self, cmd):
        path = Path(cmd[4])
        assert cmd[5] == HEAD
        (path / "tests" / "acceptance" / "pending").mkdir(parents=True)
        (path / ACCEPTANCE_FILE).write_text(ACCEPTANCE_TESTS, encoding="utf-8")
        for flag in self.flags:
            (path / "tests" / "acceptance" / "pending" / flag).touch()
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def remove_worktree(self, cmd):
        if not Path(cmd[4]).exists():
            return subprocess.CompletedProcess(cmd, 128, "", f"fatal: '{cmd[4]}' is not a working tree\n")
        shutil.rmtree(cmd[4])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def run_acceptance(self, cmd):
        assert cmd[5].startswith("--junitxml=")
        if self.report is not None:
            Path(cmd[5].removeprefix("--junitxml=")).write_text(self.report, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, self.acceptance_code, "", "")

    def names(self):
        return [name for name, _, _ in self.calls]

    def call(self, name):
        [(cmd, kwargs)] = [(cmd, kwargs) for called, cmd, kwargs in self.calls if called == name]
        return cmd, kwargs


@pytest.fixture(autouse=True)
def postgres(monkeypatch):
    monkeypatch.setenv("POSTGRES_URL", "postgresql://aegis_app@127.0.0.1:5432/aegismed")
    monkeypatch.setenv("POSTGRES_OWNER_URL", "postgresql://aegis_owner@127.0.0.1:5432/aegismed")


def grade(fake, capsys):
    """grade_pr's exit code and its printed lines for pull request #12."""
    code = main(["12"], run=fake)
    return code, capsys.readouterr().out.splitlines()


def test_all_steps_pass_exits_zero(capsys):
    fake = Fake()
    code, lines = grade(fake, capsys)
    assert code == 0
    assert [line.split(" ", 2)[:2] for line in lines] == [["PASS", f"{step}."] for step in range(1, 9)]
    guard, guard_kwargs = fake.call("guard")
    assert guard == [
        sys.executable,
        str(GUARD),
        "--branch=m3-rag",
        "--base=origin/main",
        f"--head={HEAD}",
        "--author=carol",
        "--owner=afel6",
    ]
    assert Path(guard_kwargs["cwd"]) == ROOT
    worktree = Path(fake.call("worktree add")[0][4])
    assert all(Path(fake.call(name)[1]["cwd"]) == worktree for name in ("acceptance", "suite", "ruff"))
    assert fake.call("worktree remove")[0][4] == str(worktree)
    assert not worktree.parent.exists(), "the temporary folder of the worktree and report is removed"


@pytest.mark.parametrize(
    ("answers", "detail"),
    [
        ({"status": done(" M src/rag/tenant_rag.py\n")}, "commit or stash"),
        ({"branch": done("m3-rag\n")}, "check out main"),
        ({"main commits": done(f"{MAIN_COMMIT}\n{'d' * 40}\n")}, "pull main first"),
        ({"fetch main": done(code=128, err="fatal: 'origin' is not a git repository\n")}, "cannot fetch"),
    ],
    ids=["changes", "other-branch", "behind-origin", "fetch-fails"],
)
def test_main_checkout_must_be_clean_current_main(capsys, answers, detail):
    fake = Fake(answers=answers)
    code, lines = grade(fake, capsys)
    assert code == 1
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
    assert code == 1
    assert lines[-1].startswith("FAIL 2. pull request: ")
    assert detail in lines[-1]
    assert not {"guard", "worktree add"} & set(fake.names())


@pytest.mark.parametrize(
    "answer",
    [done(code=1, err="GraphQL: Could not resolve to a PullRequest with the number of 12.\n"), done("{no")],
    ids=["gh-fails", "not-json"],
)
def test_unreadable_pull_request_fails_step_2(capsys, answer):
    code, lines = grade(Fake(answers={"view": answer}), capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 2. pull request: ")


def test_missing_gh_fails_in_one_line(capsys):
    code, lines = grade(Fake(answers={"view": raising(FileNotFoundError("gh"))}), capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 2. pull request: cannot run gh")


def test_other_pull_request_of_the_same_head_into_another_base_fails(capsys):
    prs = [*PR_LIST, {"number": 7, "baseRefName": "m3-base", "headRefOid": HEAD}]
    fake = Fake(prs=prs)
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 3. ")
    assert "#7" in lines[-1] and "m3-base" in lines[-1]
    assert "#9" not in lines[-1], "a pull request of the same head into main is not the route"
    assert "guard" not in fake.names()


@pytest.mark.parametrize("prs", [{"number": 7}, [{"number": 7}]], ids=["not-a-list", "missing-fields"])
def test_unexpected_pull_request_list_fails_step_3(capsys, prs):
    code, lines = grade(Fake(prs=prs), capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 3. ")


def test_duplicate_head_prs_names_only_other_pull_requests_into_another_base():
    prs = [*PR_LIST, {"number": 7, "baseRefName": "m3-base", "headRefOid": HEAD}]
    assert duplicate_head_prs(prs, 12, HEAD) == [7]
    assert duplicate_head_prs(prs, 7, HEAD) == []
    assert duplicate_head_prs(prs, 12, "b" * 40) == [5]


def test_head_that_moved_since_gh_read_it_fails(capsys):
    fake = Fake(answers={"fetched": done("e" * 40 + "\n")})
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1] == "FAIL 4. head commit: PR moved, re-run"
    assert "guard" not in fake.names()


def test_failing_guard_fails_step_5_and_runs_no_code_of_the_pull_request(capsys):
    guard = done(
        "M3 may not change tests/acceptance/test_m3_rag.py (see docs/OWNERSHIP.yaml)\n",
        code=1,
        err="branch m3-rag belongs to someuser\n",
    )
    fake = Fake(answers={"guard": guard})
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 5. ownership: ")
    assert "branch m3-rag belongs to someuser" in lines[-1]
    assert "tests/acceptance/test_m3_rag.py" in lines[-1]
    assert not {"worktree add", "acceptance", "suite", "ruff"} & set(fake.names())


def test_branch_name_reaches_the_guard_as_one_argument(capsys):
    fake = Fake(pr={"headRefName": "m3-rag; echo owned"}, answers={"guard": done(code=1, err="bad branch\n")})
    code, _ = grade(fake, capsys)
    assert code == 1
    assert "--branch=m3-rag; echo owned" in fake.call("guard")[0]


def test_unreadable_owner_fails_step_5(capsys):
    fake = Fake(answers={"owner": done('{"owner": {}}')})
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 5. ownership: ")
    assert "guard" not in fake.names()


@pytest.mark.parametrize(
    ("report", "name"),
    [
        (junit(("test_one", ""), ("test_two", SKIPPED)), "test_two skipped"),
        (junit(("test_one", XFAILED), ("test_two", "")), "test_one xfailed"),
        (junit(("test_one", ""), ("test_two", ERROR)), "test_two error"),
        (junit(("test_one", FAILURE), ("test_two", "")), "test_one failed"),
        (junit(("test_one", "")), "test_two"),
        (junit(), "no test ran"),
        (None, "report"),
    ],
    ids=["skipped", "xfailed", "error", "failed", "missing", "empty", "no-report"],
)
def test_acceptance_test_that_did_not_pass_fails_step_7(capsys, report, name):
    """The stand-in test run exits 0 each time: the report alone decides the step."""
    fake = Fake(flags=(), report=report)
    code, lines = grade(fake, capsys)
    assert code == 1
    [step_7] = [line for line in lines if line.startswith(("PASS 7.", "FAIL 7."))]
    assert step_7.startswith("FAIL 7. acceptance tests: ")
    assert name in step_7
    assert lines[-1].startswith("PASS 8."), "the full run still runs"
    assert "worktree remove" in fake.names()


def test_acceptance_run_that_exits_nonzero_fails_step_7(capsys):
    """Every testcase of the report passed, but the run itself failed (say an internal error at its end)."""
    fake = Fake(flags=(), acceptance_code=3)
    code, lines = grade(fake, capsys)
    assert code == 1
    assert any(line.startswith("FAIL 7.") and "exited 3" in line for line in lines)


def test_pending_flag_at_head_makes_step_7_not_applicable(capsys):
    fake = Fake(flags=("M3", "M4"))
    code, lines = grade(fake, capsys)
    assert code == 0
    assert lines[6] == "N-A 7. acceptance tests: flag present: no task claimed"
    assert "acceptance" not in fake.names()


@pytest.mark.parametrize("variable", ["POSTGRES_URL", "POSTGRES_OWNER_URL"])
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_member_branch_without_postgres_fails_step_7(capsys, monkeypatch, variable, value):
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)
    fake = Fake(flags=())
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[6] == NEEDS_POSTGRES
    assert "acceptance" not in fake.names()


@pytest.mark.parametrize("branch", ["core-gateway", "m1-x"])
def test_owner_branch_makes_step_7_not_applicable(capsys, monkeypatch, branch):
    monkeypatch.delenv("POSTGRES_URL")
    fake = Fake(pr={"headRefName": branch}, flags=())
    code, lines = grade(fake, capsys)
    assert code == 0
    assert lines[6].startswith("N-A 7. acceptance tests: ")
    assert "acceptance" not in fake.names()


def test_branch_of_no_member_fails_step_7(capsys):
    code, lines = grade(Fake(pr={"headRefName": "patch-1"}, flags=()), capsys)
    assert code == 1
    assert lines[6].startswith("FAIL 7. acceptance tests: ")


@pytest.mark.parametrize(
    ("answers", "detail"),
    [
        ({"suite": done("1 failed, 11 passed in 1.00s\n", code=1)}, "1 failed, 11 passed"),
        ({"ruff": done("F401 `os` imported but unused\nFound 1 error.\n", code=1)}, "Found 1 error."),
    ],
    ids=["tests-fail", "lint-fails"],
)
def test_failing_full_run_or_lint_fails_step_8(capsys, answers, detail):
    fake = Fake(answers=answers)
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 8. tests and lint: ")
    assert detail in lines[-1]
    assert "worktree remove" in fake.names()


def test_worktree_is_removed_when_a_step_raises():
    fake = Fake(answers={"suite": raising(KeyboardInterrupt())})
    with pytest.raises(KeyboardInterrupt):
        main(["12"], run=fake)
    worktree = fake.call("worktree add")[0][4]
    assert fake.call("worktree remove")[0][4] == worktree
    assert not Path(worktree).parent.exists()


def test_worktree_that_cannot_be_added_fails_step_6(capsys):
    fake = Fake(answers={"worktree add": done(code=128, err="fatal: invalid reference\n")})
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 6. worktree: ")
    assert not {"acceptance", "suite", "ruff"} & set(fake.names())


def test_worktree_that_cannot_be_removed_fails(capsys):
    fake = Fake(answers={"worktree remove": done(code=1, err="fatal: cannot remove\n")})
    code, lines = grade(fake, capsys)
    assert code == 1
    assert lines[-1].startswith("FAIL 6. worktree: ")
    assert "git worktree prune" in lines[-1]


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


@pytest.mark.parametrize(
    ("branch", "member"),
    [("m3-rag", "M3"), ("m7-ui", "M7"), ("m1-x", None), ("core-gateway", None), ("main", None)],
)
def test_member_of(branch, member):
    assert member_of(branch) == member


PYTEST_MODULE = """
import pytest


@pytest.fixture
def broken():
    raise RuntimeError("setup fails")


@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError("teardown fails")


def test_pass():
    pass


def test_fail():
    assert False


def test_skip():
    pytest.skip("later")


@pytest.mark.xfail(reason="known")
def test_xfail():
    assert False


@pytest.mark.xfail(strict=True, reason="known")
def test_xpass_strict():
    pass


def test_error(broken):
    pass


def test_teardown_error(broken_teardown):
    pass


@pytest.mark.parametrize("n", [1, 2])
def test_param(n):
    assert n == 1


class TestGroup:
    def test_method(self):
        pass
"""


def test_parse_junit_outcomes_reads_each_outcome_pytest_writes(pytester, tmp_path):
    pytester.makepyfile(junit_outcomes=PYTEST_MODULE)
    report = tmp_path / "report.xml"
    pytester.runpytest("junit_outcomes.py", f"--junitxml={report}")
    assert parse_junit_outcomes(report) == {
        "test_pass": "passed",
        "test_fail": "failed",
        "test_skip": "skipped",
        "test_xfail": "xfailed",
        "test_xpass_strict": "failed",
        "test_error": "error",
        "test_teardown_error": "error",
        "test_param[1]": "passed",
        "test_param[2]": "failed",
        "TestGroup::test_method": "passed",
    }


def test_defined_tests_match_the_names_of_a_passing_report(pytester, tmp_path):
    module = pytester.makepyfile(
        defined="""
        import pytest


        class _Helper:
            def test_not_collected(self):
                pass


        def helper():
            pass


        @pytest.mark.parametrize("n", [1, 2])
        def test_param(n):
            pass


        class TestGroup:
            def test_method(self):
                pass
        """
    )
    assert defined_tests(module) == {"test_param", "TestGroup::test_method"}
    report = tmp_path / "report.xml"
    pytester.runpytest("defined.py", f"--junitxml={report}")
    assert decide(parse_junit_outcomes(report), defined_tests(module)) == []


def test_decide_names_each_test_that_did_not_pass():
    outcomes = {"test_one": "passed", "test_two": "skipped", "test_p[1]": "passed", "test_p[2]": "xfailed"}
    problems = decide(outcomes, {"test_one", "test_two", "test_p", "test_three"})
    assert sorted(problems) == ["test_p[2] xfailed", "test_three missing", "test_two skipped"]
    assert decide({}, set()) == ["no test ran"]


def test_repeated_testcase_keeps_its_worst_outcome(tmp_path):
    report = tmp_path / "report.xml"
    report.write_text(junit(("test_one", '<error message="teardown"/>'), ("test_one", "")), encoding="utf-8")
    assert parse_junit_outcomes(report) == {"test_one": "error"}


def test_cut_report_raises_step_failed(tmp_path):
    report = tmp_path / "report.xml"
    report.write_text('<testsuites><testcase name="test_one"', encoding="utf-8")
    with pytest.raises(StepFailed, match="cannot read the test report"):
        parse_junit_outcomes(report)
