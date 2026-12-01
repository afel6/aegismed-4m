"""scripts/grade_pr.py step 6: the newest run of ci.yml for a pull request from this repository's head branch
at the head commit must have succeeded, driven through the stand-in for subprocess.run."""

import json

import pytest
from grade_pr_fake import (
    NO_PROGRAM,
    PULLS,
    RUNS,
    Fake,
    assert_failed,
    ci_run,
    done,
    events_by_number,
    grade,
    pages,
    pull,
    raising,
    workflow_runs,
)

NEW_BRANCH_ADVICE = "push your work to a new branch and open a new pull request from it"


def test_workflow_runs_are_read_for_the_head_commit_and_the_pull_request_event(capsys):
    fake = Fake()
    grade(fake, capsys)
    assert fake.call("runs")[0] == RUNS


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (workflow_runs(), "ci has not run on aaaaaaaaaaaa for a pull request from m3-rag"),
        (workflow_runs(ci_run(path=".github/workflows/lint.yml", name="lint")), "ci has not run"),
        (workflow_runs(ci_run(path=".github/workflows/evil.yml")), "ci has not run"),
        (workflow_runs(ci_run(head_branch="m3-other")), "ci has not run"),
        (workflow_runs(ci_run(head_repository={"full_name": "mallory/aegismed-4m"})), "ci has not run"),
        (workflow_runs(ci_run(head_repository=None)), "ci has not run"),
        (workflow_runs(ci_run(head_sha="b" * 40)), "ci has not run"),
        (workflow_runs(ci_run(event="push")), "ci has not run"),
        (workflow_runs(ci_run(status="in_progress", conclusion=None)), "ci is in_progress, not completed"),
        (workflow_runs(ci_run(status="queued", conclusion=None)), "ci is queued, not completed"),
        (workflow_runs(ci_run(conclusion="failure")), "ci failure"),
        (workflow_runs(ci_run(conclusion="cancelled")), "ci cancelled"),
        (workflow_runs(ci_run(conclusion="skipped")), "ci skipped"),
        (workflow_runs(ci_run(conclusion="neutral")), "ci neutral"),
        (workflow_runs(ci_run(conclusion="timed_out")), "ci timed_out"),
        (workflow_runs(ci_run(conclusion="action_required")), "ci action_required"),
        (workflow_runs(ci_run(conclusion="stale")), "ci stale"),
        (workflow_runs(ci_run(conclusion=None)), "ci null"),
        (workflow_runs(ci_run(7), ci_run(9, conclusion="failure")), "ci failure"),
        (workflow_runs(ci_run(9, conclusion="failure"), ci_run(7)), "ci failure"),
        (workflow_runs(ci_run("7")), "without an id"),
        (workflow_runs(ci_run(True)), "without an id"),
        (workflow_runs(ci_run(7), ci_run(7, conclusion="failure")), "gh gave two workflow runs with id 7"),
        (workflow_runs(ci_run(), total=101), "too many workflow runs to read (101)"),
        (json.dumps({"total_count": True, "workflow_runs": [ci_run()]}), "unexpected"),
        (json.dumps({"total_count": 1, "workflow_runs": {}}), "unexpected"),
        (json.dumps({"total_count": 1, "workflow_runs": ["ci"]}), "unexpected"),
        (json.dumps([ci_run()]), "unexpected"),
        ("{no", "not JSON"),
    ],
    ids=[
        "skip-ci-no-run",
        "other-workflow",
        "workflow-named-ci-in-another-file",
        "other-head-branch",
        "fork",
        "no-head-repository",
        "other-commit",
        "other-event",
        "in-progress",
        "queued",
        "failure",
        "cancelled",
        "skipped",
        "neutral",
        "timed-out",
        "action-required",
        "stale",
        "null",
        "newest-failed",
        "newest-failed-listed-first",
        "id-text",
        "id-bool",
        "same-id-twice",
        "over-100",
        "count-not-a-number",
        "runs-not-a-list",
        "run-not-an-object",
        "list-not-object",
        "not-json",
    ],
)
def test_newest_ci_run_for_the_head_branch_must_have_succeeded(capsys, reply, detail):
    """Only a run of ci.yml for a pull request from this repository's head branch at the head commit counts:
    a check run, a run of another workflow file, branch, fork, commit or event proves nothing."""
    fake = Fake(answers={"runs": done(reply)})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert lines[-1].startswith("FAIL 6. ci: ")
    assert detail in lines[-1]
    assert "flag" not in fake.names()


@pytest.mark.parametrize(
    "reply",
    [
        workflow_runs(ci_run(7, conclusion="failure"), ci_run(9)),
        workflow_runs(ci_run(9), ci_run(11, path=".github/workflows/lint.yml", conclusion="failure")),
        workflow_runs(ci_run(9), *[ci_run(20 + n, head_branch="m3-other") for n in range(98)], total=100),
        workflow_runs(ci_run(9), ci_run(9, path=".github/workflows/lint.yml", conclusion="failure")),
    ],
    ids=["newest-passed", "other-workflow-failed", "full-page", "same-id-on-another-workflow"],
)
def test_newest_passing_ci_run_passes_step_6(capsys, reply):
    code, lines = grade(Fake(answers={"runs": done(reply)}), capsys)
    assert code == 0
    assert lines[5] == "PASS 6. ci: ci.yml run 9 passed on aaaaaaaaaaaa for m3-rag"


def test_workflow_runs_gh_cannot_read_fail_step_6(capsys):
    fake = Fake(answers={"runs": done(code=1, err="HTTP 404: Not Found\n")})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert "HTTP 404" in lines[-1]


def test_pull_requests_are_read_again_after_the_workflow_runs(capsys):
    """A pull request opened while grade_pr waits is in a list read after the runs it started."""
    fake = Fake()
    assert grade(fake, capsys)[0] == 0
    names = fake.names()
    assert names[names.index("runs") :] == ["runs", "pulls", "events", "flag"]
    assert fake.commands("pulls") == [PULLS, PULLS]


def test_pull_request_into_another_base_opened_during_grading_fails_step_6(capsys):
    """Opened after step 3's read, its passing ci.yml run of the member's base can be the newest run."""
    fake = Fake()
    fake.answer_after_runs_read("pulls", done(pages([pull(), pull(8, base="m3-evil")])))
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert lines[-1] == f"FAIL 6. ci: #8 from m3-rag has base m3-evil, not main: {NEW_BRANCH_ADVICE}"
    assert "flag" not in fake.names()


def test_base_changed_during_grading_fails_step_6(capsys):
    fake = Fake()
    fake.answer_after_runs_read("events", events_by_number({12: ["labeled", "base_ref_changed"]}))
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert lines[-1] == f"FAIL 6. ci: #12 from m3-rag had its base changed: {NEW_BRANCH_ADVICE}"
    assert "flag" not in fake.names()


@pytest.mark.parametrize(
    ("answer", "detail"),
    [
        (raising(NO_PROGRAM), "FAIL 6. ci: cannot run gh: "),
        (done(code=1, err="HTTP 502\n"), "FAIL 6. ci: cannot read the pull requests of m3-rag: HTTP 502"),
    ],
    ids=["no-gh", "gh-fails"],
)
def test_pull_requests_that_cannot_be_read_again_fail_step_6_in_one_line(capsys, answer, detail):
    fake = Fake()
    fake.answer_after_runs_read("pulls", answer)
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 6)
    assert lines[-1].startswith(detail)
    assert len(lines) == 6
