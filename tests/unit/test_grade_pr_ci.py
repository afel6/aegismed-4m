"""scripts/grade_pr.py step 6: the newest run of ci.yml for a pull request from this repository's head branch
at the head commit must have succeeded, driven through the stand-in for subprocess.run."""

import json

import pytest
from grade_pr_fake import RUNS, Fake, assert_failed, ci_run, done, grade, workflow_runs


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
    ],
    ids=["newest-passed", "other-workflow-failed", "full-page"],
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
