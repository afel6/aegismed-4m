"""The CI workflows: the ownership check reads a pull request's files without running its code."""

import re
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
PR_EVENTS = ["opened", "synchronize", "reopened", "edited"]


def _load(name):
    workflow = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    workflow["on"] = workflow.pop(True)  # YAML 1.1 reads the key `on` as true
    return workflow


def _steps(workflow):
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def test_ownership_runs_on_pull_request_target_with_a_read_only_token():
    workflow = _load("ownership.yml")
    assert workflow["on"] == {"pull_request_target": {"types": PR_EVENTS}}
    assert workflow["permissions"] == {"contents": "read"}
    assert list(workflow["jobs"]) == ["ownership"]
    assert "permissions" not in workflow["jobs"]["ownership"]
    assert "secrets." not in (WORKFLOWS / "ownership.yml").read_text(encoding="utf-8")


def test_ownership_checks_out_the_base_and_interpolates_nothing_into_run():
    """Only the base is checked out: no step moves the worktree to the pull request's commits."""
    for step in _steps(_load("ownership.yml")):
        if step.get("uses", "").startswith("actions/checkout@"):
            assert not {"ref", "repository"} & set(step.get("with", {})), step
        run = step.get("run", "")
        assert "${{" not in run, step
        assert not re.search(r"\b(checkout|switch|reset|worktree)\b|FETCH_HEAD", run), step


def test_ownership_names_the_author_and_owner_to_the_guard():
    [guard] = [step for step in _steps(_load("ownership.yml")) if "check_ownership.py" in step.get("run", "")]
    assert "${{ github.event.pull_request.user.login }}" in guard["env"].values()
    assert "${{ github.repository_owner }}" in guard["env"].values()
    for flag in ("--branch", "--base", "--head", "--author", "--owner"):
        assert flag in guard["run"], flag


def test_ownership_compares_the_base_tip_with_the_head_the_event_names():
    [guard] = [step for step in _steps(_load("ownership.yml")) if "check_ownership.py" in step.get("run", "")]
    assert '--base="$GITHUB_SHA"' in guard["run"]
    assert '--head="$HEAD_SHA"' in guard["run"]
    assert guard["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
    assert guard["env"]["BRANCH"] == "${{ github.event.pull_request.head.ref }}"


def test_ci_aggregate_needs_lint_test_and_secrets():
    jobs = _load("ci.yml")["jobs"]
    assert "ownership" not in jobs
    assert jobs["ci"]["needs"] == ["lint", "test", "secrets"]


def test_ci_runs_security_tests_apart_and_non_blocking():
    steps = [step for step in _load("ci.yml")["jobs"]["test"]["steps"] if "pytest" in step.get("run", "")]
    [main_run] = [step for step in steps if "--ignore=tests/security" in step["run"]]
    [security_run] = [step for step in steps if "pytest tests/security" in step["run"]]
    assert not main_run.get("continue-on-error")
    assert security_run["continue-on-error"] is True
