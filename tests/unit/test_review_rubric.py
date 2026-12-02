"""docs/REVIEW_RUBRIC.md's manual merge check: its jq filters compare branch and base names exactly, so a
name that only looks right (another alphabet's letter, a zero-width space) does not pass. Each filter is taken
from the rubric's text and run with jq -r."""

import json
import shutil
import subprocess

import pytest
from grade_pr_fake import HEAD, ROOT, ci_run, pull, workflow_runs

from scripts.check_ownership import CORE_BRANCH, MEMBER_BRANCH

RUBRIC = ROOT / "docs" / "REVIEW_RUBRIC.md"
JQ = shutil.which("jq")
HEAD_BRANCH = "m3-rag"  # the head branch of the stand-in's pull request #12
BRANCH_CHECK = "gh pr view <number> --json headRefOid,headRefName"
RUNS_READ = "gh api -X GET repos/{owner}/{repo}/actions/runs"
PULLS_READ = "gh api -X GET --paginate repos/{owner}/{repo}/pulls"
LOOKALIKE_BRANCH = "m3-r\N{CYRILLIC SMALL LETTER A}g"
ZERO_WIDTH_BRANCH = "m3-rag\N{ZERO WIDTH SPACE}"
LOOKALIKE_MAIN = "m\N{CYRILLIC SMALL LETTER A}in"

pytestmark = pytest.mark.skipif(JQ is None, reason="jq is not installed")


def _jq(command, reply):
    """The lines jq -r prints for `reply` with the --jq filter of the rubric's `command`."""
    text = RUBRIC.read_text(encoding="utf-8")
    start = text.find(command)
    assert start >= 0, command
    flag = text.index("--jq '", start) + len("--jq '")
    query = (
        text[flag : text.index("'", flag)].replace("<head branch>", HEAD_BRANCH).replace("<head sha>", HEAD)
    )
    result = subprocess.run([JQ, "-r", query], input=reply.encode("utf-8"), capture_output=True, check=True)
    return result.stdout.decode("utf-8").splitlines()


@pytest.mark.parametrize(
    "name, passes",
    [
        ("m3-rag", True),
        ("m1-ci", True),
        ("core-ci-2", True),
        (LOOKALIKE_BRANCH, False),
        (ZERO_WIDTH_BRANCH, False),
        ("M3-rag", False),
        ("xm3-rag", False),
        ("m3-Rag", False),
        ("m8-readmission", True),
        ("m9-rag", False),
        ("m0-rag", False),
        ("m10-rag", False),
        ("m3-", False),
        ("m3_rag", False),
        ('m3-a"b', False),
        ("core", False),
        ("feature-x", False),
    ],
)
def test_the_head_branch_check_passes_only_a_name_the_guard_accepts(name, passes):
    reply = json.dumps({"headRefOid": HEAD, "headRefName": name})
    assert _jq(BRANCH_CHECK, reply) == [HEAD, name, "true" if passes else "false"]
    assert bool(MEMBER_BRANCH.fullmatch(name) or CORE_BRANCH.fullmatch(name)) is passes


def test_the_run_read_keeps_only_runs_from_the_exact_head_branch_of_this_repository():
    reply = workflow_runs(
        ci_run(100, conclusion="failure"),
        ci_run(300, head_branch=LOOKALIKE_BRANCH),
        ci_run(301, head_branch=ZERO_WIDTH_BRANCH),
        ci_run(302, head_repository={"full_name": "mallory/aegismed-4m"}),
        ci_run(303, head_repository=None),
        ci_run(304, path=".github/workflows/other.yml"),
    )
    assert _jq(RUNS_READ, reply) == ["6", "1", "0", "100\tcompleted\tfailure"]


def test_the_run_read_keeps_only_pull_request_runs_at_the_head_commit():
    reply = workflow_runs(
        ci_run(100, conclusion="failure"), ci_run(305, head_sha="b" * 40), ci_run(306, event="push")
    )
    assert _jq(RUNS_READ, reply) == ["3", "1", "0", "100\tcompleted\tfailure"]


def test_the_run_read_names_the_run_with_the_largest_id_and_counts_repeated_ids():
    reply = workflow_runs(
        ci_run(100, conclusion="failure"), ci_run(200), ci_run(150, conclusion="failure"), total=101
    )
    assert _jq(RUNS_READ, reply) == ["101", "3", "0", "200\tcompleted\tsuccess"]
    reply = workflow_runs(ci_run(200), ci_run(200, conclusion="failure"))
    assert _jq(RUNS_READ, reply)[1:3] == ["2", "1"]


def test_the_run_read_shows_no_kept_run_when_only_a_lookalike_branch_ran():
    reply = workflow_runs(ci_run(300, head_branch=LOOKALIKE_BRANCH))
    assert _jq(RUNS_READ, reply)[:3] == ["1", "0", "0"]


def test_the_pull_request_list_marks_a_base_that_only_looks_like_main():
    reply = json.dumps([pull(7), pull(8, base=LOOKALIKE_MAIN), pull(9, base="main-2")])
    assert _jq(PULLS_READ, reply) == ["7\tmain\ttrue", f"8\t{LOOKALIKE_MAIN}\tfalse", "9\tmain-2\tfalse"]
