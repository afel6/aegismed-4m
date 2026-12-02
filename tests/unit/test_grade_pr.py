"""scripts/grade_pr.py: every step of the owner's merge check, driven through a stand-in for subprocess.run
(no network, no gh and no Git remote). grade_pr reads the result of the ci workflow for the pull request's
own branch and runs none of its code."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from grade_pr_fake import (
    ACTIVITY,
    ALL_CALLS,
    ANCESTOR,
    EVENTS_OF_12,
    FETCH_PR,
    GUARD,
    HEAD,
    LIST_READ,
    MAIN_COMMIT,
    MERGE,
    NO_PROGRAM,
    PULLS,
    ROOT,
    Fake,
    assert_failed,
    ci_run,
    done,
    events_by_number,
    grade,
    pages,
    pull,
    push,
    raising,
    workflow_runs,
)
from streams import CR, ESC, RLO, ClosedOutput, cp1252_output, written

from scripts.grade_pr import main


def test_all_steps_pass_prints_the_merge_command_for_the_graded_commit(capsys):
    fake = Fake()
    code, lines = grade(fake, capsys)
    assert code == 0
    assert [line.split(" ", 2)[:2] for line in lines[:-1]] == [["PASS", f"{step}."] for step in range(1, 8)]
    assert lines[2] == (
        "PASS 3. head branch: every pull request from m3-rag has base main and kept it, "
        "and only carol or the owner pushed to it"
    )
    assert lines[5] == "PASS 6. ci: ci.yml run 7 passed on aaaaaaaaaaaa for m3-rag"
    assert lines[6] == "PASS 7. member flag: flag deleted: ci ran M3's acceptance tests as plain tests"
    assert lines[-1] == MERGE
    assert fake.names() == ALL_CALLS


def test_no_command_runs_code_of_the_pull_request_or_leaves_the_main_checkout(capsys):
    fake = Fake()
    assert grade(fake, capsys)[0] == 0
    for _, cmd, kwargs in fake.calls:
        assert Path(kwargs["cwd"]) == ROOT, cmd
        assert not {"pytest", "ruff", "worktree", "checkout", "switch"} & set(cmd), cmd
        assert not any("check-runs" in arg for arg in cmd), "a check run of any workflow can be named ci"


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
    assert not {"repo", "fetch head", "guard"} & set(fake.names())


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


def test_head_branch_is_read_whole_for_this_repositorys_branch(capsys):
    """Every page of the branch's pull requests, open and closed, their events, and the pushes to it; step 6
    reads the pull requests and their events again."""
    fake = Fake()
    grade(fake, capsys)
    assert fake.commands("pulls") == [PULLS, PULLS]
    assert fake.commands("events") == [EVENTS_OF_12, EVENTS_OF_12]
    assert fake.call("activity")[0] == ACTIVITY
    names = fake.names()
    assert names.index("repo") < names.index("pulls") < names.index("activity") < names.index("fetch head")


def test_events_of_every_pull_request_of_the_branch_are_read(capsys):
    fake = Fake(answers={"pulls": done(pages([pull(5)], [pull(), pull(9)]))})
    assert grade(fake, capsys)[0] == 0
    paths = [cmd[len(LIST_READ)] for cmd in fake.commands("events")]
    assert paths == [f"repos/{{owner}}/{{repo}}/issues/{number}/events" for number in (5, 12, 9)] * 2


@pytest.mark.parametrize(
    ("answers", "detail"),
    [
        (
            {"pulls": done(pages([pull()], [pull(7, base="m3-evil")]))},
            "#7 from m3-rag has base m3-evil, not main",
        ),
        ({"events": events_by_number({12: ["labeled", "base_ref_changed"]})}, "#12 from m3-rag had its base"),
        (
            {"events": events_by_number({12: ["automatic_base_change_succeeded"]})},
            "#12 from m3-rag had its base",
        ),
        (
            {"pulls": done(pages([pull(), pull(9)])), "events": events_by_number({9: ["base_ref_changed"]})},
            "#9 from m3-rag had its base",
        ),
        ({"pulls": done(pages([]))}, "lists no #12 among the pull requests of m3-rag"),
        ({"pulls": done(pages([pull(9)]))}, "lists no #12"),
        ({"pulls": done(pages([{**pull(), "base": None}]))}, "has base null"),
        ({"pulls": done(pages([{**pull(), "number": True}, pull()]))}, "without a number"),
        ({"pulls": done(pages([{**pull(), "number": "12"}]))}, "without a number"),
        ({"pulls": done(json.dumps({"number": 12}))}, "unexpected list of the pull requests of m3-rag"),
        ({"pulls": done(json.dumps([pull()]))}, "unexpected list"),
        ({"pulls": done(pages(["#12"]))}, "unexpected list"),
        ({"events": done(json.dumps({"event": "labeled"}))}, "unexpected list of the events of #12"),
        ({"pulls": done("{no")}, "not JSON"),
        ({"pulls": done(code=1, err="HTTP 403: rate limit\n")}, "cannot read the pull requests of m3-rag"),
        ({"events": done(code=1, err="HTTP 502\n")}, "cannot read the events of #12: HTTP 502"),
    ],
    ids=[
        "closed-pull-request-into-another-base-on-page-2",
        "retargeted",
        "retargeted-by-github",
        "other-pull-request-retargeted",
        "none-listed",
        "own-not-listed",
        "no-base",
        "number-a-bool",
        "number-text",
        "pages-not-a-list",
        "page-not-a-list",
        "pull-request-not-an-object",
        "events-not-pages",
        "not-json",
        "gh-fails",
        "events-gh-fails",
    ],
)
def test_every_pull_request_of_the_head_branch_must_go_into_main(capsys, answers, detail):
    """A pull request from the branch into another base runs that base's copy of ci.yml on the same commit
    and branch, whether it stays open, was closed or was moved to main later."""
    fake = Fake(answers=answers)
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 3)
    assert lines[-1].startswith("FAIL 3. head branch: ")
    assert detail in lines[-1]
    assert not {"fetch head", "guard", "runs"} & set(fake.names())


def test_a_passing_ci_run_of_a_pull_request_into_another_base_is_not_accepted(capsys):
    """Its ci.yml came from the member's base branch; only the pull request read can tell the run apart."""
    pulls = pages([pull(), pull(8, base="m3-evil")])
    code, lines = grade(Fake(answers={"pulls": done(pulls)}), capsys)
    assert_failed(code, lines, 3)
    assert "push your work to a new branch and open a new pull request from it" in lines[-1]


@pytest.mark.parametrize(
    ("activity", "detail"),
    [
        (
            pages([push(), push("mallory", after="d" * 40)]),
            "mallory pushed to m3-rag, which only carol (the author) and afel6 (the owner) may push to: "
            "push your work to a new branch and open a new pull request from it",
        ),
        (pages([push()], [push("mallory", kind="force_push")]), "mallory pushed to m3-rag"),
        (pages([push("mallory", kind="pr_merge")]), "mallory pushed to m3-rag"),
        (pages([{**push(), "actor": None}]), "null pushed to m3-rag"),
        (pages([{**push(), "actor": {"login": None}}]), "null pushed to m3-rag"),
        (pages([]), "GitHub lists no push of aaaaaaaaaaaa to m3-rag"),
        (pages([push(after="d" * 40)]), "GitHub lists no push of aaaaaaaaaaaa"),
        (json.dumps({"activity_type": "push"}), "unexpected list of the pushes to m3-rag"),
    ],
    ids=[
        "teammate-push",
        "teammate-force-push-on-page-2",
        "teammate-merge",
        "no-actor",
        "no-login",
        "no-push-listed",
        "head-not-pushed",
        "not-pages",
    ],
)
def test_only_the_author_and_the_owner_may_have_pushed_to_the_head_branch(capsys, activity, detail):
    """Another collaborator's push changes the member's pull request; a commit's author proves nothing."""
    fake = Fake(answers={"activity": done(activity)})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 3)
    assert detail in lines[-1]
    assert "fetch head" not in fake.names()


@pytest.mark.parametrize(
    "activity",
    [
        pages([push("Carol")]),
        pages([push("AFEL6", after="d" * 40), push()]),
        pages([push(kind="force_push")]),
    ],
    ids=["author-in-other-case", "owner", "force-push-by-author"],
)
def test_pushes_by_the_author_or_the_owner_pass(capsys, activity):
    code, lines = grade(Fake(answers={"activity": done(activity)}), capsys)
    assert code == 0
    assert lines[2].startswith("PASS 3. ")


@pytest.mark.parametrize(
    "answer",
    [done('{"owner": {}, "nameWithOwner": "afel6/aegismed-4m"}'), done('{"owner": {"login": "afel6"}}')],
    ids=["no-owner", "no-name"],
)
def test_unreadable_repository_fails_step_3(capsys, answer):
    fake = Fake(answers={"repo": answer})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 3)
    assert not {"pulls", "guard"} & set(fake.names())


def test_merge_command_names_the_repository_gh_reads(capsys):
    """The merge command carries the repository `gh repo view` names, not a fixed or placeholder name."""
    repository = "afel6/aegismed-4m-2"
    fake = Fake(
        answers={
            "repo": done(json.dumps({"owner": {"login": "afel6"}, "nameWithOwner": repository})),
            "runs": done(workflow_runs(ci_run(head_repository={"full_name": repository}))),
        }
    )
    code, lines = grade(fake, capsys)
    assert code == 0
    assert lines[-1] == (
        f"merge with: gh api -X PUT repos/{repository}/pulls/12/merge -f merge_method=squash -f sha={HEAD}"
    )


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
    assert "runs" not in fake.names()


def test_branch_name_reaches_the_guard_as_one_argument(capsys):
    fake = Fake(pr={"headRefName": "m3-rag; echo owned"}, answers={"guard": done(code=1, err="bad branch\n")})
    code, _ = grade(fake, capsys)
    assert code == 1
    assert "--branch=m3-rag; echo owned" in fake.call("guard")[0]


@pytest.mark.parametrize(("branch", "member"), [("m3-rag", "M3"), ("m7-ui", "M7"), ("m8-readmission", "M8")])
def test_flag_is_read_from_the_head_commit_without_a_checkout(capsys, branch, member):
    fake = Fake(pr={"headRefName": branch})
    grade(fake, capsys)
    assert fake.call("flag")[0] == ["git", "ls-tree", "-z", HEAD, "--", f"tests/acceptance/pending/{member}"]


@pytest.mark.parametrize(
    "entry",
    [
        f"100644 blob {'e' * 40}\ttests/acceptance/pending/M3\0",
        f"160000 commit {'1' * 40}\ttests/acceptance/pending/M3\0",
        f"040000 tree {'e' * 40}\ttests/acceptance/pending/M3\0",
        f"120000 blob {'e' * 40}\ttests/acceptance/pending/M3\0",
    ],
    ids=["file", "submodule", "folder", "link"],
)
def test_any_entry_at_the_flag_path_makes_step_7_not_applicable(capsys, entry):
    """A checkout leaves a path there whatever the entry is, so the member's tests still xfail in ci."""
    fake = Fake(answers={"flag": done(entry)})
    code, lines = grade(fake, capsys)
    assert code == 0
    assert lines[6] == (
        "N-A 7. member flag: flag present: the member's acceptance tests still xfail (no task claimed)"
    )
    assert lines[-1] == MERGE


def test_flag_git_cannot_read_fails_step_7(capsys):
    fake = Fake(answers={"flag": done(code=128, err="fatal: not a tree object\n")})
    code, lines = grade(fake, capsys)
    assert_failed(code, lines, 7)
    assert "not a tree object" in lines[-1]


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


@pytest.mark.parametrize(
    "argument", ["0", "-1", "12a", "\N{ARABIC-INDIC DIGIT ONE}\N{ARABIC-INDIC DIGIT TWO}", ""]
)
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
