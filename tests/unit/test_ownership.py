"""Ownership guard: which files a pull request from a member's branch may change."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from streams import CR, ESC, RLO, ClosedOutput

from scripts.check_ownership import GuardError, main, member_from_branch, violations

ROOT = Path(__file__).resolve().parents[2]
MEMBERS = ["M2", "M3", "M4", "M5", "M6", "M7", "M8"]
SECTIONS = "docs/report/sections"
# The Owned files of each task card (docs/tasks/M<n>.md), plus a file in the member's own fixtures folder
# (M8 has none).
OWNED = {
    "M2": [
        "src/data/load_ehr_data.py",
        "tests/acceptance/pending/M2",
        f"{SECTIONS}/01_problem_scope.md",
        f"{SECTIONS}/05_1_data.md",
        "docs/ai_usage/M2.md",
        "tests/fixtures/M2/records.json",
    ],
    "M3": [
        "src/rag/tenant_rag.py",
        "eval/baselines/vanilla_rag.py",
        "eval/run_ragas.py",
        "eval/data/rag_questions.jsonl",
        "eval/results/ragas_vanilla.json",
        "eval/results/ragas_aegismed.json",
        "tests/acceptance/pending/M3",
        f"{SECTIONS}/02a_lit_rag_eval.md",
        f"{SECTIONS}/05_2_ragas.md",
        "docs/ai_usage/M3.md",
        "tests/fixtures/M3/passages.json",
    ],
    "M4": [
        "src/vision/vision_parser.py",
        "scripts/make_lab_images.py",
        "eval/data/lab_reports/lab_01.png",
        "eval/data/lab_reports/ground_truth.json",
        "tests/acceptance/pending/M4",
        f"{SECTIONS}/03_alternative_methods.md",
        f"{SECTIONS}/05_3_vision.md",
        "docs/ai_usage/M4.md",
        "tests/fixtures/M4/reply.json",
    ],
    "M5": [
        "src/kg/build_triples.py",
        "data/med_triples.parquet",
        "tests/acceptance/pending/M5",
        f"{SECTIONS}/02b_lit_rdl_atlaskv.md",
        f"{SECTIONS}/05_4_kg_vram.md",
        "docs/ai_usage/M5.md",
        "tests/fixtures/M5/edges.sif",
    ],
    "M6": [
        "src/sql/tenant_sql_charts.py",
        "eval/run_sql_accuracy.py",
        "eval/data/sql_questions.jsonl",
        "eval/results/sql_accuracy.json",
        "tests/acceptance/pending/M6",
        f"{SECTIONS}/05_5_sql.md",
        f"{SECTIONS}/06_gain_value.md",
        "docs/ai_usage/M6.md",
        "tests/fixtures/M6/questions.json",
    ],
    "M7": [
        "ui/app.py",
        "ui/api_client.py",
        "ui/panels/trace.py",
        "scripts/security_audit.py",
        "tests/security/test_tenant_isolation.py",
        "docs/security_audit.md",
        "eval/results/security_junit.xml",
        "tests/acceptance/pending/M7",
        f"{SECTIONS}/08_team_roles.md",
        f"{SECTIONS}/09_references_ai_usage.md",
        "docs/ai_usage/M7.md",
        "tests/fixtures/M7/junit.xml",
    ],
    "M8": [
        "eval/baselines/flat_readmission.py",
        "eval/run_all_benchmarks.py",
        "eval/results/readmission_flat.json",
        "eval/results/report_tables.md",
        "tests/acceptance/pending/M8",
        f"{SECTIONS}/05_6_readmission.md",
        "docs/ai_usage/M8.md",
    ],
}
ACCEPTANCE_TEST = {
    "M2": "tests/acceptance/test_m2_data.py",
    "M3": "tests/acceptance/test_m3_rag.py",
    "M4": "tests/acceptance/test_m4_vision.py",
    "M5": "tests/acceptance/test_m5_kg.py",
    "M6": "tests/acceptance/test_m6_sql.py",
    "M7": "tests/acceptance/test_m7_ui_security.py",
    "M8": "tests/acceptance/test_m8_readmission.py",
}
# Files no member M2-M8 may change: contracts, acceptance tests and their inputs, CI, the guard, dependencies.
NEVER_OWNED = [
    "src/core/schemas.py",
    "src/core/new_module.py",
    "src/data/schema.sql",
    "src/rag/__init__.py",
    "src/vision/__init__.py",
    "src/kg/__init__.py",
    "src/sql/__init__.py",
    "eval/__init__.py",
    "eval/baselines/__init__.py",
    *ACCEPTANCE_TEST.values(),
    "tests/acceptance/test_m8_new.py",
    "tests/acceptance/test_m9_new.py",
    "tests/acceptance/attack_cases.yaml",
    "tests/conftest.py",
    "tests/fixtures/pubmedqa_sample.json",
    "tests/fixtures/lab_vlm_reply.json",
    "tests/fixtures/junit_sample.xml",
    "tests/fixtures/hetionet/nodes.tsv",
    "tests/unit/test_ownership.py",
    ".github/workflows/ci.yml",
    ".github/CODEOWNERS",
    "docs/OWNERSHIP.yaml",
    "docs/REVIEW_RUBRIC.md",
    "docs/contracts/api.md",
    f"{SECTIONS}/04_technical_architecture.md",
    f"{SECTIONS}/07_limitations_failure.md",
    "scripts/check_ownership.py",
    "scripts/grade_pr.py",
    "tests/unit/test_grade_pr.py",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "setup.cfg",
    "pytest.ini",
    "tox.ini",
]
TEST_CONFIG_FILES = [
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "pyproject.toml",
    "pytest.toml",
    ".pytest.toml",
    ".pytest.ini",
]
BRANCH_RULE = "branch must be named m<n>-<topic>, topic in lowercase letters, digits and hyphens, e.g. m3-rag"
RESERVED_RULE = "branch core-<topic> / m1-<topic> is reserved for the repository owner"


@pytest.fixture(scope="module")
def ownership():
    return yaml.safe_load((ROOT / "docs" / "OWNERSHIP.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("branch", "member"),
    [
        ("m3-rag", "M3"),
        ("m1-x", "M1"),
        ("m7-ui-panels-2", "M7"),
        ("core-x", "M1"),
        ("main", None),
        ("patch-1", None),
        ("M3-rag", None),
        ("m8-x", "M8"),
        ("m9-x", None),
        ("m0-x", None),
        ("m10-x", None),
        ("m3-", None),
        ("m3-Rag", None),
        ("m3-rag\n", None),
        ("core-x/y", None),
    ],
)
def test_branch_names(branch, member):
    assert member_from_branch(branch) == member


@pytest.mark.parametrize("member", MEMBERS)
def test_member_may_edit_own_files(member, ownership):
    assert violations(member, OWNED[member], ownership) == []


@pytest.mark.parametrize("member", MEMBERS)
def test_member_editing_acceptance_test_is_violation(member, ownership):
    changed = [OWNED[member][0], ACCEPTANCE_TEST[member]]
    assert violations(member, changed, ownership) == [ACCEPTANCE_TEST[member]]


@pytest.mark.parametrize("member", MEMBERS)
def test_member_may_delete_own_pending_flag_not_others(member, ownership):
    flags = [f"tests/acceptance/pending/{m}" for m in MEMBERS]
    others = [flag for flag in flags if not flag.endswith(member)]
    assert violations(member, flags, ownership) == others


@pytest.mark.parametrize("member", MEMBERS)
def test_member_may_not_edit_files_of_other_members(member, ownership):
    others = [path for m in MEMBERS if m != member for path in OWNED[m]]
    assert violations(member, others, ownership) == others


@pytest.mark.parametrize("member", MEMBERS)
def test_member_may_not_edit_shared_files(member, ownership):
    assert violations(member, NEVER_OWNED, ownership) == NEVER_OWNED


@pytest.mark.parametrize("member", MEMBERS)
def test_member_may_not_add_back_or_change_any_pending_flag(member, ownership):
    """A flag added back, or kept in another form, turns the member's failing tests into expected failures."""
    flags = [f"tests/acceptance/pending/{m}" for m in MEMBERS]
    assert violations(member, flags, ownership, kept=set(flags)) == flags


def test_m1_may_add_pending_flags(ownership):
    flags = [f"tests/acceptance/pending/{m}" for m in MEMBERS]
    assert violations("M1", flags, ownership, kept=set(flags)) == []


@pytest.mark.parametrize("name", TEST_CONFIG_FILES)
@pytest.mark.parametrize("member", MEMBERS)
def test_member_test_config_file_is_violation_in_any_folder(member, name, ownership):
    """pytest loads these files into the run or reads its settings from them, so they can hide tests:
    no member M2-M8 may add or change one, not even inside their own globs."""
    own = f"tests/fixtures/{member}/{name}"
    nested = f"tests/fixtures/{member}/cases/{name}"
    assert violations(member, [OWNED[member][0], own, nested], ownership) == [own, nested]


def test_m7_test_config_beside_security_tests_is_violation(ownership):
    configs = [f"tests/security/{name}" for name in TEST_CONFIG_FILES]
    changed = ["tests/security/test_tenant_isolation.py", *configs, "ui/conftest.py", "ui/pyproject.toml"]
    assert violations("M7", changed, ownership) == changed[1:]


def test_only_a_file_named_like_a_test_config_is_refused(ownership):
    names = (
        "my_conftest.py",
        "conftest.json",
        "conftest.py.txt",
        "pytest.ini.txt",
        "old_tox.ini",
        "setup.cfg.bak",
        "pytest.toml.bak",
        "my.pytest.toml",
        ".pytest.ini.txt",
        "pytest_toml",
    )
    changed = [f"tests/fixtures/M3/{name}" for name in names]
    assert violations("M3", changed, ownership) == []


def test_m1_may_change_any_test_config(ownership):
    changed = ["tests/conftest.py", *[f"tests/fixtures/M3/{name}" for name in TEST_CONFIG_FILES]]
    assert violations("M1", changed, ownership) == []


@pytest.mark.parametrize("branch", ["main", "patch-1", "M3-rag"])
def test_unknown_branch_fails_closed(branch, capsys):
    assert main(["--branch", branch, "--base", "HEAD"]) == 1
    assert capsys.readouterr().err.strip() == BRANCH_RULE


def test_m1_unrestricted(ownership):
    changed = NEVER_OWNED + [path for paths in OWNED.values() for path in paths]
    assert violations("M1", changed, ownership) == []


def _git(repo, *args):
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch, logins):
    """A Git repository whose first commit holds M3's acceptance test and stub and the M3 and M4 flags.

    main reads the real globs with an empty logins map, so filling the logins of docs/OWNERSHIP.yaml changes
    no test's outcome.
    """
    logins({})
    flags = ["tests/acceptance/pending/M3", "tests/acceptance/pending/M4"]
    for path in [ACCEPTANCE_TEST["M3"], OWNED["M3"][0], *flags]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(f"{path}\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_main_accepts_changes_to_owned_files(repo, capsys):
    (repo / OWNED["M3"][0]).write_text("built\n", encoding="utf-8")
    _git(repo, "rm", "-q", "tests/acceptance/pending/M3")
    _git(repo, "commit", "-q", "-a", "-m", "m3 work")
    assert main(["--branch", "m3-rag", "--base", "HEAD~1"]) == 0
    assert capsys.readouterr().out == ""


def test_main_prints_one_line_per_violation(repo, capsys):
    """Moving the acceptance test onto an owned path still counts as changing the acceptance test."""
    (repo / "eval" / "data").mkdir(parents=True)
    _git(repo, "mv", ACCEPTANCE_TEST["M3"], "eval/data/rag_questions.jsonl")
    _git(repo, "rm", "-q", "tests/acceptance/pending/M4")
    _git(repo, "commit", "-q", "-m", "m3 work")
    assert main(["--branch", "m3-rag", "--base", "HEAD~1"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert any(ACCEPTANCE_TEST["M3"] in line for line in lines)
    assert any("tests/acceptance/pending/M4" in line for line in lines)


def _commit_acceptance_test_edit(repo):
    (repo / ACCEPTANCE_TEST["M3"]).write_text("edited\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-a", "-m", "edit the acceptance test")


def test_main_names_member_conftest_and_where_fixtures_go(repo, capsys):
    path = "tests/fixtures/M3/conftest.py"
    (repo / path).parent.mkdir(parents=True)
    hook = "def pytest_collection_modifyitems(items):\n    items.clear()\n"
    (repo / path).write_text(hook, encoding="utf-8")
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", "m3 fixtures")
    assert main(["--branch", "m3-rag", "--base", "HEAD~1"]) == 1
    [line] = capsys.readouterr().out.splitlines()
    assert path in line
    assert "inside the test module" in line


def test_main_refuses_a_pending_flag_added_back(repo, capsys):
    flag = "tests/acceptance/pending/M3"
    _git(repo, "rm", "-q", flag)
    _git(repo, "commit", "-q", "-m", "m3 done")
    (repo / flag).write_text("", encoding="utf-8")
    _git(repo, "add", flag)
    _git(repo, "commit", "-q", "-m", "m3 flag back")
    assert main(["--branch", "m3-rag", "--base", "HEAD~1"]) == 1
    [line] = capsys.readouterr().out.splitlines()
    assert flag in line
    assert "pending flags can only be deleted" in line


def _replace_flag_with_a_submodule(repo, flag):
    """The flag's path becomes a submodule entry (a gitlink), which a checkout leaves as an empty folder."""
    _git(repo, "update-index", "--cacheinfo", f"160000,{'1' * 40},{flag}")


def _add_flag_back_as_a_hidden_submodule(repo, flag):
    """A commit deletes the flag and the next adds a submodule entry there, which the repository's own
    settings would hide from `git diff`."""
    _git(repo, "rm", "-q", flag)
    _git(repo, "commit", "-q", "-m", "m3 done")
    _git(repo, "config", "diff.ignoreSubmodules", "all")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},{flag}")


def _change_flag_text(repo, flag):
    (repo / flag).write_text("still pending\n", encoding="utf-8")
    _git(repo, "add", flag)


@pytest.mark.parametrize(
    "change",
    [_replace_flag_with_a_submodule, _add_flag_back_as_a_hidden_submodule, _change_flag_text],
    ids=["submodule", "submodule-added-back-hidden-by-settings", "text"],
)
def test_main_refuses_an_own_pending_flag_kept_in_another_form(repo, change, capsys):
    """Only deleting the flag claims the task: any other change keeps a path that conftest sees as present."""
    flag = "tests/acceptance/pending/M3"
    change(repo, flag)
    _git(repo, "commit", "-q", "-m", "m3 flag")
    assert main(["--branch", "m3-rag", "--base", "HEAD~1"]) == 1
    [line] = capsys.readouterr().out.splitlines()
    assert flag in line
    assert "pending flags can only be deleted" in line


def test_main_names_a_test_config_file_of_a_member(repo, capsys):
    path = "tests/security/pytest.ini"
    (repo / path).parent.mkdir(parents=True)
    (repo / path).write_text("[pytest]\naddopts = --deselect tests/security\n", encoding="utf-8")
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", "m7 settings")
    assert main(["--branch", "m7-x", "--base", "HEAD~1"]) == 1
    [line] = capsys.readouterr().out.splitlines()
    assert path in line
    assert "settings" in line


def _changes(monkeypatch, *paths):
    """main sees these paths as added on the branch, without a Git repository."""
    monkeypatch.setattr("scripts.check_ownership.changed_files", lambda base, head: [("A", p) for p in paths])


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("Conftest.py", "inside the test module"),
        ("PYTEST.INI", "settings"),
        ("PyProject.toml", "settings"),
        ("confte\N{LATIN SMALL LETTER LONG S}t.py", "inside the test module"),
    ],
    ids=["title-case", "upper-case", "mixed-case", "long-s"],
)
def test_test_config_file_in_another_letter_case_is_violation(name, reason, ownership, monkeypatch, capsys):
    """Windows and macOS ignore letter case, so pytest there loads a Conftest.py as a conftest.py. Names are
    compared case-folded, which also maps a long s (U+017F) in the name to an s, as lower() does not."""
    path = f"tests/security/{name}"
    assert violations("M7", [path], ownership) == [path]
    _changes(monkeypatch, path)
    assert main(["--branch", "m7-x", "--base", "HEAD"]) == 1
    [line] = capsys.readouterr().out.splitlines()
    assert path in line
    assert reason in line


def test_main_prints_the_control_characters_of_a_path_as_escapes(monkeypatch, capsys):
    """A path can carry terminal controls that would redraw the line, say as a passing one."""
    _changes(monkeypatch, f"src/core/a{ESC}[2K{CR}{RLO}PASS.py")
    assert main(["--branch", "m7-x", "--base", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert out == "M7 may not change src/core/a\\x1b[2K\\r\\u202ePASS.py (see docs/OWNERSHIP.yaml)\n"


def test_main_prints_the_control_characters_of_an_error_as_escapes(monkeypatch, capsys):
    def fail(base, head):
        raise GuardError(f"cannot list the files changed between {ESC}[8m{RLO}x and y")

    monkeypatch.setattr("scripts.check_ownership.changed_files", fail)
    assert main(["--branch", "m7-x", "--base", "HEAD"]) == 1
    assert capsys.readouterr().err == "cannot list the files changed between \\x1b[8m\\u202ex and y\n"


def test_main_fails_closed_on_several_merge_bases(repo, capsys):
    """Two merge bases (a criss-cross merge): the three-dot diff sees one, so a merge could hide a change."""
    base = _git(repo, "rev-parse", "HEAD")
    (repo / OWNED["M3"][0]).write_text("left\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-a", "-m", "left")
    left = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "right", base)
    (repo / "docs" / "ai_usage").mkdir(parents=True)
    (repo / "docs" / "ai_usage" / "M3.md").write_text("right\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "right")
    right = _git(repo, "rev-parse", "HEAD")
    _git(repo, "merge", "-q", "--no-edit", left)
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", left)
    _git(repo, "merge", "-q", "--no-edit", right)
    assert main(["--branch", "m3-rag", "--base", "HEAD", "--head", head]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    [line] = captured.err.splitlines()
    assert "more than one merge base" in line


@pytest.mark.parametrize("flag", ["--base", "--head"])
def test_main_refuses_an_empty_commit_argument(repo, flag, capsys):
    base = _git(repo, "rev-parse", "HEAD")
    commits = {"--base": base, "--head": base, flag: ""}
    assert main(["--branch", "m3-rag", *[f"{name}={value}" for name, value in commits.items()]]) == 1
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [f"{flag} is empty: name a commit"]
    assert captured.out == ""


def test_main_lists_changes_up_to_the_head_argument(repo, capsys):
    """--head names the commit to check, so a run checked out at the base still sees the branch's changes."""
    base = _git(repo, "rev-parse", "HEAD")
    _commit_acceptance_test_edit(repo)
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "--detach", base)
    assert main(["--branch", "m3-rag", "--base", base, "--head", head]) == 1
    assert ACCEPTANCE_TEST["M3"] in capsys.readouterr().out
    assert main(["--branch", "m3-rag", "--base", base]) == 0, "without --head, HEAD is the commit checked"


@pytest.mark.parametrize("branch", ["core-gateway", "m1-x"])
def test_owner_branch_opened_by_repository_owner_may_change_any_file(repo, branch, capsys):
    _commit_acceptance_test_edit(repo)
    assert main(["--branch", branch, "--base", "HEAD~1", "--author", "owner", "--owner", "owner"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("branch", ["core-gateway", "m1-x"])
def test_owner_branch_opened_by_anyone_else_fails_in_one_line(repo, branch, capsys):
    """Refused whatever it changes: even a pull request that changes nothing fails."""
    assert main(["--branch", branch, "--base", "HEAD", "--author", "member3", "--owner", "owner"]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == RESERVED_RULE
    assert captured.out == ""


@pytest.mark.parametrize(
    "names", [[], ["--author", "member3"], ["--owner", "owner"]], ids=["none", "author-only", "owner-only"]
)
def test_owner_branch_without_both_names_may_change_any_file(repo, names, capsys):
    """A local run that does not name both the author and the owner keeps the M1 exemption."""
    _commit_acceptance_test_edit(repo)
    assert main(["--branch", "core-gateway", "--base", "HEAD~1", *names]) == 0


def test_member_branch_is_checked_by_its_globs_whoever_opens_it(repo, logins, capsys):
    """Even the repository owner, as the member's login, gets no exemption on a member branch."""
    (repo / OWNED["M3"][0]).write_text("built\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-a", "-m", "m3 work")
    logins({"M3": "member3"})
    names = ["--author", "member3", "--owner", "owner"]
    assert main(["--branch", "m3-rag", "--base", "HEAD~1", *names]) == 0
    _commit_acceptance_test_edit(repo)
    logins({"M3": "owner"})
    assert main(["--branch", "m3-rag", "--base", "HEAD~2", "--author", "owner", "--owner", "owner"]) == 1
    assert ACCEPTANCE_TEST["M3"] in capsys.readouterr().out


@pytest.fixture
def logins(ownership, tmp_path_factory, monkeypatch):
    """Writes docs/OWNERSHIP.yaml with the given member logins beside the real globs, for main to read."""

    def write(member_logins):
        path = tmp_path_factory.mktemp("rules") / "OWNERSHIP.yaml"
        path.write_text(yaml.safe_dump({**ownership, "logins": member_logins}), encoding="utf-8")
        monkeypatch.setattr("scripts.check_ownership.OWNERSHIP_FILE", path)

    return write


@pytest.mark.parametrize(
    ("branch", "member_logins", "names"),
    [
        ("m3-rag", {"M3": "someuser"}, ["--author", "bob", "--owner", "owner"]),
        ("core-x", {"M1": "someuser"}, ["--author", "owner", "--owner", "owner"]),
    ],
    ids=["member", "owner-branch"],
)
def test_branch_opened_by_another_login_than_the_members_fails_in_one_line(
    repo, logins, branch, member_logins, names, capsys
):
    logins(member_logins)
    assert main(["--branch", branch, "--base", "HEAD", *names]) == 1
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [f"branch {branch} belongs to someuser"]
    assert captured.out == ""


@pytest.mark.parametrize(
    "names",
    [["--author", "alice"], ["--author", "Alice"], []],
    ids=["login", "login-in-other-case", "no-author"],
)
def test_login_check_passes_an_allowed_change(repo, logins, names):
    logins({"M3": "alice"})
    (repo / OWNED["M3"][0]).write_text("built\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-a", "-m", "m3 work")
    assert main(["--branch", "m3-rag", "--base", "HEAD~1", *names, "--owner", "owner"]) == 0


def test_the_last_members_login_opens_their_branch(repo, logins, capsys):
    logins({"M8": "alice"})
    names = ["--author", "alice", "--owner", "owner"]
    assert main(["--branch", "m8-readmission", "--base", "HEAD", *names]) == 0
    assert capsys.readouterr().err == ""


def no_login(member):
    return f"docs/OWNERSHIP.yaml names no login for {member}: the owner adds it on main first"


@pytest.mark.parametrize(
    ("branch", "member_logins", "author", "member"),
    [
        ("m3-rag", {"M2": "bob"}, "bob", "M3"),
        ("m4-vision", {"M3": "someuser"}, "bob", "M4"),
        ("m7-ui", {"M2": "member2"}, "owner", "M7"),
        ("m8-readmission", {"M7": "bob"}, "bob", "M8"),
    ],
    ids=["only-m2-named", "other-member-named", "repository-owner", "last-member"],
)
def test_member_branch_without_a_login_fails_in_one_line(
    repo, logins, branch, member_logins, author, member, capsys
):
    """Only the member's login ties a pull request's author to the member's branch: without one, any
    collaborator could open it."""
    logins(member_logins)
    assert main(["--branch", branch, "--base", "HEAD", "--author", author, "--owner", "owner"]) == 1
    captured = capsys.readouterr()
    assert captured.err.splitlines() == [no_login(member)]
    assert captured.out == ""


@pytest.mark.parametrize(
    "content",
    [b"M3: [src/*]\n", b"M3: [src/*]\nlogins:\n", b"M3: [src/*]\nlogins: {}\n"],
    ids=["absent", "null", "empty"],
)
def test_empty_or_missing_logins_map_names_no_login(repo, content, tmp_path_factory, monkeypatch, capsys):
    """A member's local run, without --author, needs no login; a pull request's run fails closed."""
    path = tmp_path_factory.mktemp("rules") / "OWNERSHIP.yaml"
    path.write_bytes(content)
    monkeypatch.setattr("scripts.check_ownership.OWNERSHIP_FILE", path)
    assert main(["--branch", "m3-rag", "--base", "HEAD"]) == 0
    assert main(["--branch", "m3-rag", "--base", "HEAD", "--author", "bob"]) == 1
    assert capsys.readouterr().err.splitlines() == [no_login("M3")]


def test_main_fails_closed_when_git_fails(repo, capsys):
    assert main(["--branch", "m3-rag", "--base", "no-such-ref"]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_main_fails_in_one_line_when_git_cannot_start(monkeypatch, capsys):
    def missing(*args, **kwargs):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    monkeypatch.setattr("scripts.check_ownership.subprocess.run", missing)
    assert main(["--branch", "m3-rag", "--base", "HEAD"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("cannot run git: ")


def test_violations_that_cannot_be_written_fail_in_one_stderr_line(monkeypatch, capsys):
    """Written to a pipe, the lines wait in a buffer: the error shows when they are flushed."""
    _changes(monkeypatch, "src/core/schemas.py")
    monkeypatch.setattr("sys.stdout", ClosedOutput(BrokenPipeError(32, "Broken pipe"), buffered=True))
    assert main(["--branch", "m7-x", "--base", "HEAD"]) == 1
    [line] = capsys.readouterr().err.splitlines()
    assert line.startswith("cannot write the output: ")


def test_program_with_a_closed_output_ends_in_one_line_and_exit_1(repo):
    """Run as a program, the exit's flush of the lines the pipe refused prints no traceback either."""
    _commit_acceptance_test_edit(repo)
    read, write = os.pipe()
    os.close(read)
    guard = [sys.executable, str(ROOT / "scripts" / "check_ownership.py"), "--branch=m3-rag", "--base=HEAD~1"]
    try:
        result = subprocess.run(guard, cwd=repo, stdout=write, stderr=subprocess.PIPE, text=True, timeout=120)
    finally:
        os.close(write)
    assert result.returncode == 1
    [line] = result.stderr.splitlines()
    assert line.startswith("cannot write the output: ")


def test_program_prints_a_path_its_output_cannot_encode_as_escapes(repo):
    """On Windows a pipe encodes cp1252; a path can hold any character, and its line still prints whole."""
    path = "src/core/ba\N{LATIN SMALL LETTER S WITH CEDILLA}l\N{LATIN SMALL LETTER DOTLESS I}k.py"
    (repo / path).parent.mkdir(parents=True)
    (repo / path).write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "m3 core")
    guard = [sys.executable, str(ROOT / "scripts" / "check_ownership.py"), "--branch=m3-rag", "--base=HEAD~1"]
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    result = subprocess.run(guard, cwd=repo, env=env, capture_output=True, encoding="cp1252", timeout=120)
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "M3 may not change src/core/ba\\u015fl\\u0131k.py (see docs/OWNERSHIP.yaml)"
    ]
    assert result.stderr == ""


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"[]",
        b"M3:\n",
        b"\xff",
        b"M3: src/*\n",
        b"M3: [1]\n",
        b"[" * 2000 + b"]" * 2000,
        b"M3: [!!bool x]\n",
        b'M3: [!!int ""]\n',
        b'M3: [!!float ""]\n',
        b"M3: [!!timestamp x]\n",
        b"M3: [src/*]\nlogins: someuser\n",
        b"M3: [src/*]\nlogins: [someuser]\n",
        b"M3: [src/*]\nlogins: {M3: 12345}\n",
        b"M3: [src/*]\nlogins: {M3: yes}\n",
        b"M3: [src/*]\nlogins: {M3: ''}\n",
        b"M3: [src/*]\nlogins: {m3: someuser}\n",
        b"M3: [src/*]\nlogins: {M9: someuser}\n",
    ],
    ids=[
        "empty",
        "list",
        "no-globs",
        "not-utf8",
        "glob-not-in-list",
        "glob-not-text",
        "too-deep",
        "bad-bool",
        "empty-int",
        "empty-float",
        "bad-timestamp",
        "logins-not-a-map",
        "logins-a-list",
        "login-a-number",
        "login-a-bool",
        "login-empty",
        "login-of-no-member",
        "login-after-the-last-member",
    ],
)
def test_main_fails_closed_on_bad_ownership_file(content, tmp_path, monkeypatch, capsys):
    """A file that is not a map of member to a list of globs ends in one stderr line, not a traceback."""
    bad = tmp_path / "OWNERSHIP.yaml"
    bad.write_bytes(content)
    monkeypatch.setattr("scripts.check_ownership.OWNERSHIP_FILE", bad)
    assert main(["--branch", "m3-rag", "--base", "HEAD"]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1
    assert "docs/OWNERSHIP.yaml" in err[0]
