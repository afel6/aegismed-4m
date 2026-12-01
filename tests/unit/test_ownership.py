"""Ownership guard: which files a pull request from a member's branch may change."""

import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.check_ownership import main, member_from_branch, violations

ROOT = Path(__file__).resolve().parents[2]
MEMBERS = ["M2", "M3", "M4", "M5", "M6", "M7"]
SECTIONS = "docs/report/sections"
# The Owned files of each task card (docs/tasks/M<n>.md), plus a file in the member's own fixtures folder.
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
}
ACCEPTANCE_TEST = {
    "M2": "tests/acceptance/test_m2_data.py",
    "M3": "tests/acceptance/test_m3_rag.py",
    "M4": "tests/acceptance/test_m4_vision.py",
    "M5": "tests/acceptance/test_m5_kg.py",
    "M6": "tests/acceptance/test_m6_sql.py",
    "M7": "tests/acceptance/test_m7_ui_security.py",
}
# Files no member M2-M7 may change: contracts, acceptance tests and their inputs, CI, the guard, dependencies.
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
    "requirements.txt",
    "requirements-dev.txt",
]
BRANCH_RULE = "branch must be named m<n>-<topic>, e.g. m3-rag"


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
        ("m8-x", None),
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


@pytest.mark.parametrize("branch", ["main", "patch-1", "M3-rag"])
def test_unknown_branch_fails_closed(branch, capsys):
    assert main(["--branch", branch, "--base", "HEAD"]) == 1
    assert capsys.readouterr().err.strip() == BRANCH_RULE


def test_m1_unrestricted(ownership):
    changed = NEVER_OWNED + [path for paths in OWNED.values() for path in paths]
    assert violations("M1", changed, ownership) == []


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A Git repository whose first commit holds M3's acceptance test and stub and the M3 and M4 flags."""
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


def test_main_fails_closed_when_git_fails(repo, capsys):
    assert main(["--branch", "m3-rag", "--base", "no-such-ref"]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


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
