"""Tests for the report build script: section order, appendices, diagrams, PDF and exit codes."""

import json
import re
import subprocess
import sys
from datetime import date
from html import unescape
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_report
from scripts.build_report import (
    ai_usage_table,
    build_markdown,
    find_edge,
    main,
    print_pdf,
    render_mermaid,
    roles_table,
    section_files,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TODAY = date(2026, 12, 3)
MERMAID_BLOCK = "```mermaid\ngraph TD\n  A-->B\n```"
NOT_FOUND_NOTE = "*Diagram not rendered: Mermaid CLI (mmdc) not found.*"
FAILED_NOTE = "*Diagram not rendered: Mermaid CLI (mmdc) failed.*"
NO_ROWS = "No AI usage rows recorded."
TIMEOUT = subprocess.TimeoutExpired(cmd="tool", timeout=120)
NO_EDGE = lambda name: None  # noqa: E731
LONG_PATH = "docs/report/sections/04_technical_architecture.md"


def touch_all(directory: Path, names: list[str]) -> None:
    for name in names:
        (directory / name).write_text(f"# {name}\n", encoding="utf-8")


def make_repo(root: Path, sections: dict[str, str] | None = None) -> Path:
    sections_dir = root / "docs" / "report" / "sections"
    sections_dir.mkdir(parents=True)
    for name, text in (sections or {"01_intro.md": "# Intro\n\nHello.\n"}).items():
        (sections_dir / name).write_text(text, encoding="utf-8")
    return root


def run_ok(cmd, **kwargs):
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def pdf_writer(content: bytes, returncode: int = 0):
    """A stand-in for Edge that writes `content` to the --print-to-pdf target."""
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        target = next(a for a in cmd if a.startswith("--print-to-pdf=")).split("=", 1)[1]
        Path(target).write_bytes(content)
        return SimpleNamespace(returncode=returncode, stdout="", stderr="")

    run.calls = calls
    return run


def which_edge(name):
    return "fake-edge" if name == "msedge" else None


# ---------- section_files ----------


def test_section_files_natural_order(tmp_path):
    names = ["10_x.md", "05_6_a.md", "02b_x.md", "09_x.md", "01_x.md", "06_x.md", "05_1_a.md", "02a_x.md"]
    touch_all(tmp_path, names)
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    got = [p.name for p in section_files(tmp_path)]
    assert got == [
        "01_x.md", "02a_x.md", "02b_x.md", "05_1_a.md", "05_6_a.md", "06_x.md", "09_x.md", "10_x.md",
    ]  # fmt: skip


def test_section_files_missing_dir_raises_oserror(tmp_path):
    with pytest.raises(FileNotFoundError):
        section_files(tmp_path / "nope")


# ---------- ai_usage_table ----------


def ai_file(directory: Path, name: str, text: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(text, encoding="utf-8")


def test_ai_usage_rows_concatenated_in_natural_order(tmp_path):
    ai_file(tmp_path, "M10.md", "| Tool | Use |\n|---|---|\n| ten | last |\n")
    ai_file(tmp_path, "M2.md", "| Tool | Use |\n|------|-----|\n| two | first |\n")
    lines = ai_usage_table(tmp_path).splitlines()
    assert lines == ["| Tool | Use |", "|---|---|", "| two | first |", "| ten | last |"]


def test_ai_usage_header_only_and_tableless_files_contribute_nothing(tmp_path):
    ai_file(tmp_path, "M1.md", "| Other | Head |\n|---|---|\n")
    ai_file(tmp_path, "M2.md", "just prose, no table\n")
    ai_file(tmp_path, "M3.md", "| Tool | Use |\n|---|---|\n| three | row |\n")
    ai_file(tmp_path, "README.md", "| X | Y |\n|---|---|\n| no | match |\n")
    lines = ai_usage_table(tmp_path).splitlines()
    assert lines == ["| Other | Head |", "|---|---|", "| three | row |"]


def test_ai_usage_cells_copied_as_parsed(tmp_path):
    ai_file(tmp_path, "M1.md", "| Tool | Use |\n|---|---|\n|  x  | 0.5  |\n")
    assert "| x | 0.5 |" in ai_usage_table(tmp_path).splitlines()


def test_ai_usage_all_empty_gives_notice(tmp_path):
    ai_file(tmp_path, "M1.md", "| Tool | Use |\n|---|---|\n")
    ai_file(tmp_path, "M2.md", "nothing\n")
    assert ai_usage_table(tmp_path) == NO_ROWS


def test_ai_usage_missing_dir_gives_notice(tmp_path):
    assert ai_usage_table(tmp_path / "nope") == NO_ROWS


# ---------- roles_table ----------


def test_roles_table_reemits_markdown_table(tmp_path):
    path = tmp_path / "ROLES.md"
    path.write_text("Intro\n\n| Role | Name |\n|--------|------|\n| Lead | Sam |\n", encoding="utf-8")
    assert roles_table(path).splitlines() == ["| Role | Name |", "|---|---|", "| Lead | Sam |"]


def test_roles_table_missing_file(tmp_path):
    assert roles_table(tmp_path / "ROLES.md") == "No roles table found in docs/ROLES.md."


def test_roles_table_without_table(tmp_path):
    path = tmp_path / "ROLES.md"
    path.write_text("only prose\n", encoding="utf-8")
    assert roles_table(path) == "No roles table found in docs/ROLES.md."


# ---------- render_mermaid ----------


def test_render_mermaid_without_mmdc_keeps_block_with_note(tmp_path):
    out = render_mermaid(f"before\n\n{MERMAID_BLOCK}\n\nafter\n", tmp_path / "img", None)
    assert f"{MERMAID_BLOCK}\n\n{NOT_FOUND_NOTE}" in out
    assert out.startswith("before") and out.rstrip().endswith("after")


def test_render_mermaid_success_links_numbered_images(tmp_path):
    img_dir = tmp_path / "img"
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs, Path(cmd[2]).read_text(encoding="utf-8")))
        Path(cmd[cmd.index("-o") + 1]).write_text("<svg/>", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    second = MERMAID_BLOCK.replace("A-->B", "C-->D")
    out = render_mermaid(f"x\n\n{MERMAID_BLOCK}\n\ny\n\n{second}\n", img_dir, "/bin/mmdc", run=run)
    assert "![Diagram 1](img/diagram-1.svg)" in out
    assert "![Diagram 2](img/diagram-2.svg)" in out
    assert out.index("Diagram 1") < out.index("Diagram 2")
    assert "```mermaid" not in out and NOT_FOUND_NOTE not in out
    first_cmd, first_kwargs, first_src = calls[0]
    assert first_cmd[:2] == ["/bin/mmdc", "-i"]
    assert first_cmd[3] == "-o"
    assert Path(first_cmd[4]) == img_dir / "diagram-1.svg"
    assert "A-->B" in first_src and "C-->D" in calls[1][2]
    assert first_kwargs["timeout"] == 120
    assert img_dir.is_dir()


def test_render_mermaid_nonzero_exit_keeps_block_with_failed_note(tmp_path):
    def run(cmd, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="boom")

    out = render_mermaid(MERMAID_BLOCK + "\n", tmp_path / "img", "mmdc", run=run)
    assert f"{MERMAID_BLOCK}\n\n{FAILED_NOTE}" in out
    assert "![Diagram" not in out


@pytest.mark.parametrize("error", [OSError("gone"), TIMEOUT], ids=["oserror", "timeout"])
def test_render_mermaid_run_errors_keep_block_with_failed_note(tmp_path, error):
    def run(cmd, **kwargs):
        raise error

    out = render_mermaid(MERMAID_BLOCK + "\n", tmp_path / "img", "mmdc", run=run)
    assert f"{MERMAID_BLOCK}\n\n{FAILED_NOTE}" in out


# ---------- build_markdown ----------


def test_build_markdown_front_matter_contents_sections_and_appendices(tmp_path):
    root = make_repo(
        tmp_path,
        {
            "02_b.md": "# Second Part\n\n## Beta 1.2 Part\n\n### Deep\n\nBODY-TWO\n",
            "01_a.md": "# Alpha Title\n\nBODY-ONE\n",
        },
    )
    ai_file(root / "docs" / "ai_usage", "M1.md", "| Tool | Use |\n|---|---|\n| aaa | bbb |\n")
    (root / "docs" / "ROLES.md").write_text("| Role | Name |\n|---|---|\n| Lead | Sam |\n", encoding="utf-8")

    md = build_markdown(root, TODAY, None)

    assert md.startswith("# AegisMed-4M")
    assert "\n\nSWE015 Introduction to LLMs\n\n" in md
    assert "\n\n2026-12-03\n\n" in md
    contents = [
        "- [Alpha Title](#alpha-title)",
        "- [Second Part](#second-part)",
        "- [Beta 1.2 Part](#beta-12-part)",
        "- [Appendix A — AI usage](#appendix-a--ai-usage)",
        "- [Appendix B — Team roles](#appendix-b--team-roles)",
    ]
    assert md.index("## Contents") < md.index(contents[0])
    positions = [md.index(line) for line in contents]
    assert positions == sorted(positions)
    assert "(#deep)" not in md and "(#aegismed-4m)" not in md
    order = ["## Contents", "BODY-ONE", "BODY-TWO", "# Appendix A — AI usage", "| aaa | bbb |"]
    order += ["# Appendix B — Team roles", "| Lead | Sam |"]
    spots = [md.index(marker, md.index("## Contents") + 12) for marker in order[1:]]
    assert spots == sorted(spots)
    assert md.index("BODY-ONE") > md.index(contents[-1])


def test_contents_link_of_a_repeated_heading_opens_that_heading(tmp_path):
    """A second identical heading gets a -2 id and its contents link points at it, not at the first."""
    root = make_repo(
        tmp_path,
        {
            "01_a.md": "# Part A\n\n## References\n\nREF-A\n",
            "02_b.md": "# Part B\n\n## References\n\nREF-B\n",
            "03_c.md": "# AegisMed-4M\n\nSAME-AS-TITLE\n",
        },
    )

    md = build_markdown(root, TODAY, None)
    page = build_report.html_page(md, "t")

    assert re.findall(r"- \[References\]\(#([^)]+)\)", md) == ["references", "references-2"]
    assert "- [AegisMed-4M](#aegismed-4m-2)" in md
    assert re.search(r'id="references-2">References</h2>\s*<p>REF-B</p>', page)
    assert re.search(r'id="aegismed-4m-2">AegisMed-4M</h1>\s*<p>SAME-AS-TITLE</p>', page)
    ids = re.findall(r' id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'href="#([^"]+)"', page)) <= set(ids)


def test_build_markdown_appendices_fall_back_to_notices(tmp_path):
    md = build_markdown(make_repo(tmp_path), TODAY, None)
    assert NO_ROWS in md
    assert "No roles table found in docs/ROLES.md." in md


def test_build_markdown_roles_appendix_prefers_local_names_file(tmp_path):
    """docs/ROLES.local.md holds the members' names and wins over docs/ROLES.md when it exists."""
    root = make_repo(tmp_path)
    docs = root / "docs"
    (docs / "ROLES.md").write_text("| Member | GitHub |\n|---|---|\n| M1 | x |\n", encoding="utf-8")
    (docs / "ROLES.local.md").write_text("| Member | Name |\n|---|---|\n| M1 | Sam |\n", encoding="utf-8")

    md = build_markdown(root, TODAY, None)

    assert "| M1 | Sam |" in md
    assert "| M1 | x |" not in md


def test_roles_names_file_is_git_ignored():
    """The names file never reaches the public repository."""
    assert "docs/ROLES.local.md" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


# ---------- title page ----------

REPO_URL = "https://github.com/afel6/aegismed-4m"
FRONT_OK = {"Group No": "G-7", "Team name": "Test Team", "Topic": "Sepsis", "Video": "https://v.test/w"}
ROLES_HEAD = "| Member | Name | Student ID |\n|---|---|---|\n"
ROLES_OK = ROLES_HEAD + "| M1 | Ada Test | S-001 |\n| M2 | Bo Test | S-002 |\n"
ROLES_PUBLIC = "| Member | GitHub |\n|---|---|\n| M1 | x |\n| M2 | y |\n"
NOT_SET = "<strong>not set</strong>"
LABEL_COUNT = 6  # one strong label per field
FINAL_PREFIX = "build_report: final build stopped, title page items not set: "
NOT_SET_LINE = "Title page items not set: "
TRICKY_VALUES = [
    "*a*", "**b**", "_x_", "`c`", "[t](https://e.test)", "![i](https://e.test/i.png)",
    "<b>bold</b>", "A & B", "&amp;", "a|b", "x\\",
]  # fmt: skip


def front_text(values: dict[str, str]) -> str:
    return "".join(f"{key}: {value}\n" for key, value in values.items())


def write_docs(root: Path, front: str | None = None, local: str | None = None, public: str | None = None):
    docs = root / "docs"
    for name, text in (("FRONT.local.md", front), ("ROLES.local.md", local), ("ROLES.md", public)):
        if text is not None:
            (docs / name).write_text(text, encoding="utf-8")
    return root


def complete_repo(root: Path, front: dict[str, str] | None = None, local: str | None = ROLES_OK) -> Path:
    return write_docs(make_repo(root), front_text(front or FRONT_OK), local, ROLES_PUBLIC)


def title_of(md: str) -> str:
    """The HTML of everything before the Contents heading."""
    return build_report.html_page(md, "t").split('<h2 id="contents">')[0]


def video_link(title: str) -> tuple[str, str]:
    found = re.search(r'<p><strong>Video:</strong> <a href="([^"]*)">(.*?)</a></p>', title, re.DOTALL)
    assert found, title
    return found.group(1), found.group(2)


def members_of(title: str) -> list[str]:
    return re.findall(r"<li>(.*?)</li>", title)


def test_title_page_sits_between_date_and_contents_without_headings(tmp_path):
    root = complete_repo(tmp_path)
    md = build_markdown(root, TODAY, None)
    order = ["2026-12-03", "**Group No:**", "**Team name:**", "**Topic:**", "**Team members:**"]
    order += ["- M1 — Ada Test (S\\-001)", "- M2 — Bo Test (S\\-002)", "**Repository:**", "**Video:**"]
    order += ["## Contents"]
    spots = [md.index(marker) for marker in order]
    assert spots == sorted(spots) and len(set(spots)) == len(spots)
    block = md[md.index("2026-12-03") : md.index("## Contents")]
    assert not [line for line in block.splitlines() if line.startswith("#")]
    assert md.index("## Contents") < md.index("- [Intro](#intro)")


@pytest.mark.parametrize(
    ("line", "label"),
    [
        ("group no: G1", "Group No"),
        ("Group No : G1", "Group No"),
        (" Group No: G1", "Group No"),
        ("\ufeffGroup No: G1", "Group No"),
        ("Group No - G1", "Group No"),
        ("Video - https://v.test/x", "Video"),
    ],
    ids=["case", "space-before-colon", "leading-space", "bom", "no-colon", "dash-video"],
)
def test_front_keys_must_match_exactly(tmp_path, line, label):
    root = write_docs(make_repo(tmp_path), front=line + "\n")
    title = title_of(build_markdown(root, TODAY, None))
    assert f"<p><strong>{label}:</strong> {NOT_SET}</p>" in title


def test_front_splits_at_first_colon_later_duplicate_wins_and_trims(tmp_path):
    front = "Group No:    G1   \nTeam name: Old\nTeam name: New\nTopic: a: b\nVideo: https://v.test/a:b\nx\n"
    title = title_of(build_markdown(write_docs(make_repo(tmp_path), front=front), TODAY, None))
    assert "<p><strong>Group No:</strong> G1</p>" in title
    assert "<p><strong>Team name:</strong> New</p>" in title
    assert "<p><strong>Topic:</strong> a: b</p>" in title
    assert video_link(title) == ("https://v.test/a:b", "https://v.test/a:b")


def test_members_keep_table_order_and_match_columns_by_header(tmp_path):
    local = "| Student ID | GitHub | Name | Member |\n|---|---|---|---|\n"
    local += "| S-2 | g | Bo Test | M2 |\n| S-10 | g | Cy Test | M10 |\n| S-1 | g | Ada Test | M1 |\n"
    title = title_of(build_markdown(write_docs(make_repo(tmp_path), local=local), TODAY, None))
    assert members_of(title) == ["M2 — Bo Test (S-2)", "M10 — Cy Test (S-10)", "M1 — Ada Test (S-1)"]


@pytest.mark.parametrize(
    ("local", "public", "expected"),
    [
        (None, ROLES_PUBLIC, ["M1 — <strong>names not set</strong>", "M2 — <strong>names not set</strong>"]),
        (None, None, ["<strong>names not set</strong>"]),
        ("| Name | Student ID |\n|---|---|\n| Ada Test | S-1 |\n", None, ["<strong>names not set</strong>"]),
        ("| Member | Name |\n|---|---|\n", None, ["<strong>names not set</strong>"]),
        ("only prose\n", None, ["<strong>names not set</strong>"]),
        (ROLES_HEAD + "| M1 | Ada Test |\n", None, ["M1 — <strong>names not set</strong>"]),
        ("| Member | Name |\n|---|---|\n| M1 | Ada Test |\n", None, ["M1 — <strong>names not set</strong>"]),
        (ROLES_HEAD + "| M1 | Ada Test |\n| M2 | Bo Test | S-2 |\n", None,
         ["M1 — <strong>names not set</strong>", "M2 — Bo Test (S-2)"]),
    ],
    ids=["public-only", "no-file", "no-member", "header-only", "no-table", "short-row", "no-id", "mixed"],
)  # fmt: skip
def test_members_fall_back_to_names_not_set(tmp_path, local, public, expected):
    root = write_docs(make_repo(tmp_path), local=local, public=public)
    title = title_of(build_markdown(root, TODAY, None))
    assert members_of(title) == expected


def test_local_roles_file_wins_for_the_title_page(tmp_path):
    public = ROLES_HEAD + "| M1 | Public Name | S-9 |\n"
    local = ROLES_HEAD + "| M1 | Ada Test | S-1 |\n"
    title = title_of(build_markdown(write_docs(make_repo(tmp_path), local=local, public=public), TODAY, None))
    assert members_of(title) == ["M1 — Ada Test (S-1)"]


def assert_literal_title(title: str) -> None:
    assert not [tag for tag in ("<em>", "<code>", "<img", "<b>") if tag in title]
    assert title.count("<a ") == 2  # repository and video only
    assert title.count("<strong>") == LABEL_COUNT


@pytest.mark.parametrize("raw", TRICKY_VALUES)
def test_topic_text_comes_out_literally(tmp_path, raw):
    root = complete_repo(tmp_path, {**FRONT_OK, "Topic": raw})
    title = title_of(build_markdown(root, TODAY, None))
    shown = re.search(r"<p><strong>Topic:</strong> (.*?)</p>", title, re.DOTALL)
    assert shown and "<" not in shown.group(1)
    assert unescape(shown.group(1)) == raw
    assert_literal_title(title)


@pytest.mark.parametrize("raw", TRICKY_VALUES)
def test_member_name_comes_out_literally(tmp_path, raw):
    local = ROLES_HEAD + f"| M1 | {raw.replace('|', chr(92) + '|')} | S-001 |\n"
    title = title_of(build_markdown(complete_repo(tmp_path, local=local), TODAY, None))
    assert len(members_of(title)) == 1
    shown = re.search(r"<li>M1 — (.*?) \(S-001\)</li>", title, re.DOTALL)
    assert shown and "<" not in shown.group(1)
    assert unescape(shown.group(1)) == raw
    assert_literal_title(title)


def test_markdown_escapes_every_punctuation_mark_and_nul(tmp_path):
    root = complete_repo(tmp_path, {**FRONT_OK, "Topic": "a*b_c"})
    assert "**Topic:** a\\*b\\_c" in build_markdown(root, TODAY, None)
    root = complete_repo(tmp_path / "zero", {**FRONT_OK, "Topic": "a\x00b"})
    assert "**Topic:** a\ufffdb" in build_markdown(root, TODAY, None)


@pytest.mark.parametrize(
    "value",
    ["http://v.test/x", "HTTPS://v.test/x", "javascript:alert(1)", "https://", "https:/v.test",
     "www.v.test/x", "https://v.test/a b", "https://v.test/a\x01b", "not set", ""],
    ids=["http", "upper", "js", "no-host", "one-slash", "no-scheme", "space", "control", "marker", "empty"],
)  # fmt: skip
def test_video_that_is_not_an_https_url_is_not_set(tmp_path, value):
    root = complete_repo(tmp_path, {**FRONT_OK, "Video": value})
    assert f"<p><strong>Video:</strong> {NOT_SET}</p>" in title_of(build_markdown(root, TODAY, None))


def test_video_url_with_awkward_characters_links_to_the_exact_url(tmp_path):
    url = "https://v.test/w?a=1&b=_c_(2)*"
    root = complete_repo(tmp_path, {**FRONT_OK, "Video": url})
    href, text = video_link(title_of(build_markdown(root, TODAY, None)))
    assert unescape(href) == url and unescape(text) == url


def test_repository_link_is_fixed(tmp_path):
    title = title_of(build_markdown(make_repo(tmp_path), TODAY, None))
    assert f'<p><strong>Repository:</strong> <a href="{REPO_URL}">{REPO_URL}</a></p>' in title


def front_without(key: str) -> dict[str, str]:
    return {k: v for k, v in FRONT_OK.items() if k != key}


FINAL_CASES = [
    (None, ROLES_OK, "Group No, Team name, Topic, Video"),
    (front_without("Group No"), ROLES_OK, "Group No"),
    (front_without("Team name"), ROLES_OK, "Team name"),
    (front_without("Topic"), ROLES_OK, "Topic"),
    (front_without("Video"), ROLES_OK, "Video"),
    ({**FRONT_OK, "Topic": "   "}, ROLES_OK, "Topic"),
    ({**FRONT_OK, "Team name": "not set"}, ROLES_OK, "Team name"),
    ({**FRONT_OK, "Video": "http://v.test/x"}, ROLES_OK, "Video (needs an https:// URL)"),
    (FRONT_OK, None, "M1 name, M1 student ID, M2 name, M2 student ID"),
    (FRONT_OK, ROLES_HEAD + "| M1 |  | S-001 |\n| M2 | Bo Test | S-002 |\n", "M1 name"),
    (FRONT_OK, ROLES_HEAD + "| M1 | Ada Test | S-001 |\n| M2 | Bo Test |  |\n", "M2 student ID"),
    (FRONT_OK, "| Member |\n|---|\n", "team members"),
]
FINAL_IDS = ["no-front", "no-group", "no-team", "no-topic", "no-video", "blank-topic", "marker", "http-video",
             "public-roles-only", "empty-name", "empty-id", "no-members"]  # fmt: skip


@pytest.mark.parametrize(("front", "local", "items"), FINAL_CASES, ids=FINAL_IDS)
def test_final_build_stops_when_an_item_is_not_set(tmp_path, capsys, front, local, items):
    root = write_docs(make_repo(tmp_path), None if front is None else front_text(front), local, ROLES_PUBLIC)
    assert call_main(root, "--final", "--skip-pdf") == 1
    assert capsys.readouterr().err == FINAL_PREFIX + items + "\n"
    assert not (root / "docs" / "report" / "REPORT.md").exists()
    assert not (root / "docs" / "report" / "REPORT.html").exists()


def test_final_build_that_stops_never_runs_edge(tmp_path):
    root = write_docs(make_repo(tmp_path), None, ROLES_OK, ROLES_PUBLIC)

    def run(cmd, **kwargs):
        raise AssertionError("Edge must not run when the final build stops")

    assert call_main(root, "--final", which=which_edge, run=run) == 1


@pytest.mark.parametrize("flags", [("--final", "--skip-pdf"), ("--skip-pdf",)], ids=["final", "default"])
def test_build_with_everything_set_writes_the_report_and_lists_nothing(tmp_path, capsys, flags):
    root = complete_repo(tmp_path)
    assert call_main(root, *flags) == 0
    captured = capsys.readouterr()
    assert captured.err == "" and NOT_SET_LINE not in captured.out
    assert (root / "docs" / "report" / "REPORT.md").is_file()
    assert (root / "docs" / "report" / "REPORT.html").is_file()


def test_default_build_lists_not_set_items_on_stdout_only(tmp_path, capsys):
    assert call_main(make_repo(tmp_path), "--skip-pdf") == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = [line for line in captured.out.splitlines() if line.startswith("Title page items not set:")]
    assert lines == [NOT_SET_LINE + "Group No, Team name, Topic, Video, team members"]


def test_default_build_lists_only_the_missing_items_in_order(tmp_path, capsys):
    local = ROLES_HEAD + "| M1 | Ada Test |  |\n| M2 |  | S-002 |\n"
    root = complete_repo(tmp_path, {**FRONT_OK, "Video": "http://v.test/x"}, local)
    assert call_main(root, "--skip-pdf") == 0
    out = capsys.readouterr().out.splitlines()
    assert NOT_SET_LINE + "Video (needs an https:// URL), M1 student ID, M2 name" in out
    assert (root / "docs" / "report" / "REPORT.md").is_file()


def test_main_front_file_that_is_a_directory_returns_1_with_one_line(tmp_path, capsys):
    root = make_repo(tmp_path)
    (root / "docs" / "FRONT.local.md").mkdir()
    assert call_main(root, "--skip-pdf") == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert err.startswith("build_report: cannot read docs/FRONT.local.md (")
    assert "Traceback" not in err


def test_main_non_utf8_front_file_returns_1_with_one_line(tmp_path, capsys):
    root = make_repo(tmp_path)
    (root / "docs" / "FRONT.local.md").write_bytes(b"Topic: caf\xe9\n")
    assert call_main(root, "--skip-pdf") == 1
    assert capsys.readouterr().err == "build_report: cannot read docs/FRONT.local.md (not UTF-8 text)\n"


def test_front_names_file_is_git_ignored():
    assert "docs/FRONT.local.md" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


# ---------- html_page ----------


def test_html_page_skeleton():
    page = build_report.html_page("# Hi\n\ntext\n", "A <b> title")
    assert page.startswith("<!DOCTYPE html>")
    for part in ('<html lang="en">', '<meta charset="utf-8">', "<style>", "@page"):
        assert part in page
    assert "<title>A &lt;b&gt; title</title>" in page
    assert '<h1 id="hi">Hi</h1>' in page


def _style_rules(page: str) -> dict[str, str]:
    """Each selector of the page's style sheet to the declarations of every rule that names it."""
    style = page.split("<style>", 1)[1].split("</style>", 1)[0]
    rules: dict[str, str] = {}
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", style):
        for selector in selectors.split(","):
            rules[selector.strip()] = rules.get(selector.strip(), "") + body
    return rules


def test_html_page_wraps_long_cell_text_but_not_headers():
    """A cell token longer than LONG_TOKEN_CHARS may break anywhere so a wide table stays on the printed
    page; shorter cell words and numbers, and header words, are never cut."""
    rules = _style_rules(build_report.html_page("| a | b |\n|---|---|\n| x | y |\n", "T"))
    assert re.search(r"overflow-wrap:\s*break-word", rules["td"])
    assert "anywhere" not in rules["td"]
    assert re.search(r"overflow-wrap:\s*normal", rules["th"])
    assert "anywhere" not in rules["th"]
    assert re.search(r"overflow-wrap:\s*anywhere", rules[".long-token"])


def _cell_page(*cells: str) -> str:
    """The page for a one-column table whose body rows hold the given cells."""
    rows = "".join(f"| {cell} |\n" for cell in cells)
    return build_report.html_page(f"| h |\n|---|\n{rows}", "T")


def test_html_page_marks_long_cell_path_but_not_short_words():
    path = LONG_PATH
    page = _cell_page(path, "Readmission 2021123456")
    assert f'<td><span class="long-token">{path}</span></td>' in page
    assert "<td>Readmission 2021123456</td>" in page


@pytest.mark.parametrize(
    ("token", "marked"),
    [
        ("x" * build_report.LONG_TOKEN_CHARS, False),
        ("y" * (build_report.LONG_TOKEN_CHARS + 1), True),
        ("a&" + "b" * (build_report.LONG_TOKEN_CHARS - 2), False),
    ],
    ids=["exact-length", "one-over", "ampersand-counts-one"],
)
def test_html_page_marks_cell_token_by_printed_length(token, marked):
    page = _cell_page(token)
    assert ('<td><span class="long-token">' in page) is marked


def test_html_page_marks_long_code_token_inside_code_element():
    page = _cell_page("`eval/results/vision_accuracy.json`")
    assert '<td><code><span class="long-token">eval/results/vision_accuracy.json</span></code></td>' in page


def test_html_page_leaves_long_header_and_paragraph_unmarked():
    path = LONG_PATH
    page = build_report.html_page(f"{path}\n\n| {path} |\n|---|\n| x |\n", "T")
    assert "long-token" not in page.split("</style>", 1)[1]


# ---------- find_edge ----------


def test_find_edge_prefers_which_result(tmp_path):
    candidate = tmp_path / "msedge.exe"
    candidate.write_text("x", encoding="utf-8")
    seen = []

    def which(name):
        seen.append(name)
        return "C:/found/msedge.exe"

    assert find_edge(which, [str(candidate)]) == "C:/found/msedge.exe"
    assert seen == ["msedge"]


def test_find_edge_falls_back_to_first_existing_candidate(tmp_path):
    first = tmp_path / "a" / "msedge.exe"
    second = tmp_path / "b.exe"
    third = tmp_path / "c.exe"
    for path in (second, third):
        path.write_text("x", encoding="utf-8")
    assert find_edge(NO_EDGE, [str(first), str(second), str(third)]) == str(second)


def test_find_edge_none_when_nothing(tmp_path):
    assert find_edge(NO_EDGE, [str(tmp_path / "missing.exe")]) is None


# ---------- print_pdf ----------


def test_print_pdf_runs_headless_edge_and_reports_written_pdf(tmp_path):
    html, pdf = tmp_path / "REPORT.html", tmp_path / "REPORT.pdf"
    html.write_text("<p>x</p>", encoding="utf-8")
    run = pdf_writer(b"%PDF-1.4")
    assert print_pdf("edge.exe", html, pdf, run=run) is True
    cmd, kwargs = run.calls[0]
    assert cmd[0] == "edge.exe"
    assert "--headless" in cmd
    assert f"--print-to-pdf={pdf.resolve()}" in cmd
    assert cmd[-1] == html.resolve().as_uri() and cmd[-1].startswith("file:")
    assert any(a.startswith("--user-data-dir=") for a in cmd)
    assert kwargs["timeout"] == 120 and kwargs["capture_output"] is True


@pytest.mark.parametrize("content", [None, b""], ids=["nothing-written", "empty-file"])
def test_print_pdf_false_without_nonempty_pdf_even_when_exit_zero(tmp_path, content):
    html, pdf = tmp_path / "REPORT.html", tmp_path / "REPORT.pdf"
    html.write_text("x", encoding="utf-8")
    pdf.write_bytes(b"stale pdf from an older build")
    run = run_ok if content is None else pdf_writer(content)
    assert print_pdf("edge.exe", html, pdf, run=run, wait_s=0) is False
    assert not pdf.exists() or pdf.stat().st_size == 0


def test_print_pdf_waits_for_a_pdf_written_after_edge_returns(tmp_path):
    # Edge's launcher can exit before its browser process has written the file.
    html, pdf = tmp_path / "REPORT.html", tmp_path / "REPORT.pdf"
    html.write_text("x", encoding="utf-8")
    naps = []

    def sleep(seconds):
        naps.append(seconds)
        if len(naps) == 2:
            pdf.write_bytes(b"%PDF-1.4")

    assert print_pdf("edge.exe", html, pdf, run=run_ok, sleep=sleep) is True
    assert len(naps) >= 2


@pytest.mark.parametrize("error", [TIMEOUT, OSError("no edge")], ids=["timeout", "oserror"])
def test_print_pdf_false_on_run_errors(tmp_path, error):
    html, pdf = tmp_path / "REPORT.html", tmp_path / "REPORT.pdf"
    html.write_text("x", encoding="utf-8")

    def run(cmd, **kwargs):
        raise error

    assert print_pdf("edge.exe", html, pdf, run=run) is False


# ---------- main ----------


def call_main(root: Path, *extra: str, which=NO_EDGE, run=run_ok, edge_paths=()):
    return main(
        ["--root", str(root), *extra], today=TODAY, which=which, run=run, edge_paths=edge_paths, pdf_wait_s=0
    )


def test_main_missing_sections_dir_returns_1_with_one_line(tmp_path, capsys):
    assert call_main(tmp_path) == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert err.startswith("build_report: cannot read docs/report/sections (")
    assert "Traceback" not in err


def test_main_unwritable_output_returns_1_with_one_line(tmp_path, capsys):
    root = make_repo(tmp_path)
    (root / "docs" / "report" / "REPORT.md").mkdir()
    assert call_main(root) == 1
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1
    assert err.startswith("build_report: cannot write the report (")
    assert "Traceback" not in err


def test_main_non_utf8_section_returns_1_with_one_line(tmp_path, capsys):
    root = make_repo(tmp_path)
    (root / "docs" / "report" / "sections" / "99_cp1252.md").write_bytes(b"score \x97 0.5\n")
    assert call_main(root) == 1
    err = capsys.readouterr().err
    assert err == "build_report: cannot read the report (a file is not UTF-8 text)\n"


def test_main_without_edge_writes_md_and_html_and_skips_pdf(tmp_path, capsys):
    root = make_repo(tmp_path)
    assert call_main(root) == 0
    assert "PDF skipped: Microsoft Edge not found." in capsys.readouterr().out
    report = root / "docs" / "report"
    assert "# AegisMed-4M" in (report / "REPORT.md").read_text(encoding="utf-8")
    html = (report / "REPORT.html").read_text(encoding="utf-8")
    assert "<title>AegisMed-4M report</title>" in html


def test_main_edge_failure_returns_1(tmp_path, capsys):
    root = make_repo(tmp_path)
    assert call_main(root, which=which_edge) == 1
    assert capsys.readouterr().err.strip() == "build_report: Edge did not write docs/report/REPORT.pdf"


def test_main_edge_success_reports_pdf_size(tmp_path, capsys):
    root = make_repo(tmp_path)
    assert call_main(root, which=which_edge, run=pdf_writer(b"%PDF-1234")) == 0
    assert "Wrote docs/report/REPORT.pdf (9 bytes)" in capsys.readouterr().out
    assert (root / "docs" / "report" / "REPORT.pdf").read_bytes() == b"%PDF-1234"


def test_main_lists_numbers_missing_from_results_and_still_returns_0(tmp_path, capsys):
    root = make_repo(tmp_path, {"01_x.md": "# Title\n\nscore 0.95\n\nknown 0.5\n"})
    results = root / "eval" / "results"
    results.mkdir(parents=True)
    (results / "m.json").write_text(json.dumps({"auroc": 0.5}), encoding="utf-8")
    assert call_main(root, "--skip-pdf") == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Numbers not found in eval/results: 1" in lines
    assert "  01_x.md:3: 0.95" in lines
    assert not any("0.5" in line and "01_x.md:5" in line for line in lines)


def test_main_skip_pdf_never_runs_edge(tmp_path):
    root = make_repo(tmp_path)

    def run(cmd, **kwargs):
        raise AssertionError("Edge must not run with --skip-pdf")

    assert call_main(root, "--skip-pdf", which=which_edge, run=run) == 0
    assert not (root / "docs" / "report" / "REPORT.pdf").exists()
    assert (root / "docs" / "report" / "REPORT.md").is_file()


def test_script_runs_standalone(tmp_path):
    root = make_repo(tmp_path)
    done = subprocess.run(
        [sys.executable, "scripts/build_report.py", "--root", str(root), "--skip-pdf"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert (root / "docs" / "report" / "REPORT.md").is_file()
