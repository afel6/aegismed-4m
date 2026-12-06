"""Tests for the report build script: section order, appendices, diagrams, PDF and exit codes."""

import json
import re
import subprocess
import sys
from datetime import date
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
