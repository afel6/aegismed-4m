"""Assemble the report sections into REPORT.md, REPORT.html and REPORT.pdf.

    python scripts/build_report.py [--root PATH] [--skip-pdf] [--final]

The sections in docs/report/sections are joined with a title page, a contents list and the team
roles appendix. Every table of roles (a header with the columns Member and GitHub, no Name) gets a Name
column after Member, the appendix also a Student ID column; the names and IDs come from
docs/ROLES.local.md (git-ignored) when it exists, the table rows always from docs/ROLES.md.

Mermaid diagrams become images when the Mermaid CLI (mmdc) is installed.
The HTML page is printed to PDF with Microsoft Edge in headless mode.
Numbers in the sections that are not found in eval/results are listed as warnings.

The title page takes the group number, team name, topic and video link from docs/FRONT.local.md
(git-ignored), one `Key: value` line each with the keys `Group No`, `Team name`, `Topic` and
`Video` written exactly so, the video an https:// URL. Each member's name and student ID come from
the `Member`, `Name` and `Student ID` columns of the roles table (docs/ROLES.local.md, git-ignored,
when it exists, else docs/ROLES.md). An item that is missing prints as "not set" and is listed in
one warning line; with --final the build stops instead and writes nothing.

Exit codes:
    0  the report was written (the PDF was written, skipped by the flag, or Edge is not installed).
    1  the sections or docs/FRONT.local.md cannot be read, --final finds a title-page item not set,
       the output cannot be written, or Edge is installed but wrote no PDF.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Iterable
from datetime import date
from html import escape, unescape
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a file, only scripts/ is on the import path
    sys.path.insert(0, str(ROOT))

from scripts.report_md import _row_cells, _starts_table, headings, parse_table, to_html, unique_slugs  # noqa: E402
from scripts.report_numbers import check_sections  # noqa: E402

EDGE_TIMEOUT_S = 120
MMDC_TIMEOUT_S = 120
PDF_POLL_S = 0.5
EDGE_RELATIVE = Path("Microsoft") / "Edge" / "Application" / "msedge.exe"
EDGE_PATHS: tuple[str, ...] = (
    str(Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / EDGE_RELATIVE),
    str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / EDGE_RELATIVE),
)

REPORT_TITLE = "AegisMed-4M"
COURSE_LINE = "SWE015 Introduction to LLMs"
HTML_TITLE = "AegisMed-4M report"
APPENDIX_B = "Appendix B — Team roles"
NO_AI_ROWS = "No AI usage rows recorded."
NO_ROLES = "No roles table found in docs/ROLES.md."
NOTE_NO_MMDC = "*Diagram not rendered: Mermaid CLI (mmdc) not found.*"
NOTE_MMDC_FAILED = "*Diagram not rendered: Mermaid CLI (mmdc) failed.*"
CONTENTS_HEADING = "Contents"
CONTENTS_LEVELS = (1, 2)
REPO_URL = "https://github.com/afel6/aegismed-4m"
FRONT_FILE = "FRONT.local.md"
FRONT_KEYS = ("Group No", "Team name", "Topic", "Video")
TEXT_KEYS = FRONT_KEYS[:3]
HTTPS_PREFIX = "https://"
NOT_SET = "not set"
NOT_SET_MARK = f"**{NOT_SET}**"
NAMES_NOT_SET_MARK = "**names not set**"
CONTROL_CATEGORY = "Cc"
REPLACEMENT_CHARACTER = chr(0xFFFD)  # stands for a NUL, as CommonMark asks
MEMBER_COLUMN = "Member"
GITHUB_COLUMN = "GitHub"
NAME_COLUMN = "Name"
ID_COLUMN = "Student ID"
MD_PUNCTUATION = re.compile(r"[!-/:-@\[-`{-~]")
MERMAID_BLOCK = re.compile(r"^```mermaid[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)

# A table-cell token longer than this many printed characters (a path, a long decimal) may break anywhere,
# so a wide table fits the printed page; shorter words and numbers stay whole. The limit counts characters,
# not printed width, so a table with many columns of tokens just under it can still be too wide.
LONG_TOKEN_CHARS = 14
BODY_CELL = re.compile(r"<td>.*?</td>", re.DOTALL)
HTML_TAG = re.compile(r"(<[^>]+>)")
TOKEN = re.compile(r"\S+")

PAGE_STYLE = """
@page { margin: 18mm; }
body { font-family: Georgia, "Times New Roman", serif; line-height: 1.5; max-width: 820px; margin: 0 auto;
  padding: 0 12px; color: #111; }
h1, h2, h3, h4 { font-family: "Segoe UI", Arial, sans-serif; }
h1 { page-break-before: always; }
h1:first-of-type { page-break-before: avoid; }
table { border-collapse: collapse; margin: 12px 0; width: 100%; font-size: 0.85em; }
th, td { border: 1px solid #888; padding: 3px 5px; text-align: left; vertical-align: top; }
td { overflow-wrap: break-word; }
th { overflow-wrap: normal; }
.long-token { overflow-wrap: anywhere; }
a { overflow-wrap: anywhere; }
code { background: #f1f1f1; padding: 1px 4px; border-radius: 3px; }
pre { background: #f1f1f1; padding: 8px; white-space: pre-wrap; word-wrap: break-word; }
pre code { background: none; padding: 0; }
img { max-width: 100%; max-height: 240mm; }
tr, img, pre { break-inside: avoid; page-break-inside: avoid; }
h1, h2, h3, h4 { break-after: avoid; page-break-after: avoid; }
"""


def _reason(exc: OSError) -> str:
    return exc.strerror or exc.__class__.__name__


def _natural_key(path: Path) -> tuple[int | str, ...]:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path.name))


def section_files(sections_dir: Path) -> list[Path]:
    """The `*.md` files of the folder in natural order (`02_` before `10_`)."""
    if not sections_dir.is_dir():
        raise FileNotFoundError(2, "No such directory", str(sections_dir))
    return sorted(sections_dir.glob("*.md"), key=_natural_key)


def _md_table(rows: list[list[str]]) -> str:
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    separator = "|" + "|".join("---" for _ in rows[0]) + "|"
    return "\n".join([line(rows[0]), separator, *(line(r) for r in rows[1:])])


def ai_usage_table(ai_dir: Path) -> str:
    """One table from the `M*.md` files of the folder: the first header, every body row."""
    header: list[str] | None = None
    body: list[list[str]] = []
    for path in sorted(ai_dir.glob("M*.md"), key=_natural_key):
        table = parse_table(path.read_text(encoding="utf-8"))
        if not table:
            continue
        header = header or table[0]
        body.extend(table[1:])
    if header is None or not body:
        return NO_AI_ROWS
    return _md_table([header, *body])


def roles_file(docs: Path) -> Path:
    """docs/ROLES.local.md (git-ignored: the names and student IDs) when it exists, else docs/ROLES.md."""
    local = docs / "ROLES.local.md"
    return local if local.is_file() else docs / "ROLES.md"


def roles_table(roles_path: Path) -> str:
    """The first table of the roles file as a Markdown table (the report uses the tracked docs/ROLES.md)."""
    try:
        text = roles_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return NO_ROLES
    table = parse_table(text)
    return _md_table(table) if table else NO_ROLES


def front_fields(path: Path) -> dict[str, str]:
    """The `Key: value` lines of the title-page file whose key is one of FRONT_KEYS; {} without the file.

    The line is split at its first colon and the key compared exactly; the value loses its surrounding
    whitespace; when a key comes twice the later line wins.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    pairs = (line.partition(":") for line in text.splitlines())
    return {key: value.strip() for key, colon, value in pairs if colon and key in FRONT_KEYS}


def team_members(roles_path: Path) -> list[tuple[str, ...]]:
    """(member, name, student ID) for each row of the roles table, in table order; a missing cell is empty."""
    try:
        table = parse_table(roles_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not table or "Member" not in table[0]:
        return []
    columns = [table[0].index(c) if c in table[0] else None for c in ("Member", "Name", "Student ID")]
    return [tuple(row[i] if i is not None and i < len(row) else "" for i in columns) for row in table[1:]]


def people_by_member(roles_path: Path) -> dict[str, tuple[str, str]]:
    """{member: (name, student ID)} from the roles file; {} without it."""
    return {member: (name, student_id) for member, name, student_id in team_members(roles_path)}


def _escape_md(value: str) -> str:
    """The value as Markdown text that prints as written: each ASCII punctuation mark backslash-escaped."""
    return MD_PUNCTUATION.sub(r"\\\g<0>", value.replace("\0", REPLACEMENT_CHARACTER))


def _is_set(value: str) -> bool:
    return value not in ("", NOT_SET)


def _is_https_url(value: str) -> bool:
    """True for a URL that starts with exactly https://, names a host and has no whitespace or control."""
    if not value.startswith(HTTPS_PREFIX):
        return False
    if any(c.isspace() or unicodedata.category(c) == CONTROL_CATEGORY for c in value):
        return False
    try:
        return bool(urlsplit(value).hostname)
    except ValueError:
        return False


def _link(url: str) -> str:
    escaped = _escape_md(url)
    return f"[{escaped}]({escaped})"


def _member_line(member: tuple[str, ...]) -> tuple[str, list[str]]:
    """The member's list line and the items of it that are not set."""
    code, name, student_id = member
    items = (("name", name), ("student ID", student_id))
    gaps = [f"{code} {item}" for item, value in items if not _is_set(value)]
    shown = NAMES_NOT_SET_MARK if gaps else f"{_escape_md(name)} ({_escape_md(student_id)})"
    return f"- {_escape_md(code)} — {shown}", gaps


def _member_index(header: list[str]) -> int | None:
    """The column of Member when the header is that of a role table, else None."""
    is_role = MEMBER_COLUMN in header and GITHUB_COLUMN in header and NAME_COLUMN not in header
    return header.index(MEMBER_COLUMN) if is_role else None


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _person_cell(person: tuple[str, str] | None, column: str) -> str:
    value = "" if person is None else person[column == ID_COLUMN]
    return _escape_md(value) if _is_set(value) else NOT_SET_MARK


def _with_cells(cells: list[str], at: int, new: list[str]) -> str:
    """The row with the new Markdown cells after column `at`; the old cells get their pipes escaped."""
    old = [c.replace("|", "\\|") for c in cells]
    return _row([*old[: at + 1], *new, *old[at + 1 :]])


def _named_row(line: str, at: int, people: dict[str, tuple[str, str]], columns: tuple[str, ...]) -> str:
    cells = _row_cells(line)
    person = people.get(cells[at]) if at < len(cells) else None
    return _with_cells(cells, at, [_person_cell(person, c) for c in columns])


def _named_table(
    lines: list[str], i: int, at: int, people: dict[str, tuple[str, str]], columns: tuple[str, ...]
) -> tuple[list[str], int]:
    """The role table starting at line i with the columns added, and the index after its last row."""
    header = _with_cells(_row_cells(lines[i]), at, list(columns))
    separator = _with_cells(_row_cells(lines[i + 1]), at, ["---"] * len(columns))
    end = i + 2
    while end < len(lines) and lines[end].strip() and "|" in lines[end]:
        end += 1
    body = [_named_row(line, at, people, columns) for line in lines[i + 2 : end]]
    return [header, separator, *body], end


def with_names(markdown: str, people: dict[str, tuple[str, str]], columns: tuple[str, ...]) -> str:
    """The text with the columns (Name, Student ID) added after Member in each role table.

    A role table has the header cells Member and GitHub and no Name. A member that is not in `people`
    or has no value prints as not set. Every other line stays as it was.
    """
    lines = markdown.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        at = _member_index(_row_cells(lines[i])) if _starts_table(lines, i) else None
        if at is None:
            out.append(lines[i])
            i += 1
            continue
        table, i = _named_table(lines, i, at, people, columns)
        out.extend(table)
    return "\n".join(out)


def title_page(fields: dict[str, str], members: list[tuple[str, ...]]) -> tuple[str, list[str]]:
    """The title-page Markdown and the items it shows as not set: the text fields, Video, then the members."""
    texts = {key: fields.get(key, "") for key in TEXT_KEYS}
    video = fields.get("Video", "")
    video_ok = _is_https_url(video)
    rows = [_member_line(member) for member in members]
    missing = [key for key, value in texts.items() if not _is_set(value)]
    if not video_ok:
        missing.append(f"Video (needs an {HTTPS_PREFIX} URL)" if _is_set(video) else "Video")
    missing += [gap for _, gaps in rows for gap in gaps] if rows else ["team members"]
    parts = [
        *(f"**{key}:** {_escape_md(text) if _is_set(text) else NOT_SET_MARK}" for key, text in texts.items()),
        "**Team members:**",
        "\n".join(line for line, _ in rows) or f"- {NAMES_NOT_SET_MARK}",
        f"**Repository:** {_link(REPO_URL)}",
        f"**Video:** {_link(video) if video_ok else NOT_SET_MARK}",
    ]
    return "\n\n".join(parts), missing


def _render_one(block: str, n: int, img_dir: Path, mmdc: str, run) -> bool:
    try:
        img_dir.mkdir(parents=True, exist_ok=True)
        svg = img_dir / f"diagram-{n}.svg"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mmd = Path(tmp) / f"diagram-{n}.mmd"
            mmd.write_text(block, encoding="utf-8")
            done = run(
                [mmdc, "-i", str(mmd), "-o", str(svg)],
                capture_output=True,
                timeout=MMDC_TIMEOUT_S,
                check=False,
            )
        return done.returncode == 0 and svg.exists()
    except (OSError, subprocess.TimeoutExpired):
        return False


def render_mermaid(markdown: str, img_dir: Path, mmdc: str | None, run=subprocess.run) -> str:
    """Replace each mermaid block by its SVG image, or keep it with a note when it cannot be drawn."""
    counter = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal counter
        counter += 1
        if mmdc is None:
            return f"{match.group(0)}\n\n{NOTE_NO_MMDC}"
        if _render_one(match.group(1), counter, img_dir, mmdc, run):
            return f"![Diagram {counter}](img/diagram-{counter}.svg)"
        return f"{match.group(0)}\n\n{NOTE_MMDC_FAILED}"

    return MERMAID_BLOCK.sub(replace, markdown)


def _contents(section_texts: list[str]) -> str:
    """Contents links; ids are numbered over every heading of the report in order, as to_html numbers them."""
    entries = [(REPORT_TITLE, False), (CONTENTS_HEADING, False)]
    entries += [(txt, lvl in CONTENTS_LEVELS) for text in section_texts for lvl, txt in headings(text)]
    entries += [(APPENDIX_B, True)]
    slugs = unique_slugs(txt for txt, _ in entries)
    pairs = zip(entries, slugs, strict=True)
    return "\n".join(f"- [{txt}](#{slug})" for (txt, listed), slug in pairs if listed)


def build_markdown(
    root: Path, today: date, mmdc: str | None, run=subprocess.run, title: str | None = None
) -> str:
    """The whole report as one Markdown text; the title page is read from the docs folder unless given.

    The rows of Appendix B come from the tracked docs/ROLES.md; the names and student IDs shown in the
    role tables come from docs/ROLES.local.md when it exists.
    """
    docs = root / "docs"
    files = section_files(docs / "report" / "sections")
    people = people_by_member(roles_file(docs))
    texts = [with_names(f.read_text(encoding="utf-8").rstrip("\n"), people, (NAME_COLUMN,)) for f in files]
    roles = with_names(roles_table(docs / "ROLES.md"), people, (NAME_COLUMN, ID_COLUMN))
    if title is None:
        title = title_page(front_fields(docs / FRONT_FILE), team_members(roles_file(docs)))[0]
    parts = [
        f"# {REPORT_TITLE}",
        COURSE_LINE,
        today.isoformat(),
        title,
        f"## {CONTENTS_HEADING}\n\n{_contents(texts)}",
        *texts,
        f"# {APPENDIX_B}\n\n{roles}",
    ]
    full = "\n\n".join(parts) + "\n"
    return render_mermaid(full, root / "docs" / "report" / "img", mmdc, run)


def _mark_long_token(match: re.Match[str]) -> str:
    token = match.group(0)
    if len(unescape(token)) > LONG_TOKEN_CHARS:
        return f'<span class="long-token">{token}</span>'
    return token


def _mark_long_cell_tokens(cell: re.Match[str]) -> str:
    """The cell with each long token of its text marked; its tags (the odd split parts) stay as they are."""
    parts = HTML_TAG.split(cell.group(0))
    return "".join(part if i % 2 else TOKEN.sub(_mark_long_token, part) for i, part in enumerate(parts))


def html_page(markdown: str, title: str) -> str:
    """A self-contained HTML page for the report."""
    body = BODY_CELL.sub(_mark_long_cell_tokens, to_html(markdown))
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{escape(title)}</title>\n<style>{PAGE_STYLE}</style>\n</head>\n"
        f"<body>\n{body}\n</body>\n</html>\n"
    )


def find_edge(which=shutil.which, candidates: Iterable[str] = EDGE_PATHS) -> str | None:
    """The Edge program: on the path first, then the usual install folders."""
    found = which("msedge")
    if found:
        return found
    return next((c for c in candidates if Path(c).exists()), None)


def _pdf_written(pdf_path: Path, wait_s: float, sleep) -> bool:
    """Wait until the PDF exists, is non-empty and has stopped growing, at most wait_s seconds."""
    deadline = time.monotonic() + wait_s
    last_size = -1
    while True:
        size = pdf_path.stat().st_size if pdf_path.exists() else 0
        if size > 0 and size == last_size:
            return True
        if time.monotonic() >= deadline:
            return size > 0
        last_size = size
        sleep(PDF_POLL_S)


def print_pdf(
    edge: str,
    html_path: Path,
    pdf_path: Path,
    run=subprocess.run,
    wait_s: float = EDGE_TIMEOUT_S,
    sleep=time.sleep,
) -> bool:
    """Print the page to PDF; true only when a non-empty PDF exists afterwards.

    Edge's launcher can exit before the browser process writes the file, so the PDF is awaited
    for up to wait_s seconds.
    """
    try:
        pdf_path.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            run(
                [
                    edge,
                    "--headless",
                    "--disable-gpu",
                    "--no-pdf-header-footer",
                    f"--user-data-dir={tmp}",
                    f"--print-to-pdf={pdf_path.resolve()}",
                    html_path.resolve().as_uri(),
                ],
                capture_output=True,
                timeout=EDGE_TIMEOUT_S,
                check=False,
            )
            return _pdf_written(pdf_path, wait_s, sleep)
    except (OSError, subprocess.TimeoutExpired):
        return False


def _fail(message: str) -> int:
    print(f"build_report: {message}", file=sys.stderr)
    return 1


def _title(root: Path, final: bool) -> tuple[str | None, int]:
    """The title page, or None and the exit code; items not set are listed, or with --final stop the build."""
    docs = root / "docs"
    try:
        fields = front_fields(docs / FRONT_FILE)
    except OSError as exc:
        return None, _fail(f"cannot read docs/{FRONT_FILE} ({_reason(exc)})")
    except UnicodeDecodeError:
        return None, _fail(f"cannot read docs/{FRONT_FILE} (not UTF-8 text)")
    title, missing = title_page(fields, team_members(roles_file(docs)))
    if missing and final:
        return None, _fail(f"final build stopped, title page items not set: {', '.join(missing)}")
    if missing:
        print(f"Title page items not set: {', '.join(missing)}")
    return title, 0


def _write_report(
    root: Path, today: date, mmdc: str | None, run, final: bool
) -> tuple[list[Path] | None, int]:
    out = root / "docs" / "report"
    try:
        files = section_files(out / "sections")
    except OSError as exc:
        return None, _fail(f"cannot read docs/report/sections ({_reason(exc)})")
    try:
        title, code = _title(root, final)
        if title is None:
            return None, code
        markdown = build_markdown(root, today, mmdc, run, title)
    except OSError as exc:
        return None, _fail(f"cannot read the report ({_reason(exc)})")
    except UnicodeDecodeError:
        return None, _fail("cannot read the report (a file is not UTF-8 text)")
    try:
        (out / "REPORT.md").write_text(markdown, encoding="utf-8")
        (out / "REPORT.html").write_text(html_page(markdown, HTML_TITLE), encoding="utf-8")
    except OSError as exc:
        return None, _fail(f"cannot write the report ({_reason(exc)})")
    return files, 0


def _pdf_step(root: Path, which, run, edge_paths: Iterable[str], wait_s: float) -> int:
    edge = find_edge(which, edge_paths)
    if edge is None:
        print("PDF skipped: Microsoft Edge not found.")
        return 0
    out = root / "docs" / "report"
    if not print_pdf(edge, out / "REPORT.html", out / "REPORT.pdf", run, wait_s):
        return _fail("Edge did not write docs/report/REPORT.pdf")
    print(f"Wrote docs/report/REPORT.pdf ({(out / 'REPORT.pdf').stat().st_size} bytes)")
    return 0


def main(
    argv: list[str] | None = None,
    *,
    today: date | None = None,
    which=shutil.which,
    run=subprocess.run,
    edge_paths: Iterable[str] = EDGE_PATHS,
    pdf_wait_s: float = EDGE_TIMEOUT_S,
) -> int:
    """Build the report; the return value is the exit code."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description="Build the AegisMed-4M report.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument("--final", action="store_true", help="stop when a title-page item is not set")
    args = parser.parse_args(argv)
    root: Path = args.root
    files, code = _write_report(root, today or date.today(), which("mmdc"), run, args.final)
    if files is None:
        return code
    try:
        warnings = check_sections(files, root / "eval" / "results")
    except OSError as exc:
        return _fail(f"cannot read the report ({_reason(exc)})")
    print(f"Numbers not found in eval/results: {len(warnings)}")
    for warning in warnings:
        print(f"  {warning}")
    if args.skip_pdf:
        return 0
    return _pdf_step(root, which, run, edge_paths, pdf_wait_s)


if __name__ == "__main__":
    sys.exit(main())
