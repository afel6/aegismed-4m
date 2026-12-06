"""Assemble the report sections into REPORT.md, REPORT.html and REPORT.pdf.

    python scripts/build_report.py [--root PATH] [--skip-pdf]

The sections in docs/report/sections are joined with a title page, a contents list, the AI usage
appendix and the team roles appendix. Mermaid diagrams become images when the Mermaid CLI (mmdc)
is installed. The HTML page is printed to PDF with Microsoft Edge in headless mode. Numbers in the
sections that are not found in eval/results are listed as warnings.

Exit codes:
    0  the report was written (the PDF was written, skipped by the flag, or Edge is not installed).
    1  the sections cannot be read, the output cannot be written, or Edge is installed but wrote no PDF.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from datetime import date
from html import escape, unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a file, only scripts/ is on the import path
    sys.path.insert(0, str(ROOT))

from scripts.report_md import headings, parse_table, to_html, unique_slugs  # noqa: E402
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
APPENDIX_A = "Appendix A — AI usage"
APPENDIX_B = "Appendix B — Team roles"
NO_AI_ROWS = "No AI usage rows recorded."
NO_ROLES = "No roles table found in docs/ROLES.md."
NOTE_NO_MMDC = "*Diagram not rendered: Mermaid CLI (mmdc) not found.*"
NOTE_MMDC_FAILED = "*Diagram not rendered: Mermaid CLI (mmdc) failed.*"
CONTENTS_HEADING = "Contents"
CONTENTS_LEVELS = (1, 2)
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
table { border-collapse: collapse; margin: 12px 0; width: 100%; }
th, td { border: 1px solid #888; padding: 4px 8px; text-align: left; vertical-align: top; }
td { overflow-wrap: break-word; }
th { overflow-wrap: normal; }
.long-token { overflow-wrap: anywhere; }
code { background: #f1f1f1; padding: 1px 4px; border-radius: 3px; }
pre { background: #f1f1f1; padding: 8px; white-space: pre-wrap; word-wrap: break-word; }
pre code { background: none; padding: 0; }
img { max-width: 100%; }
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
    """docs/ROLES.local.md (git-ignored: the table with the names) when it exists, else docs/ROLES.md."""
    local = docs / "ROLES.local.md"
    return local if local.is_file() else docs / "ROLES.md"


def roles_table(roles_path: Path) -> str:
    """The first table of the roles file as a Markdown table."""
    try:
        text = roles_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return NO_ROLES
    table = parse_table(text)
    return _md_table(table) if table else NO_ROLES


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
    entries += [(APPENDIX_A, True), (APPENDIX_B, True)]
    slugs = unique_slugs(txt for txt, _ in entries)
    pairs = zip(entries, slugs, strict=True)
    return "\n".join(f"- [{txt}](#{slug})" for (txt, listed), slug in pairs if listed)


def build_markdown(root: Path, today: date, mmdc: str | None, run=subprocess.run) -> str:
    """The whole report as one Markdown text."""
    files = section_files(root / "docs" / "report" / "sections")
    texts = [f.read_text(encoding="utf-8").rstrip("\n") for f in files]
    parts = [
        f"# {REPORT_TITLE}",
        COURSE_LINE,
        today.isoformat(),
        f"## {CONTENTS_HEADING}\n\n{_contents(texts)}",
        *texts,
        f"# {APPENDIX_A}\n\n{ai_usage_table(root / 'docs' / 'ai_usage')}",
        f"# {APPENDIX_B}\n\n{roles_table(roles_file(root / 'docs'))}",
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


def _write_report(root: Path, today: date, mmdc: str | None, run) -> tuple[list[Path] | None, int]:
    out = root / "docs" / "report"
    try:
        files = section_files(out / "sections")
    except OSError as exc:
        return None, _fail(f"cannot read docs/report/sections ({_reason(exc)})")
    try:
        markdown = build_markdown(root, today, mmdc, run)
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
    args = parser.parse_args(argv)
    root: Path = args.root
    files, code = _write_report(root, today or date.today(), which("mmdc"), run)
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
