"""Check that the numbers written in the report sections come from the evaluation results.

What counts as a number: a run of digits, optionally with thousands groups (`1,234`), a decimal
part (`0.87`) and a directly following `%`. It must not be preceded by a letter, digit, underscore
or `.`, so `M2`, `v1.5` and `rdl_2` are not numbers; a sign is not part of it.

Not scanned in report text: fenced code blocks, HTML comments, the numbering of a heading, list
ordinals, section references, URLs and link targets, arXiv ids, dates and years (plain integers
1900-2099). Inline code is scanned. Result files (`*.json`, `*.md`) are read with no exclusions.

Matching rule: a number with a decimal part or a `%` matches a result value that rounds
(half up, to the digits written) to it; a percentage also matches the value times 100. A plain
integer matches only a numerically equal value.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal, InvalidOperation
from pathlib import Path

MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
_MONTH_WORDS = sorted({*MONTH_NAMES, *(m[:3] for m in MONTH_NAMES)}, key=len, reverse=True)
MONTH_PATTERN = "(?:" + "|".join(_MONTH_WORDS) + ")"
FIRST_YEAR = 1900
LAST_YEAR = 2099
DECIMAL_PRECISION = 1000

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])([0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(\.[0-9]+)?(%)?")
YEAR_RE = re.compile(r"[0-9]{4}")
FENCE_OPEN_RE = re.compile(r"^\s*(```|~~~)")
COMMENT_OPEN = "<!--"
COMMENT_CLOSE = "-->"

# (pattern, group blanked): every character of the group is replaced by a space.
EXCLUSIONS = (
    (re.compile(r"^(#{1,6}\s+)([0-9]+(?:\.[0-9]+)*)(?=\.?(?:\s|$))"), 2),
    (re.compile(r"^( *)([0-9]+)[.)] "), 2),
    (re.compile(r"https?://[^\s)]+"), 0),
    (re.compile(r"\]\(([^)]*)\)"), 1),
    (re.compile(r"\bsection\s+[0-9]+(?:\.[0-9]+)*", re.IGNORECASE), 0),
    (re.compile(r"(?<![0-9.])[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?(?![0-9])"), 0),
    (re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)?"), 0),
    (re.compile(rf"(?<![\w.])[0-9]{{1,2}} +{MONTH_PATTERN}\b", re.IGNORECASE), 0),
    (re.compile(rf"\b{MONTH_PATTERN} +[0-9]{{1,2}}(?![0-9]|\.[0-9])", re.IGNORECASE), 0),
)


@dataclass(frozen=True)
class Found:
    line: int  # 1-based line number in the section file
    text: str  # the number exactly as written, e.g. "87.3%", "1,234", "0.87", "42"


def _blank(line: str, pattern: re.Pattern[str], group: int) -> str:
    """Return `line` with the chars of `group` of every match replaced by spaces."""

    def erase(m: re.Match[str]) -> str:
        start, end = m.start(group) - m.start(), m.end(group) - m.start()
        whole = m.group()
        return whole[:start] + " " * (end - start) + whole[end:]

    return pattern.sub(erase, line)


def _strip_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    """Blank the HTML comment parts of a line; also say whether a comment is still open."""
    out: list[str] = []
    i = 0
    while i < len(line):
        if in_comment:
            end = line.find(COMMENT_CLOSE, i)
            stop = len(line) if end < 0 else end + len(COMMENT_CLOSE)
            out.append(" " * (stop - i))
            in_comment = end < 0
            i = stop
        else:
            start = line.find(COMMENT_OPEN, i)
            if start < 0:
                out.append(line[i:])
                break
            out.append(line[i:start] + " " * len(COMMENT_OPEN))
            in_comment = True
            i = start + len(COMMENT_OPEN)
    return "".join(out), in_comment


def _visible_lines(markdown: str) -> list[str]:
    """Lines of the text with fenced code blocks and HTML comments replaced by spaces."""
    fence: str | None = None
    in_comment = False
    lines: list[str] = []
    for line in markdown.split("\n"):
        opened = None if in_comment else FENCE_OPEN_RE.match(line)
        if fence is not None or opened:
            if fence is not None and line.lstrip().startswith(fence):
                fence = None
            elif fence is None and opened:
                fence = opened.group(1)
            lines.append(" " * len(line))
            continue
        line, in_comment = _strip_comments(line, in_comment)
        lines.append(line)
    return lines


def _numbers_in_line(line: str, line_no: int, exclude_years: bool) -> list[Found]:
    found: list[Found] = []
    for m in NUMBER_RE.finditer(line):
        text = m.group()
        if exclude_years and YEAR_RE.fullmatch(text) and FIRST_YEAR <= int(text) <= LAST_YEAR:
            continue
        found.append(Found(line_no, text))
    return found


def find_numbers(markdown: str) -> list[Found]:
    """Numbers of the report text, with the exclusions of the module docstring."""
    found: list[Found] = []
    for line_no, line in enumerate(_visible_lines(markdown), start=1):
        for pattern, group in EXCLUSIONS:
            line = _blank(line, pattern, group)
        found.extend(_numbers_in_line(line, line_no, exclude_years=True))
    return found


def _all_numbers(text: str) -> list[Decimal]:
    """Every number of a text (no exclusions) as an absolute Decimal."""
    values: list[Decimal] = []
    for line_no, line in enumerate(text.split("\n"), start=1):
        values.extend(_to_decimal(f.text) for f in _numbers_in_line(line, line_no, False))
    return values


def _to_decimal(text: str) -> Decimal:
    return Decimal(text.replace(",", "").rstrip("%"))


def _json_values(node: object) -> list[Decimal]:
    """Numeric leaves of parsed JSON (booleans excluded) plus the numbers in its strings."""
    if isinstance(node, bool):
        return []
    if isinstance(node, (int, float)):
        value = abs(Decimal(str(node)))
        return [value] if value.is_finite() else []
    if isinstance(node, str):
        return _all_numbers(node)
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    return [v for child in children for v in _json_values(child)]


def _file_values(path: Path) -> list[Decimal]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".json":
        try:
            return _json_values(json.loads(text))
        except ValueError:
            pass  # not valid JSON: its numbers are taken from the text
    return _all_numbers(text)


def result_values(results_dir: Path) -> list[Decimal]:
    """Every value found in the `*.json` and `*.md` files directly in `results_dir`."""
    if not results_dir.is_dir():
        return []
    files = sorted(p for p in results_dir.iterdir() if p.suffix in (".json", ".md") and p.is_file())
    return [v for path in files for v in _file_values(path)]


def matches(text: str, values: Iterable[Decimal]) -> bool:
    """Whether a number written in the report is backed by one of the result values."""
    pct = text.endswith("%")
    raw = text.replace(",", "").rstrip("%")
    written = Decimal(raw)
    if "." not in raw and not pct:
        return any(v == written for v in values)
    places = len(raw.partition(".")[2])
    exponent = Decimal(1).scaleb(-places)
    context = Context(prec=DECIMAL_PRECISION, rounding=ROUND_HALF_UP)
    for v in values:
        candidates = (v, v * 100) if pct else (v,)
        try:
            if any(c.quantize(exponent, context=context) == written for c in candidates):
                return True
        except InvalidOperation:
            continue
    return False


def check_sections(sections: list[Path], results_dir: Path) -> list[str]:
    """One `file:line: number` warning per section number not found in the results."""
    values = result_values(results_dir)
    warnings: list[str] = []
    for path in sections:
        text = path.read_text(encoding="utf-8", errors="replace")
        warnings.extend(
            f"{path.name}:{f.line}: {f.text}" for f in find_numbers(text) if not matches(f.text, values)
        )
    return warnings
