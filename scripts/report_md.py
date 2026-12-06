"""Small Markdown to HTML converter used to build the project report.

Supports headings, fenced code, tables, flat lists, paragraphs, the usual inline
marks and backslash escapes (a backslash before an ASCII punctuation mark prints
that mark as written). HTML comments are dropped. Only the standard library is used.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Iterator

Block = tuple[str, object]

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)\s*([^\s`]*)")
_UL_ITEM = re.compile(r"^\s*[-*]\s+(.*)$")
_OL_ITEM = re.compile(r"^\s*(\d+)\.\s+(.*)$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
# A code span or a backslash before an ASCII punctuation mark, whichever starts first.
_CODE_OR_ESCAPE = re.compile(r"`([^`]+)`|\\([!-/:-@\[-`{-~])")
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]*)\)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]*)\)")
_BOLD = re.compile(r"\*\*(?!\s)(.+?)(?<!\s)\*\*")
_STAR_ITALIC = re.compile(r"\*(?!\s)([^*]+?)(?<!\s)\*")
_UNDERSCORE_ITALIC = re.compile(r"(?<!\w)_(?!\s)([^_]+?)(?<!\s)_(?!\w)")
_PLACEHOLDER = re.compile(r"\x00(\d+)\x00")
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def slugify(text: str) -> str:
    """Return the anchor id for a heading text."""
    return re.sub(r"[^\w -]", "", text.lower()).replace(" ", "-")


def unique_slugs(texts: Iterable[str]) -> list[str]:
    """Anchor ids in document order; a repeated id gets -2, -3, ... skipping any id already taken."""
    used: set[str] = set()
    slugs: list[str] = []
    for text in texts:
        base = slug = slugify(text)
        n = 1
        while slug in used:
            n += 1
            slug = f"{base}-{n}"
        used.add(slug)
        slugs.append(slug)
    return slugs


def _restore(text: str, stash: list[str]) -> str:
    def swap(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return stash[index] if index < len(stash) else match.group(0)

    while True:
        restored = _PLACEHOLDER.sub(swap, text)
        if restored == text:
            return restored
        text = restored


def inline(text: str) -> str:
    """Convert the inline marks of one text run to escaped HTML."""
    stash: list[str] = []

    def keep(fragment: str) -> str:
        stash.append(fragment)
        return f"\x00{len(stash) - 1}\x00"

    def literal(match: re.Match[str]) -> str:
        if match[1] is not None:
            return keep(f"<code>{html.escape(match[1], quote=True)}</code>")
        return keep(html.escape(match[2], quote=True))

    text = _CODE_OR_ESCAPE.sub(literal, text)
    text = html.escape(text, quote=True)
    text = _IMAGE.sub(lambda m: keep(f'<img src="{m[2]}" alt="{m[1]}">'), text)
    text = _LINK.sub(lambda m: keep(f'<a href="{m[2]}">') + m[1] + keep("</a>"), text)
    text = _BOLD.sub(r"<strong>\1</strong>", text)
    text = _STAR_ITALIC.sub(r"<em>\1</em>", text)
    text = _UNDERSCORE_ITALIC.sub(r"<em>\1</em>", text)
    return _restore(text, stash)


# --- block recognisers: each takes (lines, i) and returns (block or None, next i) ---


def _take_comment(lines: list[str], i: int) -> tuple[Block | None, int]:
    if not lines[i].lstrip().startswith("<!--"):
        return None, i
    end = i
    while end < len(lines) and "-->" not in lines[end].replace("<!--", "", 1):
        end += 1
    return ("comment", None), end + 1


def _take_fence(lines: list[str], i: int) -> tuple[Block | None, int]:
    match = _FENCE.match(lines[i])
    if not match:
        return None, i
    fence, language = match.group(1), match.group(2)
    end = i + 1
    while end < len(lines) and not lines[end].strip().startswith(fence):
        end += 1
    return ("code", (language, lines[i + 1 : end])), end + 1


def _take_heading(lines: list[str], i: int) -> tuple[Block | None, int]:
    match = _HEADING.match(lines[i])
    if not match:
        return None, i
    return ("heading", (len(match.group(1)), match.group(2))), i + 1


def _row_cells(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [cell.strip().replace("\\|", "|") for cell in _UNESCAPED_PIPE.split(row)]


def _starts_table(lines: list[str], i: int) -> bool:
    return (
        i + 1 < len(lines)
        and "|" in lines[i]
        and "|" in lines[i + 1]
        and _TABLE_SEPARATOR.match(lines[i + 1]) is not None
    )


def _take_table(lines: list[str], i: int) -> tuple[Block | None, int]:
    if not _starts_table(lines, i):
        return None, i
    rows = [_row_cells(lines[i])]
    end = i + 2
    while end < len(lines) and lines[end].strip() and "|" in lines[end]:
        rows.append(_row_cells(lines[end]))
        end += 1
    return ("table", rows), end


def _list_item(line: str) -> tuple[str, int, str] | None:
    """Return (kind, number, text) when the line opens a list item."""
    ordered = _OL_ITEM.match(line)
    if ordered:
        return "ol", int(ordered.group(1)), ordered.group(2)
    unordered = _UL_ITEM.match(line)
    if unordered:
        return "ul", 0, unordered.group(1)
    return None


def _take_list(lines: list[str], i: int) -> tuple[Block | None, int]:
    first = _list_item(lines[i])
    if first is None:
        return None, i
    kind, start = first[0], first[1]
    items: list[str] = []
    end = i
    while end < len(lines):
        item = _list_item(lines[end])
        if item is not None and item[0] == kind:
            items.append(item[2].strip())
        elif item is None and items and lines[end].strip() and lines[end][0] in " \t":
            items[-1] = f"{items[-1]} {lines[end].strip()}"
        else:
            break
        end += 1
    return ("list", (kind, start, items)), end


def _starts_block(lines: list[str], i: int) -> bool:
    line = lines[i]
    return (
        line.lstrip().startswith("<!--")
        or _FENCE.match(line) is not None
        or _HEADING.match(line) is not None
        or _list_item(line) is not None
        or _starts_table(lines, i)
    )


def _take_paragraph(lines: list[str], i: int) -> tuple[Block | None, int]:
    end = i + 1
    while end < len(lines) and lines[end].strip() and not _starts_block(lines, end):
        end += 1
    return ("para", lines[i:end]), end


_TAKERS = (_take_comment, _take_fence, _take_heading, _take_table, _take_list, _take_paragraph)


def _blocks(markdown: str) -> Iterator[Block]:
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        for take in _TAKERS:
            block, i_next = take(lines, i)
            if block is not None:
                i = i_next
                if block[0] != "comment":
                    yield block
                break


# --- rendering ---


def _render_code(data: tuple[str, list[str]]) -> str:
    language, body = data
    css = f' class="language-{html.escape(language, quote=True)}"' if language else ""
    return f"<pre><code{css}>{html.escape(chr(10).join(body), quote=True)}</code></pre>"


def _render_table(rows: list[list[str]]) -> str:
    def row(cells: list[str], tag: str) -> str:
        return "<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>"

    body = "".join(row(r, "td") for r in rows[1:])
    return f"<table><thead>{row(rows[0], 'th')}</thead><tbody>{body}</tbody></table>"


def _render_list(data: tuple[str, int, list[str]]) -> str:
    kind, start, items = data
    attr = f' start="{start}"' if kind == "ol" and start != 1 else ""
    return f"<{kind}{attr}>" + "".join(f"<li>{inline(t)}</li>" for t in items) + f"</{kind}>"


def _render(block: Block, anchor: str) -> str:
    kind, data = block
    if kind == "heading":
        level, text = data  # type: ignore[misc]
        return f'<h{level} id="{anchor}">{inline(text)}</h{level}>'
    if kind == "code":
        return _render_code(data)  # type: ignore[arg-type]
    if kind == "table":
        return _render_table(data)  # type: ignore[arg-type]
    if kind == "list":
        return _render_list(data)  # type: ignore[arg-type]
    return f"<p>{inline(chr(10).join(data))}</p>"  # type: ignore[arg-type]


def to_html(markdown: str) -> str:
    """Convert a Markdown document to an HTML fragment; heading ids are unique within it."""
    blocks = list(_blocks(markdown))
    anchors = iter(unique_slugs(data[1] for kind, data in blocks if kind == "heading"))  # type: ignore[index]
    return "\n".join(_render(block, next(anchors) if block[0] == "heading" else "") for block in blocks)


def headings(markdown: str) -> list[tuple[int, str]]:
    """Return (level, text) of every heading outside code and comments."""
    return [data for kind, data in _blocks(markdown) if kind == "heading"]  # type: ignore[misc]


def parse_table(markdown: str) -> list[list[str]]:
    """Return the first table as rows of cell text, header first."""
    for kind, data in _blocks(markdown):
        if kind == "table":
            return data  # type: ignore[return-value]
    return []
