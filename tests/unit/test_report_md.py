"""Small Markdown to HTML converter used by the report build."""

import re

import pytest

from scripts.report_md import headings, inline, parse_table, slugify, to_html


def squash(html: str) -> str:
    """Drop whitespace between tags so block joins do not matter."""
    return re.sub(r">\s+<", "><", html).strip()


# ---------------------------------------------------------------- B1 slugify


@pytest.mark.parametrize(
    ("text", "slug"),
    [
        ("4.1 Architecture diagram", "41-architecture-diagram"),
        ("Section 7 — Limitations", "section-7--limitations"),
        ("Hello, World!", "hello-world"),
        ("AUROC 0.77", "auroc-077"),
        ("a-b c", "a-b-c"),
        ("f1_x", "f1_x"),
        ("Café", "café"),
    ],
)
def test_slugify(text, slug):
    assert slugify(text) == slug


# ---------------------------------------------------------------- B2 inline


def test_raw_html_is_escaped():
    assert inline('<data name="x">') == "&lt;data name=&quot;x&quot;&gt;"
    assert inline("a & b") == "a &amp; b"


def test_code_span_is_escaped():
    assert inline("`<b>&`") == "<code>&lt;b&gt;&amp;</code>"


def test_code_span_is_not_processed_further():
    assert inline("`**x** _y_ [a](b)`") == "<code>**x** _y_ [a](b)</code>"
    assert inline("`a*b*c`") == "<code>a*b*c</code>"


def test_bold_and_italic():
    assert inline("**b**") == "<strong>b</strong>"
    assert inline("*i*") == "<em>i</em>"
    assert inline("a _b_ c") == "a <em>b</em> c"
    assert inline("**b** and *i*") == "<strong>b</strong> and <em>i</em>"


@pytest.mark.parametrize("text", ["f1_all_positive", "snake_case_name", "rdl_2"])
def test_underscores_inside_words_are_literal(text):
    assert inline(text) == text


def test_image_and_link():
    assert inline("![alt](img/x.svg)") == '<img src="img/x.svg" alt="alt">'
    assert inline("[t](http://x.org/a)") == '<a href="http://x.org/a">t</a>'
    assert inline("see [t](u) now") == 'see <a href="u">t</a> now'


def test_link_url_is_escaped():
    assert inline("[t](http://x.org?a=1&b=2)") == '<a href="http://x.org?a=1&amp;b=2">t</a>'


def test_bracket_without_target_is_literal():
    assert inline("[PHONE]") == "[PHONE]"
    assert inline("[PHONE] (not a target)") == "[PHONE] (not a target)"


# ---------------------------------------------------------------- B3 blocks


def test_headings_with_ids():
    assert squash(to_html("## 4.1 Title")) == '<h2 id="41-title">4.1 Title</h2>'
    assert squash(to_html("### Section 7 — Limitations")) == (
        '<h3 id="section-7--limitations">Section 7 — Limitations</h3>'
    )
    assert squash(to_html("###### deep")) == '<h6 id="deep">deep</h6>'


def test_repeated_heading_ids_get_numbered_suffixes():
    assert squash(to_html("## References\n\n## References\n\n### References")) == (
        '<h2 id="references">References</h2><h2 id="references-2">References</h2>'
        '<h3 id="references-3">References</h3>'
    )


def test_suffix_skips_an_id_a_heading_already_has():
    html = squash(to_html("## A-2\n\n## A\n\n## A"))
    assert re.findall(r' id="([^"]+)"', html) == ["a-2", "a", "a-3"]


def test_paragraphs_join_lines_with_newline():
    assert squash(to_html("a\nb\n\nc")) == "<p>a\nb</p><p>c</p>"


def test_paragraph_goes_through_inline():
    assert squash(to_html("`<x>` [PHONE] **b**")) == (
        "<p><code>&lt;x&gt;</code> [PHONE] <strong>b</strong></p>"
    )
    assert squash(to_html('<data name="x">')) == "<p>&lt;data name=&quot;x&quot;&gt;</p>"


def test_comment_is_dropped():
    assert squash(to_html("<!-- note -->\n\ntext")) == "<p>text</p>"
    assert squash(to_html("<!-- one\ntwo note\nthree -->\n\ntext")) == "<p>text</p>"
    assert "note" not in to_html("a\n\n<!-- note -->\n\nb")


def test_fenced_code_with_language():
    html = to_html("```python\nx = 1 < 2\n```")
    assert html.startswith('<pre><code class="language-python">x = 1 &lt; 2')
    assert html.rstrip().endswith("</code></pre>")


def test_fenced_code_without_language_has_no_class():
    html = to_html("```\nA & B\n```")
    assert "<pre><code>A &amp; B" in html
    assert "class=" not in html


def test_tilde_and_mermaid_fences():
    assert '<code class="language-mermaid">A --&gt; B' in to_html("```mermaid\nA --> B\n```")
    assert "<pre><code>x" in to_html("~~~\nx\n~~~")


def test_fenced_code_is_kept_verbatim_and_not_parsed():
    html = to_html("```\n# not heading\n\n  - x\n**y**\n```")
    assert "# not heading\n\n  - x\n**y**" in html
    assert "<h1" not in html
    assert "<li>" not in html
    assert "<strong>" not in html


@pytest.mark.parametrize("sep", ["|---|---|", "|--------|--------|", "| --- | --- |", "|:---:|---:|"])
def test_table_with_separator_variants(sep):
    md = f"| a | b |\n{sep}\n| 1 | **x** |\n| 2 | `c` |"
    assert squash(to_html(md)) == (
        "<table><thead><tr><th>a</th><th>b</th></tr></thead><tbody>"
        "<tr><td>1</td><td><strong>x</strong></td></tr>"
        "<tr><td>2</td><td><code>c</code></td></tr></tbody></table>"
    )


def test_table_starts_after_paragraph_line_without_blank():
    html = squash(to_html("text\n| a |\n|---|\n| 1 |"))
    assert html.startswith("<p>text</p><table>")


def test_pipe_row_without_separator_is_a_paragraph():
    assert squash(to_html("| a | b |")) == "<p>| a | b |</p>"


def test_unordered_lists():
    assert squash(to_html("- a\n- **b**")) == "<ul><li>a</li><li><strong>b</strong></li></ul>"
    assert squash(to_html("* a\n* b")) == "<ul><li>a</li><li>b</li></ul>"


def test_ordered_list_from_one_has_no_start():
    assert squash(to_html("1. a\n2. b")) == "<ol><li>a</li><li>b</li></ol>"


def test_ordered_list_keeps_first_number():
    assert squash(to_html("10. a\n11. b")) == '<ol start="10"><li>a</li><li>b</li></ol>'
    assert squash(to_html("3. a")) == '<ol start="3"><li>a</li></ol>'


def test_indented_line_continues_the_item():
    assert squash(to_html("1. first\n   more text\n2. second")) == (
        "<ol><li>first more text</li><li>second</li></ol>"
    )
    assert squash(to_html("- a\n  b")) == "<ul><li>a b</li></ul>"


def test_list_ends_at_blank_or_other_block():
    assert squash(to_html("- a\n\npara")) == "<ul><li>a</li></ul><p>para</p>"
    assert squash(to_html("- a\n## H")) == '<ul><li>a</li></ul><h2 id="h">H</h2>'


def test_image_in_paragraph():
    assert squash(to_html("![Diagram 1](img/diagram-1.svg)")) == (
        '<p><img src="img/diagram-1.svg" alt="Diagram 1"></p>'
    )


# ---------------------------------------------------------------- B4 headings


def test_headings_skip_fences_and_comments():
    md = "# A\n```\n# no\n```\n## B\n<!--\n# hidden\n-->\n~~~\n## no\n~~~\n### C"
    assert headings(md) == [(1, "A"), (2, "B"), (3, "C")]


def test_headings_text_is_stripped_and_keeps_numbering():
    assert headings("##   4.1 Title  ") == [(2, "4.1 Title")]
    assert headings("###### six") == [(6, "six")]


def test_seven_hashes_is_not_a_heading():
    assert headings("####### seven") == []


# ---------------------------------------------------------------- B5 parse_table


def test_parse_first_table_only():
    md = "intro\n| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\n| x |\n|---|\n| 9 |"
    assert parse_table(md) == [["a", "b"], ["1", "2"], ["3", "4"]]


def test_header_only_table():
    assert parse_table("| a | b |\n|---|---|") == [["a", "b"]]
    assert parse_table("| a | b |\n|--------|:---:|") == [["a", "b"]]


def test_no_table_gives_empty_list():
    assert parse_table("just text\n| not a table |") == []
    assert parse_table("") == []


def test_escaped_pipe_is_a_literal_pipe():
    md = "| a\\|b | c |\n|---|---|\n| 1\\|2 | 3 |"
    assert parse_table(md) == [["a|b", "c"], ["1|2", "3"]]


def test_cells_are_stripped_and_empty_cells_kept():
    md = "|  a  | |\n|---|---|\n|   | 2 |"
    assert parse_table(md) == [["a", ""], ["", "2"]]


# ---------------------------------------------------------------- B6 backslash escapes


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"`a\*b`", r"<code>a\*b</code>"),
        (r"\`a`", "`a`"),
        (r"\\", "\\"),
        (r"C:\Users", r"C:\Users"),
        ("x\\", "x\\"),
        (r"a\ b", r"a\ b"),
        (r"\*a\*", "*a*"),
        (r"\*\*b\*\*", "**b**"),
        (r"\_x\_", "_x_"),
        (r"\[t](https://e.test)", "[t](https://e.test)"),
        (r"!\[i](https://e.test/i.png)", "![i](https://e.test/i.png)"),
        (r"\<b>", "&lt;b&gt;"),
        (r"\&amp;", "&amp;amp;"),
        (r"[t](https://e.test/a\)b)", '<a href="https://e.test/a)b">t</a>'),
    ],
)
def test_backslash_before_punctuation_prints_it_literally(text, expected):
    assert inline(text) == expected


def test_escaped_underscores_in_a_list_item_stay_literal():
    assert "<li>a_b_</li>" in to_html(r"- a\_b\_")
